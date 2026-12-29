//! Trace snapshots kept on disk across processes, so that a restart puts back what its last build made
//! (`Session::put_snapshot`) where nothing it depends on has changed, in place of building it again.
//!
//! One file a setup, `<name>.traces` in one folder ([`dir`]): a new snapshot of a setup
//! takes the last one's place, so what is kept does not grow with builds. It is bounded over setups too:
//! those not used for a while go, and the least recently used where all take more than [`limit`] or the
//! drive is nearly full ([`prune`]). What it was made by is inside
//! it, as text ([`key`]: this program's bytes, every knob, the caller's words for its model files). A
//! reader whose own is another's finds nothing. Like every cache there, a file that is missing, torn or
//! altered is a miss, never an error.
//!
//! Off unless the program turns them on ([`on_by_default`], as a server does) or `TT_TRACE_SNAPSHOTS=1`: a
//! gate or a benchmark is there to build. A snapshot is as large as a model's traces, and is held in host
//! memory while it is read or written: a host without room for it builds as without one.

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, SystemTime};

use crate::cache::{Entry, Limit};
use crate::codec::{sum, Reader, Writer};

const MAGIC: &[u8; 8] = b"ttsnap\0\x01";
/// The bytes read, written and summed at once.
const PIECE: usize = 32 << 20;
/// The bytes left out of a file together where all are zero.
const BLOCK: usize = 1 << 20;
/// The readers a snapshot is read by: one reads a drive of this kind at a quarter of its rate.
const READERS: usize = 8;

/// A setup's snapshot not used for longer is removed.
const AGE: Duration = Duration::from_secs(14 * 86_400);
/// What all snapshots may take on the drive, unless `TT_TRACE_SNAPSHOTS_GB` says: about four setups of a
/// large model.
const LIMIT_GB: f64 = 40.0;
/// What a snapshot leaves free on the drive, but no more than a twentieth of a small one.
const KEEP_FREE: u64 = 20_000_000_000;
/// What a snapshot leaves of the host's available memory.
const KEEP_MEMORY: u64 = 4_000_000_000;
/// An unfinished file no process holds is removed once it is this old.
const UNFINISHED: Duration = Duration::from_secs(3_600);

/// Set by [`on_by_default`]: the folder, or `None` for the cache's own.
static DEFAULT: OnceLock<Option<PathBuf>> = OnceLock::new();

/// Make and use snapshots in this process unless `TT_TRACE_SNAPSHOTS` says otherwise, kept in `dir` unless
/// `TT_CACHE_DIR` is set: a folder on a drive fast enough to read them back from, as the model's weights are
/// on. One that cannot be written leaves them in the cache's own. On dummy cards they stay off.
pub fn on_by_default(dir: &Path) {
    use std::os::unix::ffi::OsStrExt;
    let at = if dir.exists() {
        Some(dir)
    } else {
        dir.parent()
    };
    let at = at.and_then(|at| std::ffi::CString::new(at.as_os_str().as_bytes()).ok());
    // SAFETY: a string that ends in a zero, alive for the call.
    let writable = at.is_some_and(|at| unsafe { libc::access(at.as_ptr(), libc::W_OK) } == 0);
    let _ = DEFAULT.set(writable.then(|| dir.to_path_buf()));
}

/// Whether snapshots are made and used: as `TT_TRACE_SNAPSHOTS` says, else where the program turned them on
/// ([`on_by_default`]); never with caches off.
pub fn enabled() -> bool {
    let on = match std::env::var("TT_TRACE_SNAPSHOTS").as_deref() {
        Ok(on) => matches!(on, "1" | "on" | "true"),
        Err(_) => DEFAULT.get().is_some() && std::env::var_os("TT_DUMMY").is_none(),
    };
    on && crate::cache::enabled()
}

/// The folder they are kept in, or `None` with caches off.
pub fn dir() -> Option<PathBuf> {
    let root = crate::cache::root()?;
    let moved = std::env::var_os("TT_CACHE_DIR").is_some_and(|d| !d.is_empty());
    let own = DEFAULT.get().cloned().flatten().filter(|_| !moved);
    Some(own.unwrap_or_else(|| root.join("snapshots")))
}

/// How much is kept: `TT_TRACE_SNAPSHOTS_GB`, or [`LIMIT_GB`].
pub fn limit() -> Limit {
    let gb = std::env::var("TT_TRACE_SNAPSHOTS_GB").ok();
    let gb = gb.and_then(|gb| gb.trim().parse::<f64>().ok());
    let gb = gb.filter(|gb| *gb >= 0.0).unwrap_or(LIMIT_GB);
    Limit {
        age: AGE,
        bytes: (gb * 1e9) as u64,
    }
}

/// `Err` says that the host has no room for `bytes` more in memory.
pub(crate) fn memory_for(bytes: u64) -> Result<(), String> {
    in_memory(bytes, crate::cache::available_memory())
}

fn in_memory(bytes: u64, available: Option<u64>) -> Result<(), String> {
    match available {
        Some(a) if a < bytes.saturating_add(KEEP_MEMORY) => Err(format!(
            "it takes {:.1} GB of host memory, and {:.1} GB are available, of which {:.0} are left free",
            bytes as f64 / 1e9,
            a as f64 / 1e9,
            KEEP_MEMORY as f64 / 1e9
        )),
        _ => Ok(()),
    }
}

/// The snapshots this process read or writes: never removed for another's sake.
static OURS: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

fn ours() -> Vec<PathBuf> {
    OURS.lock().unwrap_or_else(|p| p.into_inner()).clone()
}

fn is_ours(path: &Path) {
    let mut ours = OURS.lock().unwrap_or_else(|p| p.into_inner());
    if !ours.iter().any(|p| p == path) {
        ours.push(path.into());
    }
}

/// Remove the snapshots past [`limit`] and what stopped processes left unfinished, but none this process
/// uses, and say what went. A program calls it once it has built: before, it could remove what the build
/// is about to read.
pub fn prune() {
    if let Some(dir) = dir().filter(|_| enabled()) {
        let kept = Folder::read(&dir, &ours());
        let left = limit().bytes.saturating_sub(kept.held);
        kept.remove(left, 0);
    }
}

/// A drive's free bytes.
#[derive(Clone, Copy, Debug)]
struct Drive {
    free: u64,
    /// Those that stay so.
    keep: u64,
}

/// The drive `dir` is on, if it says.
fn drive(dir: &Path) -> Option<Drive> {
    use std::os::unix::ffi::OsStrExt;
    let dir = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
    // SAFETY: all zeros is a value of this plain struct, and both pointers are alive for the call.
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    let got = unsafe { libc::statvfs(dir.as_ptr(), &mut s) };
    let bytes = |blocks: u64| blocks * s.f_frsize;
    (got == 0).then(|| Drive {
        free: bytes(s.f_bavail),
        keep: KEEP_FREE.min(bytes(s.f_blocks) / 20),
    })
}

/// The snapshots in a folder.
struct Folder {
    /// Those that may be removed.
    others: Vec<Entry>,
    /// The bytes of those that may not.
    held: u64,
}

impl Folder {
    /// The snapshots in `dir`, those at `keep` held. Files left unfinished are removed on the way. Nothing
    /// is touched but files with a snapshot's name.
    fn read(dir: &Path, keep: &[PathBuf]) -> Self {
        use std::os::unix::fs::MetadataExt;
        let mut folder = Folder {
            others: Vec::new(),
            held: 0,
        };
        let now = SystemTime::now();
        for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let path = e.path();
            let text = |s: Option<&std::ffi::OsStr>| s.and_then(|s| s.to_str()).map(str::to_owned);
            let (name, kind) = (text(path.file_stem()), text(path.extension()));
            // A link's own kind, not what it leads to.
            let Ok(meta) = e.metadata() else { continue };
            let Ok(used) = meta.modified() else { continue };
            if !meta.is_file() || !name.is_some_and(|n| crate::cache::is_entry(&n)) {
                continue;
            }
            let bytes = meta.blocks() * 512;
            match kind.as_deref() {
                Some("traces") if keep.contains(&path) => folder.held += bytes,
                Some("traces") => folder.others.push(Entry { path, used, bytes }),
                Some("tmp") if now.duration_since(used).unwrap_or_default() > UNFINISHED => {
                    // Held by whoever writes it.
                    if File::open(&path).is_ok_and(|f| lock(&f).is_ok()) {
                        let _ = std::fs::remove_file(&path);
                    }
                }
                _ => {}
            }
        }
        folder
    }

    /// Remove the others past the age limit, those past `bytes` in all, and enough to free `free`.
    fn remove(self, bytes: u64, free: u64) {
        let limit = Limit { bytes, age: AGE };
        for e in crate::cache::prune(self.others, limit, free, SystemTime::now()) {
            if std::fs::remove_file(&e.path).is_ok() {
                eprintln!(
                    "tt-kernels: the trace snapshot {} removed, last used {} days ago: {:.2} GB",
                    e.path.display(),
                    e.used.elapsed().unwrap_or_default().as_secs() / 86_400,
                    e.bytes as f64 / 1e9
                );
            }
        }
    }
}

/// What a snapshot is only good for: this very program (the graph a model runs is in any of its crates,
/// so its sources are all of it), the format, every knob, and two that are none to the other caches: whether
/// the card is a dummy, which holds no values, and which file pins the products' blocks.
pub fn key() -> Option<String> {
    static PROGRAM: OnceLock<Option<u64>> = OnceLock::new();
    let program = PROGRAM.get_or_init(|| {
        let bytes = std::fs::read(std::env::current_exe().ok()?).ok()?;
        Some(sum(&bytes))
    });
    let named = ["TT_DUMMY", "TT_BLOCK_CHOICES"].map(std::env::var_os);
    Some(format!(
        "program {:016x}, format {}, knobs {:?}, {named:?}",
        (*program)?,
        crate::session::SNAPSHOT_VERSION,
        crate::cache::knobs()
    ))
}

/// This program's name without the hash cargo gives a test's: part of a setup's name.
pub fn program() -> String {
    let exe = std::env::current_exe().unwrap_or_default();
    let stem = exe.file_stem().unwrap_or_default().to_string_lossy();
    match stem.rsplit_once('-') {
        Some((name, hash)) if hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit()) => {
            name.into()
        }
        _ => stem.into_owned(),
    }
}

/// Hold `file` against other processes until it is closed; an error where one holds it.
fn lock(file: &std::fs::File) -> std::io::Result<()> {
    use std::os::fd::AsRawFd;
    // SAFETY: the descriptor is `file`'s, open for the call.
    match unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } {
        0 => Ok(()),
        _ => Err(std::io::Error::last_os_error()),
    }
}

/// The file of one setup's snapshot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapshotFile {
    path: PathBuf,
}

/// A snapshot as a file holds it: what it was made by, what a reader needs before it is used, and the
/// tensors' bytes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stored {
    pub head: Vec<u8>,
    pub contents: Vec<u8>,
}

impl SnapshotFile {
    /// The file of the setup `name`, or `None` with caches off.
    pub fn of(name: &str) -> Option<Self> {
        let file = crate::cache::Fingerprint::new("snapshot", 1).with_str(name);
        Some(Self::at(dir()?.join(format!("{}.traces", file.hex()))))
    }

    pub fn at(path: impl Into<PathBuf>) -> Self {
        SnapshotFile { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// What is kept, made by `key`; `Ok(None)` where nothing is, `Err` says why what is there is of no
    /// use.
    pub fn read(&self, key: &str) -> Result<Option<Stored>, String> {
        let Ok(file) = File::open(&self.path) else {
            return Ok(None);
        };
        let torn = || "it is not one whole snapshot".to_string();
        let mut fixed = [0u8; 24];
        (&file).read_exact(&mut fixed).map_err(|_| torn())?;
        let word = |i: usize| u64::from_le_bytes(fixed[i..i + 8].try_into().expect("eight bytes"));
        let len = file.metadata().map_err(|_| torn())?.len();
        if fixed[..8] != MAGIC[..] || word(8) > len {
            return Err(torn());
        }
        let mut head = vec![0u8; word(8) as usize];
        (&file).read_exact(&mut head).map_err(|_| torn())?;
        if sum(&head) != word(16) {
            return Err(torn());
        }
        let from = fixed.len() as u64 + head.len() as u64;
        let mut r = Reader(&head);
        if r.text().ok_or_else(torn)? != key {
            return Err("another program, other knobs or other model files made it".into());
        }
        let bytes = r.size().filter(|&n| from + n as u64 == len);
        let bytes = bytes.ok_or_else(torn)?;
        let sums = r.all(Reader::u64).ok_or_else(torn)?;
        if sums.len() != bytes.div_ceil(PIECE) {
            return Err(torn());
        }
        memory_for(bytes as u64)?;
        let mut contents = vec![0u8; bytes];
        let pieces: Vec<_> = contents.chunks_mut(PIECE).zip(&sums).enumerate().collect();
        let queue = std::sync::Mutex::new(pieces.into_iter());
        let whole = std::thread::scope(|scope| {
            let readers = (0..READERS).map(|_| {
                scope.spawn(|| loop {
                    let next = queue.lock().unwrap_or_else(|p| p.into_inner()).next();
                    let Some((i, (piece, &want))) = next else {
                        return true;
                    };
                    let at = from + (i * PIECE) as u64;
                    if file.read_exact_at(piece, at).is_err() || sum(piece) != want {
                        return false;
                    }
                })
            });
            let readers: Vec<_> = readers.collect();
            readers.into_iter().all(|r| r.join().unwrap_or(false))
        });
        match whole {
            true => {
                is_ours(&self.path);
                crate::cache::used_now(&self.path);
                Ok(Some(Stored {
                    head: r.0.to_vec(),
                    contents,
                }))
            }
            false => Err(torn()),
        }
    }

    /// Room for `bytes` in the folder, others' snapshots removed for it where the limit or the drive asks,
    /// and the last one of this setup, which is about to be replaced. `Err` says why there is none; no
    /// snapshot is then removed.
    fn make_room(&self, bytes: u64, limit: Limit, drive: Option<Drive>) -> std::io::Result<()> {
        let refused = |why: String| Err(std::io::Error::other(why));
        let gb = |n: u64| n as f64 / 1e9;
        let dir = self.path.parent().unwrap_or(Path::new("."));
        let mut keep = ours();
        keep.push(self.path.clone());
        let folder = Folder::read(dir, &keep);
        let last = std::fs::metadata(&self.path).map_or(0, |m| {
            use std::os::unix::fs::MetadataExt;
            m.blocks() * 512
        });
        let taken = bytes + folder.held.saturating_sub(last);
        let Some(left) = limit.bytes.checked_sub(taken) else {
            return refused(format!(
                "this process's take {:.1} GB, and all may take {:.1} (TT_TRACE_SNAPSHOTS_GB)",
                gb(taken),
                gb(limit.bytes)
            ));
        };
        let Drive { free, keep } = drive.unwrap_or(Drive {
            free: u64::MAX,
            keep: 0,
        });
        let mut short = (bytes + keep).saturating_sub(free);
        if short > last + folder.others.iter().map(|e| e.bytes).sum::<u64>() {
            return refused(format!(
                "it takes {:.1} GB, and the drive has {:.1} free, of which {:.0} are left so",
                gb(bytes),
                gb(free),
                gb(keep)
            ));
        }
        if short > 0 && last > 0 {
            std::fs::remove_file(&self.path)?;
            short = short.saturating_sub(last);
        }
        folder.remove(left, short);
        Ok(())
    }

    /// Keep `stored`, made by `key`, in place of what was there, and make room for it ([`limit`]). Written
    /// beside it and renamed, so a reader finds one whole file or the other; another process writing the
    /// same is left to it.
    pub fn write(&self, key: &str, stored: &Stored) -> std::io::Result<()> {
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        // One name, so that a process stopped while it writes leaves one file, which the next takes.
        let beside = self.path.with_extension("tmp");
        let mut open = OpenOptions::new();
        let mut file = open
            .create(true)
            .truncate(false)
            .write(true)
            .open(&beside)?;
        lock(&file)?;
        is_ours(&self.path);
        file.set_len(0)?;
        let written = (|| {
            let every: Vec<&[u8]> = stored.contents.chunks(PIECE).collect();
            let of = every.len().div_ceil(READERS).max(1);
            // Each piece's sum, and which of its blocks are not all zeros.
            let read = |p: &[u8]| {
                let held = p.chunks(BLOCK).map(|b| b.iter().any(|&b| b != 0));
                (sum(p), held.collect::<Vec<bool>>())
            };
            let (sums, held): (Vec<u64>, Vec<Vec<bool>>) = std::thread::scope(|scope| {
                let parts: Vec<_> = every
                    .chunks(of)
                    .map(|p| scope.spawn(move || p.iter().map(|p| read(p)).collect::<Vec<_>>()))
                    .collect();
                let parts = parts.into_iter();
                parts.flat_map(|p| p.join().expect("a sum")).unzip()
            });
            let held = held.concat();
            let blocks = held.iter().filter(|&&h| h).count() * BLOCK;
            let dir = self.path.parent().unwrap_or(Path::new("."));
            // One at a time, so that a pipeline's second file finds its first.
            static WRITING: Mutex<()> = Mutex::new(());
            let _writing = WRITING.lock().unwrap_or_else(|p| p.into_inner());
            self.make_room((blocks + stored.head.len()) as u64, limit(), drive(dir))?;
            let mut head = Writer::default();
            head.text(key);
            head.len(stored.contents.len());
            head.all(&sums, |w, &s| w.u64(s));
            head.0.extend_from_slice(&stored.head);
            file.write_all(MAGIC)?;
            file.write_all(&(head.0.len() as u64).to_le_bytes())?;
            file.write_all(&sum(&head.0).to_le_bytes())?;
            file.write_all(&head.0)?;
            // A block of zeros (most of an empty cache) is left out of the file, which reads as zeros there.
            for (block, held) in stored.contents.chunks(BLOCK).zip(held) {
                match held {
                    true => file.write_all(block)?,
                    false => file.seek_relative(block.len() as i64)?,
                }
            }
            let end = file.stream_position()?;
            file.set_len(end)?;
            // Whole on the drive before it takes the last one's place.
            file.sync_all()?;
            std::fs::rename(&beside, &self.path)
        })();
        if written.is_err() {
            let _ = std::fs::remove_file(&beside);
        }
        written
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(name: &str) -> SnapshotFile {
        let dir = std::env::temp_dir().join(format!("tt-snapshots-{}", std::process::id()));
        SnapshotFile::at(dir.join(name))
    }

    fn stored(n: usize) -> Stored {
        Stored {
            head: vec![7; 100],
            contents: (0..n).map(|i| ((i * 31) >> 3) as u8).collect(),
        }
    }

    #[test]
    fn a_snapshot_is_read_back_whole_and_only_by_its_key() {
        let f = file("read");
        assert_eq!(f.read("k"), Ok(None), "none kept");
        for n in [0, 5, PIECE, 2 * PIECE + 9] {
            let s = stored(n);
            f.write("k", &s).unwrap();
            assert_eq!(f.read("k"), Ok(Some(s)), "{n} bytes");
            assert!(f.read("other").unwrap_err().contains("another program"));
        }
        let left: Vec<_> = std::fs::read_dir(f.path().parent().unwrap())
            .unwrap()
            .collect();
        let of = left.iter().flatten().filter(|e| {
            let name = e.file_name();
            name.to_string_lossy().starts_with("read")
        });
        assert_eq!(
            of.count(),
            1,
            "each took the last one's place, and nothing is beside it"
        );
        std::fs::remove_file(f.path()).unwrap();
    }

    #[test]
    fn zeros_take_no_room_on_the_drive() {
        use std::os::unix::fs::MetadataExt;
        let f = file("zeros");
        let mut s = stored(100);
        s.contents.resize(8 * BLOCK, 0);
        s.contents[5 * BLOCK + 7] = 1;
        f.write("k", &s).unwrap();
        let on_drive = std::fs::metadata(f.path()).unwrap().blocks() * 512;
        assert!(on_drive < 4 * BLOCK as u64, "{on_drive} bytes");
        assert_eq!(f.read("k"), Ok(Some(s)));
        std::fs::remove_file(f.path()).unwrap();
    }

    /// The control: one byte altered anywhere, or the end missing, and the file is of no use.
    #[test]
    fn a_torn_or_altered_snapshot_is_refused() {
        let f = file("torn");
        f.write("k", &stored(PIECE + 100)).unwrap();
        let good = std::fs::read(f.path()).unwrap();
        for at in [0, 9, 20, 40, 200, good.len() - 1] {
            let mut bad = good.clone();
            bad[at] ^= 1;
            std::fs::write(f.path(), bad).unwrap();
            assert!(f.read("k").is_err(), "byte {at}");
        }
        for n in [0, 23, 60, good.len() - 1] {
            std::fs::write(f.path(), &good[..n]).unwrap();
            assert!(f.read("k").is_err(), "{n} bytes");
        }
        std::fs::write(f.path(), good).unwrap();
        assert!(f.read("k").unwrap().is_some());
        std::fs::remove_file(f.path()).unwrap();
    }

    #[test]
    fn a_file_another_process_writes_is_left_to_it() {
        let f = file("locked");
        f.write("k", &stored(10)).unwrap();
        let beside = File::create(f.path().with_extension("tmp")).unwrap();
        lock(&beside).unwrap();
        assert!(f.write("k", &stored(20)).is_err());
        assert_eq!(f.read("k"), Ok(Some(stored(10))));
        std::fs::remove_file(f.path().with_extension("tmp")).unwrap();
        std::fs::remove_file(f.path()).unwrap();
    }

    /// A folder of its own with the snapshots `of`: a name's digit, days since its use, megabytes.
    fn folder(name: &str, of: &[(char, u64, usize)]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("tt-prune-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for &(c, days, mb) in of {
            let path = dir.join(format!("{}.traces", String::from(c).repeat(16)));
            std::fs::write(&path, vec![1u8; mb << 20]).unwrap();
            age(&path, days * 86_400);
        }
        dir
    }

    fn age(path: &Path, secs: u64) {
        let f = File::open(path).unwrap();
        f.set_modified(SystemTime::now() - Duration::from_secs(secs))
            .unwrap();
    }

    fn left(dir: &Path) -> String {
        let of = std::fs::read_dir(dir).unwrap().flatten();
        let mut names: Vec<String> = of
            .map(|e| e.file_name().to_string_lossy()[..1].into())
            .collect();
        names.sort();
        names.concat()
    }

    fn megabytes(n: u64) -> Limit {
        Limit {
            age: AGE,
            bytes: n << 20,
        }
    }

    #[test]
    fn a_new_snapshot_takes_the_place_of_the_least_recently_used() {
        let of = [('a', 3, 2), ('b', 1, 2), ('c', 20, 2), ('d', 2, 2)];
        let dir = folder("room", &of);
        let new = |c: &str| SnapshotFile::at(dir.join(format!("{}.traces", c.repeat(16))));
        // The old one goes at any limit; the last one of the same setup does not count beside the new.
        new("a").make_room(2 << 20, megabytes(7), None).unwrap();
        assert_eq!(left(&dir), "abd");
        new("a").make_room(2 << 20, megabytes(5), None).unwrap();
        assert_eq!(left(&dir), "ab", "d was used before b");
        let why = new("e").make_room(6 << 20, megabytes(5), None);
        assert!(why.unwrap_err().to_string().contains("SNAPSHOTS_GB"));
        assert_eq!(left(&dir), "ab", "nothing goes for one that has no room");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_full_drive_is_left_its_room() {
        let dir = folder("drive", &[('a', 3, 2), ('b', 1, 2), ('d', 2, 2)]);
        let f = SnapshotFile::at(dir.join(format!("{}.traces", "b".repeat(16))));
        let free = |mb: u64| {
            Some(Drive {
                free: 7 + (mb << 20),
                keep: 7,
            })
        };
        f.make_room(2 << 20, megabytes(99), free(2)).unwrap();
        assert_eq!(left(&dir), "abd", "room as it is");
        let why = f.make_room(9 << 20, megabytes(99), free(1));
        assert!(why.unwrap_err().to_string().contains("drive"));
        assert_eq!(left(&dir), "abd", "all of them would not be enough");
        f.make_room(4 << 20, megabytes(99), free(1)).unwrap();
        assert_eq!(left(&dir), "d", "its own last one first, then the oldest");
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Files that are not a snapshot's, unfinished ones that are written or fresh, and links stay.
    #[test]
    fn only_a_snapshot_s_files_are_removed() {
        let dir = folder("names", &[('a', 99, 1)]);
        let name = |c: &str, kind: &str| dir.join(format!("{}.{kind}", c.repeat(16)));
        let old = 99 * 86_400;
        for path in [
            name("1", "tmp"),
            name("2", "tmp"),
            name("b", "plan"),
            dir.join("weights.traces"),
        ] {
            std::fs::write(&path, [1]).unwrap();
            age(&path, old);
        }
        std::fs::write(name("3", "tmp"), [1]).unwrap();
        std::os::unix::fs::symlink(name("b", "plan"), name("4", "traces")).unwrap();
        let written = File::open(name("2", "tmp")).unwrap();
        lock(&written).unwrap();
        Folder::read(&dir, &[]).remove(0, u64::MAX);
        assert_eq!(left(&dir), "234bw");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_host_without_the_memory_is_said() {
        assert_eq!(in_memory(5, None), Ok(()));
        assert_eq!(in_memory(5, Some(KEEP_MEMORY + 5)), Ok(()));
        assert!(in_memory(5, Some(KEEP_MEMORY + 4)).is_err());
    }

    /// In a process of its own, since the default and the environment are the process's.
    #[test]
    fn a_program_turns_them_on_and_the_environment_decides() {
        const CHILD: &str = "TT_ZZ_SNAPSHOT_DEFAULT_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let this = "a_program_turns_them_on_and_the_environment_decides";
            let mut run = std::process::Command::new(std::env::current_exe().unwrap());
            for k in ["TT_TRACE_SNAPSHOTS", "TT_CACHE_DIR", "TT_CACHE", "TT_DUMMY"] {
                run.env_remove(k);
            }
            let out = run.arg(this).env(CHILD, "1").output().unwrap();
            let said = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && said.contains("1 passed"), "{said}");
            return;
        }
        std::env::set_var("XDG_CACHE_HOME", "/nowhere");
        let own = PathBuf::from("/nowhere/metalium-rs/snapshots");
        assert!(!enabled(), "off in a program that does not turn them on");
        assert_eq!(dir(), Some(own));
        let beside = std::env::temp_dir().join("tt-beside-the-weights");
        on_by_default(&beside);
        assert!(enabled());
        assert_eq!(dir(), Some(beside));
        let with = |k: &str, v: &str| {
            std::env::set_var(k, v);
            let is = (enabled(), dir());
            std::env::remove_var(k);
            is
        };
        for off in ["0", "off", "false"] {
            assert!(!with("TT_TRACE_SNAPSHOTS", off).0, "{off}");
        }
        assert!(!with("TT_DUMMY", "1").0, "never by default on dummy cards");
        assert_eq!(with("TT_CACHE", "0"), (false, None));
        let moved = PathBuf::from("/elsewhere/snapshots");
        assert_eq!(with("TT_CACHE_DIR", "/elsewhere"), (true, Some(moved)));
        assert_eq!(limit().bytes, 40_000_000_000);
        std::env::set_var("TT_TRACE_SNAPSHOTS_GB", "2.5");
        assert_eq!(limit().bytes, 2_500_000_000);
    }
}
