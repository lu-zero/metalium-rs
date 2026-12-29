//! What a process keeps on disk for the next one: products of a startup that are expensive to
//! make and safe to reuse when nothing they depend on has changed.
//!
//! Everything lives under one root ([`root`]): `$TT_CACHE_DIR`, else `$XDG_CACHE_HOME/metalium-rs`,
//! else `~/.cache/metalium-rs`. `TT_CACHE=0` turns every cache off (nothing read, nothing
//! written). Each kind of entry is named by a [`Fingerprint`] of what it depends on, so an entry
//! made under other firmware, another contract or another format version is never read: it is a
//! miss, and the product is made again as without a cache. A file that cannot be read or parsed
//! is a miss too, never an error.
//!
//! What every entry depends on beyond its own inputs is [`build`]'s: the source of the code that
//! builds programs and lists ([`SOURCE`]), and every `TT_*` knob in the environment ([`knobs`]).
//!
//! What is kept is bounded where it grows ([`prune`]): the residency plans, a folder a build, and the trace
//! snapshots (`crate::trace_snapshot`). The other files are a few kilobytes a build.
//!
//! Kept so far: the measured block choices (`crate::tensor`, [`BLOCKS_VERSION`]), and each measured
//! product's fastest candidates, which outlive a build (`crate::shortlist`, [`SHORTLISTS_VERSION`]).

use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

/// The format of the block-choice file (`crate::tensor::use_block_cache`). Raise it whenever
/// the file's lines, or what a question or choice means, change.
pub const BLOCKS_VERSION: u32 = 1;

/// This build's source identity: a hash of this crate's and `tt-isa`'s sources (`build.rs`). A
/// product's programs, its lists and the candidates a measurement chooses among are made by that
/// code, which can change without the firmware images changing, so what one build measured is
/// never read by another. Any change to those sources makes the caches miss once.
pub const SOURCE: &str = env!("TT_KERNELS_SOURCE");

/// The format of the shortlist file (`crate::shortlist`). Raise it whenever its lines change, or
/// how a candidate is timed: a time of the old kind says nothing about one of the new.
pub const SHORTLISTS_VERSION: u32 = 1;

/// The identity of the sources that make a product's programs and jobs (`build.rs`, `PRODUCT`):
/// what a shortlist is kept under in place of [`SOURCE`].
pub const PRODUCT_SOURCE: &str = env!("TT_PRODUCT_SOURCE");

/// Knobs that cannot change a product's programs, lists or timing: the caches' own, the test
/// runner's (which card, which simulator library, its time limits), outputs (re-blessing, the ISA
/// documents' path) and the trace digest (computed on the host after a capture). Every other
/// `TT_*` variable is folded into an entry's fingerprint ([`knobs`]). The dummy card's
/// (`tt-dummy`: its switch, its fixture, where its plan goes) are not knobs either: a plan builds
/// what the card builds, so it must find the card's choices under the card's fingerprint. Nor are
/// the card lock's (`tt-lock.sh` sets which cards a job holds: a run under one card's lock and one
/// under both build the same products), a stall's dump (stderr, read only when a run has stalled),
/// how the host records a segmented trace's replay (`ProgramCache::settle`: the same trace either way),
/// or a benchmark's counts of repetitions (samples, prefills, new tokens: how many times traces
/// already built are run). What changes the traces built beside a measured one (the cache's
/// length, its chunks, the decode steps' lengths, the topology) stays a knob: whether a candidate
/// fits a unit's program cache depends on them.
const NOT_KNOBS: [&str; 26] = [
    "TT_CACHE",
    "TT_CACHE_DIR",
    "TT_BLOCK_CHOICES",
    "TT_TRACE_SNAPSHOTS",
    "TT_TRACE_SNAPSHOTS_GB",
    "TT_SILICON_DEVICE",
    "TT_CARD_LOCK_CHILD",
    "TT_FORK_TIMEOUT_SECS",
    "TT_TTSIM_LIB",
    "TT_TTSIM_LIB_X2",
    "TT_TTSIM_LIB_X4",
    "TT_BLESS",
    "TT_ISA_DOCS",
    "TT_DUMMY",
    "TT_DUMMY_FIXTURE",
    "TT_PLAN_DIR",
    "TT_PLAN_RUN",
    "TT_LOCK_CARD",
    "TT_LOCK_PCI",
    "TT_STALL_DUMP",
    "TT_PROBE_REPLAY_WALK",
    "TT_CHECK_REPLAY_RECORDS",
    "TT_GEN_SAMPLES",
    "TT_GEN_PREFILLS",
    "TT_GEN_NEW",
    "TT_GEN_DEEP",
];

/// Knobs whose value is a path, folded by whether they are set: the profile mode's directory
/// (profiling changes what a product runs; where it writes does not).
const SET_KNOBS: [&str; 1] = ["TT_PROFILE"];

/// Every `TT_*` variable in the environment that could change what a product runs or how long it
/// takes, sorted, as `NAME=value`: all but [`NOT_KNOBS`] and the trace digest's probe. A knob
/// read anywhere, at open or later, is in it; a development probe too, so what a probe measured
/// is never read without it.
pub fn knobs() -> Vec<String> {
    let mut out: Vec<String> = std::env::vars_os()
        .filter_map(|(k, v)| Some((k.into_string().ok()?, v)))
        .filter(|(k, _)| {
            k.starts_with("TT_") && !NOT_KNOBS.contains(&k.as_str()) && k != "TT_PROBE_TRACE_DIGEST"
        })
        .map(|(k, v)| match SET_KNOBS.contains(&k.as_str()) {
            true => format!("{k}=set"),
            false => format!("{k}={}", v.to_string_lossy()),
        })
        .collect();
    out.sort();
    out
}

/// A fingerprint of `kind` at `version` with what every entry depends on: [`SOURCE`] and
/// [`knobs`]. The caller folds in its own inputs (the firmware images, for block choices).
pub fn build(kind: &str, version: u32) -> Fingerprint {
    of_source(kind, version, SOURCE)
}

/// [`build`] with [`PRODUCT_SOURCE`] in place of every source: an entry other builds may read.
pub fn product(kind: &str, version: u32) -> Fingerprint {
    of_source(kind, version, PRODUCT_SOURCE)
}

fn of_source(kind: &str, version: u32, source: &str) -> Fingerprint {
    knobs()
        .iter()
        .fold(Fingerprint::new(kind, version).with_str(source), |f, k| {
            f.with_str(k)
        })
}

/// Whether caches are on: `TT_CACHE` unset or anything but `0`/`off`.
pub fn enabled() -> bool {
    !matches!(
        std::env::var("TT_CACHE").as_deref(),
        Ok("0") | Ok("off") | Ok("false")
    )
}

/// The cache root, or `None` when caches are off or no directory is known.
pub fn root() -> Option<PathBuf> {
    if !enabled() {
        return None;
    }
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty());
    if let Some(dir) = var("TT_CACHE_DIR") {
        return Some(PathBuf::from(dir));
    }
    if let Some(dir) = var("XDG_CACHE_HOME") {
        return Some(PathBuf::from(dir).join("metalium-rs"));
    }
    var("HOME").map(|home| PathBuf::from(home).join(".cache").join("metalium-rs"))
}

/// The host's available memory (`MemAvailable`), if `/proc/meminfo` says.
pub fn available_memory() -> Option<u64> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = info.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib * 1024)
}

/// How much of one kind of entry is kept.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Limit {
    /// An entry not used for longer is removed.
    pub age: Duration,
    /// The bytes all of them may take on the drive: past it the least recently used are removed first.
    pub bytes: u64,
}

/// One entry of a cache, as [`prune`] weighs it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub path: PathBuf,
    /// When it was last used ([`used_now`]).
    pub used: SystemTime,
    /// What it takes on the drive.
    pub bytes: u64,
}

/// Which of `entries` go so that the rest are within `limit` and their removal frees `free` bytes at least,
/// if all of them do: the ones not used for too long, then the least recently used.
pub fn prune(mut entries: Vec<Entry>, limit: Limit, free: u64, now: SystemTime) -> Vec<Entry> {
    entries.sort_by(|a, b| (a.used, &a.path).cmp(&(b.used, &b.path)));
    let mut kept: u64 = entries.iter().map(|e| e.bytes).sum();
    let mut freed = 0;
    entries.retain(|e| {
        // A time ahead of the clock is one just used.
        let old = now.duration_since(e.used).unwrap_or_default() > limit.age;
        let goes = old || kept > limit.bytes || freed < free;
        if goes {
            kept -= e.bytes;
            freed += e.bytes;
        }
        goes
    });
    entries
}

/// Say that the file or folder at `path` was used now: its time of last change, since a drive may not keep
/// that of the last read. A failure costs it its place among the recently used, no more.
pub fn used_now(path: &Path) {
    if let Ok(f) = std::fs::File::open(path) {
        let _ = f.set_modified(SystemTime::now());
    }
}

/// Whether `name` is an entry's: a fingerprint's sixteen hex digits. Nothing else is ever removed.
pub fn is_entry(name: &str) -> bool {
    name.len() == 16
        && name
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// A stable digest of what a cached product depends on: 64-bit FNV-1a over length-prefixed
/// parts, the same in every process and every build (unlike `std`'s hashers, whose output is
/// not promised across releases).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Fingerprint(u64);

impl Fingerprint {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    /// A fingerprint of `kind` (the cache's name) at format `version`.
    pub fn new(kind: &str, version: u32) -> Self {
        Fingerprint(Self::OFFSET)
            .with(kind.as_bytes())
            .with(&version.to_le_bytes())
    }

    fn eat(mut self, bytes: &[u8]) -> Self {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
        self
    }

    /// `part` folded in, its length first, so parts never run together.
    pub fn with(self, part: &[u8]) -> Self {
        self.eat(&(part.len() as u64).to_le_bytes()).eat(part)
    }

    /// `text` folded in ([`Fingerprint::with`] of its bytes).
    pub fn with_str(self, text: &str) -> Self {
        self.with(text.as_bytes())
    }

    /// The digest as sixteen hex digits: an entry's name.
    pub fn hex(self) -> String {
        format!("{:016x}", self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fingerprint_is_fnv1a_over_length_prefixed_parts() {
        // FNV-1a of the empty input is the offset basis.
        assert_eq!(Fingerprint(Fingerprint::OFFSET).hex(), "cbf29ce484222325");
        // FNV-1a of "a" (a published test vector).
        assert_eq!(
            Fingerprint(Fingerprint::OFFSET).eat(b"a").hex(),
            "af63dc4c8601ec8c"
        );
        let f = |parts: &[&[u8]]| {
            parts
                .iter()
                .fold(Fingerprint::new("t", 1), |f, p| f.with(p))
        };
        assert_eq!(f(&[b"ab", b"c"]), f(&[b"ab", b"c"]));
        assert_ne!(
            f(&[b"ab", b"c"]),
            f(&[b"a", b"bc"]),
            "parts are length-prefixed"
        );
        assert_ne!(Fingerprint::new("t", 1), Fingerprint::new("t", 2));
        assert_ne!(Fingerprint::new("t", 1), Fingerprint::new("u", 1));
    }

    #[test]
    fn the_old_go_and_then_the_least_recently_used() {
        let now = SystemTime::now();
        let entry = |name: &str, days: u64, bytes| Entry {
            path: name.into(),
            used: now - Duration::from_secs(days * 86_400),
            bytes,
        };
        let entries = vec![entry("b", 2, 10), entry("a", 1, 10), entry("c", 9, 10)];
        let gone = |days: u64, bytes, free| {
            let age = Duration::from_secs(days * 86_400);
            let gone = prune(entries.clone(), Limit { age, bytes }, free, now);
            let names = gone.iter().map(|e| e.path.display().to_string());
            names.collect::<Vec<_>>().concat()
        };
        assert_eq!(gone(14, 30, 0), "", "all within the limits");
        assert_eq!(gone(5, 30, 0), "c", "too old");
        assert_eq!(gone(14, 29, 0), "c");
        assert_eq!(gone(14, 19, 0), "cb");
        assert_eq!(gone(14, 0, 0), "cba");
        assert_eq!(gone(14, 30, 11), "cb", "room asked for");
        assert_eq!(gone(14, 30, 99), "cba", "as much as there is");
        assert_eq!(gone(5, 10, 0), "cb", "what went for its age counts");
        // A time ahead of the clock is not old.
        let ahead = Entry {
            path: "d".into(),
            used: now + Duration::from_secs(86_400),
            bytes: 1,
        };
        let limit = Limit {
            age: Duration::ZERO,
            bytes: 1,
        };
        assert_eq!(prune(vec![ahead], limit, 0, now), []);
    }

    #[test]
    fn only_a_fingerprint_names_an_entry() {
        assert!(is_entry(&Fingerprint::new("t", 1).hex()));
        for not in [
            "",
            "..",
            "0123456789abcde",
            "0123456789abcdefa",
            "0123456789ABCDEF",
        ] {
            assert!(!is_entry(not), "{not}");
        }
    }

    /// Every `TT_*` knob changes the fingerprint, sorted and whatever their order; the runner's
    /// and the caches' own do not; a path knob counts only as set.
    #[test]
    fn every_knob_but_the_runners_is_in_the_fingerprint() {
        let base = build("t", 1);
        let with = |vars: &[(&str, &str)]| {
            for (k, v) in vars {
                std::env::set_var(k, v);
            }
            let f = build("t", 1);
            for (k, _) in vars {
                std::env::remove_var(k);
            }
            f
        };
        assert_ne!(with(&[("TT_ZZ_SOME_KNOB", "1")]), base);
        assert_ne!(
            with(&[("TT_ZZ_SOME_KNOB", "1")]),
            with(&[("TT_ZZ_SOME_KNOB", "0")])
        );
        assert_eq!(with(&[("TT_SILICON_DEVICE", "1")]), base);
        assert_eq!(with(&[("TT_CACHE_DIR", "/elsewhere")]), base);
        assert_eq!(with(&[("TT_PROBE_TRACE_DIGEST", "1")]), base);
        // The card lock's, a stall's dump, how replays are recorded and a benchmark's repetition counts.
        let runner = [
            ("TT_LOCK_CARD", "all"),
            ("TT_LOCK_PCI", "0000:01:00.0 0000:02:00.0"),
            ("TT_STALL_DUMP", "1"),
            ("TT_PROBE_REPLAY_WALK", "1"),
            ("TT_CHECK_REPLAY_RECORDS", "1"),
            ("TT_GEN_SAMPLES", "1"),
            ("TT_GEN_PREFILLS", "3"),
            ("TT_GEN_NEW", "32"),
            ("TT_GEN_DEEP", "8"),
        ];
        assert_eq!(with(&runner), base);
        // What changes the traces built beside a measured one does change it.
        for shape in [
            "TT_GEN_MAX_LEN",
            "TT_GEN_CHUNKS",
            "TT_GEN_STEPS",
            "TT_TOPOLOGY",
        ] {
            assert_ne!(with(&[(shape, "256")]), base, "{shape}");
        }
        assert_eq!(with(&[("TT_PROFILE", "/a")]), with(&[("TT_PROFILE", "/b")]));
        assert_ne!(with(&[("TT_PROFILE", "/a")]), base);
        assert_ne!(SOURCE, "");
    }
}
