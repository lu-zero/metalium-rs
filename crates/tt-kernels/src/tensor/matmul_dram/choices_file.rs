//! The measured choices kept on disk across processes.

use super::measured::BlockChoice;
use super::reads::Reuse;
use super::thin::ThinChoice;

/// The measured choices kept on disk across processes ([`use_block_cache`]), keyed by each
/// question's `Debug` form: a question whose fields change is another question.
pub(super) struct DiskChoices {
    path: std::path::PathBuf,
    pub(super) blocks: std::collections::HashMap<String, (Option<BlockChoice>, Option<[f64; 2]>)>,
    pub(super) thin: std::collections::HashMap<String, Option<ThinChoice>>,
    /// Lines read from earlier processes, and appended by this one.
    read: usize,
    kept: usize,
}

/// The measured-choice file in use ([`use_block_cache`]): what a measurement printed beside it
/// was chosen by.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockCache {
    /// The file's fingerprint (`crate::cache::build`, with the firmware images): its name.
    pub fingerprint: String,
    /// Pinned by `TT_BLOCK_CHOICES`, not chosen by this build's fingerprint.
    pub pinned: bool,
    pub path: std::path::PathBuf,
    /// Choices read from earlier processes, and measured and kept by this one.
    pub read: usize,
    pub kept: usize,
}

/// The measured-choice file in use, if any (none on the simulator, or with `TT_CACHE=0`).
pub fn block_cache() -> Option<BlockCache> {
    let disk = disk_choices();
    let d = disk.as_ref()?;
    Some(BlockCache {
        fingerprint: d
            .path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default(),
        path: d.path.clone(),
        pinned: std::env::var_os("TT_BLOCK_CHOICES").is_some(),
        read: d.read,
        kept: d.kept,
    })
}

pub(super) fn disk_choices() -> std::sync::MutexGuard<'static, Option<DiskChoices>> {
    static DISK: std::sync::Mutex<Option<DiskChoices>> = std::sync::Mutex::new(None);
    DISK.lock().unwrap_or_else(|p| p.into_inner())
}

/// Read and keep the measured choices ([`BlockStream::Measured`]) that earlier processes made
/// under `fingerprint` (`crate::cache::build`: this build's source, every knob, and the firmware), and
/// append this process's to the same file: a product measured once is not measured again by the
/// next build. Every choice is among bit-equivalent schedules (ADR 0005) and is checked to fit
/// where it is asked, so a stale one costs speed, never bits. `Session` calls this on silicon
/// when GDDR is enabled; nothing is read or written with caches off (`TT_CACHE=0`). Returns the
/// file, or `None` without one. A line that does not parse is skipped.
///
/// `TT_BLOCK_CHOICES=<file>` pins the file instead, whatever the fingerprint: an A/B of a code
/// change compares trace words made with the same choices (measuring again picks among near-ties
/// anew: 3 of Qwen4's 18 one-row choices moved between two measurements by one build, runs
/// `1796695350` and `1796695590`). A pinned file may be another build's; the startup report says so.
pub fn use_block_cache(fingerprint: crate::cache::Fingerprint) -> Option<std::path::PathBuf> {
    let path = match std::env::var_os("TT_BLOCK_CHOICES") {
        Some(pinned) => std::path::PathBuf::from(pinned),
        None => crate::cache::root()?
            .join("blocks")
            .join(format!("{}.tsv", fingerprint.hex())),
    };
    let mut disk = disk_choices();
    if disk.as_ref().is_some_and(|d| d.path == path) {
        return Some(path);
    }
    let mut d = DiskChoices {
        path: path.clone(),
        blocks: Default::default(),
        thin: Default::default(),
        read: 0,
        kept: 0,
    };
    if let Ok(text) = std::fs::read_to_string(&path) {
        for line in text.lines() {
            let f: Vec<&str> = line.split('\t').collect();
            match f.as_slice() {
                ["B", q, c, t] => {
                    if let (Some(c), Some(t)) = (decode_choice(c), decode_times(t)) {
                        d.blocks.insert(q.to_string(), (c, t));
                        d.read += 1;
                    }
                }
                ["T", q, c] => {
                    if let Some(c) = decode_thin(c) {
                        d.thin.insert(q.to_string(), c);
                        d.read += 1;
                    }
                }
                _ => {}
            }
        }
    }
    *disk = Some(d);
    Some(path)
}

/// Append `line` to the choices' file and keep it in memory with `keep`, if a file is in use.
/// A write that fails is reported once and the cache dropped: the process measures as without it.
pub(super) fn persist(line: String, keep: impl FnOnce(&mut DiskChoices)) {
    let mut disk = disk_choices();
    let Some(d) = disk.as_mut() else {
        return;
    };
    let written = (|| {
        use std::io::Write;
        if let Some(dir) = d.path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&d.path)?;
        // One write a line, so lines from processes appending at once do not interleave.
        f.write_all(format!("{line}\n").as_bytes())
    })();
    match written {
        Ok(()) => {
            d.kept += 1;
            keep(d)
        }
        Err(e) => {
            eprintln!(
                "tt-kernels: measured choices not kept in {} ({e}); this process goes on without",
                d.path.display()
            );
            *disk = None;
        }
    }
}

pub(in crate::tensor) fn encode_reuse(r: Reuse) -> String {
    match r {
        Reuse::Off => "off".into(),
        Reuse::Auto => "auto".into(),
        Reuse::Pull {
            holders,
            b_holders: None,
        } => format!("pull:{holders}"),
        Reuse::Pull {
            holders,
            b_holders: Some(b),
        } => format!("pull:{holders},{b}"),
        Reuse::Multicast { a, b } => {
            format!(
                "mcast:{}{}",
                if a { "a" } else { "" },
                if b { "b" } else { "" }
            )
        }
    }
}

pub(in crate::tensor) fn decode_reuse(s: &str) -> Option<Reuse> {
    Some(match s {
        "off" => Reuse::Off,
        "auto" => Reuse::Auto,
        _ => {
            if let Some(h) = s.strip_prefix("pull:") {
                let mut it = h.split(',');
                let holders = it.next()?.parse().ok()?;
                let b_holders = it.next().map(str::parse).transpose().ok()?;
                if it.next().is_some() {
                    return None;
                }
                Reuse::Pull { holders, b_holders }
            } else {
                let m = s.strip_prefix("mcast:")?;
                if !matches!(m, "" | "a" | "b" | "ab") {
                    return None;
                }
                Reuse::Multicast {
                    a: m.contains('a'),
                    b: m.contains('b'),
                }
            }
        }
    })
}

fn decode_triple(s: &str) -> Option<[usize; 3]> {
    let v: Vec<usize> = s
        .split(',')
        .map(str::parse)
        .collect::<std::result::Result<_, _>>()
        .ok()?;
    v.try_into().ok()
}

pub(in crate::tensor) fn encode_choice(c: Option<BlockChoice>) -> String {
    match c {
        None => "none".into(),
        Some(BlockChoice {
            block: [m, k, n],
            reuse,
        }) => {
            format!("{m},{k},{n};{}", encode_reuse(reuse))
        }
    }
}

pub(in crate::tensor) fn decode_choice(s: &str) -> Option<Option<BlockChoice>> {
    if s == "none" {
        return Some(None);
    }
    let (block, reuse) = s.split_once(';')?;
    Some(Some(BlockChoice {
        block: decode_triple(block)?,
        reuse: decode_reuse(reuse)?,
    }))
}

pub(in crate::tensor) fn encode_times(t: Option<[f64; 2]>) -> String {
    match t {
        None => "-".into(),
        Some([a, b]) => format!("{a:?},{b:?}"),
    }
}

pub(in crate::tensor) fn decode_times(s: &str) -> Option<Option<[f64; 2]>> {
    if s == "-" {
        return Some(None);
    }
    let (a, b) = s.split_once(',')?;
    Some(Some([a.parse().ok()?, b.parse().ok()?]))
}

pub(in crate::tensor) fn encode_thin(c: Option<ThinChoice>) -> String {
    match c {
        None => "none".into(),
        Some(ThinChoice::Pull(h)) => format!("pull:{h}"),
        Some(ThinChoice::Block([a, b, c])) => format!("block:{a},{b},{c}"),
        Some(ThinChoice::PulledBlock([a, b, c], h)) => format!("pulled-block:{h}:{a},{b},{c}"),
    }
}

pub(in crate::tensor) fn decode_thin(s: &str) -> Option<Option<ThinChoice>> {
    if s == "none" {
        return Some(None);
    }
    if let Some(h) = s.strip_prefix("pull:") {
        return Some(Some(ThinChoice::Pull(h.parse().ok()?)));
    }
    if let Some(s) = s.strip_prefix("pulled-block:") {
        let (h, block) = s.split_once(':')?;
        let block = decode_triple(block)?;
        return Some(Some(ThinChoice::PulledBlock(block, h.parse().ok()?)));
    }
    Some(Some(ThinChoice::Block(decode_triple(
        s.strip_prefix("block:")?,
    )?)))
}
