//! The n-gram table on the host ([`NgramTable`]), mapped from the SSD or read into memory, and a synthetic one.

use std::path::{Path, PathBuf};

use burn_tt::available_memory;

use super::super::Qwen4Config;
use super::hash::{splitmix64, NgramHash};
use super::keep_awake::KeepAwake;
use crate::fp8::scaled_bf16;
use crate::load::LoadError;

/// The n-gram table, memory-mapped from the checkpoint's shards. It is stored as parts of equal
/// rows (`ngram_embedding.shard_{i}.weight`, F8_E4M3 `[rows, dim]`), which concatenate on rows,
/// plus one per-tensor BF16 `ngram_embedding.weight_scale`.
pub struct NgramTable {
    maps: Vec<memmap2::Mmap>,
    /// The mapped files, for [`NgramRows::probe_evict`].
    files: Vec<PathBuf>,
    /// Each part's file and byte offset in it.
    parts: Vec<(usize, usize)>,
    part_rows: usize,
    dim: usize,
    scale: u16,
    /// Every E4M3 byte's BF16 value at `scale` ([`scaled_bf16`]), so that a lookup indexes rather
    /// than computes: ~20 ms less for a 1,024-token chunk's 2M values.
    values: Box<[u16; 256]>,
    /// Each part's bytes, read into host memory at load ([`TablePlacement::Ram`]); none when rows
    /// are read from the mapped files.
    resident: Option<Vec<Box<[u8]>>>,
    /// Keeps the SSD out of its deep power states while the table is in use ([`KeepAwake`]); none
    /// in RAM.
    awake: Option<KeepAwake>,
}

/// Where [`NgramTable`]'s rows are read from (`TT_NGRAM_TABLE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TablePlacement {
    /// `storage`: memory-mapped from the checkpoint, each row read from storage the first time a
    /// lookup touches it and kept by the page cache while memory allows. Costs no memory up front;
    /// a cold row costs a storage read (~0.1 ms on NVMe, 5-10 ms on a spinning disk).
    Storage,
    /// `ram`: the whole table read into host memory at load (20.5 GB for Qwen4-35B-A3B; ~10 s from
    /// NVMe, a few minutes from a spinning disk), every lookup then answered from memory. Refused
    /// at load if the host doesn't have the memory available.
    Ram,
    /// Unset: [`Self::Storage`], except on a rotational disk, where [`Self::Ram`] if the memory is
    /// available (logged either way).
    Auto,
}

impl TablePlacement {
    /// The placement `TT_NGRAM_TABLE` names: `storage`, `ram`, or unset for [`Self::Auto`].
    pub fn from_env() -> Result<Self, LoadError> {
        match std::env::var("TT_NGRAM_TABLE").as_deref() {
            Err(_) | Ok("") => Ok(Self::Auto),
            Ok("storage") => Ok(Self::Storage),
            Ok("ram") => Ok(Self::Ram),
            Ok(other) => Err(LoadError::Store(format!(
                "TT_NGRAM_TABLE={other}: expected `storage` or `ram` (or unset to choose by the disk)"
            ))),
        }
    }
}

impl std::fmt::Debug for NgramTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NgramTable")
            .field("parts", &self.parts.len())
            .field("part_rows", &self.part_rows)
            .field("dim", &self.dim)
            .field("scale", &format_args!("{:#06x}", self.scale))
            .finish()
    }
}

impl NgramTable {
    /// The table of PLE layer `cfg.ple_layer` in `files`, every part's shape checked against
    /// `hash` (`rows` and `dim = ple_dim / heads`).
    /// Its rows are read from where `TT_NGRAM_TABLE` says ([`TablePlacement::from_env`]).
    pub fn open(files: &[PathBuf], cfg: &Qwen4Config, hash: &NgramHash) -> Result<Self, LoadError> {
        Self::open_in(files, cfg, hash, TablePlacement::from_env()?)
    }

    /// [`Self::open`], its rows read from `placement`.
    pub fn open_in(
        files: &[PathBuf],
        cfg: &Qwen4Config,
        hash: &NgramHash,
        placement: TablePlacement,
    ) -> Result<Self, LoadError> {
        let prefix = format!(
            "model.language_model.layers.{}.ple.ple_embedding.ngram_embedding.",
            cfg.ple_layer
        );
        let dim = cfg.ple_dim / hash.heads();
        let mut maps = Vec::new();
        let mut found: Vec<(usize, usize, usize, usize)> = Vec::new(); // part, file, offset, rows
        let mut scale = None;
        let mut problems = Vec::new();
        for (fi, path) in files.iter().enumerate() {
            let map = map(path)?;
            let tensors = safetensors::SafeTensors::deserialize(&map)
                .map_err(|e| LoadError::Store(format!("{}: {e}", path.display())))?;
            let base = map.as_ptr() as usize;
            for (name, t) in tensors.tensors() {
                let Some(rest) = name.strip_prefix(&prefix) else {
                    continue;
                };
                if rest == "weight_scale" {
                    if t.dtype() == safetensors::Dtype::BF16 && t.shape() == [1] {
                        scale = Some(u16::from_le_bytes([t.data()[0], t.data()[1]]));
                    } else {
                        problems.push(format!(
                            "'{name}' is {:?} {:?}, not BF16 [1]",
                            t.dtype(),
                            t.shape()
                        ));
                    }
                    continue;
                }
                let part = rest
                    .strip_prefix("shard_")
                    .and_then(|r| r.strip_suffix(".weight"))
                    .and_then(|i| i.parse::<usize>().ok());
                match part {
                    Some(i)
                        if t.dtype() == safetensors::Dtype::F8_E4M3
                            && t.shape().len() == 2
                            && t.shape()[1] == dim =>
                    {
                        found.push((i, fi, t.data().as_ptr() as usize - base, t.shape()[0]));
                    }
                    Some(_) => problems.push(format!(
                        "'{name}' is {:?} {:?}, not F8_E4M3 [rows, {dim}]",
                        t.dtype(),
                        t.shape()
                    )),
                    None => problems.push(format!("'{name}' is not part of the n-gram table")),
                }
            }
            maps.push(map);
        }
        found.sort();
        let part_rows = found.first().map_or(0, |f| f.3);
        if found
            .iter()
            .enumerate()
            .any(|(i, f)| f.0 != i || f.3 != part_rows)
        {
            problems.push(format!(
                "the table's parts are not shard_0.. of equal rows: {:?}",
                found.iter().map(|f| (f.0, f.3)).collect::<Vec<_>>()
            ));
        }
        if (found.len() * part_rows) as u64 != hash.rows() {
            problems.push(format!(
                "{} parts of {part_rows} rows, but the hash addresses {} rows",
                found.len(),
                hash.rows()
            ));
        }
        let Some(scale) = scale else {
            problems.push(format!("'{prefix}weight_scale' is missing"));
            return Err(LoadError::Mismatch(problems));
        };
        if !problems.is_empty() {
            return Err(LoadError::Mismatch(problems));
        }
        let parts: Vec<(usize, usize)> = found.iter().map(|f| (f.1, f.2)).collect();
        let bytes = (parts.len() * part_rows * dim) as u64;
        let ram = match placement {
            TablePlacement::Storage => false,
            TablePlacement::Ram => match available_memory() {
                Some(free) if free < bytes + RAM_HEADROOM => {
                    return Err(LoadError::Store(format!(
                        "TT_NGRAM_TABLE=ram: the n-gram table is {:.1} GB, but the host has {:.1} GB \
                         available (keeping {:.0} GB free); use TT_NGRAM_TABLE=storage",
                        bytes as f64 / 1e9,
                        free as f64 / 1e9,
                        RAM_HEADROOM as f64 / 1e9
                    )));
                }
                _ => true,
            },
            TablePlacement::Auto => {
                let rotational = files.iter().any(|f| on_rotational_disk(f) == Some(true));
                let free = available_memory();
                let fits = free.is_some_and(|free| free >= bytes + RAM_HEADROOM);
                if rotational {
                    eprintln!(
                        "n-gram table: on a rotational disk; {} ({:.1} GB, {:.1} GB available; \
                         TT_NGRAM_TABLE=storage|ram chooses)",
                        if fits {
                            "reading it into RAM"
                        } else {
                            "too large for the available memory, so read from the disk: each cold \
                             row costs a seek"
                        },
                        bytes as f64 / 1e9,
                        free.unwrap_or(0) as f64 / 1e9
                    );
                }
                rotational && fits
            }
        };
        let (resident, awake) = if ram {
            (Some(read_parts(files, &parts, part_rows * dim)?), None)
        } else {
            // Rows are read at random: a fault reads its own page, not the readahead window around
            // it (a cold step's 16 rows 4.5 -> 1.3 ms serial, `qwen4_host`, 2026-12-15).
            for &(file, offset) in &parts {
                maps[file]
                    .advise_range(memmap2::Advice::Random, offset, part_rows * dim)
                    .map_err(|e| LoadError::Store(format!("{}: {e}", files[file].display())))?;
            }
            let (file, offset) = parts[0];
            let awake = KeepAwake::new(
                files[file].clone(),
                offset as u64,
                (part_rows * dim) as u64,
                KeepAwake::PERIOD,
                KeepAwake::WINDOW,
            );
            (None, Some(awake))
        };
        Ok(Self {
            maps,
            files: files.to_vec(),
            parts,
            part_rows,
            dim,
            scale,
            values: byte_values(scale),
            resident,
            awake,
        })
    }

    /// Whether the rows are in host memory ([`TablePlacement::Ram`]).
    pub fn in_ram(&self) -> bool {
        self.resident.is_some()
    }

    /// The table's rows.
    pub fn rows(&self) -> u64 {
        (self.parts.len() * self.part_rows) as u64
    }

    /// The table's per-tensor BF16 scale.
    pub fn scale(&self) -> u16 {
        self.scale
    }

    /// Row `id`'s E4M3 bytes.
    pub fn row(&self, id: u64) -> &[u8] {
        assert!(id < self.rows(), "row {id} of {}", self.rows());
        let (part, local) = (id as usize / self.part_rows, id as usize % self.part_rows);
        if let Some(resident) = &self.resident {
            return &resident[part][local * self.dim..][..self.dim];
        }
        let (file, offset) = self.parts[part];
        &self.maps[file][offset + local * self.dim..][..self.dim]
    }

    /// The BF16 bits of rows `ids` (from [`NgramHash::ids`]), concatenated in order: `dim` values
    /// a row, each `e4m3 * scale` rounded to BF16 as `transformers`' `FP8Embedding` computes it.
    ///
    /// Every row's read is issued first (`MADV_WILLNEED` starts it without waiting), so rows
    /// not in the page cache come from the SSD together rather than one fault after another: a
    /// cold step's 16 rows ~1.3 ms -> ~0.18 ms, a warm one ~22 -> ~31 us (`qwen4_host`,
    /// 2026-12-15). Each byte's value is looked up ([`byte_values`]), not computed.
    ///
    /// From [`Self::SPLIT_ROWS`] rows the work is split over [`Self::THREADS`] threads, each a
    /// share of the rows in order: on one thread a cold row's advice alone costs ~7.5 us (the
    /// page's allocation and its read's submission), so a 1,024-token chunk's 16,384 cold rows took
    /// ~180 ms on one thread and ~55 ms on eight (timed on the host, a budget NVMe 90% full).
    pub fn lookup(&self, ids: &[u64]) -> Vec<u16> {
        if let Some(awake) = &self.awake {
            awake.touch();
        }
        let mut out = vec![0u16; ids.len() * self.dim];
        if ids.len() < Self::SPLIT_ROWS {
            self.lookup_into(ids, &mut out);
            return out;
        }
        let per = ids.len().div_ceil(Self::THREADS);
        std::thread::scope(|scope| {
            for (ids, out) in ids.chunks(per).zip(out.chunks_mut(per * self.dim)) {
                scope.spawn(move || self.lookup_into(ids, out));
            }
        });
        out
    }

    /// Rows a lookup takes on one thread; from this many it is split ([`Self::lookup`]).
    pub const SPLIT_ROWS: usize = 1024;
    /// Threads a split lookup takes.
    pub const THREADS: usize = 8;

    /// [`Self::lookup`] on this thread, into `out` (`ids.len() * dim` values).
    fn lookup_into(&self, ids: &[u64], out: &mut [u16]) {
        // In RAM there is nothing to start: the rows are read below from memory.
        let mapped = if self.resident.is_none() { ids } else { &[] };
        for &id in mapped {
            assert!(id < self.rows(), "row {id} of {}", self.rows());
            let (part, local) = (id as usize / self.part_rows, id as usize % self.part_rows);
            let (file, offset) = self.parts[part];
            // Advice only: a refusal leaves the read below to fault the row in itself.
            let _ = self.maps[file].advise_range(
                memmap2::Advice::WillNeed,
                offset + local * self.dim,
                self.dim,
            );
        }
        for (&id, out) in ids.iter().zip(out.chunks_exact_mut(self.dim)) {
            for (o, &b) in out.iter_mut().zip(self.row(id)) {
                *o = self.values[b as usize];
            }
        }
    }

    /// The table's pages resident in the page cache, of all its pages (`mincore`).
    fn resident_pages(&self) -> std::io::Result<(usize, usize)> {
        let page = 4096;
        let (mut resident, mut total) = (0, 0);
        for &(file, offset) in &self.parts {
            let map = &self.maps[file];
            let start = offset / page * page;
            let end = offset + self.part_rows * self.dim;
            let pages = (end - start).div_ceil(page);
            let mut v = vec![0u8; pages];
            // SAFETY: `start..end` lies inside the live mapping and `v` has a byte a page.
            let rc = unsafe {
                libc::mincore(
                    map.as_ptr().add(start) as *mut libc::c_void,
                    end - start,
                    v.as_mut_ptr(),
                )
            };
            if rc != 0 {
                return Err(std::io::Error::last_os_error());
            }
            resident += v.iter().filter(|&&b| b & 1 == 1).count();
            total += pages;
        }
        Ok((resident, total))
    }
}

/// Where a model's n-gram rows come from: the checkpoint's table ([`NgramTable`]), or a
/// synthetic one for a model with random weights ([`SyntheticTable`]).
pub trait NgramRows: Send + Sync + std::fmt::Debug {
    /// The BF16 bits of rows `ids`, concatenated in order.
    fn lookup(&self, ids: &[u64]) -> Vec<u16>;

    /// A probe for cold lookups (`TT_PROBE_NGRAM_COLD`): drop the rows from the host's page cache
    /// so the next lookups read the SSD, as a served sequence's new n-grams do. Returns the
    /// table's resident pages before and after, of its pages; nothing for a table stored nowhere.
    fn probe_evict(&self) -> std::io::Result<Option<[usize; 3]>> {
        Ok(None)
    }

    /// Start bringing rows `ids` into the host's page cache and return at once: a prompt's rows,
    /// all known before its first chunk, read while the cards run its chunks, so each chunk's own
    /// lookup finds them there. Nothing for a table stored nowhere.
    fn prefetch(self: std::sync::Arc<Self>, ids: Vec<u64>) {
        let _ = ids;
    }
}

impl NgramRows for NgramTable {
    fn lookup(&self, ids: &[u64]) -> Vec<u16> {
        NgramTable::lookup(self, ids)
    }

    /// In four threads, each a share of the rows (a 56-token prompt's 896 cold rows: 42-62 ms
    /// chunk by chunk on the host, 13-20 ms in four threads, `qwen4_host`, 2026-12-15).
    fn prefetch(self: std::sync::Arc<Self>, ids: Vec<u64>) {
        const THREADS: usize = 4;
        if ids.is_empty() || self.in_ram() {
            return;
        }
        let per = ids.len().div_ceil(THREADS);
        let ids = std::sync::Arc::new(ids);
        for t in 0..ids.len().div_ceil(per) {
            let (table, ids) = (self.clone(), ids.clone());
            std::thread::spawn(move || {
                let part = &ids[t * per..((t + 1) * per).min(ids.len())];
                // Each thread on its own share, not split again (`NgramTable::lookup`).
                let mut out = vec![0u16; part.len() * table.dim];
                table.lookup_into(part, &mut out);
                std::hint::black_box(out);
            });
        }
    }

    fn probe_evict(&self) -> std::io::Result<Option<[usize; 3]>> {
        use std::os::fd::AsRawFd;
        if self.in_ram() {
            return Ok(None);
        }
        let (before, total) = self.resident_pages()?;
        let len = self.part_rows * self.dim;
        // Unmap the pages from this process first: the page cache keeps any page a process maps.
        for &(file, offset) in &self.parts {
            // SAFETY: `MADV_DONTNEED` on a read-only file mapping only drops this process's page
            // table entries; the next access faults the same bytes back in from the file.
            unsafe {
                self.maps[file].unchecked_advise_range(
                    memmap2::UncheckedAdvice::DontNeed,
                    offset,
                    len,
                )
            }?;
        }
        for (file, path) in self.files.iter().enumerate() {
            let f = std::fs::File::open(path)?;
            for &(_, offset) in self.parts.iter().filter(|p| p.0 == file) {
                // SAFETY: a valid descriptor and a range inside the file.
                let rc = unsafe {
                    libc::posix_fadvise(
                        f.as_raw_fd(),
                        offset as libc::off_t,
                        len as libc::off_t,
                        libc::POSIX_FADV_DONTNEED,
                    )
                };
                if rc != 0 {
                    return Err(std::io::Error::from_raw_os_error(rc));
                }
            }
        }
        let (after, _) = self.resident_pages()?;
        Ok(Some([before, after, total]))
    }
}

/// Memory [`TablePlacement::Ram`] leaves the host beyond the table: the model's other host
/// buffers, the build, and the rest of the machine.
const RAM_HEADROOM: u64 = 8 << 30;

/// Whether `path` lies on a rotational disk (`/sys/dev/block/<dev>/queue/rotational`, or its
/// parent's for a partition); nothing where sysfs doesn't say (a network or virtual filesystem).
fn on_rotational_disk(path: &Path) -> Option<bool> {
    use std::os::unix::fs::MetadataExt;
    let dev = std::fs::metadata(path).ok()?.dev();
    let (major, minor) = (libc::major(dev), libc::minor(dev));
    let block = PathBuf::from(format!("/sys/dev/block/{major}:{minor}"));
    let flag = std::fs::read_to_string(block.join("queue/rotational"))
        .or_else(|_| std::fs::read_to_string(block.join("../queue/rotational")))
        .ok()?;
    Some(flag.trim() == "1")
}

/// Each part's `len` bytes from its file, in host memory: in eight threads, each a share of the
/// parts, every part's pages then dropped from the page cache so the table isn't held twice.
fn read_parts(
    files: &[PathBuf],
    parts: &[(usize, usize)],
    len: usize,
) -> Result<Vec<Box<[u8]>>, LoadError> {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::FileExt;
    const THREADS: usize = 8;
    let per = parts.len().div_ceil(THREADS).max(1);
    let read = |&(file, offset): &(usize, usize)| -> Result<Box<[u8]>, String> {
        let path = &files[file];
        let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut bytes = vec![0u8; len].into_boxed_slice();
        f.read_exact_at(&mut bytes, offset as u64)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        // Advice only: a refusal leaves the pages to the page cache's own eviction.
        // SAFETY: a valid descriptor and a range inside the file.
        unsafe {
            libc::posix_fadvise(
                f.as_raw_fd(),
                offset as libc::off_t,
                len as libc::off_t,
                libc::POSIX_FADV_DONTNEED,
            )
        };
        Ok(bytes)
    };
    let chunks: Vec<Result<Vec<Box<[u8]>>, String>> = std::thread::scope(|scope| {
        let threads: Vec<_> = parts
            .chunks(per)
            .map(|share| scope.spawn(move || share.iter().map(read).collect()))
            .collect();
        threads
            .into_iter()
            .map(|t| {
                t.join()
                    .unwrap_or_else(|_| Err("a reading thread panicked".into()))
            })
            .collect()
    });
    let mut out = Vec::with_capacity(parts.len());
    for chunk in chunks {
        out.extend(chunk.map_err(LoadError::Store)?);
    }
    Ok(out)
}

/// A table of any number of rows of `dim` BF16 values, each a function of its row id and
/// `seed`, in `[-1, 1)`: the rows of a model with random weights, stored nowhere.
#[derive(Clone, Copy, Debug)]
pub struct SyntheticTable {
    pub dim: usize,
    pub seed: u64,
}

impl NgramRows for SyntheticTable {
    fn lookup(&self, ids: &[u64]) -> Vec<u16> {
        let mut out = Vec::with_capacity(ids.len() * self.dim);
        for &id in ids {
            for j in 0..self.dim as u64 {
                let r = splitmix64(self.seed ^ id.wrapping_mul(0x1000_0000_01b3).wrapping_add(j));
                let v = (r >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
                out.push(tt_isa::tile::fp32_to_bf16_round(v.to_bits()));
            }
        }
        out
    }
}

fn map(path: &Path) -> Result<memmap2::Mmap, LoadError> {
    if !path.exists() {
        return Err(LoadError::NotFetched(path.to_path_buf()));
    }
    let f = std::fs::File::open(path).map_err(|e| LoadError::Store(e.to_string()))?;
    // SAFETY: the pinned checkpoint is read-only and verified; nothing writes it while mapped.
    unsafe { memmap2::Mmap::map(&f) }.map_err(|e| LoadError::Store(e.to_string()))
}

/// Every E4M3 byte's BF16 value at `scale` ([`scaled_bf16`]), indexed by the byte.
pub(super) fn byte_values(scale: u16) -> Box<[u16; 256]> {
    Box::new(std::array::from_fn(|b| scaled_bf16(b as u8, scale)))
}
