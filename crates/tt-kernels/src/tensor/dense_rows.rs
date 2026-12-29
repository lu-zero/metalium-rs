//! Rows moved between tiles and dense slots.

use tt_isa::dm::{record, TILE_DATA, TILE_SLOT};

use super::error::{Result, TensorError};
use super::work::{runs, staging, Job, Step, TransferBatch};
use super::{DramTensor, Elem};

/// The most live rows a dense form carries ([`rows_to_dense`]):
/// at 16 a tile's rows 0..16 of faces 0 and 1 are already half its bytes,
/// so past it whole tiles are sent (a prompt chunk's 32 rows fill them).
pub const DENSE_ROWS_MAX: usize = 16;

/// The rows a dense form of `m` live rows carries: `m` rounded up to a power of two, so a tile's
/// share (`128 m'` bytes of FP32: its faces 0 and 1, rows `0..m'`) divides a slot's 4,096 data
/// bytes and never straddles two slots. `None` for 0 or past [`DENSE_ROWS_MAX`].
pub fn dense_rows(m: usize) -> Option<usize> {
    (1..=DENSE_ROWS_MAX)
        .contains(&m)
        .then(|| m.next_power_of_two())
}

/// The slots the dense form of an FP32 `[m, n]` takes ([`rows_to_dense`]): `ceil(n / 32)` tiles'
/// shares of `128 m'` bytes, end to end. `None` where [`dense_rows`] is.
pub fn dense_slots(m: usize, n: usize) -> Option<usize> {
    let r = dense_rows(m)?;
    Some((n.div_ceil(32) * 128 * r).div_ceil(4096))
}

static DENSE_SKEW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DENSE_FIRST_ROW: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// A negative control for the dense form: [`rows_from_dense`] reads every share `bytes` late (a
/// multiple of 16: the mover's smallest shift, a write's congruence; a one-element shift of 4
/// bytes is refused by its alignment check). **Results wrong.** Process-wide; never for real work.
#[doc(hidden)]
pub fn probe_dense_skew(bytes: u64) {
    DENSE_SKEW.store(bytes, std::sync::atomic::Ordering::Relaxed);
}

/// A negative control for the dense form: [`rows_to_dense`] takes each tile's rows from `row` on
/// (another batch index's row in place of row 0's). **Results wrong.** Process-wide; never for
/// real work.
#[doc(hidden)]
pub fn probe_dense_first_row(row: usize) {
    DENSE_FIRST_ROW.store(row, std::sync::atomic::Ordering::Relaxed);
}

/// Where tile `kk`'s face `h` rows lie in a dense form of `r` rows a tile: the slot, and the byte
/// within it (past the slot's header).
fn dense_at(kk: usize, h: usize, r: usize) -> (usize, u64) {
    let p = (kk * 2 + h) * 64 * r;
    (p / 4096, TILE_DATA + (p % 4096) as u64)
}

/// The checks both directions share: `t` an FP32 `[m, n]` of one tile row, interleaved (a view of
/// one is), `m` at most [`DENSE_ROWS_MAX`]; `dense` FP32, one tile row, interleaved, at least
/// [`dense_slots`] tiles. Returns the rows a tile's share carries and `t`'s tile columns.
fn dense_check(t: &DramTensor, dense: &DramTensor, what: &str) -> Result<(usize, usize)> {
    let refuse = |why: String| {
        Err(TensorError::Shape(format!(
            "{what} of [{}, {}] ({:?}) through [{}, {}] ({:?}): {why}",
            t.rows, t.cols, t.elem, dense.rows, dense.cols, dense.elem
        )))
    };
    if t.elem != Elem::F32 || dense.elem != Elem::F32 {
        return refuse("FP32 only (a row-parallel product's partials)".into());
    }
    let Some(r) = dense_rows(t.rows) else {
        return refuse(format!(
            "1 to {DENSE_ROWS_MAX} rows (more fill half a tile: send whole tiles)"
        ));
    };
    if t.placement.by_column.is_some() || dense.placement.by_column.is_some() {
        return refuse("a tensor laid by column".into());
    }
    if dense.rows > 32 || t.rows > 32 {
        return refuse("more than one tile row".into());
    }
    let need = dense_slots(t.rows, t.cols).expect("checked");
    if dense.grid()[1] < need {
        return refuse(format!("the dense form needs {need} slots"));
    }
    Ok((r, t.cols.div_ceil(32)))
}

/// Tiles a dense move's batch takes: two shares a tile, in a staging run of at most 32 slots.
const DENSE_GROUP: usize = 64;

/// The jobs of `t`'s rows into a dense form:
/// tile `kk`'s rows `0..m'` of faces 0 and 1 (two reads of `64 m'` bytes) end to end at byte
/// `128 m' kk` of `dense` ([`dense_at`]; one write a tile). Data movement only (B reads, NC
/// writes, no kernel), so bit for bit; rows past `t`'s live ones are moved as they lie. A decode
/// row's partial of `[1, 2048]` FP32, 256 KiB of whole tiles, is 8 KiB (2 slots) this way.
pub fn rows_to_dense_jobs(t: &DramTensor, dense: &DramTensor, units: usize) -> Result<Vec<Job>> {
    let (_, nt) = dense_check(t, dense, "a dense form")?;
    runs(nt, units, DENSE_GROUP)
        .into_iter()
        .map(|run| dense_pack_steps(t, dense, &run.collect::<Vec<_>>()))
        .collect()
}

/// The steps that pack tiles `tiles` of `t` (at most [`DENSE_GROUP`]) into `dense`: one
/// transfer, two reads and one write a tile ([`rows_to_dense_jobs`]).
fn dense_pack_steps(t: &DramTensor, dense: &DramTensor, tiles: &[usize]) -> Result<Vec<Step>> {
    use tt_isa::dm::op;
    let (r, _) = dense_check(t, dense, "a dense form")?;
    let first = DENSE_FIRST_ROW.load(std::sync::atomic::Ordering::Relaxed);
    if first + r > 16 {
        return Err(TensorError::Shape(format!(
            "a dense form from row {first}: past a face"
        )));
    }
    let piece = 64 * r;
    let stage = staging(
        "dense rows",
        (16 + DENSE_GROUP * 2 * piece).div_ceil(TILE_SLOT as usize),
    )? + TILE_DATA;
    let (mut read, mut write) = (Vec::new(), Vec::new());
    for (q, &kk) in tiles.iter().enumerate() {
        let src = t.tile(0, kk);
        let at = stage + (q * 2 * piece) as u64;
        for h in 0..2u64 {
            read.push([
                op::READ,
                src.channel().index() as u32,
                (kk % tt_isa::dram::PORTS as usize) as u32,
                (src.offset() + TILE_DATA + h * 1024 + first as u64 * 64) as u32,
                (at + h * piece as u64) as u32,
                piece as u32,
                0,
                0,
            ]);
        }
        let (s, off) = dense_at(kk, 0, r);
        let dst = dense.tile(0, s);
        write.push([
            op::WRITE,
            dst.channel().index() as u32,
            0,
            (dst.offset() + off) as u32,
            at as u32,
            (2 * piece) as u32,
            0,
            0,
        ]);
    }
    Ok(vec![Step::Transfer {
        what: "dense rows",
        depth: 1,
        batches: vec![TransferBatch { read, write }],
    }])
}

static DENSE_MISDEAL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A control for the dense form dealt as its product (`Session::matmul_dram_half_dense`): each
/// tile packed by the job after its writer's (another unit), so the barrier between the product
/// and the pack is needed, and kept. Bit for bit the same; process-wide; for gates.
#[doc(hidden)]
pub fn probe_dense_misdeal(on: bool) {
    DENSE_MISDEAL.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Which of `jobs` writes each tile of `t` (one tile row): the job whose moves (its lists'
/// entries and records as the movers expand them, its transfers' writes) write the tile's first
/// datum. `None` where a tile is written by no job or by two.
pub fn tile_writers(jobs: &[Job], t: &DramTensor) -> Option<Vec<usize>> {
    use tt_isa::dm::op;
    let nt = t.grid()[1];
    let at: Vec<(u32, u64)> = (0..nt)
        .map(|kk| {
            let s = t.tile(0, kk);
            (s.channel().index() as u32, s.offset() + TILE_DATA)
        })
        .collect();
    let mut writer: Vec<Option<usize>> = vec![None; nt];
    for (j, job) in jobs.iter().enumerate() {
        let mut writes: Vec<(u32, u64, u64)> = Vec::new();
        let mut note = |w: [u32; 8]| {
            if w[0] == op::WRITE {
                writes.push((w[1], u64::from(w[3]), u64::from(w[3]) + u64::from(w[5])));
            }
        };
        for step in job {
            match step {
                Step::List { entries, .. } => {
                    let mut i = 0;
                    while i < entries.len() {
                        let n = record::len(entries[i][0]).max(1);
                        if record::is_record(entries[i][0]) {
                            let rec = entries.get(i..i + n)?;
                            record::expand(rec, |w| {
                                note(w);
                                Ok(())
                            })
                            .ok()?;
                        } else {
                            note(entries[i]);
                        }
                        i += n;
                    }
                }
                Step::Transfer { batches, .. } => {
                    for b in batches {
                        b.write.iter().for_each(|&w| note(w));
                    }
                }
                Step::Kernel { .. } => {}
            }
        }
        for (kk, &(ch, a)) in at.iter().enumerate() {
            if writes
                .iter()
                .any(|&(c, lo, hi)| c == ch && lo <= a && a < hi)
            {
                match writer[kk] {
                    Some(p) if p != j => return None,
                    _ => writer[kk] = Some(j),
                }
            }
        }
    }
    writer.into_iter().collect()
}

/// [`rows_to_dense_jobs`] dealt by `writers` (each tile's job, [`tile_writers`]): job `j` of the
/// `jobs` returned packs the tiles job `j` of the product wrote, in order (a job with none is
/// empty), so a session running both on the same spread packs each tile on its writer's unit.
pub fn rows_to_dense_dealt_jobs(
    t: &DramTensor,
    dense: &DramTensor,
    writers: &[usize],
    jobs: usize,
) -> Result<Vec<Job>> {
    let (_, nt) = dense_check(t, dense, "a dense form")?;
    if writers.len() != nt || writers.iter().any(|&j| j >= jobs) {
        return Err(TensorError::Shape(format!(
            "a dense form dealt by {} writers over {jobs} jobs, of {nt} tiles",
            writers.len()
        )));
    }
    let shift = usize::from(DENSE_MISDEAL.load(std::sync::atomic::Ordering::Relaxed));
    let mut out: Vec<Job> = vec![Vec::new(); jobs];
    for (j, job) in out.iter_mut().enumerate() {
        let tiles: Vec<usize> = (0..nt)
            .filter(|&kk| (writers[kk] + shift) % jobs == j)
            .collect();
        for group in tiles.chunks(DENSE_GROUP) {
            job.extend(dense_pack_steps(t, dense, group)?);
        }
    }
    Ok(out)
}

/// The jobs of a dense form ([`rows_to_dense_jobs`]) back into `into`'s rows (`[m, n]`, the shape
/// it was made from): each tile's share read (one read) and its faces 0 and 1 rows `0..m'` written
/// in place (two writes). `into`'s other rows are left as they were.
pub fn rows_from_dense_jobs(
    dense: &DramTensor,
    into: &DramTensor,
    units: usize,
) -> Result<Vec<Job>> {
    use tt_isa::dm::op;
    let (r, nt) = dense_check(into, dense, "rows from a dense form")?;
    let skew = DENSE_SKEW.load(std::sync::atomic::Ordering::Relaxed);
    let piece = 64 * r;
    let stage = staging(
        "dense rows",
        (16 + skew as usize + DENSE_GROUP * 2 * piece).div_ceil(TILE_SLOT as usize),
    )? + TILE_DATA;
    Ok(runs(nt, units, DENSE_GROUP)
        .into_iter()
        .map(|run| {
            let (mut read, mut write) = (Vec::new(), Vec::new());
            for (q, kk) in run.enumerate() {
                let at = stage + skew + (q * 2 * piece) as u64;
                let (s, off) = dense_at(kk, 0, r);
                let src = dense.tile(0, s);
                read.push([
                    op::READ,
                    src.channel().index() as u32,
                    (kk % tt_isa::dram::PORTS as usize) as u32,
                    (src.offset() + off + skew) as u32,
                    at as u32,
                    (2 * piece) as u32,
                    0,
                    0,
                ]);
                let dst = into.tile(0, kk);
                for h in 0..2u64 {
                    write.push([
                        op::WRITE,
                        dst.channel().index() as u32,
                        0,
                        (dst.offset() + TILE_DATA + h * 1024) as u32,
                        (at + h * piece as u64) as u32,
                        piece as u32,
                        0,
                        0,
                    ]);
                }
            }
            vec![Step::Transfer {
                what: "rows from dense",
                depth: 1,
                batches: vec![TransferBatch { read, write }],
            }]
        })
        .collect())
}
