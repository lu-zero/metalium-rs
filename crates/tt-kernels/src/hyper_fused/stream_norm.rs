//! The grouped norm's jobs, with a hyper-connection's write before it or alone, and the tail dealt
//! over all units.

use std::collections::HashMap;
use std::sync::Arc;

use tt_isa::dm::{op, TILE_SLOT};
use tt_isa::isa::Instruction;

use super::norm_kernels::{phase0_roles, phase1_roles, Inject};
use super::{pick_pow2_bw, read_run, write_tiles, WRITE_NORM_PROBE};
use crate::code::Loop;
use crate::graph::OpDesc;
use crate::l1::{Placed, Requirements};
use crate::sfpu::kernel::SfpuSemaphores;
use crate::tensor::{DramAlloc, DramTensor, Elem, Job, Result, Step, TensorError};

/// Tiles of a tail's piece: half a strip, so the pieces of a few deferred jobs deal evenly over
/// all units.
const TAIL_TILES: usize = 4;

/// What a tail is judged by, us (card 0, performance contract, `[1024 | 2048, 8192]` in 4 groups,
/// `step427_hyper_fused::probe_norm_tail_times`, 1798053482): a tile of the job a tail takes off
/// the busiest units, a tail's tile, and a tail's fixed cost.
const JOB_US: f64 = 4.0;
const TAIL_US: f64 = 3.0;
const TAIL_FIXED_US: f64 = 40.0;

/// Gate-only: the strips an extra unit defers ([`tail_strips`]), forced. `usize::MAX`: as chosen.
static TAIL_PROBE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);

/// Force how many Phase 1 strips each unit with one job more than the others leaves to the tail
/// ([`tail_strips`]; at most all it has; 0: no tail), or `None` for the choice. The results are the
/// same bits either way: for gates and timing.
#[doc(hidden)]
pub fn probe_norm_tail(strips: Option<usize>) {
    TAIL_PROBE.store(
        strips.unwrap_or(usize::MAX),
        std::sync::atomic::Ordering::Relaxed,
    );
}

static TAIL_WRONG_STATISTIC: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A negative control for gates: a tail reads the next tile row's or group's statistic in place of
/// its strip's own. **Results wrong.** Process-wide; never for real work.
#[doc(hidden)]
pub fn probe_norm_tail_wrong_statistic(on: bool) {
    TAIL_WRONG_STATISTIC.store(on, std::sync::atomic::Ordering::Relaxed);
}

static NORM_TAILS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many norms this process has built with a tail ([`NormTail`]): what a gate reads to know one
/// was.
pub fn norm_tails() -> u64 {
    NORM_TAILS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The Phase 1 strips that each unit with one job more than the others leaves undone, for a second
/// op over all units ([`stream_norm`]'s tail), where `items` jobs of `ht` tiles in strips of `bw`
/// go to `units` units. 0 where no unit has more than another, or the tail would not pay.
///
/// A job's sum of squares is a left fold in tile order, so its Phase 0 stays on one unit; its
/// Phase 1 is tile by tile. Of `r = items mod units` units with a job more, each keeps its Phase 0s
/// and drops Phase 1 strips until it ends with the others; the `r d` dropped strips are dealt over
/// all of them after a barrier.
pub(crate) fn tail_strips(items: usize, units: usize, ht: usize, bw: usize) -> usize {
    let units = units.max(1);
    let extra = items % units;
    if extra == 0 || ht == 0 {
        return 0;
    }
    let strips = ht.div_ceil(bw);
    let least = items / units;
    let most = (least + 1) * strips;
    let forced = TAIL_PROBE.load(std::sync::atomic::Ordering::Relaxed);
    if forced != usize::MAX {
        return forced.min(most);
    }
    // A quarter more than a job's Phase 1: the best of the strips timed at one and at two jobs a
    // unit. With no whole job a unit, a tail lost to its barrier.
    if least == 0 {
        return 0;
    }
    let d = (strips + strips.div_ceil(4)).min(most);
    let pieces = extra * d * bw.div_ceil(TAIL_TILES);
    let tail = TAIL_FIXED_US + (pieces.div_ceil(units) * bw.min(TAIL_TILES)) as f64 * TAIL_US;
    match tail < ht as f64 * JOB_US {
        true => d,
        false => 0,
    }
}

/// Strip width for rows of `ht` tiles: at most half a job, so that two strips are never one job's
/// only slots ([`stream_norm`]'s double buffering), and what the arena holds.
pub(super) fn strip_width(ht: usize, arena_len: u64) -> Option<usize> {
    let fixed = (ht + 2) as u64 * TILE_SLOT + 512;
    pick_pow2_bw((ht / 2).clamp(1, 8), fixed, 4 * TILE_SLOT, arena_len)
}

/// The deferred Phase 1 strips of a [`NormWork`], an op of its own behind the first: `stats` holds
/// the deferred jobs' statistics (tile `(tile row, group)`), and is the caller's to free once both
/// are queued.
pub struct NormTail {
    pub jobs: Vec<Job>,
    pub desc: OpDesc,
    pub stats: DramTensor,
    /// What the tail plans of L1 (the first op's plan), to note once the first is submitted
    /// (`crate::l1::note_planned`): a capture keeps it an op.
    pub(crate) planned: crate::l1::Planned,
}

/// The work [`stream_norm`] returns.
pub struct NormWork {
    /// `x + w y`, with a residual write.
    pub x_next: Option<DramTensor>,
    pub xn: DramTensor,
    pub jobs: Vec<Job>,
    pub desc: OpDesc,
    pub tail: Option<NormTail>,
}

/// The narrowest group, in tiles, that [`grouped_norm`] takes from
/// [`tensor::row_statistic_apply_grouped`]: several strips of the widest.
///
/// [`tensor::row_statistic_apply_grouped`]: crate::tensor::row_statistic_apply_grouped
const STREAMED_TILES: usize = 16;

/// Gate-only: whether grouped norms stream (1), never (2), or as chosen (0).
static STREAMED_PROBE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Force [`grouped_norm`] on or off for the grouped norms it can run, or `None` for the choice. The
/// same bits either way: for gates and timing.
#[doc(hidden)]
pub fn probe_grouped_streamed(on: Option<bool>) {
    let v = match on {
        None => 0,
        Some(true) => 1,
        Some(false) => 2,
    };
    STREAMED_PROBE.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// Whether a grouped RMSNorm whose jobs are whole groups of `ht` tiles runs as [`grouped_norm`].
pub(crate) fn grouped_norm_takes(ht: usize) -> bool {
    let wide = match STREAMED_PROBE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => ht >= STREAMED_TILES,
    };
    wide && strip_width(ht, crate::l1::arena().len()).is_some()
}

/// Fused L1-resident `x_next = x + w_s * y`, `xn = norm(x_next) * scale` across all tile rows
/// and streams ([`stream_norm`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn hyper_write_norm(
    alloc: &mut DramAlloc,
    x: &DramTensor,
    y: &DramTensor,
    w: &DramTensor,
    scale: &DramTensor,
    streams: usize,
    eps: f32,
    units: usize,
) -> Result<NormWork> {
    x.expect("hyper_write_norm x", Elem::F32)?;
    y.expect("hyper_write_norm y", Elem::F32)?;
    w.expect("hyper_write_norm w", Elem::F32)?;
    scale.expect("hyper_write_norm scale", Elem::F32)?;

    let (t_rows, width) = (x.rows, x.cols);
    if streams == 0
        || streams > 32
        || width == 0
        || width % streams != 0
        || (width / streams) % 32 != 0
        || y.rows != t_rows
        || y.cols != width / streams
        || w.rows != t_rows
        || w.cols != streams
        || scale.rows != 1
        || scale.cols != width
    {
        return Err(TensorError::Shape(format!(
            "hyper_write_norm shape mismatch: x=[{t_rows},{width}] y=[{},{}] w=[{},{}] scale=[{},{}] S={streams}",
            y.rows, y.cols, w.rows, w.cols, scale.rows, scale.cols
        )));
    }
    stream_norm(alloc, x, Some((y, w)), scale, streams, eps, units)
}

/// The grouped RMSNorm of `x` (`groups` groups of whole tiles a row) times `scale` (`[1, cols]`):
/// bit for bit [`tensor::row_statistic_apply_grouped`], its strips streamed as
/// [`hyper_write_norm`]'s and its uneven jobs' ends dealt over all units ([`stream_norm`]).
///
/// [`tensor::row_statistic_apply_grouped`]: crate::tensor::row_statistic_apply_grouped
pub(crate) fn grouped_norm(
    alloc: &mut DramAlloc,
    x: &DramTensor,
    scale: &DramTensor,
    groups: usize,
    eps: f32,
    units: usize,
) -> Result<NormWork> {
    x.expect("a grouped norm's rows", Elem::F32)?;
    scale.expect("a grouped norm's scale", Elem::F32)?;
    if groups == 0
        || x.cols % groups != 0
        || (x.cols / groups) % 32 != 0
        || x.cols == 0
        || scale.rows != 1
        || scale.cols != x.cols
    {
        return Err(TensorError::Shape(format!(
            "a streamed grouped norm of [{}, {}] in {groups} groups, scale [{}, {}]",
            x.rows, x.cols, scale.rows, scale.cols
        )));
    }
    stream_norm(alloc, x, None, scale, groups, eps, units)
}

/// `xn = norm(z) * scale` by group, `z` either `x` or, with `write` (`y`, `w`), `x + w_s y`, which
/// it also writes. A job is a (tile row, group) and goes strip by strip: Phase 0 reads a strip
/// (and makes and writes `z`'s), leaves it in L1 and adds its squares to the row's sum in `Dst`,
/// in tile order; its last strip makes the statistic. Phase 1 divides and scales the strips where
/// they lie. The strips are double-buffered: B reads the next while the cores work on one.
///
/// Jobs go `items / units` to a unit, and one more to `items % units` of them. Those leave their
/// last Phase 1 strips ([`tail_strips`]) to the work's `tail`, a second op that reads `z` and the
/// statistics back and deals the strips over every unit. Every tile's arithmetic and every sum's
/// order are the same with a tail or without.
fn stream_norm(
    alloc: &mut DramAlloc,
    x: &DramTensor,
    write: Option<(&DramTensor, &DramTensor)>,
    scale: &DramTensor,
    groups: usize,
    eps: f32,
    units: usize,
) -> Result<NormWork> {
    let (t_rows, width) = (x.rows, x.cols);
    let h_cols = width / groups;
    let ht = h_cols / 32;
    let mt = t_rows.div_ceil(32);

    let arena = crate::l1::arena();
    let bw = strip_width(ht, arena.len()).ok_or_else(|| {
        TensorError::Shape(format!(
            "a streamed norm: {h_cols} columns do not fit the {}-byte arena",
            arena.len()
        ))
    })?;
    let strips = ht.div_ceil(bw);
    // Two strips in flight, on alternating slots; a job of one strip has no other to alternate
    // with (its row, weight and statistic slots are the next job's).
    let buffers = if strips > 1 { 2 } else { 1 };

    let mut req = Requirements::new(1);
    let x_r = req.scratch("hc_wn x_buf", ht as u64 * TILE_SLOT, 64, 0..1);
    let ring = buffers * bw as u64 * TILE_SLOT;
    let y_r = req.scratch("hc_wn y_ring", ring, 64, 0..1);
    let w_r = req.scratch("hc_wn w_slot", TILE_SLOT, 64, 0..1);
    let stat_r = req.scratch("hc_wn stat_slot", TILE_SLOT, 64, 0..1);
    let out_r = req.scratch("hc_wn out_ring", ring, 64, 0..1);
    let unpacked = req.semaphore("hc_wn unpacked", 0, 0..1);
    let computed = req.semaphore("hc_wn computed", 0, 0..1);
    let free = req.semaphore("hc_wn free", 1, 0..1);
    let plan = req
        .plan(arena)
        .map_err(|e| TensorError::Shape(format!("a streamed norm's L1 plan: {e}")))?;
    let [x_buf, y_ring, w_slot, stat_slot, out_ring] =
        [x_r, y_r, w_r, stat_r, out_r].map(|b| plan.addr(b));
    let sems = SfpuSemaphores {
        unpacked: plan.semaphore(unpacked),
        computed: plan.semaphore(computed),
        free: plan.semaphore(free),
    };
    let init = vec![
        (sems.unpacked, 0, 15),
        (sems.computed, 0, 15),
        (sems.free, 1, 15),
    ];
    let _ = Placed::new(Arc::new(req), plan, 0);
    let half_of = |batch: usize| (strips > 1).then_some((batch % 2) as u8);
    let slot = |base: u64, batch: usize| base + (batch as u64 % buffers) * bw as u64 * TILE_SLOT;

    let probe = match write {
        Some(_) => WRITE_NORM_PROBE.load(std::sync::atomic::Ordering::Relaxed),
        None => 0,
    };
    let skip_w = probe & 1 != 0;
    let skip_scale = probe & 2 != 0;

    // Role programs, one a distinct strip: `(weight column, first tile, tiles, live rows of the
    // statistic made, slots)`, most jobs' alike; and Phase 1's by the addresses they name.
    type CachedRoles = (Arc<[Vec<Instruction>; 3]>, Arc<[Vec<Loop>; 3]>);
    type P0Key = (u32, usize, usize, Option<u32>, u64);
    let mut p0_cache: HashMap<P0Key, CachedRoles> = HashMap::new();
    let mut p1_cache: HashMap<([u64; 4], usize), CachedRoles> = HashMap::new();
    let mut phase1 = |at: [u64; 4], cols: usize| -> Result<CachedRoles> {
        if let Some(v) = p1_cache.get(&(at, cols)) {
            return Ok(v.clone());
        }
        let [x_at, scale_at, stat_at, out_at] = at;
        let (r, l) = phase1_roles(x_at, scale_at, stat_at, out_at, cols, sems, skip_scale)?;
        let made = (Arc::new(r), Arc::new(l));
        p1_cache.insert((at, cols), made.clone());
        Ok(made)
    };
    let kernel = |(roles, loops): CachedRoles, batch: usize| Step::Kernel {
        roles,
        init: init.clone(),
        mop: Box::new([None; 3]),
        loops,
        half: half_of(batch),
    };

    let items = mt * groups;
    let all = units.max(1);
    let deferred = tail_strips(items, all, ht, bw);
    let least = items / all;
    let units = all.min(items);

    let mut make = |rows: usize, cols: usize| DramTensor::alloc_elem(alloc, rows, cols, Elem::F32);
    let x_next = match write {
        Some(_) => Some(make(t_rows, width)?),
        None => None,
    };
    let xn = make(t_rows, width)?;
    let stats = match deferred {
        0 => None,
        _ => Some(make(32 * mt, 32 * groups)?),
    };
    let z = x_next.as_ref().unwrap_or(x);
    let [x_ct, sc_ct] = [x.grid()[1], scale.grid()[1]];
    debug_assert!(sc_ct >= groups * ht);

    let result = (|| -> Result<(Vec<Job>, Vec<Job>)> {
        // Consecutive tile rows of a group go to one unit, so its Phase 0 programs repeat.
        let mut per_unit: Vec<Vec<usize>> = vec![Vec::new(); units];
        for item in 0..items {
            per_unit[item * units / items].push(item);
        }
        let mut jobs: Vec<Job> = Vec::with_capacity(units);
        // `(tile row, group, first tile, tiles)`.
        let mut left: Vec<[usize; 4]> = Vec::new();
        for mine in per_unit {
            let mut keep = mine.len() * strips - if mine.len() > least { deferred } else { 0 };
            let mut job: Job = Vec::new();
            let mut batch = 0;
            for item in mine {
                let (s, tr) = (item / mt, item % mt);
                let live_rows = (t_rows - tr * 32).min(32) as u32;
                let kept = keep.min(strips);
                keep -= kept;

                // Phase 0: the strips into `x_buf` (and `x_next`), the statistic into its slot.
                for strip in 0..strips {
                    let j0 = strip * bw;
                    let cols = bw.min(ht - j0);
                    let first = strip == 0;
                    let fin = (strip + 1 == strips).then_some((h_cols, eps, live_rows));
                    let x_at = x_buf + j0 as u64 * TILE_SLOT;
                    let inject = write.map(|_| Inject {
                        y_at: slot(y_ring, batch),
                        w_at: w_slot,
                        stream: s as u32,
                    });
                    let key = (
                        if first && write.is_some() {
                            s as u32
                        } else {
                            u32::MAX
                        },
                        j0,
                        cols,
                        fin.map(|_| live_rows),
                        inject.map_or(0, |i| i.y_at),
                    );
                    let roles = match p0_cache.get(&key) {
                        Some(v) => v.clone(),
                        None => {
                            let (r, l) = phase0_roles(
                                x_at, inject, stat_slot, cols, first, fin, sems, skip_w,
                            )?;
                            let made = (Arc::new(r), Arc::new(l));
                            p0_cache.insert(key, made.clone());
                            made
                        }
                    };
                    let mut gather = Vec::new();
                    if let (true, Some((_, w))) = (first, write) {
                        let wt = w.tile(tr, 0);
                        gather.push([
                            op::READ,
                            wt.channel().index() as u32,
                            0,
                            wt.offset() as u32,
                            w_slot as u32,
                            wt.len() as u32,
                            0,
                            0,
                        ]);
                    }
                    gather.extend(read_run(x, tr * x_ct + s * ht + j0, cols, x_at));
                    if let (Some((y, _)), Some(i)) = (write, inject) {
                        gather.extend(read_run(y, tr * y.grid()[1] + j0, cols, i.y_at));
                    }
                    let mut scatter = match &x_next {
                        Some(t) => write_tiles(t, tr, s * ht + j0, cols, x_at),
                        None => Vec::new(),
                    };
                    if let (true, true, Some(t)) = (fin.is_some(), kept < strips, &stats) {
                        scatter.extend(write_tiles(t, tr, s, 1, stat_slot));
                    }
                    job.push(Step::List {
                        what: match write {
                            Some(_) => "hc_wn p0 read",
                            None => "grouped norm p0 read",
                        },
                        entries: gather,
                    });
                    job.push(kernel(roles, batch));
                    job.push(Step::List {
                        what: "hc_wn p0 write x_next",
                        entries: scatter,
                    });
                    batch += 1;
                }

                // Phase 1: the strips kept, from `x_buf` and the statistic's slot. The job's last
                // strips: the next job's first is read into its first slots while the kernel
                // before runs.
                for strip in 0..strips {
                    let j0 = strip * bw;
                    let cols = bw.min(ht - j0);
                    if strip < strips - kept {
                        left.extend(
                            (0..cols)
                                .step_by(TAIL_TILES)
                                .map(|j| [tr, s, j0 + j, TAIL_TILES.min(cols - j)]),
                        );
                        continue;
                    }
                    let (scale_at, out_at) = (slot(y_ring, batch), slot(out_ring, batch));
                    let x_at = x_buf + j0 as u64 * TILE_SLOT;
                    job.push(Step::List {
                        what: "hc_wn p1 read scale",
                        entries: read_run(scale, s * ht + j0, cols, scale_at),
                    });
                    job.push(kernel(
                        phase1([x_at, scale_at, stat_slot, out_at], cols)?,
                        batch,
                    ));
                    job.push(Step::List {
                        what: "hc_wn p1 write xn",
                        entries: write_tiles(&xn, tr, s * ht + j0, cols, out_at),
                    });
                    batch += 1;
                }
            }
            jobs.push(job);
        }

        // The tail: the strips left, in pieces, in runs over every unit.
        let Some(stats) = &stats else {
            return Ok((jobs, Vec::new()));
        };
        NORM_TAILS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let wrong = TAIL_WRONG_STATISTIC.load(std::sync::atomic::Ordering::Relaxed);
        let width = all.min(left.len()).max(1);
        let mut tail: Vec<Job> = vec![Vec::new(); width];
        for (n, &[tr, s, j, cols]) in left.iter().enumerate() {
            let job = &mut tail[n * width / left.len()];
            let batch = job.len() / 3;
            let (x_at, scale_at, out_at) = (
                slot(x_buf, batch),
                slot(y_ring, batch),
                slot(out_ring, batch),
            );
            // The weight's slot is the second statistic's.
            let stat_at = if batch as u64 % buffers == 0 {
                stat_slot
            } else {
                w_slot
            };
            let mut gather = read_run(z, tr * x_ct + s * ht + j, cols, x_at);
            let of = match wrong {
                true => {
                    left[(n + 1..left.len())
                        .chain(0..n)
                        .find(|&m| left[m][..2] != [tr, s])
                        .unwrap_or(n)]
                }
                false => left[n],
            };
            gather.extend(read_run(stats, of[0] * stats.grid()[1] + of[1], 1, stat_at));
            gather.extend(read_run(scale, s * ht + j, cols, scale_at));
            job.push(Step::List {
                what: "hc_wn tail read",
                entries: gather,
            });
            job.push(kernel(
                phase1([x_at, scale_at, stat_at, out_at], cols)?,
                batch,
            ));
            job.push(Step::List {
                what: "hc_wn tail write xn",
                entries: write_tiles(&xn, tr, s * ht + j, cols, out_at),
            });
        }
        Ok((jobs, tail))
    })();
    let (jobs, tail) = result?;

    let name = match write {
        Some(_) => "hyper_write_norm",
        None => "grouped_norm",
    };
    let desc = OpDesc::new(
        name,
        [x].into_iter()
            .chain(write.into_iter().flat_map(|(y, w)| [y, w]))
            .chain([scale]),
        x_next.iter().chain([&xn]).chain(&stats),
    );
    let tail = stats.map(|stats| NormTail {
        jobs: tail,
        desc: OpDesc::new("norm_tail", [z, &stats, scale], [&xn]),
        stats,
        planned: crate::l1::planned(),
    });
    Ok(NormWork {
        x_next,
        xn,
        jobs,
        desc,
        tail,
    })
}
