//! Where a job's tiles lie in L1, which problems fit, and how heads are dealt into jobs.

use tt_isa::dm::TILE_SLOT;
use tt_isa::format::TileFormat;
use tt_isa::tile::L1Format;

use super::Softmax;
use crate::matmul::{self, SrcRoute, Staging};
use crate::sfpu::kernel as sk;
use crate::sfpu::reduce;
use crate::tensor::Elem;

/// Most row writes a job's last block may hold: two 64-byte face rows a row and output tile, for
/// the result and for its packed twin.
const MAX_ROW_WRITES: usize = 128;

/// The slots of one job, in the data arena.
#[derive(Copy, Clone, Debug)]
pub(super) struct Slots {
    pub(super) q: u64,
    pub(super) k: u64,
    pub(super) mask: u64,
    pub(super) s: u64,
    pub(super) t: u64,
    pub(super) max: u64,
    pub(super) sum: u64,
    pub(super) v: u64,
    pub(super) o: u64,
    /// [`Softmax::BiasSink`] only (else 0): the bias's `nt` tiles, the sink's column, `max < sink`,
    /// the row's `top`, `exp(sink - top)`.
    pub(super) bias: u64,
    pub(super) sink: u64,
    pub(super) lt: u64,
    pub(super) top: u64,
    pub(super) se: u64,
    /// [`Softmax::Online`] only (else 0): the running `O` (`g dvt` tiles), `L` and `M` (`g` each),
    /// in two parities (a block's combine reads one and writes the other), and two `g`-tile
    /// scratch columns. `lt`, `top` and `se` are `g` tiles each there: `M < m_b`, `a` and `c`.
    pub(super) os: [u64; 2],
    pub(super) ls: [u64; 2],
    pub(super) mm: [u64; 2],
    pub(super) x1: u64,
    pub(super) y1: u64,
}

/// The L1 bytes a job of `g` heads of `[kt, nt, dvt]` tiles takes: each head's `q` tile row,
/// keys, two score buffers, maximum and sum, values and output, and the one mask; the keys and
/// values at `kv_slot` bytes a tile (their format's slot: half an FP32 tile's for BF16), the rest
/// FP32. A [`Softmax::BiasSink`] job (one head) takes `nt + 4` tiles more.
pub(super) fn bytes_needed(
    [kt, nt, dvt]: [usize; 3],
    g: usize,
    kv_slot: u64,
    softmax: Softmax,
) -> u64 {
    if let Softmax::Online { .. } = softmax {
        // A head's queries, two score runs, maximum and sum, `o_b`, the state's two parities of
        // `O`, `L` and `M`, `M < m_b`, `a`, `c` and two scratch columns; one mask run and one
        // block of keys and values for every head.
        return (g * (kt + 2 * nt + 3 * dvt + 11) + nt) as u64 * TILE_SLOT
            + (kt * nt + nt * dvt) as u64 * kv_slot;
    }
    let extra = match softmax {
        Softmax::Clamped => 0,
        Softmax::BiasSink | Softmax::BiasPartials { .. } => g * (nt + 4),
        Softmax::Online { .. } => 0,
    };
    (g * (kt + 2 * nt + 2 + dvt) + nt + extra) as u64 * TILE_SLOT
        + (g * (kt * nt + nt * dvt)) as u64 * kv_slot
}

pub(super) fn slot_at(base: u64, n: usize) -> u64 {
    base + n as u64 * TILE_SLOT
}

/// Each head's slots run one after another in each of [`Slots`]' regions: head `i`'s first `q`
/// tile at `q + i kt` slots, its keys at `k + i kt nt` (`kv_slot`s), its scores at `s + i nt`, its
/// maximum at `max + i`, its values at `v + i nt dvt`, its output at `o + i dvt`. One head's
/// layout is the layout of a job of one. The mask comes first, at the arena's base whatever `g`
/// is, so a unit's later jobs find it where its first job read it ([`attention_rows`]).
///
/// [`attention_rows`]: super::attention_rows
pub(super) fn plan_slots(
    tiles: [usize; 3],
    g: usize,
    kv_slot: u64,
    softmax: Softmax,
) -> Option<Slots> {
    let [kt, nt, dvt] = tiles;
    let arena = crate::l1::arena();
    let online = matches!(softmax, Softmax::Online { .. });
    let sinks = softmax != Softmax::Clamped && !online;
    if g == 0 || (sinks && g != 1) || bytes_needed(tiles, g, kv_slot, softmax) > arena.len() {
        return None;
    }
    if online {
        // The mask first, as every job's; the keys and values one block for all `g` heads.
        let mut at = arena.base;
        let mut take = |n: usize, slot: u64| {
            let here = at;
            at += n as u64 * slot;
            here
        };
        let mask = take(nt, TILE_SLOT);
        let q = take(g * kt, TILE_SLOT);
        let k = take(kt * nt, kv_slot);
        let s = take(g * nt, TILE_SLOT);
        let t = take(g * nt, TILE_SLOT);
        let max = take(g, TILE_SLOT);
        let sum = take(g, TILE_SLOT);
        let v = take(nt * dvt, kv_slot);
        let o = take(g * dvt, TILE_SLOT);
        let os = [take(g * dvt, TILE_SLOT), take(g * dvt, TILE_SLOT)];
        let ls = [take(g, TILE_SLOT), take(g, TILE_SLOT)];
        let mm = [take(g, TILE_SLOT), take(g, TILE_SLOT)];
        let (lt, top, se) = (take(g, TILE_SLOT), take(g, TILE_SLOT), take(g, TILE_SLOT));
        let (x1, y1) = (take(g, TILE_SLOT), take(g, TILE_SLOT));
        return Some(Slots {
            q,
            k,
            mask,
            s,
            t,
            max,
            sum,
            v,
            o,
            bias: 0,
            sink: 0,
            lt,
            top,
            se,
            os,
            ls,
            mm,
            x1,
            y1,
        });
    }
    let mut at = arena.base;
    let mut take = |n: usize, slot: u64| {
        let here = at;
        at += n as u64 * slot;
        here
    };
    let mask = take(nt, TILE_SLOT);
    let q = take(g * kt, TILE_SLOT);
    let k = take(g * kt * nt, kv_slot);
    let s = take(g * nt, TILE_SLOT);
    let t = take(g * nt, TILE_SLOT);
    let max = take(g, TILE_SLOT);
    let sum = take(g, TILE_SLOT);
    let v = take(g * nt * dvt, kv_slot);
    let o = take(g * dvt, TILE_SLOT);
    let mut extra = |n: usize| if sinks { take(n, TILE_SLOT) } else { 0 };
    Some(Slots {
        q,
        k,
        mask,
        s,
        t,
        max,
        sum,
        v,
        o,
        bias: extra(nt),
        sink: extra(1),
        lt: extra(1),
        top: extra(1),
        se: extra(1),
        os: [0; 2],
        ls: [0; 2],
        mm: [0; 2],
        x1: 0,
        y1: 0,
    })
}

/// The route of a job over keys and values of `kv` (F32 or BF16) and its `kv_slot`: TF32 for F32
/// ones, a BF16 `B` moved as is otherwise (`SrcRoute::Edges`; its product the widened `B`'s, bit
/// for bit, gate `step270`).
pub(crate) fn kv_route(kv: Elem) -> Option<SrcRoute> {
    match kv {
        Elem::F32 => Some(SrcRoute::Tf32FromFp32),
        Elem::BF16 => SrcRoute::edges(TileFormat::FP32, TileFormat::BF16),
        _ => None,
    }
}

/// Whether [`attention_rows`] takes a problem of these dims (`[m, d, l, dv]`) whose query rows
/// start at row `r0` of their tile: whole tiles along `d`, `l` and `dv`, a head's rows inside
/// one tile row, and a job inside the data arena and one list. For F32 keys and values; BF16 ones
/// take [`fits_as`].
///
/// [`attention_rows`]: super::attention_rows
pub fn fits(dims: [usize; 4], r0: usize) -> bool {
    fits_as(dims, r0, Elem::F32)
}

/// [`fits`] for keys and values of `kv` (F32 or BF16): BF16 ones take half the L1, so longer
/// heads fit (at head_dim 64, 1,344 positions against 960).
pub fn fits_as(dims: [usize; 4], r0: usize, kv: Elem) -> bool {
    fits_with(dims, r0, kv, Softmax::Clamped)
}

/// [`fits_as`] for a job whose softmax is `softmax`: [`Softmax::BiasSink`] takes `nt + 4` tiles
/// more, and its gather list reads each row's bias and sink too.
pub fn fits_with([m, d, l, dv]: [usize; 4], r0: usize, kv: Elem, softmax: Softmax) -> bool {
    let Some(route) = kv_route(kv) else {
        return false;
    };
    let tiles = [d / 32, l / 32, dv / 32];
    // Each row's own mask row: two face rows a row and tile, as its bias.
    let (row_mask_reads, tiled) = match softmax {
        Softmax::BiasPartials { row_mask, tiled } => (
            if row_mask && !tiled {
                2 * m * tiles[1]
            } else {
                0
            },
            tiled,
        ),
        _ => (0, false),
    };
    m >= 1
        && r0 + m <= 32
        && d % 32 == 0
        && l % 32 == 0
        && dv % 32 == 0
        && d > 0
        && l > 0
        && dv > 0
        // A tile row's job writes whole tiles, a few runs, no rows.
        && ((tiled && m == 32) || 4 * m * tiles[2] <= MAX_ROW_WRITES)
        && plan_slots(tiles, 1, route.b_slot(), softmax).is_some()
        && reduce::plan_layout(1, tiles[1]).is_ok()
        && (softmax == Softmax::Clamped
            || (tiled && m == 32)
            || 2 * m * tiles[0] + m * (2 * tiles[1] + 2) + row_mask_reads + 16
                <= tt_isa::dm::LIST_MAX as usize)
}

/// Most entries a job's first block may gather: well inside a list (`tt_isa::dm::LIST_MAX`),
/// beside its credits and the blocks grouped with it.
const MAX_GATHER: usize = 240;

/// The entries a job of `g` heads of `[m, d]` query rows gathers: each head's query face rows,
/// its keys' and its values' records, and the mask's run once.
pub(super) fn gather_entries(g: usize, m: usize, kt: usize) -> usize {
    g * (2 * m * kt + 10) + 3
}

/// `heads` dealt in jobs of at most `per_job`, listed so that job `j` runs on unit `j % units`
/// (the session's round robin over `min(units, heads)` units). Every unit runs the same number
/// of jobs and at most `ceil(heads / units)` heads; the units with a head more are spread over
/// the grid, each unit's job sizes are rotated so a round mixes them, and the heads are laid out
/// round by round, unit by unit, so a job's heads and a round's are neighbours.
///
/// Measured (`silicon_probe_attention_rows::attention_rows_batched`, the 1.7B's batch-32 op):
/// counting jobs alone (`ceil(heads / per_job)` dealt round robin) put 4 heads where 3 would do
/// (256 heads at 512 positions: 196 against 160 us) and 10 where 9 would; every share on the
/// first units and in its fewest jobs ran 512 positions at 505-513 us against this deal's 485
/// and 256 at 256 against 244-250, though 64 positions at 101 against 106.
pub(super) fn deal(heads: usize, units: usize, per_job: usize) -> Vec<Vec<usize>> {
    if per_job <= 1 {
        // Head `j` on unit `j % units`, as one head a job always ran.
        return (0..heads).map(|h| vec![h]).collect();
    }
    let units = units.min(heads).max(1);
    let (q, r) = (heads / units, heads % units);
    // No more than any share (`q >= 1`, `per_job >= 2`), so every unit has exactly this many jobs
    // and the round robin stays aligned whichever units hold a head more.
    let rounds = heads.div_ceil(units).div_ceil(per_job);
    let sizes: Vec<Vec<usize>> = (0..units)
        .map(|u| {
            let share = q + usize::from((u + 1) * r / units > u * r / units);
            let mut sizes: Vec<usize> = crate::tensor::runs(share, rounds, per_job)
                .into_iter()
                .map(|run| run.len())
                .collect();
            sizes.rotate_left(u % rounds);
            sizes
        })
        .collect();
    let mut next = 0;
    let mut jobs = Vec::with_capacity(units * rounds);
    for t in 0..rounds {
        for unit in &sizes {
            jobs.push((next..next + unit[t]).collect());
            next += unit[t];
        }
    }
    jobs
}

/// The units `jobs` jobs of [`attention_rows`] built for `units` run on: job `j` on unit
/// `j % job_units(units, jobs)` (`Session::enqueue_work`'s round robin). [`attention_rows`] reads
/// the mask only in each unit's first job, so the session runs its jobs on exactly these.
///
/// [`attention_rows`]: super::attention_rows
pub fn job_units(units: usize, jobs: usize) -> usize {
    units.min(jobs).max(1)
}

/// Most heads one job of [`attention_rows`] holds for a problem of these dims (`[m, d, l, dv]`)
/// with keys and values of `kv`: every head's slots in the data arena, the job's gather and its
/// row writes each inside one list, and each kernel's plan placed. 1 where no more fit (as
/// [`fits_as`] decides one); 0 where [`fits_as`] refuses one.
///
/// [`attention_rows`]: super::attention_rows
pub fn items_per_job([m, d, l, dv]: [usize; 4], kv: Elem) -> usize {
    let Some(route) = kv_route(kv) else {
        return 0;
    };
    if !fits_as([m, d, l, dv], 0, kv) {
        return 0;
    }
    let [kt, nt, dvt] = [d / 32, l / 32, dv / 32];
    let fits = |g: usize| {
        4 * m * dvt * g <= MAX_ROW_WRITES
            && gather_entries(g, m, kt) <= MAX_GATHER
            && plan_slots([kt, nt, dvt], g, route.b_slot(), Softmax::Clamped).is_some()
            && reduce::plan_layout(g, nt).is_ok()
            && sk::plan_layout(g * nt, sk::Operands::Binary).is_ok()
            && matmul::plan_layout_in([1, kt, g * nt], L1Format::Fp32, Staging::Slots).is_ok()
            && matmul::plan_layout_in([1, nt, g * dvt], L1Format::Fp32, Staging::Slots).is_ok()
    };
    (1..=MAX_ROW_WRITES)
        .take_while(|&g| fits(g))
        .last()
        .unwrap_or(1)
}

#[cfg(test)]
mod deal_tests {
    use super::deal;

    /// Each unit's heads as the session's round robin gives them jobs.
    fn per_unit(heads: usize, units: usize, per_job: usize) -> Vec<Vec<usize>> {
        let jobs = deal(heads, units, per_job);
        let spread = units.min(jobs.len()).max(1);
        let mut got = vec![Vec::new(); spread];
        for (j, job) in jobs.iter().enumerate() {
            assert!(!job.is_empty() && job.len() <= per_job, "job {j}: {job:?}");
            got[j % spread].extend(job);
        }
        got
    }

    #[test]
    fn no_unit_runs_more_than_its_even_share() {
        for heads in [
            1usize, 31, 32, 119, 120, 121, 205, 256, 480, 512, 1000, 1024,
        ] {
            for per_job in 1..=16 {
                let got = per_unit(heads, 120, per_job);
                let mut all: Vec<usize> = got.iter().flatten().copied().collect();
                all.sort_unstable();
                assert_eq!(
                    all,
                    (0..heads).collect::<Vec<_>>(),
                    "{heads} heads, {per_job}"
                );
                let most = got.iter().map(Vec::len).max().unwrap();
                assert_eq!(most, heads.div_ceil(120), "{heads} heads, {per_job} a job");
            }
        }
    }

    #[test]
    fn every_unit_runs_as_many_jobs_and_a_job_s_heads_are_neighbours() {
        for (heads, per_job) in [
            (256usize, 2usize),
            (1024, 2),
            (1024, 4),
            (1024, 8),
            (1024, 13),
        ] {
            let jobs = deal(heads, 120, per_job);
            assert_eq!(
                jobs.len() % 120,
                0,
                "{heads} heads, {per_job} a job: whole rounds"
            );
            for job in &jobs {
                assert!(job.windows(2).all(|w| w[1] == w[0] + 1), "{job:?}");
            }
        }
        // Batch 8 at 512 positions: 16 units with 3 heads, spread, not the first 16.
        let got = per_unit(256, 120, 2);
        let three: Vec<usize> = (0..120).filter(|&u| got[u].len() == 3).collect();
        assert_eq!(three.len(), 16);
        assert!(three.windows(2).all(|w| w[1] - w[0] >= 7), "{three:?}");
    }

    #[test]
    fn one_head_a_job_keeps_the_old_order() {
        assert_eq!(
            deal(250, 120, 1),
            (0..250).map(|h| vec![h]).collect::<Vec<_>>()
        );
    }
}
