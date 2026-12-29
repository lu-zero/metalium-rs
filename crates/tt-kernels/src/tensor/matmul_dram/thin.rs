//! Products of one tile row: their measured choice of holders, and the deal of their columns over
//! units.

use super::choices_file::{disk_choices, encode_thin, persist};
use super::measured::from_file;
use super::reads::Reuse;
use crate::matmul::{Fidelity, SrcRoute, Staging};
use crate::tensor::work::runs;

/// What the session measures of a one-tile-row product of several rows (a batch's,
/// `docs/guide/matmul.md`): whether its units pull `A` from holders, and from how many
/// ([`thin_share`]), or stream `K` in one-tile-row blocks ([`ThinChoice::Block`], review D1). Each unit reads all of such a product's `A` (its rows are every unit's), so
/// at 32 rows `A`'s reads cost as much as the weights' (the 1.7B's batch-32 step, `A` made free,
/// 24.06 -> 19.30 ms, `1795227763`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ThinQuestion {
    pub m: usize,
    pub tiles: [usize; 3],
    pub transposed: [bool; 2],
    pub route: SrcRoute,
    pub fidelity: Fidelity,
    pub units: usize,
}

impl ThinQuestion {
    /// `op(A) @ op(B)`, `[m, k, n]`, on `units`: `None` unless it is one tile row of more than
    /// one row (a one-row `A` is packed: batch 1 never shares) over two or more column tiles and
    /// units.
    pub fn of(
        [m, k, n]: [usize; 3],
        transposed: [bool; 2],
        route: SrcRoute,
        fidelity: Fidelity,
        units: usize,
    ) -> Option<Self> {
        let tiles = [m.div_ceil(32), k.div_ceil(32), n.div_ceil(32)];
        (tiles[0] == 1 && m > 1 && tiles[2] >= 2 && units >= 2).then_some(Self {
            m,
            tiles,
            transposed,
            route,
            fidelity,
            units,
        })
    }
}

/// The holders a measured one-tile-row product may pull `A` from ([`ThinQuestion`]): each
/// holder's L1 serves its readers' copies, so with ~96 readers a few holders would each serve
/// megabytes.
pub const THIN_PULL_HOLDERS: [usize; 3] = [8, 16, 32];

/// The one-tile-row blocks a measured [`ThinQuestion`] also times, `[1, kq, nb]`
/// ([`BlockStream::Fixed`] at one tile row): `K` streamed `kq` tiles a chunk with its partials in
/// L1, and `nb` output columns a job, so each `A` chunk read serves `nb` columns (review D1's
/// bound, `1795801332`-`1795801529`: at 32 rows `down` 140.8 -> 83.0 us at `[1, 32, 2]`, `qkv`
/// 69.2 -> 49.2 at `[1, 32, 4]`).
pub const THIN_BLOCKS: [[usize; 3]; 6] = [
    [1, 16, 2],
    [1, 32, 2],
    [1, 64, 2],
    [1, 16, 4],
    [1, 32, 4],
    [1, 64, 4],
];

/// The blocks a measured one-tile-row product of `nt` output columns on `units` units also times:
/// [`THIN_BLOCKS`], and where a unit's even share is wider than they are, blocks that wide, so that
/// every unit runs one job and reads `A` once: `A` is every job's, and a wide product's jobs read it
/// more often than they need (the 624 + 624 columns of Muse Glimmer's `gate|up` in jobs of 4 on 96
/// units: 312 times). And two columns of half of `K` a chunk, the whole of which is read ahead
/// (`tile_op::lower`).
pub fn thin_blocks([kt, nt]: [usize; 2], units: usize) -> Vec<[usize; 3]> {
    let share = nt.div_ceil(units.max(1));
    let widest = THIN_BLOCKS.iter().map(|b| b[2]).max().unwrap_or(0);
    let wide = [8, 16, 32]
        .into_iter()
        .filter(|_| share > widest)
        .flat_map(|kq| [[1, kq, share.div_ceil(2)], [1, kq, share]]);
    let half = kt.div_ceil(2);
    let whole = (half > 64 && half <= 128).then_some([1, half, 2]);
    THIN_BLOCKS.into_iter().chain(wide).chain(whole).collect()
}

/// How a measured one-tile-row product of several rows runs, other than unshared: `A` pulled
/// from holders, or `K` streamed in one-tile-row blocks (`A` unshared). Bit for bit either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ThinChoice {
    /// `A` pulled from this many holders a group ([`thin_share`]).
    Pull(usize),
    /// [`BlockStream::Fixed`] with this `[1, kq, nb]` ([`THIN_BLOCKS`]).
    Block([usize; 3]),
    /// Such a block with `A` pulled from this many holders: a unit's mover takes ~0.33 us to issue
    /// a read however short, and `A` read alone is one a tile of `K`, twice a chunk's reads of a `B`
    /// laid by column (Muse Glimmer's `o`, 64 `K` tiles: 31 of its 60 us, `1798030631`).
    PulledBlock([usize; 3], usize),
}

/// The holders a [`ThinChoice::PulledBlock`] candidate pulls from.
pub const THIN_BLOCK_HOLDERS: [usize; 2] = [8, 16];

/// Each candidate a [`ThinQuestion`]'s measurement timed (`None` unshared) and its time in us.
pub type ThinTrials = Vec<(Option<ThinChoice>, f64)>;

/// Each [`ThinQuestion`]'s choice (`None`: unshared), and every candidate's time.
type ThinMeasurements = std::collections::HashMap<ThinQuestion, (Option<ThinChoice>, ThinTrials)>;

fn thin_measurements() -> std::sync::MutexGuard<'static, ThinMeasurements> {
    static MEASURED: std::sync::OnceLock<std::sync::Mutex<ThinMeasurements>> =
        std::sync::OnceLock::new();
    MEASURED.get_or_init(Default::default).lock().unwrap()
}

/// What was measured for `q` in this process: `Some(choice)` (`None` inside: unshared), or
/// `None` where it was not measured yet.
pub fn thin_measured_choice(q: &ThinQuestion) -> Option<Option<ThinChoice>> {
    if let Some(m) = thin_measurements().get(q) {
        return Some(m.0);
    }
    // Measured by an earlier process ([`use_block_cache`]): kept for this one, nothing timed.
    let choice = disk_choices()
        .as_ref()?
        .thin
        .get(&format!("{q:?}"))
        .copied()?;
    from_file().insert(format!("{q:?}"));
    thin_measurements().insert(*q, (choice, Vec::new()));
    Some(choice)
}

/// What `q`'s measurement timed, each candidate's holders and us, if it was measured.
pub fn thin_measured_trials(q: &ThinQuestion) -> Option<ThinTrials> {
    thin_measurements().get(q).map(|m| m.1.clone())
}

/// Every [`ThinQuestion`] measured in this process: its choice and what was timed.
pub fn thin_measured() -> Vec<(ThinQuestion, Option<ThinChoice>, ThinTrials)> {
    thin_measurements()
        .iter()
        .map(|(q, (c, t))| (*q, *c, t.clone()))
        .collect()
}

/// Keep `choice` as `q`'s for the rest of the process, with what was timed.
pub(crate) fn note_thin_measured(q: ThinQuestion, choice: Option<ThinChoice>, timed: ThinTrials) {
    // Only a measurement that timed something is kept for later processes: one that failed
    // (nothing timed) is this process's.
    if !timed.is_empty() {
        persist(format!("T\t{q:?}\t{}", encode_thin(choice)), |d| {
            d.thin.insert(format!("{q:?}"), choice);
        });
    }
    thin_measurements().insert(q, (choice, timed));
}

/// How a one-tile-row product of several rows shares its `A` reads under `reuse`: an explicit
/// [`Reuse::Pull`] as asked (its holders; `B` is never shared here), [`Reuse::Auto`] what a
/// measurement chose (`Session`'s, in a capture; a [`ThinChoice::Block`] reads `A` unshared),
/// nothing otherwise or unmeasured. Bit for bit
/// either way: a copy lands the bytes a read would, in the same slots.
pub(crate) fn thin_share(
    q: Option<ThinQuestion>,
    reuse: Reuse,
    tiles: &[(u8, u8)],
) -> Option<crate::tile_op::Share> {
    let q = q?;
    let holders = match reuse {
        Reuse::Pull { holders, .. } => holders,
        Reuse::Auto => match thin_measured_choice(&q).flatten()? {
            ThinChoice::Pull(holders) => holders,
            ThinChoice::Block(_) | ThinChoice::PulledBlock(..) => return None,
        },
        Reuse::Off | Reuse::Multicast { .. } => return None,
    };
    crate::tile_op::reuse::share(
        Reuse::Pull {
            holders,
            b_holders: None,
        },
        tiles,
    )
    .map(|share| crate::tile_op::Share {
        early: true,
        ..share
    })
}

/// A one-tile-row product's output columns, one run a job, in the order a
/// session deals them (job `j` to unit `j % units`): whole rounds of the plan's
/// width `nc`, then what is left as even runs over as many units as it covers.
/// [`blocks`] cuts every job `nc` wide, so the last round's few jobs leave most
/// units idle while some do a whole block more (`[1, 2048] @ [2048, 8192]`, `nc`
/// 2 on 120 units: 8 units run two jobs of 2, 4 columns; spread, 16 run 2 + 1,
/// and no unit more than the 3 that 256 columns over 120 units need). For
/// `K` whole and unpipelined only (`None` otherwise, and with no columns past
/// one per unit to deal). Each output tile's accumulation is unchanged: only
/// which job holds it moves.
pub fn thin_runs(
    [mt, kt, nt]: [usize; 3],
    [kc, nc]: [usize; 2],
    staging: Staging,
    units: usize,
) -> Option<Vec<std::ops::Range<usize>>> {
    if mt != 1 || kc < kt || staging != Staging::Slots || nt <= units || nc == 0 {
        return None;
    }
    let full = nt / (units * nc) * units * nc;
    let mut out: Vec<_> = (0..full).step_by(nc).map(|j| j..j + nc).collect();
    out.extend(
        runs(nt - full, units, nc)
            .into_iter()
            .map(|r| full + r.start..full + r.end),
    );
    Some(out)
}

/// The even deal's probe (`docs/guide/matmul.md`): a one-row product with
/// prefetching units and `K` whole deals its in-span columns over its own units **and** its
/// prefetching ones ([`dealt_runs`]), each unit's share by its weight (indexed by unit, a missing
/// weight 1; none: even). Set, it takes precedence over the session's even deal
/// (`Session::set_even_deal`, on by default); off (`None`), the session's choice stands. Bit for
/// bit either way: only which unit holds a column moves. Dev-facing: position weights were bounded
/// and killed (a unit's rate follows the load its deal gives it).
static PROBE_DEAL: std::sync::Mutex<Option<Vec<u32>>> = std::sync::Mutex::new(None);

/// Turn [`PROBE_DEAL`] on with these per-unit weights (empty: even), or off, process-wide.
#[doc(hidden)]
pub fn probe_deal(weights: Option<Vec<u32>>) {
    *PROBE_DEAL.lock().unwrap_or_else(|e| e.into_inner()) = weights;
}

pub(crate) fn probing_deal() -> Option<Vec<u32>> {
    PROBE_DEAL.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// `total` cut in proportion to `weights` (all zero counts as all one), in whole parts summing
/// to `total`: each its floor, then one more to the largest remainders, ties to the later.
pub fn weighted_counts(total: usize, weights: &[u32]) -> Vec<usize> {
    if weights.is_empty() {
        return Vec::new();
    }
    let ones = weights.iter().all(|&w| w == 0);
    let w = |i: usize| if ones { 1 } else { u128::from(weights[i]) };
    let sum: u128 = (0..weights.len()).map(w).sum();
    let mut out: Vec<usize> = (0..weights.len())
        .map(|i| (total as u128 * w(i) / sum) as usize)
        .collect();
    let mut left = total - out.iter().sum::<usize>();
    // The remainders, as numerators over `sum`, largest first, the later first among equals.
    let mut order: Vec<usize> = (0..weights.len()).collect();
    order.sort_by_key(|&i| {
        (
            std::cmp::Reverse(total as u128 * w(i) % sum),
            std::cmp::Reverse(i),
        )
    });
    for i in order {
        if left == 0 {
            break;
        }
        out[i] += 1;
        left -= 1;
    }
    out
}

/// [`PROBE_DEAL`]'s deal of columns `cols` at most `nc` a run: per unit of `deal` (a product's own
/// units `0..units` first, then its prefetching units), its runs in order. Round 0 gives each own
/// unit `nc` columns (its first job, which it reads ahead where it is busy); every unit of `deal`
/// then takes its weighted share ([`weighted_counts`], `weights` by unit, a missing weight 1) of
/// the rest, in rounds of at most `nc` each, the columns of a round in `deal`'s order -- so
/// neighbours start on neighbouring channels, as [`thin_runs`]' rounds do. `None` where the own
/// units' first round would not fit.
pub fn dealt_runs(
    cols: std::ops::Range<usize>,
    nc: usize,
    units: usize,
    deal: &[usize],
    weights: &[u32],
) -> Option<Vec<Vec<std::ops::Range<usize>>>> {
    if nc == 0 || units == 0 || deal.len() < units || cols.len() < units * nc {
        return None;
    }
    let rest = cols.len() - units * nc;
    let w: Vec<u32> = deal
        .iter()
        .map(|&u| weights.get(u).copied().unwrap_or(1))
        .collect();
    let share = weighted_counts(rest, &w);
    let mut out: Vec<Vec<std::ops::Range<usize>>> = vec![Vec::new(); deal.len()];
    let mut j = cols.start;
    for runs in out.iter_mut().take(units) {
        runs.push(j..j + nc);
        j += nc;
    }
    let mut taken = vec![0usize; deal.len()];
    while j < cols.end {
        for (d, runs) in out.iter_mut().enumerate() {
            let t = nc.min(share[d] - taken[d]);
            if t > 0 {
                runs.push(j..j + t);
                taken[d] += t;
                j += t;
            }
        }
    }
    Some(out)
}
