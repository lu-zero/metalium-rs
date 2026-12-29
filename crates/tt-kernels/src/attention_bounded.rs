//! Attention over many positions whose scores are bounded, one kernel a block of keys
//! ([`attention_bounded`]).
//!
//! A softmax subtracts its row's maximum so that no exponential overflows. Where the scores cannot
//! be large there is nothing to subtract: queries and keys of bounded norms give `|q k|` a bound
//! ([`MAX_SCORE`]) under which `e^s` and a sum of 2^20 of them are ordinary FP32 numbers. Then `softmax(S) V = (e^S V) / (e^S 1)`, both sums run over the keys in any order, and
//! blocks of keys (on one unit or several) combine by addition alone: no running maximum, no
//! rescale, no exponential of a difference of maxima.
//!
//! **A block** (`lb` keys, `g` items: a query head's tile row of positions each, all of one
//! key/value head) is one launch of the three roles, in two phases:
//!
//! 1. `P = exp((q K^T + bias) scale)`: the products of a tile of `P` accumulate in `Dst`, the SFPU
//!    exponentiates them there ([`exp_code`], in the role [`exp_on`] names), and the tile is packed to L1. The bias (a mask:
//!    zero for a key seen, [`MASKED`] for one that is not) is one more `K` tile of the same
//!    product: `S += E M^T`, `E` ones in column 0 where column 0 of `M` serves every row, or the
//!    identity where each row has its own.
//! 2. `O += P V` and `L += P 1`: one product by `V` with a tile of ones beside it, continuing from
//!    the partials in L1. `L` comes out in every column of its tile.
//!
//! The unpack role enters phase 2 once the pack role has packed all of `P` (`stored`). After a
//! chain's last block `O / L` is written, or, for a piece of a chain, `O` and `L` themselves, which
//! [`attention_bounded_merge`] adds up.
//!
//! **Reads.** A block's keys and values lie in one half of their slots while the kernel before works from
//! the other. Many units read the same blocks (every tile row of a chunk's positions, the same cache):
//! in groups of [`SHARED`] one reads them from GDDR and the others copy them from its L1, handed
//! over by credits (`shared_reads`). The session then takes the op as linked, a chain one job.
//!
//! **Contract.** The performance contract (ADR 0008): deterministic, not bit for bit the softmax
//! composed. Each step's arithmetic is a product's of the engine or an SFPU program's of this
//! crate, so a gate predicts the result exactly from their models (`step397_attention_bounded`).
//! The caller answers for the bound: [`MAX_SCORE`], and at least one key seen by every row.

use std::sync::Arc;

use tt_isa::dm::{record, TILE_SLOT};

use crate::matmul::Fidelity;
use crate::sfpu::kernel as sk;
use crate::sfpu::ops::kind_sfpu;
use crate::tensor::{
    block_ref, share_semaphore_init, DramAlloc, DramTensor, Elem, Job, Result, Step, TensorError,
    Work,
};

mod exp;
mod merge;
pub mod reference;
mod roles;
mod shape;
mod share;
#[cfg(test)]
mod tests;

pub use exp::{exp_code, exp_on, ExpOn, EXP_ERROR, EXP_FLOOR};
pub use merge::{attention_bounded_divide, attention_bounded_merge};
use roles::{binary_with, block_roles};
pub use shape::{fits, shape, shape_of_rows, shortened};
use shape::{kv_route, plan};
pub use share::{copies, probe_copies, CopyFault};
use share::{parts, reads_of, restore, shared_reads, Counts, Part, SHARED};

/// The largest `|score|` (after the scale) a caller may bring: `e^60 < 2^87`, so a sum of 2^20 of
/// them times values below `2^20` is an FP32 number, and `e^-60 > 2^-87` a normal one.
pub const MAX_SCORE: f64 = 60.0;

/// The bias of a key a row does not see, for a scale of 1/4 or more: added to `q k` before the scale.
/// Exact in every format a bias comes in (a power of two), and below the exponential's floor
/// ([`EXP_FLOOR`]) for every score.
pub const MASKED: f32 = -1024.0;
/// The least scale [`MASKED`] serves.
pub const MASKED_SCALE: f32 = 0.25;

/// How a block's keys are masked.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Bias {
    /// Every key is seen by every row.
    None,
    /// One column of the bias for every row: the one a chain's blocks name.
    One,
    /// A column a position: an item's row `r` its tile's column `r`.
    Each,
}

/// Keys, values and their bias that a chain's blocks index: a cache, or a chunk's own rows.
#[derive(Copy, Clone, Debug)]
pub struct Segment<'a> {
    pub k: &'a DramTensor,
    pub v: &'a DramTensor,
    /// Added to the scores, of the keys' dtype and a row a key: a column that every row of an item
    /// takes ([`Bias::One`]), or a column a position ([`Bias::Each`]).
    pub bias: Option<(&'a DramTensor, Bias)>,
}

/// One block of keys.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Block {
    pub segment: usize,
    /// Its keys, whole tiles of them: the op's `lb`, or fewer.
    pub keys: usize,
    /// `[row, col]` of the block's first key and value.
    pub k: [usize; 2],
    pub v: [usize; 2],
    /// `[row, col]` of its bias, where the segment has one: the column itself of a [`Bias::One`], the
    /// same `col % 32` in every such block of a chain, or the first of a tile of positions.
    pub bias: [usize; 2],
}

/// `g` items of one key/value head against `blocks` in order, on one unit.
#[derive(Clone, Debug)]
pub struct Chain {
    /// `[row, col]` of each item's tile row of queries, and of its result.
    pub q: Vec<[usize; 2]>,
    pub o: Vec<[usize; 2]>,
    pub blocks: Vec<Block>,
    /// Its place among the pieces of `partials`, where it writes `O` and `L` instead of `O / L`.
    pub partial: Option<usize>,
}

/// The pieces of one chain, and where its result goes.
#[derive(Clone, Debug)]
pub struct Merge {
    pub pieces: Vec<usize>,
    pub o: Vec<[usize; 2]>,
}

/// Most pieces of a chain that [`attention_bounded_merge`] adds one after another; more are laid side
/// by side ([`Partials::Beside`]) and accumulated in `Dst`.
pub const MERGED_IN_TURN: usize = 4;

/// Where the chains' pieces leave their `[O | L]`.
#[derive(Clone, Copy, Debug)]
pub enum Partials<'a> {
    /// A piece's item a tile row, [`partial_cols`] wide: [`attention_bounded_merge`]'s.
    Rows(&'a DramTensor),
    /// Tile `j` of a chain's item a tile row, the chain's `pieces` side by side in it: a reduction's
    /// terms (`Session::reduce_partials`), whose sums [`attention_bounded_divide`] takes.
    Beside(&'a DramTensor, usize),
}

impl<'a> Partials<'a> {
    fn tensor(self) -> &'a DramTensor {
        match self {
            Partials::Rows(t) | Partials::Beside(t, _) => t,
        }
    }

    /// Whether piece `piece` of chains of `g` items has its place.
    fn holds(self, piece: usize, g: usize, dv: usize) -> bool {
        let t = self.tensor();
        t.elem == Elem::F32
            && match self {
                Partials::Rows(t) => t.cols == partial_cols(dv) && (piece + 1) * g * 32 <= t.rows,
                Partials::Beside(t, n) => {
                    n > 0 && t.cols == n * 32 && (piece / n + 1) * g * partial_cols(dv) <= t.rows
                }
            }
    }

    /// Item `i`'s `O` (from slot `o`) and `L` (`l`) written as piece `piece`'s.
    fn writes(
        self,
        [piece, i, g]: [usize; 3],
        dvt: usize,
        [o, l]: [u64; 2],
    ) -> Result<Vec<[u32; 8]>> {
        let mut writes = Vec::new();
        match self {
            Partials::Rows(t) => {
                let row = (piece * g + i) * 32;
                writes.extend(row_run(t, [row, 0], dvt, o, true)?);
                writes.extend(row_run(t, [row, dvt * 32], 1, l, true)?);
            }
            Partials::Beside(t, n) => {
                let row = (piece / n * g + i) * (dvt + 1);
                let slots = (0..dvt).map(|j| o + j as u64 * TILE_SLOT).chain([l]);
                for (j, slot) in slots.enumerate() {
                    let at = [(row + j) * 32, piece % n * 32];
                    writes.extend(row_run(t, at, 1, slot, true)?);
                }
            }
        }
        Ok(writes)
    }
}

/// Columns a piece's item takes in `partials`: `O`, then `L`'s tile.
pub fn partial_cols(dv: usize) -> usize {
    dv + 32
}

fn error(what: impl std::fmt::Display) -> TensorError {
    TensorError::Shape(format!("bounded attention: {what}"))
}

/// A job's gather lists, by which `session::linked_groups` cuts a chain's blocks into lists: as many as the
/// fullest unit's entries leave room for. The first block reads the queries too, and by the widest
/// block a list would hold a third as many.
pub(crate) const GATHER: &str = "bounded attention gather";

/// A job of `kernels` in order, the first after `gather` and the last before `writes`.
fn job(gather: Vec<[u32; 8]>, kernels: Vec<Step>, writes: Vec<[u32; 8]>) -> Job {
    let list = |what, entries| Step::List { what, entries };
    let last = kernels.len() - 1;
    let (mut gather, mut writes) = (Some(gather), Some(writes));
    let mut job = Vec::with_capacity(3 * kernels.len());
    for (i, kernel) in kernels.into_iter().enumerate() {
        let read = gather.take().unwrap_or_default();
        let write = (i == last).then(|| writes.take()).flatten();
        job.push(list(GATHER, read));
        job.push(kernel);
        job.push(list("bounded attention scatter", write.unwrap_or_default()));
    }
    share_semaphore_init(&mut job);
    job
}

/// `n` tiles of a tile row of `t` from `at`, read to consecutive FP32 slots from `slot`, or written
/// from them.
fn row_run(
    t: &DramTensor,
    at: [usize; 2],
    n: usize,
    slot: u64,
    write: bool,
) -> Result<[[u32; 8]; 3]> {
    let r = block_ref(t, at, [32, n * 32], "a tile row")?.encode();
    let head = match write {
        false => [
            record::READ_RUN,
            0,
            n as u32,
            slot as u32,
            0,
            n as u32,
            0,
            0,
        ],
        true => [record::WRITE_RUN, 0, n as u32, slot as u32, 0, 0, 0, 0],
    };
    Ok([head, r[0], r[1]])
}

/// The constant tiles every chain reads, in GDDR ([`fixed_columns`], and ones in the keys' and values'
/// dtype): made in L1 instead by each unit's mover, a datum at a time, they held its reads up 30 us an
/// op, of a decode step's 66-110 (card 0, `1798056599`).
#[derive(Clone, Copy, Debug)]
pub struct Fixed<'a> {
    pub columns: &'a DramTensor,
    pub ones: &'a DramTensor,
}

/// Tiles of [`fixed_columns`].
const FIXED_TILES: usize = 33;

/// [`Fixed::columns`], row-major, and its dims: tile `c < 32` holds ones in its column `c`, the last is
/// the identity.
pub fn fixed_columns() -> (Vec<f32>, [usize; 2]) {
    let mut v = vec![0.0; 32 * 32 * FIXED_TILES];
    for (row, v) in v.chunks_mut(32 * FIXED_TILES).enumerate() {
        (0..32).for_each(|c| v[32 * c + c] = 1.0);
        v[32 * (FIXED_TILES - 1) + row] = 1.0;
    }
    (v, [32, 32 * FIXED_TILES])
}

/// The jobs of chain or merge `n` dealt to unit `n % units`, in rounds.
fn deal(lists: Vec<Vec<Job>>, units: usize) -> Vec<Job> {
    let units = units.max(1);
    let mut per_unit: Vec<Vec<Job>> = vec![Vec::new(); units];
    for (n, jobs) in lists.into_iter().enumerate() {
        per_unit[n % units].extend(jobs);
    }
    let depth = per_unit.iter().map(Vec::len).max().unwrap_or(0);
    let mut laid: Vec<Job> = vec![Vec::new(); depth * units];
    for (u, jobs) in per_unit.into_iter().enumerate() {
        for (r, job) in jobs.into_iter().enumerate() {
            laid[r * units + u] = job;
        }
    }
    laid
}

/// Ops of this process by the role that exponentiates: what a gate reads to know which one did.
static OPS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub fn ops_on(on: ExpOn) -> u64 {
    OPS[on as usize].load(std::sync::atomic::Ordering::Relaxed)
}

/// The kernels of a chain: one a block, and its quotient's unless its sums are a piece's.
fn kernels_of(chain: &Chain) -> usize {
    chain.blocks.len() + usize::from(chain.partial.is_none())
}

/// The half each kernel of each chain takes. A unit's next chain starts in the one its last chain
/// ended in, which ends the ownership region between them: its queries replace the last one's in
/// place.
fn halves_of(chains: &[Chain], units: usize, pipelined: bool) -> Vec<Vec<usize>> {
    let mut halves: Vec<Vec<usize>> = Vec::with_capacity(chains.len());
    for (n, chain) in chains.iter().enumerate() {
        let start = match n.checked_sub(units) {
            Some(before) => *halves[before].last().expect("a chain has blocks"),
            None => 0,
        };
        let half = |i| if pipelined { (start + i) % 2 } else { 0 };
        halves.push((0..kernels_of(chain)).map(half).collect());
    }
    halves
}

/// `chains` with as many kernels each: a shorter chain's longest block cut in two until it has as
/// many as the longest. Its sums are the same, added in the same order. `None` where a chain has no
/// block left to cut.
fn even(chains: &[Chain]) -> Option<Vec<Chain>> {
    let most = chains.iter().map(kernels_of).max()?;
    let mut out = chains.to_vec();
    for chain in &mut out {
        while kernels_of(chain) < most {
            let longest = chain.blocks.iter().map(|b| b.keys).max()?;
            let at = chain.blocks.iter().position(|b| b.keys == longest)?;
            let first = longest / 64 * 32;
            if first == 0 {
                return None;
            }
            let mut rest = chain.blocks[at];
            chain.blocks[at].keys = first;
            rest.keys -= first;
            for from in [&mut rest.k, &mut rest.v, &mut rest.bias] {
                from[0] += first;
            }
            chain.blocks.insert(at + 1, rest);
        }
    }
    Some(out)
}

/// Whether the tile row of `width` columns at `at` lies on whole tiles of `[rows, cols]`.
fn tile_row([r, c]: [usize; 2], width: usize, [rows, cols]: [usize; 2]) -> bool {
    r % 32 == 0 && c % 32 == 0 && r + 32 <= rows && c + width <= cols
}

/// `softmax((q K^T + bias) scale) V` for each chain's items over its blocks, in F32 at its `o` of `out_dims`: see
/// the module's documentation, and [`MAX_SCORE`] for what the caller answers for.
#[allow(clippy::too_many_arguments)]
pub fn attention_bounded(
    alloc: &mut DramAlloc,
    q: &DramTensor,
    segments: &[Segment<'_>],
    chains: &[Chain],
    fixed: Fixed<'_>,
    partials: Option<Partials<'_>>,
    [d, lb, dv]: [usize; 3],
    out_dims: [usize; 2],
    scale: f32,
    fidelity: Fidelity,
    units: usize,
    pipelined: bool,
    tiles: &[(u8, u8)],
    on: ExpOn,
) -> Result<Work> {
    q.expect("a bounded attention's queries", Elem::F32)?;
    let kv = segments.first().ok_or_else(|| error("no keys"))?.k.elem;
    let route = kv_route(kv).ok_or_else(|| error(format!("keys and values of {kv:?}")))?;
    for s in segments {
        s.k.expect("a bounded attention's keys", kv)?;
        s.v.expect("a bounded attention's values", kv)?;
        if let Some((b, by)) = s.bias {
            b.expect("a bounded attention's bias", kv)?;
            if scale < MASKED_SCALE {
                return Err(error(format!("a mask at a scale of {scale}")));
            }
            if by == Bias::None {
                return Err(error("a bias of no columns"));
            }
        }
    }
    fixed.columns.expect("the constant columns", Elem::F32)?;
    fixed.ones.expect("the constant ones", kv)?;
    let dims = [fixed.columns, fixed.ones].map(|t| [t.rows, t.cols]);
    if dims != [[32, 32 * FIXED_TILES], [32, 32]] {
        return Err(error(format!("constants of {dims:?}")));
    }
    let g = chains.first().map_or(0, |c| c.q.len());
    if !fits([d, lb, dv], g, kv) || !(scale.is_normal() && scale > 0.0) {
        return Err(error(format!(
            "{} chains of {g} items of {d} over blocks of {lb} keys, values of {dv}, scale {scale}, \
             in an arena that ends at {:#x}",
            chains.len(),
            crate::l1::arena().end,
        )));
    }
    let [kt, nt, dvt] = [d / 32, lb / 32, dv / 32];
    let mut written: Vec<[usize; 2]> = Vec::new();
    for c in chains {
        let state = c
            .partial
            .is_none_or(|i| partials.is_some_and(|p| p.holds(i, g, dv)));
        let whole = c.q.len() == g
            && c.o.len() == g
            && !c.blocks.is_empty()
            && c.blocks.iter().all(|b| {
                b.segment < segments.len() && b.keys > 0 && b.keys % 32 == 0 && b.keys <= lb
            })
            && c.q.iter().all(|&r| tile_row(r, d, [q.rows, q.cols]))
            && c.o.iter().all(|&r| tile_row(r, dv, out_dims));
        if !(state && whole) {
            return Err(error(format!("chain {c:?}")));
        }
        if c.partial.is_none() {
            written.extend(&c.o);
        }
    }
    written.sort_unstable();
    if written
        .windows(2)
        .any(|w| w[0][0] == w[1][0] && w[1][1] < w[0][1] + dv)
    {
        return Err(error("two items' results overlap"));
    }
    let at = plan([kt, nt, dvt], g, route.b_slot()).expect("checked by `fits`");
    let b_format = match route.packed_b() {
        Some(format) => record::gather_b_format(format.l1())
            .ok_or_else(|| error(format!("no gather reads a {format:?} `B`")))?,
        None => 0,
    };
    let bias_of = |s: &Segment<'_>| s.bias.map_or(Bias::None, |(_, by)| by);
    let eye = segments.iter().any(|s| bias_of(s) == Bias::Each);
    OPS[on as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut kernels = std::collections::HashMap::new();
    let mut kernel = |nt: usize, first: bool, bias: Bias, half: usize| -> Result<Step> {
        if let Some(k) = kernels.get(&(nt, first, bias, half)) {
            return Ok(Step::clone(k));
        }
        let (roles, loops) = block_roles(
            &at,
            half,
            [g, kt, nt, dvt],
            route,
            fidelity,
            scale,
            first,
            bias,
            on,
        )?;
        let step = Step::Kernel {
            roles: Arc::new(roles),
            init: at.init.clone(),
            mop: Box::new([None; 3]),
            loops: Arc::new(loops),
            half: pipelined.then_some(half as u8),
        };
        kernels.insert((nt, first, bias, half), step.clone());
        Ok(step)
    };
    // `O / L`, into the slots `P` leaves.
    let mut divide = binary_with(
        kind_sfpu::DIV,
        g * dvt,
        [at.o, at.l, at.p],
        Some(dvt),
        // Each block leaves these two at the zero they start from.
        Some(sk::SfpuSemaphores {
            unpacked: at.stored,
            computed: at.sems.ready,
            free: at.quotient_free,
        }),
    )?;
    if let Step::Kernel { init, .. } = &mut divide {
        init.clone_from(&at.init);
    }
    let out = DramTensor::alloc(alloc, out_dims[0], out_dims[1])?;
    let jobs = {
        let unread = q.tensor_ref().encode();
        // `B`'s `[n, m]` tiles from `t` at `from`, read to `slot`; `A` is resident, so its
        // reference is never read.
        let gather = |t: &DramTensor, from: [usize; 2], [n, m]: [usize; 2], slot: u64| {
            // A bias's one tile of columns may be ragged.
            let extent = [n * 32, (m * 32).min(t.cols.saturating_sub(from[1]))];
            let r = block_ref(t, from, extent, "a block's keys, values or bias")?.encode();
            Ok::<_, TensorError>([
                [
                    record::GATHER,
                    (n as u32) << 8 | record::GATHER_A_RESIDENT | b_format,
                    at.q as u32,
                    slot as u32,
                    0,
                    1,
                    0,
                    m as u32,
                ],
                unread[0],
                unread[1],
                r[0],
                r[1],
            ])
        };
        let mut lists: Vec<Vec<Job>> = Vec::with_capacity(chains.len());
        let units = units.max(1);
        // Units that share are one linked op, whose jobs are all of as many kernels
        // (`session::linked_groups`): chains that are not are cut so, or nobody shares.
        // The bias's tile where every row takes one column of it: read, and shared, with the keys it
        // lies behind. One laid by column is on one GDDR channel, whoever reads it. Where
        // chains take columns of different tiles it is each unit's own, or fewer would share the keys.
        let tile = |b: &Block| b.bias[1] / 32 * 32;
        let is_one = |b: &Block| bias_of(&segments[b.segment]) == Bias::One;
        let mut masks = chains.iter().flat_map(|c| &c.blocks).filter(|b| is_one(b));
        let first = masks.next().map(tile);
        let one_tile = masks.all(|b| Some(tile(b)) == first);
        let one_column = |b: &Block| (one_tile && is_one(b)).then_some([b.bias[0], tile(b)]);
        let mut halves = halves_of(chains, units, pipelined);
        let mut parts = parts(&reads_of(chains, &halves, units, one_column), tiles, SHARED);
        let evened;
        let mut chains = chains;
        if parts.iter().any(|p| *p != Part::Alone) {
            match even(chains) {
                Some(cut) => {
                    evened = cut;
                    chains = &evened;
                    halves = halves_of(chains, units, pipelined);
                    parts =
                        self::parts(&reads_of(chains, &halves, units, one_column), tiles, SHARED);
                }
                None => parts.fill(Part::Alone),
            }
        }
        let mut counts = vec![Counts::default(); parts.len()];
        for (n, chain) in chains.iter().enumerate() {
            let nb = chain.blocks.len();
            let unit = n % units;
            // One job a chain: a linked op's job is cut into lists by itself, and only blocks of one
            // list overlap.
            let mut whole: Job = Vec::with_capacity(3 * (nb + 1));
            // The column of its tile that every one-column bias of the chain is.
            let one = |b: &&Block| bias_of(&segments[b.segment]) == Bias::One;
            let mut cols = chain.blocks.iter().filter(one).map(|b| b.bias[1] % 32);
            let col = cols.next().unwrap_or(0);
            if cols.any(|c| c != col) {
                return Err(error("a chain's blocks masked by different columns"));
            }
            for (b, block) in chain.blocks.iter().enumerate() {
                let s = &segments[block.segment];
                let nt = block.keys / 32;
                let half = halves[n][b];
                let mut reads = Vec::new();
                if b == 0 {
                    let column =
                        |c: usize, slot| row_run(fixed.columns, [0, 32 * c], 1, slot, false);
                    reads.extend(column(col, at.first)?);
                    if eye {
                        reads.extend(column(FIXED_TILES - 1, at.eye)?);
                    }
                    reads.extend(gather(fixed.ones, [0, 0], [1, 1], at.ones_b)?);
                    for (i, &r) in chain.q.iter().enumerate() {
                        let slot = at.q + (i * kt) as u64 * TILE_SLOT;
                        reads.extend(row_run(q, r, kt, slot, false)?);
                    }
                }
                let mut own = Vec::new();
                let mut keyed = Vec::new();
                let with_keys = one_column(block).is_some();
                if let Some((bias, _)) = s.bias {
                    let slot = at.k[half] + (kt * nt) as u64 * route.b_slot();
                    let [row, col] = block.bias;
                    let tile = [row, col / 32 * 32];
                    let to = if with_keys { &mut keyed } else { &mut own };
                    to.extend(gather(bias, tile, [nt, 1], slot)?);
                }
                keyed.extend(gather(s.k, block.k, [nt, kt], at.k[half])?);
                keyed.extend(gather(s.v, block.v, [nt, dvt], at.v[half])?);
                let bytes = |t: usize| (t * nt) as u64 * route.b_slot();
                let slots = [
                    (at.k[half], bytes(kt + usize::from(with_keys))),
                    (at.v[half], bytes(dvt)),
                ];
                let count = &mut counts[unit];
                reads.extend(shared_reads(&parts[unit], count, half, own, keyed, &slots));
                let mut steps = vec![kernel(nt, b == 0, bias_of(s), half)?];
                let mut writes = Vec::new();
                if b + 1 == nb {
                    match (chain.partial, partials) {
                        (Some(piece), Some(p)) => {
                            for i in 0..g {
                                let o = at.o + (i * dvt) as u64 * TILE_SLOT;
                                let l = at.l + i as u64 * TILE_SLOT;
                                writes.extend(p.writes([piece, i, g], dvt, [o, l])?);
                            }
                        }
                        _ => {
                            let mut divide = divide.clone();
                            if let Step::Kernel { half, .. } = &mut divide {
                                *half = pipelined.then_some(halves[n][nb] as u8);
                            }
                            steps.push(divide);
                            for (i, &r) in chain.o.iter().enumerate() {
                                let slot = at.p + (i * dvt) as u64 * TILE_SLOT;
                                writes.extend(row_run(&out, r, dvt, slot, true)?);
                            }
                        }
                    }
                }
                if b + 1 == nb && n + units >= chains.len() && parts[unit] != Part::Alone {
                    writes.extend(restore(tiles[unit], counts[unit]));
                }
                whole.extend(job(reads, steps, writes));
            }
            share_semaphore_init(&mut whole);
            lists.push(vec![whole]);
        }
        deal(lists, units)
    };
    let mut reads = vec![q, fixed.columns, fixed.ones];
    for s in segments {
        reads.extend([s.k, s.v]);
        reads.extend(s.bias.map(|(b, _)| b));
    }
    let desc = crate::graph::OpDesc::new(
        "attention_bounded",
        reads,
        std::iter::once(&out).chain(partials.map(Partials::tensor)),
    );
    Ok(Work { out, jobs, desc })
}

/// How `blocks` keys' blocks are cut into `pieces` contiguous runs, the longer first.
pub fn cut(blocks: usize, pieces: usize) -> Vec<std::ops::Range<usize>> {
    let (each, more) = (blocks / pieces, blocks % pieces);
    let mut at = 0;
    (0..pieces)
        .map(|p| {
            let start = at;
            at += each + usize::from(p < more);
            start..at
        })
        .collect()
}
