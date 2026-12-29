//! The tile-generic op (L1 of `docs/learnings/dataflow-compiler.md` §5): an op described by its
//! iteration domain, its operands' tile maps and edges, a body of microkernel calls and its
//! numeric contract, so that distribution, blocking, allocation, channels, the role split and
//! lowering are written once for every op (its H6).
//!
//! - [`TileOp`] is the description. Its constructors ([`eltwise`], [`reduce`], [`matmul()`]) check what a client accepts
//!   and build it; nothing past them names a client.
//! - [`Microkernel`] is the only op-specific code a pass calls: how many items a run of the body
//!   holds, what L1 a run needs, and its role programs over the L1 it was given.
//! - [`distribute`] deals the domain's items over units in runs; [`channels`] checks a unit's
//!   channels as a dataflow graph; [`allocate`] places each run's L1; [`lower`] turns each run
//!   into a job, reading every operand's tiles as its map says ([`TileMap`]).
//!
//! The first commit of the stage pins every job the hand-written builders it replaces emit
//! ([`golden`]): each client is ported word for word against those jobs, then its builder is
//! deleted.

use std::sync::Arc;

use tt_isa::dm::record::TensorRef;
use tt_isa::format::TileFormat;
use tt_isa::frontend::mop::MopConfig;
use tt_isa::isa::Instruction;

use crate::runtime::SemaphoreInit;
use crate::tensor::{DramAlloc, DramTensor, Elem, Overlap, Result, TensorError, Work};

pub mod ahead;
pub mod allocate;
pub mod channels;
pub mod distribute;
pub mod dst;
pub mod lower;
pub(crate) mod matmul;
pub mod multicast;
mod reduce;
pub mod reuse;
mod sfpu;

pub(crate) use matmul::matmul;
pub use reduce::reduce;
pub use sfpu::{cast, eltwise, eltwise_as, eltwise_spread};

/// Apply a decision of the L2 graph's passes ([`crate::graph::Decision`]). G0 has none to apply.
fn apply(d: crate::graph::Decision) {
    match d {
        #[cfg(test)]
        crate::graph::Decision::Mark => {}
    }
}

#[cfg(test)]
mod golden;

/// A kernel's role programs and the half of its double-buffered pair ([`kernels_of`]).
#[cfg(test)]
pub(crate) type KernelOf = (std::sync::Arc<[Vec<Instruction>; 3]>, Option<u8>);

/// A product's kernels (each one's role programs and half) as a multiset, for tests comparing a
/// product before and after an operand-reuse pass: ordered by a hash of each one's instruction
/// words, once a shared program, and compared as the kernels themselves. Ordering by their text
/// (`{:?}`) held 7.7 GB of it at once on H1's product (15.5 GB a test, both products), which took
/// CI's runners down (2026-12-05).
#[cfg(test)]
pub(crate) fn kernels_of(jobs: &[crate::tensor::Job]) -> Vec<KernelOf> {
    let mut k: Vec<_> = jobs
        .iter()
        .flatten()
        .filter_map(|s| match s {
            crate::tensor::Step::Kernel { roles, half, .. } => Some((roles.clone(), *half)),
            _ => None,
        })
        .collect();
    let mut seen = std::collections::HashMap::new();
    k.sort_by_cached_key(|(roles, half)| {
        let at = std::sync::Arc::as_ptr(roles) as *const () as usize;
        let h = *seen.entry(at).or_insert_with(|| {
            let mix = |h: u64, w: u64| (h ^ w).wrapping_mul(0x0100_0000_01b3);
            roles.iter().fold(0xcbf2_9ce4_8422_2325, |h, role| {
                role.iter().fold(mix(h, role.len() as u64), |h, i| {
                    mix(h, u64::from(i.word()))
                })
            })
        });
        (h, *half)
    });
    k
}

/// What a reduction's partial results are carried through (`ReductionContract`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Combine {
    /// One run holds every term of an item: the fold is inside the body, in `Dst`.
    InDst,
    /// The terms in chunks of `chunk` tiles, in order, each chunk's unfolded partial written to
    /// the result's tile in GDDR and reloaded by the next; the last folds. The chunk is the
    /// contract's, never the machine's (S4).
    GddrPartials { chunk: usize },
    /// The terms in chunks of `chunk` tiles, in order, each chunk continuing the last's partial
    /// in L1: a run's chunks alternate the arena's halves, so the mover moves one while the roles
    /// compute another, and only the last chunk's results are written.
    L1Halves { chunk: usize },
}

/// How a reduction iterator's terms are combined: in ascending tile order, through
/// [`Combine`]. Part of the op's meaning (S2): a schedule never changes it (S4).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ReductionContract {
    pub combine: Combine,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum IterKind {
    /// Each index is an independent output: free to tile and deal over units (X3).
    Parallel,
    /// Folded into each output, in the contract's order.
    Reduction(ReductionContract),
}

/// One dimension of the iteration domain: its extent in elements (`elems.div_ceil(32)` tiles,
/// the last ragged where `elems % 32 != 0`) and its kind.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Iter {
    pub elems: usize,
    pub kind: IterKind,
}

impl Iter {
    pub fn tiles(&self) -> usize {
        self.elems.div_ceil(32)
    }

    pub fn parallel(elems: usize) -> Iter {
        Iter {
            elems,
            kind: IterKind::Parallel,
        }
    }

    pub fn reduction(elems: usize, contract: ReductionContract) -> Iter {
        Iter {
            elems,
            kind: IterKind::Reduction(contract),
        }
    }
}

/// One of an edge's two tile dimensions as a function of the domain's indices: one iterator's
/// index (`wrap`: modulo that many tiles, the operand's rows repeated down the domain's), or
/// none, the operand's one tile along it read for every index (a broadcast).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Dim {
    Iter {
        iter: usize,
        wrap: Option<usize>,
    },
    Fixed,
    /// Rows of a **column-block** operand (with `cols: Dim::Fixed`, its one tile column) over an
    /// element-wise domain of two parallel iterators: the domain's item `(i, j)` reads the
    /// operand's tile row `i (ct / by) + j / by` (`ct` the domain's tile columns, a multiple of
    /// `by`): each of its tiles stands beside `by` consecutive tiles of one of the domain's tile
    /// rows. A per-row value for each block of `by` tile columns (a mixture-of-experts layer's
    /// weight for each expert's block, `tensor::spread_cols`'s layout), read as the mover's
    /// column broadcast counts it over a grid `by` tiles wide (`record::READ_RUN_COL_AS_IT_LIES`).
    Blocks {
        by: usize,
    },
}

impl Dim {
    pub fn of(iter: usize) -> Dim {
        Dim::Iter { iter, wrap: None }
    }

    fn iter(self) -> Option<usize> {
        match self {
            Dim::Iter { iter, .. } => Some(iter),
            Dim::Fixed | Dim::Blocks { .. } => None,
        }
    }
}

/// Which tile of an edge a domain index reads or writes: a projection of the domain, each
/// coefficient zero or one, with an optional wrap ([`Dim`]).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TileMap {
    pub rows: Dim,
    pub cols: Dim,
}

impl TileMap {
    /// Whether the edge's tile changes with domain iterator `i`.
    pub fn uses(&self, i: usize) -> bool {
        self.rows.iter() == Some(i) || self.cols.iter() == Some(i)
    }
}

/// How an edge's tiles lie in GDDR.
#[derive(Clone, Debug)]
pub enum Layout {
    /// Tiles of its format at the reference's grid (a block of a parent where the reference says).
    Tiles(TensorRef),
    /// A one-row result's data rows, written again packed `[K / 32, 32]` as a product's `A` reads
    /// them: no packing op (`tensor::packed_twin_writes`).
    PackedRow(DramTensor),
    /// A few-row BF16 result's data rows, written again stacked, `rows` a tile
    /// (`tensor::stack_writes`).
    StackedRows { stack: DramTensor, rows: usize },
    /// A one-row operand's tiles (`tiles`, which a record names) also packed `[K / 32, 32]`
    /// (`row`, `tensor::pack_row`): read from the packed row into slots it is then held in, a
    /// tile holding 32 terms.
    Packed { tiles: TensorRef, row: TensorRef },
    /// A BF16 operand of a few rows (`tiles`) read from `stack` instead, which holds its first
    /// `rows` rows alone, `32 / rows` tiles' in one (`tensor::stack_rows`).
    Stacked {
        tiles: TensorRef,
        stack: TensorRef,
        rows: usize,
    },
}

/// An operand or result: where it lies, which tile each domain index reads ([`TileMap`]), and
/// its element type and format at the edge (formats are edge data: ADR 0004).
#[derive(Clone, Debug)]
pub struct Access {
    pub layout: Layout,
    pub map: TileMap,
    pub elem: Elem,
    /// A ragged last tile row is read only to the rows that hold data, where the mover can
    /// (`tt_isa::dm::record::gather_rows`); otherwise whole tiles.
    pub live_rows: bool,
}

impl Access {
    pub fn format(&self) -> TileFormat {
        match self.elem {
            Elem::Packed(f) => f,
            _ => TileFormat::FP32,
        }
    }
}

/// What may change an op's bits, stated once (S2): every reduction iterator's
/// [`ReductionContract`] is in the domain; the rest is the body's.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum NumericContract {
    /// The body's own semantics, fixed by the SFPU interpreter model (`sfpu::ops::reference_op`,
    /// `sfpu::reduce::reference`), rounded once at the pack to the result's format.
    Program,
}

/// The most operands a body reads: `A`, `B` and a ternary op's `C`.
pub const MAX_OPERANDS: usize = 3;

/// A run's L1 and programs ([`Microkernel::code`]).
pub struct RunCode {
    /// Each operand's first slot, `None` for one the body reads no tiles of (or past the
    /// operands it has).
    pub operands: [Option<u64>; MAX_OPERANDS],
    /// Where a chunk reloads its item's partial ([`Combine::GddrPartials`]).
    pub prior: Option<u64>,
    /// The results' first slot.
    pub out: u64,
    /// The results' slot stride, where a run is a block ([`Microkernel::block`]).
    pub stride: u64,
    /// Where a block's first operand is held for more terms than the chunk's: the terms its
    /// slots hold and their first slot (read once and kept while they repeat on a unit). `None`:
    /// the chunk's terms, at its slot in [`RunCode::operands`].
    pub resident: Option<(std::ops::Range<usize>, u64)>,
    pub mop: [Option<MopConfig>; 3],
    pub init: Vec<SemaphoreInit>,
    pub roles: Arc<[Vec<Instruction>; 3]>,
    pub loops: Arc<[Vec<crate::code::Loop>; 3]>,
}

/// What the passes ask a body for, one run at a time.
#[derive(Copy, Clone, Debug)]
pub enum At<'a> {
    /// A run of `len` items, staged in `half` of the arena where pipelined; `held[o]`: operand
    /// `o`'s one tile is read once a run and held.
    Run {
        len: usize,
        half: Option<u8>,
        held: &'a [bool],
    },
    /// One chunk of `count` terms of one item ([`Combine::GddrPartials`]): `prior`, a partial to
    /// reload first; `last`, the chunk that folds.
    Item {
        prior: bool,
        count: usize,
        last: bool,
    },
    /// One chunk of a block's terms ([`Microkernel::block`]).
    Block(&'a Chunk),
}

impl At<'_> {
    /// A refusal of a run this body has no code for.
    pub fn refused(&self) -> TensorError {
        TensorError::Shape(match self {
            At::Run { .. } => "this body runs in blocks of output tiles".into(),
            At::Item { .. } => "this body carries no partials through GDDR".into(),
            At::Block(_) => "this body computes no blocks".into(),
        })
    }
}

/// A body as the passes see it: the only op-specific code they call.
pub trait Microkernel {
    /// The labels of a job's two lists, the gather's and the scatter's, for a run or (`chunked`)
    /// a chunk of a reduction's terms.
    fn lists(&self, chunked: bool) -> [&'static str; 2];
    /// The most items a run holds, in the whole arena or (`half`) in half of it for a run
    /// double-buffered with the next; `None` where not one item fits.
    fn group(&self, half: bool) -> Option<usize>;
    /// The L1 run `at` needs, declared ([`crate::l1::Requirements`]) and placed by the
    /// allocation pass ([`allocate`]); the same requirements, by identity, for the same shape.
    fn needs(&self, at: &At<'_>) -> Result<Arc<crate::l1::Requirements>>;
    /// Run `at`'s slots and programs, over the L1 it was given.
    fn code(&self, at: &At<'_>, l1: &crate::l1::Placed) -> Result<RunCode>;
    /// Where a run is a block of the domain's two parallel iterators' tiles, how they are cut
    /// ([`Blocks`]); `None` where a run is consecutive items ([`Microkernel::group`]).
    fn block(&self) -> Option<Blocks<'_>> {
        None
    }
    /// Whether the body transposes operand `o`'s tiles itself (at unpack) where its map stores
    /// them transposed, so that the mover reads them as they lie.
    fn transposes(&self, o: usize) -> bool {
        let _ = o;
        false
    }
    /// Whether the body takes operand `o`, laid by column in GDDR, into its slots by column (each
    /// column's `K` tiles consecutive), so that its gathers read it a column a request
    /// (`record::REF_L1_BY_COLUMN`). The lowering marks the gathers where this says so, and only
    /// there: the body's kernels and the mover must agree on the order.
    fn by_column(&self, o: usize) -> bool {
        let _ = o;
        false
    }
    /// Over how many channels operand `o`, transposed and one tile row of an interleaved tensor
    /// whose `K` tiles start on a channel boundary, lies in the body's slots a channel's run after
    /// another (`K` tile `kk` at slot `(kk % n) * (K / n) + kk / n`), so that its gathers read it a
    /// run a request (`tensor::channel_runs`); `None`, in `K` order. The lowering reads it so
    /// where this says so, and only there: the body's kernels and the mover must agree on the
    /// order.
    fn channel_runs(&self, o: usize) -> Option<usize> {
        let _ = o;
        None
    }
    /// Whether operand `o`'s slots keep its tiles from a unit's run to its next, so that a run
    /// needing the same tiles in the same slots reads none.
    fn holds(&self, o: usize) -> bool {
        let _ = o;
        false
    }
}

/// How a body's blocks cut the two parallel iterators' tiles: `rows` tile rows a block, rows
/// outer, and the columns `cols`.
pub struct Blocks<'a> {
    pub rows: usize,
    pub cols: Cols<'a>,
    /// Consecutive blocks of a unit staged in alternating halves of the arena.
    pub pipelined: bool,
}

/// A block's columns: every `n` (the last ragged), or these runs in this order.
pub enum Cols<'a> {
    Every(usize),
    Runs(&'a [std::ops::Range<usize>]),
}

/// One chunk of a block's terms, as the lowering asks the body for its code.
#[derive(Clone, Debug)]
pub struct Chunk {
    /// The chunk's place in the block's chain, and its first term.
    pub c: usize,
    pub k0: usize,
    /// `[rows, count, cols]` tiles.
    pub tiles: [usize; 3],
    /// The rows of the block's last tile row that hold data (32 where it is whole).
    pub live: u32,
    /// The arena half it is staged in, where it is.
    pub half: Option<u8>,
}

/// The tile-generic op.
pub struct TileOp {
    pub domain: Vec<Iter>,
    pub operands: Vec<Access>,
    /// What the op writes; the first is the result tensor, allocated when it is built
    /// ([`TileOp::build`]).
    pub results: Vec<Access>,
    pub body: Box<dyn Microkernel>,
    pub contract: NumericContract,
    /// The result tensor's shape and element type.
    pub out: ([usize; 2], Elem),
    /// Per unit, the lowest L1 address a read ahead of its first run may write: a
    /// data-independent read (a `STREAM`ed contraction operand) at or above it is read ahead
    /// of the unit's barrier ([`lower`]). Empty: nothing is read ahead.
    pub ahead: Vec<Option<u64>>,
    /// Units that read the same strip of the contraction's first operand, and with
    /// [`Share::b_holders`] of its second, share its reads (X4): a few holders read it from
    /// GDDR, the others copy it from a holder's L1 ([`distribute::Shared`], [`reuse`]). `None`:
    /// each unit reads its own.
    pub share: Option<Share>,
    /// The tensors its operands are blocks of, and what it writes besides its result (a packed
    /// twin): what the L2 graph's node names ([`crate::graph::OpDesc`]). The result is added
    /// where it is placed ([`TileOp::build`]); a product's are its caller's to declare.
    pub reads: Vec<crate::graph::Declared>,
    pub writes: Vec<crate::graph::Declared>,
}

/// How an op's units share their reads ([`TileOp::share`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Share {
    /// Most holders in a group of units that read the same strip.
    pub holders: usize,
    /// Most holders in a column group of units that read the same strip of the second operand;
    /// `None`: it is not shared.
    pub b_holders: Option<usize>,
    /// Each unit's tile, as the session names it: where a copy reads and a credit goes.
    pub tiles: std::sync::Arc<[(u8, u8)]>,
    /// Shared by multicast over the units' grid instead of pulled, `(A, B)`
    /// ([`crate::tensor::Reuse::Multicast`], [`multicast`]); `None`: pulled ([`reuse`]).
    pub multicast: Option<(bool, bool)>,
    /// Pulled with `A` early ([`reuse::pull`]): a holder gathers `A` alone and credits its
    /// readers before it gathers `B`, and a reader gathers its `B` before it waits for and copies
    /// `A`. Only where `B` is not shared (a one-tile-row product, `tensor::thin_share`).
    pub early: bool,
}

impl TileOp {
    /// The domain's parallel iterators, outermost first.
    pub fn parallel(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.domain.len()).filter(|&i| self.domain[i].kind == IterKind::Parallel)
    }

    /// The domain's reduction iterators, outermost first.
    pub fn reductions(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.domain.len()).filter(|&i| self.domain[i].kind != IterKind::Parallel)
    }

    /// Output items: one for each index of the parallel iterators, row-major.
    pub fn items(&self) -> usize {
        self.parallel().map(|i| self.domain[i].tiles()).product()
    }

    /// Tiles of input each item folds: the reduction iterators' tiles.
    pub fn weight(&self) -> usize {
        self.reductions().map(|i| self.domain[i].tiles()).product()
    }

    /// Checks what every pass relies on: each map names iterators of the domain, and each
    /// iterator is read by some operand.
    pub fn check(&self) -> Result<()> {
        let n = self.domain.len();
        if self.operands.len() > MAX_OPERANDS {
            return Err(TensorError::Shape(format!(
                "{} operands: a body reads at most {MAX_OPERANDS}",
                self.operands.len()
            )));
        }
        for a in self.operands.iter().chain(&self.results) {
            for d in [a.map.rows, a.map.cols] {
                if let Dim::Iter { iter, wrap } = d {
                    if iter >= n || wrap == Some(0) {
                        return Err(TensorError::Shape(format!(
                            "a tile map names iterator {iter} (wrap {wrap:?}) of a {n}-iterator \
                             domain"
                        )));
                    }
                }
                if d == (Dim::Blocks { by: 0 }) {
                    return Err(TensorError::Shape("column blocks of 0 tiles".into()));
                }
            }
        }
        if let Some(i) = (0..n).find(|&i| !self.operands.iter().any(|a| a.map.uses(i))) {
            return Err(TensorError::Shape(format!(
                "domain iterator {i} is read by no operand"
            )));
        }
        Ok(())
    }

    /// The op's work: its result allocated, its items dealt over `units` ([`distribute::deal`])
    /// and each run lowered to a job ([`lower::jobs`]).
    pub fn build(&mut self, alloc: &mut DramAlloc, units: usize, overlap: Overlap) -> Result<Work> {
        self.build_into(alloc, units, overlap, None)
    }

    /// [`TileOp::build`] with its result written into `into` where given (a tensor the caller
    /// holds, or a view of one: [`DramTensor::cols_view`]), of the result's shape and element;
    /// the work's `out` then names `into`'s slots and owns none of them.
    pub fn build_into(
        &mut self,
        alloc: &mut DramAlloc,
        units: usize,
        overlap: Overlap,
        into: Option<&DramTensor>,
    ) -> Result<Work> {
        self.check()?;
        let ([rows, cols], elem) = self.out;
        let out = match into {
            Some(t) => {
                if [t.rows, t.cols] != [rows, cols] || t.elem != elem {
                    return Err(TensorError::Shape(format!(
                        "a [{rows}, {cols}] {elem:?} result into a [{}, {}] {:?} tensor",
                        t.rows, t.cols, t.elem
                    )));
                }
                t.alias()
            }
            None => DramTensor::alloc_elem(alloc, rows, cols, elem)?,
        };
        if let Some(first) = self.results.first_mut() {
            first.layout = Layout::Tiles(out.tensor_ref());
        }
        let built = self.jobs_described(units, overlap, 0);
        match built {
            Ok((jobs, tile)) => {
                let mut writes = self.writes.clone();
                writes.push(crate::graph::Declared::of_tensor(&out));
                let desc = crate::graph::OpDesc {
                    name: "tile op",
                    reads: self.reads.clone(),
                    writes,
                    tiles: Vec::new(),
                    agent: None,
                    parts: Vec::new(),
                    products: Vec::new(),
                }
                .with_tile(tile);
                Ok(Work { out, jobs, desc })
            }
            Err(e) => {
                drop(out);
                alloc.reclaim();
                Err(e)
            }
        }
    }

    /// The op as the L2 graph describes it, dealt as `deal` ([`crate::graph::TileDesc`]).
    pub fn describe(&self, deal: &distribute::Deal) -> crate::graph::TileDesc {
        let edge = |a: &Access| crate::graph::EdgeDesc {
            map: a.map,
            format: a.format(),
            live_rows: a.live_rows,
        };
        crate::graph::TileDesc {
            domain: self.domain.clone(),
            operands: self.operands.iter().map(edge).collect(),
            results: self.results.iter().map(edge).collect(),
            deal: deal.clone(),
        }
    }

    /// The jobs of an op whose results are already placed: its items dealt over `units` and each
    /// run lowered. Several ops' jobs make one [`Work`] this way (a batch of products into one
    /// result).
    pub fn jobs(&self, units: usize, overlap: Overlap) -> Result<Vec<crate::tensor::Job>> {
        self.jobs_from(units, overlap, 0)
    }

    /// [`TileOp::jobs_from`], and the op as it was dealt ([`TileOp::describe`]).
    pub fn jobs_described(
        &self,
        units: usize,
        overlap: Overlap,
        first: usize,
    ) -> Result<(Vec<crate::tensor::Job>, crate::graph::TileDesc)> {
        self.check()?;
        let deal = distribute::deal(self, units, overlap)?;
        let tile = self.describe(&deal);
        // In a planned capture, what the L2 graph's passes decided for this tile op, held to its
        // layout in the plan pass (`crate::graph::Decisions`): a moved layout refuses the capture.
        let decided = crate::graph::decision_for(tile.layout_hash())
            .map_err(|e| TensorError::Trace(crate::trace::TraceError::Planned(e.to_string())))?;
        if let Some(d) = decided {
            apply(d);
        }
        let jobs = self.lower_dealt(&deal, units, first)?;
        Ok((jobs, tile))
    }

    /// [`TileOp::jobs`], the first job the `first`-th of its work: job `j` runs on unit
    /// `j % units`, so a unit's runs and halves continue from the jobs before.
    pub fn jobs_from(
        &self,
        units: usize,
        overlap: Overlap,
        first: usize,
    ) -> Result<Vec<crate::tensor::Job>> {
        self.jobs_described(units, overlap, first)
            .map(|(jobs, _)| jobs)
    }

    /// Lower the op as `deal` dealt it.
    fn lower_dealt(
        &self,
        deal: &distribute::Deal,
        units: usize,
        first: usize,
    ) -> Result<Vec<crate::tensor::Job>> {
        let depth = channels::check(self, deal)?;
        let mut jobs = lower::jobs(self, deal, units, first)?;
        if let (Some(shared), Some(share)) = (&deal.shared, &self.share) {
            match share.multicast {
                Some(_) => multicast::push(&mut jobs, units, first, shared, &share.tiles)?,
                None => reuse::pull(&mut jobs, units, first, shared, &share.tiles, share.early)?,
            }
        }
        // The streams are as deep as the session will make them: two where a job's kernels are
        // staged in halves (`session::segments::streaming_segments`).
        debug_assert!(
            jobs.iter().flatten().all(|step| match step {
                crate::tensor::Step::Kernel { half, .. } => half.is_some() == (depth == 2),
                _ => true,
            }),
            "channels {depth} deep for kernels staged otherwise"
        );
        Ok(jobs)
    }
}
