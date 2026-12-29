//! The L2 graph (`docs/guide/traced-execution.md`): a capture's ops as
//! nodes, each with what it is ([`OpDesc`]: a [`TileOp`]'s domain, maps, edge formats and deal, or
//! an opaque op's name), and its edges from tensor identity, the allocation serial a tensor and
//! its views share (`tensor::Slots`). Built from the enriched [`OpRecord`]s as a capture ends
//! (`Session`'s plan pass), above the lowered words: the graph later passes (G1's sharded edges,
//! G2's epilogues) decide over, applied at [`TileOp::jobs_from`] keyed by op index and checked by
//! the op's [`OpDesc::layout_hash`] ([`Decisions`]).
//!
//! **Every op says what it is.** A captured op's record holds its description, which no op can
//! leave out: `Session`'s submission takes one, so an op without one does not compile. An opaque op
//! names every tensor it touches, the ones it mutates in place in both its reads and its writes (a
//! KV cache's update, an in-place rope), and the persistent ones too (a weight, a table, a cache).
//!
//! **Each declared tensor carries where it lies** ([`Declared`]): its allocation's GDDR extents,
//! by channel. The barrier analysis (`crate::barriers`) checks the declaration against what the
//! op's movers touch: a tensor the op declares but none of its moves reaches is moved by an agent
//! the analysis cannot see (the mesh's E1s, [`OpDesc::moved_by`]), and the barriers on both sides
//! of the op are kept.
//!
//! **The oracle** is the residency graph (`residency::Graph::from_capture_by_owner`), which finds
//! the same tensors from the other side: the GDDR addresses each op's lowered words move, a list
//! read ahead charged to the op it reads for wherever the session moved it. The two
//! must agree op by op on the internal tensors read and written, and on whether an op reads or
//! writes anything allocated before the capture ([`check_against`]).
//!
//! [`TileOp`]: crate::tile_op::TileOp
//! [`TileOp::jobs_from`]: crate::tile_op::TileOp::jobs_from
//! [`OpRecord`]: crate::trace::OpRecord

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;
use std::sync::{Arc, Mutex};

use tt_isa::format::TileFormat;

use crate::tensor::{DramTensor, Placement, Slots};
use crate::tile_op::distribute::Deal;
use crate::tile_op::{Iter, TileMap};
use crate::trace::OpRecord;

/// A tensor's identity: the serial of the allocation it is, or is a view of
/// (`tensor::Slots`), unique for the session's life.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TensorId(u64);

impl TensorId {
    /// GDDR of the session's own that is no tensor's: a saved trace's regions.
    const NO_TENSOR: TensorId = TensorId(u64::MAX);

    pub(crate) fn of(p: &Slots) -> TensorId {
        TensorId(p.serial())
    }

    /// The serial of its allocation.
    pub(crate) fn serial(self) -> u64 {
        self.0
    }

    /// The identity of `t`, or of the tensor `t` is a view of.
    pub fn of_tensor(t: &DramTensor) -> TensorId {
        TensorId::of(&t.placement)
    }
}

/// One edge of a [`TileDesc`]: which tile each domain index reads, and its format at the edge
/// (ADR 0004).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EdgeDesc {
    pub map: TileMap,
    pub format: TileFormat,
    pub live_rows: bool,
}

/// A [`crate::tile_op::TileOp`] as built: its domain, its edges and how its items were dealt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TileDesc {
    pub domain: Vec<Iter>,
    pub operands: Vec<EdgeDesc>,
    pub results: Vec<EdgeDesc>,
    pub deal: Deal,
}

impl TileDesc {
    /// Whether a reduction of it combines its partials through its results in GDDR
    /// ([`crate::tile_op::Combine::GddrPartials`]): it reads back what it writes.
    pub fn reloads_results(&self) -> bool {
        self.domain.iter().any(|i| {
            matches!(
                i.kind,
                crate::tile_op::IterKind::Reduction(crate::tile_op::ReductionContract {
                    combine: crate::tile_op::Combine::GddrPartials { .. }
                })
            )
        })
    }

    /// A hash of its layout: domain, maps, formats and deal, no address in them. What a decision
    /// about it is checked by ([`Decisions`]).
    pub fn layout_hash(&self) -> u64 {
        fnv(format!("{self:?}").as_bytes())
    }
}

/// A tensor an op declares ([`OpDesc`]): its identity, and the GDDR its allocation lies in, as
/// `(channel, base, bytes)` a channel ([`Slots`]'s extents; a view names its allocation's).
/// A tensor known only by its identity (a unit test's) has none, and nothing checks it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Declared {
    pub id: TensorId,
    pub gddr: Vec<(u8, u64, u64)>,
}

impl Declared {
    pub(crate) fn of(p: &Slots) -> Declared {
        Declared {
            id: TensorId::of(p),
            gddr: p.extents().collect(),
        }
    }

    /// The declaration of `t`, or of the tensor `t` is a view of.
    pub fn of_tensor(t: &DramTensor) -> Declared {
        Declared::of(&t.placement)
    }

    /// GDDR of the session's own, which is no tensor's.
    fn of_ranges(ranges: &[tt_isa::dram::DramRange]) -> Declared {
        let gddr = |r: &tt_isa::dram::DramRange| (r.channel().index(), r.offset(), r.len());
        Declared {
            id: TensorId::NO_TENSOR,
            gddr: ranges.iter().map(gddr).collect(),
        }
    }

    /// A tensor known by its identity alone: nothing checks where it lies.
    #[cfg(test)]
    pub(crate) fn id_only(id: TensorId) -> Declared {
        Declared {
            id,
            gddr: Vec::new(),
        }
    }

    /// A unit test's tensor `serial`, lying in `gddr`.
    #[cfg(test)]
    pub(crate) fn test(serial: u64, gddr: Vec<(u8, u64, u64)>) -> Declared {
        Declared {
            id: TensorId(serial),
            gddr,
        }
    }
}

/// What a captured op is ([`crate::trace::OpRecord::desc`]): its name, every tensor it touches,
/// and the tile ops it was built from, if any (none for an op not yet built as one). A tensor it
/// updates in place is in both lists.
///
/// **A joined op** (several submitted as one, [`OpDesc::ordered`], [`OpDesc::join`]) keeps its
/// parts in order ([`OpDesc::parts`]), each with its own tensors. Nothing inside one op is a
/// barrier: its units run their shares of it at once, each unit its share of each part in turn.
/// So a part may follow an earlier one only on the same unit, and the barrier analysis and the
/// residency plan, which both take an op's boundary as what orders, are right for a joined op only
/// where no part reads or overwrites what an earlier part wrote (or overwrites what it read) on
/// another unit. Parts that need that are separate ops, with a barrier between them. Two checks
/// hold it (`docs/guide/mixture-of-experts.md`): the declarations at submission
/// ([`OpDesc::part_conflict`]) and the moves at the capture's end (`crate::barriers::check_parts`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpDesc {
    pub name: &'static str,
    pub reads: Vec<Declared>,
    pub writes: Vec<Declared>,
    pub tiles: Vec<TileDesc>,
    /// The agent outside the session's movers that moves its tensors, if any
    /// ([`OpDesc::moved_by`]): its lists only signal and wait for it.
    pub agent: Option<&'static str>,
    /// A joined op's parts, in order, each its own tensors (their union is `reads` and `writes`);
    /// empty for an op of one part.
    pub parts: Vec<Part>,
    /// How its products were cut into work, while a capture counts its ops.
    pub products: Vec<crate::tensor::ProductPlan>,
}

/// One part of a joined op ([`OpDesc::parts`]): its name and the tensors it reads and writes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    pub name: &'static str,
    pub reads: Vec<Declared>,
    pub writes: Vec<Declared>,
}

/// Why a joined op's parts cannot share one op ([`OpDesc::part_conflict`]): part `later` touches
/// `tensor`, which part `earlier` wrote (or, for a write, read).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartConflict {
    pub earlier: usize,
    pub later: usize,
    pub tensor: TensorId,
    /// What `later` does to it: `"reads"` or `"writes"`.
    pub how: &'static str,
}

impl std::fmt::Display for PartConflict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "part {} {} {:?}, which part {} {}: the two need a barrier between them (separate ops)",
            self.later,
            self.how,
            self.tensor,
            self.earlier,
            match self.how {
                "reads" => "writes",
                _ => "reads or writes",
            }
        )
    }
}

impl OpDesc {
    /// Op `name`, which reads `reads` and writes `writes`.
    pub fn new<'a>(
        name: &'static str,
        reads: impl IntoIterator<Item = &'a DramTensor>,
        writes: impl IntoIterator<Item = &'a DramTensor>,
    ) -> OpDesc {
        OpDesc {
            name,
            reads: reads.into_iter().map(Declared::of_tensor).collect(),
            writes: writes.into_iter().map(Declared::of_tensor).collect(),
            tiles: Vec::new(),
            agent: None,
            parts: Vec::new(),
            products: Vec::new(),
        }
    }

    /// [`OpDesc::new`] from placements.
    pub(crate) fn placed<'a>(
        name: &'static str,
        reads: impl IntoIterator<Item = &'a Placement>,
        writes: impl IntoIterator<Item = &'a Placement>,
    ) -> OpDesc {
        OpDesc {
            name,
            reads: reads.into_iter().map(|p| Declared::of(p)).collect(),
            writes: writes.into_iter().map(|p| Declared::of(p)).collect(),
            tiles: Vec::new(),
            agent: None,
            parts: Vec::new(),
            products: Vec::new(),
        }
    }

    /// It also reads `t`.
    pub fn reading(mut self, t: &DramTensor) -> OpDesc {
        self.reads.push(Declared::of_tensor(t));
        self
    }

    /// It also reads `ranges`, the session's own GDDR, which is no tensor's.
    pub(crate) fn reading_ranges(mut self, ranges: &[tt_isa::dram::DramRange]) -> OpDesc {
        self.reads.push(Declared::of_ranges(ranges));
        self
    }

    /// It also writes `ranges`, the session's own GDDR, which is no tensor's.
    pub(crate) fn writing_ranges(mut self, ranges: &[tt_isa::dram::DramRange]) -> OpDesc {
        self.writes.push(Declared::of_ranges(ranges));
        self
    }

    /// It also writes `t`.
    pub fn writing(mut self, t: &DramTensor) -> OpDesc {
        self.writes.push(Declared::of_tensor(t));
        self
    }

    /// Whether it reads the tensor `id`.
    pub fn reads_id(&self, id: TensorId) -> bool {
        self.reads.iter().any(|d| d.id == id)
    }

    /// Its tensors are moved by `agent`, outside the session's movers (the mesh's E1s): its own
    /// lists only signal and wait for it. The residency graph (the L2 graph's oracle) sees none
    /// of its tensors ([`check_against`]); the barrier analysis keeps the barriers on both sides.
    pub fn moved_by(mut self, agent: &'static str) -> OpDesc {
        self.agent = Some(agent);
        self
    }

    /// It was built from the tile op `t`, whose results are what it writes. One that combines its
    /// partials through them ([`TileDesc::reloads_results`]) reads them too.
    pub fn with_tile(mut self, t: TileDesc) -> OpDesc {
        if t.reloads_results() {
            for w in self.writes.clone() {
                if !self.reads_id(w.id) {
                    self.reads.push(w);
                }
            }
        }
        self.tiles.push(t);
        self
    }

    /// One op of several submitted as one (`other`'s tensors and tile ops joined to its own), its
    /// parts in order: its own (or its parts), then `other`'s ([`OpDesc::parts`]).
    pub fn join(mut self, other: OpDesc) -> OpDesc {
        let mut parts = self.take_parts();
        let mut other = other;
        parts.extend(other.take_parts());
        self.reads.extend(other.reads);
        self.writes.extend(other.writes);
        self.tiles.extend(other.tiles);
        self.agent = self.agent.or(other.agent);
        self.products.extend(other.products);
        self.parts = parts;
        self
    }

    /// Op `name` made of `parts` in order, one joined op ([`OpDesc::parts`]): their tensors, tile
    /// ops and agent together, each part's own kept.
    pub fn ordered(name: &'static str, parts: impl IntoIterator<Item = OpDesc>) -> OpDesc {
        let mut out = OpDesc {
            name,
            reads: Vec::new(),
            writes: Vec::new(),
            tiles: Vec::new(),
            agent: None,
            parts: Vec::new(),
            products: Vec::new(),
        };
        for p in parts {
            out = out.join(p);
        }
        out.name = name;
        out
    }

    /// Its parts, its own tensors as its one part where it has none, emptied.
    fn take_parts(&mut self) -> Vec<Part> {
        match self.parts.is_empty() {
            true if self.reads.is_empty() && self.writes.is_empty() && self.tiles.is_empty() => {
                Vec::new()
            }
            true => vec![Part {
                name: self.name,
                reads: self.reads.clone(),
                writes: self.writes.clone(),
            }],
            false => std::mem::take(&mut self.parts),
        }
    }

    /// The first pair of its parts that cannot share one op by what they declare: a later part
    /// reading a tensor an earlier one writes, or writing one an earlier one reads or writes (a
    /// view is its tensor). `None` for an op of fewer than two parts, or one an agent moves (the
    /// mesh's folded exchanges, which its E1 runs in order).
    pub fn part_conflict(&self) -> Option<PartConflict> {
        if self.parts.len() < 2 || self.agent.is_some() {
            return None;
        }
        for (later, q) in self.parts.iter().enumerate().skip(1) {
            for (earlier, p) in self.parts[..later].iter().enumerate() {
                let writes = |d: &Declared| p.writes.iter().any(|w| w.id == d.id);
                let reads = |d: &Declared| p.reads.iter().any(|r| r.id == d.id);
                if let Some(d) = q.reads.iter().find(|d| writes(d)) {
                    return Some(PartConflict {
                        earlier,
                        later,
                        tensor: d.id,
                        how: "reads",
                    });
                }
                if let Some(d) = q.writes.iter().find(|d| writes(d) || reads(d)) {
                    return Some(PartConflict {
                        earlier,
                        later,
                        tensor: d.id,
                        how: "writes",
                    });
                }
            }
        }
        None
    }

    /// An op of a test's hand-made capture, which touches nothing.
    #[cfg(test)]
    pub(crate) fn test() -> OpDesc {
        OpDesc {
            name: "test",
            reads: Vec::new(),
            writes: Vec::new(),
            tiles: Vec::new(),
            agent: None,
            parts: Vec::new(),
            products: Vec::new(),
        }
    }

    /// A hash of its layout, no address in it: its name, how many tensors it reads and writes,
    /// and each tile op's domain, maps, formats and deal. What a decision about the op is checked
    /// by ([`Decisions`]).
    pub fn layout_hash(&self) -> u64 {
        let text = format!(
            "{}|{}|{}|{:?}",
            self.name,
            self.reads.len(),
            self.writes.len(),
            self.tiles
        );
        fnv(text.as_bytes())
    }
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    })
}

static PARTS_UNDECLARED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A negative control for [`OpDesc::part_conflict`]: a joined op whose parts declare a dependency
/// is submitted as one op all the same, left to the capture's check of the moves
/// (`crate::barriers::check_parts`). **Results may be wrong.** Process-wide; never for real work.
#[doc(hidden)]
pub fn probe_parts_undeclared(on: bool) {
    PARTS_UNDECLARED.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Why `desc`'s parts cannot be submitted as one op ([`OpDesc::part_conflict`]), unless the probe
/// [`probe_parts_undeclared`] is on.
pub(crate) fn submitted_conflict(desc: &OpDesc) -> Option<PartConflict> {
    match PARTS_UNDECLARED.load(std::sync::atomic::Ordering::Relaxed) {
        true => None,
        false => desc.part_conflict(),
    }
}
/// A tensor as the graph names it.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Tensor {
    /// Allocated during the capture: its index in the capture's allocation log
    /// (`tensor::DramAlloc::take_log`), as the residency graph numbers it.
    Internal(usize),
    /// Allocated before it: a weight, a cache, a table, an input.
    External(TensorId),
}

/// One captured op.
#[derive(Clone, Debug)]
pub struct Node {
    pub label: &'static str,
    pub what: &'static str,
    pub desc: Arc<OpDesc>,
    pub layout_hash: u64,
    pub reads: BTreeSet<Tensor>,
    pub writes: BTreeSet<Tensor>,
}

/// A producer's output read by a later op: `from` the last op before `to` that wrote `tensor`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Edge {
    pub from: usize,
    pub to: usize,
    pub tensor: Tensor,
}

/// A capture's L2 graph.
#[derive(Clone, Debug, Default)]
pub struct Graph {
    /// By op index.
    pub nodes: Vec<Node>,
    /// In consumer order, then producer.
    pub edges: Vec<Edge>,
}

impl Graph {
    /// The graph of a capture's `ops`, whose tensors allocated during it are `allocs`, in order.
    pub(crate) fn from_records(ops: &[OpRecord], allocs: &[Slots]) -> Graph {
        let serials: HashMap<TensorId, usize> = allocs
            .iter()
            .enumerate()
            .map(|(i, p)| (TensorId::of(p), i))
            .collect();
        let name = |id: TensorId| match serials.get(&id) {
            Some(&i) => Tensor::Internal(i),
            None => Tensor::External(id),
        };
        let mut nodes = Vec::with_capacity(ops.len());
        let mut edges = Vec::new();
        let mut last_writer: BTreeMap<Tensor, usize> = BTreeMap::new();
        for (k, rec) in ops.iter().enumerate() {
            let reads: BTreeSet<Tensor> = rec.desc.reads.iter().map(|d| name(d.id)).collect();
            let writes: BTreeSet<Tensor> = rec.desc.writes.iter().map(|d| name(d.id)).collect();
            for &t in &reads {
                if let Some(&from) = last_writer.get(&t) {
                    edges.push(Edge {
                        from,
                        to: k,
                        tensor: t,
                    });
                }
            }
            for &t in &writes {
                last_writer.insert(t, k);
            }
            nodes.push(Node {
                label: rec.label,
                what: rec.what,
                layout_hash: rec.desc.layout_hash(),
                desc: rec.desc.clone(),
                reads,
                writes,
            });
        }
        Graph { nodes, edges }
    }

    /// The ops each op reads a tensor of: its producers.
    pub fn producers(&self, k: usize) -> BTreeSet<usize> {
        self.edges
            .iter()
            .filter(|e| e.to == k)
            .map(|e| e.from)
            .collect()
    }
}

/// Where the graph and the oracle part, op by op.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Diff {
    /// `(op, label, what, the graph's side, the oracle's)`, one line a disagreement.
    pub lines: Vec<String>,
}

impl std::fmt::Display for Diff {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for l in &self.lines {
            writeln!(f, "{l}")?;
        }
        Ok(())
    }
}

/// Whether `g` agrees with the residency graph `oracle` of the same capture: per op, the same
/// internal tensors read and written, and an external read (write) exactly where the oracle moved
/// bytes outside the capture's allocations. An op whose tensors an agent outside the movers moves
/// ([`OpDesc::moved_by`]) agrees where the oracle sees it move nothing.
pub fn check_against(g: &Graph, oracle: &crate::residency::Graph) -> Result<(), Diff> {
    let mut diff = Diff::default();
    if g.nodes.len() != oracle.ops.len() {
        diff.lines.push(format!(
            "ops: the graph has {}, the oracle {}",
            g.nodes.len(),
            oracle.ops.len()
        ));
        return Err(diff);
    }
    // The oracle's per-op reads and writes, from its tensors' uses.
    let mut seen: Vec<[BTreeSet<usize>; 2]> = vec![Default::default(); oracle.ops.len()];
    for (t, tensor) in oracle.tensors.iter().enumerate() {
        for u in &tensor.uses {
            if !u.reads.is_empty() {
                seen[u.op][0].insert(t);
            }
            if !u.writes.is_empty() {
                seen[u.op][1].insert(t);
            }
        }
    }
    for (k, (node, op)) in g.nodes.iter().zip(&oracle.ops).enumerate() {
        let internal = |s: &BTreeSet<Tensor>| -> BTreeSet<usize> {
            s.iter()
                .filter_map(|t| match t {
                    Tensor::Internal(i) => Some(*i),
                    Tensor::External(_) => None,
                })
                .collect()
        };
        let external = |s: &BTreeSet<Tensor>| s.iter().any(|t| matches!(t, Tensor::External(_)));
        let mut say = |what: &str, mine: String, theirs: String| {
            diff.lines.push(format!(
                "op {k} `{}` ({}, {}): {what}: the graph {mine}, the oracle {theirs}",
                node.label, node.what, node.desc.name
            ));
        };
        if let Some(agent) = node.desc.agent {
            // Its tensors are `agent`'s to move: the oracle, which reads the session's movers,
            // must see none of them.
            if !seen[k][0].is_empty() || !seen[k][1].is_empty() || op.external != [0, 0] {
                say(
                    "moves",
                    format!("none (moved by {agent})"),
                    format!("{:?} {:?} {:?}", seen[k][0], seen[k][1], op.external),
                );
            }
            continue;
        }
        for (side, mine, theirs) in [
            ("reads", internal(&node.reads), &seen[k][0]),
            ("writes", internal(&node.writes), &seen[k][1]),
        ] {
            if &mine != theirs {
                say(side, format!("{mine:?}"), format!("{theirs:?}"));
            }
        }
        for (side, mine, bytes) in [
            ("external reads", external(&node.reads), op.external[0]),
            ("external writes", external(&node.writes), op.external[1]),
        ] {
            if mine != (bytes > 0) {
                say(side, format!("{mine}"), format!("{bytes} bytes"));
            }
        }
    }
    match diff.lines.is_empty() {
        true => Ok(()),
        false => Err(diff),
    }
}

/// What a planned capture applies to a tile op at [`crate::tile_op::TileOp::jobs_described`]. G0
/// makes none: the first kind comes with G1.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Decision {
    /// A test's marker, which changes nothing: it proves a decision reaches its tile op.
    #[cfg(test)]
    Mark,
}

/// The decisions of a plan pass, by (op index, the op's `k`-th tile op), each held to the layout
/// hash its tile op had there ([`TileDesc::layout_hash`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Decisions {
    by_tile: BTreeMap<(usize, usize), (u64, Decision)>,
}

impl Decisions {
    /// Decide `d` for op `index`'s `k`-th tile op, whose layout hashed to `layout` in the plan pass.
    pub fn insert(&mut self, (index, k): (usize, usize), layout: u64, d: Decision) {
        self.by_tile.insert((index, k), (layout, d));
    }

    pub fn is_empty(&self) -> bool {
        self.by_tile.is_empty()
    }

    /// The decision for op `index`'s `k`-th tile op, now laid out as `layout`: `Err` where its
    /// layout moved since the plan pass, so the decision no longer names what it was made for.
    pub fn get(
        &self,
        (index, k): (usize, usize),
        layout: u64,
    ) -> Result<Option<&Decision>, StaleDecision> {
        match self.by_tile.get(&(index, k)) {
            None => Ok(None),
            Some((h, d)) if *h == layout => Ok(Some(d)),
            Some((h, _)) => Err(StaleDecision {
                index,
                tile: k,
                planned: *h,
                now: layout,
            }),
        }
    }
}

/// A decision whose tile op is no longer laid out as when it was made.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct StaleDecision {
    pub index: usize,
    pub tile: usize,
    pub planned: u64,
    pub now: u64,
}

impl std::fmt::Display for StaleDecision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "op {}'s tile op {} is laid out otherwise than in the plan pass ({:#x} -> {:#x}): its \
             decision is stale",
            self.index, self.tile, self.planned, self.now
        )
    }
}

/// The planned capture the session's thread is in: its decisions, the op being built and how many
/// of its tile ops were lowered so far.
struct Planned {
    decisions: Arc<Decisions>,
    op: usize,
    tile: usize,
}

thread_local! {
    static PLANNED: std::cell::RefCell<Option<Planned>> = const { std::cell::RefCell::new(None) };
}

/// A planned capture applying `decisions` begins on this thread; its first op is op 0.
pub(crate) fn enter_planned(decisions: Arc<Decisions>) {
    PLANNED.with(|p| {
        *p.borrow_mut() = Some(Planned {
            decisions,
            op: 0,
            tile: 0,
        })
    });
}

/// The capture ended (or never was planned).
pub(crate) fn leave_planned() {
    PLANNED.with(|p| *p.borrow_mut() = None);
}

/// Set the planned capture's place aside while it pauses for an op that is not its own
/// (`Session::paused_as`), for [`resume_planned`]. Nothing outside one.
pub(crate) fn suspend_planned() -> Suspended {
    Suspended(PLANNED.with(|p| p.borrow_mut().take()))
}

/// Take the planned capture up again where [`suspend_planned`] left it.
pub(crate) fn resume_planned(at: Suspended) {
    PLANNED.with(|p| *p.borrow_mut() = at.0);
}

/// What [`suspend_planned`] set aside.
pub(crate) struct Suspended(Option<Planned>);

/// The planned capture queued its op `next - 1`: the tile ops lowered from now on are op `next`'s.
pub(crate) fn op_queued(next: usize) {
    PLANNED.with(|p| {
        if let Some(p) = p.borrow_mut().as_mut() {
            p.op = next;
            p.tile = 0;
        }
    });
}

/// The decision for the tile op being lowered, laid out as `layout`, in a planned capture; `None`
/// outside one, or where none was made. Counts the tile op.
pub(crate) fn decision_for(layout: u64) -> Result<Option<Decision>, StaleDecision> {
    PLANNED.with(|p| {
        let mut p = p.borrow_mut();
        let Some(p) = p.as_mut() else {
            return Ok(None);
        };
        let at = (p.op, p.tile);
        p.tile += 1;
        p.decisions.get(at, layout).map(|d| d.cloned())
    })
}

static PROBE: Mutex<Option<Vec<(Graph, crate::residency::Graph)>>> = Mutex::new(None);

static CHECK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// A development probe: `TT_PROBE_L2_GRAPH=1` checks every unplanned capture's graph against its
/// oracle as the capture ends and panics on a disagreement, naming the op (the diff in
/// `target/l2_graph/`): a whole suite's captures checked in one run.
pub(crate) fn checking() -> bool {
    *CHECK.get_or_init(|| std::env::var_os("TT_PROBE_L2_GRAPH").is_some_and(|v| v == "1"))
}

/// A development probe: with it on, every capture that ends keeps its L2 graph beside its
/// residency graph (the oracle) for [`take_graphs`].
pub fn probe(on: bool) {
    *PROBE.lock().unwrap() = on.then(Vec::new);
}

pub(crate) fn probing() -> bool {
    PROBE.lock().unwrap().is_some()
}

pub(crate) fn keep(g: Graph, oracle: crate::residency::Graph) {
    if let Some(v) = PROBE.lock().unwrap().as_mut() {
        v.push((g, oracle));
    }
}

/// The graphs [`probe`] kept since the last call, with their oracles, oldest first.
pub fn take_graphs() -> Vec<(Graph, crate::residency::Graph)> {
    PROBE
        .lock()
        .unwrap()
        .as_mut()
        .map(std::mem::take)
        .unwrap_or_default()
}

/// [`Diff`] written out for a gate: `target/l2_graph/<name>.txt`, returned as its path.
pub fn dump(name: &str, g: &Graph, diff: &Diff) -> std::path::PathBuf {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/l2_graph");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join(format!("{name}.txt"));
    let mut out = format!("{diff}\n");
    for (k, n) in g.nodes.iter().enumerate() {
        let _ = writeln!(
            out,
            "{k}\t{}\t{}\t{}\treads {:?}\twrites {:?}",
            n.label, n.what, n.desc.name, n.reads, n.writes
        );
    }
    let _ = std::fs::write(&path, out);
    path
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(desc: OpDesc) -> OpRecord {
        OpRecord {
            what: "w",
            label: "l",
            section: "",
            sections_crossed: 0,
            entries: Vec::new(),
            barrier: true,
            stamps: [0; crate::profile_mode::DETAILS],
            stamps_over: [0; crate::profile_mode::DETAILS],
            bytes: Default::default(),
            unit_bytes: Vec::new(),
            ahead: Vec::new(),
            ahead_waits: Vec::new(),
            l1_top: 0,
            l1_need: 0,
            shape: 0,
            allocs: 0,
            writes_unread: Vec::new(),
            programs: Vec::new(),
            distinct: [0; 2],
            reuse: Default::default(),
            traffic: Default::default(),
            made_by: Vec::new(),
            products: Vec::new(),
            desc: Arc::new(desc),
            cost: Default::default(),
        }
    }

    fn opaque(name: &'static str, reads: &[u64], writes: &[u64]) -> OpDesc {
        OpDesc {
            name,
            reads: reads
                .iter()
                .map(|&s| Declared::id_only(TensorId(s)))
                .collect(),
            writes: writes
                .iter()
                .map(|&s| Declared::id_only(TensorId(s)))
                .collect(),
            tiles: Vec::new(),
            agent: None,
            parts: Vec::new(),
            products: Vec::new(),
        }
    }

    /// Edges run from the last writer before each read; an update in place (read and written)
    /// keeps the chain; a tensor allocated before the capture is external.
    #[test]
    fn edges_follow_the_last_writer_and_in_place_updates_keep_the_chain() {
        // Serial 9 is a weight from before the capture; 1, 2 are the capture's.
        let ops = [
            op(opaque("norm", &[9], &[1])),
            op(opaque("rope in place", &[1], &[1])),
            op(opaque("product", &[1, 9], &[2])),
        ];
        let g = from_serials(&ops, &[1, 2]);
        assert_eq!(
            g.edges,
            [
                Edge {
                    from: 0,
                    to: 1,
                    tensor: Tensor::Internal(0)
                },
                Edge {
                    from: 1,
                    to: 2,
                    tensor: Tensor::Internal(0)
                },
            ]
        );
        assert_eq!(g.producers(2), BTreeSet::from([1]));
        assert!(g.nodes[0].reads.contains(&Tensor::External(TensorId(9))));
    }

    /// [`Graph::from_records`] over allocations known only by serial.
    fn from_serials(ops: &[OpRecord], serials: &[u64]) -> Graph {
        let allocs: Vec<Slots> = serials.iter().map(|&s| Slots::with_serial(s)).collect();
        Graph::from_records(ops, &allocs)
    }

    /// The layout hash names a layout, not where it lies: two ops on other tensors hash alike, a
    /// different shape does not.
    #[test]
    fn the_layout_hash_ignores_addresses() {
        assert_eq!(
            opaque("x", &[1], &[2]).layout_hash(),
            opaque("x", &[7], &[8]).layout_hash()
        );
        assert_ne!(
            opaque("x", &[1], &[2]).layout_hash(),
            opaque("x", &[1, 3], &[2]).layout_hash()
        );
        assert_ne!(
            opaque("x", &[1], &[2]).layout_hash(),
            opaque("y", &[1], &[2]).layout_hash()
        );
    }

    /// A decision holds only for the layout it was made for.
    #[test]
    fn a_decision_for_a_moved_layout_is_refused() {
        let mut d = Decisions::default();
        d.insert((3, 1), 0xAB, Decision::Mark);
        assert_eq!(d.get((3, 1), 0xAB), Ok(Some(&Decision::Mark)));
        assert_eq!(d.get((3, 0), 0xAB), Ok(None));
        assert_eq!(
            d.get((3, 1), 0xCD),
            Err(StaleDecision {
                index: 3,
                tile: 1,
                planned: 0xAB,
                now: 0xCD
            })
        );
    }

    /// A planned capture's decisions reach the tile op they name, counted by op and by tile op
    /// within it, and nothing outside a planned capture.
    #[test]
    fn a_planned_capture_s_decision_reaches_its_tile_op() {
        let mut d = Decisions::default();
        d.insert((1, 1), 7, Decision::Mark);
        assert_eq!(decision_for(7), Ok(None), "outside a planned capture");
        enter_planned(Arc::new(d));
        assert_eq!(decision_for(7), Ok(None), "op 0's first");
        op_queued(1);
        assert_eq!(decision_for(7), Ok(None), "op 1's first");
        let at = suspend_planned();
        assert_eq!(decision_for(7), Ok(None), "an op while it is paused");
        op_queued(9);
        resume_planned(at);
        assert_eq!(decision_for(7), Ok(Some(Decision::Mark)), "op 1's second");
        op_queued(2);
        assert_eq!(decision_for(7), Ok(None));
        leave_planned();
        enter_planned(Arc::new({
            let mut d = Decisions::default();
            d.insert((0, 0), 7, Decision::Mark);
            d
        }));
        assert!(decision_for(8).is_err(), "a moved layout is refused");
        leave_planned();
    }
}
