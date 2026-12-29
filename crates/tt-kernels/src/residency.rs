//! Planned L1 residency (`docs/guide/l1-residency.md`): which of a captured graph's tensors
//! could live in a persistent region at the top of each unit's `DATA` arena, from the op that makes
//! them to the last op that reads them, instead of going through GDDR in between.
//!
//! Phase 1 plans and reports; nothing is made resident yet. A plan is made over a capture as it
//! ends ([`Graph::from_capture`]):
//!
//! - **The graph** is read off the captured streams, not off the ops' builders: every record and
//!   plain move of every op on every unit is expanded as the movers would expand it, and each GDDR
//!   access is charged to the tensor whose slots it touches. The tensors a capture can plan are the
//!   ones allocated during it (its allocator kept them, `DramAlloc::start_log`); the rest -- weights,
//!   the cache, the inputs -- are external. One freed before it ended was made and used up inside
//!   it. A capture that reuses its own tensors' GDDR (`Session::set_capture_reuse`) gives a freed
//!   tensor's slots to a later one, so an access is charged to the tensor that held its address
//!   when its op was queued ([`Index`], `crate::trace::OpRecord::allocs`).
//! - **The period** is the one the space report finds: the ops' signatures repeat every layer
//!   ([`period`]). A tensor read or written at the same place of two repeats (the same op of the
//!   layer, the same of its tensors) gets the same address in both, so every repeat of a layer runs
//!   at the same L1 addresses: a tensor that crosses a layer's end (the residual stream) is pinned
//!   at both ends, and one the head makes for the first layer where the last layer made the next's.
//! - **Addresses** are assigned once, first fit, over lifetimes counted in ops and inclusive of the
//!   last reader, so an op never writes the slot of a tensor it reads. What does not fit leaves the
//!   plan largest `bytes x lifetime` first. Then, where the region has room, a class sharing bytes
//!   with one whose lifetimes come within `NEAR_OPS` ops of its own moves off them (`repair`):
//!   an op writing a slot read the op before waits for that read on every unit.
//! - **The check** ([`Plan::check`]) is independent of the assignment: no two resident tensors live
//!   at once in overlapping bytes, and the ops one period apart see the same addresses.

use std::collections::{BTreeMap, BTreeSet};

use crate::tensor::Slots;
use crate::trace::Capture;

mod applied;
mod check;
mod delivery;
mod fit;
mod from_capture;
mod index;
mod planner;
#[cfg(test)]
mod reference;
mod repeats;
mod report;
#[cfg(test)]
mod tests;
mod text;
mod verify;

pub use applied::Applied;
pub use check::Hazard;
pub use delivery::{holders, rectangles, RowScheme};
pub(crate) use from_capture::entries_with_sections;
pub(crate) use index::Index;
pub use planner::cap;
pub(crate) use repeats::signatures;
pub use repeats::{period, Period};

/// Addresses in the region are multiples of this: a GDDR read's congruence unit, which a tile slot
/// read into L1 keeps.
pub const ALIGN: u64 = tt_isa::dram::ALIGN;

static PROBE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static PLANS: std::sync::Mutex<Vec<(Graph, Plan)>> = std::sync::Mutex::new(Vec::new());

/// A development probe (`docs/guide/l1-residency.md`): every capture plans its
/// graph as it ends, with an L1 path assumed for every op, prints the plan (`RESIDENCY ...`) and
/// keeps it for [`take_plans`]. Nothing is made resident. Process-wide; dev-facing.
#[doc(hidden)]
pub fn probe_residency_plan(on: bool) {
    PROBE.store(on, std::sync::atomic::Ordering::SeqCst);
}

static PUT_BACK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// A development probe: off, plans are what the fit alone gives, with nothing put back beside it
/// ([`Plan::put_back`]), for the gate that holds the put-back to it
/// (`plan_models::the_put_back_slows_no_qwen4_plan`) and, as `TT_PROBE_PUT_BACK=0`, for a card A/B in
/// one build. Process-wide.
#[doc(hidden)]
pub fn probe_put_back(on: bool) {
    PUT_BACK.store(on, std::sync::atomic::Ordering::SeqCst);
}

fn putting_back() -> bool {
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| std::env::var("TT_PROBE_PUT_BACK").map_or(true, |v| v != "0"))
        && PUT_BACK.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn probing() -> bool {
    PROBE.load(std::sync::atomic::Ordering::Relaxed)
}

/// The graphs and plans [`probe_residency_plan`] made since the last call, in capture order.
#[doc(hidden)]
pub fn take_plans() -> Vec<(Graph, Plan)> {
    std::mem::take(&mut *PLANS.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Plan capture `c`, ending ([`probe_residency_plan`]), print it and keep it.
pub(crate) fn probe(c: &Capture, allocs: &[Slots]) {
    let g = Graph::from_capture(c, allocs);
    let plan = Plan::make(&g, tt_isa::l1::DATA.end, |_, _| true);
    keep(g, plan);
}

/// Print a plan of `g` ([`probe_residency_plan`]) and keep it for [`take_plans`].
pub(crate) fn keep(g: Graph, plan: Plan) {
    eprint!("{}", plan.report(&g));
    PLANS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((g, plan));
}

/// One op of a captured graph, as the plan sees it.
#[derive(Clone, Debug)]
pub struct Op {
    pub label: &'static str,
    pub what: &'static str,
    /// Equal for the ops a repeated layer holds at the same place ([`signatures`]).
    pub signature: String,
    /// [`crate::trace::OpRecord::l1_top`] and [`crate::trace::OpRecord::l1_need`].
    pub l1_top: u64,
    pub l1_need: u64,
    /// The capture's own tensors it touches, in the order its streams first touch them (unit by
    /// unit): the `j`th is what the same op of another layer touches `j`th.
    pub tensors: Vec<usize>,
    /// GDDR bytes it reads and writes of tensors from outside the capture: `[read, written]`.
    pub external: [u64; 2],
}

/// One op's use of a tensor: per unit, the tiles it read and wrote.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Use {
    pub op: usize,
    pub reads: BTreeMap<usize, BTreeSet<u32>>,
    pub writes: BTreeMap<usize, BTreeSet<u32>>,
    /// GDDR bytes: `[read, written]`.
    pub bytes: [u64; 2],
    /// Every access was a whole move the planned capture can redirect ([`Applied::rewrite`]): a
    /// plain `READ` or `WRITE`, or one a `READ_RUN` without flags, a `WRITE_RUN` or a product's
    /// `SCATTER` expands to. Not a product's `GATHER`, a padding fill, a row select or scatter, a
    /// transposing or broadcasting read.
    pub plain: bool,
    /// The kinds of move that touched it ([`access`], a bit each): what a planner allowing more
    /// than plain moves would have to redirect. Development census only (`l1-dataflow` Phase 0).
    pub kinds: u16,
}

/// The kinds of move a [`Use`] records ([`Use::kinds`]), a bit each.
#[doc(hidden)]
pub mod access {
    /// A move [`super::Use::plain`] counts as plain.
    pub const PLAIN: u16 = 1 << 0;
    /// A product's `GATHER` reading its `A` operand.
    pub const GATHER_A: u16 = 1 << 1;
    /// A product's `GATHER` reading its `B` operand (a weight stream's, or any other).
    pub const GATHER_B: u16 = 1 << 2;
    /// A broadcasting read: a tile row or column met by a whole tensor (`READ_RUN` bits 0-1,
    /// `READ_BROADCAST_COL`).
    pub const BROADCAST: u16 = 1 << 3;
    /// A transposing read (`READ_TRANSPOSED`, `READ_RUN` bit 3).
    pub const TRANSPOSED: u16 = 1 << 4;
    /// A `READ_RUN` with other flags (a column of tiles for a reduction over rows).
    pub const COLUMN: u16 = 1 << 5;
    /// A padding fill and its write back (`FILL_PAD`, `PAD_WRITE`).
    pub const PAD: u16 = 1 << 6;
    /// Rows an index chooses (`SELECT_ROWS`, `SCATTER_ROWS`, `GATHER_INDEXED`, `POKE_RUN`).
    pub const ROWS: u16 = 1 << 7;
    /// Anything else.
    pub const OTHER: u16 = 1 << 8;
    /// Each bit's name, in bit order.
    pub const NAMES: [&str; 9] = [
        "plain",
        "gather A",
        "gather B",
        "broadcast",
        "transposed",
        "column",
        "pad",
        "rows",
        "other",
    ];

    /// The kind of move `w`, plain or expanded from the record `head`.
    pub fn of(head: Option<[u32; 8]>, w: [u32; 8]) -> u16 {
        use tt_isa::dm::{op, record};
        match head {
            None => match w[0] {
                op::READ | op::WRITE => PLAIN,
                op::READ_TRANSPOSED => TRANSPOSED,
                op::READ_BROADCAST_COL => BROADCAST,
                _ => OTHER,
            },
            Some(h) => match h[0] {
                record::READ_RUN => match h[4] {
                    0 => PLAIN,
                    f if f & 3 != 0 => BROADCAST,
                    f if f & 8 != 0 => TRANSPOSED,
                    _ => COLUMN,
                },
                record::WRITE_RUN | record::SCATTER => PLAIN,
                // `A` goes to `a_at` (`h[2]`), `B` to `b_at` (`h[3]`): which side of the higher one
                // the read lands on says which operand it is.
                record::GATHER => {
                    let b = match h[3] >= h[2] {
                        true => w[4] >= h[3],
                        false => w[4] < h[2],
                    };
                    if b {
                        GATHER_B
                    } else {
                        GATHER_A
                    }
                }
                record::FILL_PAD | record::PAD_WRITE => PAD,
                record::SELECT_ROWS
                | record::SCATTER_ROWS
                | record::GATHER_INDEXED
                | record::POKE_RUN => ROWS,
                _ => OTHER,
            },
        }
    }
}

impl Use {
    fn reads(&self) -> bool {
        !self.reads.is_empty()
    }
    fn writes(&self) -> bool {
        !self.writes.is_empty()
    }
}

/// How one op's units read a tensor.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum Layout {
    /// Every unit that reads it reads all of what any reads: a row each unit needs whole (a
    /// product's packed `A`, a norm's statistic).
    Replicated,
    /// Each tile on one unit only: tiles dealt in runs (element-wise ops), a head a unit.
    Sharded,
    /// Neither.
    Mixed,
}

impl Use {
    /// How this use's units read.
    pub fn layout(&self) -> Layout {
        let sets: Vec<&BTreeSet<u32>> = self.reads.values().collect();
        if sets.len() <= 1 {
            return Layout::Sharded;
        }
        if sets.iter().all(|s| *s == sets[0]) {
            return Layout::Replicated;
        }
        let total: usize = sets.iter().map(|s| s.len()).sum();
        let union: BTreeSet<u32> = sets.iter().flat_map(|s| s.iter().copied()).collect();
        if union.len() == total {
            Layout::Sharded
        } else {
            Layout::Mixed
        }
    }
}

/// One of a capture's own tensors.
#[derive(Clone, Debug)]
pub struct Tensor {
    pub tiles: usize,
    pub slot_bytes: u64,
    /// Freed before the capture ended: made and used up inside it -- not its output or state.
    pub internal: bool,
    /// An agent outside the session's movers (the mesh's E1s, `graph::OpDesc::moved_by`) reads
    /// or writes it in GDDR at some op, unseen by the streams ([`Reason::Agent`]).
    pub agent: bool,
    /// Its uses, in op order.
    pub uses: Vec<Use>,
}

impl Tensor {
    /// The ops it lives across, inclusive: from its first use to its last.
    pub fn lifetime(&self) -> Option<(usize, usize)> {
        Some((self.uses.first()?.op, self.uses.last()?.op))
    }

    /// The units that read it, over all its readers, and the tiles each reads.
    pub fn read_by(&self) -> BTreeMap<usize, BTreeSet<u32>> {
        let mut per_unit: BTreeMap<usize, BTreeSet<u32>> = BTreeMap::new();
        for u in &self.uses {
            for (&unit, tiles) in &u.reads {
                per_unit.entry(unit).or_default().extend(tiles);
            }
        }
        per_unit
    }

    /// What one unit holds of it in L1 to serve every op that reads it: the most tiles any one
    /// unit reads, over all its readers, in slots of its own size.
    pub fn bytes_a_unit(&self) -> u64 {
        let tiles = self.read_by().values().map(|s| s.len()).max().unwrap_or(0) as u64;
        (tiles * self.slot_bytes).div_ceil(ALIGN) * ALIGN
    }

    /// Whether an op reads it whole on more than one unit ([`Layout::Replicated`]): a row many
    /// units need, which [`Rows`] decides how to deliver.
    pub fn replicated(&self) -> bool {
        self.uses
            .iter()
            .any(|u| u.reads.len() > 1 && u.layout() == Layout::Replicated)
    }

    /// Whether every unit that reads it reads the same tiles, over all its readers: what one
    /// holder holds then serves any of them.
    pub fn read_alike(&self) -> bool {
        let by = self.read_by();
        let mut sets = by.values();
        sets.next().is_some_and(|first| sets.all(|s| s == first))
    }

    /// The units that read it, over all its readers, by the tiles they read: a group's units read alike.
    fn reader_groups(&self) -> BTreeMap<BTreeSet<u32>, Vec<usize>> {
        let mut groups: BTreeMap<BTreeSet<u32>, Vec<usize>> = BTreeMap::new();
        for (unit, tiles) in self.read_by() {
            groups.entry(tiles).or_default().push(unit);
        }
        groups
    }

    /// Whether several units write one tile of it, each a piece, some tile has more readers than a
    /// piece is written to by unicast ([`UNICAST_READERS`]), and no tile is read by more groups of
    /// units than that: the packed rows of a product of a few rows, whose units compute a row or two
    /// each ([`crate::tensor::pack_rows`]). A multicast a piece would serialize all of them (Qwen4's
    /// three-row pass, 0.9 ms a product). A tensor written a whole tile a move is left as it is.
    fn grouped_rows(&self) -> bool {
        let in_pieces = self.uses.iter().any(|u| {
            let mut seen = BTreeSet::new();
            u.writes.values().flatten().any(|t| !seen.insert(t))
        });
        if !in_pieces {
            return false;
        }
        // Each tile's groups, and its readers.
        let mut read: BTreeMap<u32, [usize; 2]> = BTreeMap::new();
        for (tiles, units) in self.reader_groups() {
            for t in tiles {
                let [groups, readers] = read.entry(t).or_default();
                *groups += 1;
                *readers += units.len();
            }
        }
        read.values().any(|r| r[1] > UNICAST_READERS)
            && read.values().all(|r| r[0] <= UNICAST_READERS)
    }

    /// Whether some tile of it is read on more than one unit, over all its readers: a producer then
    /// writes that tile once for each.
    pub fn fans(&self) -> bool {
        let mut seen = BTreeSet::new();
        self.read_by()
            .values()
            .any(|tiles| tiles.iter().any(|&t| !seen.insert(t)))
    }

    /// GDDR bytes its uses move: `[read, written]`.
    pub fn gddr_bytes(&self) -> [u64; 2] {
        self.uses
            .iter()
            .fold([0, 0], |[r, w], u| [r + u.bytes[0], w + u.bytes[1]])
    }
}

/// A captured graph: its ops and the tensors it made.
#[derive(Clone, Debug, Default)]
pub struct Graph {
    pub ops: Vec<Op>,
    pub tensors: Vec<Tensor>,
    /// Moves that could not be read for what they touch (an encoded read, a record the host's
    /// expansion refused): the graph is incomplete by these.
    pub unattributed: u64,
}

/// Why a tensor stays in GDDR.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum Reason {
    /// An agent outside the session's movers reads or writes it in GDDR ([`Tensor::agent`]).
    Agent,
    /// Still live when the capture ended: its output or state.
    Output,
    /// No op reads it.
    NeverRead,
    /// Read before any op of the capture wrote it.
    ReadFirst,
    /// One op both reads and writes it (it would read and write one slot).
    ReadAndWritten,
    /// An op that uses it has no L1 path for it ([`Plan::make`]'s `capable`).
    NoPath,
    /// A tensor the same place of another layer uses stays in GDDR: the layer's addresses would
    /// differ.
    RepeatInGddr,
    /// It and the tensor at its place in another layer live at once: one address cannot serve both.
    OutlivesPeriod,
    /// Left out so the rest fit the region.
    Room,
}

/// How a plan delivers a resident row that an op reads whole on many units ([`Tensor::replicated`]:
/// a product's packed `A`, RMSNorm's twin), `docs/guide/l1-residency.md`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum Rows {
    /// Not at all: such a row stays in GDDR.
    Gddr,
    /// Phase 2's: a copy on every unit that reads it, written by each producer to itself and by
    /// multicast to every rectangle of the others. ~250 us a multiply on the 1.7B (2e).
    Multicast,
    /// A copy on `h` of its readers ([`holders`]), each producer writing its tiles to each
    /// by unicast, each reader pulling what it reads from its holder (`op::READ_L1`). Only for a
    /// row every reader reads alike ([`Tensor::read_alike`]), so a holder's copy serves each, or
    /// rows a few groups of units read, each alike ([`Tensor::grouped_rows`]), `h` holders a group.
    Held(usize),
}

/// What measured best on the 1.7B's decode step (card 0, `1792537293`: 20.06 ms, against 20.18
/// with 4 and 21.03 without residency). Delivering one row alone, 4 were best
/// (`silicon_probe_row_delivery`, `1792533708`: 8-10 us a `[1, 2048]` row to 32-104 readers
/// against 9-17 through GDDR); in a step the other rows have fewer readers, and 2 holders cost
/// each producer fewer writes.
pub const HOLDERS: usize = 2;

/// A resident tile that at most this many units besides its writer read is written to each by
/// unicast (`op::WRITE_L1`), not by a multicast over their rectangles: a product's output tile is
/// read by one unit (the residual add, `silu_mul`) or two (RoPE's tile and its partner).
pub const UNICAST_READERS: usize = 4;

/// The holders of a [`Rows::Held`] tensor ([`holders`]).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Held {
    /// The units that hold it, ascending.
    pub holders: Vec<usize>,
    /// Each unit that reads it, and the holder it reads from.
    pub of: BTreeMap<usize, usize>,
}

/// A tensor's decision.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Place {
    /// At `offset` from the region's base, in `class` (tensors that share the address).
    Resident {
        class: usize,
        offset: u64,
        bytes: u64,
    },
    Gddr(Reason),
}

/// A static plan of a graph's resident tensors.
#[derive(Clone, Debug)]
pub struct Plan {
    /// Per tensor of the graph.
    pub place: Vec<Place>,
    /// The region's bytes on each unit: the highest offset any resident tensor reaches.
    pub region: u64,
    /// What a unit's arena has for the region: `DATA`'s end less the most any planned op needs.
    pub budget: u64,
    /// The op that needs the most of the arena.
    pub neediest: Option<usize>,
    pub period: Option<Period>,
    /// Whether every repeat of the period sees the same addresses ([`Plan::make_within`]).
    pub pinned: bool,
    /// The resident tensors held by a few of their readers ([`Rows::Held`]); every other resident
    /// tensor is held by each unit that reads it.
    pub held: BTreeMap<usize, Held>,
    /// Tensors made inside the graph that nothing reads ([`Reason::NeverRead`]), every write of
    /// them a plain move: a planned capture writes them nowhere (a row written both as tiles
    /// and as its packed twin, where the next op reads one).
    pub dropped: BTreeSet<usize>,
}
