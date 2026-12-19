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
use std::fmt::Write as _;

use tt_isa::dm::{op, record};

use crate::tensor::Placement;
use crate::trace::{Capture, UnitCapture};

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
pub(crate) fn probe(c: &Capture, allocs: &[Placement]) {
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

/// A development probe (`docs/guide/l1-residency.md`): `TT_PROBE_RESIDENCY_GRAPHS=<dir>` writes
/// every graph [`Plan::make_rows`] plans, with its budget and row delivery, to `<dir>` as it starts
/// ([`Graph::write_text`]), and prints how long the plan took; a host-only bench replays them
/// ([`Graph::read_text`]).
fn graphs_dir() -> Option<&'static std::path::PathBuf> {
    static DIR: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
    DIR.get_or_init(|| std::env::var_os("TT_PROBE_RESIDENCY_GRAPHS").map(Into::into))
        .as_ref()
}

fn rows_text(rows: Rows) -> String {
    match rows {
        Rows::Gddr => "gddr".into(),
        Rows::Multicast => "mcast".into(),
        Rows::Held(h) => format!("held:{h}"),
    }
}

fn rows_parse(s: &str) -> Option<Rows> {
    match s {
        "gddr" => Some(Rows::Gddr),
        "mcast" => Some(Rows::Multicast),
        _ => s.strip_prefix("held:")?.parse().ok().map(Rows::Held),
    }
}

impl Graph {
    /// `self`, and what it is planned with (`budget`, `rows`), as text: a line a op, a tensor and a
    /// use, tab-separated. [`Graph::read_text`] reads it back. Development only.
    #[doc(hidden)]
    pub fn write_text(
        &self,
        budget: u64,
        rows: Rows,
        w: &mut impl std::io::Write,
    ) -> std::io::Result<()> {
        let tiles = |m: &BTreeMap<usize, BTreeSet<u32>>| -> String {
            m.iter()
                .map(|(u, t)| {
                    let list: Vec<String> = t.iter().map(|x| x.to_string()).collect();
                    format!("{u}:{}", list.join(","))
                })
                .collect::<Vec<_>>()
                .join(";")
        };
        writeln!(
            w,
            "graph\t{}\t{budget}\t{}",
            self.unattributed,
            rows_text(rows)
        )?;
        for o in &self.ops {
            let ts: Vec<String> = o.tensors.iter().map(|t| t.to_string()).collect();
            writeln!(
                w,
                "op\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                o.label,
                o.what,
                o.signature,
                o.l1_top,
                o.l1_need,
                o.external[0],
                o.external[1],
                ts.join(",")
            )?;
        }
        for t in &self.tensors {
            writeln!(
                w,
                "tensor\t{}\t{}\t{}\t{}",
                t.tiles,
                t.slot_bytes,
                u8::from(t.internal),
                u8::from(t.agent)
            )?;
            for u in &t.uses {
                writeln!(
                    w,
                    "use\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    u.op,
                    u.bytes[0],
                    u.bytes[1],
                    u8::from(u.plain),
                    tiles(&u.reads),
                    tiles(&u.writes),
                    u.kinds
                )?;
            }
        }
        Ok(())
    }

    /// A graph [`Graph::write_text`] wrote, with its budget and row delivery. Its labels are
    /// leaked (`&'static str`): development only.
    #[doc(hidden)]
    pub fn read_text(r: impl std::io::BufRead) -> Result<(Graph, u64, Rows), String> {
        let mut g = Graph::default();
        let mut head = None;
        let num = |s: &str| -> Result<u64, String> { s.parse().map_err(|e| format!("{s:?}: {e}")) };
        let tiles = |s: &str| -> Result<BTreeMap<usize, BTreeSet<u32>>, String> {
            let mut m = BTreeMap::new();
            for part in s.split(';').filter(|p| !p.is_empty()) {
                let (u, list) = part.split_once(':').ok_or_else(|| format!("{part:?}"))?;
                let set: BTreeSet<u32> = list
                    .split(',')
                    .filter(|x| !x.is_empty())
                    .map(|x| x.parse().map_err(|e| format!("{x:?}: {e}")))
                    .collect::<Result<_, _>>()?;
                m.insert(u.parse().map_err(|e| format!("{u:?}: {e}"))?, set);
            }
            Ok(m)
        };
        let leak = |s: &str| -> &'static str { Box::leak(s.to_string().into_boxed_str()) };
        for line in r.lines() {
            let line = line.map_err(|e| e.to_string())?;
            let f: Vec<&str> = line.split('\t').collect();
            match f[0] {
                "graph" => {
                    g.unattributed = num(f[1])?;
                    head = Some((num(f[2])?, rows_parse(f[3]).ok_or("rows")?));
                }
                "op" => g.ops.push(Op {
                    label: leak(f[1]),
                    what: leak(f[2]),
                    signature: f[3].to_string(),
                    l1_top: num(f[4])?,
                    l1_need: num(f[5])?,
                    external: [num(f[6])?, num(f[7])?],
                    tensors: f[8]
                        .split(',')
                        .filter(|x| !x.is_empty())
                        .map(|x| x.parse().map_err(|e| format!("{x:?}: {e}")))
                        .collect::<Result<_, _>>()?,
                }),
                "tensor" => g.tensors.push(Tensor {
                    tiles: num(f[1])? as usize,
                    slot_bytes: num(f[2])?,
                    internal: f[3] == "1",
                    agent: f.get(4) == Some(&"1"),
                    uses: Vec::new(),
                }),
                "use" => {
                    let u = Use {
                        op: num(f[1])? as usize,
                        bytes: [num(f[2])?, num(f[3])?],
                        plain: f[4] == "1",
                        reads: tiles(f[5])?,
                        writes: tiles(f.get(6).copied().unwrap_or(""))?,
                        kinds: f.get(7).map_or(Ok(0), |k| num(k))? as u16,
                    };
                    g.tensors
                        .last_mut()
                        .ok_or("a use before its tensor")?
                        .uses
                        .push(u);
                }
                other => return Err(format!("a line of {other:?}")),
            }
        }
        let (budget, rows) = head.ok_or("no graph line")?;
        Ok((g, budget, rows))
    }
}

/// The serials of the tensors `c` made and freed before it ended ([`Tensor::internal`]).
fn freed_inside(c: &Capture) -> std::collections::HashSet<u64> {
    c.freed
        .iter()
        .chain(&c.pooled)
        .filter(|f| f.owned())
        .map(Placement::serial)
        .collect()
}

/// Each op's signature: its label, its first list's name and its entries on each unit, sections
/// included -- equal for the same op of two layers ([`period`]).
pub(crate) fn signatures(c: &Capture) -> Vec<String> {
    let calls: Vec<crate::trace::CallIndex> =
        c.units.iter().map(crate::trace::CallIndex::of).collect();
    signatures_with_calls(c, &calls)
}

fn signatures_with_calls(c: &Capture, calls: &[crate::trace::CallIndex]) -> Vec<String> {
    crate::barriers::parallel_map(&c.ops, |op| {
        let mut s =
            String::with_capacity(op.label.len() + op.what.len() + op.entries.len() * 5 + 4);
        let _ = write!(s, "{}|{}|[", op.label, op.what);
        for (i, (r, calls)) in op.entries.iter().zip(calls).enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            let _ = write!(s, "{}", r.len() as u64 + calls.sections_in(r));
        }
        s.push(']');
        s
    })
}

/// Unit stream `uc`'s entries `r`, with the sections of the `PAIR_CALL`s among them.
pub(crate) fn entries_with_sections(uc: &UnitCapture, r: &std::ops::Range<usize>) -> u64 {
    let sections: u64 = uc
        .pair_calls
        .iter()
        .enumerate()
        .filter(|&(_, at)| r.contains(at))
        .map(|(i, _)| u64::from(uc.sections[2 * i] + uc.sections[2 * i + 1]))
        .sum();
    r.len() as u64 + sections
}

/// Where a graph's ops repeat: every `p` ops, `repeats` times from op `start`.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Period {
    pub p: usize,
    pub start: usize,
    pub repeats: usize,
    /// How many ops equal the op `p` later, in the whole graph.
    pub matches: usize,
}

impl Period {
    /// The ops it covers.
    pub fn span(&self) -> std::ops::Range<usize> {
        self.start..self.start + self.p * self.repeats
    }

    /// Op `k`'s place in a repeat, if `k` is in one.
    pub fn phase(&self, k: usize) -> Option<usize> {
        self.span().contains(&k).then(|| (k - self.start) % self.p)
    }
}

/// The period at which `signatures` repeat most (the shortest of equals), and the longest run of
/// whole repeats at it; `None` for fewer than two repeats.
pub fn period(signatures: &[impl PartialEq]) -> Option<Period> {
    let n = signatures.len();
    let matches = |p: usize| {
        signatures[..n - p]
            .iter()
            .zip(&signatures[p..])
            .filter(|(a, b)| a == b)
            .count()
    };
    let p = (1..n / 2).max_by_key(|&p| (matches(p), std::cmp::Reverse(p)))?;
    let m = matches(p);
    if m == 0 {
        return None;
    }
    // The longest run of ops each equal to the one `p` later: `a..b` repeat into `a + p..b + p`.
    let (mut best, mut run) = ((0, 0), None);
    for k in 0..=n - p {
        let equal = k < n - p && signatures[k] == signatures[k + p];
        match (equal, run) {
            (true, None) => run = Some(k),
            (false, Some(a)) => {
                if k - a > best.1 - best.0 {
                    best = (a, k);
                }
                run = None;
            }
            _ => {}
        }
    }
    let (a, b) = best;
    let repeats = (b + p - a) / p;
    (repeats >= 2).then_some(Period {
        p,
        start: a,
        repeats,
        matches: m,
    })
}

/// [`period`], interning each distinct signature to a `u32` ID first so the lag scan compares
/// `u32`s instead of long strings.
fn period_hashed<T: Eq + std::hash::Hash>(signatures: &[T]) -> Option<Period> {
    let mut intern: std::collections::HashMap<&T, u32> =
        std::collections::HashMap::with_capacity(signatures.len());
    let ids: Vec<u32> = signatures
        .iter()
        .map(|s| {
            let next = u32::try_from(intern.len()).expect("signature count fits in u32");
            *intern.entry(s).or_insert(next)
        })
        .collect();
    period(&ids)
}

/// One channel's share of a tensor's slots.
#[derive(Copy, Clone)]
struct Extent {
    end: u64,
    tensor: usize,
    /// The channel's place among the tensor's, of how many.
    pos: usize,
    n: usize,
    slot_bytes: u64,
}

/// One channel's live GDDR extents: pairwise disjoint `[base, end)` ranges.
struct ChannelIndex {
    extents: BTreeMap<u64, Extent>,
    /// Conservative bounding box of all non-empty extents in `extents`: any offset outside
    /// `[min_base, max_end)` misses without touching the map.
    min_base: u64,
    max_end: u64,
}

impl ChannelIndex {
    fn new() -> Self {
        ChannelIndex {
            extents: BTreeMap::new(),
            min_base: u64::MAX,
            max_end: 0,
        }
    }
}

/// Which GDDR slots belong to which of a capture's tensors: each address, the latest allocation
/// that holds it. A capture that reuses its tensors' GDDR allocates a tensor over the slots of one
/// it freed, whose last reader was already queued (`docs/guide/l1-residency.md`); grown op by
/// op ([`Index::extend`] to [`crate::trace::OpRecord::allocs`]), it names the tensor an address
/// held at each op.
#[derive(Default)]
pub(crate) struct Index {
    /// Per chip channel index, by start.
    channels: Vec<ChannelIndex>,
    /// How many of the allocations it holds.
    len: usize,
}

impl Index {
    #[cfg(test)]
    pub(crate) fn new(allocs: &[Placement]) -> Self {
        let mut index = Index::default();
        index.extend(allocs);
        index
    }

    /// Add the allocations of `allocs` past those it holds (`allocs` the same log, grown), each
    /// over whatever it overlaps: those slots were free when it was allocated, so the tensors that
    /// held them before are dead.
    pub(crate) fn extend(&mut self, allocs: &[Placement]) {
        for (tensor, p) in allocs.iter().enumerate().skip(self.len) {
            let n = p.extents().count();
            for (pos, (c, base, bytes)) in p.extents().enumerate() {
                let ci = usize::from(c);
                if ci >= self.channels.len() {
                    self.channels.resize_with(ci + 1, ChannelIndex::new);
                }
                let ch = &mut self.channels[ci];
                let end = base + bytes;
                let dead: Vec<u64> = ch
                    .extents
                    .range(..end)
                    .rev()
                    .take_while(|(_, e)| e.end > base)
                    .map(|(&start, _)| start)
                    .collect();
                for start in dead {
                    ch.extents.remove(&start);
                }
                if bytes > 0 {
                    ch.min_base = ch.min_base.min(base);
                    ch.max_end = ch.max_end.max(end);
                }
                ch.extents.insert(
                    base,
                    Extent {
                        end,
                        tensor,
                        pos,
                        n,
                        slot_bytes: p.slot_bytes(),
                    },
                );
            }
        }
        self.len = self.len.max(allocs.len());
    }

    /// The tensor and tile GDDR `(channel, offset)` is in.
    #[cfg(test)]
    fn find(&self, channel: u32, offset: u32) -> Option<(usize, u32)> {
        self.locate(channel, offset).map(|(t, tile, _)| (t, tile))
    }

    /// Like [`Index::find`], using a caller-owned per-channel 1-entry cache valid while `self` is
    /// not mutated.
    fn find_cached(
        &self,
        channel: u32,
        offset: u32,
        cache: &mut [Option<(u64, Extent)>; 16],
    ) -> Option<(usize, u32)> {
        let ci = channel as usize;
        let at = u64::from(offset);
        if let Some(Some((start, e))) = cache.get(ci) {
            if *start <= at && at < e.end {
                let slot = ((at - *start) / e.slot_bytes) as usize;
                return Some((e.tensor, (slot * e.n + e.pos) as u32));
            }
        }
        let ch = self.channels.get(ci)?;
        if at < ch.min_base || at >= ch.max_end {
            return None;
        }
        let (&start, &e) = ch.extents.range(..=at).next_back()?;
        if at >= e.end {
            return None;
        }
        if let Some(slot) = cache.get_mut(ci) {
            *slot = Some((start, e));
        }
        let slot = ((at - start) / e.slot_bytes) as usize;
        Some((e.tensor, (slot * e.n + e.pos) as u32))
    }

    /// [`Index::find`], and the byte of the tile's slot.
    pub(crate) fn locate(&self, channel: u32, offset: u32) -> Option<(usize, u32, u64)> {
        let ch = self.channels.get(channel as usize)?;
        let at = u64::from(offset);
        if at < ch.min_base || at >= ch.max_end {
            return None;
        }
        let (&start, e) = ch.extents.range(..=at).next_back()?;
        if at >= e.end {
            return None;
        }
        let slot = ((at - start) / e.slot_bytes) as usize;
        let byte = (at - start) % e.slot_bytes;
        Some((e.tensor, (slot * e.n + e.pos) as u32, byte))
    }
}

/// An extent with its exact `[born, died)` lifetime in allocation-count units (`1..=allocs.len()`).
#[derive(Copy, Clone)]
struct TimedExtent {
    base: u64,
    extent: Extent,
    born: usize,
    died: usize,
}

/// Immutable history of [`Index::extend`] over `allocs`, built once so worker threads can
/// reconstruct the exact live [`Index`] at any op's allocation prefix without replaying from 0.
struct TimedIndex {
    channels: Vec<Vec<TimedExtent>>,
}

impl TimedIndex {
    fn build(allocs: &[Placement]) -> Self {
        let mut channels: Vec<Vec<TimedExtent>> = Vec::new();
        let mut active: Vec<BTreeMap<u64, usize>> = Vec::new();
        for (tensor, p) in allocs.iter().enumerate() {
            let born = tensor + 1;
            let n = p.extents().count();
            for (pos, (c, base, bytes)) in p.extents().enumerate() {
                let ci = usize::from(c);
                if ci >= channels.len() {
                    channels.resize_with(ci + 1, Vec::new);
                    active.resize_with(ci + 1, BTreeMap::new);
                }
                let list = &mut channels[ci];
                let map = &mut active[ci];
                let end = base + bytes;
                let dead: Vec<u64> = map
                    .range(..end)
                    .rev()
                    .take_while(|(_, &idx)| list[idx].extent.end > base)
                    .map(|(&start, _)| start)
                    .collect();
                for start in dead {
                    if let Some(idx) = map.remove(&start) {
                        list[idx].died = born;
                    }
                }
                let idx = list.len();
                list.push(TimedExtent {
                    base,
                    extent: Extent {
                        end,
                        tensor,
                        pos,
                        n,
                        slot_bytes: p.slot_bytes(),
                    },
                    born,
                    died: usize::MAX,
                });
                if let Some(old_idx) = map.insert(base, idx) {
                    list[old_idx].died = born;
                }
            }
        }
        TimedIndex { channels }
    }

    /// Reconstruct the exact [`Index`] after `allocs_len` allocations.
    fn snapshot_at(&self, allocs_len: usize) -> Index {
        let channels = self
            .channels
            .iter()
            .map(|list| {
                let mut ch = ChannelIndex::new();
                for e in list {
                    if e.born <= allocs_len && allocs_len < e.died {
                        if e.extent.end > e.base {
                            ch.min_base = ch.min_base.min(e.base);
                            ch.max_end = ch.max_end.max(e.extent.end);
                        }
                        ch.extents.insert(e.base, e.extent);
                    }
                }
                ch
            })
            .collect();
        Index {
            channels,
            len: allocs_len,
        }
    }
}

struct UnitTensorUse {
    tensor: usize,
    plain: bool,
    kinds: u16,
    bytes: [u64; 2],
    reads: Vec<u32>,
    writes: Vec<u32>,
}

/// Per-unit accumulator for one op: records each tensor touched on a unit in first-touch order
/// without hitting `BTreeMap`/`BTreeSet` inside the hot per-move expansion loop.
#[derive(Default)]
struct UnitUses {
    items: Vec<UnitTensorUse>,
    by_tensor: Option<std::collections::HashMap<usize, usize>>,
    last: usize,
}

impl UnitUses {
    #[inline]
    fn record(&mut self, tensor: usize, tile: u32, write: bool, len: u64, whole: bool, kind: u16) {
        let idx = if let Some(it) = self.items.get(self.last) {
            if it.tensor == tensor {
                self.last
            } else {
                self.find_or_insert(tensor)
            }
        } else {
            self.find_or_insert(tensor)
        };
        self.last = idx;
        let it = &mut self.items[idx];
        it.plain &= whole;
        it.kinds |= kind;
        it.bytes[usize::from(write)] += len;
        let tiles = if write { &mut it.writes } else { &mut it.reads };
        if tiles.last() != Some(&tile) {
            tiles.push(tile);
        }
    }

    #[cold]
    fn find_or_insert(&mut self, tensor: usize) -> usize {
        if let Some(map) = &mut self.by_tensor {
            if let Some(&idx) = map.get(&tensor) {
                return idx;
            }
            let idx = self.items.len();
            self.items.push(UnitTensorUse {
                tensor,
                plain: true,
                kinds: 0,
                bytes: [0, 0],
                reads: Vec::new(),
                writes: Vec::new(),
            });
            map.insert(tensor, idx);
            return idx;
        }
        if let Some(idx) = self.items.iter().position(|it| it.tensor == tensor) {
            return idx;
        }
        let idx = self.items.len();
        self.items.push(UnitTensorUse {
            tensor,
            plain: true,
            kinds: 0,
            bytes: [0, 0],
            reads: Vec::new(),
            writes: Vec::new(),
        });
        if self.items.len() >= 16 {
            let map: std::collections::HashMap<usize, usize> = self
                .items
                .iter()
                .enumerate()
                .map(|(i, it)| (it.tensor, i))
                .collect();
            self.by_tensor = Some(map);
        }
        idx
    }

    fn merge_into(
        &mut self,
        op: usize,
        unit: usize,
        uses: &mut BTreeMap<usize, Use>,
        mut order: Option<&mut Vec<usize>>,
    ) {
        for it in self.items.drain(..) {
            let use_ = match uses.entry(it.tensor) {
                std::collections::btree_map::Entry::Vacant(e) => {
                    if let Some(ord) = order.as_deref_mut() {
                        ord.push(it.tensor);
                    }
                    e.insert(Use {
                        op,
                        plain: true,
                        ..Use::default()
                    })
                }
                std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
            };
            use_.plain &= it.plain;
            use_.kinds |= it.kinds;
            use_.bytes[0] += it.bytes[0];
            use_.bytes[1] += it.bytes[1];
            if !it.reads.is_empty() {
                use_.reads.entry(unit).or_default().extend(it.reads);
            }
            if !it.writes.is_empty() {
                use_.writes.entry(unit).or_default().extend(it.writes);
            }
        }
        if let Some(m) = &mut self.by_tensor {
            m.clear();
        }
        self.last = 0;
    }
}

/// Hand each move list `entries` holds to `f`, records expanded as the host expands them, with
/// the plainness of what holds it ([`plain`]); the count of what could not be read is returned.
fn walk(entries: &[[u32; 8]], f: &mut impl FnMut([u32; 8], bool, u16)) -> u64 {
    let mut unread = 0;
    let mut i = 0;
    while i < entries.len() {
        let head = entries[i][0];
        let n = record::len(head);
        if n > 1 {
            let whole = plain(Some(entries[i]), entries[i]);
            let head = entries[i];
            let ok = i + n <= entries.len()
                && record::expand(&entries[i..i + n], |w| {
                    f(w, whole, access::of(Some(head), w));
                    Ok(())
                })
                .is_ok();
            unread += u64::from(!ok);
            i += n;
        } else {
            f(
                entries[i],
                matches!(head, op::READ | op::WRITE),
                access::of(None, entries[i]),
            );
            i += 1;
        }
    }
    unread
}

fn worker_threads(ops: usize) -> usize {
    std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(ops / 64)
        .max(1)
}

/// Non-decreasing allocation prefix length at each op (matching sequential `Index::extend`).
fn op_alloc_prefixes(c: &Capture, allocs_len: usize) -> Vec<usize> {
    let mut prefix = 0usize;
    c.ops
        .iter()
        .map(|rec| {
            prefix = prefix.max(rec.allocs.min(allocs_len));
            prefix
        })
        .collect()
}

/// Whether move `w`, plain or expanded from the record `head`, is one [`Applied::rewrite`]
/// redirects: a plain `READ` or `WRITE`, or a `READ_RUN` without flags, a `WRITE_RUN` or a
/// `SCATTER`. A product's `SCATTER` expands to whole-tile writes as a `WRITE_RUN` does, so its
/// output can go straight into its consumers' L1 (`docs/guide/l1-residency.md`).
fn plain(head: Option<[u32; 8]>, w: [u32; 8]) -> bool {
    match head {
        None => matches!(w[0], op::READ | op::WRITE),
        Some(h) => {
            (h[0] == record::READ_RUN && h[4] == 0)
                || matches!(h[0], record::WRITE_RUN | record::SCATTER)
        }
    }
}

impl Graph {
    /// The graph of capture `c`, ending: `allocs` are the tensors allocated during it, in order
    /// ([`crate::tensor::DramAlloc::take_log`]).
    pub(crate) fn from_capture(c: &Capture, allocs: &[Placement]) -> Graph {
        Self::from_capture_as(c, allocs, false)
    }

    /// [`Graph::from_capture`] with each list read ahead charged to the op it reads for
    /// ([`crate::trace::OpRecord::ahead`]), not to the op whose entries it was moved among (an idle
    /// unit's `PREFETCH` list moved before its anchor's barrier, `Session::set_idle_ahead_early`): an
    /// op's own tensors, as the L2 graph names them ([`crate::graph::check_against`]) and the profile
    /// mode counts their bytes. The residency plan keeps the stream's order ([`Graph::from_capture`]).
    pub(crate) fn from_capture_by_owner(c: &Capture, allocs: &[Placement]) -> Graph {
        Self::from_capture_as(c, allocs, true)
    }

    fn from_capture_as(c: &Capture, allocs: &[Placement], by_owner: bool) -> Graph {
        Self::from_capture_as_threads(c, allocs, by_owner, worker_threads(c.ops.len()))
    }

    fn from_capture_as_threads(
        c: &Capture,
        allocs: &[Placement],
        by_owner: bool,
        threads: usize,
    ) -> Graph {
        // Lists read ahead that lie outside their op's entries, pre-indexed by unit and sorted by
        // `r.start` so each op finds holes in O(log M_u + holes) instead of scanning all moved.
        let moved_by_unit: Vec<Vec<(usize, std::ops::Range<usize>)>> = if by_owner {
            let mut per_unit: Vec<Vec<(usize, std::ops::Range<usize>)>> =
                vec![Vec::new(); c.units.len()];
            for (k, op) in c.ops.iter().enumerate() {
                for (u, r) in &op.ahead {
                    let own = &op.entries[*u];
                    if !(own.start <= r.start && r.end <= own.end) {
                        per_unit[*u].push((k, r.clone()));
                    }
                }
            }
            for list in &mut per_unit {
                list.sort_by_key(|(_, r)| r.start);
            }
            per_unit
        } else {
            Vec::new()
        };
        let internal_serials = freed_inside(c);
        let mut tensors: Vec<Tensor> = allocs
            .iter()
            .map(|p| Tensor {
                tiles: p.tiles(),
                slot_bytes: p.slot_bytes(),
                internal: internal_serials.contains(&p.serial()),
                agent: false,
                uses: Vec::new(),
            })
            .collect();
        if c.ops.is_empty() {
            return Graph {
                ops: Vec::new(),
                tensors,
                unattributed: 0,
            };
        }
        let calls: Vec<crate::trace::CallIndex> =
            c.units.iter().map(crate::trace::CallIndex::of).collect();
        let signatures = signatures_with_calls(c, &calls);
        let op_allocs = op_alloc_prefixes(c, allocs.len());
        let max_allocs = op_allocs.last().copied().unwrap_or(0);
        let timed = TimedIndex::build(&allocs[..max_allocs]);
        let threads = threads.min(c.ops.len()).max(1);
        type OpExpansion = (BTreeMap<usize, Use>, Vec<usize>, [u64; 2], u64, Vec<usize>);
        let expand_chunk = |lo: usize, hi: usize| -> Vec<OpExpansion> {
            let mut index = timed.snapshot_at(op_allocs[lo]);
            let mut unit_uses = UnitUses::default();
            let mut out = Vec::with_capacity(hi - lo);
            for k in lo..hi {
                let rec = &c.ops[k];
                index.extend(&allocs[..op_allocs[k]]);
                let mut cache = [None; 16];
                let mut uses: BTreeMap<usize, Use> = BTreeMap::new();
                let mut order: Vec<usize> = Vec::new();
                let mut external = [0u64; 2];
                let mut op_unattributed = 0u64;
                for (u, (uc, own)) in c.units.iter().zip(&rec.entries).enumerate() {
                    // What unit `u` ran for op `k`: its entries, less what other ops' lists moved
                    // among them, and its own lists moved elsewhere (by owner); or its entries.
                    let mut access = |w: [u32; 8], whole: bool, kind: u16| {
                        let write = match w[0] {
                            op::READ | op::READ_TRANSPOSED | op::READ_BROADCAST_COL => false,
                            op::WRITE => true,
                            _ => return,
                        };
                        let (channel, offset, len) = (w[1], w[3], u64::from(w[5]));
                        match index.find_cached(channel, offset, &mut cache) {
                            Some((t, tile)) => unit_uses.record(t, tile, write, len, whole, kind),
                            None => external[usize::from(write)] += len,
                        }
                    };
                    let mut scan_range = |range: std::ops::Range<usize>| {
                        let stream = &uc.stream[range.clone()];
                        let mut i = 0;
                        while i < stream.len() {
                            let head = stream[i][0];
                            if head == op::PAIR_CALL {
                                if let Some(p) = calls[u].get(range.start + i) {
                                    for section in uc.pending_sections.iter().skip(2 * p).take(2) {
                                        op_unattributed += walk(section, &mut access);
                                    }
                                }
                                i += 1;
                                continue;
                            }
                            let n = record::len(head);
                            if n > 1 {
                                op_unattributed +=
                                    walk(&stream[i..(i + n).min(stream.len())], &mut access);
                                i += n;
                            } else {
                                if matches!(
                                    head,
                                    op::READ
                                        | op::READ_TRANSPOSED
                                        | op::READ_BROADCAST_COL
                                        | op::WRITE
                                ) {
                                    access(
                                        stream[i],
                                        matches!(head, op::READ | op::WRITE),
                                        access::of(None, stream[i]),
                                    );
                                }
                                i += 1;
                            }
                        }
                    };
                    if by_owner {
                        let list = &moved_by_unit[u];
                        let start = list.partition_point(|(_, r)| r.start < own.start);
                        let mut from = own.start;
                        for (j, r) in &list[start..] {
                            if r.start > own.end {
                                break;
                            }
                            if *j != k && own.start <= r.start && r.end <= own.end {
                                scan_range(from..r.start);
                                from = r.end;
                            }
                        }
                        scan_range(from..own.end);
                        for (v, r) in &rec.ahead {
                            if *v == u && !(own.start <= r.start && r.end <= own.end) {
                                scan_range(r.clone());
                            }
                        }
                    } else {
                        scan_range(own.clone());
                    }
                    unit_uses.merge_into(k, u, &mut uses, Some(&mut order));
                }
                // An op whose tensors an agent outside the session's movers moves (the mesh's E1s,
                // `OpDesc::moved_by`) reads and writes them in GDDR, unseen by the streams walked
                // above: each stays there, never resident and never dropped.
                let mut agent_tensors = Vec::new();
                if rec.desc.agent.is_some() {
                    for d in rec.desc.reads.iter().chain(&rec.desc.writes) {
                        for &(channel, base, _) in &d.gddr {
                            let at = u32::try_from(base).ok();
                            if let Some((t, _)) =
                                at.and_then(|o| index.find_cached(channel.into(), o, &mut cache))
                            {
                                agent_tensors.push(t);
                            }
                        }
                    }
                }
                out.push((uses, order, external, op_unattributed, agent_tensors));
            }
            out
        };
        let chunks: Vec<Vec<OpExpansion>> = if threads == 1 {
            vec![expand_chunk(0, c.ops.len())]
        } else {
            let n = c.ops.len();
            let expand = &expand_chunk;
            std::thread::scope(|scope| {
                let handles: Vec<_> = (0..threads)
                    .map(|t| {
                        let lo = t * n / threads;
                        let hi = (t + 1) * n / threads;
                        scope.spawn(move || expand(lo, hi))
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("a residency graph thread"))
                    .collect()
            })
        };
        let mut unattributed = 0u64;
        let mut ops = Vec::with_capacity(c.ops.len());
        let mut sig_iter = signatures.into_iter();
        for (k, (uses, order, external, op_unattributed, agent_tensors)) in
            chunks.into_iter().flatten().enumerate()
        {
            unattributed += op_unattributed;
            for (t, use_) in uses {
                tensors[t].uses.push(use_);
            }
            for t in agent_tensors {
                tensors[t].agent = true;
            }
            let rec = &c.ops[k];
            ops.push(Op {
                label: rec.label,
                what: rec.what,
                signature: sig_iter.next().expect("one signature per op"),
                l1_top: rec.l1_top,
                l1_need: rec.l1_need,
                tensors: order,
                external,
            });
        }
        Graph {
            ops,
            tensors,
            unattributed,
        }
    }

    /// Ops the plan has no `DATA` top for ([`crate::trace::OpRecord::l1_top`] zero): what they
    /// need of a unit's arena is unknown.
    pub fn unplanned(&self) -> impl Iterator<Item = usize> + '_ {
        self.ops
            .iter()
            .enumerate()
            .filter(|(_, o)| o.l1_top == 0)
            .map(|(k, _)| k)
    }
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

/// Which class a region that is short leaves out first ([`Plan::make_rows`] tries both).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum LeaveOut {
    /// The largest `bytes x lifetime`: what holds the most region for longest.
    Longest,
    /// The fewest GDDR bytes spared a byte of its address.
    LeastSpared,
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

/// A plan that breaks a rule ([`Plan::check`]).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Hazard {
    /// Resident tensors `a` and `b` overlap in the region and live at once: op `op` would find
    /// one where it wrote the other.
    Overlap { a: usize, b: usize, op: usize },
    /// Op `op` and the op one period later see different addresses.
    NotPeriodic { op: usize },
    /// The region does not fit the budget.
    DoesNotFit { region: u64, budget: u64 },
    /// A resident tensor is placed past the region.
    OutOfRegion { tensor: usize },
    /// A held tensor's holders do not serve its readers: one reads from no holder, or from a unit
    /// that is not one, or the readers do not read it alike.
    NotHeld { tensor: usize },
    /// A tensor whose writes are dropped is read, or is not the graph's own, or is resident, or is
    /// written other than by plain moves.
    ReadDropped { tensor: usize },
}

impl std::fmt::Display for Hazard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Hazard::Overlap { a, b, op } => write!(
                f,
                "tensors {a} and {b} share bytes of the region and are both live at op {op}"
            ),
            Hazard::NotPeriodic { op } => {
                write!(
                    f,
                    "op {op} and the op a period later see different addresses"
                )
            }
            Hazard::DoesNotFit { region, budget } => {
                write!(f, "a region of {region} bytes does not fit {budget}")
            }
            Hazard::OutOfRegion { tensor } => {
                write!(f, "tensor {tensor} is placed past the region")
            }
            Hazard::NotHeld { tensor } => {
                write!(f, "tensor {tensor}'s holders do not serve its readers")
            }
            Hazard::ReadDropped { tensor } => {
                write!(f, "tensor {tensor}'s writes are dropped, but it is needed")
            }
        }
    }
}

/// The op that needs most of a unit's arena, and what it needs (`DATA.base` if none planned).
fn neediest(g: &Graph) -> (Option<usize>, u64) {
    g.ops
        .iter()
        .enumerate()
        .filter(|(_, o)| o.l1_top != 0)
        .map(|(k, o)| (Some(k), o.l1_need))
        .max_by_key(|&(k, need)| (need, std::cmp::Reverse(k)))
        .unwrap_or((None, tt_isa::l1::DATA.base))
}

/// Union-find over tensors.
fn root(parent: &mut [usize], mut t: usize) -> usize {
    while parent[t] != t {
        parent[t] = parent[parent[t]];
        t = parent[t];
    }
    t
}

/// The tensors that share an address: under a `period`, those at one place of two layers (the `j`th
/// tensor op `k` touches, and the `j`th the op a period later does); each on its own without one.
fn classes(g: &Graph, period: Option<Period>) -> Vec<Vec<usize>> {
    let n = g.tensors.len();
    let mut parent: Vec<usize> = (0..n).collect();
    if let Some(per) = period {
        for k in per.span() {
            let next = k + per.p;
            if !per.span().contains(&next) {
                continue;
            }
            for (&a, &b) in g.ops[k].tensors.iter().zip(&g.ops[next].tensors) {
                let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
                if ra != rb {
                    parent[ra.max(rb)] = ra.min(rb);
                }
            }
        }
    }
    let mut classes: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for t in 0..n {
        let r = root(&mut parent, t);
        classes.entry(r).or_default().push(t);
    }
    classes.into_values().collect()
}

/// The most a region at the top of an arena ending at `data_end` can take with every op of `g`
/// laid out as it was: `data_end` less the highest of the ops' needs
/// ([`crate::trace::OpRecord::l1_need`], the lowest arena end each op's layouts stand at), in whole
/// [`ALIGN`]s (`docs/guide/l1-residency.md`). At the 1.7B, the `K` = 2048 products'
/// widest blocks set it: 110,464 bytes.
pub fn cap(g: &Graph, data_end: u64) -> u64 {
    let (_, need) = neediest(g);
    data_end.saturating_sub(need) / ALIGN * ALIGN
}

impl Plan {
    /// Plan `g` for a unit arena ending at `data_end`: the tensors whose every use `capable` gives an
    /// L1 path (the op and its use), placed so each layer of `g`'s period runs at the same
    /// addresses, in a region of [`cap`].
    pub fn make(g: &Graph, data_end: u64, capable: impl Fn(&Op, &Use) -> bool) -> Plan {
        Self::make_within(g, cap(g, data_end), capable)
    }

    /// [`Plan::make`] for a region of `budget` bytes a unit: what a capture that kept one has
    /// (`Session::set_residency`), every op planned below it.
    ///
    /// The period's pinning (one address for the tensor at one place of every repeat) is what
    /// lets a layer's repeats share a body (retired: `docs/learnings/failed-approaches.md`), not what makes
    /// a plan correct. Where it costs tensors (a repeat's two tensors live at once, one stays in
    /// GDDR, or a class finds no room), the graph is planned without it too, and the plan that
    /// spares more GDDR bytes is kept (the periodic one on a tie). Where a class finds no room,
    /// each is planned again leaving out first what spares least a byte, not what holds the most
    /// region longest, and the same rule keeps one.
    pub fn make_within(g: &Graph, budget: u64, capable: impl Fn(&Op, &Use) -> bool) -> Plan {
        Self::make_rows(g, budget, Rows::Multicast, capable)
    }

    /// [`Plan::make_within`], with the rows many units read whole delivered as `rows` says.
    pub fn make_rows(
        g: &Graph,
        budget: u64,
        rows: Rows,
        capable: impl Fn(&Op, &Use) -> bool,
    ) -> Plan {
        let started = std::time::Instant::now();
        if let Some(dir) = graphs_dir() {
            static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let n = N.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let path = dir.join(format!(
                "{}-{n}-{}ops.graph",
                std::process::id(),
                g.ops.len()
            ));
            let written = std::fs::File::create(&path).and_then(|f| {
                let mut w = std::io::BufWriter::new(f);
                g.write_text(budget, rows, &mut w)
            });
            eprintln!("RESIDENCY graph {} ({written:?})", path.display());
        }
        let plan = Self::make_rows_timed(g, budget, rows, capable, putting_back());
        if graphs_dir().is_some() {
            eprintln!(
                "RESIDENCY planned {} ops, {} tensors in {:.3} s",
                g.ops.len(),
                g.tensors.len(),
                started.elapsed().as_secs_f64()
            );
        }
        plan
    }

    fn make_rows_timed(
        g: &Graph,
        budget: u64,
        rows: Rows,
        capable: impl Fn(&Op, &Use) -> bool,
        put_back: bool,
    ) -> Plan {
        let period = crate::startup::timed(crate::startup::Stage::Period, || {
            let sigs: Vec<&str> = g.ops.iter().map(|o| o.signature.as_str()).collect();
            period_hashed(&sigs)
        });
        let make = |period, leave| Self::make_inner(g, budget, rows, &capable, period, leave);
        let pinned = make(period, LeaveOut::Longest);
        let room = |p: &Plan| p.place.contains(&Place::Gddr(Reason::Room));
        // Pinning costs tensors where a repeat's two live at once, one stays in GDDR, or a class
        // takes its room in every repeat while the tensors themselves would share it (a layer's
        // products' outputs beside its residual stream, Phase 3).
        let costs = period.is_some()
            && pinned.place.iter().any(|p| {
                matches!(
                    p,
                    Place::Gddr(Reason::OutlivesPeriod | Reason::RepeatInGddr | Reason::Room)
                )
            });
        // The candidates, the first kept on a tie: pinned, then not, each leaving out first what
        // holds the most region longest, then what spares the least a byte (Phase 4: a mask or a
        // table every layer reads lives the whole step and spares the most).
        let mut candidates = vec![(pinned, true)];
        if costs {
            candidates.push((make(None, LeaveOut::Longest), false));
        }
        if room(&candidates[0].0) {
            candidates.push((make(period, LeaveOut::LeastSpared), true));
        }
        if period.is_some() && candidates.iter().any(|(p, pinned)| !pinned && room(p)) {
            candidates.push((make(None, LeaveOut::LeastSpared), false));
        }
        let spared = |p: &Plan| p.gddr_avoided(g).iter().sum::<u64>();
        let mut best = 0;
        for (i, (p, _)) in candidates.iter().enumerate() {
            if spared(p) > spared(&candidates[best].0) {
                best = i;
            }
        }
        let (mut plan, mut is_pinned) = candidates.swap_remove(best);
        // Only now, beside the plan the fit alone chose: a candidate chosen for what it spares once
        // filled can hold more bytes in fewer tensors, and each tensor it gives up can cost a barrier
        // (Qwen4's decode step: 2% fewer bytes read, 10 more barriers, 3% slower by the plan's model).
        if put_back {
            plan.put_back(g);
            // Repeats that hold different tensors at one op cannot see the same addresses. Their
            // plan is as good without the claim, and refused with it. Tensors that had to go back
            // with their whole class may then fit alone.
            if is_pinned && matches!(plan.check(g), Err(Hazard::NotPeriodic { .. })) {
                plan.pinned = false;
                is_pinned = false;
                plan.put_back(g);
            }
        }
        if is_pinned {
            plan
        } else {
            Plan { period, ..plan }.unpinned()
        }
    }

    /// Put back what the fit left out for room ([`Reason::Room`]) wherever it fits beside what is
    /// resident, the most GDDR bytes spared a byte of region held an op first. The fit leaves
    /// tensors out until the rest fit and stops there: of an Inkling 2 Mini chunk of 512 rows it
    /// used 19 of the region's 96 KiB on average. Nothing resident moves.
    ///
    /// Only tensors no tile of which is read on two units: a write that fans out to its readers can
    /// cost more than the GDDR traffic it spares (`docs/learnings/failed-approaches.md`, "A
    /// residency-planned prefill chunk"). Under a period's pinning a class goes back whole, at one
    /// address, or not at all. A place nothing used within [`NEAR_OPS`] ops is taken first
    /// ([`repair`]'s rule), then any that is free.
    fn put_back(&mut self, g: &Graph) {
        let period = self.period.filter(|_| self.pinned);
        struct Out {
            members: Vec<usize>,
            lives: Vec<(usize, usize)>,
            bytes: u64,
            spared: u64,
            /// `bytes` held for this many ops.
            held: u128,
        }
        let mut out: Vec<Out> = classes(g, period)
            .into_iter()
            .filter(|m| {
                m.iter()
                    .all(|&t| self.place[t] == Place::Gddr(Reason::Room) && !g.tensors[t].fans())
            })
            .map(|members| {
                let lives: Vec<(usize, usize)> = members
                    .iter()
                    .filter_map(|&t| g.tensors[t].lifetime())
                    .collect();
                let of = |f: fn(&Tensor) -> u64| members.iter().map(move |&t| f(&g.tensors[t]));
                let bytes = of(Tensor::bytes_a_unit).max().unwrap_or(0);
                let spared = of(|t| t.gddr_bytes().iter().sum()).sum();
                let ops: usize = lives.iter().map(|(a, b)| b - a + 1).sum();
                Out {
                    held: bytes as u128 * ops as u128,
                    members,
                    lives,
                    bytes,
                    spared,
                }
            })
            .filter(|c| c.bytes > 0 && c.bytes <= self.budget)
            .collect();
        // `spared / held`, compared across; the first tensor's on a tie.
        out.sort_by(|a, b| {
            (b.spared as u128 * a.held)
                .cmp(&(a.spared as u128 * b.held))
                .then(a.members[0].cmp(&b.members[0]))
        });
        // What is placed, found by the buckets of ops its lifetimes touch: `(lifetime, range)`.
        let last = g.ops.len() / BUCKET_OPS;
        let bucket = |op: usize| (op / BUCKET_OPS).min(last);
        type Placed = ((usize, usize), (u64, u64));
        let mut buckets: Vec<Vec<Placed>> = vec![Vec::new(); last + 1];
        let note = |buckets: &mut Vec<Vec<Placed>>, life: (usize, usize), range| {
            for placed in &mut buckets[bucket(life.0)..=bucket(life.1)] {
                placed.push((life, range));
            }
        };
        let mut class = 0;
        for (t, p) in self.place.iter().enumerate() {
            if let Place::Resident {
                class: c,
                offset,
                bytes,
            } = *p
            {
                class = class.max(c + 1);
                if let Some(life) = g.tensors[t].lifetime() {
                    note(&mut buckets, life, (offset, offset + bytes));
                }
            }
        }
        let mut conflicts: Vec<(u64, u64)> = Vec::new();
        for c in out {
            let at = [NEAR_OPS, 0].into_iter().find_map(|by| {
                conflicts.clear();
                for &(s, e) in &c.lives {
                    for placed in &buckets[bucket(s.saturating_sub(by))..=bucket(e + by)] {
                        conflicts.extend(
                            placed
                                .iter()
                                .filter(|((a, b), _)| s <= b + by && *a <= e + by)
                                .map(|&(_, range)| range),
                        );
                    }
                }
                let at = lowest_free(&mut conflicts, c.bytes);
                (at + c.bytes <= self.budget).then_some(at)
            });
            let Some(offset) = at else { continue };
            for &t in &c.members {
                self.place[t] = Place::Resident {
                    class,
                    offset,
                    bytes: c.bytes,
                };
            }
            for &life in &c.lives {
                note(&mut buckets, life, (offset, offset + c.bytes));
            }
            self.region = self.region.max(offset + c.bytes);
            class += 1;
        }
    }

    /// A plan made without its period's pinning keeps the period for its report, not its check.
    fn unpinned(self) -> Plan {
        Plan {
            pinned: false,
            ..self
        }
    }

    fn make_inner(
        g: &Graph,
        budget: u64,
        rows: Rows,
        capable: &impl Fn(&Op, &Use) -> bool,
        period: Option<Period>,
        leave: LeaveOut,
    ) -> Plan {
        let (neediest, _) = neediest(g);
        // Each tensor on its own first.
        let mut reason: Vec<Option<Reason>> = g
            .tensors
            .iter()
            .map(|t| {
                if t.agent {
                    Some(Reason::Agent)
                } else if !t.internal {
                    Some(Reason::Output)
                } else if !t.uses.iter().any(Use::reads) {
                    Some(Reason::NeverRead)
                } else if !t.uses[0].writes() {
                    Some(Reason::ReadFirst)
                } else if t.uses.iter().any(|u| u.reads() && u.writes()) {
                    Some(Reason::ReadAndWritten)
                } else if t.uses.iter().any(|u| !capable(&g.ops[u.op], u))
                    || t.replicated()
                        && match rows {
                            Rows::Gddr => true,
                            Rows::Multicast => false,
                            Rows::Held(_) => !t.read_alike(),
                        }
                {
                    Some(Reason::NoPath)
                } else {
                    None
                }
            })
            .collect();
        let dropped: BTreeSet<usize> = (0..g.tensors.len())
            .filter(|&t| {
                reason[t] == Some(Reason::NeverRead) && g.tensors[t].uses.iter().all(|u| u.plain)
            })
            .collect();
        let mut classes = classes(g, period);
        for members in &classes {
            if members.len() > 1 && members.iter().any(|&t| reason[t].is_some()) {
                for &t in members {
                    reason[t].get_or_insert(Reason::RepeatInGddr);
                }
            }
        }
        // A class's members must live one after another.
        for members in &classes {
            let mut spans: Vec<(usize, usize)> = members
                .iter()
                .filter(|&&t| reason[t].is_none())
                .filter_map(|&t| g.tensors[t].lifetime())
                .collect();
            spans.sort_unstable();
            if spans.windows(2).any(|w| w[1].0 <= w[0].1) {
                for &t in members {
                    reason[t].get_or_insert(Reason::OutlivesPeriod);
                }
            }
        }
        classes.retain(|m| reason[m[0]].is_none());
        let stats = std::env::var_os("TT_PROBE_RESIDENCY_STATS").is_some();
        let (started, mut fits) = (std::time::Instant::now(), 0usize);
        // Each class's lifetimes and bytes, once (`class_bytes` reads every use of its members).
        let unit: Vec<u64> = g.tensors.iter().map(Tensor::bytes_a_unit).collect();
        let lives: Vec<Vec<(usize, usize)>> = classes
            .iter()
            .map(|m| m.iter().filter_map(|&t| g.tensors[t].lifetime()).collect())
            .collect();
        let bytes: Vec<u64> = classes
            .iter()
            .map(|m| m.iter().map(|&t| unit[t]).max().unwrap_or(0))
            .collect();
        // The order the classes are left out in: each class's cost is its own, so leaving out the
        // costliest of what is left, one at a time, takes them in one order fixed at the start
        // (the later class first on a tie, as the index broke it).
        let mut out: Vec<usize> = (0..classes.len()).collect();
        match leave {
            LeaveOut::Longest => {
                let cost: Vec<u64> = (0..classes.len())
                    .map(|c| {
                        let life: usize = lives[c].iter().map(|(a, b)| b - a + 1).sum();
                        bytes[c] * life as u64
                    })
                    .collect();
                out.sort_by(|&a, &b| (cost[b], b).cmp(&(cost[a], a)));
            }
            LeaveOut::LeastSpared => {
                // `spared / bytes`, compared across: `spared_a * bytes_b` against the other.
                let of: Vec<(u128, u128)> = classes
                    .iter()
                    .enumerate()
                    .map(|(c, m)| {
                        let spared: u64 = m
                            .iter()
                            .map(|&t| g.tensors[t].gddr_bytes().iter().sum::<u64>())
                            .sum();
                        (spared as u128, bytes[c].max(1) as u128)
                    })
                    .collect();
                out.sort_by(|&a, &b| {
                    (of[a].0 * of[b].1)
                        .cmp(&(of[b].0 * of[a].1))
                        .then(b.cmp(&a))
                });
            }
        }
        // A fit's region is at least the bytes of the classes live at any one op (they meet
        // pairwise, so their ranges are disjoint): while that exceeds the budget no fit can fit,
        // and the class is left out without one. The first fit that fits is the plan, as when every
        // count was fitted.
        let mut live = LiveBytes::new(g.ops.len());
        for c in 0..classes.len() {
            for &(a, b) in &lives[c] {
                live.add(a, b, bytes[c] as i64);
            }
        }
        let mut left_out = vec![false; classes.len()];
        let mut next = 0;
        loop {
            if next == classes.len() || live.max() <= budget as i64 {
                fits += 1;
                let kept: Vec<usize> = (0..classes.len()).filter(|&c| !left_out[c]).collect();
                let (mut offsets, mut region) = first_fit(&lives, &bytes, &kept, g.ops.len());
                if region <= budget || kept.is_empty() {
                    region = repair(
                        &lives,
                        &bytes,
                        &kept,
                        g.ops.len(),
                        NEAR_OPS,
                        &mut offsets,
                        budget,
                    );
                    if stats {
                        eprintln!(
                            "RESIDENCY make_inner {leave:?} pinned {}: {} classes, {} kept, {fits} fits, {:.3} s",
                            period.is_some(),
                            classes.len(),
                            kept.len(),
                            started.elapsed().as_secs_f64()
                        );
                    }
                    let mut place: Vec<Place> = reason
                        .iter()
                        .map(|r| Place::Gddr(r.unwrap_or(Reason::Room)))
                        .collect();
                    for (k, &c) in kept.iter().enumerate() {
                        for &t in &classes[c] {
                            place[t] = Place::Resident {
                                class: k,
                                offset: offsets[c],
                                bytes: bytes[c],
                            };
                        }
                    }
                    let held = match rows {
                        Rows::Held(h) => held_rows(g, &place, h),
                        _ => BTreeMap::new(),
                    };
                    return Plan {
                        place,
                        region,
                        budget,
                        neediest,
                        period,
                        pinned: true,
                        held,
                        dropped,
                    };
                }
            }
            let c = out[next];
            next += 1;
            left_out[c] = true;
            for &(a, b) in &lives[c] {
                live.add(a, b, -(bytes[c] as i64));
            }
            for &t in &classes[c] {
                reason[t] = Some(Reason::Room);
            }
        }
    }

    /// Check the plan against `g`'s rules, independently of how it was made.
    pub fn check(&self, g: &Graph) -> Result<(), Hazard> {
        if self.region > self.budget {
            return Err(Hazard::DoesNotFit {
                region: self.region,
                budget: self.budget,
            });
        }
        let resident: Vec<(usize, u64, u64, (usize, usize))> = self
            .place
            .iter()
            .enumerate()
            .filter_map(|(t, p)| match *p {
                Place::Resident { offset, bytes, .. } => {
                    Some((t, offset, bytes, g.tensors[t].lifetime()?))
                }
                Place::Gddr(_) => None,
            })
            .collect();
        for &(t, offset, bytes, _) in &resident {
            if offset + bytes > self.region || offset % ALIGN != 0 {
                return Err(Hazard::OutOfRegion { tensor: t });
            }
        }
        // Fast O(R log R) sweep to prove no overlaps; if one is found, run the exact O(R^2) scan
        // below so the reported `(a, b, op)` matches the canonical tensor-index order.
        let mut by_start: Vec<(usize, usize, u64, u64)> = resident
            .iter()
            .map(|&(_, o, b, (s, e))| (s, e, o, o + b))
            .collect();
        by_start.sort_unstable_by_key(|&(s, ..)| s);
        let mut has_overlap = false;
        'sweep: for (i, &(sa, ea, oa, oa_end)) in by_start.iter().enumerate() {
            for &(sb, eb, ob, ob_end) in &by_start[i + 1..] {
                if sb > ea {
                    break;
                }
                if sa <= eb && oa < ob_end && ob < oa_end {
                    has_overlap = true;
                    break 'sweep;
                }
            }
        }
        if has_overlap {
            for (i, &(a, oa, ba, (sa, ea))) in resident.iter().enumerate() {
                for &(b, ob, bb, (sb, eb)) in &resident[i + 1..] {
                    let bytes_meet = oa < ob + bb && ob < oa + ba;
                    let lives_meet = sa <= eb && sb <= ea;
                    if bytes_meet && lives_meet {
                        return Err(Hazard::Overlap {
                            a,
                            b,
                            op: sa.max(sb),
                        });
                    }
                }
            }
        }
        for &t in &self.dropped {
            let tensor = &g.tensors[t];
            let needed = !tensor.internal
                || tensor.agent
                || tensor.uses.iter().any(|u| u.reads() || !u.plain)
                || matches!(self.place.get(t), Some(Place::Resident { .. }));
            if needed {
                return Err(Hazard::ReadDropped { tensor: t });
            }
        }
        for (&t, h) in &self.held {
            let tensor = &g.tensors[t];
            let by = tensor.read_by();
            // A holder holds what it reads itself, so it serves the readers of the same tiles.
            let serves = matches!(self.place.get(t), Some(Place::Resident { .. }))
                && !h.holders.is_empty()
                && h.holders.iter().all(|v| by.contains_key(v))
                && h.of.keys().eq(by.keys())
                && h.of
                    .iter()
                    .all(|(u, v)| h.holders.contains(v) && by[u] == by[v]);
            if !serves {
                return Err(Hazard::NotHeld { tensor: t });
            }
        }
        if let Some(per) = self.period.filter(|_| self.pinned) {
            let seen = |k: usize| -> Vec<Option<u64>> {
                g.ops[k]
                    .tensors
                    .iter()
                    .map(|&t| match self.place[t] {
                        Place::Resident { offset, .. } => Some(offset),
                        Place::Gddr(_) => None,
                    })
                    .collect()
            };
            for k in per.span() {
                if per.span().contains(&(k + per.p)) && seen(k) != seen(k + per.p) {
                    return Err(Hazard::NotPeriodic { op: k });
                }
            }
        }
        Ok(())
    }

    /// The resident tensors.
    pub fn resident(&self) -> impl Iterator<Item = usize> + '_ {
        self.place
            .iter()
            .enumerate()
            .filter(|(_, p)| matches!(p, Place::Resident { .. }))
            .map(|(t, _)| t)
    }

    /// A stable hash of what the plan decided over `g`'s ops: equal plans of equal graphs are
    /// equal, whatever run made them.
    pub fn signature(&self, g: &Graph) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for o in &g.ops {
            o.signature.hash(&mut h);
            for &t in &o.tensors {
                match self.place[t] {
                    Place::Resident { offset, bytes, .. } => (1u8, offset, bytes).hash(&mut h),
                    Place::Gddr(r) => (0u8, r as u64, 0u64).hash(&mut h),
                }
                if let Some(held) = self.held.get(&t) {
                    held.holders.hash(&mut h);
                }
                self.dropped.contains(&t).hash(&mut h);
            }
        }
        self.region.hash(&mut h);
        h.finish()
    }

    /// The region the repeats alone need: the highest byte of the addresses some tensor made in a
    /// repeat holds. What the head and tail add beyond it (a step's logits, read whole by one unit)
    /// could leave the plan without changing a layer.
    pub fn region_within_repeats(&self, g: &Graph) -> u64 {
        let Some(per) = self.period else {
            return self.region;
        };
        self.place
            .iter()
            .enumerate()
            .filter_map(|(t, p)| match *p {
                Place::Resident { offset, bytes, .. }
                    if per.span().contains(&g.tensors[t].lifetime()?.0) =>
                {
                    Some(offset + bytes)
                }
                _ => None,
            })
            .max()
            .unwrap_or(0)
    }

    /// What the plan's resident tensors would no longer move through GDDR: `[read, written]`.
    pub fn gddr_avoided(&self, g: &Graph) -> [u64; 2] {
        self.resident().fold([0, 0], |[r, w], t| {
            let [a, b] = g.tensors[t].gddr_bytes();
            [r + a, w + b]
        })
    }

    /// The plan, as the lines a probe prints (`RESIDENCY ...`).
    pub fn report(&self, g: &Graph) -> String {
        let mut out = String::new();
        let local: [u64; 2] = g.tensors.iter().fold([0, 0], |[r, w], t| {
            let [a, b] = t.gddr_bytes();
            [r + a, w + b]
        });
        let external = g
            .ops
            .iter()
            .fold([0, 0], |[r, w], o| [r + o.external[0], w + o.external[1]]);
        let unplanned: BTreeSet<(&str, &str)> = g
            .unplanned()
            .map(|k| (g.ops[k].label, g.ops[k].what))
            .collect();
        let _ = writeln!(
            out,
            "RESIDENCY graph: {} ops, {} capture tensors ({} internal); GDDR {} B read / {} B written of \
             them, {} B / {} B external; {} moves unattributed; {} ops unplanned {:?}",
            g.ops.len(),
            g.tensors.len(),
            g.tensors.iter().filter(|t| t.internal).count(),
            local[0],
            local[1],
            external[0],
            external[1],
            g.unattributed,
            g.unplanned().count(),
            unplanned,
        );
        match self.period {
            Some(p) => {
                let _ = writeln!(
                    out,
                    "RESIDENCY period: {} ops x {} from op {} ({} of {} ops repeat at it); addresses {}",
                    p.p,
                    p.repeats,
                    p.start,
                    p.matches,
                    g.ops.len() - p.p,
                    if self.pinned {
                        "the same in every repeat"
                    } else {
                        "not pinned: pinning spared less"
                    }
                );
            }
            None => {
                let _ = writeln!(out, "RESIDENCY period: none");
            }
        }
        let avoided = self.gddr_avoided(g);
        let classes: BTreeSet<usize> = self
            .place
            .iter()
            .filter_map(|p| match p {
                Place::Resident { class, .. } => Some(*class),
                Place::Gddr(_) => None,
            })
            .collect();
        let neediest = self
            .neediest
            .map(|k| format!("{}/{}", g.ops[k].label, g.ops[k].what))
            .unwrap_or_default();
        let _ = writeln!(
            out,
            "RESIDENCY plan: {} tensors resident in {} addresses; region {} B a unit ({} B within the \
             repeats) of a budget of {} B (the neediest op {neediest}); {} B a unit left for prefetched \
             B; GDDR avoided {} B read / {} B written; check: {}; signature {:016x}",
            self.resident().count(),
            classes.len(),
            self.region,
            self.region_within_repeats(g),
            self.budget,
            self.budget.saturating_sub(self.region),
            avoided[0],
            avoided[1],
            match self.check(g) {
                Ok(()) => "ok".to_string(),
                Err(e) => e.to_string(),
            },
            self.signature(g),
        );
        // Each address, by its first member.
        let mut seen = BTreeSet::new();
        for (t, p) in self.place.iter().enumerate() {
            let Place::Resident {
                class,
                offset,
                bytes,
            } = *p
            else {
                continue;
            };
            if !seen.insert(class) {
                continue;
            }
            let members = self
                .place
                .iter()
                .filter(|q| matches!(q, Place::Resident { class: c, .. } if *c == class))
                .count();
            let _ = writeln!(
                out,
                "RESIDENCY   @{offset:>7} {bytes:>7} B x{members:<3} {}",
                describe(g, t)
            );
        }
        let mut by_reason: BTreeMap<Reason, (usize, u64)> = BTreeMap::new();
        for (t, p) in self.place.iter().enumerate() {
            if let Place::Gddr(r) = p {
                let e = by_reason.entry(*r).or_default();
                e.0 += 1;
                let [a, b] = g.tensors[t].gddr_bytes();
                e.1 += a + b;
            }
        }
        for (r, (count, bytes)) in by_reason {
            let _ = writeln!(
                out,
                "RESIDENCY   in GDDR, {r:?}: {count} tensors, {bytes} B moved"
            );
        }
        // The internal tensors left out, by what made them; those left out for room with what
        // they would take a unit.
        let mut left: BTreeMap<String, usize> = BTreeMap::new();
        for (t, p) in self.place.iter().enumerate() {
            if let Place::Gddr(r) = p {
                let what = match r {
                    Reason::Output => continue,
                    Reason::Room => format!(
                        "Room ({} B a unit): {}",
                        g.tensors[t].bytes_a_unit(),
                        describe(g, t)
                    ),
                    r => format!("{r:?}: {}", describe(g, t)),
                };
                *left.entry(what).or_default() += 1;
            }
        }
        for (what, count) in left.iter().take(32) {
            let _ = writeln!(out, "RESIDENCY   left x{count:<3} {what}");
        }
        out
    }
}

/// A plan applied to a capture of the same graph (`docs/guide/l1-residency.md`):
/// what the planned capture's ops' lists become, op by op, so its resident tensors move between
/// units' L1 and never through GDDR.
///
/// The planned capture allocates the same tensors in the same order as the plan pass, so a
/// tensor is known by its place in the capture's allocations. Each resident tensor `t` holds, on
/// every unit that reads it, the tiles that unit reads (over all its readers), in tile order,
/// from `region_base + offset(t)`, a slot each. So:
/// - a whole move that **reads** a resident tensor on unit `u` (a plain `READ`, or one a
///   `READ_RUN` without flags expands to) becomes a read of `u`'s own region over the NoC
///   (`op::READ_L1` of its own tile);
/// - a whole move that **writes** one (a plain `WRITE`, or one a `WRITE_RUN` expands to) becomes,
///   for each address the tile has on the units that read it, an `op::WRITE_L1` to the writing
///   unit itself and one `op::WRITE_L1_MCAST` a rectangle of the others (a single tile, a
///   `WRITE_L1`).
///
/// A dropped tensor's writes ([`Plan::dropped`]) go nowhere: removed from the list.
///
/// A held tensor ([`Plan::held`], [`Rows::Held`]) is held by its holders alone, each holding the
/// tiles its readers read: a read becomes an `op::READ_L1` of the reader's holder's region, and a
/// write one `op::WRITE_L1` to each holder of the tile, no multicast. Reads of consecutive slots from
/// one tile into consecutive slots are one `READ_L1`, up to a request.
///
/// A record that touches a resident tensor is rewritten whole, so all its moves must; anything
/// else is a planned capture that is not its plan's, refused by name.
/// The prefix of `allocs` already verified by [`Applied::check_op`] for an ongoing capture, keyed
/// by its boundary serials and op index so reusing an `Applied` across captures re-checks from 0.
#[derive(Default, Debug)]
struct CheckedAllocs {
    first_serial: u64,
    last_serial: u64,
    len: usize,
    last_k: usize,
}

#[derive(Debug)]
pub struct Applied {
    pub graph: Graph,
    pub plan: Plan,
    /// Each op's shape in the plan pass ([`crate::trace::OpRecord::shape`]): the planned capture's
    /// must equal it, op for op.
    pub shapes: Vec<u64>,
    /// Where the region begins on every unit.
    pub region_base: u64,
    /// The session's units' coordinates, by unit.
    pub coords: Vec<(u8, u8)>,
    /// Per tensor, per unit that reads it: the tiles it holds, in address order.
    holds: Vec<BTreeMap<usize, Vec<u32>>>,
    /// The (op, unit) lists that move a resident or dropped tensor in the plan pass, made when
    /// first asked ([`Applied::touches`]; forgotten when the plan changes).
    touched: std::sync::OnceLock<BTreeSet<(usize, usize)>>,
    /// Prefix of `allocs` already validated during the current capture's [`Applied::check_op`]
    /// sequence, avoiding O(ops * allocs) re-scans.
    checked_allocs: std::sync::Mutex<CheckedAllocs>,
    /// What the L2 graph's passes decided for the planned capture's tile ops
    /// ([`crate::graph::Decisions`]): none yet (G0).
    pub decisions: std::sync::Arc<crate::graph::Decisions>,
}

impl Clone for Applied {
    fn clone(&self) -> Self {
        Applied {
            graph: self.graph.clone(),
            plan: self.plan.clone(),
            shapes: self.shapes.clone(),
            region_base: self.region_base,
            coords: self.coords.clone(),
            holds: self.holds.clone(),
            touched: self.touched.clone(),
            checked_allocs: Default::default(),
            decisions: self.decisions.clone(),
        }
    }
}

impl Applied {
    /// `plan` of `graph`, made with its region below `region_base`'s end, for a session of units at
    /// `coords`; `None` if nothing is resident.
    pub fn new(
        graph: Graph,
        plan: Plan,
        shapes: Vec<u64>,
        region_base: u64,
        coords: Vec<(u8, u8)>,
    ) -> Option<Self> {
        if plan.resident().next().is_none() && plan.dropped.is_empty() {
            return None;
        }
        let holds = graph
            .tensors
            .iter()
            .enumerate()
            .map(|(t, tensor)| {
                let per_unit = tensor.read_by();
                match plan.held.get(&t) {
                    Some(h) => per_unit
                        .into_iter()
                        .filter(|(unit, _)| h.holders.contains(unit))
                        .map(|(unit, tiles)| (unit, tiles.into_iter().collect()))
                        .collect(),
                    None => per_unit
                        .into_iter()
                        .map(|(unit, tiles)| (unit, tiles.into_iter().collect()))
                        .collect(),
                }
            })
            .collect();
        Some(Applied {
            graph,
            plan,
            shapes,
            region_base,
            coords,
            holds,
            touched: Default::default(),
            checked_allocs: Default::default(),
            decisions: Default::default(),
        })
    }

    /// Whether op `k`'s lists on unit `u` moved a resident or dropped tensor in the plan pass: the
    /// only lists [`Applied::rewrite`] changes. The others are kept as they are, unread: a
    /// product's gathers expand to every weight tile it reads. A planned capture whose other lists
    /// move one is refused all the same, by [`Applied::verify`].
    pub(crate) fn touches(&self, k: usize, u: usize) -> bool {
        self.touched
            .get_or_init(|| {
                self.plan
                    .resident()
                    .chain(self.plan.dropped.iter().copied())
                    .flat_map(|t| &self.graph.tensors[t].uses)
                    .flat_map(|w| w.reads.keys().chain(w.writes.keys()).map(|&u| (w.op, u)))
                    .collect()
            })
            .contains(&(k, u))
    }

    /// Forget what [`Applied::touches`] found: the plan changed.
    pub(crate) fn forget_touches(&mut self) {
        self.touched = Default::default();
        *self
            .checked_allocs
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = CheckedAllocs::default();
    }

    /// Whether op `k`, about to be queued as `queues` (each unit's steps, before
    /// [`Applied::rewrite`]) with `allocs` the capture's tensors so far, is the plan pass's op `k`:
    /// the same tensors allocated so far, and every move of every list on the same tensor's same
    /// tiles, read or written alike, as [`Graph::from_capture`] attributes them. Checked before
    /// the op runs, so a capture of another graph is stopped before any of its ops reads what the
    /// plan put in L1 for this one (an op given other data can stop the queue: a division by
    /// zero, `dm::error::DOMAIN`).
    pub(crate) fn check_op(
        &self,
        index: &Index,
        allocs: &[Placement],
        k: usize,
        queues: &[Vec<crate::tensor::Step>],
    ) -> Result<(), String> {
        use crate::tensor::Step;
        if allocs.len() > self.graph.tensors.len() {
            return Err(format!(
                "op {k}: {} tensors allocated against the plan's {}",
                allocs.len(),
                self.graph.tensors.len()
            ));
        }
        let start = if k == 0 || allocs.is_empty() {
            0
        } else {
            let guard = self
                .checked_allocs
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if guard.len > 0
                && guard.len <= allocs.len()
                && k > guard.last_k
                && allocs[0].serial() == guard.first_serial
                && allocs[guard.len - 1].serial() == guard.last_serial
            {
                guard.len
            } else {
                0
            }
        };
        if let Some(t) = (start..allocs.len()).find(|&t| {
            let want = &self.graph.tensors[t];
            allocs[t].tiles() != want.tiles || allocs[t].slot_bytes() != want.slot_bytes
        }) {
            return Err(format!("op {k}: tensor {t} is not the plan's"));
        }
        {
            let mut guard = self
                .checked_allocs
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let (Some(first), Some(last)) = (allocs.first(), allocs.last()) {
                *guard = CheckedAllocs {
                    first_serial: first.serial(),
                    last_serial: last.serial(),
                    len: allocs.len(),
                    last_k: k,
                };
            } else {
                guard.len = 0;
                guard.last_k = k;
            }
        }
        let mut uses: BTreeMap<usize, Use> = BTreeMap::new();
        let mut unit_uses = UnitUses::default();
        let mut cache = [None; 16];
        let mut unread = 0;
        for (u, steps) in queues.iter().enumerate() {
            let mut access = |w: [u32; 8], whole: bool, kind: u16| {
                let write = match w[0] {
                    op::READ | op::READ_TRANSPOSED | op::READ_BROADCAST_COL => false,
                    op::WRITE => true,
                    _ => return,
                };
                if let Some((t, tile)) = index.find_cached(w[1], w[3], &mut cache) {
                    unit_uses.record(t, tile, write, u64::from(w[5]), whole, kind);
                }
            };
            for step in steps {
                match step {
                    Step::List { entries, .. } => unread += walk(entries, &mut access),
                    Step::Transfer { batches, .. } => {
                        for b in batches {
                            unread += walk(&b.read, &mut access);
                            unread += walk(&b.write, &mut access);
                        }
                    }
                    Step::Kernel { .. } => {}
                }
            }
            unit_uses.merge_into(k, u, &mut uses, None);
        }
        let want = self.graph.ops.get(k).map_or(&[][..], |o| &o.tensors[..]);
        let same = unread == 0
            && uses.len() == want.len()
            && want.iter().all(|&t| {
                let tensor_uses = &self.graph.tensors[t].uses;
                let planned = tensor_uses
                    .binary_search_by_key(&k, |w| w.op)
                    .ok()
                    .map(|i| &tensor_uses[i]);
                planned.is_some_and(|w| uses.get(&t).is_some_and(|got| got == w))
            });
        if same {
            Ok(())
        } else {
            Err(format!(
                "op {k} moves other tensors than the plan pass's: {}",
                self.difference(k, want, &uses, unread)
            ))
        }
    }

    /// How op `k`'s `uses` differ from the plan pass's, of its tensors `want`, for a person.
    fn difference(
        &self,
        k: usize,
        want: &[usize],
        uses: &BTreeMap<usize, Use>,
        unread: u64,
    ) -> String {
        let name = self.graph.ops.get(k).map_or("past the plan's", |o| {
            if o.what.is_empty() {
                o.label
            } else {
                o.what
            }
        });
        let mut said = vec![format!("the plan's is `{name}`")];
        if unread > 0 {
            said.push(format!("{unread} moves of a kind it does not read"));
        }
        let count = |m: &BTreeMap<usize, BTreeSet<u32>>| {
            let tiles: BTreeSet<u32> = m.values().flatten().copied().collect();
            format!("{} tiles on {} units", tiles.len(), m.len())
        };
        let of = |u: Option<&Use>| {
            u.map_or("not at all".into(), |u| {
                format!(
                    "reads {}, writes {}, {:?} bytes, kinds {:#b}",
                    count(&u.reads),
                    count(&u.writes),
                    u.bytes,
                    u.kinds
                )
            })
        };
        let all: BTreeSet<usize> = want.iter().copied().chain(uses.keys().copied()).collect();
        for t in all {
            let planned = self.graph.tensors[t].uses.iter().find(|u| u.op == k);
            let got = uses.get(&t);
            if planned != got {
                let tiles = self.graph.tensors[t].tiles;
                let (planned, got) = (of(planned), of(got));
                said.push(format!(
                    "tensor {t} of {tiles} tiles: {got}; planned {planned}"
                ));
            }
        }
        said.join("; ")
    }

    /// Whether capture `c`, ending, with `allocs` its tensors, is the plan applied: the plan pass's
    /// ops laid out alike, the same tensors allocated in order, nothing stopped the rewrite, no
    /// resident tensor moved through GDDR (its graph, read off the streams as the plan pass's was),
    /// and none, resident or dropped, wanted there by what the streams do not show: whoever reads it
    /// after the capture, or the other card's E1. A graph alike in every move can differ in those (a
    /// later build's step that also returns a tensor its plan keeps in L1).
    pub(crate) fn verify(&self, c: &Capture, allocs: &[Placement]) -> Result<(), String> {
        self.verify_threads(c, allocs, worker_threads(c.ops.len()))
    }

    fn verify_threads(
        &self,
        c: &Capture,
        allocs: &[Placement],
        threads: usize,
    ) -> Result<(), String> {
        if let Some(why) = &c.plan_mismatch {
            return Err(why.clone());
        }
        if c.ops.len() != self.shapes.len() {
            return Err(format!(
                "{} ops against the plan's {}",
                c.ops.len(),
                self.shapes.len()
            ));
        }
        if let Some(k) = (0..c.ops.len()).find(|&k| c.ops[k].shape != self.shapes[k]) {
            return Err(format!("op {k} is laid out unlike the plan pass's"));
        }
        if allocs.len() != self.graph.tensors.len() {
            return Err(format!(
                "{} tensors allocated against the plan's {}",
                allocs.len(),
                self.graph.tensors.len()
            ));
        }
        if let Some(t) = (0..allocs.len()).find(|&t| {
            let want = &self.graph.tensors[t];
            allocs[t].tiles() != want.tiles || allocs[t].slot_bytes() != want.slot_bytes
        }) {
            return Err(format!("tensor {t} is not the plan's"));
        }
        if c.ops.is_empty() {
            return Ok(());
        }
        let tracked: Vec<bool> = (0..allocs.len())
            .map(|t| self.resident(t) || self.dropped(t))
            .collect();
        if !tracked.iter().any(|&b| b) {
            return Ok(());
        }
        let internal = freed_inside(c);
        if let Some(t) =
            (0..allocs.len()).find(|&t| tracked[t] && !internal.contains(&allocs[t].serial()))
        {
            return Err(format!(
                "tensor {t}, never in GDDR by the plan, outlives the capture"
            ));
        }
        let op_allocs = op_alloc_prefixes(c, allocs.len());
        let max_allocs = op_allocs.last().copied().unwrap_or(0);
        let timed = TimedIndex::build(&allocs[..max_allocs]);
        for (k, rec) in c.ops.iter().enumerate() {
            let Some(agent) = rec.desc.agent else {
                continue;
            };
            let index = timed.snapshot_at(op_allocs[k]);
            let mut cache = [None; 16];
            let moved = rec.desc.reads.iter().chain(&rec.desc.writes);
            for &(channel, base, _) in moved.flat_map(|d| &d.gddr) {
                let at = u32::try_from(base).ok();
                if let Some((t, _)) =
                    at.and_then(|o| index.find_cached(channel.into(), o, &mut cache))
                {
                    if tracked[t] {
                        return Err(format!(
                            "tensor {t}, never in GDDR by the plan, is moved by {agent} at op {k}"
                        ));
                    }
                }
            }
        }
        // Birth/death events for resident and dropped extents only; their `died` steps were
        // computed against every allocation so reuse by non-resident tensors kills them at the
        // exact allocation index where `Index::extend` would drop them.
        struct LiveEvent {
            step: usize,
            birth: bool,
            channel: u8,
            base: u64,
            end: u64,
            tensor: usize,
        }
        let mut events: Vec<LiveEvent> = Vec::new();
        for (ci, list) in timed.channels.iter().enumerate() {
            let channel = ci as u8;
            for e in list {
                if !tracked[e.extent.tensor] || e.born >= e.died {
                    continue;
                }
                events.push(LiveEvent {
                    step: e.born,
                    birth: true,
                    channel,
                    base: e.base,
                    end: e.extent.end,
                    tensor: e.extent.tensor,
                });
                if e.died <= max_allocs {
                    events.push(LiveEvent {
                        step: e.died,
                        birth: false,
                        channel,
                        base: e.base,
                        end: e.extent.end,
                        tensor: e.extent.tensor,
                    });
                }
            }
        }
        events.sort_unstable_by_key(|ev| (ev.step, ev.birth));
        let calls: Vec<crate::trace::CallIndex> =
            c.units.iter().map(crate::trace::CallIndex::of).collect();
        let n_channels = timed.channels.len();
        let threads = threads.min(c.ops.len()).max(1);
        let scan_chunk = |lo: usize, hi: usize| -> BTreeMap<usize, usize> {
            let init_step = op_allocs[lo];
            let mut live_channels: Vec<BTreeMap<u64, (u64, usize)>> =
                vec![BTreeMap::new(); n_channels];
            let mut bounds: Vec<(u64, u64)> = vec![(u64::MAX, 0); n_channels];
            let mut dirty: Vec<bool> = vec![false; n_channels];
            let mut live_count = 0usize;
            for (ci, list) in timed.channels.iter().enumerate() {
                for e in list {
                    if tracked[e.extent.tensor] && e.born <= init_step && init_step < e.died {
                        live_channels[ci].insert(e.base, (e.extent.end, e.extent.tensor));
                        live_count += 1;
                    }
                }
                if let (Some((&min_b, _)), Some((_, &(max_e, _)))) = (
                    live_channels[ci].first_key_value(),
                    live_channels[ci].last_key_value(),
                ) {
                    bounds[ci] = (min_b, max_e);
                }
            }
            let mut ev_idx = events.partition_point(|ev| ev.step <= init_step);
            let mut first_hit: BTreeMap<usize, usize> = BTreeMap::new();
            for k in lo..hi {
                let cur_step = op_allocs[k];
                let mut any_dirty = false;
                while ev_idx < events.len() && events[ev_idx].step <= cur_step {
                    let ev = &events[ev_idx];
                    ev_idx += 1;
                    let ci = usize::from(ev.channel);
                    if ev.birth {
                        if live_channels[ci]
                            .insert(ev.base, (ev.end, ev.tensor))
                            .is_none()
                        {
                            live_count += 1;
                        }
                    } else if live_channels[ci].remove(&ev.base).is_some() {
                        live_count -= 1;
                    }
                    dirty[ci] = true;
                    any_dirty = true;
                }
                if any_dirty {
                    for ci in 0..n_channels {
                        if dirty[ci] {
                            dirty[ci] = false;
                            bounds[ci] = match (
                                live_channels[ci].first_key_value(),
                                live_channels[ci].last_key_value(),
                            ) {
                                (Some((&min_b, _)), Some((_, &(max_e, _)))) => (min_b, max_e),
                                _ => (u64::MAX, 0),
                            };
                        }
                    }
                }
                if live_count == 0 {
                    continue;
                }
                let rec = &c.ops[k];
                let mut check_move = |w: [u32; 8], _whole: bool, _kind: u16| {
                    if !matches!(
                        w[0],
                        op::READ | op::READ_TRANSPOSED | op::READ_BROADCAST_COL | op::WRITE
                    ) {
                        return;
                    }
                    let ci = w[1] as usize;
                    if let Some(&(min_b, max_e)) = bounds.get(ci) {
                        let at = u64::from(w[3]);
                        if at >= min_b && at < max_e {
                            if let Some((_, &(end, t))) = live_channels[ci].range(..=at).next_back()
                            {
                                if at < end {
                                    first_hit.entry(t).or_insert(k);
                                }
                            }
                        }
                    }
                };
                for (u, (uc, own)) in c.units.iter().zip(&rec.entries).enumerate() {
                    let stream = &uc.stream[own.clone()];
                    let mut i = 0;
                    while i < stream.len() {
                        let head = stream[i][0];
                        if head == op::PAIR_CALL {
                            if let Some(p) = calls[u].get(own.start + i) {
                                for section in uc.pending_sections.iter().skip(2 * p).take(2) {
                                    walk(section, &mut check_move);
                                }
                            }
                            i += 1;
                            continue;
                        }
                        let n = record::len(head);
                        if n > 1 {
                            walk(&stream[i..(i + n).min(stream.len())], &mut check_move);
                            i += n;
                        } else {
                            if matches!(
                                head,
                                op::READ | op::READ_TRANSPOSED | op::READ_BROADCAST_COL | op::WRITE
                            ) {
                                check_move(stream[i], true, access::PLAIN);
                            }
                            i += 1;
                        }
                    }
                }
            }
            first_hit
        };
        let chunk_hits: Vec<BTreeMap<usize, usize>> = if threads == 1 {
            vec![scan_chunk(0, c.ops.len())]
        } else {
            let n = c.ops.len();
            let scan = &scan_chunk;
            std::thread::scope(|scope| {
                let handles: Vec<_> = (0..threads)
                    .map(|t| {
                        let lo = t * n / threads;
                        let hi = (t + 1) * n / threads;
                        scope.spawn(move || scan(lo, hi))
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("a residency verify thread"))
                    .collect()
            })
        };
        let mut first_hit: BTreeMap<usize, usize> = BTreeMap::new();
        for hits in chunk_hits {
            for (t, k) in hits {
                first_hit.entry(t).or_insert(k);
            }
        }
        if let Some(t) = self
            .plan
            .resident()
            .chain(self.plan.dropped.iter().copied())
            .find(|t| first_hit.contains_key(t))
        {
            return Err(format!(
                "resident tensor {t} still moves through GDDR, at op {}",
                first_hit[&t]
            ));
        }
        Ok(())
    }

    /// Whether tensor `t` is resident.
    pub fn resident(&self, t: usize) -> bool {
        matches!(self.plan.place.get(t), Some(Place::Resident { .. }))
    }

    /// Whether tensor `t`'s writes are dropped ([`Plan::dropped`]).
    pub fn dropped(&self, t: usize) -> bool {
        self.plan.dropped.contains(&t)
    }

    /// Where tile `tile` of resident tensor `t` is on unit `u`, if `u` holds it.
    fn address(&self, t: usize, u: usize, tile: u32) -> Option<u64> {
        let Place::Resident { offset, .. } = self.plan.place[t] else {
            return None;
        };
        let pos = self.holds[t].get(&u)?.iter().position(|&x| x == tile)?;
        Some(self.region_base + offset + pos as u64 * self.graph.tensors[t].slot_bytes)
    }

    /// The units that hold tile `tile` of `t`, by the address they hold it at.
    fn holders(&self, t: usize, tile: u32) -> BTreeMap<u64, Vec<usize>> {
        let mut by: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        for &u in self.holds[t].keys() {
            if let Some(at) = self.address(t, u, tile) {
                by.entry(at).or_default().push(u);
            }
        }
        by
    }

    /// Unit `u`'s list `entries`, of op `k`, rewritten: see [`Applied`]. `index` names the
    /// capture's tensors so far.
    pub(crate) fn rewrite(
        &self,
        index: &Index,
        k: usize,
        u: usize,
        entries: &[[u32; 8]],
    ) -> Result<Vec<[u32; 8]>, String> {
        let mut out = Vec::with_capacity(entries.len());
        let mut i = 0;
        while i < entries.len() {
            let head = entries[i];
            let n = record::len(head[0]).max(1);
            let chunk = &entries[i..(i + n).min(entries.len())];
            i += n;
            if !(record::is_record(head[0]) || matches!(head[0], op::READ | op::WRITE)) {
                out.extend_from_slice(chunk);
                continue;
            }
            let mut moves = Vec::new();
            let mut other = false;
            let ok = if record::is_record(head[0]) {
                record::expand(chunk, |w| {
                    match w[0] {
                        op::READ | op::WRITE | op::READ_TRANSPOSED | op::READ_BROADCAST_COL => {
                            moves.push(w)
                        }
                        _ => other = true,
                    }
                    Ok(())
                })
                .is_ok()
            } else {
                moves.push(head);
                true
            };
            let located: Vec<Option<(usize, u32, u64)>> = moves
                .iter()
                .map(|w| {
                    index
                        .locate(w[1], w[3])
                        .filter(|&(t, ..)| self.resident(t) || self.dropped(t))
                })
                .collect();
            if located.iter().all(Option::is_none) {
                out.extend_from_slice(chunk);
                continue;
            }
            let whole = record::is_record(head[0]) && plain(Some(head), head) || plain(None, head);
            if !ok || other || !whole || located.iter().any(Option::is_none) {
                return Err(format!(
                    "op {k} on unit {u}: a move of a resident tensor in an entry {:#x} that is not \
                     wholly a plain move of resident tensors",
                    head[0]
                ));
            }
            for (w, at) in moves.iter().zip(located) {
                let (t, tile, byte) = at.expect("checked");
                let len = w[5];
                if self.dropped(t) {
                    if w[0] != op::WRITE {
                        return Err(format!(
                            "op {k} on unit {u} reads tensor {t}, whose writes are dropped"
                        ));
                    }
                    continue;
                }
                if w[0] == op::READ {
                    // A held tensor is read from the reader's holder; any other from its own copy.
                    let src = match self.plan.held.get(&t) {
                        Some(h) => *h.of.get(&u).ok_or_else(|| {
                            format!("op {k}: unit {u} reads held tensor {t} from no holder")
                        })?,
                        None => u,
                    };
                    let from = self
                        .address(t, src, tile)
                        .ok_or_else(|| format!("op {k}: unit {u} reads tile {tile} of tensor {t}, which the plan has unit {src} not hold"))?
                        + byte;
                    let (x, y) = self.coords[src];
                    let mut done = 0;
                    while done < len {
                        let n = (len - done).min(tt_isa::noc::niu::MAX_REQUEST_BYTES);
                        push_read(
                            &mut out,
                            [x as u32, y as u32, from as u32 + done, w[4] + done, n],
                        );
                        done += n;
                    }
                } else if let Some(h) = self.plan.held.get(&t) {
                    let before = out.len();
                    for &v in &h.holders {
                        let Some(at) = self.address(t, v, tile) else {
                            continue;
                        };
                        let (x, y) = self.coords[v];
                        let to = (at + byte) as u32;
                        out.push([op::WRITE_L1, x as u32, y as u32, to, w[4], len, 0, 0]);
                    }
                    if out.len() == before {
                        return Err(format!(
                            "op {k}: tile {tile} of held tensor {t} has no holder"
                        ));
                    }
                } else {
                    for (at, units) in self.holders(t, tile) {
                        let to = (at + byte) as u32;
                        let me = units.contains(&u).then_some(u);
                        if me.is_some() {
                            let (x, y) = self.coords[u];
                            out.push([op::WRITE_L1, x as u32, y as u32, to, w[4], len, 0, 0]);
                        }
                        let others: Vec<(u8, u8)> = units
                            .iter()
                            .filter(|&&v| v != u)
                            .map(|&v| self.coords[v])
                            .collect();
                        // A tile few units read goes to each by unicast: many producers'
                        // path-reserved multicasts serialize (2e), and a unicast to a neighbour
                        // costs no more than one to a rectangle of two.
                        let rects = if others.len() <= UNICAST_READERS {
                            others.iter().map(|&t| (t, t)).collect()
                        } else {
                            rectangles(&others)
                        };
                        for (s, e) in rects {
                            out.push(if s == e {
                                [op::WRITE_L1, s.0 as u32, s.1 as u32, to, w[4], len, 0, 0]
                            } else {
                                [
                                    op::WRITE_L1_MCAST,
                                    tt_isa::dm::mcast_corners(s, e),
                                    0,
                                    to,
                                    w[4],
                                    len,
                                    0,
                                    0,
                                ]
                            });
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}

/// Push `READ_L1` `[x, y, from, to, len]` onto `out`, or lengthen the `READ_L1` before it if this
/// one continues it: the same tile, the next bytes on both sides, within one request.
fn push_read(out: &mut Vec<[u32; 8]>, [x, y, from, to, len]: [u32; 5]) {
    if let Some(last) = out.last_mut() {
        if last[0] == op::READ_L1
            && (last[1], last[2]) == (x, y)
            && last[3] + last[5] == from
            && last[4] + last[5] == to
            && last[5] + len <= tt_isa::noc::niu::MAX_REQUEST_BYTES
        {
            last[5] += len;
            return;
        }
    }
    out.push([op::READ_L1, x, y, from, to, len, 0, 0]);
}

/// Rectangles covering exactly `tiles`: each row's runs of adjacent columns, runs of the same
/// columns on adjacent rows merged. Deterministic.
pub fn rectangles(tiles: &[(u8, u8)]) -> Vec<((u8, u8), (u8, u8))> {
    let mut rows: BTreeMap<u8, BTreeSet<u8>> = BTreeMap::new();
    for &(x, y) in tiles {
        rows.entry(y).or_default().insert(x);
    }
    let mut runs: Vec<(u8, u8, u8)> = Vec::new();
    for (&y, xs) in &rows {
        let mut it = xs.iter().copied();
        let Some(mut a) = it.next() else { continue };
        let mut b = a;
        for x in it {
            if x == b + 1 {
                b = x;
            } else {
                runs.push((a, b, y));
                a = x;
                b = x;
            }
        }
        runs.push((a, b, y));
    }
    runs.sort_by_key(|&(a, b, y)| (a, b, y));
    let mut out: Vec<((u8, u8), (u8, u8))> = Vec::new();
    for (a, b, y) in runs {
        match out.last_mut() {
            Some((s, e)) if s.0 == a && e.0 == b && e.1 + 1 == y => e.1 = y,
            _ => out.push(((a, y), (b, y))),
        }
    }
    out
}

/// How a row that many units read whole reaches them (`docs/guide/l1-residency.md`):
/// a product's packed `A`, RMSNorm's twin. Its producers each hold a few of its face rows; every
/// reader needs all of them. [`crate::session::Session::probe_row_delivery`] measures each.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowScheme {
    /// Through GDDR, as without residency: each producer writes its face rows into the twin, each
    /// reader reads the twin whole.
    Gddr,
    /// Phase 2's: each producer writes each face row into its own region if it reads the row, and
    /// multicasts it to every rectangle of the other readers (2e: ~250 us a multiply, the
    /// rectangles' multicasts serialized).
    Multicast,
    /// [`RowScheme::Multicast`], its multicasts marked as runs
    /// ([`tt_isa::dm::MCAST_RUN_ACKS`]): each one's acknowledgements waited for by the next.
    MulticastRunAcks,
    /// Each producer writes each face row to `h` holders among the readers ([`holders`]);
    /// each reader pulls the row whole from its holder, one `READ_L1` a request.
    Held(usize),
    /// Each producer writes each face row to one gatherer (the middle reader); an op of its
    /// own then multicasts the row whole from there, a request at a time, to every rectangle of the
    /// other readers, which read their own copy.
    Relay,
}

/// The rows of `g` a plan of `place` holds on `h` readers of each group that reads them alike
/// ([`Rows::Held`]): a row every reader reads whole (one group), and [`Tensor::grouped_rows`].
fn held_rows(g: &Graph, place: &[Place], h: usize) -> BTreeMap<usize, Held> {
    let held = |(t, p): (usize, &Place)| {
        let tensor = &g.tensors[t];
        let resident = matches!(p, Place::Resident { .. });
        if !(resident && (tensor.replicated() || tensor.grouped_rows())) {
            return None;
        }
        let (mut all, mut of) = (Vec::new(), BTreeMap::new());
        for readers in tensor.reader_groups().values() {
            let (holders, theirs) = holders(readers, h);
            all.extend(holders);
            of.extend(theirs);
        }
        all.sort_unstable();
        Some((t, Held { holders: all, of }))
    };
    place.iter().enumerate().filter_map(held).collect()
}

/// The holders of a row read whole by `readers` (ascending unit indices) when `h` of them hold it
/// ([`RowScheme::Held`]): the readers split into `h` contiguous runs ([`crate::tensor::runs`]),
/// each held by its middle reader. Returns the holders, ascending, and each reader's holder. Pure
/// in `readers`, so every repeat of a layer, whose readers are the same units, picks the same.
pub fn holders(readers: &[usize], h: usize) -> (Vec<usize>, BTreeMap<usize, usize>) {
    let h = h.clamp(1, readers.len().max(1));
    let mut held = Vec::with_capacity(h);
    let mut of = BTreeMap::new();
    for run in crate::tensor::runs(readers.len(), h, usize::MAX) {
        let holder = readers[run.start + run.len() / 2];
        held.push(holder);
        for &r in &readers[run] {
            of.insert(r, holder);
        }
    }
    (held, of)
}

/// A tensor's ops: who makes it and who reads it, how.
fn describe(g: &Graph, t: usize) -> String {
    let tensor = &g.tensors[t];
    let name = |k: usize| format!("{}/{}", g.ops[k].label, g.ops[k].what);
    let mut s = String::new();
    for u in &tensor.uses {
        let role = match (u.reads(), u.writes()) {
            (true, true) => "rw",
            (true, false) => "r",
            (false, true) => "w",
            (false, false) => "-",
        };
        let units = u.reads.len().max(u.writes.len());
        let layout = if u.reads() {
            format!(" {:?}", u.layout())
        } else {
            String::new()
        };
        let _ = write!(s, "{role} {}[{units}u{layout}] ", name(u.op));
    }
    let (a, b) = tensor.lifetime().unwrap_or((0, 0));
    let _ = write!(s, "lives {} ops", b - a + 1);
    s
}

/// Bytes a class's address holds: its largest member.
#[cfg(test)]
fn class_bytes(g: &Graph, members: &[usize]) -> u64 {
    members
        .iter()
        .map(|&t| g.tensors[t].bytes_a_unit())
        .max()
        .unwrap_or(0)
}

/// The bytes of the classes live at each op, under range additions: a segment tree's maximum.
struct LiveBytes {
    n: usize,
    max: Vec<i64>,
    add: Vec<i64>,
}

impl LiveBytes {
    fn new(ops: usize) -> Self {
        let n = ops.max(1).next_power_of_two();
        LiveBytes {
            n,
            max: vec![0; 2 * n],
            add: vec![0; 2 * n],
        }
    }

    /// Add `v` at every op of `a..=b`.
    fn add(&mut self, a: usize, b: usize, v: i64) {
        self.add_at(1, 0, self.n - 1, a, b, v);
    }

    fn add_at(&mut self, node: usize, lo: usize, hi: usize, a: usize, b: usize, v: i64) {
        if b < lo || hi < a {
            return;
        }
        if a <= lo && hi <= b {
            self.max[node] += v;
            self.add[node] += v;
            return;
        }
        let mid = (lo + hi) / 2;
        self.add_at(2 * node, lo, mid, a, b, v);
        self.add_at(2 * node + 1, mid + 1, hi, a, b, v);
        self.max[node] = self.add[node] + self.max[2 * node].max(self.max[2 * node + 1]);
    }

    /// The most at any op.
    fn max(&self) -> i64 {
        self.max[1]
    }
}

/// Ops a bucket of [`first_fit`]'s holds: a placed class is found by the buckets its lifetimes
/// touch.
const BUCKET_OPS: usize = 64;

/// First fit of the classes `kept` over their lifetimes `lives` (ops `0..ops`), earliest first (then
/// largest, then first): each class's offset (indexed as `lives`), and the region's bytes. A class
/// goes at the lowest of `0` and the conflicting classes' aligned ends where it meets none of the
/// classes placed before it whose lifetimes it meets. Those are found by buckets of ops, and the
/// lowest free place by the conflicts sorted by their starts: the same places as a scan of every
/// placed class against every candidate.
fn first_fit(
    lives: &[Vec<(usize, usize)>],
    bytes: &[u64],
    kept: &[usize],
    ops: usize,
) -> (Vec<u64>, u64) {
    let mut order: Vec<usize> = kept.to_vec();
    order.sort_by_key(|&c| {
        let start = lives[c].iter().map(|l| l.0).min().unwrap_or(0);
        (start, std::cmp::Reverse(bytes[c]), c)
    });
    let meet = |a: &[(usize, usize)], b: &[(usize, usize)]| {
        a.iter()
            .any(|&(sa, ea)| b.iter().any(|&(sb, eb)| sa <= eb && sb <= ea))
    };
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); ops / BUCKET_OPS + 1];
    let bucket = |op: usize| (op / BUCKET_OPS).min(ops / BUCKET_OPS);
    let mut offsets = vec![0u64; lives.len()];
    let mut seen = vec![usize::MAX; lives.len()];
    let mut region = 0;
    let mut conflicts: Vec<(u64, u64)> = Vec::new();
    for c in order {
        conflicts.clear();
        for &(s, e) in &lives[c] {
            for placed in &buckets[bucket(s)..=bucket(e)] {
                for &d in placed {
                    if seen[d] != c {
                        seen[d] = c;
                        if meet(&lives[c], &lives[d]) {
                            conflicts.push((offsets[d], offsets[d] + bytes[d]));
                        }
                    }
                }
            }
        }
        let at = lowest_free(&mut conflicts, bytes[c]);
        offsets[c] = at;
        region = region.max(at + bytes[c]);
        for &(s, e) in &lives[c] {
            for placed in &mut buckets[bucket(s)..=bucket(e)] {
                if placed.last() != Some(&c) {
                    placed.push(c);
                }
            }
        }
    }
    (offsets, region)
}

/// Ops within which two classes' lifetimes are near
/// (`docs/guide/l1-residency.md`): a class whose bytes another one's last read left fewer
/// than this many ops before is written by an op that waits for that read on every unit that made
/// it (a write-after-read barrier the GDDR round trip used to hide). 2 measured -0.1 ms ahead of 1.
const NEAR_OPS: usize = 2;

/// Whether lifetimes `a` and `b` come within `near` ops of each other (`0`: they overlap).
fn near(a: &[(usize, usize)], b: &[(usize, usize)], near: usize) -> bool {
    a.iter()
        .any(|&(sa, ea)| b.iter().any(|&(sb, eb)| sa <= eb + near && sb <= ea + near))
}

/// The repair after a fit that fits: the classes `kept`, earliest first (then first), each
/// sharing bytes with a class whose lifetimes come within `near` ops of its own, move to the lowest
/// place that shares bytes with none of the classes within `near` ops of it -- those it overlaps in
/// time among them -- where that place ends within `budget`. A class with no such place stays where
/// it is, as does every other class: so no class leaves the region, the region stays within
/// `budget`, and the fit's rule (no two classes live at once in the same bytes) still holds. The
/// classes near one are found by [`first_fit`]'s buckets of ops. Returns the region's bytes.
fn repair(
    lives: &[Vec<(usize, usize)>],
    bytes: &[u64],
    kept: &[usize],
    ops: usize,
    near_by: usize,
    offsets: &mut [u64],
    budget: u64,
) -> u64 {
    let mut order: Vec<usize> = kept.to_vec();
    order.sort_by_key(|&c| (lives[c].iter().map(|l| l.0).min().unwrap_or(0), c));
    let last = ops / BUCKET_OPS;
    let bucket = |op: usize| (op / BUCKET_OPS).min(last);
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); last + 1];
    for &c in &order {
        for &(s, e) in &lives[c] {
            for placed in &mut buckets[bucket(s)..=bucket(e)] {
                if placed.last() != Some(&c) {
                    placed.push(c);
                }
            }
        }
    }
    let mut seen = vec![usize::MAX; lives.len()];
    let mut conflicts: Vec<(u64, u64)> = Vec::new();
    for &c in &order {
        conflicts.clear();
        let here = (offsets[c], offsets[c] + bytes[c]);
        let mut shares = false;
        for &(s, e) in &lives[c] {
            for placed in &buckets[bucket(s.saturating_sub(near_by))..=bucket(e + near_by)] {
                for &d in placed {
                    if d != c && seen[d] != c {
                        seen[d] = c;
                        if near(&lives[c], &lives[d], near_by) {
                            let range = (offsets[d], offsets[d] + bytes[d]);
                            shares |= here.0 < range.1 && range.0 < here.1;
                            conflicts.push(range);
                        }
                    }
                }
            }
        }
        if !shares {
            continue;
        }
        let at = lowest_free(&mut conflicts, bytes[c]);
        if at + bytes[c] <= budget {
            offsets[c] = at;
        }
    }
    kept.iter()
        .map(|&c| offsets[c] + bytes[c])
        .max()
        .unwrap_or(0)
}

/// The lowest of `0` and the `conflicts`' aligned ends where `bytes` meet none of them: none of
/// those starting below its end reaches past its start (their ends' running maximum).
fn lowest_free(conflicts: &mut [(u64, u64)], bytes: u64) -> u64 {
    conflicts.sort_unstable();
    let mut reach = Vec::with_capacity(conflicts.len());
    let mut most = 0;
    for &(_, e) in conflicts.iter() {
        most = most.max(e);
        reach.push(most);
    }
    let mut candidates: Vec<u64> = std::iter::once(0)
        .chain(
            conflicts
                .iter()
                .map(|&(_, end)| end.div_ceil(ALIGN) * ALIGN),
        )
        .collect();
    candidates.sort_unstable();
    candidates
        .into_iter()
        .find(|&at| {
            let below = conflicts.partition_point(|&(s, _)| s < at + bytes);
            below == 0 || reach[below - 1] <= at
        })
        .expect("past every conflict fits")
}

/// The planner in its first, slow form (one class left out a fit, each
/// fit quadratic in the classes): the reference the new one is held to, plan for plan.
#[cfg(test)]
impl Plan {
    pub(crate) fn make_rows_reference(
        g: &Graph,
        budget: u64,
        rows: Rows,
        capable: impl Fn(&Op, &Use) -> bool,
    ) -> Plan {
        let period = period(&g.ops.iter().map(|o| &o.signature).collect::<Vec<_>>());
        let make =
            |period, leave| Self::make_inner_reference(g, budget, rows, &capable, period, leave);
        let pinned = make(period, LeaveOut::Longest);
        let room = |p: &Plan| p.place.contains(&Place::Gddr(Reason::Room));
        // Pinning costs tensors where a repeat's two live at once, one stays in GDDR, or a class
        // takes its room in every repeat while the tensors themselves would share it (a layer's
        // products' outputs beside its residual stream, Phase 3).
        let costs = period.is_some()
            && pinned.place.iter().any(|p| {
                matches!(
                    p,
                    Place::Gddr(Reason::OutlivesPeriod | Reason::RepeatInGddr | Reason::Room)
                )
            });
        // The candidates, the first kept on a tie: pinned, then not, each leaving out first what
        // holds the most region longest, then what spares the least a byte (Phase 4: a mask or a
        // table every layer reads lives the whole step and spares the most).
        let mut candidates = vec![(pinned, true)];
        if costs {
            candidates.push((make(None, LeaveOut::Longest), false));
        }
        if room(&candidates[0].0) {
            candidates.push((make(period, LeaveOut::LeastSpared), true));
        }
        if period.is_some() && candidates.iter().any(|(p, pinned)| !pinned && room(p)) {
            candidates.push((make(None, LeaveOut::LeastSpared), false));
        }
        let spared = |p: &Plan| p.gddr_avoided(g).iter().sum::<u64>();
        let mut best = 0;
        for (i, (p, _)) in candidates.iter().enumerate() {
            if spared(p) > spared(&candidates[best].0) {
                best = i;
            }
        }
        let (plan, is_pinned) = candidates.swap_remove(best);
        if is_pinned {
            plan
        } else {
            Plan { period, ..plan }.unpinned()
        }
    }

    fn make_inner_reference(
        g: &Graph,
        budget: u64,
        rows: Rows,
        capable: &impl Fn(&Op, &Use) -> bool,
        period: Option<Period>,
        leave: LeaveOut,
    ) -> Plan {
        let (neediest, _) = neediest(g);
        // Each tensor on its own first.
        let mut reason: Vec<Option<Reason>> = g
            .tensors
            .iter()
            .map(|t| {
                if t.agent {
                    Some(Reason::Agent)
                } else if !t.internal {
                    Some(Reason::Output)
                } else if !t.uses.iter().any(Use::reads) {
                    Some(Reason::NeverRead)
                } else if !t.uses[0].writes() {
                    Some(Reason::ReadFirst)
                } else if t.uses.iter().any(|u| u.reads() && u.writes()) {
                    Some(Reason::ReadAndWritten)
                } else if t.uses.iter().any(|u| !capable(&g.ops[u.op], u))
                    || t.replicated()
                        && match rows {
                            Rows::Gddr => true,
                            Rows::Multicast => false,
                            Rows::Held(_) => !t.read_alike(),
                        }
                {
                    Some(Reason::NoPath)
                } else {
                    None
                }
            })
            .collect();
        let dropped: BTreeSet<usize> = (0..g.tensors.len())
            .filter(|&t| {
                reason[t] == Some(Reason::NeverRead) && g.tensors[t].uses.iter().all(|u| u.plain)
            })
            .collect();
        // Tensors at one place of two layers share an address: the `j`th tensor op `k` touches,
        // and the `j`th the op a period later does.
        let n = g.tensors.len();
        let mut parent: Vec<usize> = (0..n).collect();
        if let Some(per) = period {
            for k in per.span() {
                let next = k + per.p;
                if !per.span().contains(&next) {
                    continue;
                }
                for (&a, &b) in g.ops[k].tensors.iter().zip(&g.ops[next].tensors) {
                    let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
                    if ra != rb {
                        parent[ra.max(rb)] = ra.min(rb);
                    }
                }
            }
        }
        let mut classes: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for t in 0..n {
            let r = root(&mut parent, t);
            classes.entry(r).or_default().push(t);
        }
        let mut classes: Vec<Vec<usize>> = classes.into_values().collect();
        for members in &classes {
            if members.len() > 1 && members.iter().any(|&t| reason[t].is_some()) {
                for &t in members {
                    reason[t].get_or_insert(Reason::RepeatInGddr);
                }
            }
        }
        // A class's members must live one after another.
        for members in &classes {
            let mut spans: Vec<(usize, usize)> = members
                .iter()
                .filter(|&&t| reason[t].is_none())
                .filter_map(|&t| g.tensors[t].lifetime())
                .collect();
            spans.sort_unstable();
            if spans.windows(2).any(|w| w[1].0 <= w[0].1) {
                for &t in members {
                    reason[t].get_or_insert(Reason::OutlivesPeriod);
                }
            }
        }
        classes.retain(|m| reason[m[0]].is_none());
        // Place, and drop the costliest class until the rest fit.
        loop {
            let (mut offsets, mut region) = assign_reference(g, &classes);
            if region <= budget || classes.is_empty() {
                region = repair_reference(g, &classes, NEAR_OPS, &mut offsets, budget);
                let mut place: Vec<Place> = reason
                    .iter()
                    .map(|r| Place::Gddr(r.unwrap_or(Reason::Room)))
                    .collect();
                for (c, members) in classes.iter().enumerate() {
                    let bytes = class_bytes(g, members);
                    for &t in members {
                        place[t] = Place::Resident {
                            class: c,
                            offset: offsets[c],
                            bytes,
                        };
                    }
                }
                let held = match rows {
                    Rows::Held(h) => held_rows(g, &place, h),
                    _ => BTreeMap::new(),
                };
                return Plan {
                    place,
                    region,
                    budget,
                    neediest,
                    period,
                    pinned: true,
                    held,
                    dropped,
                };
            }
            let worst = match leave {
                LeaveOut::Longest => {
                    let cost = |m: &Vec<usize>| -> u64 {
                        let life: usize = m
                            .iter()
                            .filter_map(|&t| g.tensors[t].lifetime())
                            .map(|(a, b)| b - a + 1)
                            .sum();
                        class_bytes(g, m) * life as u64
                    };
                    let (worst, _) = classes
                        .iter()
                        .enumerate()
                        .max_by_key(|&(i, m)| (cost(m), i))
                        .expect("not empty");
                    worst
                }
                LeaveOut::LeastSpared => {
                    // `spared / bytes`, compared across: `spared_a * bytes_b` against the other.
                    let of = |m: &Vec<usize>| -> (u128, u128) {
                        let spared: u64 = m
                            .iter()
                            .map(|&t| g.tensors[t].gddr_bytes().iter().sum::<u64>())
                            .sum();
                        (spared as u128, class_bytes(g, m).max(1) as u128)
                    };
                    let (worst, _) = classes
                        .iter()
                        .enumerate()
                        .map(|(i, m)| (i, of(m)))
                        .min_by(|(i, (sa, ba)), (j, (sb, bb))| {
                            (sa * bb).cmp(&(sb * ba)).then(j.cmp(i))
                        })
                        .expect("not empty");
                    worst
                }
            };
            for &t in &classes[worst] {
                reason[t] = Some(Reason::Room);
            }
            classes.remove(worst);
        }
    }
}

/// The reference planner, certified fast enough for the largest recorded captures: its selection
/// and its first fit as they are, a class's bytes read once, and a fit skipped only where the bytes
/// live at one op already exceed the budget (a fit puts classes live at one op in disjoint ranges, so
/// its region is at least their sum; every fit it does make is checked against that bound). The new
/// planner is held to it where the reference itself takes hours (`docs/guide/l1-residency.md`).
#[cfg(test)]
impl Plan {
    pub(crate) fn make_rows_certified(
        g: &Graph,
        budget: u64,
        rows: Rows,
        capable: impl Fn(&Op, &Use) -> bool,
    ) -> Plan {
        let period = period(&g.ops.iter().map(|o| &o.signature).collect::<Vec<_>>());
        let make =
            |period, leave| Self::make_inner_certified(g, budget, rows, &capable, period, leave);
        let pinned = make(period, LeaveOut::Longest);
        let room = |p: &Plan| p.place.contains(&Place::Gddr(Reason::Room));
        // Pinning costs tensors where a repeat's two live at once, one stays in GDDR, or a class
        // takes its room in every repeat while the tensors themselves would share it (a layer's
        // products' outputs beside its residual stream, Phase 3).
        let costs = period.is_some()
            && pinned.place.iter().any(|p| {
                matches!(
                    p,
                    Place::Gddr(Reason::OutlivesPeriod | Reason::RepeatInGddr | Reason::Room)
                )
            });
        // The candidates, the first kept on a tie: pinned, then not, each leaving out first what
        // holds the most region longest, then what spares the least a byte (Phase 4: a mask or a
        // table every layer reads lives the whole step and spares the most).
        let mut candidates = vec![(pinned, true)];
        if costs {
            candidates.push((make(None, LeaveOut::Longest), false));
        }
        if room(&candidates[0].0) {
            candidates.push((make(period, LeaveOut::LeastSpared), true));
        }
        if period.is_some() && candidates.iter().any(|(p, pinned)| !pinned && room(p)) {
            candidates.push((make(None, LeaveOut::LeastSpared), false));
        }
        let spared = |p: &Plan| p.gddr_avoided(g).iter().sum::<u64>();
        let mut best = 0;
        for (i, (p, _)) in candidates.iter().enumerate() {
            if spared(p) > spared(&candidates[best].0) {
                best = i;
            }
        }
        let (plan, is_pinned) = candidates.swap_remove(best);
        if is_pinned {
            plan
        } else {
            Plan { period, ..plan }.unpinned()
        }
    }

    fn make_inner_certified(
        g: &Graph,
        budget: u64,
        rows: Rows,
        capable: &impl Fn(&Op, &Use) -> bool,
        period: Option<Period>,
        leave: LeaveOut,
    ) -> Plan {
        let (neediest, _) = neediest(g);
        // Each tensor on its own first.
        let mut reason: Vec<Option<Reason>> = g
            .tensors
            .iter()
            .map(|t| {
                if t.agent {
                    Some(Reason::Agent)
                } else if !t.internal {
                    Some(Reason::Output)
                } else if !t.uses.iter().any(Use::reads) {
                    Some(Reason::NeverRead)
                } else if !t.uses[0].writes() {
                    Some(Reason::ReadFirst)
                } else if t.uses.iter().any(|u| u.reads() && u.writes()) {
                    Some(Reason::ReadAndWritten)
                } else if t.uses.iter().any(|u| !capable(&g.ops[u.op], u))
                    || t.replicated()
                        && match rows {
                            Rows::Gddr => true,
                            Rows::Multicast => false,
                            Rows::Held(_) => !t.read_alike(),
                        }
                {
                    Some(Reason::NoPath)
                } else {
                    None
                }
            })
            .collect();
        let dropped: BTreeSet<usize> = (0..g.tensors.len())
            .filter(|&t| {
                reason[t] == Some(Reason::NeverRead) && g.tensors[t].uses.iter().all(|u| u.plain)
            })
            .collect();
        // Tensors at one place of two layers share an address: the `j`th tensor op `k` touches,
        // and the `j`th the op a period later does.
        let n = g.tensors.len();
        let mut parent: Vec<usize> = (0..n).collect();
        if let Some(per) = period {
            for k in per.span() {
                let next = k + per.p;
                if !per.span().contains(&next) {
                    continue;
                }
                for (&a, &b) in g.ops[k].tensors.iter().zip(&g.ops[next].tensors) {
                    let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
                    if ra != rb {
                        parent[ra.max(rb)] = ra.min(rb);
                    }
                }
            }
        }
        let mut classes: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for t in 0..n {
            let r = root(&mut parent, t);
            classes.entry(r).or_default().push(t);
        }
        let mut classes: Vec<Vec<usize>> = classes.into_values().collect();
        for members in &classes {
            if members.len() > 1 && members.iter().any(|&t| reason[t].is_some()) {
                for &t in members {
                    reason[t].get_or_insert(Reason::RepeatInGddr);
                }
            }
        }
        // A class's members must live one after another.
        for members in &classes {
            let mut spans: Vec<(usize, usize)> = members
                .iter()
                .filter(|&&t| reason[t].is_none())
                .filter_map(|&t| g.tensors[t].lifetime())
                .collect();
            spans.sort_unstable();
            if spans.windows(2).any(|w| w[1].0 <= w[0].1) {
                for &t in members {
                    reason[t].get_or_insert(Reason::OutlivesPeriod);
                }
            }
        }
        classes.retain(|m| reason[m[0]].is_none());
        // Certified: what the reference computes, with a class's bytes and spared bytes read once
        // (pure functions of the class), and a fit skipped only where the live-bytes bound proves its
        // region over the budget -- checked against every fit made.
        let unit: Vec<u64> = g.tensors.iter().map(Tensor::bytes_a_unit).collect();
        let gd: Vec<u64> = g
            .tensors
            .iter()
            .map(|t| t.gddr_bytes().iter().sum())
            .collect();
        let cb = |m: &Vec<usize>| m.iter().map(|&t| unit[t]).max().unwrap_or(0);
        let mut live = vec![0u64; g.ops.len().max(1)];
        let lives = |m: &Vec<usize>| -> Vec<(usize, usize)> {
            m.iter().filter_map(|&t| g.tensors[t].lifetime()).collect()
        };
        for m in &classes {
            for (a, b) in lives(m) {
                for o in &mut live[a..=b] {
                    *o += cb(m);
                }
            }
        }
        // Place, and drop the costliest class until the rest fit.
        loop {
            let bound = live.iter().copied().max().unwrap_or(0);
            let (mut offsets, mut region) = if classes.is_empty() || bound <= budget {
                let fit = assign_reference(g, &classes);
                assert!(fit.1 >= bound, "a fit of {} under its bound {bound}", fit.1);
                fit
            } else {
                (Vec::new(), u64::MAX)
            };
            if region <= budget || classes.is_empty() {
                region = repair_reference(g, &classes, NEAR_OPS, &mut offsets, budget);
                assert!(region <= budget, "a repair to {region} past {budget}");
                let mut place: Vec<Place> = reason
                    .iter()
                    .map(|r| Place::Gddr(r.unwrap_or(Reason::Room)))
                    .collect();
                for (c, members) in classes.iter().enumerate() {
                    let bytes = class_bytes(g, members);
                    for &t in members {
                        place[t] = Place::Resident {
                            class: c,
                            offset: offsets[c],
                            bytes,
                        };
                    }
                }
                let held = match rows {
                    Rows::Held(h) => held_rows(g, &place, h),
                    _ => BTreeMap::new(),
                };
                return Plan {
                    place,
                    region,
                    budget,
                    neediest,
                    period,
                    pinned: true,
                    held,
                    dropped,
                };
            }
            let worst = match leave {
                LeaveOut::Longest => {
                    let cost = |m: &Vec<usize>| -> u64 {
                        let life: usize = m
                            .iter()
                            .filter_map(|&t| g.tensors[t].lifetime())
                            .map(|(a, b)| b - a + 1)
                            .sum();
                        cb(m) * life as u64
                    };
                    let (worst, _) = classes
                        .iter()
                        .enumerate()
                        .max_by_key(|&(i, m)| (cost(m), i))
                        .expect("not empty");
                    worst
                }
                LeaveOut::LeastSpared => {
                    // `spared / bytes`, compared across: `spared_a * bytes_b` against the other.
                    let of = |m: &Vec<usize>| -> (u128, u128) {
                        let spared: u64 = m.iter().map(|&t| gd[t]).sum();
                        (spared as u128, cb(m).max(1) as u128)
                    };
                    let (worst, _) = classes
                        .iter()
                        .enumerate()
                        .map(|(i, m)| (i, of(m)))
                        .min_by(|(i, (sa, ba)), (j, (sb, bb))| {
                            (sa * bb).cmp(&(sb * ba)).then(j.cmp(i))
                        })
                        .expect("not empty");
                    worst
                }
            };
            for (a, b) in lives(&classes[worst]) {
                for o in &mut live[a..=b] {
                    *o -= cb(&classes[worst]);
                }
            }
            for &t in &classes[worst] {
                reason[t] = Some(Reason::Room);
            }
            classes.remove(worst);
        }
    }
}

#[cfg(test)]
/// First fit of `classes` over their members' lifetimes, earliest first: each class's offset, and
/// the region's bytes.
fn assign_reference(g: &Graph, classes: &[Vec<usize>]) -> (Vec<u64>, u64) {
    let lives: Vec<Vec<(usize, usize)>> = classes
        .iter()
        .map(|m| m.iter().filter_map(|&t| g.tensors[t].lifetime()).collect())
        .collect();
    let bytes: Vec<u64> = classes.iter().map(|m| class_bytes(g, m)).collect();
    let mut order: Vec<usize> = (0..classes.len()).collect();
    order.sort_by_key(|&c| {
        let start = lives[c].iter().map(|l| l.0).min().unwrap_or(0);
        (start, std::cmp::Reverse(bytes[c]), c)
    });
    let meet = |a: &[(usize, usize)], b: &[(usize, usize)]| {
        a.iter()
            .any(|&(sa, ea)| b.iter().any(|&(sb, eb)| sa <= eb && sb <= ea))
    };
    let mut offsets = vec![0u64; classes.len()];
    let mut placed: Vec<usize> = Vec::new();
    let mut region = 0;
    for c in order {
        let conflicts: Vec<(u64, u64)> = placed
            .iter()
            .filter(|&&d| meet(&lives[c], &lives[d]))
            .map(|&d| (offsets[d], offsets[d] + bytes[d]))
            .collect();
        let mut candidates: Vec<u64> = std::iter::once(0)
            .chain(
                conflicts
                    .iter()
                    .map(|&(_, end)| end.div_ceil(ALIGN) * ALIGN),
            )
            .collect();
        candidates.sort_unstable();
        let at = candidates
            .into_iter()
            .find(|&at| {
                conflicts
                    .iter()
                    .all(|&(s, e)| at + bytes[c] <= s || at >= e)
            })
            .expect("past every conflict fits");
        offsets[c] = at;
        region = region.max(at + bytes[c]);
        placed.push(c);
    }
    (offsets, region)
}

/// [`repair`] as its rule reads: every class against every other, every candidate against every
/// conflict.
#[cfg(test)]
fn repair_reference(
    g: &Graph,
    classes: &[Vec<usize>],
    near_by: usize,
    offsets: &mut [u64],
    budget: u64,
) -> u64 {
    let lives: Vec<Vec<(usize, usize)>> = classes
        .iter()
        .map(|m| m.iter().filter_map(|&t| g.tensors[t].lifetime()).collect())
        .collect();
    let bytes: Vec<u64> = classes.iter().map(|m| class_bytes(g, m)).collect();
    let mut order: Vec<usize> = (0..classes.len()).collect();
    order.sort_by_key(|&c| (lives[c].iter().map(|l| l.0).min().unwrap_or(0), c));
    let disjoint = |a: (u64, u64), b: (u64, u64)| a.1 <= b.0 || b.1 <= a.0;
    for c in order {
        let conflicts: Vec<(u64, u64)> = (0..classes.len())
            .filter(|&d| d != c && near(&lives[c], &lives[d], near_by))
            .map(|d| (offsets[d], offsets[d] + bytes[d]))
            .collect();
        let here = (offsets[c], offsets[c] + bytes[c]);
        if conflicts.iter().all(|&r| disjoint(here, r)) {
            continue;
        }
        let mut candidates: Vec<u64> = std::iter::once(0)
            .chain(conflicts.iter().map(|&(_, e)| e.div_ceil(ALIGN) * ALIGN))
            .collect();
        candidates.sort_unstable();
        let at = candidates
            .into_iter()
            .find(|&at| conflicts.iter().all(|&r| disjoint((at, at + bytes[c]), r)))
            .expect("past every conflict fits");
        if at + bytes[c] <= budget {
            offsets[c] = at;
        }
    }
    (0..classes.len())
        .map(|c| offsets[c] + bytes[c])
        .max()
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The recorded graphs in `TT_RESIDENCY_GRAPHS` (a directory of [`Graph::write_text`] files:
    /// `TT_PROBE_RESIDENCY_GRAPHS` writes them), each planned as the session plans it, timed; and
    /// what the plan is. Host only; `cargo test -p tt-kernels --release --lib bench_recorded --
    /// --ignored --nocapture` (`docs/guide/l1-residency.md`).
    #[test]
    #[ignore = "a bench over recorded graphs: TT_RESIDENCY_GRAPHS=<dir>"]
    fn bench_recorded_graphs() {
        let Some(dir) = std::env::var_os("TT_RESIDENCY_GRAPHS") else {
            return;
        };
        let mut paths: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|x| x == "graph"))
            .collect();
        paths.sort();
        for path in paths {
            let f = std::io::BufReader::new(std::fs::File::open(&path).unwrap());
            let (g, budget, rows) = Graph::read_text(f).unwrap();
            // What a region of another size would plan (`TT_RESIDENCY_BUDGET=<bytes>`): the graph's
            // ops as recorded, so its layouts as they were at the recorded budget.
            let budget = std::env::var("TT_RESIDENCY_BUDGET")
                .ok()
                .map_or(budget, |b| b.parse().unwrap());
            let t0 = std::time::Instant::now();
            let plan = if std::env::var_os("TT_RESIDENCY_REFERENCE").is_some() {
                Plan::make_rows_reference(&g, budget, rows, |_, u| u.plain)
            } else {
                Plan::make_rows(&g, budget, rows, |_, u| u.plain)
            };
            let secs = t0.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            let checked = plan.check(&g);
            let check_secs = t1.elapsed().as_secs_f64();
            // The fit alone, before the put-back: what the references give.
            let fit = Plan::make_rows_timed(&g, budget, rows, |_, u| u.plain, false);
            if std::env::var_os("TT_RESIDENCY_CERTIFY").is_some() {
                let t2 = std::time::Instant::now();
                let old = Plan::make_rows_certified(&g, budget, rows, |_, u| u.plain);
                assert_same_plan(&fit, &old, &path.display().to_string());
                eprintln!(
                    "BENCH {}: the certified reference's plan ({:.1} s)",
                    path.display(),
                    t2.elapsed().as_secs_f64()
                );
            }
            if std::env::var_os("TT_RESIDENCY_COMPARE").is_some() {
                let old = Plan::make_rows_reference(&g, budget, rows, |_, u| u.plain);
                assert_same_plan(&fit, &old, &path.display().to_string());
                eprintln!("BENCH {}: the reference's plan", path.display());
            }
            // Each tensor's decision, its bytes a unit and the ops that use it (`TT_RESIDENCY_PLACES=1`).
            if std::env::var_os("TT_RESIDENCY_PLACES").is_some() {
                for (t, p) in plan.place.iter().enumerate() {
                    let x = &g.tensors[t];
                    let ops: Vec<String> = x.uses.iter().map(|u| u.op.to_string()).collect();
                    let what = match p {
                        Place::Resident { .. } if plan.held.contains_key(&t) => "Held".to_string(),
                        Place::Resident { .. } => "Resident".to_string(),
                        Place::Gddr(r) => format!("{r:?}"),
                    };
                    eprintln!(
                        "PLACE\t{t}\t{what}\t{}\t{:?}\t{}",
                        x.bytes_a_unit(),
                        x.gddr_bytes(),
                        ops.join(",")
                    );
                }
            }
            let resident = plan.resident().count();
            eprintln!(
                "BENCH {}: {} ops, {} tensors, budget {budget}: planned in {secs:.3} s; region {}, \
                 {resident} resident, {} dropped, gddr avoided {:?} (the fit alone {:?}), pinned {}, signature \
                 {:#x}, check {:?} in {check_secs:.3} s",
                path.file_name().unwrap().to_string_lossy(),
                g.ops.len(),
                g.tensors.len(),
                plan.region,
                plan.dropped.len(),
                plan.gddr_avoided(&g),
                fit.gddr_avoided(&g),
                plan.pinned,
                plan.signature(&g),
                checked
            );
        }
    }

    /// A move's kind: a gather's operand by where it lands, a run's by its flags, an index's rows.
    #[test]
    fn a_moves_kind_is_told_by_its_record() {
        use access::*;
        use tt_isa::dm::{op, record};
        let read = |to: u32| [op::READ, 0, 0, 0, to, 64, 0, 0];
        // `A` lands at 0x1000 and up, `B` at 0x8000 and up; and the other way round.
        let mut gather = [0u32; 8];
        gather[0] = record::GATHER;
        (gather[2], gather[3]) = (0x1000, 0x8000);
        assert_eq!(of(Some(gather), read(0x1040)), GATHER_A);
        assert_eq!(of(Some(gather), read(0x8040)), GATHER_B);
        (gather[2], gather[3]) = (0x8000, 0x1000);
        assert_eq!(of(Some(gather), read(0x8040)), GATHER_A);
        assert_eq!(of(Some(gather), read(0x1040)), GATHER_B);
        let mut run = [0u32; 8];
        run[0] = record::READ_RUN;
        for (flags, kind) in [
            (0, PLAIN),
            (1, BROADCAST),
            (2, BROADCAST),
            (8, TRANSPOSED),
            (4, COLUMN),
        ] {
            run[4] = flags;
            assert_eq!(of(Some(run), read(0)), kind, "flags {flags}");
        }
        let mut rows = [0u32; 8];
        rows[0] = record::SELECT_ROWS;
        assert_eq!(of(Some(rows), read(0)), ROWS);
        assert_eq!(of(None, read(0)), PLAIN);
        assert_eq!(
            of(None, [op::READ_TRANSPOSED, 0, 0, 0, 0, 64, 0, 0]),
            TRANSPOSED
        );
    }

    /// For the census: each tensor of `eligible` at the shallowest depth below `DATA`'s top where it
    /// fits under every op it lives across (`room`, bytes from the top) and beside what is placed,
    /// most GDDR bytes spared a byte of L1 an op first. Returns each placed tensor and its depth.
    fn place_under(g: &Graph, eligible: &[usize], room: &[u64]) -> Vec<(usize, u64, u64)> {
        let mut order: Vec<(f64, usize)> = eligible
            .iter()
            .filter_map(|&t| {
                let (a, z) = g.tensors[t].lifetime()?;
                let spared: u64 = g.tensors[t].gddr_bytes().iter().sum();
                let cost = g.tensors[t].bytes_a_unit().max(1) as f64 * (z - a + 1) as f64;
                Some((spared as f64 / cost, t))
            })
            .collect();
        order.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        // (first op, last op, depth, depth + bytes)
        let mut placed: Vec<(usize, usize, u64, u64)> = Vec::new();
        let mut out = Vec::new();
        for (_, t) in order {
            let (a, z) = g.tensors[t].lifetime().unwrap();
            let b = g.tensors[t].bytes_a_unit().div_ceil(ALIGN) * ALIGN;
            let cap = room[a..=z].iter().copied().min().unwrap_or(0) / ALIGN * ALIGN;
            if b == 0 || b > cap {
                continue;
            }
            let mut near: Vec<(u64, u64)> = placed
                .iter()
                .filter(|p| p.0 <= z && a <= p.1)
                .map(|p| (p.2, p.3))
                .collect();
            near.sort_unstable();
            let mut d = 0;
            for (s, e) in near {
                if d + b <= s {
                    break;
                }
                d = d.max(e);
            }
            if d + b <= cap {
                placed.push((a, z, d, d + b));
                out.push((t, d, b));
            }
        }
        out
    }

    /// The L1 dataflow plan's Phase 0 residency census (development only, host only;
    /// `TT_RESIDENCY_GRAPHS=<dir>`, graphs `TT_PROBE_RESIDENCY_GRAPHS` recorded): each graph of at least
    /// `TT_CENSUS_MIN_OPS` ops (100) planned at each budget x which moves may be redirected
    /// ([`access`]) x rows a unit holds (1, 1/4, 1/8 of the recorded slots: a smaller chunk, its
    /// layouts as recorded). The budgets: 96 KiB and 216 KiB above `DATA`, and each op's own room at
    /// `DATA`'s top (`DATA.end` less its `l1_top`; an op with no planned layout leaves all of
    /// `DATA`), as the plan made at the most room and at 216 KiB, each resident kept only where its
    /// place fits every op it lives across (nothing placed again: a lower bound). Printed:
    /// `CENSUS` a line a configuration (GDDR bytes avoided, why the rest stays, the bytes of the uses
    /// with no path by the first kind of move refused, fan-out), and `CENSUS-OP` the
    /// bytes each op avoids. `cargo test -p tt-kernels --release --lib census_recorded -- --ignored
    /// --nocapture`.
    #[test]
    #[ignore = "a census over recorded graphs: TT_RESIDENCY_GRAPHS=<dir>"]
    fn census_recorded_graphs() {
        use access::*;
        let Some(dir) = std::env::var_os("TT_RESIDENCY_GRAPHS") else {
            return;
        };
        let min_ops: usize = std::env::var("TT_CENSUS_MIN_OPS")
            .ok()
            .map_or(100, |v| v.parse().unwrap());
        let tiers: [(&str, u16); 4] = [
            ("plain", PLAIN),
            ("+gather A", PLAIN | GATHER_A),
            (
                "+A/B,broadcast,pad",
                PLAIN | GATHER_A | GATHER_B | BROADCAST | PAD,
            ),
            ("all internal", u16::MAX),
        ];
        let reasons = [
            Reason::Room,
            Reason::NoPath,
            Reason::Output,
            Reason::ReadFirst,
            Reason::ReadAndWritten,
            Reason::NeverRead,
            Reason::Agent,
            Reason::RepeatInGddr,
            Reason::OutlivesPeriod,
        ];
        let mut paths: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|x| x == "graph"))
            .collect();
        paths.sort();
        for path in paths {
            let f = std::io::BufReader::new(std::fs::File::open(&path).unwrap());
            let (g, recorded, rows) = Graph::read_text(f).unwrap();
            if g.ops.len() < min_ops {
                continue;
            }
            let name = path.file_name().unwrap().to_string_lossy().to_string();
            let own = g.tensors.iter().fold([0u64, 0], |[r, w], t| {
                let [a, b] = t.gddr_bytes();
                [r + a, w + b]
            });
            let outside = g.ops.iter().fold([0u64, 0], |[r, w], o| {
                [r + o.external[0], w + o.external[1]]
            });
            eprintln!(
                "CENSUS-GRAPH\t{name}\t{} ops\t{} tensors\trows {rows:?}\trecorded budget {recorded}\t\
                 own read {}\town written {}\toutside read {}\toutside written {}",
                g.ops.len(),
                g.tensors.len(),
                own[0],
                own[1],
                outside[0],
                outside[1]
            );
            let data = tt_isa::l1::DATA;
            let room: Vec<u64> = g
                .ops
                .iter()
                .map(|o| match o.l1_top {
                    0 => data.end - data.base,
                    top => data.end.saturating_sub(top),
                })
                .collect();
            let most = room.iter().copied().max().unwrap_or(0);
            // The same, where an op's layout only fills what it is given: an element-wise group is
            // sized from the arena (`tensor::sfpu_group`), so an SFPU op is taken to keep half of
            // `DATA` (a pipelined run's half); any other op its `l1_need`, the lowest arena end its
            // layouts stand at.
            let room_shrunk: Vec<u64> = g
                .ops
                .iter()
                .zip(&room)
                .map(|(o, &r)| {
                    if o.what.contains("sfpu") {
                        r.max((data.end - data.base) / 2)
                    } else if o.l1_need != 0 {
                        r.max(data.end.saturating_sub(o.l1_need))
                    } else {
                        r
                    }
                })
                .collect();
            for scale in [1u64, 4, 8] {
                let mut gs = g.clone();
                for t in &mut gs.tensors {
                    t.slot_bytes = t.slot_bytes.div_ceil(scale);
                }
                for (tier, allowed) in tiers {
                    let capable = |_: &Op, u: &Use| u.kinds & !allowed == 0;
                    let fixed = [("96K", 96u64 << 10), ("216K", 216 << 10)];
                    let mut plans: Vec<(String, Plan)> = fixed
                        .iter()
                        .map(|&(b, budget)| {
                            (b.to_string(), Plan::make_rows(&gs, budget, rows, capable))
                        })
                        .collect();
                    // A placer that places again: every tensor the plan could keep (resident or left out
                    // for room at a budget no op limits), under each op's own room (`place@op`) and,
                    // to check it against the plan, under one room for all (`place@216K`).
                    let open = Plan::make_rows(&gs, 64 << 20, rows, capable);
                    let eligible: Vec<usize> = (0..open.place.len())
                        .filter(|&t| {
                            matches!(
                                open.place[t],
                                Place::Resident { .. } | Place::Gddr(Reason::Room)
                            )
                        })
                        .collect();
                    for (b, under) in [
                        ("place@op", room.clone()),
                        ("place@op,shrunk", room_shrunk.clone()),
                        ("place@216K", vec![216u64 << 10; room.len()]),
                    ] {
                        let mut plan = open.clone();
                        for &t in &eligible {
                            plan.place[t] = Place::Gddr(Reason::Room);
                        }
                        let mut region = 0;
                        for (t, depth, bytes) in place_under(&gs, &eligible, &under) {
                            plan.place[t] = Place::Resident {
                                class: 0,
                                offset: depth,
                                bytes,
                            };
                            region = region.max(depth + bytes);
                        }
                        plan.held
                            .retain(|t, _| matches!(plan.place[*t], Place::Resident { .. }));
                        plan.region = region;
                        plans.push((b.to_string(), plan));
                    }
                    // Each op's room at `DATA`'s top: what of a plan fits under every op it lives across.
                    for (b, from) in [("dyn@most", most), ("dyn@216K", 216 << 10)] {
                        let mut plan = Plan::make_rows(&gs, from, rows, capable);
                        for t in 0..plan.place.len() {
                            if let Place::Resident { offset, bytes, .. } = plan.place[t] {
                                let (a, z) = gs.tensors[t].lifetime().unwrap();
                                if (a..=z).any(|k| offset + bytes > room[k]) {
                                    plan.place[t] = Place::Gddr(Reason::Room);
                                    plan.held.remove(&t);
                                }
                            }
                        }
                        plans.push((b.to_string(), plan));
                    }
                    for (budget, plan) in &plans {
                        let avoided = plan.gddr_avoided(&gs);
                        let mut why = vec![0u64; reasons.len()];
                        let mut refused = [0u64; NAMES.len()];
                        let (mut fan, mut fan_bytes) = (0, 0u64);
                        for (t, p) in plan.place.iter().enumerate() {
                            let x = &gs.tensors[t];
                            let [r, w] = x.gddr_bytes();
                            match p {
                                Place::Gddr(reason) => {
                                    let i = reasons.iter().position(|q| q == reason).unwrap();
                                    why[i] += r + w;
                                    if *reason == Reason::NoPath {
                                        for u in &x.uses {
                                            let no = u.kinds & !allowed;
                                            if no != 0 {
                                                refused[no.trailing_zeros() as usize] +=
                                                    u.bytes[0] + u.bytes[1];
                                            }
                                        }
                                    }
                                }
                                Place::Resident { .. } if x.fans() => {
                                    fan += 1;
                                    fan_bytes += r + w;
                                }
                                Place::Resident { .. } => {}
                            }
                        }
                        let why: Vec<String> = reasons
                            .iter()
                            .zip(&why)
                            .filter(|(_, &b)| b > 0)
                            .map(|(r, b)| format!("{r:?}={b}"))
                            .collect();
                        let refused: Vec<String> = NAMES
                            .iter()
                            .zip(refused)
                            .filter(|(_, b)| *b > 0)
                            .map(|(n, b)| format!("{n}={b}"))
                            .collect();
                        eprintln!(
                            "CENSUS\t{name}\t1/{scale}\t{tier}\t{budget}\tregion {}\tresident {}\t\
                             avoided read {}\tavoided written {}\tfan-out {fan} {fan_bytes}\t{}\tno path by kind {}",
                            plan.region,
                            plan.resident().count(),
                            avoided[0],
                            avoided[1],
                            why.join(","),
                            refused.join(",")
                        );
                        let mut by_op = vec![[0u64; 2]; gs.ops.len()];
                        for t in plan.resident() {
                            for u in &gs.tensors[t].uses {
                                by_op[u.op][0] += u.bytes[0];
                                by_op[u.op][1] += u.bytes[1];
                            }
                        }
                        for (k, [r, w]) in by_op.into_iter().enumerate() {
                            if r + w > 0 {
                                eprintln!(
                                    "CENSUS-OP\t{name}\t1/{scale}\t{tier}\t{budget}\t{k}\t{r}\t{w}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// Two plans are one: every field.
    fn assert_same_plan(new: &Plan, old: &Plan, what: &str) {
        assert_eq!(new.place, old.place, "{what}: places");
        assert_eq!(new.region, old.region, "{what}: region");
        assert_eq!(new.budget, old.budget, "{what}: budget");
        assert_eq!(new.neediest, old.neediest, "{what}: neediest");
        assert_eq!(new.period, old.period, "{what}: period");
        assert_eq!(new.pinned, old.pinned, "{what}: pinned");
        assert_eq!(new.held, old.held, "{what}: held");
        assert_eq!(new.dropped, old.dropped, "{what}: dropped");
    }

    /// A random captured graph: `layers` repeats of a body of `body` ops (some repeats varied, so
    /// a period is found or not), each op reading a few tensors made before it -- some long-lived
    /// (a block state), some read on many units alike (a row), some read and written by one op,
    /// some the capture's output -- and writing one new tensor of 1 to 8 tiles over 1 to 4 units.
    fn random_graph(seed: u64, layers: usize, body: usize) -> Graph {
        let mut s = seed | 1;
        let mut next = move |n: u64| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) % n.max(1)
        };
        // The body's shape, repeated: for op `j`, how far back each read reaches, and the shape
        // of what it writes.
        let template: Vec<(Vec<usize>, usize, usize, bool)> = (0..body)
            .map(|_| {
                let mut reads = Vec::new();
                for _ in 0..1 + next(3) {
                    let reach = if next(6) == 0 { 40 } else { 4 };
                    reads.push(1 + next(reach) as usize);
                }
                (
                    reads,
                    1 + next(8) as usize,
                    1 + next(4) as usize,
                    next(5) == 0,
                )
            })
            .collect();
        let mut tiles: Vec<usize> = vec![2];
        type Owned = (usize, usize, bool, Vec<u32>);
        let mut ops: Vec<(String, Vec<Owned>)> =
            vec![("head".into(), vec![(0, 0, true, vec![0, 1])])];
        for _ in 0..layers {
            let varied = next(4) == 0;
            for (j, (reads, n, units, alike)) in template.iter().enumerate() {
                let made = tiles.len();
                let mut acc = Vec::new();
                for &back in reads {
                    let back = if varied && next(3) == 0 {
                        1 + next(6) as usize
                    } else {
                        back
                    };
                    let t = made.saturating_sub(back);
                    let have = tiles[t] as u32;
                    for u in 0..*units {
                        let ts: Vec<u32> = if *alike {
                            (0..have).collect()
                        } else {
                            (0..have).filter(|x| *x as usize % units == u).collect()
                        };
                        if !ts.is_empty() {
                            acc.push((t, u, false, ts));
                        }
                    }
                }
                // Now and then an op writes what it reads.
                if next(25) == 0 {
                    let t = made - 1;
                    acc.push((t, 0, true, vec![0]));
                }
                tiles.push(*n);
                for u in 0..*units {
                    let ts: Vec<u32> = (0..*n as u32)
                        .filter(|x| *x as usize % units == u)
                        .collect();
                    if !ts.is_empty() {
                        acc.push((made, u, true, ts));
                    }
                }
                ops.push((format!("{}{}", j, if varied { "v" } else { "" }), acc));
            }
        }
        let last = tiles.len() - 1;
        ops.push(("tail".into(), vec![(last, 0, false, vec![0])]));
        let ops: Vec<(&str, Vec<Access>)> = ops
            .iter()
            .map(|(s, a)| {
                (
                    s.as_str(),
                    a.iter()
                        .map(|(t, u, w, ts)| (*t, *u, *w, ts.as_slice()))
                        .collect(),
                )
            })
            .collect();
        let ops: Vec<(&str, &[Access])> = ops.iter().map(|(s, a)| (*s, a.as_slice())).collect();
        let mut g = graph(&tiles, &ops);
        // Some tensors outlive the capture (its outputs), some go through a path the plan has not.
        for t in 0..g.tensors.len() {
            if next(30) == 0 {
                g.tensors[t].internal = false;
            }
            if next(40) == 0 {
                if let Some(u) = g.tensors[t].uses.last_mut() {
                    u.plain = false;
                }
            }
        }
        g
    }

    /// The scaled planner gives the reference's plan, field for field, over random graphs, every
    /// row delivery, and budgets from a slot to more than everything (the left-out classes' count
    /// from all to none).
    #[test]
    fn the_planner_is_its_reference_plan_for_plan() {
        let mut planned = 0;
        for seed in 0..120u64 {
            let (layers, body) = (2 + seed as usize % 5, 3 + seed as usize % 9);
            let g = random_graph(seed * 7919 + 3, layers, body);
            let all: u64 = g.tensors.iter().map(|t| t.bytes_a_unit()).sum();
            for budget in [0, SLOT, 3 * SLOT, all / 7, all / 3, all / 2, all + SLOT] {
                for rows in [Rows::Gddr, Rows::Multicast, Rows::Held(2)] {
                    let capable = |_: &Op, u: &Use| u.plain;
                    let new = Plan::make_rows_timed(&g, budget, rows, capable, false);
                    let old = Plan::make_rows_reference(&g, budget, rows, capable);
                    let what = format!("seed {seed}, {layers}x{body}, budget {budget}, {rows:?}");
                    assert_same_plan(&new, &old, &what);
                    let certified = Plan::make_rows_certified(&g, budget, rows, capable);
                    assert_same_plan(&certified, &old, &format!("{what}: certified"));
                    if new.check(&g).is_ok() {
                        planned += 1;
                    }
                }
            }
        }
        assert!(planned > 1000, "{planned} plans checked");
    }

    const SLOT: u64 = tt_isa::dm::TILE_SLOT;

    /// `(tensor, unit, writes, tiles)`.
    type Access<'a> = (usize, usize, bool, &'a [u32]);

    /// A graph from ops given as `(signature, [(tensor, unit, writes, tiles)])`, each tensor
    /// internal, of `tiles` tiles.
    fn graph(tiles: &[usize], ops: &[(&str, &[Access])]) -> Graph {
        let mut tensors: Vec<Tensor> = tiles
            .iter()
            .map(|&n| Tensor {
                tiles: n,
                slot_bytes: SLOT,
                internal: true,
                agent: false,
                uses: Vec::new(),
            })
            .collect();
        let mut out = Vec::new();
        for (k, (sig, accesses)) in ops.iter().enumerate() {
            let mut uses: BTreeMap<usize, Use> = BTreeMap::new();
            let mut order = Vec::new();
            for &(t, unit, write, ts) in accesses.iter() {
                if !uses.contains_key(&t) {
                    order.push(t);
                }
                let u = uses.entry(t).or_insert_with(|| Use {
                    op: k,
                    plain: true,
                    ..Use::default()
                });
                let side = if write { &mut u.writes } else { &mut u.reads };
                side.entry(unit).or_default().extend(ts.iter().copied());
                u.bytes[usize::from(write)] += ts.len() as u64 * SLOT;
            }
            for (t, u) in uses {
                tensors[t].uses.push(u);
            }
            out.push(Op {
                label: "",
                what: "op",
                signature: sig.to_string(),
                l1_top: tt_isa::l1::DATA.base + 4096,
                l1_need: tt_isa::l1::DATA.base + 4096,
                tensors: order,
                external: [0, 0],
            });
        }
        Graph {
            ops: out,
            tensors,
            unattributed: 0,
        }
    }

    /// `layers` layers of a pre-norm block: `n = norm(x)`, `y = f(n)`, `h = add(x, y)`,
    /// `m = g(h)`, `x' = add2(h, m)`. Layer `i`'s tensors are `5 i..5 i + 5` (`x`, `n`, `y`, `h`,
    /// `m`), its `x` the head's for `i = 0`; the last `x'` is `5 layers`, which the tail reads.
    fn residual(layers: usize) -> Graph {
        let tiles = vec![1; 5 * layers + 1];
        type Owned = (usize, usize, bool, Vec<u32>);
        let r = |t: usize| (t, 0, false, vec![0]);
        let w = |t: usize| (t, 0, true, vec![0]);
        let mut ops: Vec<(&str, Vec<Owned>)> = vec![("head", vec![w(0)])];
        for i in 0..layers {
            let [x, n, y, h, m, next] = std::array::from_fn(|k| 5 * i + k);
            ops.push(("norm", vec![r(x), w(n)]));
            ops.push(("f", vec![r(n), w(y)]));
            ops.push(("add", vec![r(x), r(y), w(h)]));
            ops.push(("g", vec![r(h), w(m)]));
            ops.push(("add2", vec![r(h), r(m), w(next)]));
        }
        ops.push(("tail", vec![r(5 * layers)]));
        let ops: Vec<(&str, Vec<Access>)> = ops
            .iter()
            .map(|(s, a)| {
                (
                    *s,
                    a.iter()
                        .map(|(t, u, w, ts)| (*t, *u, *w, ts.as_slice()))
                        .collect(),
                )
            })
            .collect();
        let ops: Vec<(&str, &[Access])> = ops.iter().map(|(s, a)| (*s, a.as_slice())).collect();
        graph(&tiles, &ops)
    }

    fn offset(p: &Plan, t: usize) -> u64 {
        match p.place[t] {
            Place::Resident { offset, .. } => offset,
            Place::Gddr(r) => panic!("tensor {t} in GDDR: {r:?}"),
        }
    }

    /// A tile slot, as the region aligns it.
    const ONE: u64 = SLOT.div_ceil(ALIGN) * ALIGN;

    #[test]
    fn the_period_of_repeated_layers_is_found() {
        let g = residual(4);
        let sigs: Vec<&String> = g.ops.iter().map(|o| &o.signature).collect();
        let p = period(&sigs).expect("four layers repeat");
        assert_eq!((p.p, p.start, p.repeats), (5, 1, 4));
        assert_eq!(period(&["a", "b", "c", "d"]), None);
    }

    /// The residual stream takes two slots, the same in every layer: the first add cannot write
    /// where it reads `x`, the second writes the next `x` where this one was, so the next layer
    /// finds its `x` where this one found its own -- the head's `x` included.
    #[test]
    fn the_residual_stream_alternates_two_slots_the_same_in_every_layer() {
        let g = residual(4);
        let p = Plan::make(&g, tt_isa::l1::DATA.end, |_, _| true);
        p.check(&g).expect("the plan keeps its rules");
        assert_eq!(p.resident().count(), g.tensors.len());
        let xs: Vec<u64> = (0..=4).map(|i| offset(&p, 5 * i)).collect();
        assert!(
            xs.windows(2).all(|w| w[0] == w[1]),
            "every layer's x at one address: {xs:?}"
        );
        let hs: Vec<u64> = (0..4).map(|i| offset(&p, 5 * i + 3)).collect();
        assert!(
            hs.windows(2).all(|w| w[0] == w[1]),
            "every layer's h at one address: {hs:?}"
        );
        assert_ne!(xs[0], hs[0]);
        // At most three live at once (x, y and h at the first add): the fit takes three slots,
        // and with room the repair gives each of a layer's five classes its own.
        assert_eq!(p.region, 5 * ONE);
        let plain = Plan::make_within(&g, 3 * ONE, |_, _| true);
        plain.check(&g).expect("the plan keeps its rules");
        assert_eq!(plain.resident().count(), g.tensors.len());
        assert_eq!(plain.region, 3 * ONE);
    }

    #[test]
    fn a_plan_is_the_same_each_time() {
        let (a, b) = (residual(5), residual(5));
        let (pa, pb) = (
            Plan::make(&a, tt_isa::l1::DATA.end, |_, _| true),
            Plan::make(&b, tt_isa::l1::DATA.end, |_, _| true),
        );
        assert_eq!(pa.place, pb.place);
        assert_eq!(pa.signature(&a), pb.signature(&b));
    }

    /// The negative controls: a slot reused before its last reader, and an op that would read and
    /// write one slot, are refused; so is an address that differs a period later.
    #[test]
    fn a_mutated_plan_is_refused() {
        let g = residual(4);
        let good = Plan::make(&g, tt_isa::l1::DATA.end, |_, _| true);
        good.check(&g).unwrap();
        let x = offset(&good, 5);
        let moved = |t: usize, to: u64| {
            let mut bad = good.clone();
            if let Place::Resident { offset, .. } = &mut bad.place[t] {
                *offset = to;
            }
            bad
        };
        // Layer 1's `y` where its `x` is: `f` writes it while `x` waits for the add.
        let bad = moved(7, x);
        assert!(
            matches!(bad.check(&g), Err(Hazard::Overlap { .. })),
            "{:?}",
            bad.check(&g)
        );
        // Layer 1's `h` where its `x` is: the add (op 8) would read and write one slot.
        let bad = moved(8, x);
        assert_eq!(bad.check(&g), Err(Hazard::Overlap { a: 5, b: 8, op: 8 }));
        // Layer 2's `n` somewhere free: the layer no longer matches the one before it.
        let mut bad = moved(11, good.region);
        bad.region += ONE;
        assert!(
            matches!(bad.check(&g), Err(Hazard::NotPeriodic { .. })),
            "{:?}",
            bad.check(&g)
        );
    }

    /// With room for less than the fit (three slots), the costliest address (largest bytes x
    /// lifetime) leaves first, with every tensor that shares it; what stays still keeps the rules.
    #[test]
    fn what_does_not_fit_leaves_costliest_first() {
        let g = residual(4);
        let need = tt_isa::l1::DATA.base + 4096;
        let tight = Plan::make(&g, need + 3 * ONE - 1, |_, _| true);
        tight.check(&g).unwrap();
        assert!(tight.region < 3 * ONE);
        // The `x` address lives longest: it goes first.
        assert_eq!(tight.place[0], Place::Gddr(Reason::Room));
        assert_eq!(tight.place[5], Place::Gddr(Reason::Room));
        assert!(matches!(tight.place[1], Place::Resident { .. }));
    }

    /// Pairs of resident tensors of two classes whose lifetimes come within [`NEAR_OPS`] ops of
    /// each other (not overlapping) and whose bytes overlap: the slots a writer reuses right after
    /// their last read. (One class's tensors share its address by the period's pinning.)
    fn near_sharing(p: &Plan, g: &Graph) -> usize {
        let res: Vec<(u64, u64, (usize, usize), usize)> = p
            .place
            .iter()
            .enumerate()
            .filter_map(|(t, pl)| match *pl {
                Place::Resident {
                    offset,
                    bytes,
                    class,
                } => Some((offset, offset + bytes, g.tensors[t].lifetime()?, class)),
                Place::Gddr(_) => None,
            })
            .collect();
        let mut n = 0;
        for (i, a) in res.iter().enumerate() {
            for b in &res[i + 1..] {
                let close = near(&[a.2], &[b.2], NEAR_OPS) && !near(&[a.2], &[b.2], 0);
                if close && a.3 != b.3 && a.0 < b.1 && b.0 < a.1 {
                    n += 1;
                }
            }
        }
        n
    }

    /// Two tensors one op apart (`a` read by op 1, `b` written by op 2) share a slot in the
    /// fit, beside `c`, which `b`'s last reader writes. With room for three slots the repair moves
    /// `a` off `b`'s; with room for two (the fit) they stay together, and nothing leaves the region
    /// for it. Either plan keeps the rules.
    #[test]
    fn classes_one_op_apart_get_their_own_bytes_where_there_is_room() {
        let g = graph(
            &[1, 1, 1],
            &[
                ("p", &[(0, 0, true, &[0])]),
                ("q", &[(0, 1, false, &[0])]),
                ("r", &[(1, 1, true, &[0])]),
                ("s", &[(1, 0, false, &[0]), (2, 0, true, &[0])]),
                ("t", &[(2, 1, false, &[0])]),
            ],
        );
        let roomy = Plan::make_within(&g, 3 * ONE, |_, _| true);
        roomy.check(&g).expect("the plan keeps its rules");
        assert_eq!(roomy.resident().count(), 3);
        assert_ne!(offset(&roomy, 0), offset(&roomy, 1));
        assert_eq!(near_sharing(&roomy, &g), 0);
        assert!(roomy.region <= roomy.budget);
        let tight = Plan::make_within(&g, 2 * ONE, |_, _| true);
        tight.check(&g).expect("the plan keeps its rules");
        assert_eq!(tight.resident().count(), 3, "nothing leaves for the repair");
        assert_eq!(tight.region, 2 * ONE);
        assert!(near_sharing(&tight, &g) > 0);
    }

    /// Over random graphs: every plan's region stays within its budget, every plan that
    /// keeps the fit's classes keeps the rules, and with room no tensor shares bytes with one near
    /// it in ops.
    #[test]
    fn the_repair_stays_within_the_budget_and_keeps_the_rules() {
        let mut separated = 0;
        for seed in 0..60u64 {
            let g = random_graph(
                seed * 104_729 + 11,
                2 + seed as usize % 4,
                3 + seed as usize % 7,
            );
            let all: u64 = g.tensors.iter().map(|t| t.bytes_a_unit()).sum();
            for budget in [SLOT, 3 * SLOT, all / 3, all / 2, 4 * all] {
                for rows in [Rows::Gddr, Rows::Multicast, Rows::Held(2)] {
                    let p = Plan::make_rows(&g, budget, rows, |_: &Op, u: &Use| u.plain);
                    assert!(
                        p.region <= p.budget,
                        "seed {seed}: {} > {}",
                        p.region,
                        budget
                    );
                    if budget == 4 * all {
                        p.check(&g)
                            .unwrap_or_else(|e| panic!("seed {seed}, {rows:?}: {e}"));
                        assert_eq!(near_sharing(&p, &g), 0, "seed {seed}, {rows:?}");
                        separated += 1;
                    }
                }
            }
        }
        assert_eq!(separated, 180);
    }

    /// The put-back over random graphs: every tensor the fit alone holds keeps its place, its plans
    /// pass [`Plan::check`] wherever the fit's do, they stay in the budget, what it adds fans out to
    /// no one, and nothing is left out that still fits.
    #[test]
    fn the_put_back_only_adds_and_keeps_the_rules() {
        let (mut more, mut checked) = (0, 0);
        for seed in 0..120u64 {
            let g = random_graph(
                seed * 7919 + 3,
                2 + seed as usize % 5,
                3 + seed as usize % 9,
            );
            let all: u64 = g.tensors.iter().map(|t| t.bytes_a_unit()).sum();
            let spared = |p: &Plan| p.gddr_avoided(&g).iter().sum::<u64>();
            for budget in [0, SLOT, 3 * SLOT, all / 7, all / 3, all + SLOT] {
                for rows in [Rows::Gddr, Rows::Multicast, Rows::Held(2)] {
                    let what = format!("seed {seed}, budget {budget}, {rows:?}");
                    let capable = |_: &Op, u: &Use| u.plain;
                    let fit = Plan::make_rows_timed(&g, budget, rows, capable, false);
                    let full = Plan::make_rows_timed(&g, budget, rows, capable, true);
                    assert!(spared(&full) >= spared(&fit), "{what}");
                    for (t, (a, b)) in fit.place.iter().zip(&full.place).enumerate() {
                        let held = matches!(a, Place::Resident { .. });
                        assert!(!held || a == b, "{what}: tensor {t} left its place");
                    }
                    more += usize::from(spared(&full) > spared(&fit));
                    assert!(full.region <= budget, "{what}");
                    let mut filled = fit.clone();
                    filled.put_back(&g);
                    for (t, (a, b)) in fit.place.iter().zip(&filled.place).enumerate() {
                        if a != b {
                            assert_eq!(*a, Place::Gddr(Reason::Room), "{what}: tensor {t}");
                            assert!(!g.tensors[t].fans(), "{what}: tensor {t}");
                        }
                    }
                    if fit.check(&g).is_ok() {
                        for p in [&filled, &full] {
                            p.check(&g).unwrap_or_else(|e| panic!("{what}: {e}"));
                        }
                        checked += 1;
                    }
                    let mut again = full.clone();
                    again.put_back(&g);
                    assert_eq!(again.place, full.place, "{what}: something still fitted");
                }
            }
        }
        assert!(
            more > 100 && checked > 1000,
            "{more} better, {checked} checked"
        );
    }

    /// Three tiles live at once where two fit, then one alone: the fit leaves out the tensor held
    /// longest; the one it dropped on the way that still fits goes back. **Control:** put on the
    /// resident one's bytes instead, the plan is refused.
    #[test]
    fn what_fits_beside_the_rest_goes_back() {
        // `a` (2 tiles, ops 0-3) meets `b` (1 tile, ops 1-2); `c` (2 tiles, ops 4-5) meets neither.
        let g = graph(
            &[2, 1, 2],
            &[
                ("p", &[(0, 0, true, &[0, 1])]),
                ("q", &[(1, 0, true, &[0])]),
                ("r", &[(1, 0, false, &[0])]),
                ("s", &[(0, 0, false, &[0, 1])]),
                ("t", &[(2, 0, true, &[0, 1])]),
                ("u", &[(2, 0, false, &[0, 1])]),
            ],
        );
        let mut p = Plan::make_rows_timed(&g, 3 * ONE, Rows::Multicast, |_, _| true, false);
        assert!(p.place.iter().all(|p| matches!(p, Place::Resident { .. })));
        // As a fit that had left `b` out would give it.
        let b_at = p.place[1];
        p.place[1] = Place::Gddr(Reason::Room);
        p.put_back(&g);
        assert!(matches!(p.place[1], Place::Resident { .. }), "{b_at:?}");
        p.check(&g).unwrap();
        let mut bad = p.clone();
        let at = offset(&p, 0);
        if let Place::Resident { offset, .. } = &mut bad.place[1] {
            *offset = at;
        }
        assert!(matches!(bad.check(&g), Err(Hazard::Overlap { .. })));
        // Read on two units, it stays out.
        let mut g2 = g.clone();
        let reads = &mut g2.tensors[1].uses[1].reads;
        let tiles = reads[&0].clone();
        reads.insert(1, tiles);
        p.place[1] = Place::Gddr(Reason::Room);
        p.put_back(&g2);
        assert_eq!(p.place[1], Place::Gddr(Reason::Room));
    }

    /// The negative control: a repair that ignored the budget (`a` moved off `b`'s slot with room
    /// for one) is refused by the plan's region bound.
    #[test]
    fn a_repair_past_the_budget_is_refused() {
        let g = graph(
            &[1, 1],
            &[
                ("p", &[(0, 0, true, &[0])]),
                ("q", &[(0, 1, false, &[0])]),
                ("r", &[(1, 1, true, &[0])]),
                ("s", &[(1, 0, false, &[0])]),
            ],
        );
        let tight = Plan::make_within(&g, ONE, |_, _| true);
        tight.check(&g).unwrap();
        assert_eq!(offset(&tight, 0), offset(&tight, 1));
        let lives = vec![vec![(0, 1)], vec![(2, 3)]];
        let (bytes, kept) = (vec![SLOT, SLOT], vec![0, 1]);
        let mut offsets = vec![0, 0];
        let region = repair(&lives, &bytes, &kept, 4, NEAR_OPS, &mut offsets, u64::MAX);
        assert_eq!((offsets[0], offsets[1], region), (ONE, 0, ONE + SLOT));
        let mut bad = tight.clone();
        for t in 0..2 {
            if let Place::Resident { offset, .. } = &mut bad.place[t] {
                *offset = offsets[t];
            }
        }
        bad.region = region;
        assert_eq!(
            bad.check(&g),
            Err(Hazard::DoesNotFit {
                region,
                budget: ONE
            })
        );
        let mut kept_in = vec![0, 0];
        assert_eq!(
            repair(&lives, &bytes, &kept, 4, NEAR_OPS, &mut kept_in, ONE),
            SLOT
        );
        assert_eq!(kept_in, [0, 0]);
    }

    /// Pinned, an address holds its class's largest member in every repeat: where a layer's large
    /// tensors are different ones in different layers (`a` 4 tiles in the first, `b` in the second),
    /// the classes take 8 slots where the tensors need 5. With room for 5, the pinned plan leaves a
    /// class out (`Room`), so the plan without the pinning, which keeps everything, is the one kept.
    #[test]
    fn a_pinning_that_costs_room_is_not_kept() {
        // Tensors: per layer `a`, then `b`; then the tail's input.
        let sizes = [(4usize, 1usize), (1, 4), (1, 1)];
        let mut tiles = Vec::new();
        for &(a, b) in &sizes {
            tiles.extend([a, b]);
        }
        tiles.push(1);
        let all: Vec<Vec<u32>> = tiles.iter().map(|&n| (0..n as u32).collect()).collect();
        let mut ops: Vec<(&str, Vec<Access>)> = vec![("head", vec![(6, 0, true, &all[6][..])])];
        for i in 0..sizes.len() {
            let (a, b) = (2 * i, 2 * i + 1);
            ops.push(("p", vec![(a, 0, true, &all[a][..])]));
            ops.push((
                "q",
                vec![(a, 0, false, &all[a][..]), (b, 0, true, &all[b][..])],
            ));
            ops.push(("s", vec![(b, 0, false, &all[b][..])]));
        }
        ops.push(("tail", vec![(6, 0, false, &all[6][..])]));
        let ops: Vec<(&str, &[Access])> = ops.iter().map(|(s, a)| (*s, a.as_slice())).collect();
        let g = graph(&tiles, &ops);
        let budget = 6 * ONE;
        let pinned = Plan::make_inner(
            &g,
            budget,
            Rows::Multicast,
            &|_, _| true,
            period(&g.ops.iter().map(|o| &o.signature).collect::<Vec<_>>()),
            LeaveOut::Longest,
        );
        assert!(
            pinned.place.contains(&Place::Gddr(Reason::Room)),
            "pinned, the classes do not fit: {:?}",
            pinned.place
        );
        let p = Plan::make_within(&g, budget, |_, _| true);
        p.check(&g).unwrap();
        assert!(!p.pinned);
        assert!(
            p.place.iter().all(|p| matches!(p, Place::Resident { .. })),
            "{:?}",
            p.place
        );
    }

    /// Phase 4: a small tensor read by many ops over a long life (a mask, a table every layer
    /// reads) spares more a byte than a large one read once beside it, so where only one fits it
    /// is the one kept, though it holds its room longer.
    #[test]
    fn a_short_region_keeps_what_spares_most_a_byte() {
        // Tensor 0: one tile, written by op 0, read by ops 1-8. Tensor 1: three tiles, written
        // by op 4, read by op 5. At op 4 both live: four slots against a budget of three.
        let one: &[u32] = &[0];
        let three: &[u32] = &[0, 1, 2];
        let sigs: Vec<String> = (0..9).map(|k| format!("op{k}")).collect();
        let mut ops: Vec<(&str, Vec<Access>)> = vec![(&sigs[0], vec![(0, 0, true, one)])];
        for (k, sig) in sigs.iter().enumerate().skip(1) {
            let mut a = vec![(0, 0, false, one)];
            match k {
                4 => a.push((1, 0, true, three)),
                5 => a.push((1, 0, false, three)),
                _ => {}
            }
            ops.push((sig, a));
        }
        let ops: Vec<(&str, &[Access])> = ops.iter().map(|(s, a)| (*s, a.as_slice())).collect();
        let g = graph(&[1, 3], &ops);
        let budget = 3 * ONE;
        let longest = Plan::make_inner(
            &g,
            budget,
            Rows::Multicast,
            &|_, _| true,
            None,
            LeaveOut::Longest,
        );
        assert_eq!(longest.place[0], Place::Gddr(Reason::Room));
        assert!(matches!(longest.place[1], Place::Resident { .. }));
        let p = Plan::make_within(&g, budget, |_, _| true);
        p.check(&g).unwrap();
        assert!(
            matches!(p.place[0], Place::Resident { .. }),
            "{:?}",
            p.place
        );
        assert_eq!(p.place[1], Place::Gddr(Reason::Room));
        assert!(
            p.gddr_avoided(&g).iter().sum::<u64>() > longest.gddr_avoided(&g).iter().sum::<u64>()
        );
        // Deterministic.
        assert_eq!(p.place, Plan::make_within(&g, budget, |_, _| true).place);
    }

    #[test]
    fn outputs_and_ops_without_a_path_stay_in_gddr() {
        let mut g = residual(2);
        g.tensors[10].internal = false;
        let p = Plan::make(&g, tt_isa::l1::DATA.end, |_, _| true);
        // The last `x` is the graph's output. Pinned, every `x` would share its address and stay
        // in GDDR with it; the plan without the pinning spares more, so it is the one kept.
        assert_eq!(p.place[10], Place::Gddr(Reason::Output));
        assert!(!p.pinned);
        assert!(matches!(p.place[5], Place::Resident { .. }));
        assert!(matches!(p.place[3], Place::Resident { .. }));
        p.check(&g).unwrap();
        // No L1 path for `f`: what it touches stays.
        let p = Plan::make(&g, tt_isa::l1::DATA.end, |o, _| o.signature != "f");
        assert_eq!(p.place[2], Place::Gddr(Reason::NoPath));
        assert_eq!(p.place[1], Place::Gddr(Reason::NoPath));
        assert!(matches!(p.place[4], Place::Resident { .. }));
        p.check(&g).unwrap();
    }

    /// A tensor an outside agent moves (a mesh exchange's partial, which a sum on the card also
    /// reads, and one the E1 alone reads) stays in GDDR, its writes kept: the agent finds it
    /// there. **Control:** without the mark, the first would be resident and the second's writes
    /// dropped.
    #[test]
    fn tensors_an_agent_moves_stay_in_gddr() {
        let g = graph(
            &[1, 1, 1],
            &[
                ("p", &[(0, 0, true, &[0]), (1, 0, true, &[0])]),
                ("x", &[]),
                ("s", &[(0, 0, false, &[0]), (2, 0, true, &[0])]),
                ("o", &[(2, 0, false, &[0])]),
            ],
        );
        let unmarked = Plan::make(&g, tt_isa::l1::DATA.end, |_, _| true);
        assert!(matches!(unmarked.place[0], Place::Resident { .. }));
        assert!(unmarked.dropped.contains(&1));
        let mut marked = g.clone();
        marked.tensors[0].agent = true;
        marked.tensors[1].agent = true;
        let p = Plan::make(&marked, tt_isa::l1::DATA.end, |_, _| true);
        assert_eq!(p.place[0], Place::Gddr(Reason::Agent));
        assert_eq!(p.place[1], Place::Gddr(Reason::Agent));
        assert!(p.dropped.is_empty());
        assert!(matches!(p.place[2], Place::Resident { .. }));
        p.check(&marked).unwrap();
        // A plan that drops an agent's tensor is refused.
        assert!(matches!(
            unmarked.check(&marked),
            Err(Hazard::ReadDropped { .. })
        ));
    }

    /// A tensor that one op both reads and writes, or that is read before it is written, stays.
    #[test]
    fn in_place_and_read_first_tensors_stay_in_gddr() {
        let g = graph(
            &[1, 1],
            &[
                ("a", &[(0, 0, false, &[0]), (1, 0, true, &[0])]),
                ("b", &[(1, 0, false, &[0]), (1, 0, true, &[0])]),
                ("c", &[(1, 0, false, &[0])]),
            ],
        );
        let p = Plan::make(&g, tt_isa::l1::DATA.end, |_, _| true);
        assert_eq!(p.place[0], Place::Gddr(Reason::ReadFirst));
        assert_eq!(p.place[1], Place::Gddr(Reason::ReadAndWritten));
    }

    #[test]
    fn rectangles_cover_exactly_the_tiles() {
        assert_eq!(rectangles(&[(1, 2)]), [((1, 2), (1, 2))]);
        // Two full rows of 1..=3: one rectangle; a gap at column 8 splits a row.
        let two_rows: Vec<(u8, u8)> = (2..=3).flat_map(|y| (1..=3).map(move |x| (x, y))).collect();
        assert_eq!(rectangles(&two_rows), [((1, 2), (3, 3))]);
        assert_eq!(
            rectangles(&[(7, 2), (10, 2)]),
            [((7, 2), (7, 2)), ((10, 2), (10, 2))]
        );
        // A ragged last row: the full rows, then the rest.
        let mut ragged = two_rows.clone();
        ragged.push((1, 4));
        let r = rectangles(&ragged);
        let covered: BTreeSet<(u8, u8)> = r
            .iter()
            .flat_map(|&(s, e)| (s.1..=e.1).flat_map(move |y| (s.0..=e.0).map(move |x| (x, y))))
            .collect();
        assert_eq!(covered, ragged.iter().copied().collect());
        assert_eq!(
            covered.len(),
            r.iter()
                .map(|&(s, e)| (e.0 - s.0 + 1) as usize * (e.1 - s.1 + 1) as usize)
                .sum()
        );
    }

    /// `h` holders split the readers into contiguous runs, each held by its middle reader; every
    /// reader has a holder among them; `h` past the readers is every reader; the same readers
    /// give the same holders.
    #[test]
    fn holders_split_the_readers_evenly() {
        let readers: Vec<usize> = (0..104).collect();
        let (held, of) = holders(&readers, 4);
        assert_eq!(held, [13, 39, 65, 91]);
        assert_eq!(of.len(), readers.len());
        assert!(of.values().all(|h| held.contains(h)));
        assert_eq!((of[&0], of[&25], of[&26], of[&103]), (13, 13, 39, 91));
        let per: Vec<usize> = held
            .iter()
            .map(|h| of.values().filter(|&v| v == h).count())
            .collect();
        assert_eq!(per, [26, 26, 26, 26]);
        // Not contiguous unit indices: the readers' own, in order.
        let (held, of) = holders(&[3, 5, 8, 40], 2);
        assert_eq!(held, [5, 40]);
        assert_eq!((of[&3], of[&8]), (5, 40));
        let (held, _) = holders(&[3, 5], 8);
        assert_eq!(held, [3, 5], "more holders than readers: every reader");
        assert_eq!(holders(&readers, 1).0, [52]);
        assert_eq!(holders(&readers, 4), holders(&readers, 4));
    }

    /// A packed twin (2 tiles, tensor 0) written by units 0-3 a tile each and read whole by units
    /// 0-7, its rewrite applied with `rows`: the `Applied`, the twin and the `Index` of its GDDR.
    fn twin_applied(rows: Rows) -> (Applied, crate::tensor::DramTensor, Index) {
        let mut alloc = crate::tensor::DramAlloc::new(&tt_isa::dram::Dram::FULL);
        alloc.start_log();
        let twin = crate::tensor::DramTensor::alloc(&mut alloc, 64, 32).unwrap();
        let index = Index::new(alloc.logged());
        let writes: Vec<Access> = (0..4)
            .map(|u| (0, u, true, if u < 2 { &[0u32][..] } else { &[1u32][..] }))
            .collect();
        let reads: Vec<Access> = (0..8).map(|u| (0, u, false, &[0u32, 1][..])).collect();
        let g = graph(&[2], &[("mul", &writes), ("matmul", &reads)]);
        let plan = Plan::make_rows(&g, 96 << 10, rows, |_, _| true);
        plan.check(&g).unwrap();
        let coords = [1u8, 2, 3, 4, 5, 6, 7, 10].map(|x| (x, 2)).to_vec();
        let base = tt_isa::l1::DATA.end - (96 << 10);
        let applied = Applied::new(g, plan, vec![0, 0], base, coords).expect("the twin resident");
        (applied, twin, index)
    }

    /// The reads of the whole twin into slots from `at`: the packed `A` read a product queues.
    fn twin_reads(twin: &crate::tensor::DramTensor, at: u32) -> Vec<[u32; 8]> {
        let mut e = vec![[record::READ_RUN, 0, 2, at, 0, 1, 0, 0]];
        e.extend(twin.tensor_ref().encode());
        e
    }

    /// `Rows::Held`: a twin read whole by eight units is held by two of them; each producer's
    /// face-row writes become one `WRITE_L1` to each holder and no multicast; each reader's two
    /// tile reads become one `READ_L1` of its holder's region.
    #[test]
    fn a_held_row_is_written_to_its_holders_and_read_from_them() {
        let (a, twin, index) = twin_applied(Rows::Held(2));
        let held = &a.plan.held[&0];
        assert_eq!(held.holders, [2, 6]);
        let at = |u: usize| a.address(0, u, 0).unwrap();
        assert_eq!(at(2), at(6), "every holder holds the row at one address");
        assert!(
            a.address(0, 1, 0).is_none(),
            "a reader that is no holder holds nothing"
        );
        // Unit 1 writes output tiles 16..32: twin tile 0's rows 16-31, two face rows each.
        let writes = crate::tensor::packed_twin_writes(&twin, 16, 16, 0x4_0000);
        let out = a.rewrite(&index, 0, 1, &writes).unwrap();
        assert_eq!(out.len(), 2 * writes.len());
        assert!(out.iter().all(|e| e[0] == op::WRITE_L1));
        for (w, pair) in writes.iter().zip(out.chunks(2)) {
            let (_, tile, byte) = index.locate(w[1], w[3]).unwrap();
            assert_eq!(tile, 0);
            for (e, v) in pair.iter().zip([2usize, 6]) {
                let (x, y) = a.coords[v];
                assert_eq!(
                    *e,
                    [
                        op::WRITE_L1,
                        x as u32,
                        y as u32,
                        (at(v) + byte) as u32,
                        w[4],
                        64,
                        0,
                        0
                    ]
                );
            }
        }
        // Each reader reads both tiles from its holder, as one request.
        for (u, holder) in [(0, 2), (3, 2), (4, 6), (7, 6), (6, 6)] {
            let out = a
                .rewrite(&index, 1, u, &twin_reads(&twin, 0x5_0000))
                .unwrap();
            let (x, y) = a.coords[holder];
            assert_eq!(
                out,
                [[
                    op::READ_L1,
                    x as u32,
                    y as u32,
                    at(holder) as u32,
                    0x5_0000,
                    2 * SLOT as u32,
                    0,
                    0
                ]],
                "unit {u}"
            );
        }
    }

    /// Two rows (a tile each), each read by six units of its own: held on two of each row's readers,
    /// each piece written to its row's holders alone and each reader served by one of its own row's.
    /// A reader of both rows is a group of its own. Written a tile a move, nothing is held; nor where
    /// more groups read a tile than it is worth writing to.
    #[test]
    fn each_group_s_row_is_held_by_its_own_readers() {
        const ROWS: [&[u32]; 2] = [&[0], &[1]];
        let mut alloc = crate::tensor::DramAlloc::new(&tt_isa::dram::Dram::FULL);
        alloc.start_log();
        let twin = crate::tensor::DramTensor::alloc(&mut alloc, 64, 32).unwrap();
        let index = Index::new(alloc.logged());
        let of_two_rows = |pieces: usize, more: &[&'static [u32]]| {
            let writes: Vec<Access> = (0..2 * pieces)
                .map(|u| (0, u, true, ROWS[u / pieces]))
                .collect();
            let mut reads: Vec<Access> = (0..12).map(|u| (0, u, false, ROWS[u / 6])).collect();
            reads.extend(
                more.iter()
                    .zip(12..)
                    .map(|(&tiles, u)| (0, u, false, tiles)),
            );
            let g = graph(&[6], &[("pack_row", &writes), ("matmul", &reads)]);
            let plan = Plan::make_rows(&g, 96 << 10, Rows::Held(2), |_, _| true);
            plan.check(&g).unwrap();
            assert!(matches!(plan.place[0], Place::Resident { .. }));
            (g, plan)
        };
        let (g, plan) = of_two_rows(2, &[]);
        let held = &plan.held[&0];
        assert_eq!(held.holders, [1, 4, 7, 10]);
        let of: Vec<usize> = held.of.values().copied().collect();
        assert_eq!(of, [1, 1, 1, 4, 4, 4, 7, 7, 7, 10, 10, 10]);
        // A reader served by the other row's holder is refused.
        let mut bad = plan.clone();
        bad.held.get_mut(&0).unwrap().of.insert(0, 7);
        assert_eq!(bad.check(&g), Err(Hazard::NotHeld { tensor: 0 }));

        let coords: Vec<(u8, u8)> = (1..13).map(|x| (x, 2)).collect();
        let base = tt_isa::l1::DATA.end - (96 << 10);
        let a = Applied::new(g, plan, vec![0, 0], base, coords).unwrap();
        for (row, holders) in [(0, [1, 4]), (1, [7, 10])] {
            // Output tiles `32 row..` of the pack: this row's pieces.
            let writes = crate::tensor::packed_twin_writes(&twin, 32 * row, 16, 0x4_0000);
            let out = a.rewrite(&index, 0, 2 * row, &writes).unwrap();
            assert_eq!(out.len(), 2 * writes.len());
            for (w, pair) in writes.iter().zip(out.chunks(2)) {
                let (_, tile, byte) = index.locate(w[1], w[3]).unwrap();
                assert_eq!(tile as usize, row);
                for (e, v) in pair.iter().zip(holders) {
                    let to = (a.address(0, v, tile).unwrap() + byte) as u32;
                    let x = a.coords[v].0 as u32;
                    assert_eq!(*e, [op::WRITE_L1, x, 2, to, w[4], 64, 0, 0]);
                }
            }
        }

        let (_, both) = of_two_rows(2, &[&[0, 1]]);
        assert_eq!(both.held[&0].holders, [1, 4, 7, 10, 12]);
        assert_eq!(both.held[&0].of[&12], 12);
        assert!(of_two_rows(1, &[]).1.held.is_empty());
        let many: [&[u32]; 4] = [&[0, 2], &[0, 3], &[0, 4], &[0, 5]];
        assert!(of_two_rows(2, &many).1.held.is_empty());
    }

    /// Phase 3: a product's output (`[1, 4]` tiles, tensor 0) written by `SCATTER`s, units 0 and 1
    /// two columns each, and read by the next op sharded: tile 0 by its writer, tile 1 by unit 2,
    /// tile 2 by unit 3, tile 3 by units 4 and 5 (a RoPE partner). Each expanded write is plain
    /// and becomes a `WRITE_L1` to each reader, by unicast even where two readers are neighbours;
    /// each reader reads its tile from its own region.
    #[test]
    fn a_scatter_writes_into_its_readers_l1() {
        let mut alloc = crate::tensor::DramAlloc::new(&tt_isa::dram::Dram::FULL);
        alloc.start_log();
        let c = crate::tensor::DramTensor::alloc(&mut alloc, 32, 128).unwrap();
        let index = Index::new(alloc.logged());
        let scatter = |j0: u32| {
            let mut e = vec![[record::SCATTER, 0x4_0010, SLOT as u32, 0, 1, j0, 2, 0]];
            e.extend(c.tensor_ref().encode());
            e
        };
        let mut whole = Vec::new();
        assert_eq!(walk(&scatter(0), &mut |w, p, _| whole.push((w[0], p))), 0);
        assert_eq!(
            whole,
            [(op::WRITE, true); 2],
            "a SCATTER's writes are plain"
        );
        let writes: Vec<Access> = vec![(0, 0, true, &[0, 1]), (0, 1, true, &[2, 3])];
        let reads: Vec<Access> = vec![
            (0, 0, false, &[0]),
            (0, 2, false, &[1]),
            (0, 3, false, &[2]),
            (0, 4, false, &[3]),
            (0, 5, false, &[3]),
        ];
        let g = graph(&[4], &[("matmul", &writes), ("add", &reads)]);
        let plan = Plan::make_rows(&g, 96 << 10, Rows::Held(HOLDERS), |_, u| u.plain);
        plan.check(&g).unwrap();
        assert!(plan.held.is_empty(), "a sharded output is not held");
        let coords = [1u8, 2, 3, 4, 5, 6].map(|x| (x, 2)).to_vec();
        let base = tt_isa::l1::DATA.end - (96 << 10);
        let a = Applied::new(g, plan, vec![0, 0], base, coords).expect("the output resident");
        let at = |u: usize, tile: u32| a.address(0, u, tile).unwrap() as u32;
        let to = |u: usize, tile: u32, from: u32| {
            let (x, y) = a.coords[u];
            [
                op::WRITE_L1,
                x as u32,
                y as u32,
                at(u, tile) + 16,
                from,
                4096,
                0,
                0,
            ]
        };
        assert_eq!(
            a.rewrite(&index, 0, 0, &scatter(0)).unwrap(),
            [to(0, 0, 0x4_0010), to(2, 1, 0x4_0010 + SLOT as u32)]
        );
        assert_eq!(
            a.rewrite(&index, 0, 1, &scatter(2)).unwrap(),
            [
                to(3, 2, 0x4_0010),
                to(4, 3, 0x4_0010 + SLOT as u32),
                to(5, 3, 0x4_0010 + SLOT as u32)
            ]
        );
        // Unit 5 reads tile 3 (a `READ_RUN` of one tile) from its own region.
        let mut read = vec![[record::READ_RUN, 3, 1, 0x5_0000, 0, 4, 0, 0]];
        read.extend(c.tensor_ref().encode());
        let (x, y) = a.coords[5];
        assert_eq!(
            a.rewrite(&index, 1, 5, &read).unwrap(),
            [[
                op::READ_L1,
                x as u32,
                y as u32,
                at(5, 3),
                0x5_0000,
                SLOT as u32,
                0,
                0
            ]]
        );
    }

    /// `Rows::Multicast` keeps Phase 2's copies (a multicast a write), and `Rows::Gddr` keeps the
    /// row in GDDR; a held plan whose reader reads from a unit that is not a holder is refused.
    #[test]
    fn rows_choose_the_delivery_and_a_misrouted_holder_is_refused() {
        let (a, twin, index) = twin_applied(Rows::Multicast);
        assert!(a.plan.held.is_empty());
        let writes = crate::tensor::packed_twin_writes(&twin, 0, 1, 0x4_0000);
        let out = a.rewrite(&index, 0, 0, &writes).unwrap();
        assert!(out.iter().any(|e| e[0] == op::WRITE_L1_MCAST), "{out:x?}");
        let held = twin_applied(Rows::Held(2)).0;
        let reads: Vec<Access> = (0..8).map(|u| (0, u, false, &[0u32, 1][..])).collect();
        let writes: Vec<Access> = vec![(0, 0, true, &[0u32, 1][..])];
        let g = graph(&[2], &[("mul", &writes), ("matmul", &reads)]);
        let p = Plan::make_rows(&g, 96 << 10, Rows::Gddr, |_, _| true);
        assert_eq!(p.place[0], Place::Gddr(Reason::NoPath));
        // The negative control: a reader pointed at a unit that holds nothing.
        let mut bad = held.plan.clone();
        bad.held.get_mut(&0).unwrap().of.insert(0, 1);
        assert_eq!(bad.check(&held.graph), Err(Hazard::NotHeld { tensor: 0 }));
        let mut bad = held.plan.clone();
        bad.held.get_mut(&0).unwrap().of.remove(&5);
        assert_eq!(bad.check(&held.graph), Err(Hazard::NotHeld { tensor: 0 }));
        assert_eq!(held.plan.check(&held.graph), Ok(()));
    }

    /// A tensor the graph makes and never reads (tensor 1, beside a held twin) has its writes
    /// dropped: they leave the list, the twin's are rewritten as before. A read of it is refused
    /// by the rewrite, and a plan dropping a tensor that is read by the check.
    #[test]
    fn a_never_read_tensor_s_writes_are_dropped() {
        let mut alloc = crate::tensor::DramAlloc::new(&tt_isa::dram::Dram::FULL);
        alloc.start_log();
        let twin = crate::tensor::DramTensor::alloc(&mut alloc, 64, 32).unwrap();
        let tiles = crate::tensor::DramTensor::alloc(&mut alloc, 1, 64).unwrap();
        let index = Index::new(alloc.logged());
        let writes: Vec<Access> = vec![(0, 0, true, &[0u32, 1][..]), (1, 0, true, &[0u32, 1][..])];
        let reads: Vec<Access> = (0..8).map(|u| (0, u, false, &[0u32, 1][..])).collect();
        let g = graph(&[2, 2], &[("mul", &writes), ("matmul", &reads)]);
        let plan = Plan::make_rows(&g, 96 << 10, Rows::Held(2), |_, _| true);
        assert_eq!(plan.place[1], Place::Gddr(Reason::NeverRead));
        assert_eq!(plan.dropped, BTreeSet::from([1]));
        plan.check(&g).unwrap();
        let coords = [1u8, 2, 3, 4, 5, 6, 7, 10].map(|x| (x, 2)).to_vec();
        let base = tt_isa::l1::DATA.end - (96 << 10);
        let a = Applied::new(g.clone(), plan.clone(), vec![0, 0], base, coords).unwrap();
        // The tile writes of tensor 1 (a `WRITE_RUN`) vanish; the twin's face rows do not.
        let mut list = vec![[record::WRITE_RUN, 0, 2, 0x4_0000, 0, 2, 0, 0]];
        list.extend(tiles.tensor_ref().encode());
        assert_eq!(
            a.rewrite(&index, 0, 0, &list).unwrap(),
            Vec::<[u32; 8]>::new()
        );
        let twin_writes = crate::tensor::packed_twin_writes(&twin, 0, 2, 0x4_0000);
        let out = a.rewrite(&index, 0, 0, &twin_writes).unwrap();
        assert_eq!(out.len(), 2 * twin_writes.len(), "each to two holders");
        // A read of it: refused.
        let mut read = vec![[record::READ_RUN, 0, 2, 0x5_0000, 0, 2, 0, 0]];
        read.extend(tiles.tensor_ref().encode());
        let why = a.rewrite(&index, 1, 3, &read).unwrap_err();
        assert!(why.contains("dropped"), "{why}");
        // The negative control: the plan drops the twin, which is read.
        let mut bad = plan.clone();
        bad.dropped.insert(0);
        assert_eq!(bad.check(&g), Err(Hazard::ReadDropped { tensor: 0 }));
    }

    /// A row read whole by some units and in part by another is not read alike: no one holder's
    /// copy is what each reads, so `Rows::Held` leaves it in GDDR.
    #[test]
    fn a_row_not_read_alike_is_not_held() {
        let writes: Vec<Access> = vec![(0, 0, true, &[0u32, 1][..])];
        let whole: Vec<Access> = (0..4).map(|u| (0, u, false, &[0u32, 1][..])).collect();
        let part: Vec<Access> = vec![(0, 5, false, &[1u32][..])];
        let g = graph(
            &[2],
            &[("mul", &writes), ("matmul", &whole), ("add", &part)],
        );
        assert!(g.tensors[0].replicated() && !g.tensors[0].read_alike());
        let p = Plan::make_rows(&g, 96 << 10, Rows::Held(2), |_, _| true);
        assert_eq!(p.place[0], Place::Gddr(Reason::NoPath));
        let p = Plan::make_rows(&g, 96 << 10, Rows::Multicast, |_, _| true);
        assert!(matches!(p.place[0], Place::Resident { .. }));
    }

    #[test]
    fn layouts_are_read_off_the_units() {
        let one = |unit: usize, ts: &[u32]| (unit, ts.iter().copied().collect::<BTreeSet<u32>>());
        let u = |reads: Vec<(usize, BTreeSet<u32>)>| Use {
            reads: reads.into_iter().collect(),
            ..Use::default()
        };
        assert_eq!(
            u(vec![one(0, &[0, 1]), one(1, &[0, 1])]).layout(),
            Layout::Replicated
        );
        assert_eq!(
            u(vec![one(0, &[0]), one(1, &[1])]).layout(),
            Layout::Sharded
        );
        assert_eq!(
            u(vec![one(0, &[0, 1]), one(1, &[1, 2])]).layout(),
            Layout::Mixed
        );
        // Bytes a unit: the most any unit holds, over every reader.
        let t = Tensor {
            tiles: 2,
            slot_bytes: SLOT,
            internal: true,
            agent: false,
            uses: vec![u(vec![one(0, &[0]), one(1, &[1])]), u(vec![one(0, &[1])])],
        };
        assert_eq!(t.bytes_a_unit(), (2 * SLOT).div_ceil(ALIGN) * ALIGN);
    }

    /// The other card writes a landing tensor, and this card's E1 reads a sent one, unordered with
    /// this card's ops but by the exchanges: no op's tensor takes a landing's slots, no landing an
    /// op's or one freed since the last exchange, nothing a sent one's until two exchanges on, and
    /// no landing the first exchange's.
    #[test]
    fn a_capture_reuses_what_crosses_only_once_the_other_card_is_past_it() {
        let mut alloc = crate::tensor::DramAlloc::new(&tt_isa::dram::Dram::FULL);
        alloc.start_pool();
        let n = alloc.channel_count();
        let base = |p: &Placement| p.extents().next().unwrap().1;
        // One exchange: a part made and sent, the other's landed, both read and freed.
        let exchange = |alloc: &mut crate::tensor::DramAlloc| {
            let part = alloc.alloc(n).unwrap();
            let land = alloc.landing(|a| a.alloc(n)).unwrap();
            alloc.note_exchange([&part].into_iter(), true);
            assert!(alloc.give_to_pool(&part) && alloc.give_to_pool(&land));
            (base(&part), base(&land))
        };
        let turns: Vec<(u64, u64)> = (0..9).map(|_| exchange(&mut alloc)).collect();
        let (parts, lands): (Vec<_>, Vec<_>) = turns.into_iter().unzip();
        assert!(
            parts.iter().all(|p| !lands.contains(p)),
            "{parts:?} {lands:?}"
        );
        for w in [&parts, &lands].iter().flat_map(|x| x.windows(2)) {
            assert_ne!(w[0], w[1], "{parts:?} {lands:?}");
        }
        assert!(!lands[1..].contains(&lands[0]), "the next replay's first");
        // Reused at all: two landings in turn beside the first's, and two parts.
        let count = |x: &[u64]| x.iter().collect::<std::collections::BTreeSet<_>>().len();
        assert_eq!(
            (count(&lands), count(&parts)),
            (3, 2),
            "{parts:?} {lands:?}"
        );
        // The trace keeps every slot it took.
        let kept = alloc.take_pool();
        let kept = kept.own.bytes() + kept.exchanged.iter().map(|r| r.2).sum::<u64>();
        assert_eq!(kept, 5 * n as u64 * tt_isa::dm::TILE_SLOT);
    }

    /// A tensor sent in the last exchange out of other traces' scratch and given back before the capture
    /// ends outlives it there, since the other card may still read it, but nobody holds it: it has no
    /// serial to wait for. One its caller holds has.
    #[test]
    fn what_was_sent_last_from_shared_scratch_outlives_the_capture_unheld() {
        let mut alloc = crate::tensor::DramAlloc::new(&tt_isa::dram::Dram::FULL);
        let n = alloc.channel_count();
        let lent = 64 * tt_isa::dm::TILE_SLOT;
        let shared = crate::scratch::Ranges::of((0..n).map(|c| (c, 1 << 20, lent)));
        alloc.start_log();
        alloc.start_pool_over(&shared, Default::default());
        let sent = [0, 1].map(|_| {
            let part = alloc.alloc(n).unwrap();
            alloc.note_exchange([&part].into_iter(), true);
            assert!(alloc.give_to_pool(&part));
            part
        });
        let held = alloc.alloc(n).unwrap();
        let mut outlived = alloc.take_pool().outlived;
        outlived.sort_by_key(|o| o.1);
        // The first is the pool's again: an exchange came after it.
        let _ = sent;
        assert_eq!(outlived, [(None, 1), (Some(held.serial()), 2)]);
    }

    /// A capture that reuses its GDDR (`DramAlloc::start_pool`): `a` freed into the pool beside
    /// the tensor before it, `b` allocated over both from the lower base. Grown op by op, the index
    /// names `a` at `a`'s address before `b` is allocated and `b` after; `a`'s extent, which
    /// starts nearer the address, is dead once `b` overlaps it.
    #[test]
    fn an_address_is_the_tensor_that_held_it_at_the_op() {
        let mut alloc = crate::tensor::DramAlloc::new(&tt_isa::dram::Dram::FULL);
        alloc.start_log();
        alloc.start_pool();
        let n = alloc.channel_count();
        let p = alloc.alloc(n).unwrap();
        let a = alloc.alloc(n).unwrap();
        assert!(alloc.give_to_pool(&p) && alloc.give_to_pool(&a));
        let b = alloc.alloc(2 * n).unwrap();
        let log = alloc.take_log();
        let at = |q: &Placement| {
            let (c, base, _) = q.extents().next().unwrap();
            (u32::from(c), base as u32)
        };
        let (channel, offset) = at(&a);
        assert!(at(&b).1 < offset, "b starts below a, over p's slots");
        let mut index = Index::default();
        index.extend(&log[..2]);
        assert_eq!(index.find(channel, offset), Some((1, 0)), "a, before b");
        index.extend(&log[..3]);
        assert_eq!(
            index.find(channel, offset),
            Some((2, n as u32)),
            "b's second slot, once b is allocated"
        );
        assert_eq!(index.find(at(&p).0, at(&p).1), Some((2, 0)));
    }

    /// `period_hashed` produces the exact same `Period` as `period` over empty, short, periodic,
    /// tied, and random long-string sequences.
    #[test]
    fn period_hashed_matches_period() {
        let cases: Vec<Vec<String>> = vec![
            vec![],
            vec!["a".into()],
            vec!["a".into(), "b".into(), "c".into(), "d".into()],
            vec!["a".into(); 10],
            ["h", "a", "b", "c", "a", "b", "c", "a", "b", "c", "t"]
                .into_iter()
                .map(String::from)
                .collect(),
        ];
        for sigs in cases {
            assert_eq!(period_hashed(&sigs), period(&sigs), "{sigs:?}");
        }
        // Long (~600-byte) repeating and partially perturbed signatures.
        let mut s = 0x517cc1b727220a95u64;
        let mut next = move |m: u64| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) % m.max(1)
        };
        for seed in 0..40 {
            let body = 3 + (seed % 7);
            let repeats = 2 + (seed % 5);
            let pad = "x".repeat(580);
            let mut sigs = vec![format!("head|{pad}")];
            for r in 0..repeats {
                for j in 0..body {
                    let vary = if next(12) == 0 { r } else { 0 };
                    sigs.push(format!("op_{j}_{vary}|{pad}|[1, 2, 3, {j}]"));
                }
            }
            sigs.push(format!("tail|{pad}"));
            let refs: Vec<&str> = sigs.iter().map(String::as_str).collect();
            assert_eq!(period_hashed(&refs), period(&refs), "seed {seed}");
        }
    }

    /// `TimedIndex::snapshot_at(L)` matches sequential `Index::extend(&log[..L])` at every prefix
    /// `L` across pool reuse (splitting, coalescing, and partial overlaps) and `find_cached`.
    #[test]
    fn timed_index_snapshots_match_sequential_under_pool_reuse() {
        let mut alloc = crate::tensor::DramAlloc::new(&tt_isa::dram::Dram::FULL);
        alloc.start_log();
        alloc.start_pool();
        let n = alloc.channel_count();
        let a = alloc.alloc(n).unwrap();
        let b = alloc.alloc(2 * n).unwrap();
        let c = alloc.alloc(n).unwrap();
        assert!(alloc.give_to_pool(&a) && alloc.give_to_pool(&b));
        // Coalesced over `a` + `b`.
        let d = alloc.alloc(3 * n).unwrap();
        assert!(alloc.give_to_pool(&d));
        // Split back into smaller allocations over `d`.
        let e = alloc.alloc(n).unwrap();
        let f = alloc.alloc(n).unwrap();
        assert!(alloc.give_to_pool(&c));
        let g = alloc.alloc(2 * n).unwrap();
        let _keep = (e, f, g);
        let log = alloc.take_log();
        let timed = TimedIndex::build(&log);

        // Collect all probe points: bases, midpoints, ends, and out-of-bounds offsets.
        let mut probes: Vec<(u32, u32)> = vec![(0, 0), (0, u32::MAX), (99, 0)];
        for p in &log {
            for (ch, base, bytes) in p.extents() {
                let ch = u32::from(ch);
                probes.push((ch, base.saturating_sub(16) as u32));
                probes.push((ch, base as u32));
                probes.push((ch, (base + 64) as u32));
                probes.push((ch, (base + bytes - 1) as u32));
                probes.push((ch, (base + bytes) as u32));
            }
        }

        let mut seq = Index::default();
        for l in 0..=log.len() {
            seq.extend(&log[..l]);
            let snap = timed.snapshot_at(l);
            let mut cache = [None; 16];
            for &(ch, off) in &probes {
                let want = seq.locate(ch, off);
                assert_eq!(snap.locate(ch, off), want, "L={l} ch={ch} off={off:#x}");
                assert_eq!(
                    snap.find_cached(ch, off, &mut cache),
                    want.map(|(t, tile, _)| (t, tile)),
                    "cached L={l} ch={ch} off={off:#x}"
                );
            }
        }
    }

    fn make_test_op_one(
        label: &'static str,
        what: &'static str,
        range: std::ops::Range<usize>,
        allocs: usize,
        shape: u64,
    ) -> crate::trace::OpRecord {
        make_test_op(
            label,
            what,
            std::iter::once(range).collect::<Vec<_>>(),
            allocs,
            shape,
        )
    }

    fn make_test_op(
        label: &'static str,
        what: &'static str,
        entries: impl Into<Vec<std::ops::Range<usize>>>,
        allocs: usize,
        shape: u64,
    ) -> crate::trace::OpRecord {
        crate::trace::OpRecord {
            what,
            label,
            section: "",
            sections_crossed: 0,
            entries: entries.into(),
            barrier: true,
            stamps: [0; crate::profile_mode::DETAILS],
            stamps_over: [0; crate::profile_mode::DETAILS],
            bytes: Default::default(),
            unit_bytes: Vec::new(),
            ahead: Vec::new(),
            ahead_waits: Vec::new(),
            l1_top: tt_isa::l1::DATA.base + 4096,
            l1_need: tt_isa::l1::DATA.base + 4096,
            shape,
            allocs,
            writes_unread: Vec::new(),
            programs: Vec::new(),
            distinct: [0; 2],
            reuse: Default::default(),
            traffic: Default::default(),
            made_by: Vec::new(),
            products: Vec::new(),
            desc: std::sync::Arc::new(crate::graph::OpDesc::test()),
            cost: Default::default(),
        }
    }

    fn make_test_capture(
        units: Vec<UnitCapture>,
        ops: Vec<crate::trace::OpRecord>,
        freed: Vec<Placement>,
        pooled: Vec<Placement>,
    ) -> Capture {
        Capture {
            epoch: 0,
            serial: 0,
            barriers_base: 0,
            barriers: 0,
            barrier_ops: 0,
            units,
            freed,
            ops,
            failed: None,
            measured: Default::default(),
            weight_anchor: None,
            weight_units: 0,
            unit_anchors: Vec::new(),
            written: Vec::new(),
            region_base: None,
            applied: None,
            plan_mismatch: None,
            planned: false,
            plan_pass: false,
            plan_key: None,
            discard_if_planned: false,
            index: Default::default(),
            reuse: false,
            pooled,
            pool: Default::default(),
            within: false,
        }
    }

    fn assert_same_graph(a: &Graph, b: &Graph, what: &str) {
        assert_eq!(a.unattributed, b.unattributed, "{what}: unattributed");
        assert_eq!(a.ops.len(), b.ops.len(), "{what}: ops len");
        for (k, (oa, ob)) in a.ops.iter().zip(&b.ops).enumerate() {
            assert_eq!(oa.label, ob.label, "{what}: op {k} label");
            assert_eq!(oa.what, ob.what, "{what}: op {k} what");
            assert_eq!(oa.signature, ob.signature, "{what}: op {k} signature");
            assert_eq!(oa.l1_top, ob.l1_top, "{what}: op {k} l1_top");
            assert_eq!(oa.l1_need, ob.l1_need, "{what}: op {k} l1_need");
            assert_eq!(oa.tensors, ob.tensors, "{what}: op {k} tensors");
            assert_eq!(oa.external, ob.external, "{what}: op {k} external");
        }
        assert_eq!(a.tensors.len(), b.tensors.len(), "{what}: tensors len");
        for (t, (ta, tb)) in a.tensors.iter().zip(&b.tensors).enumerate() {
            assert_eq!(ta.tiles, tb.tiles, "{what}: tensor {t} tiles");
            assert_eq!(
                ta.slot_bytes, tb.slot_bytes,
                "{what}: tensor {t} slot_bytes"
            );
            assert_eq!(ta.internal, tb.internal, "{what}: tensor {t} internal");
            assert_eq!(ta.agent, tb.agent, "{what}: tensor {t} agent");
            assert_eq!(ta.uses, tb.uses, "{what}: tensor {t} uses");
        }
    }

    /// Parallel `Graph::from_capture_as_threads` (4 threads) matches sequential (1 thread) with
    /// pool reuse, `PAIR_CALL` sections, `by_owner = true` holes and ahead ranges, external moves,
    /// and an agent op.
    #[test]
    fn parallel_from_capture_matches_sequential_with_reuse_and_by_owner() {
        let mut alloc = crate::tensor::DramAlloc::new(&tt_isa::dram::Dram::FULL);
        let ext = alloc.alloc(alloc.channel_count()).unwrap();
        alloc.start_log();
        alloc.start_pool();
        let n = alloc.channel_count();
        let t0 = alloc.alloc(n).unwrap();
        let t1 = alloc.alloc(n).unwrap();
        assert!(alloc.give_to_pool(&t0));
        // `t2` reuses `t0`'s GDDR slots.
        let t2 = alloc.alloc(n).unwrap();
        let t3 = alloc.alloc(n).unwrap();
        let log = alloc.take_log();
        let addr = |p: &Placement| {
            let (c, base, _) = p.extents().next().unwrap();
            (u32::from(c), base as u32)
        };
        let (ec, eo) = addr(&ext);
        let (c0, o0) = addr(&t0);
        let (c1, o1) = addr(&t1);
        let (c2, o2) = addr(&t2);
        let (c3, o3) = addr(&t3);
        assert_eq!((c0, o0), (c2, o2), "t2 reuses t0's slots");

        let read = |c: u32, o: u32| [op::READ, c, 0, o, 0x4_0000, SLOT as u32, 0, 0];
        let write = |c: u32, o: u32| [op::WRITE, c, 0, o, 0x4_0000, SLOT as u32, 0, 0];
        let wait = [op::WAIT, 0, 0, 0, 0, 0, 0, 0];

        // Unit 0: op 0 writes t0 (and holds op 2's moved-ahead read of ext inside its range),
        // op 1 reads t0 + writes t1 via PAIR_CALL, op 2 reads t1 + writes t2 (after reuse),
        // op 3 reads t2 + writes t3 (with agent touching t3).
        let u0 = UnitCapture {
            stream: vec![
                write(c0, o0),
                read(ec, eo), // op 2's ahead range sitting inside op 0's entries
                wait,
                [op::PAIR_CALL, 0, 0, 0, 0, 0, 0, 0],
                read(c1, o1),
                write(c2, o2),
                read(c2, o2),
                write(c3, o3),
            ],
            pair_calls: vec![3],
            sections: vec![1, 1],
            pending_sections: vec![vec![read(c0, o0)], vec![write(c1, o1)]],
            ..Default::default()
        };
        let u1 = UnitCapture {
            stream: vec![wait, read(c0, o0), read(c1, o1), read(c2, o2)],
            ..Default::default()
        };
        let mut op0 = make_test_op("l0", "w0", vec![0..3, 0..1], 1, 1);
        let op1 = make_test_op("l1", "w1", vec![3..4, 1..2], 2, 2);
        let mut op2 = make_test_op("l2", "w2", vec![4..6, 2..3], 3, 3);
        op2.ahead.push((0, 1..2)); // moved inside op0 on unit 0
        let mut op3 = make_test_op("l3", "w3", vec![6..8, 3..4], 4, 4);
        let mut desc = crate::graph::OpDesc::test();
        desc.agent = Some("e1");
        desc.writes.push(crate::graph::Declared::of(&t3));
        op3.desc = std::sync::Arc::new(desc);
        op0.label = "head";

        let c = make_test_capture(
            vec![u0, u1],
            vec![op0, op1, op2, op3],
            vec![t1.clone()],
            vec![t0.clone()],
        );

        // Verify signatures match format! reference.
        let sigs = signatures(&c);
        assert_eq!(sigs[0], "head|w0|[3, 1]");
        assert_eq!(sigs[1], "l1|w1|[3, 1]"); // 1 PAIR_CALL + 2 section entries on u0

        for by_owner in [false, true] {
            let g1 = Graph::from_capture_as_threads(&c, &log, by_owner, 1);
            let g4 = Graph::from_capture_as_threads(&c, &log, by_owner, 4);
            assert_same_graph(&g1, &g4, &format!("by_owner={by_owner}"));
            // Internal: t0 (pooled) and t1 (freed) are internal; t2 and t3 are not.
            assert!(g4.tensors[0].internal && g4.tensors[1].internal);
            assert!(!g4.tensors[2].internal && !g4.tensors[3].internal);
            // Reuse: op 0/1 touch t0; op 2/3 touch t2 at the same GDDR offset.
            assert_eq!(
                g4.tensors[0].uses.iter().map(|u| u.op).collect::<Vec<_>>(),
                [0, 1]
            );
            assert_eq!(
                g4.tensors[2].uses.iter().map(|u| u.op).collect::<Vec<_>>(),
                [2, 3]
            );
            // Agent mark on t3 only.
            assert!(!g4.tensors[0].agent && g4.tensors[3].agent);
            // External read of `ext` moves from op 0 (stream order) to op 2 (by_owner).
            if by_owner {
                assert_eq!(g4.ops[0].external[0], 0);
                assert_eq!(g4.ops[2].external[0], SLOT);
            } else {
                assert_eq!(g4.ops[0].external[0], SLOT);
                assert_eq!(g4.ops[2].external[0], 0);
            }
        }
    }

    /// Lean `Applied::verify` matches full-graph verification across clean planned captures, pool
    /// reuse of resident slots by non-resident tensors, leaked resident/dropped moves (including
    /// inside `PAIR_CALL`), and multi-thread chunking.
    #[test]
    fn lean_verify_matches_full_graph_with_reuse_and_dropped() {
        let mut alloc = crate::tensor::DramAlloc::new(&tt_isa::dram::Dram::FULL);
        alloc.start_log();
        alloc.start_pool();
        let n = alloc.channel_count();
        let t0 = alloc.alloc(n).unwrap(); // resident
        let t1 = alloc.alloc(n).unwrap(); // dropped (never read)
        assert!(alloc.give_to_pool(&t0));
        let t2 = alloc.alloc(n).unwrap(); // non-resident output reusing t0's GDDR slots!
        let log = alloc.take_log();
        let addr = |p: &Placement| {
            let (c, base, _) = p.extents().next().unwrap();
            (u32::from(c), base as u32)
        };
        let (c0, o0) = addr(&t0);
        let (c1, o1) = addr(&t1);
        let (c2, o2) = addr(&t2);
        assert_eq!((c0, o0), (c2, o2), "t2 reuses t0's slots");

        let read = |c: u32, o: u32| [op::READ, c, 0, o, 0x4_0000, SLOT as u32, 0, 0];
        let write = |c: u32, o: u32| [op::WRITE, c, 0, o, 0x4_0000, SLOT as u32, 0, 0];
        let l1_op = [op::WRITE_L1, 1, 2, 0x4_0000, 0x4_0000, SLOT as u32, 0, 0];

        // Plan pass: op 0 writes t0 and t1; op 1 reads t0; op 2 writes t2 (output); op 3 reads t2.
        let plan_cap = make_test_capture(
            vec![UnitCapture {
                stream: vec![
                    write(c0, o0),
                    write(c1, o1),
                    read(c0, o0),
                    write(c2, o2),
                    read(c2, o2),
                ],
                ..Default::default()
            }],
            vec![
                make_test_op_one("a", "w", 0..2, 2, 10),
                make_test_op_one("b", "r", 2..3, 2, 20),
                make_test_op_one("c", "w", 3..4, 3, 30),
                make_test_op_one("d", "r", 4..5, 3, 40),
            ],
            vec![t1.clone()],
            vec![t0.clone()],
        );
        let g = Graph::from_capture(&plan_cap, &log);
        let plan = Plan::make_rows(&g, 96 << 10, Rows::Held(2), |_, u| u.plain);
        assert!(matches!(plan.place[0], Place::Resident { .. }));
        assert!(plan.dropped.contains(&1));
        assert_eq!(plan.place[2], Place::Gddr(Reason::Output));
        let applied = Applied::new(
            g,
            plan,
            vec![10, 20, 30, 40],
            tt_isa::l1::DATA.end - (96 << 10),
            vec![(1, 2)],
        )
        .unwrap();

        let reference_verify = |c: &Capture| -> Result<(), String> {
            let gg = Graph::from_capture(c, &log);
            if let Some(t) = applied
                .plan
                .resident()
                .chain(applied.plan.dropped.iter().copied())
                .find(|&t| !gg.tensors[t].uses.is_empty())
            {
                return Err(format!(
                    "resident tensor {t} still moves through GDDR, at op {}",
                    gg.tensors[t].uses[0].op
                ));
            }
            Ok(())
        };

        // 1) Clean planned capture: t0/t1 moves replaced by L1; t2 still moves through GDDR at the
        //    SAME address t0 used to occupy, after t2 overwrote t0 -> must pass.
        let clean = make_test_capture(
            vec![UnitCapture {
                stream: vec![l1_op, l1_op, write(c2, o2), read(c2, o2)],
                ..Default::default()
            }],
            vec![
                make_test_op_one("a", "w", 0..1, 2, 10),
                make_test_op_one("b", "r", 1..2, 2, 20),
                make_test_op_one("c", "w", 2..3, 3, 30),
                make_test_op_one("d", "r", 3..4, 3, 40),
            ],
            vec![t1.clone()],
            vec![t0.clone()],
        );
        assert_eq!(applied.verify_threads(&clean, &log, 1), Ok(()));
        assert_eq!(applied.verify_threads(&clean, &log, 4), Ok(()));
        assert_eq!(reference_verify(&clean), Ok(()));

        // The same moves, and `t0` (resident) or `t1` (dropped) kept past the capture: its reader
        // would find what GDDR held before.
        let again = |freed: Vec<Placement>, pooled: Vec<Placement>, agent: Option<&Placement>| {
            let mut ops = vec![
                make_test_op_one("a", "w", 0..1, 2, 10),
                make_test_op_one("b", "r", 1..2, 2, 20),
                make_test_op_one("c", "w", 2..3, 3, 30),
                make_test_op_one("d", "r", 3..4, 3, 40),
            ];
            if let Some(p) = agent {
                let mut desc = crate::graph::OpDesc::test();
                desc.agent = Some("e1");
                desc.reads.push(crate::graph::Declared::of(p));
                ops[1].desc = std::sync::Arc::new(desc);
            }
            let unit = UnitCapture {
                stream: vec![l1_op, l1_op, write(c2, o2), read(c2, o2)],
                ..Default::default()
            };
            let c = make_test_capture(vec![unit], ops, freed, pooled);
            applied.verify_threads(&c, &log, 1)
        };
        let (f, p) = (vec![t1.clone()], vec![t0.clone()]);
        assert_eq!(
            again(f.clone(), p.clone(), None),
            Ok(()),
            "as the clean one"
        );
        let outlives = |t: usize| {
            Err(format!(
                "tensor {t}, never in GDDR by the plan, outlives the capture"
            ))
        };
        assert_eq!(again(f.clone(), vec![], None), outlives(0));
        assert_eq!(again(vec![], p.clone(), None), outlives(1));
        // Or read by the other card's E1 while the capture runs.
        let sent = |t: usize| {
            Err(format!(
                "tensor {t}, never in GDDR by the plan, is moved by e1 at op 1"
            ))
        };
        assert_eq!(again(f.clone(), p.clone(), Some(&t0)), sent(0));
        assert_eq!(again(f, p, Some(&t1)), sent(1));

        // 2) Dropped tensor t1 leaks at op 0, resident tensor t0 leaks at op 1 via PAIR_CALL:
        //    resident() comes before dropped, so t0 at op 1 must be reported.
        let both_leak = make_test_capture(
            vec![UnitCapture {
                stream: vec![
                    write(c1, o1),
                    [op::PAIR_CALL, 0, 0, 0, 0, 0, 0, 0],
                    write(c2, o2),
                    read(c2, o2),
                ],
                pair_calls: vec![1],
                sections: vec![1, 0],
                pending_sections: vec![vec![read(c0, o0)], vec![]],
                ..Default::default()
            }],
            vec![
                make_test_op_one("a", "w", 0..1, 2, 10),
                make_test_op_one("b", "r", 1..2, 2, 20),
                make_test_op_one("c", "w", 2..3, 3, 30),
                make_test_op_one("d", "r", 3..4, 3, 40),
            ],
            vec![t1.clone()],
            vec![t0.clone()],
        );
        let want_err = reference_verify(&both_leak);
        assert_eq!(
            want_err,
            Err("resident tensor 0 still moves through GDDR, at op 1".into())
        );
        assert_eq!(applied.verify_threads(&both_leak, &log, 1), want_err);
        assert_eq!(applied.verify_threads(&both_leak, &log, 4), want_err);

        // 3) Only dropped tensor t1 leaks at op 2 (still live at allocs=3): reported.
        let dropped_leak = make_test_capture(
            vec![UnitCapture {
                stream: vec![l1_op, l1_op, write(c1, o1), read(c2, o2)],
                ..Default::default()
            }],
            vec![
                make_test_op_one("a", "w", 0..1, 2, 10),
                make_test_op_one("b", "r", 1..2, 2, 20),
                make_test_op_one("c", "w", 2..3, 3, 30),
                make_test_op_one("d", "r", 3..4, 3, 40),
            ],
            vec![t1.clone()],
            vec![t0.clone()],
        );
        let want_err = reference_verify(&dropped_leak);
        assert_eq!(
            want_err,
            Err("resident tensor 1 still moves through GDDR, at op 2".into())
        );
        assert_eq!(applied.verify_threads(&dropped_leak, &log, 1), want_err);
        assert_eq!(applied.verify_threads(&dropped_leak, &log, 4), want_err);
    }

    /// `Applied::check_op` skips already-verified `allocs` prefixes within one capture, catches
    /// newly allocated mismatches, and re-checks from 0 when reused on a new capture or cloned.
    #[test]
    fn check_op_incremental_allocs_and_reuse_across_captures() {
        use crate::tensor::Step;

        let mut alloc = crate::tensor::DramAlloc::new(&tt_isa::dram::Dram::FULL);
        alloc.start_log();
        let n = alloc.channel_count();
        let t0 = alloc.alloc(n).unwrap();
        let t1 = alloc.alloc(2 * n).unwrap();
        let log = alloc.take_log();
        let addr = |p: &Placement| {
            let (c, base, _) = p.extents().next().unwrap();
            (u32::from(c), base as u32)
        };
        let (c0, o0) = addr(&t0);
        let (c1, o1) = addr(&t1);
        let w0 = [op::WRITE, c0, 0, o0, 0x4_0000, SLOT as u32, 0, 0];
        let r0 = [op::READ, c0, 0, o0, 0x4_0000, SLOT as u32, 0, 0];
        let w1 = [op::WRITE, c1, 0, o1, 0x4_0000, SLOT as u32, 0, 0];

        let plan_cap = make_test_capture(
            vec![UnitCapture {
                stream: vec![w0, r0, w1],
                ..Default::default()
            }],
            vec![
                make_test_op_one("a", "w", 0..1, 1, 1),
                make_test_op_one("b", "rw", 1..3, 2, 2),
            ],
            vec![t0.clone()],
            vec![],
        );
        let g = Graph::from_capture(&plan_cap, &log);
        let plan = Plan::make_rows(&g, 96 << 10, Rows::Held(2), |_, u| u.plain);
        let applied = Applied::new(
            g,
            plan,
            vec![1, 2],
            tt_isa::l1::DATA.end - (96 << 10),
            vec![(1, 2)],
        )
        .unwrap();

        let step = |entries: Vec<[u32; 8]>| {
            vec![vec![Step::List {
                what: "test",
                entries,
            }]]
        };

        // First capture: op 0 with log[..1], then op 1 with log[..2].
        let mut idx = Index::default();
        idx.extend(&log[..1]);
        applied
            .check_op(&idx, &log[..1], 0, &step(vec![w0]))
            .unwrap();
        idx.extend(&log[..2]);
        applied
            .check_op(&idx, &log[..2], 1, &step(vec![r0, w1]))
            .unwrap();

        // New allocation mismatch at op 1 (wrong tiles on tensor 1) must be caught.
        let bad_t1 = alloc.alloc(n).unwrap(); // n tiles instead of 2*n
        let bad_log = vec![log[0].clone(), bad_t1];
        let mut bad_idx = Index::default();
        bad_idx.extend(&bad_log);
        let err = applied
            .check_op(&bad_idx, &bad_log, 1, &step(vec![r0, w1]))
            .unwrap_err();
        assert_eq!(err, "op 1: tensor 1 is not the plan's");

        // Reusing the same `Applied` on a new capture starting at k = 0 with a bad tensor 0
        // must re-check from 0 and reject it.
        let bad_t0 = alloc.alloc(2 * n).unwrap();
        let bad_first = vec![bad_t0];
        let mut bad_idx0 = Index::default();
        bad_idx0.extend(&bad_first);
        let err = applied
            .check_op(&bad_idx0, &bad_first, 0, &step(vec![w0]))
            .unwrap_err();
        assert_eq!(err, "op 0: tensor 0 is not the plan's");

        // Cloning resets the cached prefix.
        let cloned = applied.clone();
        assert_eq!(
            cloned
                .check_op(&bad_idx0, &bad_first, 0, &step(vec![w0]))
                .unwrap_err(),
            "op 0: tensor 0 is not the plan's"
        );
    }
}
