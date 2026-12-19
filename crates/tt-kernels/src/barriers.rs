//! Which of a capture's barriers its data needs (`docs/guide/traced-execution.md`): a host-only
//! analysis of the captured streams, made as a capture ends.
//!
//! Every captured op ends in a barrier its units arrive at, and every unit that runs the next op
//! waits for it first, so a trace's ops run totally ordered. What actually orders them is data:
//! an op on one unit that reads (or overwrites) what an op on another unit wrote (or still reads).
//! This reads each op's moves off the streams, as the movers expand them, and finds for each
//! (op, unit) the other units' ops it must follow:
//!
//! - **GDDR**, byte ranges a channel: a plain or expanded `READ`, `READ_TRANSPOSED`,
//!   `READ_BROADCAST_COL` or `WRITE`. A record whose rows the card picks from indices in L1
//!   (`SELECT_ROWS`, `SCATTER_ROWS`) touches every row its index could name.
//! - **Another tile's L1**: `WRITE_L1`, `WRITE_L1_MCAST` (each of the session's units in its
//!   rectangle) and `READ_L1`, the planned residency's moves.
//! - **NoC #1's routers**, those a `WRITE_L1_MCAST` passes: two units' multicasts that share one
//!   are ordered whatever they carry, since both in flight can jam the card's NoC
//!   (`tt_isa::noc::multicast`, `PATH_RESERVE`). Within one op nothing orders them.
//! - **Anything else** that is not one of the mover's tile-local entries (a host transfer, an op
//!   this analysis does not know) is a dependency on every unit, both ways.
//!
//! A unit's own L1 outside those ranges (its slots, rings, descriptors, the program cache) is its
//! own: one unit's entries run in stream order, so it needs no barrier. The lists a product reads
//! ahead (`OpRecord::ahead`) are its op's.
//!
//! Two rules keep agents the streams do not show from being pruned past:
//!
//! - **Credit words** ([`CreditWord`]): every one of the tile's fixed op-level credit words
//!   (`tt_isa::dm::CREDITS`) is classed as the session's (its units credit and wait on it) or an
//!   outside agent's (the mesh's E1s ring or count it). A `CREDIT` or `WAIT_CREDIT` of an agent's
//!   word is a dependency on every unit, both ways. A word left unclassed does not compile.
//! - **Declared tensors** (`graph::OpDesc`, each tensor with its GDDR extents): a tensor an op
//!   declares but none of its moves reaches is moved by something else (an E1, the host), so that
//!   op is a dependency on every unit, both ways. Tensors a planned capture's residency plan moved
//!   into L1 are not checked (their moves are rewritten into L1: the L1 half, in the roadmap).
//!
//! From the dependencies, each barrier is classed ([`Class`]): **unneeded** where no unit of the
//! next op depends on another unit's op since the last barrier kept (the barriers are kept
//! greedily, which keeps the fewest: if ops `g..k` need none between them, any run inside does
//! not either); **sparse** where each unit of the next op depends on some, not all, of the units
//! since; **full** otherwise.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};

use tt_isa::dm::{op, record};

use crate::trace::Capture;

/// An address space a move touches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Space {
    /// A GDDR channel.
    Gddr(u8),
    /// A unit's L1.
    L1(u16),
    /// NoC #1's routers, a byte each ([`tt_isa::noc::multicast::Tree::routers`]): a multicast
    /// writes those its tree passes, so two units' that share one are ordered, whatever they
    /// carry. In flight at once they can jam the NoC (`noc::multicast`, `PATH_RESERVE`). As a move
    /// is read, before its unit is known, the rectangle ([`tt_isa::dm::mcast_corners`]) in place
    /// of the routers ([`route_multicasts`]).
    Routers,
}

/// One move's footprint.
#[derive(Clone, Copy, Debug)]
enum Access {
    Range {
        space: Space,
        lo: u64,
        hi: u64,
        write: bool,
    },
    /// Anything: a dependency on every unit both ways.
    Unknown,
}

/// Entries that touch nothing another unit can see.
fn local(head: u32) -> bool {
    matches!(
        head,
        op::PAIR
            | op::CB
            | op::SHARED
            | op::RELEASED
            | op::COPY_WORDS
            | op::COPY_HALFWORDS
            | op::FILL_HALFWORDS
            | op::CHECK_FLAGS
            | op::COMPACT
            | op::INDEX_PICK
            | op::FILL
            | op::KERNEL
            | op::WAIT
            | op::BARRIER
            | op::POKE
            | op::LAUNCH
            | op::KERNEL_WAIT
            | op::TILIZE
            | op::UNTILIZE
            | op::WAIT_CREDIT
    ) || head == record::POKE_RUN
}

/// Who signals and waits on one of the tile's fixed op-level credit words
/// (`tt_isa::dm::credit_word`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CreditWord {
    /// The session's units credit it and wait on it, within an op (operand reuse's and
    /// multicast's counts, `crate::tile_op::reuse`): one unit's L1 word like any other.
    Session,
    /// An agent outside the session's movers rings it or counts in it (the mesh's E1s,
    /// [`crate::mesh::BELL`] and [`crate::mesh::ARRIVED`]): what it orders, the streams do not
    /// show.
    Agent,
}

/// Credit word `i`'s owner. Every word below `tt_isa::dm::CREDIT_WORDS` must be named here: one
/// that is not fails to compile (the assertion below), so a new word is classed before it is used.
pub const fn credit_word_owner(i: u32) -> CreditWord {
    use crate::tile_op::reuse::{FREED, FREED_B, READY, READY_B};
    if i == READY
        || i == FREED[0]
        || i == FREED[1]
        || i == READY_B
        || i == FREED_B[0]
        || i == FREED_B[1]
    {
        CreditWord::Session
    } else if i == crate::mesh::BELL || i == crate::mesh::ARRIVED {
        CreditWord::Agent
    } else {
        panic!("a credit word no owner is named for")
    }
}

const _: () = {
    let mut i = 0;
    while i < tt_isa::dm::CREDIT_WORDS {
        credit_word_owner(i);
        i += 1;
    }
};

/// The owner of the fixed credit word at L1 address `at`, `None` for any other address (a
/// channel's word in an op's own L1, `l1::Kind::Credit`, which is the session's).
fn credit_owner_at(at: u32) -> Option<CreditWord> {
    let at = u64::from(at);
    if !(tt_isa::dm::CREDITS..tt_isa::dm::CREDITS_END).contains(&at) {
        return None;
    }
    let i = ((at - tt_isa::dm::CREDITS) / 16) as u32;
    let owner = credit_word_owner(i);
    if owner == CreditWord::Agent && MESH_WORDS_LOCAL.load(std::sync::atomic::Ordering::Relaxed) {
        return Some(CreditWord::Session);
    }
    Some(owner)
}

/// Does `w` signal or wait for an outside agent ([`CreditWord::Agent`])?
fn signals_agent(w: [u32; 8]) -> bool {
    let at = match w[0] {
        op::CREDIT => w[3],
        op::WAIT_CREDIT => w[1],
        _ => return false,
    };
    credit_owner_at(at) == Some(CreditWord::Agent)
}

/// The footprint of one plain (or expanded) move `w` by a unit, `units` the session's coordinates.
fn access(w: [u32; 8], units: &[(u8, u8)], out: &mut Vec<Access>) {
    let unit_at = |x: u32, y: u32| {
        units
            .iter()
            .position(|&(ux, uy)| (ux as u32, uy as u32) == (x, y))
            .map(|u| u as u16)
    };
    // The mesh's exchange (`crate::mesh`): a `CREDIT` of its bell lets the card's E1 read the
    // sent tensors, and a `WAIT_CREDIT` (or `CREDIT`) of its arrival word stands for the other
    // card's E1 having written the received ones -- GDDR moves no entry here names. Both order
    // against every unit, both ways: pruned, the bell rang before the other units had written
    // what it sends, and the op after read before the data had come (`silicon_tp_gather`, run
    // `1795981347`; `step291`'s `a_traced_chain_of_gathers_replays_with_a_card_behind`). Any
    // word an outside agent owns is classed so ([`credit_word_owner`]), not the mesh's alone.
    if signals_agent(w) {
        out.push(Access::Unknown);
        return;
    }
    match w[0] {
        op::READ | op::READ_TRANSPOSED | op::READ_BROADCAST_COL | op::WRITE => {
            let (lo, len) = (u64::from(w[3]), u64::from(w[5]));
            out.push(Access::Range {
                space: Space::Gddr(w[1] as u8),
                lo,
                hi: lo + len,
                write: w[0] == op::WRITE,
            });
        }
        op::READ_L1 | op::WRITE_L1 => {
            let Some(u) = unit_at(w[1], w[2]) else {
                out.push(Access::Unknown);
                return;
            };
            let (lo, len) = (u64::from(w[3]), u64::from(w[5]));
            out.push(Access::Range {
                space: Space::L1(u),
                lo,
                hi: lo + len,
                write: w[0] == op::WRITE_L1,
            });
        }
        // A credit writes one word of the peer's L1.
        op::CREDIT => {
            let Some(u) = unit_at(w[1], w[2]) else {
                out.push(Access::Unknown);
                return;
            };
            out.push(Access::Range {
                space: Space::L1(u),
                lo: u64::from(w[3]),
                hi: u64::from(w[3]) + 4,
                write: true,
            });
        }
        op::WRITE_L1_MCAST => {
            let c = w[1];
            let (x0, y0, x1, y1) = (c & 0xff, (c >> 8) & 0xff, (c >> 16) & 0xff, c >> 24);
            let (lo, len) = (u64::from(w[3]), u64::from(w[5]));
            out.push(Access::Range {
                space: Space::Routers,
                lo: u64::from(c),
                hi: u64::from(c) + 1,
                write: true,
            });
            for (u, &(x, y)) in units.iter().enumerate() {
                let (x, y) = (x as u32, y as u32);
                if (x0..=x1).contains(&x) && (y0..=y1).contains(&y) {
                    out.push(Access::Range {
                        space: Space::L1(u as u16),
                        lo,
                        hi: lo + len,
                        write: true,
                    });
                }
            }
        }
        h if local(h) => {}
        _ => out.push(Access::Unknown),
    }
}

/// Unit tile `from`'s multicasts in `accs`, each a rectangle until now, as the routers it passes.
fn route_multicasts(accs: &mut Vec<Access>, from: (u8, u8)) {
    use tt_isa::noc::{multicast::Tree, niu::Niu};
    let mut rects = BTreeSet::new();
    accs.retain(|a| match *a {
        Access::Range {
            space: Space::Routers,
            lo,
            ..
        } => {
            rects.insert(lo as u32);
            false
        }
        _ => true,
    });
    for c in rects {
        let [x0, y0, x1, y1] = c.to_le_bytes();
        let tree = Tree::new(from, (x0, y0), (x1, y1), Niu::Noc1);
        accs.extend(tree.routers().map(|r| Access::Range {
            space: Space::Routers,
            lo: u64::from(r),
            hi: u64::from(r) + 1,
            write: true,
        }));
    }
}

/// The footprint of the entries `entries` (a list, a stream range or a section).
fn accesses(entries: &[[u32; 8]], units: &[(u8, u8)], out: &mut Vec<Access>) {
    let mut i = 0;
    while i < entries.len() {
        let head = entries[i];
        if head[0] == op::LOOP {
            let Ok((reps, delta_entries, body_len, _)) = tt_isa::dm::validate_loop(&entries[i..])
            else {
                out.push(Access::Unknown);
                return;
            };
            let total = 1 + delta_entries + body_len;
            let mut body = [[0u32; 8]; tt_isa::dm::TRACE_CHUNK_ENTRIES as usize];
            body[..body_len].copy_from_slice(&entries[i + 1 + delta_entries..i + total]);
            let deltas = &entries[i + 1..i + 1 + delta_entries];
            for iter in 0..reps {
                if iter > 0 {
                    for d in deltas {
                        for pair in d.chunks_exact(2) {
                            let (pos, step) = (pair[0], pair[1]);
                            if pos == 0 && step == 0 {
                                continue;
                            }
                            let (ei, wi) = tt_isa::dm::loop_delta_unpack(pos);
                            body[ei][wi] = body[ei][wi].wrapping_add(step);
                        }
                    }
                }
                accesses(&body[..body_len], units, out);
            }
            i += total;
            continue;
        }
        let n = record::len(head[0]).max(1);
        if record::is_record(head[0]) {
            let Some(rec) = entries.get(i..i + n) else {
                out.push(Access::Unknown);
                return;
            };
            if crate::trace::placed_by_index(head[0]) {
                indexed(rec, out);
            } else if head[0] != record::POKE_RUN
                && record::expand(rec, |w| {
                    access(w, units, out);
                    Ok(())
                })
                .is_err()
            {
                out.push(Access::Unknown);
            }
        } else {
            access(head, units, out);
        }
        i += n;
    }
}

/// The tile rows at each end of a table that bound its channels' extents ([`indexed`]): at least
/// the longest period of the channels a tile row touches (8, a chip's channels).
const EDGE_TILE_ROWS: u32 = 16;

/// A record whose rows come from indices in L1: every row its index could name, as one range a
/// channel (from its lowest byte to its highest). A row's bytes lie between its tile row's first
/// and last rows', so those two a tile row are enough to find each channel's extent. A
/// `GATHER_INDEXED`'s blocks of `B` lie in order along each channel, so its first and last index's
/// reads bound every one's.
///
/// Of a table's tile rows only the first and last [`EDGE_TILE_ROWS`] are taken: a channel's
/// addresses grow with the tile row (these records read interleaved tables only, tile `t` at slot
/// `t / n` of channel `t % n`; one laid by column is refused, `error::LAYOUT`), and which channels
/// a tile row touches repeats every `n / gcd(ct, n)` tile rows, at most 8; so each channel's first
/// touch is among the first tile rows and its last among the last. Every tile row was taken: a
/// chunk's row select from Qwen4's 248,320-row table expanded each record ~15,500 times, 17 s of
/// one capture's analysis (run `1796696684`).
fn indexed(rec: &[[u32; 8]], out: &mut Vec<Access>) {
    // A `GATHER_INDEXED` with skipped blocks (word 5 of its sixth row, `skip`) reads blocks
    // `0..skip` only, and nothing for any index past them: sampled over those.
    let bound = match rec[0][0] {
        record::GATHER_INDEXED => rec
            .get(5)
            .map_or(1, |w| match w[5] {
                0 => w[3],
                skip => skip.min(w[3]),
            })
            .max(1),
        _ => rec[0][3].max(1),
    };
    let mut extent: BTreeMap<u8, (u64, u64, bool)> = BTreeMap::new();
    let mut ok = true;
    // A dense table's tile row holds fewer indices than 32: as many as its slots do rows.
    let a_row = record::indices_a_tile_row(rec[0][0], rec[0][7]);
    let tile_rows = bound.div_ceil(a_row);
    let edge = EDGE_TILE_ROWS;
    let sampled = match rec[0][0] {
        record::GATHER_INDEXED => 0..tile_rows,
        _ if tile_rows <= 2 * edge => 0..tile_rows,
        _ => 0..2 * edge,
    };
    let tile_row = |i: u32| match i < edge || tile_rows <= 2 * edge {
        true => i,
        false => tile_rows - 2 * edge + i,
    };
    let rows = sampled
        .map(tile_row)
        .flat_map(|r| [a_row * r, (a_row * r + a_row - 1).min(bound - 1)]);
    for v in rows {
        let mut emit = |w: [u32; 8]| {
            if matches!(w[0], op::READ | op::WRITE) {
                let (lo, hi) = (u64::from(w[3]), u64::from(w[3]) + u64::from(w[5]));
                let e = extent
                    .entry(w[1] as u8)
                    .or_insert((lo, hi, w[0] == op::WRITE));
                e.0 = e.0.min(lo);
                e.1 = e.1.max(hi);
            }
            Ok(())
        };
        let r = if matches!(rec[0][0], record::SELECT_ROWS | record::GATHER_INDEXED) {
            record::expand_reads(rec, |_| v, &mut emit)
        } else {
            record::expand_writes(rec, |_| v, &mut emit)
        };
        if r.is_err() {
            ok = false;
            break;
        }
    }
    if !ok || extent.is_empty() {
        out.push(Access::Unknown);
        return;
    }
    for (c, (lo, hi, write)) in extent {
        out.push(Access::Range {
            space: Space::Gddr(c),
            lo,
            hi,
            write,
        });
    }
}

/// A barrier's class ([`Analysis::classes`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// No unit of the next op depends on another unit's op since the last barrier kept.
    Unneeded,
    /// Each unit of the next op depends on some of the units since the last barrier kept.
    Sparse,
    /// Some unit of the next op depends on every unit since the last barrier kept, or on what
    /// cannot be placed.
    Full,
}

/// Per-unit dependency list for one op: sorted `(unit, sorted (peer, dep_op))` pairs.
type OpDeps = Vec<(u16, Vec<(u16, u32)>)>;

/// What [`analyse`] found for one capture.
#[derive(Clone, Debug, Default)]
pub struct Analysis {
    /// Per op: its label, its first list's name and the units it ran on.
    pub ops: Vec<(&'static str, &'static str, Vec<u16>)>,
    /// Per op `k`, per unit `u` it ran on: the latest op of each other unit `p` it must follow
    /// by its own moves (sorted by `u`, and each inner slice sorted by `p`). Every op after a
    /// move that could not be placed must also follow what [`Analysis::floor`] names;
    /// [`Analysis::deps_of`] gives the two together.
    deps: Vec<OpDeps>,
    /// Per op `k`: the latest unplaced move before it, as an index into `floors`, if any.
    floor_of: Vec<Option<u32>>,
    /// Each unplaced move's floor: the latest op of every unit then ([`NONE`] for a unit that had
    /// run none), the unit that moved it at its own op. Kept once and named by the ops after it,
    /// not merged into each of their units' dependencies (merged, it was most
    /// of a two-card Qwen4 build's 78 s of `Dependencies`).
    floors: Vec<Vec<u32>>,
    /// Per op `k > 0`, the class of the barrier between op `k - 1` and op `k` (index `k - 1`).
    pub classes: Vec<Class>,
    /// Moves that could not be placed (each a dependency on everything).
    pub unknown: u64,
    /// Per op that declares a tensor none of its moves reaches (`graph::OpDesc`, an agent's
    /// work): its index and the tensor. Each such op is a dependency on everything.
    pub unseen: Vec<(usize, crate::graph::TensorId)>,
    /// Per op `k`, per unit `u` it ran on: whether op `k + 1`, on any unit (`u` too), touches
    /// nothing that op `k` wrote on `u` ([`unread`]). Where it does not, `u`'s writer need not
    /// drain before the next op starts: what F3 (the writer's drain off the critical path,
    /// `docs/learnings/failed-approaches.md`) could save. The last op's is `false`.
    pub unread: Vec<BTreeMap<u16, bool>>,
}

/// No op: a unit that had run none.
const NONE: u32 = u32::MAX;

impl Analysis {
    /// Op `k`'s dependencies, per unit it ran on: the latest op of each other unit it must follow,
    /// by its own moves and by every unplaced move before it.
    pub fn deps_of(&self, k: usize) -> BTreeMap<u16, BTreeMap<u16, u32>> {
        let mut out: BTreeMap<u16, BTreeMap<u16, u32>> = self.deps[k]
            .iter()
            .map(|(u, d)| (*u, d.iter().copied().collect()))
            .collect();
        if let Some(f) = self.floor_of[k] {
            let floor = &self.floors[f as usize];
            for (&u, d) in out.iter_mut() {
                for (p, &j) in floor.iter().enumerate() {
                    let p = p as u16;
                    if j != NONE && p != u {
                        let e = d.entry(p).or_insert(j);
                        *e = (*e).max(j);
                    }
                }
            }
        }
        out
    }

    /// Barriers of each class: `[unneeded, sparse, full]`.
    pub fn counts(&self) -> [usize; 3] {
        let mut n = [0; 3];
        for c in &self.classes {
            n[match c {
                Class::Unneeded => 0,
                Class::Sparse => 1,
                Class::Full => 2,
            }] += 1;
        }
        n
    }

    /// One line an op: index, label, what, units, the class of the barrier before it, and each
    /// unit's dependencies (`u<-p:j,p:j`), then whether the next op touches none of what each unit
    /// wrote (`u:1`, [`Analysis::unread`]).
    pub fn tsv(&self) -> String {
        let mut out = String::from("index\tlabel\twhat\tunits\tbefore\tdeps\tunread\n");
        for (k, (label, what, units)) in self.ops.iter().enumerate() {
            let deps = self.deps_of(k);
            let class = match k.checked_sub(1).map(|i| self.classes[i]) {
                None => "-",
                Some(Class::Unneeded) => "unneeded",
                Some(Class::Sparse) => "sparse",
                Some(Class::Full) => "full",
            };
            let units: Vec<String> = units.iter().map(|u| u.to_string()).collect();
            let deps: Vec<String> = deps
                .iter()
                .map(|(u, d)| {
                    let d: Vec<String> = d.iter().map(|(p, j)| format!("{p}:{j}")).collect();
                    format!("{u}<-{}", d.join(","))
                })
                .collect();
            let unread: Vec<String> = self
                .unread
                .get(k)
                .into_iter()
                .flatten()
                .map(|(u, &free)| format!("{u}:{}", free as u8))
                .collect();
            let _ = writeln!(
                out,
                "{k}\t{label}\t{what}\t{}\t{class}\t{}\t{}",
                units.join(","),
                deps.join(" "),
                unread.join(",")
            );
        }
        out
    }
}

/// Where `space` lives in a flat per-space array: GDDR channels from 0, the routers at 255, unit L1s
/// `256..512`.
#[inline]
fn space_index(space: Space) -> usize {
    match space {
        Space::Gddr(c) => usize::from(c),
        Space::Routers => 255,
        Space::L1(u) => 256 + usize::from(u),
    }
}

const MAX_SPACES: usize = 512;

/// Sort and merge overlapping or adjacent `[lo, hi)` intervals in place.
fn merge_intervals(ranges: &mut Vec<(u64, u64)>) {
    if ranges.len() < 2 {
        return;
    }
    ranges.sort_unstable();
    let mut out = 0usize;
    for i in 0..ranges.len() {
        let (lo, hi) = ranges[i];
        if out > 0 && lo <= ranges[out - 1].1 {
            ranges[out - 1].1 = ranges[out - 1].1.max(hi);
        } else {
            ranges[out] = (lo, hi);
            out += 1;
        }
    }
    ranges.truncate(out);
}

/// Whether `[lo, hi)` (`lo < hi`) overlaps any interval in sorted disjoint `tracked`.
#[inline]
fn overlaps_any(tracked: &[(u64, u64)], lo: u64, hi: u64) -> bool {
    let i = tracked.partition_point(|&(_, end)| end <= lo);
    i < tracked.len() && tracked[i].0 < hi
}

/// Flat per-unit dependency accumulator for a single `(op, unit)` (at most 256 units).
#[derive(Clone)]
struct DepAcc {
    mask: Units,
    vals: [u32; 256],
}

impl Default for DepAcc {
    fn default() -> Self {
        Self {
            mask: Units::default(),
            vals: [0; 256],
        }
    }
}

impl DepAcc {
    #[inline]
    fn clear(&mut self) {
        self.mask = Units::default();
    }

    #[inline]
    fn need(&mut self, p: u16, j: u32) {
        let idx = usize::from(p);
        if self.mask.contains(p) {
            if j > self.vals[idx] {
                self.vals[idx] = j;
            }
        } else {
            self.mask.insert(p);
            self.vals[idx] = j;
        }
    }
}

/// Dense reader table for segments read by 5 or more units (at most 256 units).
#[derive(Clone, Debug)]
struct ReaderMap {
    mask: Units,
    ops: [u32; 256],
}

impl PartialEq for ReaderMap {
    fn eq(&self, other: &Self) -> bool {
        self.mask == other.mask
            && self
                .mask
                .all(|u| self.ops[usize::from(u)] == other.ops[usize::from(u)])
    }
}

impl Eq for ReaderMap {}

/// Each unit's latest reader op on a segment since its last write. Canonical by cardinality
/// (`Empty` = 0, `Small` = 1..=4 sorted by unit, `Many` >= 5), so `PartialEq` is exact. `Many`
/// uses `Rc` copy-on-write so segment splits do not clone 1 KiB reader tables unnecessarily.
#[derive(Clone, Debug, Default)]
enum Readers {
    #[default]
    Empty,
    Small {
        len: u8,
        units: [u16; 4],
        ops: [u32; 4],
    },
    Many(Rc<ReaderMap>),
}

impl PartialEq for Readers {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Empty, Self::Empty) => true,
            (
                Self::Small {
                    len: l1,
                    units: u1,
                    ops: o1,
                },
                Self::Small {
                    len: l2,
                    units: u2,
                    ops: o2,
                },
            ) => {
                let n = usize::from(*l1);
                l1 == l2 && u1[..n] == u2[..n] && o1[..n] == o2[..n]
            }
            (Self::Many(a), Self::Many(b)) => Rc::ptr_eq(a, b) || a == b,
            _ => false,
        }
    }
}

impl Eq for Readers {}

impl Readers {
    #[inline]
    fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    #[inline]
    fn clear(&mut self) {
        *self = Self::Empty;
    }

    #[inline]
    fn has(&self, u: u16, k: u32) -> bool {
        match self {
            Self::Empty => false,
            Self::Small { len, units, ops } => {
                let n = usize::from(*len);
                for i in 0..n {
                    if units[i] == u {
                        return ops[i] == k;
                    }
                }
                false
            }
            Self::Many(m) => m.mask.contains(u) && m.ops[usize::from(u)] == k,
        }
    }

    #[inline]
    fn set(&mut self, u: u16, k: u32) {
        match self {
            Self::Empty => {
                *self = Self::Small {
                    len: 1,
                    units: [u, 0, 0, 0],
                    ops: [k, 0, 0, 0],
                };
            }
            Self::Small { len, units, ops } => {
                let n = usize::from(*len);
                let mut pos = n;
                for i in 0..n {
                    if units[i] == u {
                        ops[i] = k;
                        return;
                    }
                    if units[i] > u {
                        pos = i;
                        break;
                    }
                }
                if n < 4 {
                    for i in (pos..n).rev() {
                        units[i + 1] = units[i];
                        ops[i + 1] = ops[i];
                    }
                    units[pos] = u;
                    ops[pos] = k;
                    *len += 1;
                } else {
                    let mut map = ReaderMap {
                        mask: Units::default(),
                        ops: [0; 256],
                    };
                    for i in 0..4 {
                        map.mask.insert(units[i]);
                        map.ops[usize::from(units[i])] = ops[i];
                    }
                    map.mask.insert(u);
                    map.ops[usize::from(u)] = k;
                    *self = Self::Many(Rc::new(map));
                }
            }
            Self::Many(rc) => {
                if rc.mask.contains(u) && rc.ops[usize::from(u)] == k {
                    return;
                }
                let map = Rc::make_mut(rc);
                map.mask.insert(u);
                map.ops[usize::from(u)] = k;
            }
        }
    }

    #[inline]
    fn for_each(&self, mut f: impl FnMut(u16, u32)) {
        match self {
            Self::Empty => {}
            Self::Small { len, units, ops } => {
                for i in 0..usize::from(*len) {
                    f(units[i], ops[i]);
                }
            }
            Self::Many(m) => {
                m.mask.for_each(|u| f(u, m.ops[usize::from(u)]));
            }
        }
    }
}

/// A segment of an address space: the last writer and each unit's latest reader since.
#[derive(Clone, Debug, Default)]
struct Seg {
    end: u64,
    writer: Option<(u16, u32)>,
    readers: Readers,
}

impl Seg {
    #[inline]
    fn has_read(&self, u: u16, k: u32) -> bool {
        self.writer == Some((u, k)) || self.readers.has(u, k)
    }

    #[inline]
    fn same_state(&self, other: &Self) -> bool {
        self.writer == other.writer && self.readers == other.readers
    }
}

/// Tracked segments for one address space: only ranges some op writes are present (a range
/// nothing writes orders nothing). Seeded from maximal disjoint written intervals and kept
/// coalesced across writes and identical-state reads.
struct SpaceMemory {
    map: BTreeMap<u64, Seg>,
    scratch: Vec<(u64, u64)>,
}

impl SpaceMemory {
    fn from_intervals(intervals: &[(u64, u64)]) -> Self {
        let map = intervals
            .iter()
            .map(|&(lo, hi)| {
                (
                    lo,
                    Seg {
                        end: hi,
                        writer: None,
                        readers: Readers::Empty,
                    },
                )
            })
            .collect();
        Self {
            map,
            scratch: Vec::new(),
        }
    }

    /// Split so that a segment starts at `at`, if one strictly covers it.
    fn split(map: &mut BTreeMap<u64, Seg>, at: u64) {
        let Some((&start, seg)) = map.range(..at).next_back() else {
            return;
        };
        if seg.end > at {
            let right = seg.clone();
            map.get_mut(&start).unwrap().end = at;
            map.insert(at, right);
        }
    }

    /// Op `k` on unit `u` touches `lo..hi`: earlier ops it may need to follow go into `acc`
    /// (caller excludes `u` itself when draining `acc`). Reads segments without splitting.
    fn depends(&self, lo: u64, hi: u64, write: bool, acc: &mut DepAcc) {
        if lo >= hi || self.map.is_empty() {
            return;
        }
        let mut see = |seg: &Seg| {
            if let Some((p, j)) = seg.writer {
                acc.need(p, j);
            }
            if write {
                seg.readers.for_each(|p, j| acc.need(p, j));
            }
        };
        if let Some((_, seg)) = self.map.range(..=lo).next_back() {
            if seg.end > lo {
                see(seg);
                if seg.end >= hi {
                    return;
                }
            }
        }
        use std::ops::Bound::{Excluded, Included};
        for (_, seg) in self.map.range((Excluded(lo), Included(hi - 1))) {
            see(seg);
        }
    }

    /// Op `k` on unit `u` touches `lo..hi`: recorded (after every unit of the op has found its
    /// dependencies: an op's units run together, and none follows another's share of it).
    /// Coalesces contiguous tracked spans on writes and adjacent identical segments on reads,
    /// preserving untracked gaps exactly.
    fn record(&mut self, lo: u64, hi: u64, write: bool, u: u16, k: u32) {
        if lo >= hi || self.map.is_empty() {
            return;
        }
        if write {
            if let Some((&s, seg)) = self.map.range(..=lo).next_back() {
                if seg.end >= hi {
                    if seg.writer == Some((u, k)) && seg.readers.is_empty() {
                        return;
                    }
                    if s == lo && seg.end == hi {
                        let seg = self.map.get_mut(&s).unwrap();
                        seg.writer = Some((u, k));
                        seg.readers.clear();
                        return;
                    }
                }
            }
            Self::split(&mut self.map, lo);
            Self::split(&mut self.map, hi);
            self.scratch.clear();
            for (&s, seg) in self.map.range(lo..hi) {
                self.scratch.push((s, seg.end));
            }
            match self.scratch.len() {
                0 => {}
                1 => {
                    let seg = self.map.get_mut(&self.scratch[0].0).unwrap();
                    seg.writer = Some((u, k));
                    seg.readers.clear();
                }
                _ => {
                    let mut i = 0;
                    while i < self.scratch.len() {
                        let span_start = self.scratch[i].0;
                        let mut span_end = self.scratch[i].1;
                        let mut j = i + 1;
                        while j < self.scratch.len() && self.scratch[j].0 == span_end {
                            span_end = self.scratch[j].1;
                            self.map.remove(&self.scratch[j].0);
                            j += 1;
                        }
                        let seg = self.map.get_mut(&span_start).unwrap();
                        seg.end = span_end;
                        seg.writer = Some((u, k));
                        seg.readers.clear();
                        i = j;
                    }
                }
            }
            return;
        }

        // Read (`write == false`): avoid splitting a covering segment that already records `(u, k)`.
        if let Some((&s, seg)) = self.map.range(..=lo).next_back() {
            if seg.end >= hi {
                if seg.has_read(u, k) {
                    return;
                }
                if s == lo && seg.end == hi {
                    self.map.get_mut(&s).unwrap().readers.set(u, k);
                    return;
                }
            }
        }
        let split_lo = self
            .map
            .range(..lo)
            .next_back()
            .is_some_and(|(_, seg)| seg.end > lo && !seg.has_read(u, k));
        if split_lo {
            Self::split(&mut self.map, lo);
        }
        let split_hi = self
            .map
            .range(..hi)
            .next_back()
            .is_some_and(|(_, seg)| seg.end > hi && !seg.has_read(u, k));
        if split_hi {
            Self::split(&mut self.map, hi);
        }
        let mut same_writer_adj = false;
        let mut prev = (0u64, None);
        for (count, (&s, seg)) in self.map.range_mut(lo..hi).enumerate() {
            if seg.writer != Some((u, k)) {
                seg.readers.set(u, k);
            }
            if count > 0 && prev.0 == s && prev.1 == seg.writer {
                same_writer_adj = true;
            }
            prev = (seg.end, seg.writer);
        }
        if same_writer_adj {
            let mut merges: Vec<(u64, u64)> = Vec::new();
            self.scratch.clear();
            let mut keep: Option<(u64, u64, &Seg)> = None;
            for (&s, seg) in self.map.range(lo..hi) {
                if let Some((ks, ke, kseg)) = keep {
                    if ke == s && kseg.same_state(seg) {
                        keep = Some((ks, seg.end, kseg));
                        self.scratch.push((s, 0));
                        match merges.last_mut() {
                            Some(last) if last.0 == ks => last.1 = seg.end,
                            _ => merges.push((ks, seg.end)),
                        }
                        continue;
                    }
                }
                keep = Some((s, seg.end, seg));
            }
            for &(rm, _) in &self.scratch {
                self.map.remove(&rm);
            }
            for (ks, new_end) in merges {
                self.map.get_mut(&ks).unwrap().end = new_end;
            }
        }
    }
}

/// One range access bucketed by address space.
#[derive(Clone, Copy)]
struct SpaceAccess {
    op: u32,
    unit: u16,
    write: bool,
    lo: u64,
    hi: u64,
}

/// One dependency edge discovered by a per-space walk: in `op`, `unit` must follow `peer`'s `dep_op`.
#[derive(Clone, Copy)]
struct DepEdge {
    op: u32,
    unit: u16,
    peer: u16,
    dep_op: u32,
}

/// The footprint of the stream range `range` of a captured unit `uc`, its pair calls' sections
/// expanded as the mover expands them.
fn range_accesses(
    uc: &crate::trace::UnitCapture,
    range: std::ops::Range<usize>,
    coords: &[(u8, u8)],
    out: &mut Vec<Access>,
) {
    range_accesses_indexed(uc, None, range, coords, out)
}

/// [`range_accesses`], each `PAIR_CALL` found in `pairs` where given.
fn range_accesses_indexed(
    uc: &crate::trace::UnitCapture,
    pairs: Option<&crate::trace::CallIndex>,
    range: std::ops::Range<usize>,
    coords: &[(u8, u8)],
    out: &mut Vec<Access>,
) {
    let stream = &uc.stream[range.clone()];
    let mut i = 0;
    while i < stream.len() {
        if stream[i][0] == op::PAIR_CALL {
            let at = range.start + i;
            let found = match pairs {
                Some(index) => index.get(at),
                None => uc.pair_calls.iter().position(|&p| p == at),
            };
            match found {
                Some(p) => {
                    for section in uc.pending_sections.iter().skip(2 * p).take(2) {
                        accesses(section, coords, out);
                    }
                }
                None => out.push(Access::Unknown),
            }
            i += 1;
            continue;
        }
        let n = tt_isa::dm::entry_span(stream[i]);
        accesses(&stream[i..(i + n).min(stream.len())], coords, out);
        i += n;
    }
}

/// Where the reads of the entries `entries` (a list read ahead) land in their own unit's L1: from
/// the lowest byte to the highest, or `None` for an entry that does anything else or cannot be
/// expanded.
pub(crate) fn landing(entries: &[[u32; 8]]) -> Option<std::ops::Range<u64>> {
    fn see(w: [u32; 8], lo: &mut u64, hi: &mut u64, ok: &mut bool) {
        match w[0] {
            op::READ | op::READ_TRANSPOSED | op::READ_BROADCAST_COL | op::READ_L1 => {
                *lo = (*lo).min(u64::from(w[4]));
                *hi = (*hi).max(u64::from(w[4]) + u64::from(w[5]));
            }
            h if local(h) => {}
            _ => *ok = false,
        }
    }
    let (mut lo, mut hi) = (u64::MAX, 0u64);
    let mut ok = true;
    let mut i = 0;
    while i < entries.len() {
        let head = entries[i];
        if head[0] == op::LOOP {
            let (reps, delta_entries, body_len, _) =
                tt_isa::dm::validate_loop(&entries[i..]).ok()?;
            let total = 1 + delta_entries + body_len;
            let mut body = [[0u32; 8]; tt_isa::dm::TRACE_CHUNK_ENTRIES as usize];
            body[..body_len].copy_from_slice(&entries[i + 1 + delta_entries..i + total]);
            let deltas = &entries[i + 1..i + 1 + delta_entries];
            for iter in 0..reps {
                if iter > 0 {
                    for d in deltas {
                        for pair in d.chunks_exact(2) {
                            let (pos, step) = (pair[0], pair[1]);
                            if pos == 0 && step == 0 {
                                continue;
                            }
                            let (ei, wi) = tt_isa::dm::loop_delta_unpack(pos);
                            body[ei][wi] = body[ei][wi].wrapping_add(step);
                        }
                    }
                }
                let r = landing(&body[..body_len])?;
                lo = lo.min(r.start);
                hi = hi.max(r.end);
            }
            i += total;
            continue;
        }
        let n = record::len(head[0]).max(1);
        if record::is_record(head[0]) {
            let rec = entries.get(i..i + n)?;
            record::expand(rec, |w| {
                see(w, &mut lo, &mut hi, &mut ok);
                Ok(())
            })
            .ok()?;
        } else {
            see(head, &mut lo, &mut hi, &mut ok);
        }
        i += n;
    }
    (ok && lo < hi).then_some(lo..hi)
}

/// Whether a unit other than `u` touches `u`'s L1 within `ring` in op `k` of capture `c` (whose
/// units are at `coords`), or moves what the host cannot place. Until op `k`'s barrier releases,
/// its other units may still be running it, so a list `u` runs after its own share of `k` and
/// before its arrival may write `ring` of `u`'s L1 only if this is false
/// (`Session::set_read_ahead_early`).
pub(crate) fn others_touch_l1(
    c: &Capture,
    k: usize,
    u: usize,
    ring: std::ops::Range<u64>,
    coords: &[(u8, u8)],
) -> bool {
    let rec = &c.ops[k];
    let mut out = Vec::new();
    for (p, (uc, range)) in c.units.iter().zip(&rec.entries).enumerate() {
        if p != u && !range.is_empty() {
            range_accesses(uc, range.clone(), coords, &mut out);
        }
    }
    for (p, r) in &rec.ahead {
        if *p != u {
            accesses(&c.units[*p].stream[r.clone()], coords, &mut out);
        }
    }
    out.iter().any(|a| match *a {
        Access::Range {
            space: Space::L1(v),
            lo,
            hi,
            ..
        } => usize::from(v) == u && lo < ring.end && ring.start < hi,
        Access::Range { .. } => false,
        Access::Unknown => true,
    })
}

/// An op's GDDR moves, for asking whether any reaches an extent: per channel, the moves sorted
/// by their first byte, with the furthest last byte of each prefix. A move `lo..hi` reaches
/// `base..base + bytes` iff `lo < base + bytes` and `base < hi`; the moves with `lo` below the
/// end are a prefix, so one search answers it, exactly as a scan of every move did (an empty move
/// inside an extent included).
struct GddrMoves(Vec<Vec<(u64, u64)>>);

impl GddrMoves {
    fn of(accs: impl Iterator<Item = Access>) -> Self {
        let mut by: Vec<Vec<(u64, u64)>> = Vec::new();
        for a in accs {
            if let Access::Range {
                space: Space::Gddr(ch),
                lo,
                hi,
                ..
            } = a
            {
                let ch = usize::from(ch);
                if by.len() <= ch {
                    by.resize_with(ch + 1, Vec::new);
                }
                by[ch].push((lo, hi));
            }
        }
        for moves in &mut by {
            moves.sort_unstable();
            let mut most = 0;
            for m in moves.iter_mut() {
                most = most.max(m.1);
                m.1 = most;
            }
        }
        GddrMoves(by)
    }

    /// Whether a move reaches one of `gddr`'s `(channel, base, bytes)` extents.
    fn reach(&self, gddr: &[(u8, u64, u64)]) -> bool {
        gddr.iter().any(|&(c, base, bytes)| {
            let Some(moves) = self.0.get(usize::from(c)) else {
                return false;
            };
            let below = moves.partition_point(|&(lo, _)| lo < base + bytes);
            below > 0 && moves[below - 1].1 > base
        })
    }
}

/// The tensors op `rec` declares that none of its moves `per` reaches, less those in `skip`
/// (moved into L1 by a residency plan) and those declared with no extents.
fn unseen_tensors(
    rec: &crate::trace::OpRecord,
    per: &BTreeMap<u16, Vec<Access>>,
    skip: &BTreeSet<crate::graph::TensorId>,
) -> Vec<crate::graph::TensorId> {
    let moves = GddrMoves::of(per.values().flatten().copied());
    let mut out: Vec<crate::graph::TensorId> = Vec::new();
    for d in rec.desc.reads.iter().chain(&rec.desc.writes) {
        if d.gddr.is_empty() || skip.contains(&d.id) || out.contains(&d.id) {
            continue;
        }
        if !moves.reach(&d.gddr) {
            out.push(d.id);
        }
    }
    out
}

/// A set of a session's units (at most 256).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Units([u64; 4]);

impl Units {
    #[inline]
    fn insert(&mut self, u: u16) {
        self.0[usize::from(u) / 64] |= 1 << (u % 64);
    }

    #[inline]
    fn contains(&self, u: u16) -> bool {
        self.0[usize::from(u) / 64] & (1 << (u % 64)) != 0
    }

    #[inline]
    fn without(mut self, u: u16) -> Self {
        self.0[usize::from(u) / 64] &= !(1 << (u % 64));
        self
    }

    #[inline]
    fn minus(mut self, other: &Units) -> Self {
        for (a, b) in self.0.iter_mut().zip(other.0) {
            *a &= !b;
        }
        self
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.0.iter().all(|&w| w == 0)
    }

    #[inline]
    fn for_each(&self, mut f: impl FnMut(u16)) {
        for (i, &word) in self.0.iter().enumerate() {
            let mut w = word;
            let base = (i * 64) as u16;
            while w != 0 {
                let tz = w.trailing_zeros() as u16;
                f(base + tz);
                w &= w - 1;
            }
        }
    }

    #[inline]
    fn all(&self, mut f: impl FnMut(u16) -> bool) -> bool {
        for (i, &word) in self.0.iter().enumerate() {
            let mut w = word;
            let base = (i * 64) as u16;
            while w != 0 {
                let tz = w.trailing_zeros() as u16;
                if !f(base + tz) {
                    return false;
                }
                w &= w - 1;
            }
        }
        true
    }
}

/// Op `rec`'s footprint in capture `c`, per unit (its lists read ahead included), its units, its
/// moves that could not be placed, and what it declares that none of them reaches.
fn footprint(
    c: &Capture,
    rec: &crate::trace::OpRecord,
    pairs: &[crate::trace::CallIndex],
    coords: &[(u8, u8)],
    check_declared: bool,
    in_l1: &BTreeSet<crate::graph::TensorId>,
) -> (
    BTreeMap<u16, Vec<Access>>,
    Vec<u16>,
    u64,
    Vec<crate::graph::TensorId>,
) {
    let mut per: BTreeMap<u16, Vec<Access>> = BTreeMap::new();
    let mut units = Vec::new();
    for (u, (uc, range)) in c.units.iter().zip(&rec.entries).enumerate() {
        if range.is_empty() {
            continue;
        }
        units.push(u as u16);
        let out = per.entry(u as u16).or_default();
        range_accesses_indexed(uc, Some(&pairs[u]), range.clone(), coords, out);
    }
    for (u, r) in &rec.ahead {
        if !rec.entries[*u].contains(&r.start) {
            let out = per.entry(*u as u16).or_default();
            accesses(&c.units[*u].stream[r.clone()], coords, out);
        }
    }
    let unknown = per
        .values()
        .flatten()
        .filter(|a| !matches!(a, Access::Range { .. }))
        .count() as u64;
    for (&u, accs) in per.iter_mut() {
        route_multicasts(accs, coords[usize::from(u)]);
        coalesce(accs);
    }
    // A tensor it declares that none of its moves reaches: something the streams do not show
    // moves it, so the op orders against every unit, both ways.
    let mut missed = Vec::new();
    if check_declared && !per.is_empty() {
        missed = unseen_tensors(rec, &per, in_l1);
        if !missed.is_empty() {
            for accs in per.values_mut() {
                accs.push(Access::Unknown);
            }
        }
    }
    (per, units, unknown, missed)
}

/// One unit's accesses in one op, each kind's ranges merged where they overlap or meet, in
/// (space, start) order; `Unknown` kept once. What the dependency walk finds and records is the
/// same: an op's accesses on a unit all carry the same `(unit, op)`, so a range met twice adds
/// nothing, nor does the seam between two that meet, and their order within the op does not
/// matter (a write's `(unit, op)` already orders whatever a read of it by the same would). A
/// gather whose rows are chosen on the card (`matmul_grouped`'s pages) reads its whole source a
/// page: unmerged, each of those reads walked every segment of it again (an 87x slower build).
fn coalesce(accs: &mut Vec<Access>) {
    if accs.len() < 2 {
        return;
    }
    let unknown = accs.iter().any(|a| matches!(a, Access::Unknown));
    let mut ranges: Vec<(bool, Space, u64, u64)> = accs
        .iter()
        .filter_map(|a| match *a {
            Access::Range {
                space,
                lo,
                hi,
                write,
            } if lo < hi => Some((write, space, lo, hi)),
            _ => None,
        })
        .collect();
    ranges.sort_unstable_by_key(|&(w, s, lo, _)| (w, s, lo));
    accs.clear();
    let mut last: Option<(bool, Space, u64, u64)> = None;
    for r in ranges {
        match &mut last {
            Some((w, s, _, hi)) if *w == r.0 && *s == r.1 && r.2 <= *hi => *hi = (*hi).max(r.3),
            _ => {
                if let Some((write, space, lo, hi)) = last.replace(r) {
                    accs.push(Access::Range {
                        space,
                        lo,
                        hi,
                        write,
                    });
                }
            }
        }
    }
    if let Some((write, space, lo, hi)) = last {
        accs.push(Access::Range {
            space,
            lo,
            hi,
            write,
        });
    }
    if unknown {
        accs.push(Access::Unknown);
    }
}

/// `f` over `items`, in order, on up to the host's threads, each a contiguous share.
pub(crate) fn parallel_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(items.len() / 64)
        .max(1);
    if threads == 1 {
        return items.iter().map(&f).collect();
    }
    let f = &f;
    std::thread::scope(|scope| {
        let shares: Vec<_> = (0..threads)
            .map(|t| {
                let share = &items[t * items.len() / threads..(t + 1) * items.len() / threads];
                scope.spawn(move || share.iter().map(f).collect::<Vec<R>>())
            })
            .collect();
        shares
            .into_iter()
            .flat_map(|h| h.join().expect("a footprint thread"))
            .collect()
    })
}

/// Per space (indexed by [`space_index`]), the maximal disjoint intervals written anywhere in
/// `feet`. Spaces with no writes are empty.
fn build_tracked_segments(feet: &[BTreeMap<u16, Vec<Access>>]) -> Vec<Vec<(u64, u64)>> {
    let collect_chunk = |chunk: &[BTreeMap<u16, Vec<Access>>]| -> Vec<Vec<(u64, u64)>> {
        let mut by_space: Vec<Vec<(u64, u64)>> = vec![Vec::new(); MAX_SPACES];
        for per in chunk {
            for a in per.values().flatten() {
                if let Access::Range {
                    space,
                    lo,
                    hi,
                    write: true,
                } = *a
                {
                    if lo < hi {
                        by_space[space_index(space)].push((lo, hi));
                    }
                }
            }
        }
        for ranges in &mut by_space {
            merge_intervals(ranges);
        }
        by_space
    };
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(feet.len() / 64)
        .max(1);
    if threads == 1 {
        return collect_chunk(feet);
    }
    let parts: Vec<Vec<Vec<(u64, u64)>>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let share = &feet[t * feet.len() / threads..(t + 1) * feet.len() / threads];
                scope.spawn(move || collect_chunk(share))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a segment thread"))
            .collect()
    });
    let mut by_space: Vec<Vec<(u64, u64)>> = vec![Vec::new(); MAX_SPACES];
    for part in parts {
        for (s, ranges) in part.into_iter().enumerate() {
            if !ranges.is_empty() {
                by_space[s].extend(ranges);
            }
        }
    }
    let active: Vec<usize> = (0..MAX_SPACES).filter(|&s| by_space[s].len() > 1).collect();
    if active.len() <= 1 {
        for s in active {
            merge_intervals(&mut by_space[s]);
        }
    } else {
        let work_threads = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(active.len());
        let mut taken: Vec<(usize, Vec<(u64, u64)>)> = active
            .into_iter()
            .map(|s| (s, std::mem::take(&mut by_space[s])))
            .collect();
        std::thread::scope(|scope| {
            let chunk_size = taken.len().div_ceil(work_threads);
            for slice in taken.chunks_mut(chunk_size) {
                scope.spawn(move || {
                    for (_, ranges) in slice.iter_mut() {
                        merge_intervals(ranges);
                    }
                });
            }
        });
        for (s, ranges) in taken {
            by_space[s] = ranges;
        }
    }
    by_space
}

/// Walk all bucketed accesses of one active space `bucket` in `(op, unit)` order and return its
/// dependency edges (sorted by `op` ascending).
fn walk_space(
    tracked: &[(u64, u64)],
    chunks: &[Vec<Vec<SpaceAccess>>],
    bucket: usize,
) -> Vec<DepEdge> {
    let mut mem = SpaceMemory::from_intervals(tracked);
    let mut acc = DepAcc::default();
    let mut edges = Vec::new();
    for chunk in chunks {
        let accesses = &chunk[bucket];
        let mut i = 0;
        while i < accesses.len() {
            let op = accesses[i].op;
            let mut j = i + 1;
            while j < accesses.len() && accesses[j].op == op {
                j += 1;
            }
            // Phase 1: find every unit's dependencies before any unit of `op` records its own.
            let mut p = i;
            while p < j {
                let u = accesses[p].unit;
                acc.clear();
                while p < j && accesses[p].unit == u {
                    let a = &accesses[p];
                    mem.depends(a.lo, a.hi, a.write, &mut acc);
                    p += 1;
                }
                let mask = acc.mask.without(u);
                if !mask.is_empty() {
                    mask.for_each(|peer| {
                        edges.push(DepEdge {
                            op,
                            unit: u,
                            peer,
                            dep_op: acc.vals[usize::from(peer)],
                        });
                    });
                }
            }
            // Phase 2: record all accesses of `op` in stream `(unit, access)` order.
            for a in &accesses[i..j] {
                mem.record(a.lo, a.hi, a.write, a.unit, op);
            }
            i = j;
        }
    }
    edges
}

/// The dependencies and barrier classes of capture `c`, whose units are at `coords`. `in_l1`
/// names the tensors a planned capture's residency plan moved into L1, whose declarations are not
/// checked against the moves (the moves now name L1).
pub(crate) fn analyse(
    c: &Capture,
    coords: &[(u8, u8)],
    in_l1: &BTreeSet<crate::graph::TensorId>,
) -> Analysis {
    let n_units = coords.len().max(c.units.len());
    assert!(n_units <= 256, "at most 256 units are analysed");
    let check_declared = !IGNORE_DECLARED.load(std::sync::atomic::Ordering::Relaxed);
    use crate::startup::{span, Stage};
    let stage = span(Stage::Footprints);
    // Each (op, unit)'s footprint: each op's read-only over the capture, so in parallel.
    let pairs: Vec<crate::trace::CallIndex> =
        c.units.iter().map(crate::trace::CallIndex::of).collect();
    let found = parallel_map(&c.ops, |rec| {
        footprint(c, rec, &pairs, coords, check_declared, in_l1)
    });
    let mut feet: Vec<BTreeMap<u16, Vec<Access>>> = Vec::with_capacity(c.ops.len());
    let mut ops = Vec::with_capacity(c.ops.len());
    let mut unknown = 0u64;
    let mut unseen = Vec::new();
    for (k, ((per, units, n, missed), rec)) in found.into_iter().zip(&c.ops).enumerate() {
        unknown += n;
        unseen.extend(missed.into_iter().map(|t| (k, t)));
        feet.push(per);
        ops.push((rec.label, rec.what, units));
    }
    drop(stage);
    let stage = span(Stage::Segments);
    // What is written anywhere: only those maximal disjoint ranges are tracked, without
    // pre-splitting on every write boundary.
    let tracked = build_tracked_segments(&feet);
    drop(stage);
    let stage = span(Stage::Dependencies);
    // Each space's segments order only the moves in it: partition all accesses once by active
    // space (dropping reads that miss every tracked interval of their space), then process each
    // non-empty space independently with dynamic longest-first scheduling across host threads.
    let active_spaces: Vec<usize> = (0..tracked.len())
        .filter(|&s| !tracked[s].is_empty())
        .collect();
    let all_edges: Vec<Vec<DepEdge>> = if active_spaces.is_empty() {
        Vec::new()
    } else {
        let mut bucket_of = [u16::MAX; MAX_SPACES];
        for (b, &s) in active_spaces.iter().enumerate() {
            bucket_of[s] = b as u16;
        }
        let n_buckets = active_spaces.len();
        let bucket_chunk =
            |start_op: usize, chunk: &[BTreeMap<u16, Vec<Access>>]| -> Vec<Vec<SpaceAccess>> {
                let mut local: Vec<Vec<SpaceAccess>> = vec![Vec::new(); n_buckets];
                for (off, per) in chunk.iter().enumerate() {
                    let op = (start_op + off) as u32;
                    for (&unit, accs) in per {
                        for a in accs {
                            if let Access::Range {
                                space,
                                lo,
                                hi,
                                write,
                            } = *a
                            {
                                if lo >= hi {
                                    continue;
                                }
                                let s = space_index(space);
                                let b = bucket_of[s];
                                if b == u16::MAX {
                                    continue;
                                }
                                if !write && !overlaps_any(&tracked[s], lo, hi) {
                                    continue;
                                }
                                local[usize::from(b)].push(SpaceAccess {
                                    op,
                                    unit,
                                    write,
                                    lo,
                                    hi,
                                });
                            }
                        }
                    }
                }
                local
            };
        let bucket_threads = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(feet.len() / 64)
            .max(1);
        let chunks: Vec<Vec<Vec<SpaceAccess>>> = if bucket_threads == 1 {
            vec![bucket_chunk(0, &feet)]
        } else {
            std::thread::scope(|scope| {
                let bucket_chunk = &bucket_chunk;
                let handles: Vec<_> = (0..bucket_threads)
                    .map(|t| {
                        let start = t * feet.len() / bucket_threads;
                        let end = (t + 1) * feet.len() / bucket_threads;
                        let share = &feet[start..end];
                        scope.spawn(move || bucket_chunk(start, share))
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("a bucketing thread"))
                    .collect()
            })
        };
        let mut counts: Vec<(usize, usize)> = (0..n_buckets)
            .filter_map(|b| {
                let count: usize = chunks.iter().map(|c| c[b].len()).sum();
                (count > 0).then_some((b, count))
            })
            .collect();
        // Longest processing time first: heavy GDDR channels start immediately on distinct cores
        // while lighter L1 spaces fill remaining cores.
        counts.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
        let total_accesses: usize = counts.iter().map(|&(_, c)| c).sum();
        let walk_threads = if total_accesses < 512 || counts.len() <= 1 {
            1
        } else {
            std::thread::available_parallelism()
                .map_or(1, |n| n.get())
                .min(counts.len())
                .max(1)
        };
        if walk_threads == 1 {
            counts
                .into_iter()
                .filter_map(|(b, _)| {
                    let edges = walk_space(&tracked[active_spaces[b]], &chunks, b);
                    (!edges.is_empty()).then_some(edges)
                })
                .collect()
        } else {
            let next = AtomicUsize::new(0);
            let order: Vec<usize> = counts.into_iter().map(|(b, _)| b).collect();
            let tracked_ref = &tracked;
            let active_ref = &active_spaces;
            let chunks_ref = &chunks;
            let order_ref = &order;
            let next_ref = &next;
            let per_thread: Vec<Vec<Vec<DepEdge>>> = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..walk_threads)
                    .map(|_| {
                        scope.spawn(move || {
                            let mut out = Vec::new();
                            loop {
                                let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                                if idx >= order_ref.len() {
                                    break;
                                }
                                let b = order_ref[idx];
                                let edges = walk_space(&tracked_ref[active_ref[b]], chunks_ref, b);
                                if !edges.is_empty() {
                                    out.push(edges);
                                }
                            }
                            out
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("a dependency thread"))
                    .collect()
            });
            per_thread.into_iter().flatten().collect()
        }
    };
    // The latest op each unit ran so far (`NONE`: none): what "everything" means for an unplaced
    // move.
    let mut latest: Vec<u32> = vec![NONE; n_units];
    let mut deps_all: Vec<OpDeps> = Vec::with_capacity(feet.len());
    let mut floor_of: Vec<Option<u32>> = Vec::with_capacity(feet.len());
    let mut floors: Vec<Vec<u32>> = Vec::new();
    let mut cursors: Vec<usize> = vec![0; all_edges.len()];
    let mut unit_accs: Vec<DepAcc> = vec![DepAcc::default(); n_units];
    for (k, per) in feet.iter().enumerate() {
        let k32 = k as u32;
        floor_of.push(floors.len().checked_sub(1).map(|f| f as u32));
        let mut active_units = Units::default();
        for (edges, cur) in all_edges.iter().zip(cursors.iter_mut()) {
            while *cur < edges.len() && edges[*cur].op == k32 {
                let e = edges[*cur];
                let ui = usize::from(e.unit);
                if !active_units.contains(e.unit) {
                    active_units.insert(e.unit);
                    unit_accs[ui].clear();
                }
                unit_accs[ui].need(e.peer, e.dep_op);
                *cur += 1;
            }
        }
        // An unplaced move follows every unit's latest op, and every unit of `k` with an unplaced
        // move must be recorded at `k32` in the new floor so later ops (even on one of those
        // units) wait for all the other units with unplaced moves in `k`.
        let mut floor: Option<Vec<u32>> = None;
        for (&u, accs) in per {
            if !accs.iter().any(|a| matches!(a, Access::Unknown)) {
                continue;
            }
            floor.get_or_insert_with(|| latest.clone())[usize::from(u)] = k32;
            let ui = usize::from(u);
            if !active_units.contains(u) {
                active_units.insert(u);
                unit_accs[ui].clear();
            }
            for (p, &j) in latest.iter().enumerate() {
                let p = p as u16;
                if j != NONE && p != u {
                    unit_accs[ui].need(p, j);
                }
            }
        }
        if let Some(floor) = floor {
            floors.push(floor);
        }
        let mut op_deps: Vec<(u16, Vec<(u16, u32)>)> = Vec::with_capacity(per.len());
        for &u in per.keys() {
            let mut d = Vec::new();
            if active_units.contains(u) {
                let acc = &unit_accs[usize::from(u)];
                acc.mask.for_each(|p| {
                    d.push((p, acc.vals[usize::from(p)]));
                });
            }
            op_deps.push((u, d));
        }
        for &u in per.keys() {
            latest[usize::from(u)] = k32;
        }
        deps_all.push(op_deps);
    }
    drop(stage);
    let stage = span(Stage::Classes);
    // Keep barriers greedily: op `k` joins the run since the last kept barrier unless one of its
    // units depends on another unit's op in that run. `since` is the run's units so far, kept as
    // the run grows, not gathered again an op (that grew with the square of a run's length).
    let mut classes = Vec::with_capacity(feet.len().saturating_sub(1));
    let mut start = 0u32;
    let mut since = Units::default();
    for (k, deps) in deps_all.iter().enumerate().skip(1) {
        for &p in feet[k - 1].keys() {
            since.insert(p);
        }
        // The units a floor puts in the run: every unit of the op follows them (but itself).
        let floor: Units = match floor_of[k] {
            Some(f) => {
                let mut set = Units::default();
                for (p, &j) in floors[f as usize].iter().enumerate() {
                    if j != NONE && j >= start {
                        set.insert(p as u16);
                    }
                }
                set
            }
            None => Units::default(),
        };
        let needs = deps
            .iter()
            .any(|(u, d)| d.iter().any(|&(_, j)| j >= start) || !floor.without(*u).is_empty());
        if !needs {
            classes.push(Class::Unneeded);
            continue;
        }
        let missing = since.minus(&floor);
        let full = deps.iter().any(|(u, d)| {
            let mut from = Units::default();
            for &(p, j) in d {
                if j >= start {
                    from.insert(p);
                }
            }
            missing.without(*u).minus(&from).is_empty()
        });
        classes.push(if full { Class::Full } else { Class::Sparse });
        start = k as u32;
        since = Units::default();
    }
    drop(stage);
    let unread = crate::startup::timed(Stage::Unread, || unread(&feet));
    Analysis {
        ops,
        deps: deps_all,
        floor_of,
        floors,
        classes,
        unknown,
        unseen,
        unread,
    }
}

/// Per op `k`, per unit `u` it ran on: whether op `k + 1` touches (reads or writes, on any unit)
/// none of what op `k` wrote on `u`. A move that cannot be placed touches everything; the last op
/// has no next op here, so is `false`.
fn unread(feet: &[BTreeMap<u16, Vec<Access>>]) -> Vec<BTreeMap<u16, bool>> {
    let run_range = |range: std::ops::Range<usize>| -> Vec<BTreeMap<u16, bool>> {
        let mut spaces: Vec<Vec<(u64, u64)>> = vec![Vec::new(); MAX_SPACES];
        let mut used: Vec<usize> = Vec::new();
        let mut out = Vec::with_capacity(range.len());
        for k in range {
            let per = &feet[k];
            let Some(next_per) = feet.get(k + 1) else {
                out.push(per.keys().map(|&u| (u, false)).collect());
                continue;
            };
            for s in used.drain(..) {
                spaces[s].clear();
            }
            let mut anything = false;
            for a in next_per.values().flatten() {
                match *a {
                    Access::Range { space, lo, hi, .. } => {
                        let s = space_index(space);
                        if s >= spaces.len() {
                            spaces.resize_with(s + 1, Vec::new);
                        }
                        if spaces[s].is_empty() {
                            used.push(s);
                        }
                        spaces[s].push((lo, hi));
                    }
                    Access::Unknown => {
                        anything = true;
                        break;
                    }
                }
            }
            if anything {
                out.push(per.keys().map(|&u| (u, false)).collect());
                continue;
            }
            for &s in &used {
                merge_intervals(&mut spaces[s]);
            }
            let free = |accs: &[Access]| -> bool {
                accs.iter().all(|a| match *a {
                    Access::Range {
                        space,
                        lo,
                        hi,
                        write,
                    } => {
                        if !write {
                            return true;
                        }
                        let Some(ranges) = spaces.get(space_index(space)) else {
                            return true;
                        };
                        if ranges.is_empty() {
                            return true;
                        }
                        // The first range ending past `lo`: overlaps if it starts before `hi`.
                        let i = ranges.partition_point(|&(_, end)| end <= lo);
                        ranges.get(i).is_none_or(|&(start, _)| start >= hi)
                    }
                    Access::Unknown => false,
                })
            };
            out.push(per.iter().map(|(&u, accs)| (u, free(accs))).collect());
        }
        out
    };
    let n = feet.len();
    let threads = std::thread::available_parallelism()
        .map_or(1, |t| t.get())
        .min(n / 64)
        .max(1);
    if threads == 1 {
        return run_range(0..n);
    }
    std::thread::scope(|scope| {
        let run_range = &run_range;
        let shares: Vec<_> = (0..threads)
            .map(|t| {
                let start = t * n / threads;
                let end = (t + 1) * n / threads;
                scope.spawn(move || run_range(start..end))
            })
            .collect();
        shares
            .into_iter()
            .flat_map(|h| h.join().expect("an unread thread"))
            .collect()
    })
}

/// A joined op's parts held to its moves (`docs/guide/mixture-of-experts.md`,
/// the ordering inside one op): one message per op of capture `c` made of ordered parts
/// ([`crate::graph::OpDesc::parts`]) in which one unit reads or writes GDDR bytes that another
/// unit of the same op writes. Nothing inside an op orders its units (a barrier ends it; its units
/// run together), so such parts race: they need a barrier between them, as separate ops. Within
/// one unit, a part follows the parts before it in stream order, as an op follows the ops of its
/// run on that unit (the same rule [`analyse`] keeps between ops). An op an agent moves (the mesh's
/// folded exchanges, ordered by its E1's queue) is not checked, nor an op of one part.
///
/// GDDR only: a part's L1 moves to another unit are a planned capture's resident tensors, and a
/// tensor written and read inside one op is never resident (`residency::Reason::ReadAndWritten`),
/// so a dependency between parts always shows in GDDR. A move the analysis cannot place inside a
/// joined op is reported too: it could hide one.
pub(crate) fn check_parts(c: &Capture, coords: &[(u8, u8)]) -> Vec<String> {
    let joined: Vec<usize> = c
        .ops
        .iter()
        .enumerate()
        .filter(|(_, r)| r.desc.parts.len() >= 2 && r.desc.agent.is_none())
        .map(|(k, _)| k)
        .collect();
    if joined.is_empty() || UNCHECKED_PARTS.load(std::sync::atomic::Ordering::Relaxed) {
        return Vec::new();
    }
    let pairs: Vec<crate::trace::CallIndex> =
        c.units.iter().map(crate::trace::CallIndex::of).collect();
    let none = BTreeSet::new();
    let mut out = Vec::new();
    for k in joined {
        let rec = &c.ops[k];
        let (per, _, unknown, _) = footprint(c, rec, &pairs, coords, false, &none);
        let why = match (unknown, cross_unit_conflict(&per)) {
            (0, None) => continue,
            (n, None) => format!("{n} moves the check cannot place"),
            (_, Some((ch, lo, hi, w, other, other_writes))) => {
                // Which parts declare the bytes, for the message.
                let declares = |write: bool| -> Vec<usize> {
                    rec.desc
                        .parts
                        .iter()
                        .enumerate()
                        .filter(|(_, p)| {
                            let list = if write { &p.writes } else { &p.reads };
                            list.iter().any(|d| {
                                d.gddr.iter().any(|&(dc, base, bytes)| {
                                    dc == ch && base < hi && lo < base + bytes
                                })
                            })
                        })
                        .map(|(i, _)| i)
                        .collect()
                };
                format!(
                    "unit {w} writes channel {ch} bytes {lo:#x}..{hi:#x}, which unit {other} \
                     {} in the same op (written by parts {:?}, read by parts {:?})",
                    if other_writes { "also writes" } else { "reads" },
                    declares(true),
                    declares(false),
                )
            }
        };
        out.push(format!(
            "op {k} `{}` ({}, {} parts): {why}; parts with a dependency across units need a \
             barrier between them (separate ops)",
            rec.label,
            rec.desc.name,
            rec.desc.parts.len()
        ));
    }
    out
}

/// The first GDDR range one unit writes and another unit reads or writes, among `per`'s moves:
/// `(channel, lo, hi, the writer, the other unit, whether it writes too)`. A sweep over each
/// channel's moves by address.
fn cross_unit_conflict(per: &BTreeMap<u16, Vec<Access>>) -> Option<(u8, u64, u64, u16, u16, bool)> {
    let mut by_channel: BTreeMap<u8, Vec<(u64, u64, u16, bool)>> = BTreeMap::new();
    for (&u, accs) in per {
        for a in accs {
            if let Access::Range {
                space: Space::Gddr(ch),
                lo,
                hi,
                write,
            } = *a
            {
                if lo < hi {
                    by_channel.entry(ch).or_default().push((lo, hi, u, write));
                }
            }
        }
    }
    for (ch, mut moves) in by_channel {
        moves.sort_unstable();
        // The moves begun so far that reach past the current one's start.
        let mut open: Vec<(u64, u64, u16, bool)> = Vec::new();
        for (lo, hi, u, write) in moves {
            open.retain(|&(_, end, ..)| end > lo);
            for &(olo, ohi, p, pw) in &open {
                if p != u && (pw || write) {
                    let (w, other, other_writes) = if pw { (p, u, write) } else { (u, p, pw) };
                    return Some((ch, lo.max(olo), hi.min(ohi), w, other, other_writes));
                }
            }
            open.push((lo, hi, u, write));
        }
    }
    None
}

static UNCHECKED_PARTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A negative control for [`check_parts`]: joined ops' parts are not held to their moves, so a
/// capture whose parts race is stored. **Results may be wrong.** Process-wide; never for real work.
#[doc(hidden)]
pub fn probe_unchecked_parts(on: bool) {
    UNCHECKED_PARTS.store(on, std::sync::atomic::Ordering::Relaxed);
}

static PROBE: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();

/// A development probe: `TT_PROBE_BARRIERS=<dir>` analyses every stored trace's capture as it ends
/// and writes `<dir>/barriers-<trace>.tsv` ([`Analysis::tsv`]), printing a `BARRIERS` line.
pub(crate) fn probe_dir() -> Option<&'static std::path::Path> {
    PROBE
        .get_or_init(|| std::env::var_os("TT_PROBE_BARRIERS").map(Into::into))
        .as_deref()
}

/// Write `a` for trace `id` into the probe's directory.
pub(crate) fn write_probe(id: u64, a: &Analysis) {
    let Some(dir) = probe_dir() else {
        return;
    };
    let [unneeded, sparse, full] = a.counts();
    eprintln!(
        "BARRIERS trace {id}: {} ops, barriers unneeded {unneeded}, sparse {sparse}, full {full}, \
         unplaced moves {}, declared tensors no move reaches {}",
        a.ops.len(),
        a.unknown,
        a.unseen.len()
    );
    let _ = std::fs::create_dir_all(dir);
    let _ = std::fs::write(dir.join(format!("barriers-{id}.tsv")), a.tsv());
}

/// The barriers [`analyse`] found unneeded, as `keep` (one per op: is the barrier after it kept?
/// the last op's always is). With [`probe_prune_every_barrier`] on (a negative control), every
/// barrier but the last is dropped, needed or not.
pub(crate) fn keep_from(a: &Analysis) -> Vec<bool> {
    let all = PRUNE_ALL.load(std::sync::atomic::Ordering::Relaxed);
    let unordered = UNORDERED.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let free = |k: usize| a.ops.get(k).is_some_and(|op| unordered.contains(&op.0));
    let n = a.ops.len();
    (0..n)
        .map(|k| {
            k + 1 == n || (!all && a.classes[k] != Class::Unneeded && !free(k) && !free(k + 1))
        })
        .collect()
}

static MESH_WORDS_LOCAL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A negative control: the mesh's bell and arrival words analysed as the unit's own L1, as
/// before run `1795981347`, so the barriers on either side of an exchange op are pruned like any
/// other's. **The results are wrong.** Process-wide; never for real work.
#[doc(hidden)]
pub fn probe_mesh_words_local(on: bool) {
    MESH_WORDS_LOCAL.store(on, std::sync::atomic::Ordering::Relaxed);
}

static UNORDERED: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());

/// A timing bound (`docs/learnings/dataflow-compiler.md`, H5): the barriers on either side of
/// every captured op labelled in `labels` are dropped, needed or not, so each unit runs into the
/// op, and on into the next, as soon as its own earlier work is done: how much a pipeline of those
/// ops could overlap with today's placement. **Timing only: the results are wrong.**
/// Process-wide; empty turns it off. Never for real work.
#[doc(hidden)]
pub fn probe_unorder(labels: &[&'static str]) {
    *UNORDERED.lock().unwrap_or_else(|e| e.into_inner()) = labels.to_vec();
}

static IGNORE_DECLARED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A negative control: ops' declared tensors are not checked against their moves, so an op whose
/// tensors an outside agent moves (the mesh's exchange) is pruned past unless its credit words
/// say otherwise ([`probe_mesh_words_local`] turns that off too). **The results are wrong.**
/// Process-wide; never for real work.
#[doc(hidden)]
pub fn probe_ignore_declared(on: bool) {
    IGNORE_DECLARED.store(on, std::sync::atomic::Ordering::SeqCst);
}

static PRUNE_ALL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A negative control for the barrier pruning's gate: prune every captured barrier but a trace's
/// last, whatever its data needs. Process-wide; never for real work.
#[doc(hidden)]
pub fn probe_prune_every_barrier(on: bool) {
    PRUNE_ALL.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// Labels of merged ops ("a + b"), interned: an `OpRecord` names its op by a `&'static str`.
fn intern(s: String) -> &'static str {
    static NAMES: std::sync::Mutex<BTreeSet<&'static str>> = std::sync::Mutex::new(BTreeSet::new());
    let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&n) = names.get(s.as_str()) {
        return n;
    }
    let n: &'static str = Box::leak(s.into_boxed_str());
    names.insert(n);
    n
}

/// What [`prune`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pruned {
    /// Ops before, and after merging the runs between kept barriers.
    pub ops: [usize; 2],
    /// Arrivals a replay adds, before and after.
    pub arrivals: [u32; 2],
    /// `BARRIER` entries removed from the streams.
    pub entries: usize,
}

/// Drop the barriers `keep` does not keep from capture `c`'s streams (`docs/guide/traced-execution.md`).
/// The ops between two kept barriers become one op (a run): every unit that ran any of
/// them arrives once, after its last, at the run's barrier; its earlier arrivals in the run go. A
/// wait-only entry waits for the last kept barrier at or before the one it waited for (none: it
/// goes), and stands for the runs since the unit's last count; one that stands for none goes. The
/// cumulative targets, the trace's arrivals, the ops' stream ranges, the `PAIR_CALL` positions and
/// the lists read ahead follow. Nothing changes unless every check holds: each arrival's target is
/// its op's, each wait's names an op's, no wait waits for a run its unit has still to arrive at,
/// and every unit's count ends at the number of runs.
/// A kept barrier in a rewritten unit stream: an arrival, or a wait standing
/// for the runs up to its target. `at` is the record's index in `out`.
enum Mark {
    Arrival { at: usize, run: usize },
    Wait { at: usize, run: usize },
}

impl Mark {
    fn arrival(at: usize, run: usize) -> Self {
        Self::Arrival { at, run }
    }

    fn wait(at: usize, run: usize) -> Self {
        Self::Wait { at, run }
    }

    fn at(&self) -> usize {
        match self {
            Self::Arrival { at, .. } | Self::Wait { at, .. } => *at,
        }
    }

    fn run(&self) -> usize {
        match self {
            Self::Arrival { run, .. } | Self::Wait { run, .. } => *run,
        }
    }
}

pub(crate) fn prune(c: &mut Capture, keep: &[bool]) -> Result<Pruned, String> {
    let n = c.ops.len();
    if n == 0 || keep.len() != n || !keep[n - 1] {
        return Err("no ops, or the last barrier not kept".into());
    }
    if c.ops.iter().any(|o| !o.barrier) {
        return Err("an op without a barrier".into());
    }
    let is_barrier = |e: &[u32; 8]| e[0] == op::BARRIER;
    let arrival = |e: &[u32; 8]| is_barrier(e) && e[4] == 0;
    // Each op's arrivals, from the streams: the units with an arrival in its range.
    let mut arrivals: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (k, o) in c.ops.iter().enumerate() {
        for (u, r) in o.entries.iter().enumerate() {
            let stream = &c.units[u].stream;
            let found = r.clone().filter(|&i| arrival(&stream[i])).count();
            match found {
                0 => {}
                1 => arrivals[k].push(u),
                _ => return Err(format!("op {k}: unit {u} arrives twice")),
            }
        }
        if arrivals[k].is_empty() {
            return Err(format!("op {k}: no unit arrives"));
        }
    }
    let mut target = Vec::with_capacity(n);
    let mut sum = 0u32;
    for a in &arrivals {
        sum += a.len() as u32;
        target.push(sum);
    }
    if sum != c.barriers {
        return Err(format!(
            "{sum} arrivals in the streams, {} counted",
            c.barriers
        ));
    }
    let op_of = |t: u32| target.binary_search(&t).ok();
    // Runs.
    let mut run = Vec::with_capacity(n);
    let mut g = 0usize;
    for &kept in keep {
        run.push(g);
        g += kept as usize;
    }
    let runs = g;
    let mut run_units: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); runs];
    // Each unit's last op with an arrival, per run.
    let mut last_in_run: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for (k, a) in arrivals.iter().enumerate() {
        for &u in a {
            run_units[run[k]].insert(u);
            last_in_run.insert((u, run[k]), k);
        }
    }
    let mut new_target = Vec::with_capacity(runs);
    let mut sum = 0u32;
    for us in &run_units {
        sum += us.len() as u32;
        new_target.push(sum);
    }
    let new_arrivals = sum;
    // The kept barrier at or before op `b`'s: its run.
    let kept_at_or_before = |b: usize| -> Option<usize> {
        if keep[b] {
            Some(run[b])
        } else {
            run[b].checked_sub(1)
        }
    };
    // Each op's owner on each unit, to tell which op an arrival belongs to.
    let mut streams: Vec<Vec<[u32; 8]>> = Vec::with_capacity(c.units.len());
    let mut maps: Vec<Vec<usize>> = Vec::with_capacity(c.units.len());
    let mut removed = 0usize;
    for (u, uc) in c.units.iter().enumerate() {
        let mut owner: Vec<Option<usize>> = vec![None; uc.stream.len()];
        for (k, o) in c.ops.iter().enumerate() {
            for i in o.entries[u].clone() {
                owner[i] = Some(k);
            }
        }
        let mut out = Vec::with_capacity(uc.stream.len());
        let mut map = Vec::with_capacity(uc.stream.len() + 1);
        // Each wait kept so far, and each arrival, with its index in `out`.
        let mut marks: Vec<Mark> = Vec::new();
        let mut i = 0;
        while i < uc.stream.len() {
            let e = uc.stream[i];
            let len = tt_isa::dm::entry_span(e);
            map.push(out.len());
            if is_barrier(&e) {
                if e[4] == 0 {
                    let k =
                        owner[i].ok_or_else(|| format!("unit {u}: an arrival outside every op"))?;
                    if target[k] != e[1] {
                        return Err(format!(
                            "unit {u}, op {k}: arrival target {} is not {}",
                            e[1], target[k]
                        ));
                    }
                    if last_in_run.get(&(u, run[k])) == Some(&k) {
                        let mut a = e;
                        a[1] = new_target[run[k]];
                        marks.push(Mark::arrival(out.len(), run[k]));
                        out.push(a);
                    } else {
                        removed += 1;
                    }
                } else {
                    let b = op_of(e[1])
                        .ok_or_else(|| format!("unit {u}: a wait for {}, no op's target", e[1]))?;
                    match kept_at_or_before(b) {
                        Some(h) => {
                            let mut w = e;
                            w[1] = new_target[h];
                            marks.push(Mark::wait(out.len(), h));
                            out.push(w);
                        }
                        None => removed += 1,
                    }
                }
            } else {
                let at = out.len();
                let end = (i + len).min(uc.stream.len());
                out.extend_from_slice(&uc.stream[i..end]);
                for j in 1..end - i {
                    map.push(at + j);
                }
            }
            i += len;
        }
        map.push(out.len());
        // No wait for a run the unit arrives at later; counts: arrivals one, waits what they stand for.
        let mut accounted = 0u32;
        let mut drop = BTreeSet::new();
        // Each mark's next arrival's run, found once from the end (a search forward from every
        // wait grew with the square of a unit's marks).
        let mut next_arrival: Vec<Option<usize>> = vec![None; marks.len()];
        let mut seen = None;
        for (m, mark) in marks.iter().enumerate().rev() {
            next_arrival[m] = seen;
            if matches!(mark, Mark::Arrival { .. }) {
                seen = Some(mark.run());
            }
        }
        for (m, mark) in marks.iter().enumerate() {
            let at = mark.at();
            let h = mark.run();
            if matches!(mark, Mark::Arrival { .. }) {
                if (h as u32) < accounted {
                    return Err(format!(
                        "unit {u}: arrives at run {h} after counting {accounted}"
                    ));
                }
                if h as u32 != accounted {
                    return Err(format!(
                        "unit {u}: arrives at run {h} with {accounted} counted, no wait between"
                    ));
                }
                accounted = h as u32 + 1;
            } else {
                if let Some(later) = next_arrival[m] {
                    if h >= later {
                        return Err(format!(
                            "unit {u}: waits for run {h} before arriving at run {later}"
                        ));
                    }
                }
                let stands = (h as u32 + 1).saturating_sub(accounted);
                if stands == 0 {
                    drop.insert(at);
                } else {
                    out[at][tt_isa::dm::BARRIER_STANDS_FOR] = stands;
                    accounted = h as u32 + 1;
                }
            }
        }
        if !uc.stream.is_empty() && accounted as usize != runs {
            return Err(format!("unit {u}: counts {accounted} runs of {runs}"));
        }
        // Drop the waits that stand for nothing, and shift the map past them.
        if !drop.is_empty() {
            removed += drop.len();
            let mut shift = vec![0usize; out.len() + 1];
            let mut kept = Vec::with_capacity(out.len());
            for (j, e) in out.iter().enumerate() {
                shift[j] = kept.len();
                if !drop.contains(&j) {
                    kept.push(*e);
                }
            }
            shift[out.len()] = kept.len();
            for m in map.iter_mut() {
                *m = shift[*m];
            }
            out = kept;
        }
        streams.push(out);
        maps.push(map);
    }
    // Every check held: rewrite.
    let remap = |map: &Vec<usize>, r: &std::ops::Range<usize>| map[r.start]..map[r.end];
    // Each run's label and list name, joined once ("a + b + c"): joined an op at a time, each
    // step's string was interned and kept, growing with the square of a run's length.
    let mut joined: Vec<(Vec<&'static str>, Vec<&'static str>)> = vec![Default::default(); runs];
    for (k, o) in c.ops.iter().enumerate() {
        joined[run[k]].0.push(o.label);
        joined[run[k]].1.push(o.what);
    }
    let names: Vec<(&'static str, &'static str)> = joined
        .into_iter()
        .map(|(labels, whats)| match labels.len() {
            1 => (labels[0], whats[0]),
            _ => (intern(labels.join(" + ")), intern(whats.join(" + "))),
        })
        .collect();
    let mut merged: Vec<crate::trace::OpRecord> = Vec::with_capacity(runs);
    for (k, o) in c.ops.iter().enumerate() {
        let mut o = o.clone();
        for (u, r) in o.entries.iter_mut().enumerate() {
            *r = remap(&maps[u], r);
        }
        for (u, r) in o.ahead.iter_mut() {
            *r = remap(&maps[*u], r);
        }
        for (_, t) in o.ahead_waits.iter_mut() {
            if let Some(h) = op_of(*t).and_then(kept_at_or_before) {
                *t = new_target[h];
            }
        }
        if k > 0 && run[k] == run[k - 1] {
            let m = merged.last_mut().expect("a run's first op");
            (m.label, m.what) = names[run[k]];
            // The run keeps its first op's section; each op from another one is a crossing.
            m.sections_crossed += o.sections_crossed + u32::from(o.section != c.ops[k - 1].section);
            for (r, s) in m.entries.iter_mut().zip(&o.entries) {
                if r.start >= r.end {
                    *r = s.clone();
                } else if s.start < s.end {
                    *r = r.start.min(s.start)..r.end.max(s.end);
                }
            }
            m.ahead.extend(o.ahead);
            m.ahead_waits.extend(o.ahead_waits);
            m.l1_top = m.l1_top.max(o.l1_top);
            m.l1_need = m.l1_need.max(o.l1_need);
            m.allocs = m.allocs.max(o.allocs);
            m.cost.add(&o.cost);
            m.programs.extend(o.programs);
            m.products.extend(o.products);
            for (u, [free, of]) in o.writes_unread {
                match m.writes_unread.iter_mut().find(|(v, _)| *v == u) {
                    Some((_, c)) => {
                        c[0] += free;
                        c[1] += of;
                    }
                    None => m.writes_unread.push((u, [free, of])),
                }
            }
        } else {
            merged.push(o);
        }
    }
    for (uc, (stream, map)) in c.units.iter_mut().zip(streams.into_iter().zip(&maps)) {
        for p in uc.pair_calls.iter_mut() {
            *p = map[*p];
        }
        uc.stream = stream;
        uc.barriers_accounted = runs as u32;
    }
    let out = Pruned {
        ops: [n, runs],
        arrivals: [c.barriers, new_arrivals],
        entries: removed,
    };
    c.ops = merged;
    c.barriers = new_arrivals;
    c.barrier_ops = runs as u32;
    Ok(out)
}

/// The analysis as it stood before it was made cheaper, kept for the tests to hold
/// [`analyse`] to field by field: every dependency, class, unseen tensor and unread flag.
#[cfg(test)]
pub(crate) mod reference {
    use super::{accesses, Access, Capture, Class, Space};
    use std::collections::{BTreeMap, BTreeSet, HashMap};
    use tt_isa::dm::op;

    /// What the reference found: [`super::Analysis`]'s fields, every op's dependencies whole.
    #[derive(Debug)]
    pub(crate) struct Reference {
        pub(crate) ops: Vec<(&'static str, &'static str, Vec<u16>)>,
        pub(crate) deps: Vec<BTreeMap<u16, BTreeMap<u16, u32>>>,
        pub(crate) classes: Vec<Class>,
        pub(crate) unknown: u64,
        pub(crate) unseen: Vec<(usize, crate::graph::TensorId)>,
        pub(crate) unread: Vec<BTreeMap<u16, bool>>,
    }

    /// A segment of an address space: the last writer and each unit's latest reader since.
    #[derive(Clone, Debug, Default)]
    struct Seg {
        end: u64,
        writer: Option<(u16, u32)>,
        readers: Vec<(u16, u32)>,
    }

    /// Per space, segments by start; only the ranges some op writes are tracked (a range nothing
    /// writes orders nothing).
    #[derive(Default)]
    struct Memory {
        spaces: HashMap<Space, BTreeMap<u64, Seg>>,
    }

    impl Memory {
        /// Split so that a segment starts at `at`, if one covers it.
        fn split(map: &mut BTreeMap<u64, Seg>, at: u64) {
            let Some((&start, seg)) = map.range(..at).next_back() else {
                return;
            };
            if seg.end > at {
                let right = seg.clone();
                map.get_mut(&start).unwrap().end = at;
                map.insert(at, right);
            }
        }

        /// Op `k` on unit `u` touches `lo..hi`: the other units' earlier ops it must follow go to
        /// `deps`; with `apply`, the access is recorded instead (after every unit of the op has found
        /// its dependencies: an op's units run together, and none follows another's share of it).
        fn touch(
            &mut self,
            space: Space,
            range: std::ops::Range<u64>,
            write: bool,
            (u, k): (u16, u32),
            deps: &mut BTreeMap<u16, u32>,
            apply: bool,
        ) {
            let (lo, hi) = (range.start, range.end);
            let Some(map) = self.spaces.get_mut(&space) else {
                return;
            };
            Self::split(map, lo);
            Self::split(map, hi);
            let mut need = |p: u16, j: u32| {
                if p != u {
                    let e = deps.entry(p).or_insert(j);
                    *e = (*e).max(j);
                }
            };
            for (_, seg) in map.range_mut(lo..hi) {
                if !apply {
                    if let Some((p, j)) = seg.writer {
                        need(p, j);
                    }
                    if write {
                        for &(p, j) in &seg.readers {
                            need(p, j);
                        }
                    }
                    continue;
                }
                if write {
                    seg.writer = Some((u, k));
                    seg.readers.clear();
                } else {
                    match seg.readers.iter_mut().find(|r| r.0 == u) {
                        Some(r) => r.1 = k,
                        None => seg.readers.push((u, k)),
                    }
                }
            }
        }
    }

    /// The footprint of the stream range `range` of a captured unit `uc`, its pair calls' sections
    /// expanded as the mover expands them.
    fn range_accesses(
        uc: &crate::trace::UnitCapture,
        range: std::ops::Range<usize>,
        coords: &[(u8, u8)],
        out: &mut Vec<Access>,
    ) {
        let stream = &uc.stream[range.clone()];
        let mut i = 0;
        while i < stream.len() {
            if stream[i][0] == op::PAIR_CALL {
                match uc.pair_calls.iter().position(|&at| at == range.start + i) {
                    Some(p) => {
                        for section in uc.pending_sections.iter().skip(2 * p).take(2) {
                            accesses(section, coords, out);
                        }
                    }
                    None => out.push(Access::Unknown),
                }
                i += 1;
                continue;
            }
            let n = tt_isa::dm::entry_span(stream[i]);
            accesses(&stream[i..(i + n).min(stream.len())], coords, out);
            i += n;
        }
    }

    /// Whether any of `accs` moves GDDR within one of `gddr`'s `(channel, base, bytes)` extents.
    fn reaches(accs: &[Access], gddr: &[(u8, u64, u64)]) -> bool {
        accs.iter().any(|a| match *a {
            Access::Range {
                space: Space::Gddr(ch),
                lo,
                hi,
                ..
            } => gddr
                .iter()
                .any(|&(c, base, bytes)| c == ch && lo < base + bytes && base < hi),
            _ => false,
        })
    }

    /// The tensors op `rec` declares that none of its moves `per` reaches, less those in `skip`
    /// (moved into L1 by a residency plan) and those declared with no extents.
    fn unseen_tensors(
        rec: &crate::trace::OpRecord,
        per: &BTreeMap<u16, Vec<Access>>,
        skip: &BTreeSet<crate::graph::TensorId>,
    ) -> Vec<crate::graph::TensorId> {
        let moves: Vec<Access> = per.values().flatten().copied().collect();
        let mut out: Vec<crate::graph::TensorId> = Vec::new();
        for d in rec.desc.reads.iter().chain(&rec.desc.writes) {
            if d.gddr.is_empty() || skip.contains(&d.id) || out.contains(&d.id) {
                continue;
            }
            if !reaches(&moves, &d.gddr) {
                out.push(d.id);
            }
        }
        out
    }

    /// The dependencies and barrier classes of capture `c`, whose units are at `coords`. `in_l1`
    /// names the tensors a planned capture's residency plan moved into L1, whose declarations are not
    /// checked against the moves (the moves now name L1).
    pub(crate) fn analyse(
        c: &Capture,
        coords: &[(u8, u8)],
        in_l1: &BTreeSet<crate::graph::TensorId>,
    ) -> Reference {
        let check_declared = !super::IGNORE_DECLARED.load(std::sync::atomic::Ordering::Relaxed);
        let mut unseen = Vec::new();
        // Each (op, unit)'s footprint.
        let mut feet: Vec<BTreeMap<u16, Vec<Access>>> = Vec::with_capacity(c.ops.len());
        let mut ops = Vec::with_capacity(c.ops.len());
        let mut unknown = 0u64;
        for rec in &c.ops {
            let mut per: BTreeMap<u16, Vec<Access>> = BTreeMap::new();
            let mut units = Vec::new();
            for (u, (uc, range)) in c.units.iter().zip(&rec.entries).enumerate() {
                if range.is_empty() {
                    continue;
                }
                units.push(u as u16);
                range_accesses(uc, range.clone(), coords, per.entry(u as u16).or_default());
            }
            for (u, r) in &rec.ahead {
                if !rec.entries[*u].contains(&r.start) {
                    let out = per.entry(*u as u16).or_default();
                    accesses(&c.units[*u].stream[r.clone()], coords, out);
                }
            }
            unknown += per
                .values()
                .flatten()
                .filter(|a| !matches!(a, Access::Range { .. }))
                .count() as u64;
            // A tensor it declares that none of its moves reaches: something the streams do not show
            // moves it, so the op orders against every unit, both ways.
            if check_declared && !per.is_empty() {
                let missed = unseen_tensors(rec, &per, in_l1);
                if !missed.is_empty() {
                    for accs in per.values_mut() {
                        accs.push(Access::Unknown);
                    }
                    let k = ops.len();
                    unseen.extend(missed.into_iter().map(|t| (k, t)));
                }
            }
            feet.push(per);
            ops.push((rec.label, rec.what, units));
        }
        // What is written anywhere: only those ranges are tracked.
        let mut memory = Memory::default();
        for per in &feet {
            for a in per.values().flatten() {
                if let Access::Range {
                    space,
                    lo,
                    hi,
                    write: true,
                } = *a
                {
                    let map = memory.spaces.entry(space).or_default();
                    Memory::split(map, lo);
                    Memory::split(map, hi);
                    // Fill the gaps in `lo..hi` with fresh segments.
                    let mut at = lo;
                    let starts: Vec<(u64, u64)> =
                        map.range(lo..hi).map(|(&s, g)| (s, g.end)).collect();
                    for (s, e) in starts {
                        if s > at {
                            map.insert(
                                at,
                                Seg {
                                    end: s,
                                    ..Seg::default()
                                },
                            );
                        }
                        at = at.max(e);
                    }
                    if at < hi {
                        map.insert(
                            at,
                            Seg {
                                end: hi,
                                ..Seg::default()
                            },
                        );
                    }
                }
            }
        }
        // The latest op each unit ran so far: what "everything" means for an unplaced move.
        let mut latest: BTreeMap<u16, u32> = BTreeMap::new();
        // The ops since an unplaced move, which every later access must follow.
        let mut deps_all: Vec<BTreeMap<u16, BTreeMap<u16, u32>>> = Vec::with_capacity(feet.len());
        let mut last_unknown: Option<BTreeMap<u16, u32>> = None;
        for (k, per) in feet.iter().enumerate() {
            let k32 = k as u32;
            let mut op_deps: BTreeMap<u16, BTreeMap<u16, u32>> = BTreeMap::new();
            for (&u, accs) in per {
                let mut d: BTreeMap<u16, u32> = BTreeMap::new();
                let add = |d: &mut BTreeMap<u16, u32>, from: &BTreeMap<u16, u32>| {
                    for (&p, &j) in from {
                        if p != u {
                            let e = d.entry(p).or_insert(j);
                            *e = (*e).max(j);
                        }
                    }
                };
                if let Some(all) = &last_unknown {
                    add(&mut d, all);
                }
                for a in accs {
                    match *a {
                        Access::Range {
                            space,
                            lo,
                            hi,
                            write,
                        } => {
                            memory.touch(space, lo..hi, write, (u, k32), &mut d, false);
                        }
                        Access::Unknown => {
                            add(&mut d, &latest.clone());
                        }
                    }
                }
                op_deps.insert(u, d);
            }
            let mut unknown_floor: Option<BTreeMap<u16, u32>> = None;
            for (&u, accs) in per {
                let mut none = BTreeMap::new();
                for a in accs {
                    if let Access::Range {
                        space,
                        lo,
                        hi,
                        write,
                    } = *a
                    {
                        memory.touch(space, lo..hi, write, (u, k32), &mut none, true);
                    }
                }
                if accs.iter().any(|a| matches!(a, Access::Unknown)) {
                    unknown_floor
                        .get_or_insert_with(|| latest.clone())
                        .insert(u, k32);
                }
            }
            if let Some(all) = unknown_floor {
                last_unknown = Some(all);
            }
            for &u in per.keys() {
                latest.insert(u, k32);
            }
            deps_all.push(op_deps);
        }
        // Keep barriers greedily: op `k` joins the run since the last kept barrier unless one of its
        // units depends on another unit's op in that run.
        let mut classes = Vec::with_capacity(feet.len().saturating_sub(1));
        let mut start = 0u32;
        for (k, deps) in deps_all.iter().enumerate().skip(1) {
            let since: BTreeSet<u16> = feet[start as usize..k]
                .iter()
                .flat_map(|p| p.keys().copied())
                .collect();
            let needs = deps.values().any(|d| d.values().any(|&j| j >= start));
            if !needs {
                classes.push(Class::Unneeded);
                continue;
            }
            let full = deps.iter().any(|(u, d)| {
                let from: BTreeSet<u16> = d
                    .iter()
                    .filter(|&(_, &j)| j >= start)
                    .map(|(&p, _)| p)
                    .collect();
                since.iter().all(|p| p == u || from.contains(p))
            });
            classes.push(if full { Class::Full } else { Class::Sparse });
            start = k as u32;
        }
        let unread = super::unread(&feet);
        Reference {
            ops,
            deps: deps_all,
            classes,
            unknown,
            unseen,
            unread,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::trace::{OpRecord, UnitCapture};

    /// The probes are process-wide and every analysis reads them: the test that sets them holds
    /// this alone, every other test here holds it shared (in parallel, one test's probe made
    /// another's credit word the session's: `every_credit_word_is_owned`, CI 2026-12-05).
    static PROBES: std::sync::RwLock<()> = std::sync::RwLock::new(());

    fn probes_read() -> std::sync::RwLockReadGuard<'static, ()> {
        PROBES.read().unwrap_or_else(|e| e.into_inner())
    }

    /// The units' coordinates: unit `u` at `(u + 1, 2)`.
    fn coords(n: usize) -> Vec<(u8, u8)> {
        (0..n).map(|u| (u as u8 + 1, 2)).collect()
    }

    /// A capture of `ops` (per op, per unit, the unit's entries; none where it sat the op out) on
    /// `n` units, laid out as a capture lays them out: a unit that sat ops out waits for the latest
    /// barrier before its next op and at the end, each op ends in an arrival on every unit it ran
    /// on, the targets cumulative.
    fn capture(n: usize, ops: &[Vec<Option<Vec<[u32; 8]>>>]) -> Capture {
        let mut units: Vec<UnitCapture> = (0..n).map(|_| UnitCapture::default()).collect();
        let mut records = Vec::new();
        let mut target = 0u32;
        let mut seen = vec![0u32; n];
        let barrier =
            |t: u32, wait: bool, stands: u32| [op::BARRIER, t, 1, 2, wait as u32, stands, 1, 0];
        for (k, per) in ops.iter().enumerate() {
            let ran: Vec<usize> = (0..n)
                .filter(|&u| per.get(u).is_some_and(Option::is_some))
                .collect();
            let starts: Vec<usize> = units.iter().map(|u| u.stream.len()).collect();
            for &u in &ran {
                if seen[u] != k as u32 {
                    units[u]
                        .stream
                        .push(barrier(target, true, k as u32 - seen[u]));
                }
                units[u].stream.extend(per[u].clone().unwrap());
            }
            target += ran.len() as u32;
            for &u in &ran {
                units[u].stream.push(barrier(target, false, 0));
                seen[u] = k as u32 + 1;
            }
            records.push(OpRecord {
                what: "w",
                label: "l",
                section: "",
                sections_crossed: 0,
                entries: units
                    .iter()
                    .zip(starts)
                    .map(|(u, s)| s..u.stream.len())
                    .collect(),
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
                desc: std::sync::Arc::new(crate::graph::OpDesc::test()),
                cost: Default::default(),
                programs: Vec::new(),
                distinct: [0; 2],
                reuse: Default::default(),
                traffic: Default::default(),
                made_by: Vec::new(),
                products: Vec::new(),
            });
        }
        let total = ops.len() as u32;
        for (u, uc) in units.iter_mut().enumerate() {
            if !uc.stream.is_empty() && seen[u] != total {
                uc.stream.push(barrier(target, true, total - seen[u]));
            }
        }
        Capture {
            epoch: 0,
            serial: 0,
            barriers_base: 0,
            barriers: target,
            barrier_ops: total,
            units,
            freed: Vec::new(),
            ops: records,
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
            pooled: Vec::new(),
            pool: Default::default(),
            within: false,
        }
    }

    fn read(at: u32) -> [u32; 8] {
        [op::READ, 0, 0, at, 0x1000, 64, 0, 0]
    }
    fn write(at: u32) -> [u32; 8] {
        [op::WRITE, 0, 0, at, 0x1000, 64, 0, 0]
    }
    fn local() -> [u32; 8] {
        [op::LAUNCH, 1, 0, 0, 0, 0, 0, 0]
    }

    fn l1(op: u32, unit: u8, at: u32) -> [u32; 8] {
        [op, u32::from(unit) + 1, 2, at, 0x1000, 64, 0, 0]
    }

    /// F3's footprint: a unit's writes are unread when the next op, on any unit (its own too),
    /// neither reads nor overwrites them; a move that cannot be placed touches everything, and the
    /// last op has no next op.
    #[test]
    fn an_ops_writes_are_unread_only_where_the_next_op_touches_none_of_them() {
        let _probes = probes_read();
        let unknown = [0xEE, 0, 0, 0, 0, 0, 0, 0];
        let c = capture(
            4,
            &[
                vec![
                    Some(vec![write(0)]),      // read back on its own unit
                    Some(vec![write(0x1000)]), // ends where the next read starts
                    Some(vec![write(0x2000)]), // overwritten in part
                    Some(vec![read(0x2000)]),  // writes nothing
                ],
                vec![
                    Some(vec![read(0)]),
                    Some(vec![read(0x1040)]),
                    Some(vec![write(0x2020)]),
                    None,
                ],
                vec![Some(vec![unknown]), None, None, None],
                vec![Some(vec![local()]), None, None, None],
            ],
        );
        let a = analyse(&c, &coords(4), &BTreeSet::new());
        let got: Vec<Vec<(u16, bool)>> = a
            .unread
            .iter()
            .map(|m| m.iter().map(|(&u, &f)| (u, f)).collect())
            .collect();
        assert_eq!(
            got,
            [
                vec![(0, false), (1, true), (2, false), (3, true)],
                // The next op cannot be placed: it may touch anything.
                vec![(0, false), (1, false), (2, false)],
                // Its own move cannot be placed.
                vec![(0, false)],
                // The last op.
                vec![(0, false)],
            ]
        );
        assert!(a
            .tsv()
            .lines()
            .nth(1)
            .unwrap()
            .ends_with("\t0:0,1:1,2:0,3:1"));
    }

    #[test]
    fn a_list_may_read_ahead_before_an_arrival_only_where_no_peer_touches_its_l1() {
        let _probes = probes_read();
        let ring: u32 = 0x10_0000;
        let c = capture(
            3,
            &[vec![
                Some(vec![local()]),
                // Unit 1 reads unit 0's L1 below the ring and writes unit 2's at it.
                Some(vec![
                    l1(op::READ_L1, 0, ring - 0x1000),
                    l1(op::WRITE_L1, 2, ring),
                ]),
                Some(vec![read(0)]),
            ]],
        );
        let at = coords(3);
        let r = |lo: u32, hi: u32| u64::from(lo)..u64::from(hi);
        assert!(
            !others_touch_l1(&c, 0, 0, r(ring, ring + 0x8000), &at),
            "above the read"
        );
        assert!(
            others_touch_l1(&c, 0, 0, r(ring - 0x1000, ring), &at),
            "over the read"
        );
        assert!(
            !others_touch_l1(&c, 0, 2, r(ring - 0x8000, ring), &at),
            "below the write"
        );
        assert!(
            others_touch_l1(&c, 0, 2, r(ring, ring + 64), &at),
            "over the write"
        );
        assert!(
            !others_touch_l1(&c, 0, 1, 0..u64::MAX, &at),
            "its own moves are not a peer's"
        );
        // A move the host cannot place keeps every list after the arrival.
        let c = capture(
            2,
            &[vec![
                Some(vec![local()]),
                Some(vec![[0x7F, 0, 0, 0, 0, 0, 0, 0]]),
            ]],
        );
        assert!(others_touch_l1(&c, 0, 0, 0..1, &coords(2)));
        // Where a list's reads land: a `READ` and a `READ_L1`, and a list that does more.
        let list = [
            [op::READ, 0, 0, 0x2000, 0x8000, 0x800, 0, 0],
            [op::WAIT, 0, 0, 0, 0, 0, 0, 0],
            l1(op::READ_L1, 1, 0x9000),
        ];
        assert_eq!(landing(&list), Some(0x1000..0x8800));
        assert_eq!(landing(&[write(0)]), None, "a write is not a read ahead");
    }

    /// The classes of a capture of two or three ops.
    fn classes(n: usize, ops: &[Vec<Option<Vec<[u32; 8]>>>]) -> Vec<Class> {
        analyse(&capture(n, ops), &coords(n), &BTreeSet::new()).classes
    }

    /// The mesh's exchange op on unit 0 (`crate::mesh`): its bell lets the E1 read what the
    /// other units wrote, and its arrival wait stands for what the other card's E1 wrote, so the
    /// barriers on both sides are kept; analysed as unit 0's own L1 they were pruned (run
    /// `1795981347`).
    #[test]
    fn a_mesh_exchange_keeps_the_barriers_on_both_sides() {
        let _probes = PROBES.write().unwrap_or_else(|e| e.into_inner());
        use Class::*;
        let x = 0x40_0000;
        let (bell, arrived) = (
            tt_isa::dm::credit_word(crate::mesh::BELL),
            tt_isa::dm::credit_word(crate::mesh::ARRIVED),
        );
        let (cx, cy) = (coords(2)[0].0 as u32, coords(2)[0].1 as u32);
        let exchange = vec![
            [op::CREDIT, cx, cy, bell, 1, 0, 0, 0],
            [op::WAIT_CREDIT, arrived, 1, 0, 0, 0, 0, 0],
            [op::CREDIT, cx, cy, arrived, 1u32.wrapping_neg(), 0, 0, 0],
        ];
        // A product on unit 1, the exchange on unit 0, a reader on unit 1.
        assert_eq!(
            classes(
                2,
                &[
                    vec![None, Some(vec![write(x)])],
                    vec![Some(exchange.clone()), None],
                    vec![None, Some(vec![read(x + 0x1000)])],
                ]
            ),
            [Full, Full]
        );
        probe_mesh_words_local(true);
        let pruned = classes(
            2,
            &[
                vec![None, Some(vec![write(x)])],
                vec![Some(exchange.clone()), None],
                vec![None, Some(vec![read(x + 0x1000)])],
            ],
        );
        // As the mesh submits it: the exchange declares what it sends (`x`, which the product
        // wrote) and receives (`x + 0x1000`, which the reader reads). With its words analysed as
        // unit 0's own L1, the declaration alone keeps both barriers; with neither, both go.
        let declared = || {
            let mut c = capture(
                2,
                &[
                    vec![None, Some(vec![write(x)])],
                    vec![Some(exchange.clone()), None],
                    vec![None, Some(vec![read(x + 0x1000)])],
                ],
            );
            c.ops[1].desc = std::sync::Arc::new(
                crate::graph::OpDesc {
                    reads: vec![crate::graph::Declared::test(1, vec![(0, u64::from(x), 64)])],
                    writes: vec![crate::graph::Declared::test(
                        2,
                        vec![(0, u64::from(x) + 0x1000, 64)],
                    )],
                    ..crate::graph::OpDesc::test()
                }
                .moved_by("E1"),
            );
            analyse(&c, &coords(2), &BTreeSet::new()).classes
        };
        let by_declaration = declared();
        probe_ignore_declared(true);
        let by_neither = declared();
        probe_ignore_declared(false);
        probe_mesh_words_local(false);
        assert_eq!(pruned, [Unneeded, Unneeded], "the control");
        assert_eq!(by_declaration, [Full, Full], "the declaration alone");
        assert_eq!(by_neither, [Unneeded, Unneeded], "neither rule");
    }

    /// Every fixed credit word has an owner: operand reuse's are the session's, the mesh's an
    /// outside agent's; an address outside the table (a channel's word in an op's L1) is none.
    #[test]
    fn every_credit_word_is_owned() {
        let _probes = probes_read();
        use crate::tile_op::reuse::{FREED, FREED_B, READY, READY_B};
        use tt_isa::dm::credit_word;
        for i in [READY, FREED[0], FREED[1], READY_B, FREED_B[0], FREED_B[1]] {
            assert_eq!(
                credit_owner_at(credit_word(i)),
                Some(CreditWord::Session),
                "{i}"
            );
            assert!(!signals_agent([
                op::WAIT_CREDIT,
                credit_word(i),
                1,
                0,
                0,
                0,
                0,
                0
            ]));
        }
        for i in [crate::mesh::BELL, crate::mesh::ARRIVED] {
            assert_eq!(
                credit_owner_at(credit_word(i)),
                Some(CreditWord::Agent),
                "{i}"
            );
            assert!(signals_agent([
                op::WAIT_CREDIT,
                credit_word(i),
                1,
                0,
                0,
                0,
                0,
                0
            ]));
            assert!(signals_agent([
                op::CREDIT,
                1,
                2,
                credit_word(i),
                1,
                0,
                0,
                0
            ]));
        }
        assert_eq!(credit_owner_at(tt_isa::dm::CREDITS_END as u32), None);
        assert_eq!(credit_owner_at(tt_isa::dm::CREDITS as u32 - 16), None);
    }

    /// A joined op's parts held to its moves ([`check_parts`]): within one op, a unit reading or
    /// overwriting what another unit wrote is refused (each kind of dependency, naming the parts
    /// that declare the bytes); the same unit doing so, parts touching disjoint bytes, parts that
    /// only read the same bytes, an op of one part and an op an agent moves are not.
    #[test]
    fn a_joined_op_whose_parts_depend_across_units_is_refused() {
        let _probes = probes_read();
        let x = 0x4000u32;
        let declared =
            |serial, at: u32| crate::graph::Declared::test(serial, vec![(0, u64::from(at), 64)]);
        let part = |reads: Vec<crate::graph::Declared>, writes: Vec<crate::graph::Declared>| {
            crate::graph::OpDesc {
                reads,
                writes,
                ..crate::graph::OpDesc::test()
            }
        };
        // Op 0 of two parts on units 0 and 1, each unit's entries given; op 1 after it.
        let check = |u0: Vec<[u32; 8]>, u1: Vec<[u32; 8]>, desc: crate::graph::OpDesc| {
            let mut c = capture(
                2,
                &[
                    vec![Some(u0), Some(u1)],
                    vec![Some(vec![local()]), Some(vec![local()])],
                ],
            );
            c.ops[0].desc = std::sync::Arc::new(desc);
            check_parts(&c, &coords(2))
        };
        let two = |p0: crate::graph::OpDesc, p1: crate::graph::OpDesc| {
            crate::graph::OpDesc::ordered("joined", [p0, p1])
        };
        // Part 0 writes `x` on unit 0, part 1 reads it on unit 1: refused, naming both parts.
        let raw = two(
            part(vec![], vec![declared(1, x)]),
            part(vec![declared(1, x)], vec![]),
        );
        let found = check(vec![write(x)], vec![read(x)], raw.clone());
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(
            found[0].contains("op 0")
                && found[0].contains("unit 0 writes")
                && found[0].contains("reads"),
            "{found:?}"
        );
        assert!(
            found[0].contains("written by parts [0]") && found[0].contains("read by parts [1]")
        );
        // Write after read and write after write, across units: refused.
        assert_eq!(check(vec![read(x)], vec![write(x)], raw.clone()).len(), 1);
        assert_eq!(check(vec![write(x)], vec![write(x)], raw.clone()).len(), 1);
        // The same unit writes and then reads: its stream orders them.
        assert!(check(vec![write(x), read(x)], vec![local()], raw.clone()).is_empty());
        // Disjoint bytes, and the same bytes only read: independent parts.
        assert!(check(vec![write(x)], vec![read(x + 0x1000)], raw.clone()).is_empty());
        assert!(check(vec![read(x)], vec![read(x)], raw.clone()).is_empty());
        // An op of one part is an op as before (its units do not depend on each other by
        // construction), and an agent's folded op is ordered by its agent.
        let one = part(vec![declared(1, x)], vec![declared(1, x)]);
        assert!(check(vec![write(x)], vec![read(x)], one).is_empty());
        assert!(check(vec![write(x)], vec![read(x)], raw.clone().moved_by("E1")).is_empty());
        // A move it cannot place, inside a joined op, is refused too: it could hide a dependency.
        let found = check(vec![[0xEE, 0, 0, 0, 0, 0, 0, 0]], vec![read(x)], raw);
        assert!(found[0].contains("cannot place"), "{found:?}");
    }

    /// The declarations' half ([`crate::graph::OpDesc::part_conflict`]): a later part reading what
    /// an earlier writes, or writing what it reads or writes, is a conflict (a view is its tensor);
    /// parts sharing only what they read are not, nor an op of one part or an agent's.
    #[test]
    fn a_joined_op_s_declared_parts_name_their_dependency() {
        use crate::graph::{Declared, OpDesc, PartConflict};
        let d = |serial| Declared::test(serial, Vec::new());
        let part = |reads: Vec<Declared>, writes: Vec<Declared>| OpDesc {
            reads,
            writes,
            ..OpDesc::test()
        };
        let a = part(vec![d(1), d(2)], vec![d(3)]);
        let b = part(vec![d(1), d(2)], vec![d(4)]);
        let joined = OpDesc::ordered("joined", [a.clone(), b.clone()]);
        assert_eq!(joined.parts.len(), 2);
        assert_eq!(joined.reads.len(), 4);
        assert_eq!(joined.part_conflict(), None, "they share only reads");
        let conflict = |e, l, t, how| PartConflict {
            earlier: e,
            later: l,
            tensor: Declared::test(t, Vec::new()).id,
            how,
        };
        let reads_3 = part(vec![d(3)], vec![d(5)]);
        assert_eq!(
            OpDesc::ordered("j", [a.clone(), b.clone(), reads_3]).part_conflict(),
            Some(conflict(0, 2, 3, "reads"))
        );
        let writes_1 = part(vec![], vec![d(1)]);
        assert_eq!(
            OpDesc::ordered("j", [a.clone(), writes_1.clone()]).part_conflict(),
            Some(conflict(0, 1, 1, "writes"))
        );
        // Joined one at a time, the same parts.
        assert_eq!(a.clone().join(b.clone()).parts, joined.parts);
        assert_eq!(
            a.clone().join(b.clone()).join(writes_1.clone()).parts.len(),
            3
        );
        assert_eq!(OpDesc::ordered("j", [a.clone()]).part_conflict(), None);
        assert_eq!(
            OpDesc::ordered("j", [a, writes_1])
                .moved_by("E1")
                .part_conflict(),
            None
        );
    }

    /// An op that declares a tensor none of its moves reaches orders against every unit, both
    /// ways; one whose moves reach what it declares is analysed by its moves alone, and a tensor a
    /// residency plan moved into L1 is not checked.
    #[test]
    fn a_declared_tensor_no_move_reaches_orders_against_everything() {
        let _probes = probes_read();
        use Class::*;
        let x = 0x40_0000u32;
        let t = |serial: u64, at: u32| {
            crate::graph::Declared::test(serial, vec![(0, u64::from(at), 64)])
        };
        let with = |reads: Vec<crate::graph::Declared>, op1: Vec<[u32; 8]>| {
            let mut c = capture(
                2,
                &[
                    vec![None, Some(vec![write(x)])],
                    vec![Some(op1), None],
                    vec![None, Some(vec![read(x + 0x2000)])],
                ],
            );
            c.ops[1].desc = std::sync::Arc::new(crate::graph::OpDesc {
                reads,
                ..crate::graph::OpDesc::test()
            });
            c
        };
        // Op 1 declares `x` and moves nothing: both barriers kept.
        let c = with(vec![t(1, x)], vec![local()]);
        let a = analyse(&c, &coords(2), &BTreeSet::new());
        assert_eq!(a.classes, [Full, Full]);
        assert_eq!(a.unseen.len(), 1);
        // ... unless the plan moved `x` into L1.
        let skip = BTreeSet::from([crate::graph::TensorId::of(
            &crate::tensor::Placement::with_serial(1),
        )]);
        let a = analyse(&c, &coords(2), &skip);
        assert_eq!(a.classes, [Unneeded, Unneeded]);
        assert!(a.unseen.is_empty());
        // Op 1 reads `x`, as it declares: the read orders it after op 0, nothing orders op 2.
        let a = analyse(
            &with(vec![t(1, x)], vec![read(x)]),
            &coords(2),
            &BTreeSet::new(),
        );
        assert_eq!(a.classes, [Full, Unneeded]);
        assert!(a.unseen.is_empty());
        // A declaration with no extents (an identity alone) is not checked.
        let id = crate::graph::Declared::test(1, Vec::new());
        let a = analyse(&with(vec![id], vec![local()]), &coords(2), &BTreeSet::new());
        assert_eq!(a.classes, [Unneeded, Unneeded]);
    }

    #[test]
    fn a_dependency_of_each_kind_keeps_its_barrier() {
        let _probes = probes_read();
        use Class::*;
        let x = 0x40_0000;
        // Read after write, on another unit, and on the same.
        assert_eq!(
            classes(
                2,
                &[
                    vec![None, Some(vec![write(x)])],
                    vec![Some(vec![read(x)]), None]
                ]
            ),
            [Full]
        );
        assert_eq!(
            classes(
                2,
                &[
                    vec![None, Some(vec![write(x)])],
                    vec![None, Some(vec![read(x)])]
                ]
            ),
            [Unneeded]
        );
        // Write after read, and after write.
        assert_eq!(
            classes(
                2,
                &[
                    vec![None, Some(vec![read(x)])],
                    vec![Some(vec![write(x)]), None]
                ]
            ),
            [Full]
        );
        assert_eq!(
            classes(
                2,
                &[
                    vec![None, Some(vec![write(x)])],
                    vec![Some(vec![write(x)]), None]
                ]
            ),
            [Full]
        );
        // Reads after reads, and accesses that do not overlap, need nothing.
        assert_eq!(
            classes(
                2,
                &[
                    vec![None, Some(vec![read(x)])],
                    vec![Some(vec![read(x)]), None]
                ]
            ),
            [Unneeded]
        );
        assert_eq!(
            classes(
                2,
                &[
                    vec![None, Some(vec![write(x)])],
                    vec![Some(vec![read(x + 64)]), None]
                ]
            ),
            [Unneeded]
        );
        // Another tile's L1: a unicast and a multicast write, read by the tile itself.
        let c = coords(3);
        let wl1 = [
            op::WRITE_L1,
            c[0].0 as u32,
            c[0].1 as u32,
            0x8000,
            0x1000,
            64,
            0,
            0,
        ];
        let rl1 = [
            op::READ_L1,
            c[0].0 as u32,
            c[0].1 as u32,
            0x8000,
            0x2000,
            64,
            0,
            0,
        ];
        let corners = tt_isa::dm::mcast_corners(c[0], c[1]);
        let mcast = [op::WRITE_L1_MCAST, corners, 0, 0x8000, 0x1000, 64, 0, 0];
        assert_eq!(
            classes(
                3,
                &[
                    vec![None, None, Some(vec![wl1])],
                    vec![Some(vec![rl1]), None, None]
                ]
            ),
            [Full]
        );
        assert_eq!(
            classes(
                3,
                &[
                    vec![None, None, Some(vec![mcast])],
                    vec![Some(vec![rl1]), None, None]
                ]
            ),
            [Full]
        );
        // The multicast's rectangle stops at unit 1: unit 2's L1 is not written.
        let rl1_2 = [
            op::READ_L1,
            c[2].0 as u32,
            c[2].1 as u32,
            0x8000,
            0x2000,
            64,
            0,
            0,
        ];
        let mut w2 = vec![None, None, None];
        w2[2] = Some(vec![rl1_2]);
        assert_eq!(
            classes(3, &[vec![Some(vec![mcast]), None, None], w2]),
            [Unneeded]
        );
        // Two units' multicasts into different tiles: ordered where their trees share a router
        // (NoC #1 goes to lower columns, so 3 to 1 and 4 to 2 meet at 2 and 3), not where they
        // share none.
        let cast = |to: u8| {
            let corners = tt_isa::dm::mcast_corners((to, 2), (to, 2));
            Some(vec![[
                op::WRITE_L1_MCAST,
                corners,
                0,
                0x8000,
                0x1000,
                64,
                0,
                0,
            ]])
        };
        let none = || vec![None; 6];
        let [mut first, mut meets, mut apart] = [none(), none(), none()];
        first[2] = cast(1);
        meets[3] = cast(2);
        apart[5] = cast(5);
        assert_eq!(classes(6, &[first.clone(), meets]), [Full]);
        assert_eq!(classes(6, &[first, apart]), [Unneeded]);
        // Whatever the analysis cannot place depends on everything.
        let host = [op::HOST_READ, 0, 0, 0, 0x1000, 64, 0, 0];
        assert_eq!(
            classes(
                2,
                &[
                    vec![None, Some(vec![local()])],
                    vec![Some(vec![host]), None]
                ]
            ),
            [Full]
        );
    }

    #[test]
    fn an_op_s_units_find_their_dependencies_before_any_records_its_own() {
        let _probes = probes_read();
        use Class::*;
        let x = 0x40_0000;
        // Unit 2 writes in op 0; in op 1 unit 1 writes the same bytes and unit 0 reads them: unit
        // 0 follows unit 2's op 0, not unit 1's share of its own op.
        let a = analyse(
            &capture(
                3,
                &[
                    vec![None, None, Some(vec![write(x)])],
                    vec![Some(vec![read(x)]), Some(vec![write(x)]), None],
                ],
            ),
            &coords(3),
            &BTreeSet::new(),
        );
        assert_eq!(a.deps_of(1)[&0], BTreeMap::from([(2, 0)]));
        assert_eq!(a.classes, [Full]);
        // Some of the units since: sparse.
        assert_eq!(
            classes(
                3,
                &[
                    vec![None, Some(vec![write(x)]), Some(vec![write(x + 64)])],
                    vec![Some(vec![read(x)]), None, None]
                ]
            ),
            [Sparse]
        );
        // A run: op 2 depends on op 0 across the unneeded barrier after op 0, so the barrier
        // after op 1 is kept.
        assert_eq!(
            classes(
                2,
                &[
                    vec![None, Some(vec![write(x)])],
                    vec![Some(vec![local()]), None],
                    vec![Some(vec![read(x)]), None],
                ]
            ),
            [Unneeded, Full]
        );
    }

    #[test]
    fn an_indexed_record_s_extent_is_every_row_s() {
        let _probes = probes_read();
        // Tables over 1 to 8 channels, 4 to 13 tile columns, views from tile 0 and 7, of 1 to
        // 9,000 rows (past twice `EDGE_TILE_ROWS` tile rows, where only the ends are taken); a
        // select and a scatter of columns 1..4: the extents found equal every row's.
        let channels = [0u8, 2, 5, 1, 7, 3, 6, 4];
        for n in [1u8, 2, 3, 5, 8] {
            for ct in [4u32, 5, 8, 13] {
                for rows in [1u32, 31, 1000, 1023, 1025, 9000] {
                    for first in [0u32, 7] {
                        let table = record::TensorRef {
                            n,
                            channels,
                            base: [
                                0x10_0000, 0x20_0000, 0x30_0000, 0x8000, 0x4_0000, 0, 64, 0x9_0000,
                            ],
                            first,
                            ct,
                            col_tiles: 0,
                            slot: 0,
                        }
                        .encode();
                        for (head, flags) in [
                            (record::SELECT_ROWS, 0),
                            (record::SELECT_ROWS, record::SELECT_ROWS_DENSE),
                            (record::SCATTER_ROWS, 0),
                            (record::SCATTER_ROWS, record::scatter_rows_dense(1)),
                            (record::SCATTER_ROWS, record::scatter_rows_dense(4)),
                        ] {
                            let rec = [
                                [head, 0x2_0000, 3, rows, 1, 3, 0x3_0000, flags],
                                table[0],
                                table[1],
                            ];
                            let mut every: BTreeMap<u8, (u64, u64)> = BTreeMap::new();
                            for v in 0..rows {
                                let mut emit = |w: [u32; 8]| {
                                    let (lo, hi) = (u64::from(w[3]), u64::from(w[3] + w[5]));
                                    let e = every.entry(w[1] as u8).or_insert((lo, hi));
                                    *e = (e.0.min(lo), e.1.max(hi));
                                    Ok(())
                                };
                                let r = match head {
                                    record::SELECT_ROWS => {
                                        record::expand_reads(&rec, |_| v, &mut emit)
                                    }
                                    _ => record::expand_writes(&rec, |_| v, &mut emit),
                                };
                                r.unwrap();
                            }
                            let mut out = Vec::new();
                            indexed(&rec, &mut out);
                            let sampled: BTreeMap<u8, (u64, u64)> = out
                                .iter()
                                .map(|a| match *a {
                                    Access::Range {
                                        space: Space::Gddr(c),
                                        lo,
                                        hi,
                                        write,
                                    } => {
                                        assert_eq!(write, head == record::SCATTER_ROWS);
                                        (c, (lo, hi))
                                    }
                                    other => panic!("{other:?}"),
                                })
                                .collect();
                            assert_eq!(
                                sampled, every,
                                "{head:#x} {flags}, {n} channels, {ct} columns, {rows} rows, from tile \
                                 {first}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Each unit's barrier entries: `(target, wait, stands for)`.
    fn barriers_of(c: &Capture, u: usize) -> Vec<(u32, bool, u32)> {
        c.units[u]
            .stream
            .iter()
            .filter(|e| e[0] == op::BARRIER)
            .map(|e| (e[1], e[4] == 1, e[tt_isa::dm::BARRIER_STANDS_FOR]))
            .collect()
    }

    #[test]
    fn pruning_merges_a_run_and_renumbers_its_barriers() {
        let _probes = probes_read();
        let x = 0x40_0000;
        // Op 0 on units 0 and 1, op 1 on unit 1 alone (its own tiles), op 2 on unit 0 reading
        // what unit 1 wrote in op 1, op 3 on unit 2 alone.
        let ops = vec![
            vec![Some(vec![write(x)]), Some(vec![write(x + 64)]), None],
            vec![None, Some(vec![read(x + 64), write(x + 128)]), None],
            vec![Some(vec![read(x + 128)]), None, None],
            vec![None, None, Some(vec![local()])],
        ];
        let mut c = capture(3, &ops);
        let a = analyse(&c, &coords(3), &BTreeSet::new());
        assert_eq!(a.classes, [Class::Unneeded, Class::Full, Class::Unneeded]);
        let keep = keep_from(&a);
        assert_eq!(keep, [false, true, false, true]);
        // As the session sets them in the profile mode (F3): one op each.
        for (o, unread) in c.ops.iter_mut().zip(&a.unread) {
            o.writes_unread = unread.iter().map(|(&u, &f)| (u, [f as u16, 1])).collect();
        }
        let p = prune(&mut c, &keep).unwrap();
        assert_eq!(p.ops, [4, 2]);
        // Run 0 (ops 0-1): units 0 and 1 arrive, target 2; run 1 (ops 2-3): units 0 and 2, 4.
        assert_eq!(p.arrivals, [5, 4]);
        assert_eq!(c.barriers, 4);
        assert_eq!(barriers_of(&c, 0), [(2, false, 0), (4, false, 0)]);
        // Unit 1: its arrival at op 0 goes, its wait before op 1 (for op 0) stands for nothing.
        assert_eq!(barriers_of(&c, 1), [(2, false, 0), (4, true, 1)]);
        // Unit 2: its wait before op 3 is for run 0, then it arrives at run 1.
        assert_eq!(barriers_of(&c, 2), [(2, true, 1), (4, false, 0)]);
        // The ops: two, each unit's range its entries.
        assert_eq!(c.ops.len(), 2);
        assert_eq!(c.ops[0].label, "l + l");
        // A run's unread writes are its ops' summed: unit 0's write in op 0 ends where op 1's
        // read starts; unit 1's are read by ops 1 and 2; op 2 writes nothing and op 3 is last.
        assert_eq!(c.ops[0].writes_unread, [(0, [1, 1]), (1, [0, 2])]);
        assert_eq!(c.ops[1].writes_unread, [(0, [1, 1]), (2, [0, 1])]);
        for (u, uc) in c.units.iter().enumerate() {
            let covered: usize = c.ops.iter().map(|o| o.entries[u].len()).sum();
            let trailing = uc.stream.len() - c.ops.iter().map(|o| o.entries[u].end).max().unwrap();
            assert_eq!(
                covered + trailing,
                uc.stream.len(),
                "unit {u}: every entry is an op's or the end's"
            );
        }
    }

    #[test]
    fn a_wait_for_a_run_its_unit_arrives_at_later_is_refused() {
        let _probes = probes_read();
        // A stream whose arrival at op 0 is missing, and whose wait for op 1 sits before op 1's
        // own arrival: the checks refuse it, and nothing changes.
        let mut c = capture(
            2,
            &[
                vec![Some(vec![local()]), Some(vec![local()])],
                vec![Some(vec![local()]), Some(vec![local()])],
            ],
        );
        c.units[1]
            .stream
            .insert(1, [op::BARRIER, 4, 1, 2, 1, 1, 1, 0]);
        for o in &mut c.ops {
            let r = &mut o.entries[1];
            *r = if r.start == 0 {
                0..r.end + 1
            } else {
                r.start + 1..r.end + 1
            };
        }
        let before = c.units[1].stream.clone();
        assert!(prune(&mut c, &[false, true]).is_err());
        assert_eq!(c.units[1].stream, before);
    }

    /// A random capture on `n` units for the reference comparison: each op on a random set of
    /// units, each running GDDR reads and writes on four channels, reads, writes and credits of
    /// its peers' L1, local entries, now and then a move that cannot be placed or a `PAIR_CALL`
    /// (its two sections GDDR moves, the calls out of stream order on some units), and some ops
    /// declaring a tensor their moves may or may not reach.
    fn random_capture(seed: u64, n: usize, ops: usize) -> Capture {
        let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut next = move |m: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % m.max(1)
        };
        let gddr = |op: u32, ch: u64, at: u64, len: u64| {
            [
                op,
                ch as u32,
                0,
                (64 * at) as u32,
                0x1000,
                (64 * len) as u32,
                0,
                0,
            ]
        };
        let mut plan: Vec<Vec<Option<Vec<[u32; 8]>>>> = Vec::new();
        for _ in 0..ops {
            let mut per = Vec::new();
            let mut any = false;
            for u in 0..n {
                let runs = next(3) != 0 || (!any && u + 1 == n);
                if !runs {
                    per.push(None);
                    continue;
                }
                any = true;
                let mut e = Vec::new();
                for _ in 0..next(6) {
                    let peer = next(n as u64) as u8;
                    e.push(match next(20) {
                        0..=4 => gddr(op::READ, next(4), next(48), 1 + next(4)),
                        5..=8 => gddr(op::WRITE, next(4), next(48), 1 + next(4)),
                        9..=10 => l1(op::READ_L1, peer, 0x2_0000 + 64 * next(16) as u32),
                        11..=12 => l1(op::WRITE_L1, peer, 0x2_0000 + 64 * next(16) as u32),
                        13 => [op::CREDIT, u32::from(peer) + 1, 2, 0x1_0000, 1, 0, 0, 0],
                        14 => [0xEE, 0, 0, 0, 0, 0, 0, 0],
                        15..=16 => [op::PAIR_CALL, 0, 0, 0, 0, 0, 0, 0],
                        _ => local(),
                    });
                }
                per.push(Some(e));
            }
            plan.push(per);
        }
        let mut c = capture(n, &plan);
        for (u, uc) in c.units.iter_mut().enumerate() {
            let mut calls: Vec<usize> = (0..uc.stream.len())
                .filter(|&i| uc.stream[i][0] == op::PAIR_CALL)
                .collect();
            if u % 2 == 1 {
                calls.reverse();
            }
            uc.pending_sections = (0..2 * calls.len())
                .map(|_| {
                    (0..1 + next(3))
                        .map(|_| {
                            let kind = if next(2) == 0 { op::READ } else { op::WRITE };
                            gddr(kind, next(4), next(48), 1 + next(4))
                        })
                        .collect()
                })
                .collect();
            uc.pair_calls = calls;
        }
        for (k, rec) in c.ops.iter_mut().enumerate() {
            if next(4) == 0 {
                let id =
                    crate::graph::TensorId::of(&crate::tensor::Placement::with_serial(k as u64));
                let declared = crate::graph::Declared {
                    id,
                    gddr: vec![(next(4) as u8, 64 * next(48), 64 * (1 + next(4)))],
                };
                let mut desc = crate::graph::OpDesc::test();
                desc.reads.push(declared);
                rec.desc = std::sync::Arc::new(desc);
            }
        }
        c
    }

    /// [`analyse`] against [`reference::analyse`], the analysis before it was made cheaper, on
    /// `c`: every field the same, each op's dependencies whole.
    fn same_as_reference(c: &Capture, n: usize, what: &str) {
        let at = coords(n);
        let a = analyse(c, &at, &BTreeSet::new());
        let r = reference::analyse(c, &at, &BTreeSet::new());
        assert_eq!(a.ops, r.ops, "{what}: ops");
        for (k, deps) in r.deps.iter().enumerate() {
            assert_eq!(&a.deps_of(k), deps, "{what}: op {k}'s dependencies");
        }
        assert_eq!(a.classes, r.classes, "{what}: classes");
        assert_eq!(a.unknown, r.unknown, "{what}: unknown moves");
        assert_eq!(a.unseen, r.unseen, "{what}: unseen tensors");
        assert_eq!(a.unread, r.unread, "{what}: unread writes");
    }

    /// The cheaper analysis is the reference one, field by field, over random
    /// captures of every size and the sweep's shapes. Watched failing (2026-12-08) by each of: an
    /// unplaced move's floor naming the wrong unit, a class that ignores the floor, and an extent
    /// search that counts a move starting at an extent's end as reaching it.
    #[test]
    fn the_analysis_is_the_reference_field_by_field() {
        let _probes = probes_read();
        for seed in 0..400u64 {
            let n = 2 + (seed % 9) as usize;
            let ops = 1 + (seed * 7 % 60) as usize;
            same_as_reference(&random_capture(seed, n, ops), n, &format!("seed {seed}"));
        }
        // The sweep's chain, a barrier needed every third op, an unplaced move early.
        let units = 24;
        let ops: Vec<Vec<Option<Vec<[u32; 8]>>>> = (0..90)
            .map(|k| {
                (0..units)
                    .map(|u| {
                        let from = if k % 3 == 2 { (u + 1) % units } else { u };
                        let act =
                            |k: usize, u: usize| 0x1000_0000 + (((k % 2) * units + u) * 64) as u32;
                        let mut e = vec![
                            read(((k * units + u) * 64) as u32),
                            read(act(k, from)),
                            write(act(k + 1, u)),
                        ];
                        if k == 2 && u == 5 {
                            e.push([0xEE, 0, 0, 0, 0, 0, 0, 0]);
                        }
                        Some(e)
                    })
                    .collect()
            })
            .collect();
        same_as_reference(&capture(units, &ops), units, "the sweep's chain");
    }

    /// Multi-unit `Access::Unknown` soundness regression: when op `k` has `Access::Unknown` on
    /// multiple units (directly or via `unseen_tensors`) and op `k + 1` runs only on the last of
    /// those units with no tracked GDDR overlap, the barrier after op `k` must NOT be classified
    /// `Unneeded` (and an op on a third unit must depend on every unknown unit of op `k`).
    #[test]
    fn multi_unit_unknown_keeps_barrier_for_every_unit() {
        let _probes = probes_read();
        use Class::*;
        let unknown = [0xEE, 0, 0, 0, 0, 0, 0, 0];

        // Case 1: op 0 has `Access::Unknown` on units 0 and 1; op 1 runs only on unit 1.
        let c1 = capture(
            2,
            &[
                vec![Some(vec![unknown]), Some(vec![unknown])],
                vec![None, Some(vec![local()])],
            ],
        );
        let a1 = analyse(&c1, &coords(2), &BTreeSet::new());
        assert_eq!(a1.classes, [Full]);
        assert_eq!(a1.deps_of(1)[&1], BTreeMap::from([(0, 0)]));
        same_as_reference(&c1, 2, "multi-unit unknown at op 0");

        // Case 2: op 1 (after a kept barrier, so `start == 1`) has `Access::Unknown` on units 0
        // and 1; op 2 runs only on unit 1 with no range overlap.
        let c2 = capture(
            3,
            &[
                vec![None, None, Some(vec![write(0x4000)])],
                vec![Some(vec![unknown]), Some(vec![unknown]), None],
                vec![None, Some(vec![local()]), None],
            ],
        );
        let a2 = analyse(&c2, &coords(3), &BTreeSet::new());
        assert_eq!(a2.classes, [Full, Full]);
        assert_eq!(a2.deps_of(2)[&1], BTreeMap::from([(0, 1), (2, 0)]));
        same_as_reference(&c2, 3, "multi-unit unknown after kept barrier");

        // Case 3: `unseen_tensors` pushes `Access::Unknown` onto every unit of op 0; op 1 runs
        // only on unit 1.
        let mut c3 = capture(
            2,
            &[
                vec![Some(vec![local()]), Some(vec![local()])],
                vec![None, Some(vec![local()])],
            ],
        );
        c3.ops[0].desc = std::sync::Arc::new(crate::graph::OpDesc {
            reads: vec![crate::graph::Declared::test(1, vec![(0, 0x40_0000, 64)])],
            ..crate::graph::OpDesc::test()
        });
        let a3 = analyse(&c3, &coords(2), &BTreeSet::new());
        assert_eq!(a3.unseen.len(), 1);
        assert_eq!(a3.classes, [Full]);
        assert_eq!(a3.deps_of(1)[&1], BTreeMap::from([(0, 0)]));
        same_as_reference(&c3, 2, "multi-unit unseen tensor");

        // Case 4: op 1 on unit 2 must depend on both unit 0 and unit 1 from op 0 (`Full`, not
        // `Sparse`).
        let c4 = capture(
            3,
            &[
                vec![Some(vec![unknown]), Some(vec![unknown]), None],
                vec![None, None, Some(vec![local()])],
            ],
        );
        let a4 = analyse(&c4, &coords(3), &BTreeSet::new());
        assert_eq!(a4.classes, [Full]);
        assert_eq!(a4.deps_of(1)[&2], BTreeMap::from([(0, 0), (1, 0)]));
        same_as_reference(&c4, 3, "multi-unit unknown seen by third unit");
    }

    /// `SpaceMemory` coalesces contiguous tracked spans on writes and adjacent identical segments
    /// on reads, avoids splitting when a read is already recorded, preserves untracked gaps, and
    /// handles `Readers` promotion (`Empty` -> `Small` -> `Many`) with copy-on-write splits.
    #[test]
    fn space_memory_coalesces_preserving_gaps_and_cow_readers() {
        let mut mem = SpaceMemory::from_intervals(&[(0, 1000), (2000, 3000)]);
        assert_eq!(mem.map.len(), 2);

        // Fragment 0..1000 across 8 writers and 8 readers (promotes `Readers` to `Many`).
        for i in 0..8u64 {
            mem.record(i * 100, (i + 1) * 100, true, i as u16, i as u32 + 1);
        }
        for r in 0..8u16 {
            mem.record(50, 950, false, r, 10 + u32::from(r));
        }
        assert!(mem.map.len() > 4);

        // Split a `Many` segment and mutate one side: the other side must stay unchanged (COW).
        mem.record(200, 250, false, 9, 50);
        let mut acc_left = DepAcc::default();
        mem.depends(200, 250, true, &mut acc_left);
        assert!(acc_left.mask.contains(9) && acc_left.vals[9] == 50);
        let mut acc_right = DepAcc::default();
        mem.depends(250, 300, true, &mut acc_right);
        assert!(!acc_right.mask.contains(9));
        for r in 0..8u16 {
            assert!(acc_right.mask.contains(r));
            assert_eq!(acc_right.vals[usize::from(r)], 10 + u32::from(r));
        }

        // Write across both tracked spans and the untracked gap: collapses back to 2 segments,
        // keeping the gap 1000..2000 untracked.
        mem.record(0, 3000, true, 12, 100);
        let spans: Vec<(u64, u64)> = mem.map.iter().map(|(&s, g)| (s, g.end)).collect();
        assert_eq!(spans, vec![(0, 1000), (2000, 3000)]);

        // Partial read splits 0..1000; subsequent broader read by the same unit coalesces back.
        mem.record(0, 500, false, 3, 101);
        assert_eq!(mem.map.len(), 3);
        mem.record(0, 1000, false, 3, 102);
        assert_eq!(mem.map.len(), 2);

        // Re-reading an interior subrange already recorded for `(3, 102)` does not split.
        mem.record(100, 400, false, 3, 102);
        assert_eq!(mem.map.len(), 2);
    }

    /// A fragmented multi-op GDDR workload (varying-offset activation writes, broad channel-wide
    /// indexed-style reads across > 5 units, untracked weight reads, and occasional multi-unit
    /// `Access::Unknown`) matches `reference::analyse` field by field.
    #[test]
    fn fragmented_gddr_matches_reference() {
        let _probes = probes_read();
        let n = 12usize;
        let ops_n = 80usize;
        let mut x = 0x517c_c1b7_2722_0a95u64;
        let mut next = move |m: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % m.max(1)
        };
        let gddr = |op: u32, ch: u64, at: u64, len: u64| {
            [op, ch as u32, 0, at as u32, 0x1000, len as u32, 0, 0]
        };
        let mut plan: Vec<Vec<Option<Vec<[u32; 8]>>>> = Vec::with_capacity(ops_n);
        for k in 0..ops_n {
            let mut per = Vec::with_capacity(n);
            for u in 0..n {
                let mut e = Vec::new();
                // Untracked weight read in a high address range never written.
                e.push(gddr(
                    op::READ,
                    u as u64 % 8,
                    0x2000_0000 + (k * n + u) as u64 * 64,
                    64,
                ));
                if k % 11 == 5 {
                    // Broad channel-wide read (indexed-style) across all units on channel 0..4.
                    e.push(gddr(op::READ, u as u64 % 4, 0x10_0000, 0x10000));
                } else if k % 11 == 10 {
                    // Broad overwrite collapsing fragmented spans.
                    e.push(gddr(
                        op::WRITE,
                        u as u64 % 4,
                        0x10_0000 + (u as u64 / 4) * 0x4000,
                        0x4000,
                    ));
                } else {
                    // Fragmented varying-offset reads & writes inside 0x10_0000..0x11_0000.
                    let ch = next(4);
                    let w_off = 0x10_0000 + next(240) * 256;
                    let w_len = (1 + next(8)) * 256;
                    let r_off = 0x10_0000 + next(240) * 256;
                    let r_len = (1 + next(8)) * 256;
                    e.push(gddr(op::READ, ch, r_off, r_len));
                    e.push(gddr(op::WRITE, ch, w_off, w_len));
                }
                if k == 23 && (u == 2 || u == 7) {
                    e.push([0xEE, 0, 0, 0, 0, 0, 0, 0]);
                }
                per.push(Some(e));
            }
            plan.push(per);
        }
        same_as_reference(&capture(n, &plan), n, "fragmented GDDR workload");
    }

    /// Stress benchmark on a fragmented multi-op GDDR capture (120 units, 8 channels, varying
    /// write offsets + periodic broad channel-wide indexed reads + untracked weight reads),
    /// comparing `analyse` against `reference::analyse` on a 250-op slice and sweeping up to 2000
    /// ops. Run in release:
    /// `cargo test -p tt-kernels --release --lib barrier_analysis_fragmented_gddr_benchmark -- --ignored --nocapture`
    #[test]
    #[ignore = "a timing sweep, not a gate"]
    fn barrier_analysis_fragmented_gddr_benchmark() {
        use crate::startup::Stage;
        const UNITS: usize = 120;
        let build = |ops_n: usize| -> Capture {
            let mut x = 0x1234_5678_9abc_def1u64;
            let mut next = move |m: u64| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x % m.max(1)
            };
            let gddr = |op: u32, ch: u64, at: u64, len: u64| {
                [op, ch as u32, 0, at as u32, 0x1000, len as u32, 0, 0]
            };
            let mut plan: Vec<Vec<Option<Vec<[u32; 8]>>>> = Vec::with_capacity(ops_n);
            for k in 0..ops_n {
                let mut per = Vec::with_capacity(UNITS);
                for u in 0..UNITS {
                    let ch = (u % 8) as u64;
                    let mut e = Vec::with_capacity(4);
                    // Untracked weight read.
                    e.push(gddr(
                        op::READ,
                        ch,
                        0x4000_0000 + ((k * UNITS + u) as u64) * 2048,
                        2048,
                    ));
                    if k % 10 == 9 {
                        // Broad indexed-style read spanning the entire activation arena on `ch`.
                        e.push(gddr(op::READ, ch, 0x0100_0000, 0x0020_0000));
                    } else if k % 10 == 4 {
                        // Large contiguous write reusing a slice of the arena.
                        let slice = (u / 8) as u64;
                        e.push(gddr(
                            op::WRITE,
                            ch,
                            0x0100_0000 + slice * 0x0002_0000,
                            0x0002_0000,
                        ));
                    } else {
                        // Fragmented reads and writes at varying offsets across the 2 MiB arena.
                        let w_off = 0x0100_0000 + next(8192) * 256;
                        let w_len = (1 + next(8)) * 256;
                        let r_off = 0x0100_0000 + next(8192) * 256;
                        let r_len = (1 + next(8)) * 256;
                        e.push(gddr(op::READ, ch, r_off, r_len));
                        e.push(gddr(op::WRITE, ch, w_off, w_len));
                    }
                    per.push(Some(e));
                }
                plan.push(per);
            }
            capture(UNITS, &plan)
        };
        let stages = [
            Stage::Footprints,
            Stage::Segments,
            Stage::Dependencies,
            Stage::Classes,
            Stage::Unread,
        ];
        let thread = std::thread::current().name().unwrap_or("").to_string();
        let stage_time = |stage| {
            crate::startup::report()
                .get(&thread, stage)
                .map_or(0.0, |t| t.inclusive.as_secs_f64())
        };
        let at = coords(UNITS);
        let c_cmp = build(250);
        let t_ref = std::time::Instant::now();
        let r = reference::analyse(&c_cmp, &at, &BTreeSet::new());
        let ref_s = t_ref.elapsed().as_secs_f64();
        let t_opt = std::time::Instant::now();
        let a = analyse(&c_cmp, &at, &BTreeSet::new());
        let opt_s = t_opt.elapsed().as_secs_f64();
        assert_eq!(a.classes, r.classes);
        for (k, deps) in r.deps.iter().enumerate() {
            assert_eq!(&a.deps_of(k), deps);
        }
        println!(
            "250-op fragmented GDDR (120 units): reference={ref_s:.3}s, analyse={opt_s:.3}s ({:.1}x speedup)",
            ref_s / opt_s.max(1e-9)
        );
        println!(
            "| ops | footprints s | segments s | dependencies s | classes s | unread s | total s |"
        );
        println!("|--:|--:|--:|--:|--:|--:|--:|");
        for ops_n in [500usize, 1000, 2000] {
            let c = build(ops_n);
            let before: Vec<f64> = stages.iter().map(|&s| stage_time(s)).collect();
            let t0 = std::time::Instant::now();
            let _ = analyse(&c, &at, &BTreeSet::new());
            let total = t0.elapsed().as_secs_f64();
            let after: Vec<f64> = stages.iter().map(|&s| stage_time(s)).collect();
            let cols: Vec<String> = after
                .iter()
                .zip(&before)
                .map(|(a, b)| format!("{:.3}", a - b))
                .collect();
            println!("| {ops_n} | {} | {total:.3} |", cols.join(" | "));
        }
    }

    /// How barrier analysis and pruning grow with a capture's ops, by stage
    /// (`docs/guide/traced-execution.md`): host-only, so the growth of each loop is read without
    /// a card. A chain of ops on 120 units, each unit reading a weight of its own and the
    /// activation its own unit wrote, and every eighth op the next unit's (a barrier kept), or
    /// never (one run pruned whole); each also with one move that cannot be placed early on. `TT_SWEEP_OPS=500,1000,2000` sets the
    /// lengths. Run in release:
    /// `cargo test -p tt-kernels --release --lib barrier_analysis_by_capture_length -- --ignored --nocapture`.
    #[test]
    #[ignore = "a timing sweep, not a gate"]
    fn barrier_analysis_by_capture_length() {
        use crate::startup::Stage;
        const UNITS: usize = 120;
        let lengths: Vec<usize> = std::env::var("TT_SWEEP_OPS")
            .ok()
            .map(|v| v.split(',').map(|n| n.trim().parse().unwrap()).collect())
            .unwrap_or_else(|| vec![500, 1000, 2000, 4000]);
        let stages = [
            Stage::Footprints,
            Stage::Segments,
            Stage::Dependencies,
            Stage::Classes,
            Stage::Unread,
        ];
        let thread = std::thread::current().name().unwrap_or("").to_string();
        let stage_time = |stage| {
            crate::startup::report()
                .get(&thread, stage)
                .map_or(0.0, |t| t.inclusive.as_secs_f64())
        };
        println!(
            "| every | unknown | ops | footprints s | segments s | dependencies s | classes s | unread s | prune s | kept |"
        );
        println!("|--:|---|--:|--:|--:|--:|--:|--:|--:|--:|");
        // A barrier the data needs every `every` ops (0: none, one run pruned whole).
        for (every, unknown) in [(8, false), (8, true), (0, false), (0, true)] {
            for &n in &lengths {
                let act = |k: usize, u: usize| 0x1000_0000 + (((k % 2) * UNITS + u) * 64) as u32;
                let ops: Vec<Vec<Option<Vec<[u32; 8]>>>> = (0..n)
                    .map(|k| {
                        (0..UNITS)
                            .map(|u| {
                                let from = if every > 0 && k % every == every - 1 {
                                    (u + 1) % UNITS
                                } else {
                                    u
                                };
                                // Over eight channels, as a session's tensors are.
                                let on = |mut e: [u32; 8], ch: usize| {
                                    e[1] = (ch % 8) as u32;
                                    e
                                };
                                let mut e = vec![
                                    on(read(((k * UNITS + u) * 64) as u32), u),
                                    on(read(act(k, from)), from),
                                    on(write(act(k + 1, u)), u),
                                ];
                                if unknown && k == 2 && u == 0 {
                                    e.push([0xEE, 0, 0, 0, 0, 0, 0, 0]);
                                }
                                Some(e)
                            })
                            .collect()
                    })
                    .collect();
                let mut c = capture(UNITS, &ops);
                let before: Vec<f64> = stages.iter().map(|&s| stage_time(s)).collect();
                let a = analyse(&c, &coords(UNITS), &BTreeSet::new());
                let after: Vec<f64> = stages.iter().map(|&s| stage_time(s)).collect();
                let at = std::time::Instant::now();
                let keep = keep_from(&a);
                let kept = keep.iter().filter(|&&k| k).count();
                prune(&mut c, &keep).unwrap();
                let pruned = at.elapsed().as_secs_f64();
                let t: Vec<String> = after
                    .iter()
                    .zip(&before)
                    .map(|(a, b)| format!("{:.3}", a - b))
                    .collect();
                println!(
                    "| {every} | {unknown} | {n} | {} | {pruned:.3} | {kept} |",
                    t.join(" | ")
                );
            }
        }
    }
}
