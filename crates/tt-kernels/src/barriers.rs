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

use std::collections::BTreeMap;
use std::fmt::Write as _;

mod access;
mod analysis;
mod checks;
mod footprint;
mod memory;
mod prune;
/// The analysis as it stood before it was made cheaper, kept for the tests to hold
/// [`analyse`] to field by field: every dependency, class, unseen tensor and unread flag.
#[cfg(test)]
pub(crate) mod reference;
#[cfg(test)]
mod tests;

pub use access::{credit_word_owner, CreditWord};
#[cfg(test)]
use analysis::unread;
pub(crate) use analysis::{analyse, parallel_map};
pub(crate) use checks::{
    check_parts, landing, others_touch_l1, read_before_written, undeclared_move,
};
pub use prune::Pruned;
pub(crate) use prune::{keep_from, prune};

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
    ///
    /// [`unread`]: analysis::unread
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
