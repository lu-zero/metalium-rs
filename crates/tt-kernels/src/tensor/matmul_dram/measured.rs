//! The blocks this process has measured: the questions, their answers, and who is asking.

use super::choices_file::{
    decode_choice, decode_thin, disk_choices, encode_choice, encode_thin, encode_times, persist,
};
use super::reads::Reuse;
use super::thin::{thin_measured_trials, ThinChoice, ThinQuestion, ThinTrials};
use crate::matmul::{Fidelity, SrcRoute};

/// Who chose a product's block ([`ProductPlan`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum BlockSource {
    /// The planner's model, as the mode asks ([`BlockStream::Auto`]).
    Planner,
    /// The planner's model under [`BlockStream::Measured`]: nothing was timed for this product (a
    /// capture that applies a plan, measurement off or failed, a batched product), or what was
    /// does not fit here.
    Unmeasured,
    /// Timed on the card by this process.
    Measured,
    /// Timed by an earlier process, read from the choices' file ([`use_block_cache`]).
    File,
    /// Asked for by the caller or `TT_MATMUL_BLOCK`.
    Forced,
}

impl std::fmt::Display for BlockSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.pad(match self {
            BlockSource::Planner => "planner",
            BlockSource::Unmeasured => "planner, not measured",
            BlockSource::Measured => "measured",
            BlockSource::File => "file",
            BlockSource::Forced => "forced",
        })
    }
}

/// The questions whose choice was read from the file, in their `Debug` form as it keeps them.
pub(in crate::tensor) fn from_file(
) -> std::sync::MutexGuard<'static, std::collections::HashSet<String>> {
    static FROM_FILE: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<String>>> =
        std::sync::OnceLock::new();
    FROM_FILE.get_or_init(Default::default).lock().unwrap()
}

/// Who chose what [`measured_choice`] answers for `q`. A choice kept without times is the
/// planner's: nothing was timed.
pub(in crate::tensor) fn block_source(q: &BlockQuestion) -> BlockSource {
    let timed = measurements().get(q).is_some_and(|m| m.1.is_some());
    match timed {
        false => BlockSource::Unmeasured,
        true if from_file().contains(&format!("{q:?}")) => BlockSource::File,
        true => BlockSource::Measured,
    }
}

/// [`block_source`] of a one-tile-row product's question.
pub(super) fn thin_source(q: &ThinQuestion) -> BlockSource {
    if from_file().contains(&format!("{q:?}")) {
        return BlockSource::File;
    }
    match thin_measured_trials(q) {
        Some(t) if !t.is_empty() => BlockSource::Measured,
        _ => BlockSource::Unmeasured,
    }
}

/// What a blocked product's block depends on ([`block_stream_plan`]): its tiles, which operands
/// are read transposed, units, route (its operands' formats) and fidelity, and the other paths'
/// modelled time.
/// [`BlockStream::Measured`] times each question once a process. Not the arena: a residency
/// plan pass plans in the whole arena and its planned capture below its region, which is placed
/// above what every op of the pass needed, so a block chosen in the pass is the capture's too;
/// one that does not fit where it is asked runs `Auto`'s ([`measured_fits`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlockQuestion {
    pub tiles: [usize; 3],
    /// `A` and `B` read transposed: a gradient's product of the same tiles is another question.
    pub transposed: [bool; 2],
    pub units: usize,
    pub route: SrcRoute,
    pub fidelity: Fidelity,
    pub(super) other_bits: u64,
}

impl BlockQuestion {
    /// The other paths' modelled time, us ([`blocked_paths_model`]).
    pub fn other_us(&self) -> f64 {
        f64::from_bits(self.other_bits)
    }
}

/// What [`BlockStream::Measured`] runs a question's product as: the block, and how its units
/// share their reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlockChoice {
    pub block: [usize; 3],
    pub reuse: Reuse,
}

/// A question's choice, and the times it was chosen by: `Auto`'s block (unpulled) and the
/// choice's, us. No times where it was not timed (a measurement that failed keeps `Auto`'s).
type Measurements =
    std::collections::HashMap<BlockQuestion, (Option<BlockChoice>, Option<[f64; 2]>)>;

fn measurements() -> std::sync::MutexGuard<'static, Measurements> {
    static MEASURED: std::sync::OnceLock<std::sync::Mutex<Measurements>> =
        std::sync::OnceLock::new();
    MEASURED.get_or_init(Default::default).lock().unwrap()
}

/// What was measured for `q` in this process: `Some(None)` where nothing blocks it (the other
/// paths run), `None` where it was not measured yet.
pub fn measured_choice(q: &BlockQuestion) -> Option<Option<BlockChoice>> {
    if let Some(m) = measurements().get(q) {
        return Some(m.0);
    }
    // Measured by an earlier process ([`use_block_cache`]): kept for this one. A choice that does
    // not fit where it is asked runs `Auto`'s, as a measured one does ([`measured_fits`]).
    let m = disk_choices()
        .as_ref()?
        .blocks
        .get(&format!("{q:?}"))
        .copied()?;
    from_file().insert(format!("{q:?}"));
    measurements().insert(*q, m);
    Some(m.0)
}

/// Keep `choice` as `q`'s for the rest of the process, with `times`, `[Auto's, the choice's]`
/// in us, if it was timed.
pub(crate) fn note_measured(
    q: BlockQuestion,
    choice: Option<BlockChoice>,
    times: Option<[f64; 2]>,
) {
    // Kept for later processes where it was decided: timed, or nothing to block. A measurement
    // that failed (a choice, no times) is this process's.
    if choice.is_none() || times.is_some() {
        persist(
            format!(
                "B\t{q:?}\t{}\t{}",
                encode_choice(choice),
                encode_times(times)
            ),
            |d| {
                d.blocks.insert(format!("{q:?}"), (choice, times));
            },
        );
    }
    measurements().insert(q, (choice, times));
}

/// Keep what a measurement of `q` came to: its choice and times, or, where it failed, `first`
/// (`Auto`'s block) without times.
pub(crate) fn note_measurement<E: std::fmt::Display>(
    q: BlockQuestion,
    first: BlockChoice,
    timed: std::result::Result<(BlockChoice, [f64; 2]), E>,
) {
    let (choice, times) = match timed {
        Ok((c, t)) => (c, Some(t)),
        Err(e) => {
            // Not silent: the product then runs `Auto`'s block for the rest of the process.
            eprintln!(
                "TT_MATMUL_BLOCK=measured: {:?} on {} units not measured ({e}); it runs Auto's \
                 block {:?}",
                q.tiles, q.units, first.block
            );
            (first, None)
        }
    };
    note_measured(q, Some(choice), times);
}

/// A question a measurement would have answered ([`BlockQuestion`] or [`ThinQuestion`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Question {
    Block(BlockQuestion),
    Thin(ThinQuestion),
}

/// The questions being measured now, each by one thread.
static ASKED: std::sync::Mutex<Vec<Question>> = std::sync::Mutex::new(Vec::new());
static ANSWERED: std::sync::Condvar = std::sync::Condvar::new();

/// A question this thread alone measures until it is dropped ([`ask`]).
pub(crate) struct Asking(Question);

/// Wait until no other thread is measuring `q`, then measure it alone: two cards built at once ask
/// the same questions, and one answer is both's. The caller looks for that answer first. A thread
/// that asked `q` again before dropping this would wait for itself: a measurement runs its product
/// with the block and the reuse it times, which asks nothing about it.
pub(crate) fn ask(q: Question) -> Asking {
    let mut asked = ASKED.lock().unwrap_or_else(|p| p.into_inner());
    while asked.contains(&q) {
        asked = ANSWERED.wait(asked).unwrap_or_else(|p| p.into_inner());
    }
    asked.push(q);
    Asking(q)
}

impl Drop for Asking {
    fn drop(&mut self) {
        let mut asked = ASKED.lock().unwrap_or_else(|p| p.into_inner());
        asked.retain(|q| *q != self.0);
        ANSWERED.notify_all();
    }
}

fn unanswered() -> std::sync::MutexGuard<'static, Vec<Question>> {
    static UNANSWERED: std::sync::Mutex<Vec<Question>> = std::sync::Mutex::new(Vec::new());
    UNANSWERED.lock().unwrap_or_else(|p| p.into_inner())
}

/// Keep `q` as a question this process left unanswered (`Session::set_measurement` off).
pub(crate) fn note_unanswered(q: Question) {
    let mut u = unanswered();
    if !u.contains(&q) {
        u.push(q);
    }
}

/// Every question the block cache had no answer for while measurement was off
/// (`Session::set_measurement`), in the order met: each ran what a failed measurement runs.
pub fn unanswered_questions() -> Vec<Question> {
    unanswered().clone()
}

/// Every candidate a measurement timed, with its time in us (the first time where it was timed
/// again), and the candidates that did not capture: what a choice was made from.
pub type Trials = (Vec<(BlockChoice, f64)>, Vec<BlockChoice>);

fn trials() -> std::sync::MutexGuard<'static, std::collections::HashMap<BlockQuestion, Trials>> {
    static TRIALS: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<BlockQuestion, Trials>>,
    > = std::sync::OnceLock::new();
    TRIALS.get_or_init(Default::default).lock().unwrap()
}

/// Keep what `q`'s measurement timed ([`measured_trials`]).
pub(crate) fn note_trials(q: BlockQuestion, t: Trials) {
    trials().insert(q, t);
}

/// What `q`'s measurement timed in this process, if it was measured: which candidates a choice
/// saw is a matter of the times (a climb follows them), so a block chosen in one context and
/// not another is told apart here (reached and slower, or never reached).
pub fn measured_trials(q: &BlockQuestion) -> Option<Trials> {
    trials().get(q).cloned()
}

/// Every question measured in this process, its choice, and `[Auto's, the choice's]` times, us.
pub fn measured() -> Vec<(BlockQuestion, Option<BlockChoice>, Option<[f64; 2]>)> {
    measurements()
        .iter()
        .map(|(q, (c, t))| (*q, *c, *t))
        .collect()
}

/// Forget every measurement: a gate's, to measure again.
pub fn forget_measured() {
    measurements().clear();
    trials().clear();
    from_file().clear();
    // What earlier processes measured is forgotten too (the file stays): the gate measures again.
    if let Some(d) = disk_choices().as_mut() {
        d.blocks.clear();
        d.thin.clear();
    }
    crate::shortlist::forget();
}

/// The candidates an earlier build's search of `q` among `candidates` kept, with their times, us
/// ([`crate::shortlist`]).
pub(crate) fn shortlisted(
    q: &BlockQuestion,
    candidates: &[BlockChoice],
) -> Option<Vec<(BlockChoice, f64)>> {
    crate::shortlist::kept(&format!("B {q:?}"), among_blocks(candidates))?
        .iter()
        .map(|(c, us)| Some((decode_choice(c)??, *us)))
        .collect()
}

/// Keep the fastest of `timed`, a full search of `q` among `candidates` ([`shortlisted`]).
pub(crate) fn note_shortlist(
    q: &BlockQuestion,
    candidates: &[BlockChoice],
    timed: &[(BlockChoice, f64)],
) {
    let best = crate::shortlist::best(timed, |c| std::mem::discriminant(&c.reuse));
    crate::shortlist::keep(
        format!("B {q:?}"),
        among_blocks(candidates),
        best.iter()
            .map(|&(c, us)| (encode_choice(Some(c)), us))
            .collect(),
    );
}

fn among_blocks(candidates: &[BlockChoice]) -> u64 {
    crate::shortlist::among(candidates.iter().map(|&c| encode_choice(Some(c))))
}

/// [`shortlisted`], of a one-tile-row product.
pub(crate) fn thin_shortlisted(
    q: &ThinQuestion,
    candidates: &[Option<ThinChoice>],
) -> Option<ThinTrials> {
    crate::shortlist::kept(&format!("T {q:?}"), among_thin(candidates))?
        .iter()
        .map(|(c, us)| Some((decode_thin(c)?, *us)))
        .collect()
}

/// [`note_shortlist`], of a one-tile-row product.
pub(crate) fn note_thin_shortlist(
    q: &ThinQuestion,
    candidates: &[Option<ThinChoice>],
    timed: &ThinTrials,
) {
    let best = crate::shortlist::best(timed, |c| c.map(|c| std::mem::discriminant(&c)));
    crate::shortlist::keep(
        format!("T {q:?}"),
        among_thin(candidates),
        best.iter().map(|&(c, us)| (encode_thin(c), us)).collect(),
    );
}

fn among_thin(candidates: &[Option<ThinChoice>]) -> u64 {
    crate::shortlist::among(candidates.iter().map(|&c| encode_thin(c)))
}
