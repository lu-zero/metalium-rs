//! A measured block choice (`docs/learnings/dataflow-compiler.md`, H9;
//! `tensor::BlockStream::Measured`): the first time a product's question is planned
//! (`tensor::BlockQuestion`), the session times its candidates (`tensor::block_stream_candidates`:
//! `Auto`'s block, unpulled and pulled, and the blocks measured fastest at prefill shapes), climbs
//! from the fastest one step at a time while a step gains (`tensor::block_stream_neighbours`), each
//! timed as a trace of the product alone (`Session::time_product`), and keeps the fastest for the
//! process. In a capture, the capture is paused for it (`Session::paused`).
//!
//! The claims, each product captured alone and replayed unless it says otherwise:
//! - **The choice is what was timed fastest, and the product is `Auto`'s bit for bit**: every
//!   candidate is the same product (ADR 0005). The gate scores the candidates itself
//!   (`Session::probe_block_scores`): the last listed is fastest and nothing off the list gains,
//!   so the session must time exactly the list and one round of its last's neighbours, each once,
//!   and choose the last, never `Auto`'s unpulled block: what runs is the measured choice.
//! - **The question the session asks is the one it says it asks** (`Session::block_question_of`).
//! - **A question is timed once a process**: a second product of the same shape scores nothing.
//! - **Only a trace's products are measured**: an eager product under `Measured` runs `Auto`'s
//!   block and times nothing (what is timed is a product inside a trace; an eager one also pays
//!   its planning every call).
//! - **A capture paused to measure is the capture unpaused**: a residency plan pass that measures
//!   inside it records the same ops and barriers, and on every unit the same records as the same
//!   plan pass once the choice is kept, but for one `op::KERNEL` setup run a pause on a unit
//!   whose tile state the unpaused pass carries from an earlier op (what the pause ran leaves
//!   that state unknown); its trace replays as the eager chain, bit for bit; and the planned
//!   capture applying its plan holds (it refuses a pass whose ops or tensors are not its own).
//! - **A measurement times its copies stored whole**, under a capture stored as layer sub-traces
//!   (silicon only).
//! - **Another build of the kernels times an earlier one's fastest alone** (`tt_kernels::shortlist`),
//!   and chooses as a full search does; one candidate off the time it took, or another key, and it
//!   searches in full.
//! - **The negative control:** a pause that does not move the capture's barrier targets and
//!   generations past what ran in it (`session::probe_pause_unrebased`) makes the paused plan
//!   pass's replay fail or differ.
//!
//! On ttsim the candidates' times say nothing, so the gate's scores choose; on silicon the times
//! do (`silicon_probe_pair_cost`, the bench of H9).
use std::sync::Mutex;

use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, MEASURE_MOST, MEASURE_ROUNDS, MEASURE_STARTS};
use tt_kernels::tensor::{self, BlockChoice, BlockSource, BlockStream, DramTensor, Reuse};
use tt_kernels::tile_op::reuse::AUTO_HOLDERS;
use tt_tests::harness::BUDGET;
use tt_ttsim::fork_scope;

const UNITS: usize = 8;

#[cfg(not(feature = "silicon"))]
fn with_session(f: impl FnOnce(&mut Session<tt_ttsim::LibTtsim<'_>>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(
            dev,
            tt_firmware_images::ROLES,
            tt_kernels::session::TileChoice::Count(UNITS),
            |_, _| Ok(None),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

#[cfg(feature = "silicon")]
fn with_session(f: impl FnOnce(&mut Session<tt_kmd::Kmd>)) {
    if let Err(e) = fork_scope(|| {
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            tt_kernels::session::TileChoice::Count(UNITS),
        )
        .unwrap_or_else(|e| panic!("{e}"));
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

/// Values whose sums round, so a product's terms and order show in its bits, with the special
/// values sprinkled in.
fn values(n: usize, seed: usize) -> Vec<f32> {
    let mut v: Vec<f32> = (0..n)
        .map(|i| ((i * 73 + seed) % 257) as f32 / 131.0 - 1.0 + ((i * 7 + seed) % 5) as f32 * 1e-3)
        .collect();
    let special = [
        0.0,
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(0x007f_ffff),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::MAX,
        -f32::MAX,
        f32::MIN_POSITIVE,
    ];
    for (i, s) in special.into_iter().enumerate() {
        v[(i * 977 + seed * 31) % n] = s;
    }
    v
}

fn same(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{what}: element {i}: {x} vs {y}");
    }
}

/// What the gate's scores have seen, in order.
static SCORED: Mutex<Vec<BlockChoice>> = Mutex::new(Vec::new());
/// The candidates of the question being measured: the gate's order, the last fastest.
static LISTED: Mutex<Vec<BlockChoice>> = Mutex::new(Vec::new());

fn pulled() -> Reuse {
    Reuse::Pull {
        holders: AUTO_HOLDERS,
        b_holders: None,
    }
}

/// The gate's order, least first: the listed candidates last first, anything else after them.
fn score(block: [usize; 3], reuse: Reuse, _us: f64) -> f64 {
    let c = BlockChoice { block, reuse };
    SCORED.lock().unwrap().push(c);
    let listed = LISTED.lock().unwrap();
    listed
        .iter()
        .position(|&l| l == c)
        .map_or(1e9, |p| (listed.len() - p) as f64)
}

fn scored() -> Vec<BlockChoice> {
    SCORED.lock().unwrap().clone()
}

fn product<T: tt_device::Transport>(
    s: &mut Session<T>,
    a: &DramTensor,
    b: &DramTensor,
) -> Vec<f32> {
    let out = s
        .matmul_dram(
            a,
            false,
            b,
            false,
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            BUDGET * 40,
        )
        .unwrap();
    let v = s.download(&out).unwrap();
    s.free(out).unwrap();
    v
}

/// `a @ b` captured alone and replayed once: what the replay leaves in the output.
fn traced_product<T: tt_device::Transport>(
    s: &mut Session<T>,
    a: &DramTensor,
    b: &DramTensor,
) -> Vec<f32> {
    s.begin_trace().unwrap();
    let out = s
        .matmul_dram(
            a,
            false,
            b,
            false,
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            BUDGET * 40,
        )
        .unwrap();
    let id = s.end_trace().unwrap();
    s.replay(id).unwrap();
    let v = s.download(&out).unwrap();
    s.free(out).unwrap();
    s.release_trace(id).unwrap();
    v
}

/// The modes a measured session runs in, its scores the gate's, for `a @ b` (or a product of
/// their shapes and formats): its question and candidates.
fn measuring<T: tt_device::Transport>(
    s: &mut Session<T>,
    a: &DramTensor,
    b: &DramTensor,
) -> Option<(tensor::BlockQuestion, Vec<BlockChoice>)> {
    tensor::forget_measured();
    s.set_block_stream(BlockStream::Measured);
    s.set_operand_reuse(Reuse::Auto).unwrap();
    s.probe_block_scores(Some(score));
    let q = s
        .block_question_of((a, false), (b, false), Fidelity::HiFi4)
        .unwrap()?;
    let listed = tensor::block_stream_candidates(&q, Some(pulled()));
    *LISTED.lock().unwrap() = listed.clone();
    Some((q, listed))
}

/// The model's own choice, nothing shared.
fn modelled<T: tt_device::Transport>(s: &mut Session<T>) {
    s.set_block_stream(BlockStream::Auto);
    s.set_operand_reuse(Reuse::Off).unwrap();
    s.probe_block_scores(None);
}

/// Products `Auto` blocks with several candidates on eight units, ragged ones among them, and a
/// short prefill chunk's (two tile rows, H14), whose listed blocks must include narrow ones.
const SHAPES: [[usize; 3]; 4] = [
    [256, 512, 512],
    [300, 320, 416],
    [128, 768, 512],
    [64, 512, 512],
];

/// [`chain`]'s product: blocked with four candidates on eight units, and the residency planner
/// keeps some of the chain in L1 (it keeps nothing of `SHAPES[0]`'s).
const CHAIN: [usize; 3] = [128, 768, 512];

/// Who a capture of `a @ b` says chose its block.
fn source<T: tt_device::Transport>(
    s: &mut Session<T>,
    a: &DramTensor,
    b: &DramTensor,
) -> BlockSource {
    s.set_count_trace_bytes(true);
    s.begin_trace().unwrap();
    let out = s
        .matmul_dram(
            a,
            false,
            b,
            false,
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            BUDGET * 40,
        )
        .unwrap();
    let id = s.end_trace().unwrap();
    let products: Vec<_> = s
        .trace_ops(id)
        .unwrap()
        .iter()
        .flat_map(|op| op.products.clone())
        .collect();
    s.set_count_trace_bytes(false);
    s.free(out).unwrap();
    s.release_trace(id).unwrap();
    assert_eq!(products.len(), 1, "one product: {products:?}");
    products[0].by
}

/// With measuring off a product set to be measured runs the planner's block, and its record says
/// nothing was timed. **Controls:** the same product measured, modelled and forced, each named so.
#[test]
fn a_product_says_who_chose_its_block() {
    with_session(|s| {
        let [m, k, n] = SHAPES[0];
        let a = s.upload(&values(m * k, m), m, k).unwrap();
        let b = s.upload(&values(k * n, n), k, n).unwrap();
        measuring(s, &a, &b).expect("a blocked product");
        s.set_measurement(false);
        let before = scored().len();
        assert_eq!(source(s, &a, &b), BlockSource::Unmeasured);
        assert_eq!(scored().len(), before, "nothing is timed");
        assert_eq!(tensor::measured().len(), 1, "the planner's pick was kept");
        // Asked again, the kept pick is still nobody's measurement.
        assert_eq!(source(s, &a, &b), BlockSource::Unmeasured);

        s.set_measurement(true);
        let (_, listed) = measuring(s, &a, &b).expect("a blocked product");
        assert_eq!(source(s, &a, &b), BlockSource::Measured);
        modelled(s);
        assert_eq!(source(s, &a, &b), BlockSource::Planner);
        s.set_block_stream(BlockStream::Fixed(listed[0].block));
        assert_eq!(source(s, &a, &b), BlockSource::Forced);
        s.free(a).unwrap();
        s.free(b).unwrap();
    });
}

#[test]
fn a_measured_product_runs_its_chosen_candidate_bit_for_bit_and_times_once() {
    with_session(|s| {
        let mut tested = 0;
        for [m, k, n] in SHAPES {
            let what = format!("[{m},{k}]@[{k},{n}]");
            let a = s.upload(&values(m * k, m), m, k).unwrap();
            let b = s.upload(&values(k * n, n), k, n).unwrap();
            modelled(s);
            let want = product(s, &a, &b);
            let (q, listed) = measuring(s, &a, &b).expect("a blocked product");
            if q.tiles[0] <= 2 {
                // H14: past `Auto`'s own two, a block no taller than the product (none of the
                // list before was below four rows, so a short chunk timed only `Auto`'s).
                assert!(
                    listed.iter().skip(2).any(|c| c.block[0] <= q.tiles[0]),
                    "{what}: no listed block for a short chunk: {listed:?}"
                );
            }
            let before = scored().len();
            // Eager: `Auto`'s block, nothing timed.
            same(&product(s, &a, &b), &want, &format!("{what}, eager"));
            assert_eq!(scored().len(), before, "{what}: an eager product was timed");
            assert!(tensor::measured().is_empty(), "{what}: measured eagerly");
            same(
                &traced_product(s, &a, &b),
                &want,
                &format!("{what}, measured"),
            );
            let measured = tensor::measured();
            assert_eq!(measured.len(), 1, "{what}: one question");
            assert_eq!(measured[0].0, q, "{what}: the question it says it asks");
            let choice = measured[0].1;
            let timed = scored()[before..].to_vec();
            eprintln!(
                "{what}: {q:?}, candidates {listed:?}, timed {}, chose {choice:?}",
                timed.len()
            );
            if let [auto, .., last] = listed[..] {
                assert_eq!(choice, Some(last), "{what}: the scores' choice");
                assert_ne!(choice, Some(auto), "{what}: Auto's unpulled block");
                // The scores rank the listed last first, so the climbs start from the last
                // `MEASURE_STARTS` listed, last first; nothing off the list gains, so each climb
                // is one round of its start's neighbours, and no two scores tie.
                let mut want_timed = listed.clone();
                for &start in listed.iter().rev().take(MEASURE_STARTS) {
                    for n in tensor::block_stream_neighbours(&q, start, Some(pulled())) {
                        if !want_timed.contains(&n) {
                            want_timed.push(n);
                        }
                    }
                }
                want_timed.truncate(MEASURE_MOST);
                assert_eq!(
                    timed, want_timed,
                    "{what}: the list, then a climb from each start, each once"
                );
                // What the choice was made from is kept: each candidate timed, in order.
                let (trials, refused) = tensor::measured_trials(&q).expect("its trials");
                let blocks: Vec<BlockChoice> = trials.iter().map(|t| t.0).collect();
                assert_eq!(blocks, want_timed, "{what}: the trials kept");
                assert!(trials.iter().all(|t| t.1 > 0.0), "{what}: a time each");
                assert!(refused.is_empty(), "{what}: nothing refused");
                tested += 1;
            }
            let before = scored().len();
            same(
                &traced_product(s, &a, &b),
                &want,
                &format!("{what}, measured again"),
            );
            assert_eq!(scored().len(), before, "{what}: timed again");
            s.free(a).unwrap();
            s.free(b).unwrap();
        }
        assert!(tested > 0, "no shape had two candidates");
    });
}

/// Scores the gate sets for chosen candidates, one a time a candidate is scored (the last
/// repeated), with how many it has given; any other candidate scores as [`score`] ranks it, x 10.
static TABLE: Mutex<Vec<(BlockChoice, Vec<f64>, usize)>> = Mutex::new(Vec::new());

fn table_score(block: [usize; 3], reuse: Reuse, us: f64) -> f64 {
    let c = BlockChoice { block, reuse };
    let mut table = TABLE.lock().unwrap();
    if let Some((_, scores, given)) = table.iter_mut().find(|(t, ..)| *t == c) {
        SCORED.lock().unwrap().push(c);
        let s = scores[(*given).min(scores.len() - 1)];
        *given += 1;
        return s;
    }
    drop(table);
    score(block, reuse, us) * 10.0
}

/// `a @ b` measured under [`table_score`] with `table`'s scores, checked bit for bit against
/// `want`: its choice, and what was scored, in order.
fn measured_under<T: tt_device::Transport>(
    s: &mut Session<T>,
    a: &DramTensor,
    b: &DramTensor,
    want: &[f32],
    table: Vec<(BlockChoice, Vec<f64>)>,
    what: &str,
) -> (Option<BlockChoice>, Vec<BlockChoice>) {
    *TABLE.lock().unwrap() = table.into_iter().map(|(c, v)| (c, v, 0)).collect();
    s.probe_block_scores(Some(table_score));
    let before = scored().len();
    same(&traced_product(s, a, b), want, what);
    let measured = tensor::measured();
    assert_eq!(measured.len(), 1, "{what}: one question");
    TABLE.lock().unwrap().clear();
    (measured[0].1, scored()[before..].to_vec())
}

/// A peak reached only by climbing from the second fastest listed candidate is the choice: one
/// climb from the fastest alone kept whichever peak the first round led to (H1's LoFi product
/// chose `[6, 4, 12]` at 1,673 us in one process of four, the others `[8, 4, 9]` at ~1,470).
#[test]
fn a_measured_choice_climbs_from_more_than_the_fastest_listed() {
    with_session(|s| {
        let mut tested = 0;
        for [m, k, n] in SHAPES {
            let what = format!("[{m},{k}]@[{k},{n}]");
            let a = s.upload(&values(m * k, m), m, k).unwrap();
            let b = s.upload(&values(k * n, n), k, n).unwrap();
            modelled(s);
            let want = product(s, &a, &b);
            let (q, listed) = measuring(s, &a, &b).expect("a blocked product");
            let p = Some(pulled());
            let far = match listed[..] {
                [.., second, last] => {
                    let by_last = tensor::block_stream_neighbours(&q, last, p);
                    tensor::block_stream_neighbours(&q, second, p)
                        .into_iter()
                        .find(|n| !listed.contains(n) && !by_last.contains(n))
                }
                _ => None,
            };
            if let Some(far) = far {
                // The fastest listed scores 10, the second 20; `far`, one step from the second
                // and none from the fastest, 5.
                let (choice, _) = measured_under(s, &a, &b, &want, vec![(far, vec![5.0])], &what);
                eprintln!("{what}: chose {choice:?}, the far peak {far:?}");
                assert_eq!(choice, Some(far), "{what}: the second start's peak");
                tested += 1;
            }
            s.free(a).unwrap();
            s.free(b).unwrap();
        }
        assert!(
            tested > 0,
            "no shape had a peak one step from the second start alone"
        );
    });
}

/// Near ties are timed again in interleaved rounds and the median decides: a candidate fastest
/// in its first time alone (an outlier) is not kept over one steadily a little faster.
#[test]
fn a_near_tie_is_timed_again_and_the_median_decides() {
    with_session(|s| {
        let [m, k, n] = SHAPES[0];
        let what = format!("[{m},{k}]@[{k},{n}]");
        let a = s.upload(&values(m * k, m), m, k).unwrap();
        let b = s.upload(&values(k * n, n), k, n).unwrap();
        modelled(s);
        let want = product(s, &a, &b);
        let (_, listed) = measuring(s, &a, &b).expect("a blocked product");
        let [.., steady, lucky] = listed[..] else {
            panic!("{what}: two candidates wanted: {listed:?}");
        };
        // `lucky` 10 once, then 10.6; `steady` 10.2 every time: within 3% of the first round's
        // fastest, so both are timed again, and `steady`'s median is the lesser.
        let (choice, timed) = measured_under(
            s,
            &a,
            &b,
            &want,
            vec![(lucky, vec![10.0, 10.6]), (steady, vec![10.2])],
            &what,
        );
        assert_eq!(choice, Some(steady), "{what}: the steady near tie");
        for c in [lucky, steady] {
            let times = timed.iter().filter(|&&t| t == c).count();
            assert_eq!(times, MEASURE_ROUNDS, "{what}: {c:?} timed {times} times");
        }
        s.free(a).unwrap();
        s.free(b).unwrap();
    });
}

/// `|A| @ B`, then `|.|` of the product: a chain the residency planner keeps something of.
fn chain<T: tt_device::Transport>(
    s: &mut Session<T>,
    a: &DramTensor,
    b: &DramTensor,
) -> DramTensor {
    let abs = tensor::Eltwise {
        kind: tt_kernels::sfpu::ops::kind_sfpu::ABS,
        scalar: 0.0,
        scalar2: 0.0,
    };
    let e = s.eltwise(abs, a, None).unwrap();
    let y = s
        .matmul_dram(
            &e,
            false,
            b,
            false,
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            BUDGET * 40,
        )
        .unwrap();
    s.free(e).unwrap();
    let z = s.eltwise(abs, &y, None).unwrap();
    s.free(y).unwrap();
    z
}

/// What a trace recorded: each op's kind, entries on every unit and barrier, and each unit's
/// stream sizes.
type Recorded = (
    Vec<(
        &'static str,
        &'static str,
        Vec<std::ops::Range<usize>>,
        bool,
    )>,
    Vec<Option<(u32, tt_kernels::trace::Composition)>>,
);

fn recorded<T: tt_device::Transport>(s: &Session<T>, id: tt_kernels::trace::TraceId) -> Recorded {
    let ops = s
        .trace_ops(id)
        .unwrap()
        .iter()
        .map(|o| (o.what, o.label, o.entries.clone(), o.barrier))
        .collect();
    let units = s
        .trace_footprint(id)
        .unwrap()
        .into_iter()
        .map(|u| u.map(|u| (u.top_level_entries, u.stream)))
        .collect();
    (ops, units)
}

/// A plan pass of [`chain`]: what it recorded, and whether its own run, then each of two replays,
/// equals `want`.
fn plan_pass<T: tt_device::Transport>(
    s: &mut Session<T>,
    a: &DramTensor,
    b: &DramTensor,
    want: &[f32],
) -> (Recorded, Vec<bool>) {
    s.begin_trace_plan_pass().unwrap();
    let z = chain(s, a, b);
    let id = s.end_trace().unwrap();
    let rec = recorded(s, id);
    let equal = |v: Vec<f32>| v.iter().zip(want).all(|(x, y)| x.to_bits() == y.to_bits());
    let mut same = vec![s.download(&z).is_ok_and(equal)];
    for _ in 0..2 {
        same.push(s.replay(id).is_ok() && s.download(&z).is_ok_and(equal));
    }
    s.free(z).unwrap();
    s.release_trace(id).unwrap();
    (rec, same)
}

#[test]
fn a_capture_paused_to_measure_is_the_capture_unpaused() {
    with_session(|s| {
        let [m, k, n] = CHAIN;
        let a = s.upload(&values(m * k, 1), m, k).unwrap();
        let b = s.upload(&values(k * n, 2), k, n).unwrap();
        modelled(s);
        let z = chain(s, &a, &b);
        let want = s.download(&z).unwrap();
        s.free(z).unwrap();
        measuring(s, &a, &b).expect("a blocked product");
        let before = scored().len();
        let (paused, replays) = plan_pass(s, &a, &b, &want);
        assert!(scored().len() > before, "the plan pass measured nothing");
        assert!(
            replays.iter().all(|&x| x),
            "the paused pass's run, then its replays: {replays:?}"
        );
        let (_, Some(choice), _) = tensor::measured()[0] else {
            panic!("the product is not blocked");
        };
        eprintln!("chose {choice:?}");
        // The planned capture applying the paused pass's plan: refused if its ops or tensors
        // were not the pass's own.
        assert!(s.begin_trace_planned().unwrap(), "the chain is planned");
        let z = chain(s, &a, &b);
        let id = s.end_trace().unwrap();
        for i in 0..2 {
            s.replay(id).unwrap();
            same(
                &s.download(&z).unwrap(),
                &want,
                &format!("planned replay {i}"),
            );
        }
        s.free(z).unwrap();
        s.release_trace(id).unwrap();
        // The same pass with the choice kept: nothing paused, the same record.
        let before = scored().len();
        let (unpaused, replays) = plan_pass(s, &a, &b, &want);
        assert_eq!(scored().len(), before, "measured again");
        assert!(
            replays.iter().all(|&x| x),
            "the unpaused pass's run, then its replays: {replays:?}"
        );
        same_but_setup(&paused, &unpaused);
    });
}

/// The paused pass's record is the unpaused one's, but for the setup runs a pause leaves: what
/// it ran on a unit leaves the tile's descriptors and semaphores unknown (`Session::paused`), so
/// a unit whose state the unpaused pass carries into its next op from an earlier one (a unit the
/// paused product left idle) sets them again there, one `op::KERNEL` setup run a pause. Every
/// op, barrier and other record is the same, on every unit.
fn same_but_setup(paused: &Recorded, unpaused: &Recorded) {
    const PAUSES: u32 = 1;
    let kernel = tt_isa::dm::op::KERNEL;
    let (ops, units) = paused;
    let (ops_u, units_u) = unpaused;
    assert_eq!(ops.len(), ops_u.len(), "the paused pass recorded other ops");
    for (o, u) in ops.iter().zip(ops_u) {
        assert_eq!((o.0, o.1, o.3), (u.0, u.1, u.3), "an op recorded otherwise");
        assert_eq!(o.2.len(), u.2.len(), "{}: other units", o.0);
    }
    assert_eq!(units.len(), units_u.len());
    for (i, (p, u)) in units.iter().zip(units_u).enumerate() {
        let (Some((top, p)), Some((top_u, u))) = (p, u) else {
            assert_eq!(p.is_some(), u.is_some(), "unit {i} used in one pass only");
            continue;
        };
        let count = |c: &tt_kernels::trace::Composition| c.heads.get(&kernel).copied().unwrap_or(0);
        let extra = count(p)
            .checked_sub(count(u))
            .unwrap_or_else(|| panic!("unit {i}: the paused pass has fewer setup runs"));
        assert!(
            extra <= PAUSES,
            "unit {i}: {extra} setup runs for {PAUSES} pause"
        );
        assert_eq!(
            (top - top_u, p.entries - u.entries),
            (extra, extra),
            "unit {i}: other entries"
        );
        assert_eq!(p.padding, u.padding, "unit {i}: other padding");
        let others = |c: &tt_kernels::trace::Composition| {
            let mut h = c.heads.clone();
            h.remove(&kernel);
            h
        };
        assert_eq!(others(p), others(u), "unit {i}: other records");
    }
}

/// The negative control: a pause that leaves the capture's barrier targets and generations where
/// they were before it makes the paused pass's replay fail or differ. On ttsim only: the replay
/// waits for what it never reaches until its deadline, which proves nothing more on a card.
#[cfg(not(feature = "silicon"))]
#[test]
fn a_pause_that_does_not_rebase_the_capture_is_caught() {
    with_session(|s| {
        let [m, k, n] = CHAIN;
        let a = s.upload(&values(m * k, 1), m, k).unwrap();
        let b = s.upload(&values(k * n, 2), k, n).unwrap();
        modelled(s);
        let z = chain(s, &a, &b);
        let want = s.download(&z).unwrap();
        s.free(z).unwrap();
        measuring(s, &a, &b).expect("a blocked product");
        tt_kernels::session::probe_pause_unrebased(true);
        s.begin_trace_plan_pass().unwrap();
        let z = chain(s, &a, &b);
        let id = s.end_trace().unwrap();
        tt_kernels::session::probe_pause_unrebased(false);
        let replayed = s.replay(id).and_then(|()| s.download(&z));
        let caught = match replayed {
            Err(_) => true,
            Ok(v) => v.iter().zip(&want).any(|(x, y)| x.to_bits() != y.to_bits()),
        };
        assert!(caught, "an unrebased pause replayed as the chain");
    });
}

/// Distinct SFPU ops, each its own programs: what fills a unit's program cache before a product.
fn prefix<T: tt_device::Transport>(s: &mut Session<T>, x: &DramTensor) {
    use tt_kernels::sfpu::ops::kind_sfpu::*;
    for kind in [LOG, SQRT, EXP, TANH, SIGMOID, SIN, COS, ATAN] {
        let op = tensor::Eltwise {
            kind,
            scalar: 0.0,
            scalar2: 0.0,
        };
        let y = s.eltwise(op, x, None).unwrap();
        s.free(y).unwrap();
    }
}

/// What the trace `id`'s fullest unit keeps in its cache, bytes.
fn program_bytes<T: tt_device::Transport>(s: &Session<T>, id: tt_kernels::trace::TraceId) -> u64 {
    let feet = s.trace_footprint(id).unwrap();
    feet.iter()
        .flatten()
        .map(|f| f.program_bytes)
        .max()
        .unwrap()
}

/// Programs past any cache the gates cut: a capture that begins with these begins segments.
fn long_prefix<T: tt_device::Transport>(s: &mut Session<T>, x: &DramTensor) {
    use tt_kernels::sfpu::ops::kind_sfpu::*;
    prefix(s, x);
    for scalar in [0.5, 1.5, 2.5, 3.5] {
        for kind in [
            CLAMP_MIN, CLAMP_MAX, LEAKY_RELU, DIV_SCALAR, EQ_S, GT_S, LT_S,
        ] {
            let op = tensor::Eltwise {
                kind,
                scalar,
                scalar2: 0.0,
            };
            let y = s.eltwise(op, x, None).unwrap();
            s.free(y).unwrap();
        }
    }
    prefix(s, x);
}

/// The largest program footprint of `listed`'s candidates for `a @ b`, each captured alone.
fn largest_candidate<T: tt_device::Transport>(
    s: &mut Session<T>,
    (a, b): (&DramTensor, &DramTensor),
    listed: &[BlockChoice],
) -> u64 {
    let mut largest = 0;
    for c in listed {
        s.set_block_stream(BlockStream::Fixed(c.block));
        s.set_operand_reuse(c.reuse).unwrap();
        s.begin_trace().unwrap();
        let (route, f) = (SrcRoute::Tf32FromFp32, Fidelity::HiFi4);
        let y = s.matmul_dram(a, false, b, false, route, f, BUDGET * 40);
        let y = y.unwrap();
        let id = s.end_trace().unwrap();
        largest = largest.max(program_bytes(s, id));
        s.free(y).unwrap();
        s.release_trace(id).unwrap();
    }
    largest
}

/// `before`, then [`chain`], captured as a plan pass and replayed twice: the record, the copies
/// in its streams, and whether the run and each replay equal `want`.
fn full_pass<T: tt_device::Transport>(
    s: &mut Session<T>,
    before: impl Fn(&mut Session<T>),
    (a, b): (&DramTensor, &DramTensor),
    want: &[f32],
) -> (Recorded, u64, Vec<bool>) {
    s.begin_trace_plan_pass().unwrap();
    before(s);
    let z = chain(s, a, b);
    let id = s.end_trace().unwrap_or_else(|e| panic!("{e}"));
    let rec = recorded(s, id);
    let feet = s.trace_footprint(id).unwrap();
    let copied = feet.iter().flatten().map(|f| f.stream_restore_bytes).sum();
    let equal = |v: Vec<f32>| v.iter().zip(want).all(|(x, y)| x.to_bits() == y.to_bits());
    let mut same = vec![s.download(&z).is_ok_and(equal)];
    for _ in 0..2 {
        same.push(s.replay(id).is_ok() && s.download(&z).is_ok_and(equal));
    }
    s.free(z).unwrap();
    s.release_trace(id).unwrap();
    (rec, copied, same)
}

/// A measurement in a cache the capture has nearly filled: with the capture's programs set aside
/// (`Session::programs_aside`) every candidate captures, the programs come back word for word
/// (read back from L1), the capture is the one taken with the choice kept, copies and all, and a
/// trace replayed before the measurement replays right after it. The control: beside the
/// capture's programs candidates do not capture.
#[test]
fn a_measurement_in_a_full_cache_times_every_candidate() {
    use tt_kernels::session::{probe_unrepaired, probe_verify_aside, UNREPAIRED_ROOM};
    with_session(|s| {
        let [m, k, n] = CHAIN;
        let a = s.upload(&values(m * k, 1), m, k).unwrap();
        let b = s.upload(&values(k * n, 2), k, n).unwrap();
        let x = s.upload(&values(256 * 256, 3), 256, 256).unwrap();
        modelled(s);
        let z = chain(s, &a, &b);
        let want = s.download(&z).unwrap();
        s.free(z).unwrap();

        // The cache cut to the largest candidate's programs and a little more, less than the
        // prefix takes: alone that candidate fits, beside the prefix it does not.
        s.begin_trace().unwrap();
        prefix(s, &x);
        let id = s.end_trace().unwrap();
        let filled = program_bytes(s, id);
        s.release_trace(id).unwrap();
        let (_, listed) = measuring(s, &a, &b).expect("a blocked product");
        let largest = largest_candidate(s, (&a, &b), &listed);
        let cache = (largest + 1024).next_multiple_of(16);
        eprintln!(
            "the prefix holds {filled} bytes, the largest candidate {largest}; cache {cache}"
        );
        assert!(
            filled > 2048,
            "the prefix leaves the largest candidate room"
        );
        s.limit_program_cache(cache).unwrap();
        let verified = probe_verify_aside(true);

        // A trace of its own, replayed on either side of the measurement.
        modelled(s);
        s.begin_trace().unwrap();
        let kept = chain(s, &a, &b);
        let kept_id = s.end_trace().unwrap();
        for i in 0..2 {
            s.replay(kept_id).unwrap();
            same(&s.download(&kept).unwrap(), &want, &format!("replay {i}"));
        }

        measuring(s, &a, &b).unwrap();
        let before = scored().len();
        let (paused, copied, ok) = full_pass(s, |s| prefix(s, &x), (&a, &b), &want);
        let timed = scored()[before..].to_vec();
        for c in &listed {
            assert!(timed.contains(c), "{c:?} did not capture");
        }
        let (_, Some(choice), Some(_)) = tensor::measured()[0] else {
            panic!("the product was not measured");
        };
        assert_eq!(Some(&choice), listed.last(), "the gate's order chooses");
        assert!(ok.iter().all(|&x| x), "the paused pass, replayed: {ok:?}");
        let verified = probe_verify_aside(true) - verified;
        assert!(verified > 0, "no program was read back");
        s.replay(kept_id).unwrap();
        same(&s.download(&kept).unwrap(), &want, "the replay after it");

        // The choice kept: nothing paused, the same capture.
        let before = scored().len();
        let (unpaused, copied_u, ok) = full_pass(s, |s| prefix(s, &x), (&a, &b), &want);
        assert_eq!(scored().len(), before, "measured again");
        assert!(ok.iter().all(|&x| x), "the unpaused pass, replayed: {ok:?}");
        same_but_setup(&paused, &unpaused);
        assert_eq!(copied, copied_u, "the streams copy other program bytes");
        eprintln!(
            "{} candidates timed, {verified} programs read back, {copied} bytes copied a replay",
            timed.len()
        );

        // Beside the capture's programs.
        probe_unrepaired(UNREPAIRED_ROOM);
        measuring(s, &a, &b).unwrap();
        let before = scored().len();
        let _ = full_pass(s, |s| prefix(s, &x), (&a, &b), &want);
        let timed = scored()[before..].to_vec();
        let missing = listed.iter().filter(|c| !timed.contains(c)).count();
        eprintln!(
            "beside the capture's programs {missing} of {} did not capture",
            listed.len()
        );
        assert!(missing > 0, "the cache was not full: the control passed");
        probe_unrepaired(0);
    });
}

/// The same in a capture whose own programs are more than a cache holds, as a model's chunk: it
/// has begun program segments when the product is measured. Every candidate captures, none of them
/// in segments, and the capture's segments and copies are those of the pass with the choice kept.
/// The control: measured beside the capture's programs, and let begin segments there, a product
/// is left unmeasured or its candidates skipped.
#[test]
fn a_measurement_in_a_segmented_capture_times_every_candidate() {
    use tt_kernels::session::{probe_unrepaired, UNREPAIRED_ROOM, UNREPAIRED_SEGMENTS};
    with_session(|s| {
        let [m, k, n] = CHAIN;
        let a = s.upload(&values(m * k, 1), m, k).unwrap();
        let b = s.upload(&values(k * n, 2), k, n).unwrap();
        let x = s.upload(&values(256 * 256, 3), 256, 256).unwrap();
        modelled(s);
        let z = chain(s, &a, &b);
        let want = s.download(&z).unwrap();
        s.free(z).unwrap();
        let (_, listed) = measuring(s, &a, &b).expect("a blocked product");
        let cache = (largest_candidate(s, (&a, &b), &listed) + 1024).next_multiple_of(16);
        s.limit_program_cache(cache).unwrap();

        // A segmented trace of its own (in the block the measurement will choose), replayed until
        // its program records are kept: the measurement must end them.
        let chosen = *listed.last().unwrap();
        modelled(s);
        s.set_block_stream(BlockStream::Fixed(chosen.block));
        s.set_operand_reuse(chosen.reuse).unwrap();
        s.begin_trace().unwrap();
        long_prefix(s, &x);
        let own = chain(s, &a, &b);
        let own_id = s.end_trace().unwrap();
        let replayed = |s: &mut Session<_>, what: &str| {
            let kept = s.kept_replays();
            s.replay(own_id).unwrap();
            same(&s.download(&own).unwrap(), &want, what);
            s.kept_replays() - kept
        };
        replayed(s, "the first replay");
        replayed(s, "the second");
        assert!(replayed(s, "the third") > 0, "no record was kept");

        measuring(s, &a, &b).unwrap();
        let before = scored().len();
        let (paused, copied, ok) = full_pass(s, |s| long_prefix(s, &x), (&a, &b), &want);
        assert!(
            copied > 0,
            "the capture began no segment: nothing is tested"
        );
        let after = replayed(s, "the replay after a measurement");
        assert_eq!(after, 0, "a record from before the measurement was used");
        let timed = scored()[before..].to_vec();
        for c in &listed {
            assert!(timed.contains(c), "{c:?} did not capture");
        }
        assert!(tensor::measured()[0].2.is_some(), "not measured");
        assert!(ok.iter().all(|&x| x), "the paused pass, replayed: {ok:?}");
        let (unpaused, copied_u, ok) = full_pass(s, |s| long_prefix(s, &x), (&a, &b), &want);
        assert!(ok.iter().all(|&x| x), "the unpaused pass, replayed: {ok:?}");
        same_but_setup(&paused, &unpaused);
        assert_eq!(copied, copied_u, "the streams copy other program bytes");
        eprintln!(
            "cache {cache}: {} timed, {copied} bytes copied a replay",
            timed.len()
        );

        probe_unrepaired(UNREPAIRED_ROOM | UNREPAIRED_SEGMENTS);
        measuring(s, &a, &b).unwrap();
        let before = scored().len();
        let _ = full_pass(s, |s| long_prefix(s, &x), (&a, &b), &want);
        probe_unrepaired(0);
        let timed = scored()[before..].to_vec();
        let missing = listed.iter().filter(|c| !timed.contains(c)).count();
        let unmeasured = tensor::measured()[0].2.is_none();
        eprintln!(
            "beside its programs, segments allowed: {missing} skipped, unmeasured {unmeasured}"
        );
        assert!(
            unmeasured || missing > 0,
            "measured beside the capture: the control passed"
        );
    });
}

/// One build's process measuring `shape`'s product under `scores`: what it timed, in order, its
/// choice, and the product's bits the same as the eager one's. `build` names the block choices'
/// file and `key` the shortlists', both under `dir`.
fn build_measures(
    dir: &std::path::Path,
    (build, key): (u32, u32),
    [m, k, n]: [usize; 3],
    scores: tt_kernels::session::BlockScores,
) -> (Vec<String>, String) {
    use tt_kernels::cache::Fingerprint;
    let what = format!("[{m},{k}]@[{k},{n}], build {build}, key {key}");
    let out = dir.join("timed");
    with_session(|s| {
        std::env::set_var("TT_CACHE_DIR", dir);
        let a = s.upload(&values(m * k, m), m, k).unwrap();
        let b = s.upload(&values(k * n, n), k, n).unwrap();
        modelled(s);
        let want = product(s, &a, &b);
        // One tile row asks no block question: its candidates are the session's own.
        let _ = measuring(s, &a, &b);
        s.probe_block_scores(Some(scores));
        tensor::use_block_cache(Fingerprint::new("gate-build", build)).expect("caches are on");
        tt_kernels::shortlist::use_file(Fingerprint::new("gate-key", key)).unwrap();
        same(&traced_product(s, &a, &b), &want, &what);
        let choice = match (&tensor::measured()[..], &tensor::thin_measured()[..]) {
            ([(_, choice, _)], []) => format!("{choice:?}"),
            ([], [(_, choice, _)]) => format!("{choice:?}"),
            other => panic!("{what}: one question: {other:?}"),
        };
        let mut lines = vec![choice];
        lines.extend(scored().iter().map(|c| format!("{c:?}")));
        std::fs::write(&out, lines.join("\n")).unwrap();
        s.free(a).unwrap();
        s.free(b).unwrap();
    });
    let text = std::fs::read_to_string(&out).unwrap();
    let mut lines = text.lines().map(str::to_string);
    let choice = lines.next().unwrap();
    let timed: Vec<String> = lines.collect();
    eprintln!("{what}: {} timed, chose {choice}", timed.len());
    (timed, choice)
}

/// [`score`], its fastest candidate a fifth slower: still the fastest.
fn score_moved(block: [usize; 3], reuse: Reuse, us: f64) -> f64 {
    let s = score(block, reuse, us);
    if s == 1.0 {
        1.2
    } else {
        s
    }
}

/// A one-tile-row candidate's score: another for each, none within a tenth of the next.
fn thin_score(block: [usize; 3], reuse: Reuse, _us: f64) -> f64 {
    let c = BlockChoice { block, reuse };
    SCORED.lock().unwrap().push(c);
    // The blocks' `K` chunks are powers of two and none is over ten columns wide; eight units
    // are too few for any candidate to pull `A`.
    let [_, kq, nb] = block;
    1.2f64.powi((kq.checked_ilog2().unwrap_or(0) as usize * 11 + nb) as i32)
}

/// [`thin_score`], every candidate that is no block a fifth faster: the kind changed.
fn thin_score_moved(block: [usize; 3], reuse: Reuse, us: f64) -> f64 {
    let s = thin_score(block, reuse, us);
    if block == [0; 3] {
        s / 1.2
    } else {
        s
    }
}

/// A build of the kernels that has not measured a product times what another build timed fastest,
/// and no more, where each takes the time it took; its choice is the full search's, and so are the
/// product's bits. **Controls:** one candidate off its time, and it searches in full and keeps the
/// new times for the next build; another key (other product code, firmware or knobs), and it
/// searches in full.
#[test]
#[cfg_attr(
    feature = "silicon",
    ignore = "the gate's own scores, which a card keeps no list of: simulator only"
)]
fn another_build_times_an_earlier_one_s_fastest_alone() {
    let dir = std::env::temp_dir().join(format!("tt-step245-lists-{}", std::process::id()));
    type Scores = tt_kernels::session::BlockScores;
    // A one-tile-row product, wide enough that blocks of a unit's whole share are candidates too,
    // and a short chunk's: each full search is many captures.
    let all: [([usize; 3], Scores, Scores); 2] = [
        ([8, 512, 2560], thin_score, thin_score_moved),
        (SHAPES[3], score, score_moved),
    ];
    for (i, (shape, scores, moved)) in all.into_iter().enumerate() {
        let dir = dir.join(i.to_string());
        std::fs::create_dir_all(&dir).unwrap();
        let (full, choice) = build_measures(&dir, (1, 1), shape, scores);
        let (short, chosen) = build_measures(&dir, (2, 1), shape, scores);
        assert_eq!(chosen, choice, "{shape:?}: the full search's choice");
        assert!(
            short.iter().all(|c| full.contains(c)),
            "{shape:?}: {short:?}"
        );
        // Eight units leave few candidates: the chunk's search is 18 here, a prefill chunk's on a
        // card about 45.
        assert!(
            3 * short.len() <= 2 * full.len(),
            "{shape:?}: {} timed of {}",
            short.len(),
            full.len()
        );
        // The same build again asks nothing.
        let (again, chosen) = build_measures(&dir, (2, 1), shape, scores);
        assert_eq!((again.len(), chosen), (0, choice.clone()), "{shape:?}");

        let (searched, _) = build_measures(&dir, (3, 1), shape, moved);
        assert!(
            full.iter().all(|c| searched.contains(c)),
            "{shape:?}: a candidate off its time, and not searched in full: {searched:?}"
        );
        let (short, _) = build_measures(&dir, (4, 1), shape, moved);
        assert!(short.len() < searched.len(), "{shape:?}: the new times");

        let (other, _) = build_measures(&dir, (5, 2), shape, scores);
        assert_eq!(other, full, "{shape:?}: another key's list was read");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
