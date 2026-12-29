//! A trace whose programs outgrow a unit's program cache (`docs/guide/traced-execution.md`,
//! `Session::set_program_segments`): the capture begins a program segment where its own
//! programs fill the unit, instead of being refused, and the trace's stream copies back, by the
//! unit's B mover from the trace's program store in GDDR, each program it runs from there on that
//! a replay will not have left in the cache.
//!
//! The claims, on one unit whose cache is cut (`Session::limit_program_cache`) to two thirds of a
//! chain of distinct SFPU and FPU ops' programs:
//! - **It captures segmented**: its stream copies programs (`UnitFootprint::stream_restores`),
//!   where with segments off (`Session::set_program_segments(false)`) the same capture is refused
//!   as crowded (`TraceError::ProgramsCrowded`).
//! - **Its replays are the ops run eagerly**, bit for bit, every output, with new inputs each
//!   time, a second trace that fits the cut cache (and copies nothing) replayed between two of
//!   its replays each time, and the ops run eagerly again after the last: the host's model of the
//!   cache after each replay is what the cache holds, or the trace between, its restores or the
//!   eager ops run whatever the model wrongly took to be there.
//! - **With the host restoring** the first segment's programs (`Session::set_mover_restore(false)`)
//!   the same holds: the copies in the stream read the program store either way.
//!
//! - **Replays in a row keep their records** (`ProgramCache::settle`): from the third on the host
//!   does not walk the trace's programs again, each kept record checked against the walk
//!   (`check_replay_records`). An eager op, the other trace's replay or a cleared cache between two
//!   makes the next one walk, and every output stays the eager one.
//!
//! - **Its first replay, straight after the capture on many units, copies back what was stored**:
//!   the op that stores the trace ("store trace") runs on a few units, and a unit's first program
//!   copies are ordered after it (`Trace::store_landed`). Watched failing
//!   (`probe_unfenced_store`): a unit copies the program store before it is written, and a role
//!   runs words of zeros.
//!
//! Watched failing (the simulator only: on silicon a wrong program can hang a core): with the
//! copies left out of the stream (`probe_skip_stream_restore`), a replay runs what the first
//! segment left at the later segments' addresses, and its outputs are not the eager ones, or the
//! simulator refuses it.

use tt_kernels::kind;
use tt_kernels::session::{Session, Spread, TileChoice};
use tt_kernels::sfpu::ops::kind_sfpu;
use tt_kernels::tensor::{DramTensor, Eltwise, TensorError};
use tt_kernels::trace::TraceError;
use tt_ttsim::fork_scope;

const N: usize = 2048;

fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            // Away from zero: `LOG`, `DIV` and `RECIP` are taken of them.
            let x = ((s >> 40) as f32 / (1u64 << 24) as f32) * 3.0 + 0.25;
            if s & 1 == 0 {
                x
            } else {
                -x
            }
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn op(kind: u32) -> Eltwise {
    Eltwise {
        kind,
        scalar: 0.0,
        scalar2: 0.0,
    }
}

#[cfg(not(feature = "silicon"))]
type Transport<'a> = tt_ttsim::LibTtsim<'a>;
#[cfg(feature = "silicon")]
type Transport<'a> = tt_kmd::Kmd;

#[cfg(not(feature = "silicon"))]
fn open<R>(f: impl FnOnce(&mut Session<Transport<'_>>) -> R) -> Result<(), String> {
    open_on(TileChoice::First, f)
}

#[cfg(not(feature = "silicon"))]
fn open_on<R>(
    tiles: TileChoice,
    f: impl FnOnce(&mut Session<Transport<'_>>) -> R,
) -> Result<(), String> {
    fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(dev, tt_firmware_images::ROLES, tiles, |_, _| Ok(None)).unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    })
    .map_err(|e| e.to_string())
}

#[cfg(feature = "silicon")]
fn open<R>(f: impl FnOnce(&mut Session<Transport<'_>>) -> R) -> Result<(), String> {
    open_on(TileChoice::First, f)
}

#[cfg(feature = "silicon")]
fn open_on<R>(
    tiles: TileChoice,
    f: impl FnOnce(&mut Session<Transport<'_>>) -> R,
) -> Result<(), String> {
    fork_scope(|| {
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            tiles,
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    })
    .map_err(|e| e.to_string())
}

/// The segmented trace's ops: a chain of distinct SFPU and FPU ops, each its own programs, four
/// outputs (one from early in the chain, three from its end).
fn ops_a<T: tt_device::Transport>(s: &mut Session<T>, x: &DramTensor) -> Vec<DramTensor> {
    let mut un = |k: u32, a: &DramTensor| s.eltwise(op(k), a, None).unwrap();
    let a = un(kind_sfpu::ABS, x);
    let l = un(kind_sfpu::LOG, &a);
    let r = un(kind_sfpu::SQRT, &a);
    let e = un(kind_sfpu::EXP, &l);
    let t = un(kind_sfpu::TANH, x);
    let g = un(kind_sfpu::SIGMOID, x);
    let n = un(kind_sfpu::SIN, x);
    let c = un(kind_sfpu::COS, x);
    let at = un(kind_sfpu::ATAN, x);
    let mut bin = |k: u32, a: &DramTensor, b: &DramTensor| s.eltwise(op(k), a, Some(b)).unwrap();
    let m1 = bin(kind::MUL, &t, &g);
    let m2 = bin(kind::ADD, &n, &c);
    let m3 = bin(kind_sfpu::DIV, &l, x);
    let o1 = bin(kind::ADD, &m1, &m2);
    let o2 = bin(kind::MUL, &m3, &at);
    let o3 = bin(kind::SUB, &r, &e);
    vec![l, o1, o2, o3]
}

/// The trace that fits: `recip(-x) * x`.
fn ops_b<T: tt_device::Transport>(s: &mut Session<T>, x: &DramTensor) -> Vec<DramTensor> {
    let n = s.eltwise(op(kind_sfpu::NEG), x, None).unwrap();
    let r = s.eltwise(op(kind_sfpu::RECIP), &n, None).unwrap();
    vec![s.eltwise(op(kind::MUL), &r, Some(x)).unwrap()]
}

type Ops<T> = fn(&mut Session<T>, &DramTensor) -> Vec<DramTensor>;

fn outputs<T: tt_device::Transport>(s: &mut Session<T>, ys: &[DramTensor]) -> Vec<Vec<u32>> {
    ys.iter().map(|y| bits(&s.download(y).unwrap())).collect()
}

/// What a trace's programs take of unit 0's cache, captured alone in the whole cache.
fn program_bytes<T: tt_device::Transport>(s: &mut Session<T>, ops: Ops<T>) -> u64 {
    let x = s.upload(&values(1, N), 1, N).unwrap();
    s.begin_trace().unwrap();
    let _ = ops(s, &x);
    let id = s.end_trace().unwrap();
    let f = s.trace_footprint(id).unwrap()[0].clone().unwrap();
    assert_eq!(
        f.stream_restores, 0,
        "a trace in the whole cache copies nothing"
    );
    s.release_trace(id).unwrap();
    f.program_bytes
}

/// What a run of [`segmented`] saw: each replay's outputs against the eager ones, in order
/// (segmented, fitting, segmented, per input), the eager ops' again after the last, and the
/// segmented trace's copies and their bytes, and the replays that called its stored list of its
/// first programs' copies.
struct Run {
    same: Vec<bool>,
    eager_after: bool,
    copies: u32,
    copy_bytes: u64,
    stored: u64,
}

/// The cache cut to two thirds of the segmented trace's programs; both traces captured; each
/// input replayed through the segmented one, the fitting one, and the segmented one again.
fn segmented<T: tt_device::Transport>(s: &mut Session<T>) -> Run {
    let (pa, pb) = (program_bytes(s, ops_a), program_bytes(s, ops_b));
    let cache = (2 * pa / 3).next_multiple_of(16);
    assert!(pb < cache, "b's {pb} program bytes fit {cache}");
    eprintln!("a {pa} and b {pb} program bytes in a cache of {cache}");
    s.limit_program_cache(cache).unwrap();
    let seeds = [2u64, 3, 4];
    let mut want = Vec::new();
    for &seed in &seeds {
        let x = s.upload(&values(seed, N), 1, N).unwrap();
        let ya = ops_a(s, &x);
        let yb = ops_b(s, &x);
        want.push((outputs(s, &ya), outputs(s, &yb)));
    }
    let (xa, xb) = (
        s.upload(&values(1, N), 1, N).unwrap(),
        s.upload(&values(1, N), 1, N).unwrap(),
    );
    s.begin_trace().unwrap();
    let ya = ops_a(s, &xa);
    let a = s.end_trace().unwrap();
    s.begin_trace().unwrap();
    let yb = ops_b(s, &xb);
    let b = s.end_trace().unwrap();
    let fa = s.trace_footprint(a).unwrap()[0].clone().unwrap();
    let (calls, stores) = s.probe_trace_calls(a).unwrap()[0].clone().unwrap();
    eprintln!(
        "a: {} CALLs, its program store in {stores} pieces",
        calls.len()
    );
    let fb = s.trace_footprint(b).unwrap()[0].clone().unwrap();
    eprintln!(
        "a: {} programs, {} bytes, {} copies of {} bytes in its stream; b: {} programs, {} copies",
        fa.programs,
        fa.program_bytes,
        fa.stream_restores,
        fa.stream_restore_bytes,
        fb.programs,
        fb.stream_restores
    );
    assert_eq!(fb.stream_restores, 0, "the trace that fits copies nothing");
    let mut same = Vec::new();
    let stored = s.stored_restores();
    for (i, &seed) in seeds.iter().enumerate() {
        let x = s.upload(&values(seed, N), 1, N).unwrap();
        s.copy_into(&x, &xa).unwrap();
        s.copy_into(&x, &xb).unwrap();
        s.replay(a).unwrap();
        same.push(outputs(s, &ya) == want[i].0);
        s.replay(b).unwrap();
        same.push(outputs(s, &yb) == want[i].1);
        s.replay(a).unwrap();
        same.push(outputs(s, &ya) == want[i].0);
    }
    let stored = s.stored_restores() - stored;
    // The eager ops after the last replay place their programs by the model the replays left.
    let x = s.upload(&values(seeds[0], N), 1, N).unwrap();
    let y = ops_a(s, &x);
    let eager_after = outputs(s, &y) == want[0].0;
    s.release_trace(a).unwrap();
    s.release_trace(b).unwrap();
    Run {
        same,
        eager_after,
        copies: fa.stream_restores,
        copy_bytes: fa.stream_restore_bytes,
        stored,
    }
}

#[test]
fn a_trace_whose_programs_outgrow_the_cache_replays_as_the_eager_ops() {
    open(|s| {
        assert!(s.program_segments(), "program segments are the default");
        let run = segmented(s);
        assert!(run.copies > 0, "the trace copied no program");
        // Every replay of the segmented trace, on its one unit: straight after itself, and after
        // the other trace.
        assert_eq!(run.stored, 6, "replays that called the stored copies");
        assert!(
            run.same.iter().all(|&x| x),
            "replays against eager: {:?}",
            run.same
        );
        assert!(run.eager_after, "the eager ops after the replays");
        eprintln!(
            "{} copies of {} bytes a replay; replays against eager: {:?}",
            run.copies, run.copy_bytes, run.same
        );
    })
    .unwrap_or_else(|e| panic!("{e}"));
}

/// Trace `a` replayed `n` times in a row, each on a new input: the unit replays whose records were
/// reused, kept ([`Session::kept_replays`]) or moved from another trace's cache
/// ([`Session::moved_replays`]).
fn in_a_row<T: tt_device::Transport>(
    s: &mut Session<T>,
    a: tt_kernels::trace::TraceId,
    (xa, ya): (&DramTensor, &[DramTensor]),
    wants: &[(Vec<f32>, Vec<Vec<u32>>)],
    n: usize,
) -> Result<u64, TensorError> {
    let reused = |s: &Session<T>| s.kept_replays() + s.moved_replays();
    let before = reused(s);
    for (x, want) in wants.iter().cycle().take(n) {
        s.write(xa, x)?;
        s.replay(a)?;
        assert!(outputs(s, ya) == *want, "a replay against the eager ops");
    }
    eprintln!(
        "{n} in a row: {} kept, {} moved so far",
        s.kept_replays(),
        s.moved_replays()
    );
    Ok(reused(s) - before)
}

/// [`ops_a`] twice over, the second's outputs: the same programs in a stream of more entries than
/// one chunk of it (`tt_isa::dm::TRACE_CHUNK_ENTRIES`) holds.
fn ops_a_twice<T: tt_device::Transport>(s: &mut Session<T>, x: &DramTensor) -> Vec<DramTensor> {
    let _ = ops_a(s, x);
    ops_a(s, x)
}

/// [`captured_of`] [`ops_a`].
#[allow(clippy::type_complexity)]
fn captured<T: tt_device::Transport>(
    s: &mut Session<T>,
) -> (
    [tt_kernels::trace::TraceId; 2],
    [DramTensor; 2],
    Vec<DramTensor>,
    Vec<(Vec<f32>, Vec<Vec<u32>>)>,
) {
    captured_of(s, ops_a)
}

/// Both traces captured in the cut cache, the segmented one of `ops`, and for each of three inputs
/// its eager outputs.
#[allow(clippy::type_complexity)]
fn captured_of<T: tt_device::Transport>(
    s: &mut Session<T>,
    ops: fn(&mut Session<T>, &DramTensor) -> Vec<DramTensor>,
) -> (
    [tt_kernels::trace::TraceId; 2],
    [DramTensor; 2],
    Vec<DramTensor>,
    Vec<(Vec<f32>, Vec<Vec<u32>>)>,
) {
    let cache = (2 * program_bytes(s, ops_a) / 3).next_multiple_of(16);
    s.limit_program_cache(cache).unwrap();
    let wants = [2u64, 3, 4]
        .map(|seed| {
            let v = values(seed, N);
            let x = s.upload(&v, 1, N).unwrap();
            let y = ops(s, &x);
            (v, outputs(s, &y))
        })
        .to_vec();
    let inputs = [(); 2].map(|_| s.upload(&values(1, N), 1, N).unwrap());
    s.begin_trace().unwrap();
    let ya = ops(s, &inputs[0]);
    let a = s.end_trace().unwrap();
    s.begin_trace().unwrap();
    let _ = ops_b(s, &inputs[1]);
    let b = s.end_trace().unwrap();
    assert!(
        s.trace_footprint(a).unwrap()[0]
            .clone()
            .unwrap()
            .stream_restores
            > 0,
        "the trace copied no program"
    );
    ([a, b], inputs, ya, wants)
}

#[test]
fn replays_in_a_row_keep_their_records_and_anything_between_walks_them() {
    open(|s| {
        tt_kernels::session::check_replay_records(true);
        let ([a, b], [xa, _xb], ya, wants) = captured(s);
        let io = (&xa, &ya[..]);
        // The first walks from whatever the capture left, the second from where the first ended.
        assert_eq!(in_a_row(s, a, io, &wants, 6).unwrap(), 4, "in a row");
        s.replay(b).unwrap();
        assert_eq!(
            in_a_row(s, a, io, &wants, 4).unwrap(),
            2,
            "after b's replay"
        );
        // Eager ops, which place programs over the trace's and then run from the cache.
        let x = s.upload(&wants[1].0, 1, N).unwrap();
        let y = ops_a(s, &x);
        assert!(
            outputs(s, &y) == wants[1].1,
            "the eager ops after the replays"
        );
        assert_eq!(in_a_row(s, a, io, &wants, 4).unwrap(), 2, "after eager ops");
        s.clear_unprotected_programs().unwrap();
        assert_eq!(
            in_a_row(s, a, io, &wants, 4).unwrap(),
            2,
            "after the cache was cleared"
        );
        // The eager ops place their programs by the records the kept replays left.
        let y = ops_a(s, &x);
        assert!(
            outputs(s, &y) == wants[1].1,
            "the eager ops after kept replays"
        );
        // b between every two: never two in a row. The first two of a's replays after b walk
        // (the first from a cache b's first left, the second records its transition); once b's
        // replay leaves the cache as it did before, a's replay after it takes what that walk did
        // (every reused record is checked against a walk here).
        let between: Vec<u64> = (0..4)
            .map(|_| {
                let n = in_a_row(s, a, io, &wants, 1).unwrap();
                s.replay(b).unwrap();
                n
            })
            .collect();
        eprintln!("b between: {between:?} reused");
        assert_eq!(between, [0, 0, 1, 1], "b between");
        s.release_trace(a).unwrap();
        s.release_trace(b).unwrap();
    })
    .unwrap_or_else(|e| panic!("{e}"));
}

/// The same trace stored in pieces (`Session::place_pieces`: a `CALL` list a piece, its programs'
/// copies read from several channels): its records are kept as one region's are.
#[test]
fn a_trace_in_pieces_keeps_its_records_too() {
    open(|s| {
        tt_kernels::session::check_replay_records(true);
        // A chunk of 64 entries a piece, the least a stream is cut into.
        s.set_trace_piece_bytes(Some(64 * tt_isa::dm::ENTRY_BYTES));
        let ([a, b], [xa, _xb], ya, wants) = captured_of(s, ops_a_twice);
        s.set_trace_piece_bytes(None);
        let (calls, _) = s.probe_trace_calls(a).unwrap()[0].clone().unwrap();
        assert!(calls.len() >= 2, "stored in one piece: {calls:?}");
        let io = (&xa, &ya[..]);
        assert_eq!(in_a_row(s, a, io, &wants, 6).unwrap(), 4, "in a row");
        s.replay(b).unwrap();
        assert_eq!(in_a_row(s, a, io, &wants, 4).unwrap(), 2, "after b");
        s.release_trace(a).unwrap();
        s.release_trace(b).unwrap();
    })
    .unwrap_or_else(|e| panic!("{e}"));
}

/// A profile lists the programs a kept replay put back as it does a walked one's, and they add up to
/// the bytes the movers copied. On a card only: the simulator has no timestamper (divergence row 54).
#[cfg(all(feature = "silicon", feature = "profile"))]
#[test]
fn a_profile_lists_what_a_kept_replay_put_back() {
    open(|s| {
        let ([a, b], [xa, _xb], ya, wants) = captured(s);
        s.profile_mode(Some(Default::default())).unwrap();
        assert_eq!(in_a_row(s, a, (&xa, &ya), &wants, 4).unwrap(), 2);
        let report = s.profile_mode(None).unwrap().expect("a profile");
        let [t] = &report.traces.values().collect::<Vec<_>>()[..] else {
            panic!("one trace was replayed");
        };
        let told: Vec<(u32, u32, u64)> = t
            .replay_records
            .iter()
            .map(|r| (r.reloads, r.reload_units, r.restore_mover_bytes))
            .collect();
        eprintln!("reloads, units, bytes by the movers, a replay: {told:?}");
        assert_eq!(told.len(), 4);
        assert!(told[1].0 > 0, "the walked replay put nothing back");
        assert_eq!(told[2], told[1], "the first kept replay against the walk");
        assert_eq!(told[3], told[1], "the second");
        let listed: u64 = t.reloads.values().map(|(_, bytes)| bytes).sum();
        assert_eq!(listed, told.iter().map(|t| t.2).sum::<u64>());
        s.release_trace(a).unwrap();
        s.release_trace(b).unwrap();
    })
    .unwrap_or_else(|e| panic!("{e}"));
}

/// A replay that fails leaves no kept record behind: its unit's mover is started again, which makes
/// the trace stale, so it is refused by name instead of replayed on what the failure left; the ops,
/// and the trace captured again, are right.
#[test]
fn a_failed_replay_s_records_are_never_used_again() {
    use tt_device::tlb::WindowKind;
    open(|s| {
        tt_kernels::session::check_replay_records(true);
        let ([a, b], [xa, _xb], ya, wants) = captured(s);
        assert_eq!(in_a_row(s, a, (&xa, &ya), &wants, 4).unwrap(), 2);
        s.sync().unwrap();
        // The mover's queue stopped on an error, as a refused entry stops it.
        let tile = s.tile();
        let dev = s.device();
        let w = dev.alloc_window(WindowKind::TwoMib).unwrap();
        let mut stop = |at, value| dev.write32(&w, tile, at, value).unwrap();
        stop(tt_isa::dm::QUEUE_ERROR_AT, 1);
        stop(tt_isa::dm::QUEUE_ERROR, tt_isa::dm::error::OP);
        let failed = s.replay(a).and_then(|()| s.sync());
        assert!(failed.is_err(), "the stopped queue was not reported");
        let kept = (s.kept_replays(), s.moved_replays());
        match s.replay(a) {
            Err(TensorError::Trace(TraceError::Stale)) => {}
            other => panic!("replayed after a failure: {other:?}"),
        }
        assert_eq!(
            (s.kept_replays(), s.moved_replays()),
            kept,
            "a kept record used after a failure"
        );
        s.release_trace(a).unwrap();
        s.release_trace(b).unwrap();
        let x = s.upload(&wants[2].0, 1, N).unwrap();
        let y = ops_a(s, &x);
        assert!(
            outputs(s, &y) == wants[2].1,
            "the eager ops after a failure"
        );
        let x = s.upload(&wants[0].0, 1, N).unwrap();
        s.begin_trace().unwrap();
        let y = ops_a(s, &x);
        let again = s.end_trace().unwrap();
        assert_eq!(in_a_row(s, again, (&x, &y), &wants, 5).unwrap(), 3);
        s.release_trace(again).unwrap();
    })
    .unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn a_wrong_kept_record_is_refused_by_the_check() {
    open(|s| {
        tt_kernels::session::check_replay_records(true);
        tt_kernels::session::probe_wrong_replay_records(true);
        let ([a, _], [xa, _xb], ya, wants) = captured(s);
        let io = (&xa, &ya[..]);
        assert_eq!(in_a_row(s, a, io, &wants, 2).unwrap(), 0, "both walked");
        let e = in_a_row(s, a, io, &wants, 1).expect_err("the wrong record was not caught");
        assert!(e.to_string().contains("kept program records"), "{e}");
        eprintln!("refused: {e}");
        // Refused once its `CALL`s were queued: the replay itself, whose programs were right, is
        // waited for, so that no card is left reading when the process ends.
        s.sync().unwrap();
    })
    .unwrap_or_else(|e| panic!("{e}"));
}

/// A replay that takes a transition another trace's replay left the cache for, its record made
/// wrong (`probe_wrong_replay_records`), is refused by the check: a and b in turn until one is.
#[test]
fn a_wrong_transition_is_refused_by_the_check() {
    open(|s| {
        tt_kernels::session::check_replay_records(true);
        tt_kernels::session::probe_wrong_replay_records(true);
        let ([a, b], [xa, _xb], ya, wants) = captured(s);
        let io = (&xa, &ya[..]);
        let e = (0..6)
            .find_map(|_| {
                in_a_row(s, a, io, &wants, 1)
                    .err()
                    .or_else(|| s.replay(b).err())
            })
            .expect("no wrong transition was caught");
        assert!(e.to_string().contains("another trace's cache"), "{e}");
        eprintln!("refused: {e}");
        s.sync().unwrap();
    })
    .unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn the_host_restores_the_first_segment_with_mover_restores_off() {
    open(|s| {
        s.set_mover_restore(false);
        let run = segmented(s);
        assert!(run.copies > 0, "the trace copied no program");
        assert_eq!(run.stored, 0, "no copies are stored");
        assert!(
            run.same.iter().all(|&x| x),
            "replays against eager: {:?}",
            run.same
        );
        assert!(run.eager_after, "the eager ops after the replays");
    })
    .unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn with_segments_off_the_capture_is_refused_as_crowded() {
    open(|s| {
        let pa = program_bytes(s, ops_a);
        s.limit_program_cache((2 * pa / 3).next_multiple_of(16))
            .unwrap();
        s.set_program_segments(false);
        let x = s.upload(&values(1, N), 1, N).unwrap();
        s.begin_trace().unwrap();
        // The op refused is recorded, and the capture's end refuses it all.
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| ops_a(s, &x)));
        match s.end_trace() {
            Err(TensorError::Trace(TraceError::ProgramsCrowded(why))) => {
                eprintln!("refused: {why}");
                // It says why it began no segment, and who has the cache's bytes.
                assert!(
                    why.contains("no program segment begun: program segments are off"),
                    "{why}"
                );
                assert!(why.contains("the capture in progress holds"), "{why}");
                assert!(why.contains("other traces"), "{why}");
            }
            other => panic!("not refused as crowded: {:?}", other.map(|id| id.raw())),
        }
    })
    .unwrap_or_else(|e| panic!("{e}"));
}

/// The child panics only if the control passes (a panic's exit code); a wrong output or a failed
/// replay ends it normally, and the simulator refusing a wrong program kills it with another
/// code. Either of those is the control failing, as it must.
#[cfg(not(feature = "silicon"))]
#[test]
fn without_the_copies_a_replay_runs_an_earlier_segment_s_programs() {
    let r = open(|s| {
        tt_kernels::session::probe_skip_stream_restore(true);
        let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| segmented(s)));
        if let Ok(run) = run {
            if run.same.iter().all(|&x| x) {
                panic!("the control passed: {:?}", run.same);
            }
            eprintln!("replays against eager without the copies: {:?}", run.same);
        }
    });
    if let Err(e) = r {
        assert!(!e.contains("panicked"), "the control passed: {e}");
        eprintln!("the simulator refused the wrong programs: {e}");
    }
}

/// The program store and the stream in pieces (`Session::set_trace_piece_bytes`): each copy's
/// `READ` names its program's piece, each piece of the stream its own `CALL`.
/// The replays are still the eager ops, bit for bit.
#[test]
fn in_pieces_the_trace_still_replays_as_the_eager_ops() {
    open(|s| {
        s.set_trace_piece_bytes(Some(4096));
        let run = segmented(s);
        assert!(run.copies > 0, "the trace copied no program");
        assert!(
            run.same.iter().all(|&x| x),
            "replays against eager: {:?}",
            run.same
        );
        assert!(run.eager_after, "the eager ops after the replays");
    })
    .unwrap_or_else(|e| panic!("{e}"));
}

/// [`SPREAD`]'s ops on `x`, each its own programs, `filler` words no trace names placed after
/// each one's; the last op's output, or the first refusal.
fn spread<T: tt_device::Transport>(
    s: &mut Session<T>,
    x: &DramTensor,
    kinds: &[u32],
    filler: usize,
) -> Result<DramTensor, TensorError> {
    let mut y = s.eltwise(op(kind_sfpu::ABS), x, None)?;
    for (i, &k) in kinds.iter().enumerate() {
        if filler > 0 {
            s.probe_place_filler(0, 0xf111_0000 + i as u32, filler)?;
        }
        let next = s.eltwise(op(k), &y, None)?;
        s.free(std::mem::replace(&mut y, next))?;
    }
    Ok(y)
}

const SPREAD: [u32; 7] = [
    kind_sfpu::SQRT,
    kind_sfpu::TANH,
    kind_sfpu::SIGMOID,
    kind_sfpu::SIN,
    kind_sfpu::COS,
    kind_sfpu::ATAN,
    kind_sfpu::EXP,
];

/// A capture whose programs lie apart (evictable words between them) with room for the next op's
/// in all but in no one place is refused as scattered, so that it is taken again in cleared
/// caches. Scattered there too, another clear would not pack it: it begins a program segment
/// (`Session::clear_unprotected_programs`), and its replays are the eager ops. The control: without
/// that, it is refused for good, as a Qwen4 chunk was (`1797782485`).
#[test]
fn a_capture_scattered_in_a_cleared_cache_begins_a_segment() {
    use tt_kernels::session::{probe_unrepaired, UNREPAIRED_SCATTERED};
    const FILLER: usize = 128;
    open(|s| {
        let want: Vec<Vec<u32>> = [2u64, 3]
            .iter()
            .map(|&seed| {
                let x = s.upload(&values(seed, N), 1, N).unwrap();
                let y = spread(s, &x, &SPREAD, 0).unwrap();
                bits(&s.download(&y).unwrap())
            })
            .collect();
        // What all but the last op's programs take, and a filler after each.
        let x = s.upload(&values(1, N), 1, N).unwrap();
        let bytes = |s: &mut Session<_>, kinds: &[u32]| {
            s.begin_trace().unwrap();
            spread(s, &x, kinds, 0).unwrap();
            let id = s.end_trace().unwrap();
            let f = s.trace_footprint(id).unwrap()[0].clone().unwrap();
            s.release_trace(id).unwrap();
            f.program_bytes
        };
        let most = bytes(s, &SPREAD[..SPREAD.len() - 1]);
        let all = bytes(s, &SPREAD);
        let room = (4 * FILLER * SPREAD.len()) as u64;
        eprintln!("{most} bytes but for the last op, {all} with it, {room} between them");
        assert!(
            all - most <= room,
            "the last op's programs have no room at all"
        );
        s.limit_program_cache((most + room).next_multiple_of(16))
            .unwrap();
        let capture = |s: &mut Session<_>| {
            s.begin_trace().unwrap();
            let y = spread(s, &x, &SPREAD, FILLER);
            (y, s.end_trace())
        };
        let scattered = |r: &Result<_, TensorError>| {
            matches!(r, Err(TensorError::Trace(TraceError::ProgramsScattered(_))))
        };
        // Why it began no segment, as the refusal says it.
        let why = |r: &Result<tt_kernels::trace::TraceId, TensorError>| match r {
            Err(TensorError::Trace(TraceError::ProgramsScattered(d))) => d.clone(),
            _ => String::new(),
        };
        let (_, first) = capture(s);
        assert!(
            why(&first).contains("its caches were not cleared for it"),
            "{}",
            why(&first)
        );
        assert!(
            scattered(&first),
            "not scattered: {:?}",
            first.map(|id| id.raw())
        );

        probe_unrepaired(UNREPAIRED_SCATTERED);
        s.clear_unprotected_programs().unwrap();
        let (_, again) = capture(s);
        assert!(why(&again).contains("the repair is off"), "{}", why(&again));
        assert!(
            scattered(&again),
            "the control passed: {:?}",
            again.map(|id| id.raw())
        );
        probe_unrepaired(0);

        s.clear_unprotected_programs().unwrap();
        let (y, id) = capture(s);
        let (y, id) = (y.unwrap(), id.unwrap());
        let f = s.trace_footprint(id).unwrap()[0].clone().unwrap();
        assert!(f.stream_restores > 0, "no segment was begun");
        for (seed, want) in [2u64, 3].iter().zip(&want) {
            let new = s.upload(&values(*seed, N), 1, N).unwrap();
            s.copy_into(&new, &x).unwrap();
            for i in 0..2 {
                s.replay(id).unwrap();
                assert_eq!(
                    &bits(&s.download(&y).unwrap()),
                    want,
                    "seed {seed}, replay {i}"
                );
            }
        }
        s.release_trace(id).unwrap();

        // Only for the capture after the clear.
        let (_, next) = capture(s);
        eprintln!(
            "a capture after that one: {}",
            if scattered(&next) {
                "scattered"
            } else {
                "kept"
            }
        );
    })
    .unwrap_or_else(|e| panic!("{e}"));
}

/// A capture refused as scattered on one unit is taken again with that unit alone cleared
/// (`Session::clear_scattered_programs`): on the other, which had room, the program it shares with
/// a live trace stays where that trace holds it, so the two replayed in turn put nothing back
/// there. The control: every unit cleared (`Session::clear_unprotected_programs`), it is packed over
/// the live trace's, and each puts its own back at every replay. Both ways the replays are the
/// eager ops.
#[test]
fn a_scattered_capture_moves_no_program_on_a_unit_that_had_room() {
    use tt_kernels::program_cache::{Event, Outcome};
    const FILLER: usize = 128;
    let put_back = |e: &Event| match e {
        Event::Restore { result, .. } | Event::RestoreQueued { result, .. } => {
            matches!(result, Outcome::Upload(_))
        }
        _ => false,
    };
    open_on(TileChoice::Count(2), |s| {
        // The live trace: two programs a unit, on both units.
        let live = |s: &mut Session<_>, x: &DramTensor| {
            s.set_spread(Spread::Fixed(2));
            let a = s.eltwise(op(kind_sfpu::LOG), x, None).unwrap();
            let y = s.eltwise(op(kind_sfpu::ATAN), x, None).unwrap();
            vec![a, y]
        };
        // The other: the second of them on both units, then a chain on the first alone.
        let other = |s: &mut Session<_>, x: &DramTensor, kinds: &[u32], filler: usize| {
            s.set_spread(Spread::Fixed(2));
            let y = s.eltwise(op(kind_sfpu::ATAN), x, None)?;
            s.set_spread(Spread::Fixed(1));
            Ok::<_, TensorError>(vec![y, spread(s, x, kinds, filler)?])
        };
        // Its programs are the live trace's in nothing but the one they share.
        let chain = &SPREAD.map(|k| {
            if k == kind_sfpu::ATAN {
                kind_sfpu::RECIP
            } else {
                k
            }
        });
        let x = s.upload(&values(1, N), 1, N).unwrap();
        let y = live(s, &x);
        let want_live = outputs(s, &y);
        let y = other(s, &x, chain, 0).unwrap();
        let want_other = outputs(s, &y);
        let bytes = |s: &mut Session<_>, kinds: &[u32]| {
            s.begin_trace().unwrap();
            other(s, &x, kinds, 0).unwrap();
            let id = s.end_trace().unwrap();
            let f = s.trace_footprint(id).unwrap()[0].clone().unwrap();
            s.release_trace(id).unwrap();
            f.program_bytes
        };
        // Room for all of it only where it packs: what the last op needs lies in pieces.
        let room = bytes(s, chain) + 64;

        // The bytes the two traces put back, replayed in turn, once they have settled.
        let round = |s: &mut Session<_>, alone: bool| {
            s.limit_program_cache(room.next_multiple_of(16)).unwrap();
            s.begin_trace().unwrap();
            let ya = live(s, &x);
            let a = s.end_trace().unwrap();
            assert!(!s.clear_scattered_programs().unwrap(), "none was refused");
            s.begin_trace().unwrap();
            let _ = other(s, &x, chain, FILLER);
            let refused = s.end_trace();
            assert!(
                matches!(
                    refused,
                    Err(TensorError::Trace(TraceError::ProgramsScattered(_)))
                ),
                "not scattered: {:?}",
                refused.map(|id| id.raw())
            );
            match alone {
                true => assert!(s.clear_scattered_programs().unwrap(), "no unit was named"),
                false => s.clear_unprotected_programs().unwrap(),
            }
            s.begin_trace().unwrap();
            let yb = other(s, &x, chain, FILLER).unwrap();
            let b = s.end_trace().unwrap();
            assert!(!s.clear_scattered_programs().unwrap(), "it was kept since");
            // How many programs each unit puts back a round.
            let mut each = Vec::new();
            for i in 0..4 {
                s.set_program_log(true);
                s.replay(a).unwrap();
                s.replay(b).unwrap();
                let back = |log: &Vec<Event>| log.iter().filter(|e| put_back(e)).count();
                each.push(s.take_program_log().iter().map(back).collect());
                assert!(outputs(s, &ya) == want_live, "the live trace, round {i}");
                assert!(outputs(s, &yb) == want_other, "the other, round {i}");
            }
            for id in [a, b] {
                s.release_trace(id).unwrap();
            }
            eprintln!("cleared alone {alone}: programs put back, a unit each round: {each:?}");
            each
        };
        let alone: Vec<Vec<usize>> = round(s, true);
        assert!(alone.iter().all(|r| r[1] == 0), "{alone:?}");
        assert!(
            alone.iter().all(|r| r[0] > 0),
            "the first had room: {alone:?}"
        );
        let all = round(s, false);
        assert!(all.iter().all(|r| r[1] > 0), "the control: {all:?}");
    })
    .unwrap_or_else(|e| panic!("{e}"));
}

/// Units for the first replay's claims: the "store trace" op runs on a few of them, the trace on
/// all of them.
const MANY: usize = 120;
/// Rows of the many-unit trace's input (each of [`N`] columns): a tile row or more for every unit.
const MANY_ROWS: usize = 128;

/// [`ops_a`] on [`MANY`] units, then a chain of SFPU ops on one unit (the first), which keeps that
/// unit busy after the others are done: the op that stores the trace runs there too (one unit, as
/// the spread is when the capture ends), so the store lands well after the other units could
/// copy from it. The cache cut to two thirds of the programs on the unit that holds the most
/// but the first, so that every unit copies programs back, captured, and replayed straight after the capture, nothing synced between; then replayed again
/// on a new input. Whether each replay's outputs are the eager ones, and the trace's copies a
/// replay.
fn first_replay_on_many<T: tt_device::Transport>(s: &mut Session<T>) -> (Vec<bool>, u32) {
    let shape = (MANY_ROWS, N);
    let up = |s: &mut Session<T>, seed| {
        s.upload(&values(seed, shape.0 * shape.1), shape.0, shape.1)
            .unwrap()
    };
    // The trace's ops; the spread left at one unit, for the store.
    let ops = |s: &mut Session<T>, x: &DramTensor| {
        s.set_spread(Spread::All);
        let mut ys = ops_a(s, x);
        s.set_spread(Spread::Fixed(1));
        let mut y = s.eltwise(op(kind_sfpu::TANH), x, None).unwrap();
        for k in [
            kind_sfpu::SIN,
            kind_sfpu::COS,
            kind_sfpu::ATAN,
            kind_sfpu::SIGMOID,
        ] {
            y = s.eltwise(op(k), &y, None).unwrap();
        }
        ys.push(y);
        ys
    };
    let mut want = Vec::new();
    for seed in [1u64, 2] {
        let x = up(s, seed);
        let y = ops(s, &x);
        want.push(outputs(s, &y));
    }
    let x = up(s, 1);
    s.begin_trace().unwrap();
    let _ = ops(s, &x);
    let id = s.end_trace().unwrap();
    // The most on any unit but the first, which holds the chain's programs too.
    let most = s
        .trace_footprint(id)
        .unwrap()
        .into_iter()
        .skip(1)
        .flatten()
        .map(|f| f.program_bytes)
        .max()
        .unwrap();
    s.release_trace(id).unwrap();
    s.limit_program_cache((2 * most / 3).next_multiple_of(16))
        .unwrap();
    s.begin_trace().unwrap();
    let y = ops(s, &x);
    let id = s.end_trace().unwrap();
    s.set_spread(Spread::All);
    let copies: u32 = s
        .trace_footprint(id)
        .unwrap()
        .into_iter()
        .flatten()
        .map(|f| f.stream_restores)
        .sum();
    eprintln!("{most} program bytes on the busiest unit but the first; {copies} copies a replay");
    let mut same = Vec::new();
    s.replay(id).unwrap();
    same.push(outputs(s, &y) == want[0]);
    let fresh = up(s, 2);
    s.copy_into(&fresh, &x).unwrap();
    s.replay(id).unwrap();
    same.push(outputs(s, &y) == want[1]);
    s.release_trace(id).unwrap();
    s.limit_program_cache(tt_isa::l1::PROGRAM_CACHE.len())
        .unwrap();
    (same, copies)
}

/// A segmented trace on many units replayed straight after its capture: the first replay's program
/// copies read what was stored, and every replay is the eager ops.
#[test]
fn the_first_replay_on_many_units_copies_what_was_stored() {
    open_on(TileChoice::Count(MANY), |s| {
        let (same, copies) = first_replay_on_many(s);
        assert!(copies > 0, "the trace copied no program");
        assert!(same.iter().all(|&x| x), "replays against eager: {same:?}");
    })
    .unwrap_or_else(|e| panic!("{e}"));
}

/// The negative control (the simulator only: on silicon a wrong program can hang a core): the
/// first replay's program copies queued before their units are ordered after the op that stored
/// the trace (`probe_unfenced_store`, the code before 2026-12-22) copy back a program store not yet
/// written. The simulator stops the child (`UndefinedBehavior: tensix_decode_and_execute:
/// opcode=0x0`) or its outputs are not the eager ones. A replay that agrees exits the child
/// cleanly, so the control fails.
#[cfg(not(feature = "silicon"))]
#[test]
#[should_panic(expected = "the forked child")]
fn unfenced_the_first_replay_copies_a_store_not_yet_written() {
    open_on(TileChoice::Count(MANY), |s| {
        tt_kernels::session::probe_unfenced_store(true);
        let (same, copies) = first_replay_on_many(s);
        if copies == 0 || same.iter().all(|&x| x) {
            eprintln!("the control did not fail: {copies} copies, replays against eager {same:?}");
            std::process::exit(0);
        }
        panic!("replays against eager: {same:?}");
    })
    .unwrap_or_else(|e| panic!("{e}"));
}
