//! GDDR shared between traces (`Session::set_scratch_sharing`): a capture that reuses its own tensors'
//! slots takes the live traces' scratch as well, so a session's traces hold their largest's scratch
//! between them. A trace's units start after everything queued before it, and it writes its scratch before
//! reading it. Only a capture that applies a plan shares: the plan says which tensors outlive the capture.
//!
//! The claims, on a session of four units, against the same chains run eagerly, bit for bit:
//! - **Same bits, in any order.** Traces of three shapes replayed in turn, and **every** trace's output read
//!   after **each** replay: no replay writes what another trace left for a reader. The same with replays queued
//!   behind one another, nothing waited for between.
//! - **Less held** than the same traces apart, with no capture refused; a capture with no plan shares nothing.
//! - **What is given back is nobody's.** Traces released in any order, one of them while a capture is open
//!   that took its scratch: tensors allocated after keep their values through the others' replays, and every
//!   byte is back at the end.
//! - **What outlives a capture unforeseen** is refused by name, and right when captured again. While its
//!   caller holds it no trace replays over it and no capture takes its place; made to be kept (`Session::keep_past_capture`), it lies apart.
//! - **What another card may still read** when a capture ends, the last exchange's, is never shared (two cards).
//!
//! The control: an output kept in other traces' scratch is written over by their replays.

use tt_kernels::kind;
use tt_kernels::session::{probe_share_outputs, Session, TileChoice};
use tt_kernels::sfpu::ops::kind_sfpu;
use tt_kernels::tensor::{DramTensor, Eltwise, TensorError};
use tt_kernels::trace::{TraceError, TraceId};
use tt_ttsim::fork_scope;

const UNITS: usize = 4;
/// Each trace's input: its chain is too large for L1 residency, so its replays write their scratch, of three
/// sizes, the largest neither first nor last.
const SHAPES: [[usize; 2]; 3] = [[64, 1024], [96, 1536], [64, 1280]];
/// A second input, whose chain a plan keeps in L1: a graph with nothing resident has no plan.
const SMALL: [usize; 2] = [32, 512];

fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            // Away from zero: `RECIP` and `LOG` are taken of them.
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
fn open(f: impl FnOnce(&mut Session<Transport<'_>>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(
            dev,
            tt_firmware_images::ROLES,
            TileChoice::Count(UNITS),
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
fn open(f: impl FnOnce(&mut Session<Transport<'_>>)) {
    if let Err(e) = fork_scope(|| {
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::Count(UNITS),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

type S<'a> = Session<Transport<'a>>;

/// [`chain`] over `x`, and over `w` for nothing but a plan.
fn chains(s: &mut S<'_>, x: &DramTensor, w: &DramTensor) -> DramTensor {
    let small = chain(s, w);
    let y = chain(s, x);
    s.free(small).unwrap();
    y
}

/// `x`'s chain of seven tensors, each intermediate freed once its last reader is queued.
fn chain(s: &mut S<'_>, x: &DramTensor) -> DramTensor {
    let mut t = s.eltwise(op(kind_sfpu::EXP), x, None).unwrap();
    for (kind, by_x) in [
        (kind_sfpu::RECIP, false),
        (kind::MUL, true),
        (kind_sfpu::ABS, false),
        (kind_sfpu::LOG, false),
        (kind_sfpu::DIV, true),
        (kind::MUL, true),
    ] {
        let next = s.eltwise(op(kind), &t, by_x.then_some(x)).unwrap();
        s.free(t).unwrap();
        t = next;
    }
    t
}

fn free_total(s: &mut S<'_>) -> u64 {
    s.dram_free_bytes_by_channel().unwrap().1
}

struct Traced {
    shape: [usize; 2],
    x: DramTensor,
    w: DramTensor,
    y: DramTensor,
    id: TraceId,
    /// What the last replay should have left in `y`.
    want: Vec<u32>,
}

/// The chain of `seed`'s input, eagerly.
fn eager(s: &mut S<'_>, [r, c]: [usize; 2], seed: u64) -> Vec<u32> {
    let x = s.upload(&values(seed, r * c), r, c).unwrap();
    let y = chain(s, &x);
    let out = bits(&s.download(&y).unwrap());
    s.free(y).unwrap();
    s.free(x).unwrap();
    out
}

fn key([r, c]: [usize; 2]) -> u64 {
    (r * 10_000 + c) as u64
}

/// The plan pass of `f`, its plan left for the next planned capture.
fn plan(s: &mut S<'_>, f: impl FnOnce(&mut S<'_>) -> Vec<DramTensor>) {
    s.begin_trace_planning().unwrap();
    let made = f(s);
    let id = s.end_trace().unwrap();
    made.into_iter().for_each(|t| s.free(t).unwrap());
    s.release_trace(id).unwrap();
}

/// Capture the chain over an input of `shape`, by its plan or with none, again while it is refused for what
/// outlived it: the trace, and how often it was refused.
fn capture(s: &mut S<'_>, shape: [usize; 2], planned: bool) -> (Traced, u32) {
    let [r, c] = shape;
    let x = s.upload(&values(1, r * c), r, c).unwrap();
    let w = s
        .upload(&values(7, SMALL[0] * SMALL[1]), SMALL[0], SMALL[1])
        .unwrap();
    let want = eager(s, shape, 1);
    if planned {
        plan(s, |s| vec![chains(s, &x, &w)]);
    }
    let mut refused = 0;
    loop {
        match (planned, refused) {
            (false, _) => s.begin_trace().unwrap(),
            (true, 0) => assert!(
                s.begin_trace_planned_as(key(shape)).unwrap(),
                "{shape:?} plans nothing"
            ),
            (true, _) => assert!(
                s.begin_trace_cached(key(shape)).unwrap(),
                "the plan is kept"
            ),
        }
        let y = chains(s, &x, &w);
        match s.end_trace() {
            Ok(id) => {
                let t = Traced {
                    shape,
                    x,
                    w,
                    y,
                    id,
                    want,
                };
                return (t, refused);
            }
            Err(TensorError::Trace(TraceError::Outlived(n))) => {
                assert_eq!(n, 1, "the output alone outlives the chain");
                s.free(y).unwrap();
                refused += 1;
            }
            Err(e) => panic!("{e}"),
        }
    }
}

impl Traced {
    fn replay(&mut self, s: &mut S<'_>, seed: u64) {
        self.write(s, seed);
        s.replay(self.id).unwrap();
    }

    /// `seed`'s values into its input, and what its replay should leave.
    fn write(&mut self, s: &mut S<'_>, seed: u64) {
        let [r, c] = self.shape;
        self.want = eager(s, self.shape, seed);
        let fresh = s.upload(&values(seed, r * c), r, c).unwrap();
        s.copy_into(&fresh, &self.x).unwrap();
        s.free(fresh).unwrap();
    }

    fn holds_what_it_should(&self, s: &mut S<'_>) -> bool {
        bits(&s.download(&self.y).unwrap()) == self.want
    }

    fn release(self, s: &mut S<'_>) {
        s.free(self.y).unwrap();
        s.release_trace(self.id).unwrap();
        s.free(self.x).unwrap();
        s.free(self.w).unwrap();
    }
}

/// Traces of [`SHAPES`] captured, `sharing` or each its own scratch: them, the bytes they hold and how many
/// captures were refused.
fn captured(s: &mut S<'_>, sharing: bool, planned: bool) -> (Vec<Traced>, u64, u32) {
    s.sync().unwrap();
    let before = free_total(s);
    s.set_capture_reuse(true);
    s.set_scratch_sharing(sharing);
    let (traces, refused): (Vec<_>, Vec<_>) =
        SHAPES.map(|d| capture(s, d, planned)).into_iter().unzip();
    s.sync().unwrap();
    (traces, before - free_total(s), refused.iter().sum())
}

/// Replays in turn, each trace after each other and after itself: whether every trace's output was its own
/// after each.
fn all_hold(s: &mut S<'_>, traces: &mut [Traced]) -> bool {
    let mut held = true;
    for (seed, i) in (2..).zip([0, 1, 2, 1, 0, 0, 2, 2, 1]) {
        let Some(t) = traces.get_mut(i) else { continue };
        t.replay(s, seed);
        for t in traces.iter() {
            held &= t.holds_what_it_should(s);
        }
    }
    held
}

/// Every input written, then the replays queued behind one another with nothing waited for between, each order's
/// last over what the others left: whether every trace's output was its own at the end.
fn hold_back_to_back(s: &mut S<'_>, traces: &mut [Traced]) -> bool {
    let orders = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut held = true;
    for (seed, order) in (20..).zip(orders) {
        for (t, seed) in traces.iter_mut().zip(seed * 3..) {
            t.write(s, seed);
        }
        s.sync().unwrap();
        // Each twice: a trace straight after itself too.
        for i in order.into_iter().chain(order).chain([order[2]]) {
            s.replay(traces[i].id).unwrap();
        }
        for t in traces.iter() {
            held &= t.holds_what_it_should(s);
        }
    }
    held
}

fn scratch(s: &mut S<'_>, traces: &[Traced]) -> Vec<(u64, u64)> {
    traces
        .iter()
        .map(|t| s.trace_scratch_bytes(t.id).unwrap())
        .collect()
}

fn release_all(s: &mut S<'_>, traces: Vec<Traced>, before: u64) {
    traces.into_iter().for_each(|t| t.release(s));
    s.sync().unwrap();
    assert_eq!(free_total(s), before, "every byte back");
}

/// Tensors that go where what was given back lay, and their values.
fn fills(s: &mut S<'_>) -> Vec<(DramTensor, Vec<u32>)> {
    let fill = |i: u64| {
        let v = values(100 + i, 64 * 1536);
        (s.upload(&v, 64, 1536).unwrap(), bits(&v))
    };
    (0..6).map(fill).collect()
}

fn fills_hold(s: &mut S<'_>, fills: Vec<(DramTensor, Vec<u32>)>) {
    for (t, want) in fills {
        assert!(
            bits(&s.download(&t).unwrap()) == want,
            "a replay wrote a tensor"
        );
        s.free(t).unwrap();
    }
}

#[test]
fn planned_traces_share_their_scratch_and_replay_as_they_ran() {
    open(|s| {
        s.sync().unwrap();
        let before = free_total(s);
        let (mut apart, held_apart, refused) = captured(s, false, true);
        assert_eq!(refused, 0);
        assert!(all_hold(s, &mut apart), "apart");
        release_all(s, apart, before);

        let (mut traces, held, refused) = captured(s, true, true);
        let own = scratch(s, &traces);
        println!("MEASURE {held} bytes held, {held_apart} apart, scratch {own:?}");
        assert_eq!(refused, 0, "the plans say what outlives them");
        let largest = own.iter().map(|b| b.0).max().unwrap();
        let sum: u64 = own.iter().map(|b| b.0).sum();
        assert!(own[0].1 < sum && own[0].1 >= largest, "{own:?}");
        assert!(held < held_apart, "{held} of {held_apart}");
        assert!(all_hold(s, &mut traces), "shared");
        assert!(
            hold_back_to_back(s, &mut traces),
            "queued behind one another"
        );

        // The one with the most scratch goes: what no other took of it is anyone's.
        traces.remove(1).release(s);
        let fills = fills(s);
        assert!(all_hold(s, &mut traces), "after a release");
        fills_hold(s, fills);
        release_all(s, traces, before);
    });
}

#[test]
fn captures_with_no_plan_share_nothing() {
    open(|s| {
        s.sync().unwrap();
        let before = free_total(s);
        let (mut traces, _, refused) = captured(s, true, false);
        assert_eq!(refused, 0);
        let own = scratch(s, &traces);
        assert_eq!(own[0].1, own.iter().map(|b| b.0).sum::<u64>(), "{own:?}");
        assert!(all_hold(s, &mut traces));
        release_all(s, traces, before);
    });
}

/// A trace released while a capture is open that took its scratch: the capture's from then on.
#[test]
fn a_trace_released_during_a_capture_leaves_it_what_it_took() {
    open(|s| {
        s.sync().unwrap();
        let before = free_total(s);
        s.set_capture_reuse(true);
        s.set_scratch_sharing(true);
        let (first, _) = capture(s, SHAPES[1], true);
        let shape = SHAPES[0];
        let [r, c] = shape;
        let x = s.upload(&values(1, r * c), r, c).unwrap();
        let w = s
            .upload(&values(7, SMALL[0] * SMALL[1]), SMALL[0], SMALL[1])
            .unwrap();
        let want = eager(s, shape, 1);
        plan(s, |s| vec![chains(s, &x, &w)]);
        assert!(s.begin_trace_planned_as(key(shape)).unwrap());
        first.release(s);
        let y = chains(s, &x, &w);
        let id = s.end_trace().unwrap();
        let mut traces = vec![Traced {
            shape,
            x,
            w,
            y,
            id,
            want,
        }];
        let fills = fills(s);
        assert!(all_hold(s, &mut traces));
        fills_hold(s, fills);
        release_all(s, traces, before);
    });
}

/// Outputs its plan does not name: refused, and captured again they are kept apart.
#[test]
fn an_output_the_plan_does_not_name_is_refused_then_kept_apart() {
    open(|s| {
        s.sync().unwrap();
        let before = free_total(s);
        probe_share_outputs(1);
        let (mut traces, _, refused) = captured(s, true, true);
        assert!(refused > 0, "no output lay in shared scratch");
        assert!(all_hold(s, &mut traces));
        release_all(s, traces, before);
    });
}

/// A tensor its caller holds past the capture, unknown to the plan: no replay writes over it unsaid, and made
/// to be kept it lies where none writes.
#[test]
fn what_a_caller_holds_past_a_capture_is_not_written_over() {
    open(|s| {
        s.sync().unwrap();
        let before = free_total(s);
        s.set_capture_reuse(true);
        s.set_scratch_sharing(true);
        let (mut first, _) = capture(s, SHAPES[1], true);
        let [r, c] = SHAPES[0];
        let x = s.upload(&values(1, r * c), r, c).unwrap();
        let w = s
            .upload(&values(7, SMALL[0] * SMALL[1]), SMALL[0], SMALL[1])
            .unwrap();
        for keep in [false, true] {
            let ops = |s: &mut S<'_>| {
                s.keep_past_capture(keep);
                let e = s.eltwise(op(kind_sfpu::EXP), &x, None).unwrap();
                s.keep_past_capture(false);
                (chains(s, &e, &w), e)
            };
            plan(s, |s| {
                let (y, e) = ops(s);
                s.free(e).unwrap();
                vec![y]
            });
            assert!(s.begin_trace_planned_as(7).unwrap());
            let (y, e) = ops(s);
            let ended = s.end_trace();
            println!("held past its capture, kept {keep}: {ended:?}");
            s.free(y).unwrap();
            if keep {
                assert!(ended.is_ok(), "{ended:?}");
                let was = bits(&s.download(&e).unwrap());
                first.replay(s, 3);
                assert!(first.holds_what_it_should(s));
                assert!(bits(&s.download(&e).unwrap()) == was, "written over");
                s.free(e).unwrap();
            } else {
                let unforeseen = matches!(ended, Err(TensorError::Trace(TraceError::Outlived(_))));
                assert!(unforeseen, "{ended:?}");
                let over = s.replay(first.id).unwrap_err().to_string();
                assert!(over.contains("still held"), "{over}");
                s.free(e).unwrap();
                first.replay(s, 2);
                assert!(first.holds_what_it_should(s));
            }
            if let Ok(id) = ended {
                s.release_trace(id).unwrap();
            }
        }
        s.free(x).unwrap();
        s.free(w).unwrap();
        release_all(s, vec![first], before);
    });
}

/// What a refused capture's caller still holds in other traces' scratch keeps its values: the next capture
/// takes none of that scratch, and the traces' release gives none of it back until it is freed.
#[test]
fn what_a_refused_capture_left_is_not_taken_while_it_is_held() {
    open(|s| {
        s.sync().unwrap();
        let before = free_total(s);
        s.set_capture_reuse(true);
        s.set_scratch_sharing(true);
        let (first, _) = capture(s, SHAPES[1], true);
        let [r, c] = SHAPES[0];
        let x = s.upload(&values(1, r * c), r, c).unwrap();
        let w = s
            .upload(&values(7, SMALL[0] * SMALL[1]), SMALL[0], SMALL[1])
            .unwrap();
        let ops = |s: &mut S<'_>| {
            let e = s.eltwise(op(kind_sfpu::EXP), &x, None).unwrap();
            (chains(s, &e, &w), e)
        };
        plan(s, |s| {
            let (y, e) = ops(s);
            s.free(e).unwrap();
            vec![y]
        });
        assert!(s.begin_trace_planned_as(7).unwrap());
        let (y, held) = ops(s);
        let ended = s.end_trace();
        let unforeseen = matches!(ended, Err(TensorError::Trace(TraceError::Outlived(_))));
        assert!(unforeseen, "{ended:?}");
        s.free(y).unwrap();
        let was = bits(&s.download(&held).unwrap());
        assert!(s.begin_trace_cached(7).unwrap(), "the plan is kept");
        let (y, e) = ops(s);
        let again = s.end_trace().unwrap();
        let (own, _) = s.trace_scratch_bytes(again).unwrap();
        assert!(own > 0, "nothing to take");
        let holds = |s: &mut S<'_>| bits(&s.download(&held).unwrap()) == was;
        assert!(holds(s), "the next capture wrote over it");
        s.free(y).unwrap();
        s.free(e).unwrap();
        s.release_trace(again).unwrap();
        first.release(s);
        let fills = fills(s);
        assert!(holds(s), "given back while it was held");
        s.free(held).unwrap();
        fills_hold(s, fills);
        s.free(x).unwrap();
        s.free(w).unwrap();
        s.sync().unwrap();
        assert_eq!(free_total(s), before, "every byte is back");
    });
}

/// An op refused for want of program room, its result placed in other traces' scratch already, leaves nothing
/// there: its caller never had that tensor to give back. The other trace replays at once, and every byte is back
/// at the end.
#[test]
fn an_op_refused_over_shared_scratch_leaves_nothing_there() {
    open(|s| {
        s.sync().unwrap();
        let before = free_total(s);
        s.set_capture_reuse(true);
        s.set_scratch_sharing(true);
        let [r, c] = SHAPES[0];
        let x = s.upload(&values(1, r * c), r, c).unwrap();
        let w = s
            .upload(&values(7, SMALL[0] * SMALL[1]), SMALL[0], SMALL[1])
            .unwrap();
        // The chains, and more programs than they have.
        let longer = |s: &mut S<'_>| {
            let mut t = chains(s, &x, &w);
            for kind in [
                kind_sfpu::SQRT,
                kind_sfpu::RSQRT,
                kind_sfpu::SIN,
                kind_sfpu::COS,
                kind_sfpu::TANH,
                kind_sfpu::SIGMOID,
                kind_sfpu::EXPM1,
                kind_sfpu::LOG1P,
                kind_sfpu::ERF,
                kind_sfpu::HARD_SIGMOID,
            ] {
                let next = s.eltwise(op(kind), &t, None);
                s.free(t).unwrap();
                t = next?;
            }
            Ok::<_, TensorError>(t)
        };
        plan(s, |s| vec![longer(s).unwrap()]);
        assert!(s.begin_trace_planned_as(7).unwrap());
        let y = longer(s).unwrap();
        let whole = s.end_trace().unwrap();
        s.free(y).unwrap();
        s.release_trace(whole).unwrap();

        // Program room for the chains alone.
        let (alone, _) = capture(s, SHAPES[1], true);
        let used = s.trace_footprint(alone.id).unwrap();
        let used = used.iter().flatten().map(|f| f.program_bytes).max();
        alone.release(s);
        s.limit_program_cache((used.unwrap() + 256).next_multiple_of(16))
            .unwrap();
        let (mut first, _) = capture(s, SHAPES[1], true);
        // Refused, not split into segments that fit.
        s.set_program_segments(false);
        assert!(s.begin_trace_cached(7).unwrap(), "the plan is kept");
        let refused = longer(s).unwrap_err().to_string();
        assert!(refused.contains("do not fit"), "{refused}");
        assert!(s.end_trace().is_err());
        s.set_program_segments(true);
        first.replay(s, 2);
        assert!(first.holds_what_it_should(s));
        s.free(x).unwrap();
        s.free(w).unwrap();
        release_all(s, vec![first], before);
    });
}

/// Two cards that send each other a tensor and give it back before their capture ends, the last exchange's:
/// the other card may still read it then, so it lies in no other trace's scratch. No capture is refused for
/// it, and the traces, replayed in turn, share the rest and leave what they left when run eagerly.
#[cfg(not(feature = "silicon"))]
#[test]
fn what_a_last_exchange_sends_is_kept_out_of_shared_scratch() {
    use tt_isa::eth::Ethernet;
    use tt_kernels::mesh::Begin;
    use tt_kernels::{link::Link, mesh::Mesh};
    type M<'a> = Mesh<Transport<'a>>;
    let open_two = |f: &mut dyn FnMut(&mut M<'_>)| {
        let run = fork_scope(|| {
            let mut sim = tt_ttsim::Simulator::open_path(tt_ttsim::x2_lib_path()).unwrap();
            let sessions = sim.transports().into_iter().map(|t| {
                let dev = tt_device::Device::open(t).unwrap();
                let (roles, tiles) = (tt_firmware_images::ROLES, TileChoice::Count(UNITS));
                let mut s = Session::open(dev, roles, tiles, |_, _| Ok(None)).unwrap();
                s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                    .unwrap();
                s
            });
            let sessions: Vec<_> = sessions.collect();
            let t = |x| Ethernet::FULL.tile(x).unwrap();
            // `bh_x2`'s two links.
            let links = [(2, 12), (15, 5)].map(|(a, b)| Link { a: t(a), b: t(b) });
            let sessions = sessions.try_into().ok().unwrap();
            f(&mut Mesh::new(sessions, links, tt_firmware_images::ETH_E1).unwrap());
        });
        run.unwrap_or_else(|e| panic!("{e}"));
    };
    // Each card's chain, and the other's to the sum of both.
    fn ops(m: &mut M<'_>, x: &[DramTensor], w: &[DramTensor]) -> Vec<DramTensor> {
        // Freed once the sum has its own slots, so that a trace leaves room for the next's.
        let made = [0, 1].map(|c| chains(m.card(c), &x[c], &w[c]));
        let sent = [0, 1].map(|c| {
            let sent = m.card(c).eltwise(op(kind_sfpu::ABS), &made[c], None);
            sent.unwrap()
        });
        let landed = m.exchange([&sent[0], &sent[1]]).unwrap();
        let each = made.into_iter().zip(sent.into_iter().zip(landed));
        let sums = each.enumerate().map(|(c, (made, (sent, landed)))| {
            let s = m.card(c);
            let y = s.eltwise(op(kind::ADD), &sent, Some(&landed)).unwrap();
            for t in [made, sent, landed] {
                s.free(t).unwrap();
            }
            y
        });
        sums.collect()
    }
    fn put(m: &mut M<'_>, seed: u64, [r, c]: [usize; 2]) -> Vec<DramTensor> {
        let on = |i: usize| m.card(i).upload(&values(seed + i as u64, r * c), r, c);
        [0, 1].map(on).map(Result::unwrap).into()
    }
    fn read(m: &mut M<'_>, y: &[DramTensor]) -> Vec<Vec<u32>> {
        let on = |(i, y): (usize, &DramTensor)| bits(&m.card(i).download(y).unwrap());
        y.iter().enumerate().map(on).collect()
    }
    fn free(m: &mut M<'_>, y: Vec<DramTensor>) {
        let each = y.into_iter().enumerate();
        each.for_each(|(i, y)| m.card(i).free(y).unwrap());
    }
    open_two(&mut |m| {
        for c in 0..2 {
            m.card(c).set_capture_reuse(true);
            m.card(c).set_scratch_sharing(true);
        }
        let mut traces = Vec::new();
        for shape in [SHAPES[1], SHAPES[0]] {
            let (x, w) = (put(m, 1, shape), put(m, 7, SMALL));
            assert!(m.begin_trace_as(&[0, 1], Begin::Planning).unwrap());
            let y = ops(m, &x, &w);
            let pass = m.end_trace().unwrap();
            free(m, y);
            m.release(pass).unwrap();
            assert!(m
                .begin_trace_as(&[0, 1], Begin::Planned(key(shape)))
                .unwrap());
            let y = ops(m, &x, &w);
            let t = m.end_trace().unwrap_or_else(|e| panic!("{e:?}"));
            traces.push((shape, x, w, y, t));
        }
        for c in 0..2 {
            let ids = traces.iter().map(|t| t.4.traces()[c]).collect::<Vec<_>>();
            let s = m.card(c);
            let of = ids.iter().map(|&id| s.trace_scratch_bytes(id).unwrap());
            let of: Vec<_> = of.collect();
            assert!(of[0].0 + of[1].0 > of[0].1, "card {c} shares: {of:?}");
        }
        for seed in [3, 5] {
            for (shape, x, w, y, t) in &traces {
                let fresh = put(m, seed, *shape);
                let y0 = ops(m, &fresh, w);
                let want = read(m, &y0);
                free(m, y0);
                for (c, (from, to)) in fresh.iter().zip(x).enumerate() {
                    m.card(c).copy_into(from, to).unwrap();
                }
                free(m, fresh);
                m.replay(t).unwrap();
                assert!(read(m, y) == want, "{shape:?}, seed {seed}");
            }
        }
    });
}

/// The control of the bit-for-bit claims.
#[test]
fn an_output_kept_in_shared_scratch_is_written_over() {
    open(|s| {
        probe_share_outputs(2);
        let (mut traces, _, refused) = captured(s, true, true);
        assert_eq!(refused, 0);
        assert!(!all_hold(s, &mut traces), "no output was written over");
    });
}
