//! Equal lists of a session's traces stored once (`Session::end_trace`, `trace::lay_sections`): a packet's
//! section that a live trace has stored on the unit already is read from there, and the region it lies in
//! goes back with the last trace that reads it.
//!
//! The claims, on four units, for traces of a layer's forward pass over the same input and weights:
//! - **Less held:** the second of two equal passes stores less than the first did, on every unit.
//! - **Same bits**, in any order and queued behind one another, on new inputs, as an op-by-op pass.
//! - **A lender may go first.** With the first trace released and its room written over as far as it was given
//!   back, the second replays as before, and the tensors that took the room keep their values. So through a
//!   chain: a third shares with the second, which is then released.
//! - **Nothing is left behind:** every byte is free again when the last is released.
//!
//! Watched failing (the simulator only): with a released trace's regions given back whoever reads them,
//! the second's replay finds a tensor where a list was, which the mover refuses.

use tt_kernels::kind;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Eltwise};
use tt_kernels::trace::TraceId;
use tt_tests::harness::BUDGET;
use tt_ttsim::fork_scope;

#[cfg(not(feature = "silicon"))]
type Transport<'a> = tt_ttsim::LibTtsim<'a>;
#[cfg(feature = "silicon")]
type Transport<'a> = tt_kmd::Kmd;

fn with_tiles(count: usize, test: impl FnOnce(&mut Session<Transport<'_>>)) {
    fork_scope(|| {
        #[cfg(not(feature = "silicon"))]
        let mut simulator = tt_ttsim::Simulator::open().unwrap();
        #[cfg(not(feature = "silicon"))]
        let device = tt_device::Device::open(simulator.transport()).unwrap();
        #[cfg(not(feature = "silicon"))]
        let mut session = Session::open(
            device,
            tt_firmware_images::ROLES,
            TileChoice::Count(count),
            |_, _| Ok(None),
        )
        .unwrap();
        #[cfg(feature = "silicon")]
        let mut session = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::Count(count),
        )
        .unwrap();
        session
            .enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        // The simulator's blocks on the card too: what a card measures as fastest makes lists too short
        // to be shared.
        session.set_block_stream(tt_kernels::tensor::BlockStream::Auto);
        test(&mut session);
    })
    .unwrap();
}

fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect()
}

/// A layer's forward pass: matmul, add a row, relu, matmul.
fn forward<T: tt_device::Transport>(s: &mut Session<T>, w: &[DramTensor; 4]) -> DramTensor {
    let [x, w1, b1, w2] = w;
    let mm = |s: &mut Session<T>, a, b| {
        s.matmul_dram(
            a,
            false,
            b,
            false,
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            BUDGET,
        )
        .unwrap()
    };
    let ew = |s: &mut Session<T>, kind, a, b| {
        s.eltwise(
            Eltwise {
                scalar2: 0.0,
                kind,
                scalar: 0.0,
            },
            a,
            b,
        )
        .unwrap()
    };
    let h = mm(s, x, w1);
    let hb = ew(s, kind::ADD_ROW, &h, Some(b1));
    let r = ew(s, kind::RELU, &hb, None);
    let y = mm(s, &r, w2);
    for t in [h, hb, r] {
        s.free(t).unwrap();
    }
    y
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

type S<'a> = Session<Transport<'a>>;

const BATCH: usize = 64;
const INPUT: usize = 1024;

/// The passes a trace makes, one after another: lists of several slots a unit.
const PASSES: usize = 3;

/// A trace of [`PASSES`] times [`forward`] and the last one's output.
fn captured(s: &mut S<'_>, w: &[DramTensor; 4]) -> (TraceId, DramTensor) {
    s.begin_trace().unwrap();
    for _ in 1..PASSES {
        let y = forward(s, w);
        s.free(y).unwrap();
    }
    let y = forward(s, w);
    (s.end_trace().unwrap(), y)
}

/// The GDDR bytes of the trace's lists, a unit each.
fn held(s: &S<'_>, id: TraceId) -> Vec<u64> {
    let units = s.trace_footprint(id).unwrap();
    units.iter().flatten().map(|u| u.gddr_bytes).collect()
}

/// `traces` replayed on input `seed`, queued behind one another, then each output against the pass run op
/// by op.
fn hold(s: &mut S<'_>, w: &[DramTensor; 4], traces: &[&(TraceId, DramTensor)], seed: u64) {
    s.write(&w[0], &values(seed, BATCH * INPUT)).unwrap();
    let y = forward(s, w);
    let want = bits(&s.download(&y).unwrap());
    s.free(y).unwrap();
    for (id, _) in traces {
        s.replay(*id).unwrap();
    }
    for (k, (_, y)) in traces.iter().enumerate() {
        assert_eq!(
            bits(&s.download(y).unwrap()),
            want,
            "trace {k}, input {seed}"
        );
    }
}

/// Tensors of other values over the room that was given back, several times a trace's.
fn fills(s: &mut S<'_>) -> Vec<(DramTensor, Vec<f32>)> {
    (0..24)
        .map(|k| {
            let v = values(900 + k, 256 * 512);
            (s.upload(&v, 256, 512).unwrap(), v)
        })
        .collect()
}

fn fills_hold(s: &mut S<'_>, fills: Vec<(DramTensor, Vec<f32>)>) {
    for (t, v) in fills {
        assert_eq!(bits(&s.download(&t).unwrap()), bits(&v), "a tensor after");
        s.free(t).unwrap();
    }
}

#[test]
fn equal_lists_are_stored_once_and_outlive_the_trace_that_stored_them() {
    with_tiles(4, |s| {
        let (hidden, out) = (512, 64);
        let w = [
            s.upload(&values(1, BATCH * INPUT), BATCH, INPUT).unwrap(),
            s.upload(&values(2, INPUT * hidden), INPUT, hidden).unwrap(),
            s.upload(&values(3, hidden), 1, hidden).unwrap(),
            s.upload(&values(4, hidden * out), hidden, out).unwrap(),
        ];
        // What a first pass and a first capture decide and keep is decided before anything is counted.
        let warm = captured(s, &w);
        hold(s, &w, &[&warm], 5);
        s.release_trace(warm.0).unwrap();
        s.free(warm.1).unwrap();
        s.sync().unwrap();
        let before = s.dram_free_bytes();

        let a = captured(s, &w);
        let b = captured(s, &w);
        let (alone, beside) = (held(s, a.0), held(s, b.0));
        println!("LISTS alone {alone:?}, beside an equal trace {beside:?}");
        assert!(!alone.is_empty() && alone.len() == beside.len());
        assert!(alone.iter().zip(&beside).all(|(a, b)| b < a));
        hold(s, &w, &[&a, &b], 6);
        hold(s, &w, &[&b, &a, &b], 7);

        s.release_trace(a.0).unwrap();
        s.free(a.1).unwrap();
        let over = fills(s);
        hold(s, &w, &[&b], 8);
        fills_hold(s, over);

        let c = captured(s, &w);
        assert!(alone.iter().zip(&held(s, c.0)).all(|(a, c)| c < a));
        hold(s, &w, &[&c, &b], 9);
        s.release_trace(b.0).unwrap();
        s.free(b.1).unwrap();
        let over = fills(s);
        hold(s, &w, &[&c], 10);
        fills_hold(s, over);
        s.release_trace(c.0).unwrap();
        s.free(c.1).unwrap();
        s.sync().unwrap();
        assert_eq!(s.dram_free_bytes(), before, "GDDR left behind");
    });
}
