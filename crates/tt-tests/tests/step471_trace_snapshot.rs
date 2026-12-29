//! A session's traces put back in another process (`Session::take_snapshot`, `Session::put_snapshot`,
//! `docs/guide/traced-execution.md`, "Trace snapshots"), under everything above the session.
//!
//! The claims, on four units, for two traces of a layer's forward pass that read a constant uploaded after
//! the weights:
//! - **The same values:** a session that uploaded the same weights and was given the snapshot replays both
//!   traces, in turn and on new inputs, bit for bit as the session that captured them, and as an op-by-op
//!   pass of its own. By the card's DMA and through the BAR alike.
//!   The second reads some of its lists from the first's region.
//! - **The same session:** a snapshot of it is the one it was given, byte for byte.
//! - **Of the values alone:** what lies around a weight's values in its tiles' slots, which no upload writes, may
//!   differ.
//! - **Refused whole:** where one tile more was uploaded first, where weights were uploaded in another order
//!   or hold other values, and where the snapshot is cut short, it is refused and the session goes on as it was.
//!
//! The control: with the constant's bytes alone altered in the snapshot, the replays differ, so what a
//! replay reads is what the snapshot brought. (Nothing else is altered: a changed stream would be run.)

use std::sync::atomic::{AtomicUsize, Ordering};

use tt_device::tlb::WindowKind;
use tt_kernels::codec::{Reader, Writer};
use tt_kernels::kind;
use tt_kernels::lease::Restored;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, Snapshot, TileChoice};
use tt_kernels::tensor::{DramTensor, Eltwise, Placement};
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

type S<'a> = Session<Transport<'a>>;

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

/// The constant's one value: its bytes are found in a snapshot by it.
const CONSTANT: f32 = 0.372_914;

/// The input and two weights.
fn weights(s: &mut S, order: [usize; 3]) -> [DramTensor; 3] {
    let shapes = [[64, 1024], [1024, 512], [512, 64]];
    let mut out = [None, None, None];
    for i in order {
        let [r, c] = shapes[i];
        out[i] = Some(s.upload(&values(11 + i as u64, r * c), r, c).unwrap());
    }
    out.map(Option::unwrap)
}

fn ew(s: &mut S, kind: u32, a: &DramTensor, b: Option<&DramTensor>) -> DramTensor {
    let op = Eltwise {
        scalar2: 0.0,
        kind,
        scalar: 0.0,
    };
    s.eltwise(op, a, b).unwrap()
}

/// `x w1`, the constant row added, relu, `w2`; `twice`: and the row added again.
fn forward(s: &mut S, w: &[DramTensor; 3], row: &DramTensor, twice: bool) -> DramTensor {
    let [x, w1, w2] = w;
    let mm = |s: &mut S, a, b| {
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
    let h = mm(s, x, w1);
    let mut hb = ew(s, kind::ADD_ROW, &h, Some(row));
    s.free(h).unwrap();
    if twice {
        let again = ew(s, kind::ADD_ROW, &hb, Some(row));
        s.free(std::mem::replace(&mut hb, again)).unwrap();
    }
    let r = ew(s, kind::RELU, &hb, None);
    let y = mm(s, &r, w2);
    [hb, r].into_iter().for_each(|t| s.free(t).unwrap());
    y
}

/// What another process may have left around the weights' values: a slot's header and its end, which no
/// upload writes, hold something else than where the snapshot was made.
fn leave_in_slots(s: &mut S, w: &[DramTensor; 3]) {
    let window = s.device().alloc_window(WindowKind::FourGib).unwrap();
    for t in w {
        for k in 0..t.placement.tiles() {
            let slot = t.slot(k);
            let mut bytes = vec![0; slot.len() as usize];
            s.device().dram_read(&window, slot, &mut bytes).unwrap();
            let datums = tt_isa::dm::TILE_DATA as usize..tt_isa::dm::TILE_DATA as usize + 4096;
            for (i, b) in bytes.iter_mut().enumerate() {
                if !datums.contains(&i) {
                    *b = 0xa5 ^ k as u8;
                }
            }
            s.device().dram_write(&window, slot, &bytes).unwrap();
        }
    }
}

/// The weights' places, as a snapshot's start has them.
fn places(w: &[DramTensor; 3]) -> [&Placement; 3] {
    w.each_ref().map(|t| &t.placement)
}

fn bits(s: &mut S, t: &DramTensor) -> Vec<u32> {
    s.download(t).unwrap().iter().map(|v| v.to_bits()).collect()
}

/// Each trace replayed in turn, on two inputs: every output's bits.
fn replayed(s: &mut S, x: &DramTensor, traces: &[(TraceId, DramTensor); 2]) -> Vec<Vec<u32>> {
    let mut out = Vec::new();
    for seed in [31, 32] {
        s.write(x, &values(seed, 64 * 1024)).unwrap();
        for (id, y) in traces {
            s.replay(*id).unwrap();
            out.push(bits(s, y));
        }
    }
    out
}

/// What the first process leaves for the others.
struct Left {
    start: Vec<u8>,
    snapshot: Snapshot,
    /// Each trace's number and its output's place.
    traces: Vec<u8>,
    outputs: Vec<Vec<u32>>,
}

/// A process that builds, and what it leaves, through a file (a child's memory is its own).
fn built() -> Left {
    static BUILT: AtomicUsize = AtomicUsize::new(0);
    let n = BUILT.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("tt-step471-{}-{n}", std::process::id()));
    with_tiles(4, |s| {
        let w = weights(s, [0, 1, 2]);
        let start = s.snapshot_state(&places(&w)).unwrap();
        let row = s.upload(&[CONSTANT; 512], 1, 512).unwrap();
        let traces = [false, true].map(|twice| {
            s.begin_trace().unwrap();
            let y = forward(s, &w, &row, twice);
            (s.end_trace().unwrap(), y)
        });
        let snapshot = s.take_snapshot(&start).unwrap();
        let mut named = Writer::default();
        for (id, y) in &traces {
            named.u64(id.raw());
            y.write_to(&mut named);
        }
        let mut out = Writer::default();
        for part in [&start, &snapshot.state, &snapshot.contents, &named.0] {
            out.bytes(part);
        }
        out.all(&replayed(s, &w[0], &traces), |w, o| w.words(o));
        std::fs::write(&path, out.0).unwrap();
    });
    let bytes = std::fs::read(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let mut r = Reader(&bytes);
    let mut next = || r.bytes().unwrap().to_vec();
    Left {
        start: next(),
        snapshot: Snapshot {
            state: next(),
            contents: next(),
        },
        traces: next(),
        outputs: r.all(|r| r.words()).unwrap(),
    }
}

/// The traces `left` names, their outputs held as `of` holds the rest of the snapshot.
fn named(of: &Restored, left: &Left) -> [(TraceId, DramTensor); 2] {
    let mut r = Reader(&left.traces);
    [0, 1].map(|_| {
        let id = TraceId::from_raw(r.u64().unwrap());
        (id, DramTensor::read_from(&mut r, of).unwrap())
    })
}

#[test]
fn traces_put_back_in_another_process_replay_as_where_they_were_captured() {
    let left = built();
    assert_ne!(left.outputs[0], left.outputs[1], "two traces");
    for dma in [true, false] {
        with_tiles(4, |s| {
            s.set_host_dma(dma);
            let w = weights(s, [0, 1, 2]);
            leave_in_slots(s, &w);
            let (state, contents) = (&left.snapshot.state, &left.snapshot.contents);
            let of = s
                .put_snapshot(&left.start, &places(&w), state, contents)
                .unwrap();
            let again = s.take_snapshot(&left.start).unwrap();
            assert!(again == left.snapshot, "the same session, DMA {dma}");
            let traces = named(&of, &left);
            let second = s.trace_footprint(traces[1].0).unwrap();
            let borrowed = second.iter().flatten().map(|u| u.borrowed_regions);
            assert!(borrowed.sum::<u32>() > 0, "it reads lists of the first");
            assert_eq!(replayed(s, &w[0], &traces), left.outputs, "DMA {dma}");
            // Its own ops find room and programs beside them, and give what the traces do.
            let row = s.upload(&[CONSTANT; 512], 1, 512).unwrap();
            for (twice, want) in [false, true].into_iter().zip(&left.outputs[2..]) {
                let y = forward(s, &w, &row, twice);
                assert_eq!(&bits(s, &y), want, "op by op");
                s.free(y).unwrap();
            }
            assert_eq!(replayed(s, &w[0], &traces), left.outputs, "after them");
            // Released, they give back all but what is held beside them.
            for (id, y) in traces {
                s.release_trace(id).unwrap();
                s.free(y).unwrap();
            }
            assert!(s.snapshot_state(&places(&w)).is_ok(), "no trace is left");
        });
    }
}

#[test]
fn a_replay_reads_the_contents_the_snapshot_brought() {
    let left = built();
    let mut contents = left.snapshot.contents.clone();
    let (old, new) = (CONSTANT.to_le_bytes(), (2.0 * CONSTANT).to_le_bytes());
    let mut altered = 0;
    for word in contents.chunks_exact_mut(4).filter(|w| **w == old) {
        word.copy_from_slice(&new);
        altered += 1;
    }
    assert!(altered >= 512, "{altered} words of the constant");
    with_tiles(4, |s| {
        let w = weights(s, [0, 1, 2]);
        let of = s
            .put_snapshot(&left.start, &places(&w), &left.snapshot.state, &contents)
            .unwrap();
        let traces = named(&of, &left);
        let got = replayed(s, &w[0], &traces);
        assert!(got.iter().zip(&left.outputs).all(|(a, b)| a != b));
    });
}

#[test]
fn a_snapshot_is_refused_where_the_card_is_not_as_it_was() {
    let left = built();
    let Snapshot { state, contents } = &left.snapshot;
    // One tile more, and the weights at each other's places.
    for (more, order) in [(true, [0, 1, 2]), (false, [0, 2, 1])] {
        with_tiles(4, |s| {
            if more {
                s.upload(&[0.0; 1024], 32, 32).unwrap();
            }
            let w = weights(s, order);
            let refused = s.put_snapshot(&left.start, &places(&w), state, contents);
            let why = refused.unwrap_err().to_string();
            assert!(why.contains("not what was there"), "{why}");
        });
    }
    // Other values in a weight, every tensor at its place.
    with_tiles(4, |s| {
        let w = weights(s, [0, 1, 2]);
        s.write(&w[1], &values(99, 1024 * 512)).unwrap();
        let refused = s.put_snapshot(&left.start, &places(&w), state, contents);
        let why = refused.unwrap_err().to_string();
        assert!(why.contains("not what was there"), "{why}");
    });
    with_tiles(4, |s| {
        let w = weights(s, [0, 1, 2]);
        let cut = |n: usize| (&state[..state.len() - n], &contents[..]);
        for (state, contents) in [cut(1), cut(state.len() / 2), (state, &contents[64..])] {
            let refused = s.put_snapshot(&left.start, &places(&w), state, contents);
            let why = refused.unwrap_err().to_string();
            assert!(why.contains("not whole"), "{why}");
        }
        // As it was: the whole one is still taken.
        assert_eq!(s.snapshot_state(&places(&w)).unwrap(), left.start);
        let of = s
            .put_snapshot(&left.start, &places(&w), state, contents)
            .unwrap();
        let traces = named(&of, &left);
        assert_eq!(replayed(s, &w[0], &traces), left.outputs);
    });
}
