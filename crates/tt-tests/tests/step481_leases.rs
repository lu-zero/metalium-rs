//! Step 481: GDDR is a tensor's while any handle of it lives, and free after (`tt_kernels::lease`).
//!
//! Nothing here calls `Session::free`: tensors are dropped. The claims:
//! - **The card's use counts.** What an op still queued reads is not another tensor's until it has run.
//! - **A view holds its tensor.** It reads the same after the tensor it was taken of is dropped.
//! - **A trace holds its tensors.** Dropped after the capture, its input and constants are read right at each
//!   replay, whatever was allocated since; released, it gives them back.
//! - **Everything comes back.** With every handle dropped, as many bytes are free as at the start.
//!
//! Each claim's tensors are written over by new ones of the same size, which take the lowest free slots: a slot
//! given back early is theirs. The control for that is `a_dropped_tensors_slots_are_taken_next`.

use tt_kernels::kind;
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Eltwise};
use tt_tests::backend::with_session;

const N: usize = 256;

fn all(value: f32) -> Vec<f32> {
    vec![value; N * N]
}

fn add<T: tt_device::Transport>(s: &mut Session<T>, a: &DramTensor, b: &DramTensor) -> DramTensor {
    let op = Eltwise {
        kind: kind::ADD,
        scalar: 0.0,
        scalar2: 0.0,
    };
    s.eltwise(op, a, Some(b)).unwrap()
}

/// Free bytes on all channels, nothing queued.
fn free<T: tt_device::Transport>(s: &mut Session<T>) -> u64 {
    s.sync().unwrap();
    s.dram_free_bytes_by_channel().unwrap().1
}

/// Tensors of sevens over whatever is free lowest.
fn write_over<T: tt_device::Transport>(s: &mut Session<T>) -> Vec<DramTensor> {
    (0..6).map(|_| s.upload(&all(7.0), N, N).unwrap()).collect()
}

#[test]
fn a_dropped_tensors_slots_are_taken_next() {
    with_session(TileChoice::Count(4), |s| {
        let before = free(s);
        let a = s.upload(&all(1.0), N, N).unwrap();
        let at = a.slot(0);
        assert!(free(s) < before);
        drop(a);
        assert_eq!(free(s), before);
        let b = s.upload(&all(2.0), N, N).unwrap();
        assert_eq!(b.slot(0), at, "the slots `a` had");
    });
}

#[test]
fn a_tensor_dropped_while_its_op_is_queued_is_read_first() {
    with_session(TileChoice::Count(4), |s| {
        let before = free(s);
        for round in 0..8 {
            let a = s.upload(&all(round as f32), N, N).unwrap();
            let b = s.upload(&all(1.0), N, N).unwrap();
            let y = add(s, &a, &b);
            drop((a, b));
            let over = write_over(s);
            let z = add(s, &y, &y);
            drop(y);
            drop(over);
            let want = all(2.0 * (round as f32 + 1.0));
            assert_eq!(s.download(&z).unwrap(), want, "round {round}");
        }
        assert_eq!(free(s), before);
    });
}

#[test]
fn a_view_holds_the_tensor_it_was_taken_of() {
    with_session(TileChoice::Count(4), |s| {
        let before = free(s);
        let rows: Vec<f32> = (0..N * N).map(|i| (i / N) as f32).collect();
        let t = s.upload(&rows, N, N).unwrap();
        let view = t.rows_view(64, 32).unwrap();
        let again = view.rows_view(0, 32).unwrap();
        s.free(t).unwrap();
        drop(view);
        let over = write_over(s);
        assert_eq!(s.download(&again).unwrap(), rows[64 * N..96 * N]);
        drop((again, over));
        assert_eq!(free(s), before);
    });
}

#[test]
fn a_trace_holds_what_it_reads_until_it_is_released() {
    with_session(TileChoice::Count(4), |s| {
        for reuse in [false, true] {
            s.set_capture_reuse(reuse);
            let before = free(s);
            let x = s.upload(&all(3.0), N, N).unwrap();
            let w = s.upload(&all(4.0), N, N).unwrap();
            s.begin_trace().unwrap();
            let h = add(s, &x, &w);
            let y = add(s, &h, &h);
            // One dropped in the capture, the rest after it.
            drop(h);
            let trace = s.end_trace().unwrap();
            drop((x, w));
            for round in 0..3 {
                let over = write_over(s);
                s.replay(trace).unwrap();
                assert_eq!(
                    s.download(&y).unwrap(),
                    all(14.0),
                    "reuse {reuse}, round {round}"
                );
                for t in &over {
                    assert_eq!(s.download(t).unwrap(), all(7.0), "written by the replay");
                }
            }
            s.release_trace(trace).unwrap();
            drop(y);
            assert_eq!(free(s), before, "reuse {reuse}");
        }
    });
}
