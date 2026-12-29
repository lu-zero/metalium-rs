//! Step 480: an op that runs out of GDDR gives back everything it had allocated.
//!
//! Most ops of a `Session` allocate more than once: operands with their padding repaired, rows packed, partial
//! results, a result's packed twin. A tensor holds its GDDR until it is dropped (`tt_kernels::lease`), so an op
//! that returns early gives back what it had made, whatever its code says.
//!
//! The method: GDDR is filled but for `room` slots a channel, from none up, and the op run at each until it
//! fits. Each `room` refuses a different allocation of the op, whichever comes after what still fits. The
//! claims, at every `room`:
//! - **Refused by name:** `TensorError::OutOfMemory`, nothing else.
//! - **Nothing kept:** with the filler freed, as many bytes are free as before.
//! - **The session goes on:** the first run that fits has the bits of the one run with GDDR empty.
//!
//! The controls: a product, a norm and a dirty product are refused with some of their tensors already made
//! (counted), and what the session itself keeps from an op that failed (a zero row) is still what it was after
//! everything around it was written over.

use tt_isa::dm::TILE_SLOT;
use tt_kernels::bfp::BfpFormat;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::route::{RouteShape, Unused};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::sfpu::reduce::{Axis, ReduceOp};
use tt_kernels::sfpu::sort::Spec;
use tt_kernels::tensor::{DramTensor, Elem, Eltwise, Pad, TensorError};
use tt_tests::harness::BUDGET;
use tt_ttsim::fork_scope;

const UNITS: usize = 4;

#[cfg(not(feature = "silicon"))]
fn with_session(test: impl FnOnce(&mut Session<tt_ttsim::LibTtsim<'_>>)) {
    fork_scope(|| {
        let mut simulator = tt_ttsim::Simulator::open().unwrap();
        let device = tt_device::Device::open(simulator.transport()).unwrap();
        let mut s = Session::open(
            device,
            tt_firmware_images::ROLES,
            TileChoice::Count(UNITS),
            |_, _| Ok(None),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        test(&mut s);
    })
    .unwrap();
}

#[cfg(feature = "silicon")]
fn with_session(test: impl FnOnce(&mut Session<tt_kmd::Kmd>)) {
    fork_scope(|| {
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::Count(UNITS),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        test(&mut s);
    })
    .unwrap();
}

/// Small integers by a hash: every sum below is exact in F32.
fn values(count: usize, seed: usize) -> Vec<f32> {
    (0..count)
        .map(|i| ((i.wrapping_mul(2_654_435_761) ^ seed.wrapping_mul(40_503)) >> 7 & 3) as f32)
        .collect()
}

/// Free bytes on the fullest channel and on all, with nothing queued.
fn free<T: tt_device::Transport>(s: &mut Session<T>) -> (u64, u64) {
    s.sync().unwrap();
    s.dram_free_bytes_by_channel().unwrap()
}

/// Tensors that take every channel but `room` slots of it, the largest free run first.
fn fill_but<T: tt_device::Transport>(s: &mut Session<T>, room: u64) -> Vec<DramTensor> {
    let (fullest, all) = free(s);
    let channels = all / fullest;
    let mut left = fullest / TILE_SLOT - room;
    let mut made = Vec::new();
    let mut run = left;
    while left > 0 {
        match s.empty(32 * (run * channels) as usize, 32, Elem::F32) {
            Ok(t) => {
                made.push(t);
                left -= run;
                run = left;
            }
            Err(TensorError::OutOfMemory { largest, .. }) => run = largest / TILE_SLOT,
            Err(e) => panic!("filling GDDR: {e}"),
        }
    }
    made
}

/// The results' elements, as they are stored, and the results freed.
fn bits_and_free<T: tt_device::Transport>(
    s: &mut Session<T>,
    made: Vec<DramTensor>,
) -> Vec<Vec<u32>> {
    let mut all = Vec::new();
    for t in made {
        all.push(match t.elem {
            Elem::Packed(_) => {
                let wide = s.bfp_to_f32(&t.as_bfp().expect("a BFP result")).unwrap();
                let bits = s.download_bits(&wide).unwrap();
                s.free(wide).unwrap();
                bits
            }
            _ => s.download_bits(&t).unwrap(),
        });
        s.free(t).unwrap();
    }
    all
}

/// `op` at every room from none until it fits: how many rooms refused it.
fn refused_at_each_room<T: tt_device::Transport>(
    s: &mut Session<T>,
    what: &str,
    op: impl Fn(&mut Session<T>) -> Result<Vec<DramTensor>, TensorError>,
) -> u64 {
    // The first run also makes what the session keeps for good.
    let y = op(s).unwrap_or_else(|e| panic!("{what}: {e}"));
    let want = bits_and_free(s, y);
    let before = free(s);
    for room in 0..256 {
        let filler = fill_but(s, room);
        let made = op(s);
        for f in filler {
            s.free(f).unwrap();
        }
        match made {
            Ok(y) => {
                assert!(
                    bits_and_free(s, y) == want,
                    "{what}, room {room}: other bits than with GDDR empty"
                );
                assert_eq!(free(s), before, "{what}, room {room}: it fit");
                return room;
            }
            Err(TensorError::OutOfMemory { .. }) => {
                assert_eq!(
                    free(s),
                    before,
                    "{what}, room {room}: refused, and kept some"
                );
            }
            Err(e) => panic!("{what}, room {room}: {e}"),
        }
    }
    panic!("{what}: 256 slots a channel did not fit it");
}

fn mm<T: tt_device::Transport>(
    s: &mut Session<T>,
    a: &DramTensor,
    b: &DramTensor,
) -> Result<DramTensor, TensorError> {
    s.matmul_dram(
        a,
        false,
        b,
        false,
        SrcRoute::Tf32FromFp32,
        Fidelity::HiFi4,
        BUDGET,
    )
}

/// Slots a channel that `tiles` tiles take.
fn slots<T: tt_device::Transport>(s: &mut Session<T>, tiles: usize) -> u64 {
    let (fullest, all) = free(s);
    (tiles as u64).div_ceil(all / fullest)
}

/// One row over a long `K`: `A` packed, and a twin of the one-row result.
#[test]
fn a_one_row_product_that_does_not_fit_keeps_nothing() {
    with_session(|s| {
        let k = 1024;
        let x = s.upload(&values(k, 1), 1, k).unwrap();
        let w = s.upload(&values(k * k, 2), k, k).unwrap();
        let refused = refused_at_each_room(s, "one row", |s| Ok(vec![mm(s, &x, &w)?]));
        let result = slots(s, k / 32);
        println!("one row: refused at {refused} rooms, its result {result} slots a channel");
        assert!(
            refused >= result + 2,
            "a packed `A` and a twin beside the result"
        );
    });
}

/// Views that claim nothing of their padding: each repaired in a copy (what the session owns whole
/// it repairs in place).
#[test]
fn a_product_of_dirty_views_that_does_not_fit_keeps_nothing() {
    with_session(|s| {
        let a = s.upload(&values(40 * 40, 3), 40, 40).unwrap();
        let b = s.upload(&values(40 * 40, 4), 40, 40).unwrap();
        let dirty = [&a, &b].map(|t| {
            t.set_pad(Pad::Undefined);
            t.rows_view(0, 40).unwrap()
        });
        let refused =
            refused_at_each_room(s, "dirty views", |s| Ok(vec![mm(s, &dirty[0], &dirty[1])?]));
        println!("dirty views: refused at {refused} rooms");
        assert!(refused >= 3, "two repaired copies beside the result");
    });
}

/// A decode row's norm: the row packed, and a twin of the result.
#[test]
fn a_norm_that_does_not_fit_keeps_nothing() {
    with_session(|s| {
        let k = 1024;
        let x = s.upload(&values(k, 5), 1, k).unwrap();
        let refused = refused_at_each_room(s, "norm", |s| Ok(vec![s.rms_norm(&x, None, 1e-5)?]));
        let result = slots(s, k / 32);
        println!("norm: refused at {refused} rooms, its result {result} slots a channel");
        assert!(
            refused >= result + 2,
            "a packed row and a twin beside the result"
        );
    });
}

/// Ops that allocate more than their result, each refused at every room it does not fit. Freeing by hand
/// at each exit, rows added and random normals kept 33,280 bytes a failure.
#[test]
fn ops_of_several_tensors_that_do_not_fit_keep_nothing() {
    with_session(|s| {
        let up = |s: &mut Session<_>, seed, r: usize, c: usize| {
            s.upload(&values(r * c, seed), r, c).unwrap()
        };
        let ids = |s: &mut Session<_>, v: &[u32], r, c| s.upload_bits(v, r, c, Elem::I32).unwrap();
        let ragged = up(s, 1, 40, 40);
        let rows = up(s, 2, 32, 1024);
        let row = up(s, 3, 1, 1024);
        let long = up(s, 4, 2, 32 * 300);
        let scale = s.upload(&vec![2.0; 32 * 1024], 32, 1024).unwrap();
        let three = ids(s, &[3, 7, 3], 1, 3);
        let new_rows = up(s, 5, 3, 40);
        let limits = ids(s, &[1024; 32], 32, 1);
        let taps = ids(s, &[0, 1, 2, 1, 2, 3], 2, 3);
        let dirty = ragged.rows_view(0, 32).unwrap();
        let tail = up(s, 6, 32, 40);
        let shape = RouteShape {
            tokens: 32,
            k: 2,
            experts: 4,
            unused: Unused::ZeroBlock,
        };
        let plan = s.route_plan(shape).unwrap();
        let picks: Vec<u32> = (0..32).flat_map(|t| [t % 4, (t + 1) % 4]).collect();
        let picks = ids(s, &picks, 32, 2);
        let add = Eltwise {
            kind: tt_kernels::kind::ADD,
            scalar: 0.0,
            scalar2: 0.0,
        };
        macro_rules! check {
            ($what:literal, |$s:ident| $op:expr) => {
                let refused = refused_at_each_room(s, $what, |$s| $op);
                println!("{}: refused at {refused} rooms", $what);
                assert!(refused > 0, "{}: never refused", $what);
            };
        }
        check!("a sum's twin", |s| Ok(vec![s.eltwise(
            add,
            &row,
            Some(&row)
        )?]));
        check!("rows added", |s| Ok(vec![s.rows_add(
            &ragged,
            &[3, 7, 3],
            &new_rows
        )?]));
        check!("rows added by index", |s| {
            Ok(vec![s.select_add_rows(&ragged, &three, &new_rows)?])
        });
        check!("a split sum", |s| {
            Ok(vec![s.reduce_in(
                &long,
                ReduceOp::Sum,
                Axis::Cols,
                None,
                true,
            )?])
        });
        check!("a split statistic", |s| Ok(vec![s.rms(&long, 1e-5)?]));
        check!("a clip", |s| Ok(vec![s.l2_clip(&rows, 1e-6, 1.0, 1.0)?]));
        check!("a stream's sum and norms", |s| {
            let then = Some((&scale, 1e-5, Elem::F32));
            let (y, n) = s.sum_norm_add([&rows, &rows], (&scale, 1e-5), &rows, then)?;
            Ok([Some(y), n].into_iter().flatten().collect())
        });
        check!("a top-k", |s| Ok(vec![s.top_k_ids(&rows, 4)?]));
        check!("a top-k's pairs", |s| Ok(
            vec![s.top_k_pairs(&rows, false)?]
        ));
        check!("a wide top-k", |s| {
            Ok(vec![s.wide_top_k_ids(&rows, &limits, 32, 9)?])
        });
        check!("an argmax", |s| Ok(vec![s.argmax_row(&rows)?]));
        check!("a softmax", |s| Ok(vec![s.softmax_short(&ragged, None)?]));
        check!("rows gathered", |s| {
            Ok(vec![s.gather_rows(&[&ragged], &[(0, 3), (0, 1)], 40)?])
        });
        check!("a convolution's taps", |s| {
            Ok(vec![s.select_taps(&ragged, &taps, true)?])
        });
        check!("taps of whole tiles", |s| {
            Ok(vec![s.select_taps(&tail, &taps, true)?])
        });
        check!("a stored BFP8 weight", |s| {
            dirty.set_pad(Pad::Undefined);
            Ok(vec![s.store_bfp(&dirty, BfpFormat::Bfp8)?])
        });
        check!("rows assigned", |s| {
            Ok(vec![s.assign_rows(
                &ragged,
                &new_rows,
                &[(4, 0), (39, 2)],
            )?])
        });
        check!("a sort", |s| {
            let spec = Spec {
                elem: Elem::F32,
                n: 32,
                descending: true,
                indices: true,
            };
            let sorted = s.sort_planes(&rows, spec)?;
            Ok([Some(sorted.keys), sorted.indices]
                .into_iter()
                .flatten()
                .collect())
        });
        check!("normals", |s| Ok(vec![s.random_normal(
            [64, 64],
            7,
            0.0,
            1.0
        )?]));
        check!("a route plan", |s| {
            let p = s.route_plan(shape)?;
            s.free_route_plan(p)?;
            Ok(vec![])
        });
        check!("a route table", |s| {
            let p = s.route_pages(&picks, &plan)?;
            Ok(vec![p.page_ids, p.page_rows, p.page_picks, p.slot_of])
        });
    });
}

/// The zero row an op makes for the session to keep, made by one that then did not fit: the next op reads it,
/// so it must not have been freed with the op's own tensors.
#[test]
fn what_the_session_keeps_outlives_the_op_that_failed() {
    with_session(|s| {
        // Whole tiles of a constant, three rows of them gathered: 29 rows of padding, from the zero row.
        let ones = s.upload(&vec![1.0; 32 * 1024], 32, 1024).unwrap();
        let gather = |s: &mut Session<_>| s.gather_rows(&[&ones], &[(0, 0), (0, 1), (0, 2)], 1024);
        let before = free(s);
        let mut refused_after_keeping = 0;
        for room in 0..64 {
            let filler = fill_but(s, room);
            let made = gather(s);
            for f in filler {
                s.free(f).unwrap();
            }
            // Whatever was wrongly given back is written over.
            let over = s.upload(&vec![7.0; 1024 * 1024], 1024, 1024).unwrap();
            match made {
                Ok(y) => {
                    let got = s.download_padded(&y).unwrap();
                    let (rows, padding) = got.split_at(3 * 1024);
                    assert!(rows.iter().all(|&x| x == 1.0), "the gathered rows");
                    assert!(padding.iter().all(|x| x.to_bits() == 0), "their padding");
                    assert!(
                        refused_after_keeping > 0,
                        "no refusal came after the zero row was made: this shows nothing"
                    );
                    return;
                }
                Err(TensorError::OutOfMemory { .. }) => {}
                Err(e) => panic!("room {room}: {e}"),
            }
            s.free(over).unwrap();
            let kept = before.1 - free(s).1;
            refused_after_keeping += u32::from(kept > 0);
        }
        panic!("64 slots a channel did not fit it");
    });
}
