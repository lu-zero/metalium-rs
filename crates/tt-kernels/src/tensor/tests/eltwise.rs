//! Element-wise runs and broadcasts.

use tt_isa::dm::{record, TILE_SLOT};
use tt_isa::dram::Dram;

use super::expanded;
use crate::tensor::alloc::DramAlloc;
use crate::tensor::eltwise::{block_repeats, broadcast_of, sfpu_eltwise, Eltwise};
use crate::tensor::work::{runs, Step};
use crate::tensor::{DramTensor, Elem};
use crate::tile_op::distribute::{pipelined_runs, row_runs, set_col_once, Overlap};

/// [`row_runs`] cover every tile once, in order, each run inside one tile row and at most
/// `max` tiles, two a unit where pipelined; never spread over fewer units than the runs they
/// replace when those were one a unit; and give way where a row is shorter than a pipelined
/// run or the runs could not give every unit two.
/// What a column broadcast's runs move a tile, as `tile_op::distribute` counts them: `A`
/// and `B` in and the result out, `A` in and the result out with `B` held, and `B` once.
const COL_BROADCAST: [usize; 3] = [3, 2, 1];

#[test]
fn row_runs_keep_to_tile_rows() {
    let piped = |rt: usize, ct: usize, units: usize, max: usize| {
        pipelined_runs(rt * ct, 1, units, max, Overlap::Captured).unwrap()
    };
    for (rt, ct, units, max, pipelined) in [
        (64, 256, 120, 36, true),
        (512, 256, 120, 36, true),
        (64, 256, 120, 64, false),
        (3, 80, 5, 20, true),
        (1, 300, 1, 64, false),
        (1, 256, 120, 64, false),
        (7, 41, 3, 14, true),
    ] {
        let old = if pipelined {
            piped(rt, ct, units, max)
        } else {
            runs(rt * ct, units, max)
        };
        let r = row_runs(rt, ct, units, max, pipelined, &old, COL_BROADCAST)
            .unwrap_or_else(|| panic!("[{rt}, {ct}] on {units}: no row runs"));
        let mut next = 0;
        for run in &r {
            assert_eq!(run.start, next, "[{rt}, {ct}]: contiguous");
            assert!(!run.is_empty() && run.len() <= max, "[{rt}, {ct}]: {run:?}");
            assert_eq!(
                run.start / ct,
                (run.end - 1) / ct,
                "[{rt}, {ct}]: {run:?} in one row"
            );
            next = run.end;
        }
        assert_eq!(next, rt * ct);
        if pipelined {
            assert!(
                r.len() >= 2 * units,
                "[{rt}, {ct}]: {} runs on {units}",
                r.len()
            );
        }
        assert!(
            r.len() >= old.len().min(units),
            "[{rt}, {ct}]: {} runs where {} were",
            r.len(),
            old.len()
        );
    }
    // A chunk's RMSNorm division (`[64, 2048]` by `[64, 1]`): cut by rows at the fewest runs,
    // four units took 32 tiles each where 120 took one or two (the first rule; the 1.7B's
    // prefill at 1,000 tokens 8% slower). Costed, it keeps every unit.
    let r = row_runs(2, 64, 120, 64, false, &runs(128, 120, 64), COL_BROADCAST).unwrap();
    assert!(r.len() >= 120, "{} runs", r.len());
    assert_eq!(
        row_runs(
            512,
            8,
            120,
            36,
            true,
            &piped(512, 8, 120, 36),
            COL_BROADCAST
        ),
        None,
        "a row shorter than a pipelined run"
    );
    assert_eq!(
        row_runs(2, 256, 120, 36, true, &runs(512, 120, 12), COL_BROADCAST),
        None,
        "too few runs for every unit"
    );
}

/// A column broadcast (`B` `[rows, 1]`) whose rows hold a run each reads, a run, `A`'s tiles
/// inside one tile row and that row's one tile of `B`, once, into one slot; switched off
/// ([`set_col_once`]), `B`'s tile beside every tile of `A` as before.
#[test]
fn a_column_broadcast_reads_its_row_s_tile_once_a_run() {
    let op = Eltwise {
        kind: crate::sfpu::ops::kind_sfpu::DIV,
        scalar: 0.0,
        scalar2: 0.0,
    };
    let mut alloc = DramAlloc::new(&Dram::FULL);
    let (rows, cols) = (96, 32 * 80);
    let a = DramTensor::alloc_elem(&mut alloc, rows, cols, Elem::F32).unwrap();
    let b = DramTensor::alloc_elem(&mut alloc, rows, 1, Elem::F32).unwrap();
    let ct = a.grid()[1];
    let b_ref = b.tensor_ref().encode();
    let tile_of = |e: &[[u32; 8]]| {
        let mut out = Vec::new();
        expanded(e, &mut out);
        out.into_iter().map(|e| e.unwrap()).collect::<Vec<_>>()
    };
    for (units, overlap) in [
        (1, Overlap::Off),
        (5, Overlap::Captured),
        (4, Overlap::Fresh),
    ] {
        let work = sfpu_eltwise(&mut alloc, op, &a, Some(&b), None, units, overlap, None)
            .unwrap()
            .unwrap();
        for job in &work.jobs {
            let Step::List { entries, .. } = &job[0] else {
                panic!("a job begins with its gather")
            };
            let (first, count) = (entries[0][1] as usize, entries[0][2] as usize);
            assert_eq!(first / ct, (first + count - 1) / ct, "a run inside one row");
            assert_eq!(entries[3][2], 1, "one tile of B a run");
            let reads = tile_of(&entries[3..6]);
            assert_eq!(reads.len(), 1);
            let want = tile_of(&[
                [record::READ_RUN, (first / ct) as u32, 1, 0, 0, 1, 0, 0],
                b_ref[0],
                b_ref[1],
            ]);
            assert_eq!(
                (reads[0][1], reads[0][3]),
                (want[0][1], want[0][3]),
                "row {}'s tile",
                first / ct
            );
        }
        drop(work.out);
        alloc.reclaim();
    }
    let _held = super::SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
    let was = set_col_once(false);
    let work = sfpu_eltwise(
        &mut alloc,
        op,
        &a,
        Some(&b),
        None,
        5,
        Overlap::Captured,
        None,
    );
    set_col_once(was);
    let work = work.unwrap().unwrap();
    for job in &work.jobs {
        let Step::List { entries, .. } = &job[0] else {
            panic!("a job begins with its gather")
        };
        assert_eq!(
            entries[3][2], entries[0][2],
            "off: B's tile beside every tile of A"
        );
    }
    drop(work.out);
    alloc.reclaim();
}

/// A [`Broadcast::Block`] op reads, beside each of `A`'s tiles `(i, j)`, `B`'s tile
/// `(i % B's tile rows, j)`: what a gather expanding `B` to `A`'s shape would have put in the
/// slot, over runs that start anywhere in a repeat and span several (one unit, several units,
/// both overlaps), with nothing else of `B` read.
///
/// [`Broadcast::Block`]: crate::sfpu::ops::Broadcast::Block
#[test]
fn a_block_broadcast_reads_b_s_tile_rows_again_down_a() {
    use crate::sfpu::ops::Broadcast;
    let op = Eltwise {
        kind: crate::kind::ADD,
        scalar: 0.0,
        scalar2: 0.0,
    };
    let mut checked = 0;
    for (b_rows, repeats, cols) in [(32, 2, 32), (64, 4, 96), (64, 3, 40), (96, 2, 300)] {
        let mut alloc = DramAlloc::new(&Dram::FULL);
        let a = DramTensor::alloc_elem(&mut alloc, b_rows * repeats, cols, Elem::F32).unwrap();
        let b = DramTensor::alloc_elem(&mut alloc, b_rows, cols, Elem::F32).unwrap();
        assert_eq!(broadcast_of(op, &a, Some(&b)).unwrap().1, Broadcast::Block);
        assert_eq!(block_repeats(&a, &b), Some(repeats));
        let ([_, ct], [brt, _]) = (a.grid(), b.grid());
        // What `B`'s tile `t` is read from, by a one-tile plain run.
        let b_ref = b.tensor_ref().encode();
        let source = |t: usize| {
            let mut out = Vec::new();
            expanded(
                &[
                    [record::READ_RUN, t as u32, 1, 0, 0, ct as u32, 0, 0],
                    b_ref[0],
                    b_ref[1],
                ],
                &mut out,
            );
            let e = out[0].clone().unwrap();
            (e[1], e[3])
        };
        for (units, overlap) in [
            (1, Overlap::Off),
            (3, Overlap::Fresh),
            (5, Overlap::Captured),
        ] {
            let work = sfpu_eltwise(&mut alloc, op, &a, Some(&b), None, units, overlap, None)
                .unwrap()
                .unwrap();
            for job in &work.jobs {
                let Step::List { entries, .. } = &job[0] else {
                    panic!("a job begins with its gather")
                };
                // `A`'s run first, then `B`'s records.
                let (first, count) = (entries[0][1] as usize, entries[0][2] as usize);
                let b_at = entries[3][3];
                let mut reads = Vec::new();
                expanded(&entries[3..], &mut reads);
                let reads: Vec<[u32; 8]> = reads.into_iter().map(Result::unwrap).collect();
                assert_eq!(reads.len(), count, "a tile of B beside each tile of A");
                for (n, e) in reads.iter().enumerate() {
                    let t = first + n;
                    let (i, j) = (t / ct, t % ct);
                    assert_eq!(e[4], b_at + (n as u64 * TILE_SLOT) as u32, "slot {n}");
                    assert_eq!(
                        (e[1], e[3]),
                        source((i % brt) * ct + j),
                        "A's tile ({i}, {j}) reads B's ({}, {j})",
                        i % brt
                    );
                    checked += 1;
                }
            }
            drop(work.out);
            alloc.reclaim();
        }
    }
    assert!(checked > 100, "{checked}");
    // Not a block: a `B` whose rows are not whole tiles, or do not divide `A`'s.
    let mut alloc = DramAlloc::new(&Dram::FULL);
    let a = DramTensor::alloc_elem(&mut alloc, 128, 64, Elem::F32).unwrap();
    for rows in [16, 48, 96] {
        let b = DramTensor::alloc_elem(&mut alloc, rows, 64, Elem::F32).unwrap();
        assert!(broadcast_of(op, &a, Some(&b)).is_err(), "[{rows}, 64]");
    }
}
