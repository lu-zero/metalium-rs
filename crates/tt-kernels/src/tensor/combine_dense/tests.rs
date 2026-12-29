//! The combine's blocks, programs and refusals.

use crate::tensor::alloc::DramAlloc;

/// [`combine_blocks`] deals every output tile once, a unit's run at most one tile longer
/// than another's, each block inside one tile row and one dense slot and at most `wmax`
/// wide.
#[test]
fn combine_blocks_deal_every_tile_once_evenly() {
    use super::*;
    for (grid, units, wmax) in [
        ([32, 64], 120, 11),
        ([1, 64], 120, 11),
        ([2, 33], 7, 5),
        ([3, 2], 1, 32),
        ([5, 100], 13, 3),
        ([1, 1], 4, 1),
    ] {
        let [ort, ct] = grid;
        let dealt = combine_blocks(grid, units, wmax);
        let mut seen = vec![0u32; ort * ct];
        let sizes: Vec<usize> = dealt
            .iter()
            .map(|unit| unit.iter().map(|b| b.w).sum())
            .collect();
        for b in dealt.iter().flatten() {
            assert!(
                b.w >= 1 && b.w <= wmax,
                "{grid:?}: {b:?} at most {wmax} wide"
            );
            assert!(b.ti < ort && b.j0 + b.w <= ct, "{grid:?}: {b:?} inside");
            assert_eq!(
                b.j0 / 32,
                (b.j0 + b.w - 1) / 32,
                "{grid:?}: {b:?} in one slot"
            );
            for j in b.j0..b.j0 + b.w {
                seen[b.ti * ct + j] += 1;
            }
        }
        assert!(seen.iter().all(|&n| n == 1), "{grid:?}: every tile once");
        let (lo, hi) = (sizes.iter().min().unwrap(), sizes.iter().max().unwrap());
        assert!(hi - lo <= 1, "{grid:?} over {units}: runs {lo}..={hi}");
        assert_eq!(dealt.len(), units.min(ort * ct), "{grid:?}: a run a unit");
    }
}

/// [`combine_dense_jobs`]' kernels fit: for 1 to 32 picks, the widest block's two halves
/// in the arena and its role programs within the runner's slot and loop rules, with each
/// negative control too; and every block's lists within a list, ragged or not.
#[test]
fn combine_dense_programs_and_lists_fit() {
    use super::*;
    for k in [1, 2, 3, 8, 16, 32] {
        let (w, plan) = combine_width(k).unwrap_or_else(|| panic!("{k} picks fit"));
        assert!(w >= 1);
        for probe in [
            CombineProbe::Off,
            CombineProbe::TileizeOff,
            CombineProbe::FaceOrderOff,
        ] {
            for h in 0..2 {
                let (code, loops) =
                    combine_roles(k, w, &plan.halves[h], &plan.sems, probe).unwrap();
                for (c, l) in code.iter().zip(&loops) {
                    assert!(
                        c.len() <= tt_isa::mailbox::PROGRAM_MAX as usize,
                        "{k} picks"
                    );
                    crate::code::check(l, c.len() as u32).unwrap();
                }
            }
        }
        let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
        let (rows, h) = (96, 33 * 32);
        // Laid dense: a tile row a table row, a slot every 32 tile columns.
        let dense = DramTensor::alloc(&mut alloc, rows * 32, 2 * 32).unwrap();
        let zero = DramTensor::alloc(&mut alloc, 1, 32).unwrap();
        for t in [1, 32, 37, 64] {
            let picks = DramTensor::alloc_elem(&mut alloc, t, k, Elem::I32).unwrap();
            let out = DramTensor::alloc(&mut alloc, t, h).unwrap();
            for units in [1, 8, 120] {
                let jobs =
                    combine_dense_jobs(&dense, rows, &picks, Some(&zero), &out, units).unwrap();
                for step in jobs.iter().flatten() {
                    if let Step::List { entries, .. } = step {
                        assert!(entries.len() + 16 < tt_isa::dm::LIST_MAX as usize);
                    }
                }
            }
        }
    }
}

/// What [`combine_dense_jobs`] refuses, by name, before any work: picks not I32, no pick or
/// more than a row of an index tile, an output not `[t, n]` F32 or a table not laid dense
/// for it, and a ragged tile row with no zeroed tile to read its padding rows from.
#[test]
fn combine_dense_refuses_what_it_cannot_combine() {
    use super::*;
    let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
    let (rows, t) = (64, 40);
    let dense = DramTensor::alloc(&mut alloc, rows * 32, 32).unwrap();
    let zero = DramTensor::alloc(&mut alloc, 1, 32).unwrap();
    let picks = DramTensor::alloc_elem(&mut alloc, t, 8, Elem::I32).unwrap();
    let out = DramTensor::alloc(&mut alloc, t, 64).unwrap();
    let shape = |r: Result<Vec<Job>>| match r {
        Err(TensorError::Shape(m)) => m,
        other => panic!("refused by shape, not {:?}", other.map(|j| j.len())),
    };
    assert!(combine_dense_jobs(&dense, rows, &picks, Some(&zero), &out, 4).is_ok());
    let f32_picks = DramTensor::alloc(&mut alloc, t, 8).unwrap();
    assert!(combine_dense_jobs(&dense, rows, &f32_picks, Some(&zero), &out, 4).is_err());
    let wide = DramTensor::alloc_elem(&mut alloc, t, 33, Elem::I32).unwrap();
    shape(combine_dense_jobs(
        &dense,
        rows,
        &wide,
        Some(&zero),
        &out,
        4,
    ));
    let short = DramTensor::alloc(&mut alloc, t - 1, 64).unwrap();
    shape(combine_dense_jobs(
        &dense,
        rows,
        &picks,
        Some(&zero),
        &short,
        4,
    ));
    let i32_out = DramTensor::alloc_elem(&mut alloc, t, 64, Elem::I32).unwrap();
    shape(combine_dense_jobs(
        &dense,
        rows,
        &picks,
        Some(&zero),
        &i32_out,
        4,
    ));
    // A table of 65 rows is not this one's dense copy, nor one of 33 slots' columns.
    shape(combine_dense_jobs(
        &dense,
        rows + 1,
        &picks,
        Some(&zero),
        &out,
        4,
    ));
    let wide_out = DramTensor::alloc(&mut alloc, t, 33 * 32).unwrap();
    shape(combine_dense_jobs(
        &dense,
        rows,
        &picks,
        Some(&zero),
        &wide_out,
        4,
    ));
    let m = shape(combine_dense_jobs(&dense, rows, &picks, None, &out, 4));
    assert!(m.contains("zeroed"), "{m}");
}
