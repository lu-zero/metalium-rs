//! `gather` in host work linear in its table and indices (`burn_tt::ops::gather_scatter::gather_flat`;
//! before it a sampled token on Inkling 2 Mini spent 95% of its 27 s staging
//! gathers on the host: the staged path builds `outputs x shape[dim]` addresses).
//!
//! The claims, against burn-flex bit for bit (values with signed zeros, infinities and NaNs, which
//! a row lookup moves as they are), indices from the host as a model's are, nothing downloaded:
//! - many indices a row along the last axis (past the column pick's 16), repeats and any order;
//! - along a leading or middle axis, where the outputs' other coordinates set their offsets;
//! - `I32` tables (`int_gather`), and a table of one row far wider than the indices;
//! - **an index outside the axis is refused** by the mover (`DOMAIN`), never another row's element:
//!   the negative control, an index one past the axis and one below zero.

use burn::tensor::{Int, Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use burn_tt::{tensor_traffic, TtBackend};
use tt_tests::burn_device::{with_device, Config};

fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|i| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            match i % 13 {
                0 => -0.0,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                3 => f32::NAN,
                4 => f32::MIN_POSITIVE / 4.0,
                _ => ((s >> 40) as f32 / (1u64 << 24) as f32) * 200.0 - 100.0,
            }
        })
        .collect()
}

fn indices(seed: u64, n: usize, extent: usize) -> Vec<i32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) % extent as u64) as i32
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// `gather(dim)` of a `shape` table by an `ishape` index tensor, on the card and on burn-flex.
fn check<const D: usize>(d: &burn_tt::TtDevice, shape: [usize; D], ishape: [usize; D], dim: usize) {
    let n: usize = shape.iter().product();
    let x = values(n as u64, n);
    let k: usize = ishape.iter().product();
    let idx = indices(k as u64 + dim as u64, k, shape[dim]);
    let tx = Tensor::<TtBackend, D>::from_data(TensorData::new(x.clone(), shape), d);
    let ti = Tensor::<TtBackend, D, Int>::from_data(TensorData::new(idx.clone(), ishape), d);
    let fx = Tensor::<Flex, D>::from_data(TensorData::new(x, shape), &FlexDevice);
    let fi = Tensor::<Flex, D, Int>::from_data(TensorData::new(idx, ishape), &FlexDevice);
    let before = tensor_traffic();
    let g = tx.gather(dim, ti);
    let moved = tensor_traffic() - before;
    assert_eq!(moved.downloads, 0, "{shape:?} by {ishape:?}: {moved:?}");
    let got = g.into_data().to_vec::<f32>().unwrap();
    let want = fx.gather(dim, fi).into_data().to_vec::<f32>().unwrap();
    assert_eq!(
        bits(&got),
        bits(&want),
        "{shape:?} gathered along {dim} by {ishape:?}"
    );
}

#[test]
fn many_indices_a_row_and_other_axes_are_flex_s_bits() {
    with_device(Config::default(), |d| {
        // The sampler's: one wide row, hundreds of picks.
        check(&d, [1, 3000], [1, 512], 1);
        // Several rows, more picks a row than the column pick takes.
        check(&d, [5, 700], [5, 40], 1);
        check(&d, [2, 3, 300], [2, 3, 33], 2);
        // A leading axis and a middle one: the other coordinates' offsets.
        check(&d, [40, 6], [100, 6], 0);
        check(&d, [3, 50, 20], [3, 37, 20], 1);
    });
}

#[test]
fn an_i32_table_is_flex_s() {
    with_device(Config::default(), |d| {
        let (n, k) = (5000usize, 200usize);
        let x: Vec<i32> = (0..n as i32)
            .map(|i| i.wrapping_mul(7919) - 12345)
            .collect();
        let idx = indices(9, k, n);
        let tx = Tensor::<TtBackend, 2, Int>::from_data(TensorData::new(x.clone(), [1, n]), &d);
        let ti = Tensor::<TtBackend, 2, Int>::from_data(TensorData::new(idx.clone(), [1, k]), &d);
        let got = tx
            .gather(1, ti)
            .into_data()
            .convert::<i32>()
            .to_vec::<i32>()
            .unwrap();
        let want: Vec<i32> = idx.iter().map(|&i| x[i as usize]).collect();
        assert_eq!(got, want);
    });
}

/// The negative control: an index outside the axis, which in a flat table would name another
/// row's element, is refused by name.
#[test]
fn an_index_outside_the_axis_is_refused_by_the_mover() {
    for bad in [300, -1] {
        with_device(Config::default(), |d| {
            let x = values(1, 4 * 300);
            let mut idx = indices(2, 4 * 40, 300);
            // Row 0's: past its end would be row 1's first element in the flat table.
            idx[17] = bad;
            let tx = Tensor::<TtBackend, 2>::from_data(TensorData::new(x, [4, 300]), &d);
            let ti = Tensor::<TtBackend, 2, Int>::from_data(TensorData::new(idx, [4, 40]), &d);
            let got = tx.gather(1, ti).try_into_data();
            let e = format!(
                "{:?}",
                got.expect_err("an index outside the axis was gathered")
            );
            assert!(
                e.contains("DOMAIN") || e.contains("outside"),
                "index {bad}: {e}"
            );
        });
    }
}
