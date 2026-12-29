//! A grouped RMSNorm with a scale a column as one op (`Session::rms_norm_grouped_as`,
//! `tt_kernels::tensor::row_statistic_apply_grouped`, `burn_tt::rms_norm_grouped`): each row's
//! columns in groups, each group divided by `sqrt(mean(g g) + eps)` of its own columns, the whole
//! row then multiplied by `gamma` (`[1, cols]`). Any model's grouped norm; Qwen4's hyper-connection
//! stream norms (four streams of 2,048 columns side by side) are the first user, where it replaces
//! a statistic, a product and a reciprocal a group, a concatenation and the scale's product.
//!
//! The claims:
//! - **Bit for bit the composition, group by group** (ADR 0005): each group's columns normed by the
//!   session's own ops run apart (`Session::rms` of the group, `kind_sfpu::DIV` by its column,
//!   `kind::MUL` by the group's columns of `gamma`), for 1, 17, 32, 40 and 64 rows (ragged last tile
//!   rows), groups of 32 to 2,048 columns, 2 to 4 groups, with and without `gamma`, F32 and BF16
//!   results (BF16 packed as FP32 on the simulator). Rows hold signed zeros, subnormals, NaN, both
//!   infinities, sums of squares that overflow and squares that underflow, and one group of one row
//!   is all zeros; `gamma` holds the same classes. Every run follows ops over NaN on the same units.
//! - **Within a derived bound of a host oracle** (f64), where every value is finite and normal, and
//!   by class elsewhere (a group whose squares overflow is zeros, a NaN stays in its group).
//! - **Padding:** a ragged producer (`ADD` of two `[17, 192]`) normed in groups of 64, then summed
//!   over rows and over columns: the result claims `Pad::Undefined`, and the sums are the
//!   composition's.
//! - **Negative controls:** every group's statistic taken from the first group
//!   (`RowStatProbe::FirstGroup`), the statistic of the first row group alone
//!   (`RowStatProbe::FirstRows`) and `gamma` left out (`RowStatProbe::SkipGamma`) each differ; and the
//!   grouped norm differs from the norm over the whole row.
//! - **Refused:** a group that is not whole tiles, one that does not divide the row, one wider than a
//!   statistic job, and a BF16 input.
//! - **On `burn_tt::Tt`:** `burn_tt::rms_norm_grouped` runs as one op (its count moves) and agrees with
//!   burn-flex's composition as a model writes it (the reciprocal of the statistic, then two
//!   products) within the derived bound of the two forms' difference; on burn-flex it is `None`.

use burn::tensor::{Tensor, TensorData, TensorPrimitive};
use burn_tt::{Tt, TtTensor};
use tt_kernels::kind;
use tt_kernels::session::{self as session, RowStatProbe, Session, TileChoice};
use tt_kernels::sfpu::kernel::Out;
use tt_kernels::sfpu::ops::kind_sfpu;
use tt_kernels::sfpu::reduce::{Axis, ReduceOp};
use tt_kernels::tensor::{self, DramTensor, Elem, Eltwise, Pad};
use tt_tests::burn_device::{with_device, Config};
use tt_ttsim::fork_scope;

#[cfg(not(feature = "silicon"))]
fn with_session(f: impl FnOnce(&mut Session<tt_ttsim::LibTtsim<'_>>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(
            dev,
            tt_firmware_images::ROLES,
            TileChoice::Count(8),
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
            TileChoice::Count(8),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

const EPS: f32 = 1e-6;

/// A row of `cols` values of one of eight patterns: ordinary values (0, 6, 7 at three scales),
/// an all-zero row of both signs (1), a NaN among ordinary values (2), both infinities (3),
/// subnormals and signed zeros (4), and values whose squares overflow (5).
fn row(pattern: usize, cols: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..cols)
        .map(|c| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = (s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0;
            match pattern % 8 {
                1 => {
                    if c % 2 == 0 {
                        0.0
                    } else {
                        -0.0
                    }
                }
                2 if c == cols / 3 => f32::from_bits(0x7fc1_2345),
                3 if c == 1 => f32::INFINITY,
                3 if c == cols - 1 => f32::NEG_INFINITY,
                4 => match c % 4 {
                    0 => f32::from_bits(0x0000_0042),
                    1 => -f32::from_bits(0x0070_0000),
                    2 => -0.0,
                    _ => u * 1e-3,
                },
                5 => u.signum() * 3.0e38,
                6 => u * 1.0e-30,
                7 => u * 4.0e3,
                _ => u * 2.0,
            }
        })
        .collect()
}

/// `[rows, cols]` of [`row`]s, row `r` of pattern `first + r`, and row 0's second group (from
/// `group` columns) all zeros: a zero group beside groups that are not.
fn matrix(rows: usize, cols: usize, group: usize, first: usize, seed: u64) -> Vec<f32> {
    let mut v: Vec<f32> = (0..rows)
        .flat_map(|r| row(first + r, cols, seed + r as u64))
        .collect();
    if cols >= 2 * group {
        v[group..2 * group].iter_mut().for_each(|x| *x = 0.0);
    }
    v
}

/// A scale of every class: ordinary values near one, signed zeros, a subnormal, both
/// infinities and a NaN.
fn gamma_values(cols: usize, seed: u64) -> Vec<f32> {
    let mut g = row(0, cols, seed);
    for (i, v) in g.iter_mut().enumerate() {
        *v = match i % 23 {
            3 => -0.0,
            5 => 0.0,
            7 => f32::from_bits(0x0000_0101),
            11 => f32::INFINITY,
            13 => f32::NAN,
            17 => f32::NEG_INFINITY,
            _ => 1.0 + *v * 0.25,
        };
    }
    g
}

fn op(kind: u32) -> Eltwise {
    Eltwise {
        kind,
        scalar: 0.0,
        scalar2: 0.0,
    }
}

/// Ops over `[32, cols]` of NaN on the units the next op runs on: their slots and `Dst` rows
/// hold NaN when it starts.
fn prime<T: tt_device::Transport>(s: &mut Session<T>, cols: usize) {
    let nan = s.upload(&vec![f32::NAN; 32 * cols], 32, cols).unwrap();
    let col = s.upload(&[f32::NAN; 32], 32, 1).unwrap();
    let a = s.eltwise(op(kind::ADD), &nan, Some(&nan)).unwrap();
    let b = s.eltwise(op(kind_sfpu::DIV), &nan, Some(&col)).unwrap();
    for t in [nan, col, a, b] {
        s.free(t).unwrap();
    }
}

/// Columns `[first, first + n)` of a row-major `[rows, cols]`.
fn columns(v: &[f32], cols: usize, first: usize, n: usize) -> Vec<f32> {
    v.chunks(cols)
        .flat_map(|r| r[first..first + n].iter().copied())
        .collect()
}

/// One group's columns normed by the session's ops run apart (`Session::rms`, `kind_sfpu::DIV`
/// by its column, `kind::MUL` by `gamma`, the last op making `out`): its bits, row-major.
fn group_composed<T: tt_device::Transport>(
    s: &mut Session<T>,
    x: &[f32],
    gamma: Option<&[f32]>,
    rows: usize,
    group: usize,
    out: Elem,
) -> Vec<u32> {
    let xg = s.upload(x, rows, group).unwrap();
    prime(s, group);
    let stat = s.rms(&xg, EPS).unwrap();
    let last = if gamma.is_some() { None } else { Some(out) };
    let q = s
        .eltwise3_as(op(kind_sfpu::DIV), &xg, Some(&stat), None, last)
        .unwrap();
    s.free(stat).unwrap();
    let y = match gamma {
        Some(g) => {
            let g = s.upload(g, 1, group).unwrap();
            let p = s
                .eltwise3_as(op(kind::MUL), &q, Some(&g), None, Some(out))
                .unwrap();
            s.free(q).unwrap();
            s.free(g).unwrap();
            p
        }
        None => q,
    };
    let b = bits(s, &y);
    for t in [xg, y] {
        s.free(t).unwrap();
    }
    b
}

/// Every group composed apart, laid back side by side: `[rows, cols]` bits.
fn composed<T: tt_device::Transport>(
    s: &mut Session<T>,
    x: &[f32],
    gamma: Option<&[f32]>,
    rows: usize,
    cols: usize,
    group: usize,
    out: Elem,
) -> Vec<u32> {
    let mut want = vec![0u32; rows * cols];
    for g in 0..cols / group {
        let xg = columns(x, cols, g * group, group);
        let gg = gamma.map(|v| v[g * group..(g + 1) * group].to_vec());
        let b = group_composed(s, &xg, gg.as_deref(), rows, group, out);
        for r in 0..rows {
            want[r * cols + g * group..r * cols + (g + 1) * group]
                .copy_from_slice(&b[r * group..(r + 1) * group]);
        }
    }
    want
}

/// A BF16 result packed as FP32 on the simulator (it refuses the BF16 pack), as BF16 on silicon.
fn bf16_out() -> Out {
    if cfg!(feature = "silicon") {
        Out::Bf16
    } else {
        Out::Bf16AsFp32
    }
}

/// A result's datums as 32-bit patterns: FP32 slots as they are; a BF16 result in BF16 slots
/// (silicon's `Out::Bf16`) by its own transfer, each pattern widened exactly (`<< 16`).
fn bits<T: tt_device::Transport>(s: &mut Session<T>, t: &DramTensor) -> Vec<u32> {
    match s.download_bits(t) {
        Ok(v) => v,
        Err(_) => {
            let packed = t.as_bf16().expect("a result in BF16 slots");
            let v = s.download_bf16(&packed).unwrap();
            v.into_iter().map(|h| u32::from(h) << 16).collect()
        }
    }
}

fn first_differing(got: &[u32], want: &[u32], cols: usize) -> Option<String> {
    let i = got.iter().zip(want).position(|(a, b)| a != b)?;
    let n = got.iter().zip(want).filter(|(a, b)| a != b).count();
    Some(format!(
        "{n} of {} differ; first ({}, {}): {:#010x} for {:#010x}",
        got.len(),
        i / cols,
        i % cols,
        got[i],
        want[i]
    ))
}

/// The grouped op on `x`: its result, and the ownership regions it took.
fn grouped<T: tt_device::Transport>(
    s: &mut Session<T>,
    x: &DramTensor,
    gamma: Option<&DramTensor>,
    group: usize,
    out: Elem,
) -> (DramTensor, u64) {
    let before = s.dataflow_stats().regions;
    let y = s.rms_norm_grouped_as(x, gamma, group, EPS, out).unwrap();
    (y, s.dataflow_stats().regions - before)
}

/// `[rows, cols]` in groups of `group`: the op against the composition, bit for bit.
fn check<T: tt_device::Transport>(
    s: &mut Session<T>,
    rows: usize,
    cols: usize,
    group: usize,
    scaled: bool,
    out: Elem,
) {
    let what = format!("[{rows}, {cols}] in groups of {group}, gamma {scaled}, {out:?}");
    let seed = (rows * 1000 + cols + group) as u64;
    let xv = matrix(rows, cols, group, rows % 8, seed);
    let gv = gamma_values(cols, seed);
    let x = s.upload(&xv, rows, cols).unwrap();
    let gamma = scaled.then(|| s.upload(&gv, 1, cols).unwrap());
    let bf16 = out == Elem::BF16;
    if bf16 {
        tensor::probe_bf16_result(bf16_out());
    }
    let before = s.dataflow_stats().regions;
    let want = composed(s, &xv, scaled.then_some(&gv[..]), rows, cols, group, out);
    // The composition's regions, its primes' ops left out (two ops a group, each a region a job
    // at most of one tile row of NaN).
    let apart = s.dataflow_stats().regions - before;
    prime(s, cols);
    let (y, regions) = grouped(s, &x, gamma.as_ref(), group, out);
    if bf16 {
        tensor::probe_bf16_result(Out::Bf16);
    }
    let got = bits(s, &y);
    if let Some(d) = first_differing(&got, &want, cols) {
        panic!("{what}: the grouped op against the composition: {d}");
    }
    // One op: a region a job, against the composition's three ops a group (and its primes).
    println!("{what}: {regions} regions as one op, {apart} composed with its primes");
    assert!(
        regions < apart,
        "{what}: {regions} regions as one op, {apart} composed"
    );
    // A tensor of whole tiles has no padding to claim.
    if rows % 32 != 0 || cols % 32 != 0 {
        assert_eq!(y.pad(), Pad::Undefined, "{what}: the claim");
    }
    for t in [Some(x), gamma, Some(y)].into_iter().flatten() {
        s.free(t).unwrap();
    }
}

#[test]
fn the_grouped_norm_is_the_composition_group_by_group_bit_for_bit() {
    with_session(|s| {
        for (rows, cols, group) in [
            (1usize, 128usize, 64usize),
            (17, 256, 64),
            (32, 512, 128),
            (40, 384, 128),
            (64, 128, 32),
        ] {
            for scaled in [true, false] {
                check(s, rows, cols, group, scaled, Elem::F32);
            }
        }
        check(s, 17, 256, 64, true, Elem::BF16);
        // Qwen4's stream norms' shape: four groups of 2,048 columns, a ragged second tile row.
        check(s, 33, 8192, 2048, true, Elem::F32);
    });
}

// ---- The host oracle ----

/// `u`, the unit roundoff of F32.
const U: f64 = 1.0 / (1u64 << 24) as f64;

/// `gamma_n = n u / (1 - n u)`: the relative error bound of `n` roundings in a product or a sum
/// of non-negative terms (Higham, *Accuracy and Stability of Numerical Algorithms*, 3.1).
fn gamma_n(n: usize) -> f64 {
    let nu = n as f64 * U;
    nu / (1.0 - nu)
}

/// The relative error of the device's grouped norm of a group of `n` columns, every value and
/// result finite and normal. Derived:
/// - the sum of `n` squares, non-negative terms in any order: `n` squares and `n - 1` additions,
///   at most `gamma_{2n}`; the mean's product by `1 / n` (a rounded constant and a product) and
///   the addition of `eps` add three roundings: `gamma_{2n + 3}` for `mean + eps`;
/// - the square root halves its argument's relative error, and is within one ulp of the
///   correctly rounded root (`sfpu::ops`, `kind_sfpu::SQRT`): its own error at most `3 u` (half an
///   ulp of rounding, one ulp beyond it, an ulp at most `2 u` of the value);
/// - the division, within one ulp of the correctly rounded quotient (`kind_sfpu::DIV`): `3 u`;
/// - the product by `gamma`, correctly rounded: `u`.
///
/// First-order terms summed, then enlarged by `(1 + 1e-3)` for their products (each term is far
/// below `1e-3` at these widths).
fn device_bound(n: usize) -> f64 {
    (0.5 * gamma_n(2 * n + 3) + 3.0 * U + 3.0 * U + U) * (1.0 + 1e-3)
}

/// The same for a composition on an IEEE CPU (burn-flex) that multiplies by the statistic's
/// reciprocal: the statistic as above with a correctly rounded root (`u`), then the reciprocal
/// (`u`) and two products (`2 u`).
fn host_composition_bound(n: usize) -> f64 {
    (0.5 * gamma_n(2 * n + 3) + U + U + 2.0 * U) * (1.0 + 1e-3)
}

/// The grouped norm in f64 of F32 values: each group's sum of squares exact to f64's precision,
/// `None` where the device's F32 sum would overflow (it is then `inf`, and the group zeros).
fn oracle(x: &[f32], gamma: &[f32], cols: usize, group: usize) -> Vec<Option<f64>> {
    let mut y = vec![None; x.len()];
    for (r, row) in x.chunks(cols).enumerate() {
        for g in 0..cols / group {
            let part = &row[g * group..(g + 1) * group];
            let sum: f64 = part.iter().map(|&v| (v as f64) * (v as f64)).sum();
            if !sum.is_finite() || sum > f32::MAX as f64 {
                continue;
            }
            let rms = (sum / group as f64 + EPS as f64).sqrt();
            for (c, &v) in part.iter().enumerate() {
                y[r * cols + g * group + c] = Some(v as f64 / rms * gamma[g * group + c] as f64);
            }
        }
    }
    y
}

/// Whether `v` and every input of its group are finite and normal (or zero): where the derived
/// bound holds as stated.
fn ordinary(v: f64) -> bool {
    v == 0.0 || (v.is_finite() && v.abs() >= f32::MIN_POSITIVE as f64 && v.abs() <= f32::MAX as f64)
}

#[test]
fn the_grouped_norm_is_within_its_derived_bound_of_the_host() {
    with_session(|s| {
        for (rows, cols, group) in [(17usize, 256usize, 64usize), (33, 8192, 2048)] {
            let xv = matrix(rows, cols, group, 0, 77);
            let gv = gamma_values(cols, 78);
            let x = s.upload(&xv, rows, cols).unwrap();
            let g = s.upload(&gv, 1, cols).unwrap();
            prime(s, cols);
            let (y, _) = grouped(s, &x, Some(&g), group, Elem::F32);
            let got: Vec<f32> = s
                .download_bits(&y)
                .unwrap()
                .into_iter()
                .map(f32::from_bits)
                .collect();
            let want = oracle(&xv, &gv, cols, group);
            let bound = device_bound(group);
            let (mut checked, mut zeros) = (0usize, 0usize);
            for (r, row) in xv.chunks(cols).enumerate() {
                for gi in 0..cols / group {
                    let span = r * cols + gi * group..r * cols + (gi + 1) * group;
                    let inputs_ordinary = row[gi * group..(gi + 1) * group]
                        .iter()
                        .all(|&v| ordinary(v as f64));
                    let has_nan = row[gi * group..(gi + 1) * group].iter().any(|v| v.is_nan());
                    for i in span {
                        let gamma_c = gv[i % cols];
                        match want[i] {
                            // The sum of squares overflows F32: the statistic is `inf`, every
                            // finite value of the group divided by it is a zero.
                            // A NaN in the group: every value of it is NaN.
                            _ if has_nan => {
                                assert!(
                                    got[i].is_nan(),
                                    "({r}, {}): NaN's group: {}",
                                    i % cols,
                                    got[i]
                                );
                            }
                            None => {
                                if row[i % cols].is_finite() && gamma_c.is_finite() {
                                    assert_eq!(
                                        got[i],
                                        0.0,
                                        "({r}, {}): an overflowing group",
                                        i % cols
                                    );
                                    zeros += 1;
                                }
                            }
                            Some(w)
                                if inputs_ordinary
                                    && ordinary(w)
                                    && gamma_c.is_finite()
                                    && ordinary(gamma_c as f64) =>
                            {
                                let err = (got[i] as f64 - w).abs();
                                assert!(
                                    err <= bound * w.abs(),
                                    "({r}, {}): {} for {w}: {err:e} over {:e}",
                                    i % cols,
                                    got[i],
                                    bound * w.abs()
                                );
                                checked += 1;
                            }
                            Some(_) => {}
                        }
                    }
                }
            }
            println!(
                "[{rows}, {cols}] in groups of {group}: {checked} values within {bound:e} relative, \
                 {zeros} zeros of overflowing groups"
            );
            assert!(
                checked > rows * cols / 4,
                "too few ordinary values checked: {checked}"
            );
            for t in [x, g, y] {
                s.free(t).unwrap();
            }
        }
    });
}

#[test]
fn a_ragged_grouped_norm_feeds_its_reductions_as_the_composition() {
    with_session(|s| {
        let (rows, cols, group) = (17usize, 192usize, 64usize);
        let a = s
            .upload(&matrix(rows, cols, group, 0, 3), rows, cols)
            .unwrap();
        let b = s
            .upload(&matrix(rows, cols, group, 7, 4), rows, cols)
            .unwrap();
        let gv = gamma_values(cols, 5);
        let g = s.upload(&gv, 1, cols).unwrap();
        prime(s, cols);
        let x = s.eltwise(op(kind::ADD), &a, Some(&b)).unwrap();
        assert_eq!(x.pad(), Pad::Undefined, "the producer's claim");
        let xv: Vec<f32> = s
            .download_bits(&x)
            .unwrap()
            .into_iter()
            .map(f32::from_bits)
            .collect();
        prime(s, cols);
        let (y, _) = grouped(s, &x, Some(&g), group, Elem::F32);
        assert_eq!(y.pad(), Pad::Undefined, "the grouped norm's claim");
        let want = composed(s, &xv, Some(&gv), rows, cols, group, Elem::F32);
        let w = s
            .upload(
                &want.iter().map(|&b| f32::from_bits(b)).collect::<Vec<_>>(),
                rows,
                cols,
            )
            .unwrap();
        let mut results = Vec::new();
        for t in [&y, &w] {
            let over_rows = s.sum_rows(t).unwrap();
            let over_cols = s.reduce(t, ReduceOp::Sum, Axis::Cols).unwrap();
            results.push([t, &over_rows, &over_cols].map(|t| s.download_bits(t).unwrap()));
            for t in [over_rows, over_cols] {
                s.free(t).unwrap();
            }
        }
        for (i, what) in ["norm", "sum over rows", "sum over columns"]
            .iter()
            .enumerate()
        {
            assert_eq!(results[0][i], results[1][i], "{what}");
        }
        for t in [a, b, g, x, y, w] {
            s.free(t).unwrap();
        }
    });
}

/// The gate sees each group's statistic, each row's and the scale: each probe gives other bits
/// than the composition, and the norm over the whole row others than the grouped one.
#[test]
fn a_wrong_group_statistic_or_a_missing_scale_differs() {
    with_session(|s| {
        for (rows, cols, group) in [(8usize, 256usize, 64usize), (40, 384, 128)] {
            let xv = matrix(rows, cols, group, 0, 9);
            let gv = gamma_values(cols, 10);
            let x = s.upload(&xv, rows, cols).unwrap();
            let g = s.upload(&gv, 1, cols).unwrap();
            let want = composed(s, &xv, Some(&gv), rows, cols, group, Elem::F32);
            for probe in [
                RowStatProbe::FirstGroup,
                RowStatProbe::FirstRows,
                RowStatProbe::SkipGamma,
            ] {
                prime(s, cols);
                session::probe_row_stat_apply(probe);
                let (y, _) = grouped(s, &x, Some(&g), group, Elem::F32);
                session::probe_row_stat_apply(RowStatProbe::Off);
                let got = s.download_bits(&y).unwrap();
                let differ = first_differing(&got, &want, cols);
                println!("{probe:?} [{rows}, {cols}] in groups of {group}: {differ:?}");
                assert!(differ.is_some(), "{probe:?} [{rows}, {cols}]: no bit moved");
                if probe == RowStatProbe::FirstGroup {
                    // The first group is still its own.
                    for r in 0..rows {
                        assert_eq!(
                            got[r * cols..r * cols + group],
                            want[r * cols..r * cols + group],
                            "{probe:?}: row {r}'s first group"
                        );
                    }
                }
                s.free(y).unwrap();
            }
            prime(s, cols);
            let whole = s.rms_norm_as(&x, Some(&g), EPS, Elem::F32).unwrap();
            let got = s.download_bits(&whole).unwrap();
            assert!(
                first_differing(&got, &want, cols).is_some(),
                "the whole row's norm is the grouped one"
            );
            for t in [x, g, whole] {
                s.free(t).unwrap();
            }
        }
    });
}

#[test]
fn groups_that_are_not_whole_tiles_dividing_the_row_are_refused() {
    with_session(|s| {
        let x = s.upload(&vec![1.0; 32 * 192], 32, 192).unwrap();
        for group in [48usize, 128, 0] {
            let e = s.rms_norm_grouped_as(&x, None, group, EPS, Elem::F32);
            println!("groups of {group}: {:?}", e.as_ref().err());
            assert!(e.is_err(), "groups of {group} of 192 columns");
        }
        // Wider than one statistic job.
        let wide = 32 * (tt_kernels::sfpu::norm::MAX_TILES + 1);
        let w = s.upload(&vec![1.0; 2 * wide], 1, 2 * wide).unwrap();
        assert!(s
            .rms_norm_grouped_as(&w, None, wide, EPS, Elem::F32)
            .is_err());
        // A BF16 input.
        let h = s.empty(32, 192, Elem::BF16).unwrap();
        assert!(s.rms_norm_grouped_as(&h, None, 64, EPS, Elem::F32).is_err());
        for t in [x, w, h] {
            s.free(t).unwrap();
        }
    });
}

// ---- On `burn_tt::Tt` ----

fn native<const D: usize>(t: Tensor<Tt, D>) -> TtTensor {
    match t.into_primitive() {
        TensorPrimitive::Float(t) => burn_tt::resolve_float_tensor(&t),
        TensorPrimitive::QFloat(_) => unreachable!(),
    }
}

fn tt_config() -> Config {
    Config {
        tiles: Some(burn_tt::TileChoice::Count(8)),
        ..Config::default()
    }
}

/// The norm as a model writes it with Burn's ops (Qwen4's `GroupedNorm::forward` from 32 rows):
/// each group a column slice, multiplied by the reciprocal of its statistic, the slices
/// concatenated and multiplied by `gamma`.
fn composed_burn<B: burn::tensor::backend::Backend>(
    x: Tensor<B, 3>,
    gamma: Tensor<B, 1>,
    group: usize,
) -> Tensor<B, 3> {
    let width = x.dims()[2];
    let parts = (0..width / group)
        .map(|g| {
            let part = x.clone().narrow(2, g * group, group);
            let mean_square = (part.clone() * part.clone()).mean_dim(2);
            part * mean_square.add_scalar(EPS as f64).sqrt().recip()
        })
        .collect();
    Tensor::cat(parts, 2) * gamma.unsqueeze::<3>()
}

#[test]
fn on_tt_the_grouped_norm_is_one_op_within_the_bound_of_burn_flex() {
    // Groups of 256, and Qwen4's streams: four of 2,048 columns, a row wider than one statistic
    // job takes (`sfpu::norm::fits`), each group within it (the native path once refused the row
    // for its width and composed the norm with copies: +9.5% prefill on four layers).
    on_tt(1, 40, 256, 4);
    on_tt(1, 33, 2048, 4);
}

fn on_tt(n: usize, t: usize, group: usize, streams: usize) {
    let cols = group * streams;
    // Ordinary values: the class checks are the session's above.
    let xv: Vec<f32> = (0..n * t * cols)
        .map(|i| ((i * 7919) % 1013) as f32 / 101.3 - 5.0)
        .collect();
    let gv: Vec<f32> = (0..cols).map(|i| 1.0 + (i % 17) as f32 / 16.0).collect();
    let flex = tt_ttsim::fork::outside_fork(|| {
        let d = burn_flex::FlexDevice;
        let x =
            Tensor::<burn_flex::Flex, 3>::from_data(TensorData::new(xv.clone(), [n, t, cols]), &d);
        let g = Tensor::<burn_flex::Flex, 1>::from_data(TensorData::new(gv.clone(), [cols]), &d);
        assert!(
            burn_tt::rms_norm_grouped(&x, &g, group, EPS as f64).is_none(),
            "burn-flex composes it"
        );
        composed_burn(x, g, group)
            .into_data()
            .to_vec::<f32>()
            .unwrap()
    });
    with_device(tt_config(), |d| {
        let x = Tensor::<Tt, 3>::from_data(TensorData::new(xv.clone(), [n, t, cols]), &d);
        let g = Tensor::<Tt, 1>::from_data(TensorData::new(gv.clone(), [cols]), &d);
        native(x.clone()).ensure_resident();
        native(g.clone()).ensure_resident();
        let before = burn_tt::rms_norm_grouped_count();
        let y = burn_tt::rms_norm_grouped(&x, &g, group, EPS as f64).expect("Tt runs it");
        let got = y.into_data().to_vec::<f32>().unwrap();
        assert_eq!(
            burn_tt::rms_norm_grouped_count() - before,
            1,
            "one native call"
        );
        // Each within its bound of the exact norm: their difference within the sum, relative to
        // the exact value (at most `|flex| / (1 - host bound)`).
        let (dev, host) = (device_bound(group), host_composition_bound(group));
        let mut worst = 0f64;
        for (i, (a, b)) in got.iter().zip(&flex).enumerate() {
            let limit = (dev + host) * (*b as f64).abs() / (1.0 - host);
            let err = (*a as f64 - *b as f64).abs();
            assert!(
                err <= limit,
                "{i}: {a} against burn-flex's {b}: {err:e} over {limit:e}"
            );
            if *b != 0.0 {
                worst = worst.max(err / (*b as f64).abs());
            }
        }
        println!(
            "worst relative difference {worst:e}, bound {:e}",
            dev + host
        );
    });
}

/// A shape the grouped norm refuses on the card is said once, with the reason, and left to the
/// caller to compose (a shape the public check takes but the session refuses is composed by burn-tt
/// and said the same way):
/// a model must not lose its time to the composition's copies without a word (the native path's
/// silent refusal of Qwen4's 8,192-column rows cost four layers 9.5% of prefill).
#[test]
fn on_tt_a_refused_grouped_norm_says_so() {
    let (t, cols, group) = (33, 192, 48);
    let xv: Vec<f32> = (0..t * cols).map(|i| (i % 29) as f32 / 7.0 - 2.0).collect();
    let gv: Vec<f32> = (0..cols).map(|i| 1.0 + (i % 5) as f32 / 4.0).collect();
    with_device(tt_config(), |d| {
        let x = Tensor::<Tt, 3>::from_data(TensorData::new(xv.clone(), [1, t, cols]), &d);
        let g = Tensor::<Tt, 1>::from_data(TensorData::new(gv.clone(), [cols]), &d);
        native(x.clone()).ensure_resident();
        native(g.clone()).ensure_resident();
        let before = burn_tt::rms_norm_grouped_count();
        for _ in 0..2 {
            assert!(
                burn_tt::rms_norm_grouped(&x, &g, group, EPS as f64).is_none(),
                "the caller composes groups of {group}"
            );
        }
        assert_eq!(
            burn_tt::rms_norm_grouped_count(),
            before,
            "no native call for groups of {group}"
        );
        let said: Vec<String> = burn_tt::rms_norm_grouped_refusals()
            .into_iter()
            .filter(|l| l.contains(&format!("[1, {t}, {cols}] in groups of {group}")))
            .collect();
        println!("{said:?}");
        assert_eq!(said.len(), 1, "said once for its shape, with its reason");
        assert!(said[0].contains("whole tiles"), "the reason: {}", said[0]);
    });
}

/// Rows that are some of a wider buffer's columns (a joined projection's queries and keys, beside
/// its values and gate) are normed where they lie: bit for bit the norm of the same columns in a
/// buffer of their own, and no copy of them made. Control: the columns beside them give another
/// result.
#[test]
fn on_tt_columns_of_a_wider_product_are_normed_where_they_lie() {
    let (t, group, groups, before, after) = (64usize, 64usize, 3usize, 32usize, 96usize);
    let (cols, wide) = (group * groups, before + group * groups + after);
    let value = |r: usize, c: usize| (((r * wide + c) * 7919) % 1013) as f32 / 101.3 - 5.0;
    let columns = |from: usize, n: usize| -> Vec<f32> {
        (0..t)
            .flat_map(|r| (from..from + n).map(move |c| value(r, c)))
            .collect()
    };
    let gv: Vec<f32> = (0..cols).map(|i| 1.0 + (i % 17) as f32 / 16.0).collect();
    with_device(tt_config(), |d| {
        let whole = Tensor::<Tt, 3>::from_data(TensorData::new(columns(0, wide), [1, t, wide]), &d);
        let own =
            Tensor::<Tt, 3>::from_data(TensorData::new(columns(before, cols), [1, t, cols]), &d);
        let g = Tensor::<Tt, 1>::from_data(TensorData::new(gv.clone(), [cols]), &d);
        native(whole.clone()).ensure_resident();
        native(own.clone()).ensure_resident();
        native(g.clone()).ensure_resident();
        let norm = |x: Tensor<Tt, 3>| -> Vec<u32> {
            let y = burn_tt::rms_norm_grouped(&x, &g, group, EPS as f64).expect("Tt runs it");
            let y = y.into_data().to_vec::<f32>().unwrap();
            y.into_iter().map(f32::to_bits).collect()
        };
        let want = norm(own);
        let heads = burn_tt::rms_norm_heads_count();
        let got = norm(whole.clone().narrow(2, before, cols));
        assert_eq!(burn_tt::rms_norm_heads_count() - heads, 1, "read in place");
        assert_eq!(got, want);
        assert_ne!(norm(whole.narrow(2, 0, cols)), want, "other columns");
    });
}
