//! Each row's top-`k` indices as one native op (`Session::top_k_ids`, `tt_kernels::sfpu::topk`,
//! `burn_tt::top_k_ids`; `docs/guide/mixture-of-experts.md`): a mixture-of-experts router's choice,
//! kept on the card for the routed products, and sampling's top-k.
//!
//! The claims, on eight units:
//! - **The host's choice** (`topk::host`: argmax's order, a stable descending sort's first `k`,
//!   ascending): over full-mantissa rows, ties at the `k`-th place, NaN beside infinity, two NaNs,
//!   signed zeros, subnormals and extremes, rows of equal values, ascending and descending rows;
//!   widths that are not whole tiles; `k` 1, 8 and 16; one row, rows across row groups, and rows
//!   across tile rows.
//! - **burn-flex's choice** where it has one: its descending sort's first `k`, sorted, wherever
//!   the `k`-th and `(k + 1)`-th values differ as numbers and no NaN is in the row. At a tie
//!   burn-flex's argsort (`sort_unstable_by`) defines no order, and its `total_cmp` puts `-0` below
//!   `+0` and a negative NaN below every number; this contract is argmax's (`torch.argmax`'s and
//!   `torch.topk`'s: `-0` equal to `+0`, every NaN above every number, the first of equals).
//! - **One op, natively:** the report charges the call's jobs to `topk/ids`, and nothing is
//!   downloaded or staged.
//!
//! - **Any width** (sampling's vocabularies): a row wider than one job's run is runs of tiles over
//!   units, each run's `k` best a partial, levels of folds while more partials remain than one choice
//!   takes, then the choice (`tensor::top_k_partials`, `top_k_fold`, `top_k_choose`). The simulator
//!   runs widths that make partials (1,100, 4,097 columns) and the narrowest that folds a level
//!   (65,601); silicon the vocabularies too (151,936, 248,320). Equal maxima at a run's boundary.
//!
//! - **With their values** (`burn_tt::top_k_pairs`, `Session::top_k_pairs`): the 16 best of a row
//!   best first and their places in that order, with no gather (`topk/pairs` alone is charged), and
//!   `burn_tt::top_k_of_pairs` over the two parts of a row split in two the whole row's pairs.
//!
//! - **As short lists for a sampler on the host** (`burn_tt::top_k_candidates`): each row's lists are
//!   bit for bit the host's (`sfpu::candidates::host`), over one tile row and two, and where they say
//!   they hold the `k` largest those are burn-flex's by value and place, ties of the last with them.
//!   Its control: a row whose largest are too many for one list says that it needs the row, and lists
//!   of another row differ.
//!
//! Negative control: the `k`-th best of a row lowered below the `(k + 1)`-th gives the other set.

use burn::tensor::{Int, Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use burn_tt::{TileChoice, TtBackend};
use tt_kernels::sfpu::topk;
use tt_tests::burn_device::{assert_native_model, with_device, Config};

fn row(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 40.0 - 20.0
        })
        .collect()
}

fn cases(n: usize) -> Vec<(&'static str, Vec<f32>)> {
    let mut out = vec![("random", row(n as u64, n))];
    let mut tie = row(7, n);
    for i in (0..n).step_by((n / 9).max(1)).take(9) {
        tie[i] = 25.0;
    }
    out.push(("nine equal maxima", tie));
    let mut nan = row(9, n);
    nan[n / 4] = f32::INFINITY;
    nan[n / 2] = -f32::NAN;
    nan[n - 1] = f32::NAN;
    nan[n / 3] = f32::NEG_INFINITY;
    out.push(("NaN beside infinity, two NaNs", nan));
    let mut zeros = vec![-1.0f32; n];
    zeros[n / 3] = -0.0;
    zeros[n / 2] = 0.0;
    zeros[n - 1] = -0.0;
    out.push(("signed zeros", zeros));
    out.push(("all equal", vec![-3.5; n]));
    let mut small = vec![-f32::MAX; n];
    small[n / 5] = f32::from_bits(1);
    small[n / 7] = f32::from_bits(0x8000_0001);
    small[n.saturating_sub(2)] = f32::MAX;
    small[0] = f32::MIN_POSITIVE;
    out.push(("subnormals and extremes", small));
    out.push(("ascending", (0..n).map(|i| i as f32).collect()));
    out.push(("descending", (0..n).map(|i| -(i as f32)).collect()));
    out
}

fn config() -> Config {
    Config {
        tiles: Some(TileChoice::Count(8)),
        ..Config::default()
    }
}

/// The ids of `rows` (each `n` long) on the card, row by row, and the report of the call.
fn on_card(
    d: &burn_tt::TtDevice,
    rows: &[Vec<f32>],
    k: usize,
) -> (Vec<Vec<usize>>, burn_tt::Report) {
    let n = rows[0].len();
    let flat: Vec<f32> = rows.concat();
    let x = Tensor::<TtBackend, 2>::from_data(TensorData::new(flat, [rows.len(), n]), d);
    let (ids, report) = burn_tt::with_report(|| {
        let ids: Tensor<TtBackend, 2, Int> = burn_tt::top_k_ids(&x, k).expect("a native top-k");
        ids.into_data().to_vec::<i32>().unwrap()
    });
    let ids = ids
        .chunks(k)
        .map(|r| r.iter().map(|&i| i as usize).collect())
        .collect();
    (ids, report)
}

/// burn-flex's choice of `row`'s `k`, sorted, or `None` where its `k`-th and `(k + 1)`-th values
/// are equal as numbers (where it defines none, or orders `-0` below `+0` by `total_cmp`), or where
/// the row holds a NaN (which `total_cmp` orders by sign).
fn flex(row: &[f32], k: usize) -> Option<Vec<usize>> {
    let n = row.len();
    let x = Tensor::<Flex, 2>::from_data(TensorData::new(row.to_vec(), [1, n]), &FlexDevice);
    let (values, ids) = x.sort_descending_with_indices(1);
    let values = values.into_data().to_vec::<f32>().unwrap();
    if k < n && values[k - 1] == values[k] || values.iter().any(|v| v.is_nan()) {
        return None;
    }
    let mut ids: Vec<usize> = ids.into_data().convert::<i64>().to_vec::<i64>().unwrap()[..k]
        .iter()
        .map(|&i| i as usize)
        .collect();
    ids.sort_unstable();
    Some(ids)
}

#[test]
fn each_row_s_top_k_is_the_host_s_and_burn_flex_s() {
    with_device(config(), |d| {
        for n in [1usize, 7, 32, 33, 100, 128, 1000] {
            for k in [1usize, 8, 16].into_iter().filter(|&k| k <= n) {
                for (what, v) in cases(n) {
                    let (got, report) = on_card(&d, std::slice::from_ref(&v), k);
                    assert_native_model(&report);
                    assert!(
                        report.op("topk/ids").map_or(0, |s| s.jobs) > 0,
                        "[1, {n}] {what}: the native op"
                    );
                    assert_eq!(
                        got[0],
                        topk::host(&v, k),
                        "[1, {n}] top-{k}, {what}: the host's"
                    );
                    if let Some(want) = flex(&v, k) {
                        assert_eq!(got[0], want, "[1, {n}] top-{k}, {what}: burn-flex's");
                    }
                }
            }
        }
    });
}

#[test]
fn rows_across_row_groups_and_tile_rows_are_each_their_own() {
    with_device(config(), |d| {
        for (rows, n, k) in [
            (3usize, 128usize, 8usize),
            (5, 100, 16),
            (33, 128, 8),
            (8, 64, 3),
        ] {
            let all: Vec<Vec<f32>> = (0..rows).map(|r| row(r as u64 * 17 + 3, n)).collect();
            let (got, report) = on_card(&d, &all, k);
            assert_native_model(&report);
            for (r, v) in all.iter().enumerate() {
                assert_eq!(got[r], topk::host(v, k), "[{rows}, {n}] top-{k}: row {r}");
            }
        }
    });
}

/// Widths past one job's run: partials, a level where there are too many, and the choice.
fn wide_widths() -> &'static [usize] {
    if cfg!(feature = "silicon") {
        &[1100, 4097, 65_601, 151_936, 248_320]
    } else {
        &[1100, 4097, 65_601]
    }
}

#[test]
fn a_wide_row_s_top_k_is_the_host_s() {
    with_device(config(), |d| {
        for &n in wide_widths() {
            for (k, rows) in [(1usize, 1usize), (8, 1), (16, 5)] {
                // Random rows, and rows whose `k` best all lie in one run: the last (ascending) and
                // the first (descending), so a partial short of `k` is seen.
                let mut all: Vec<Vec<f32>> =
                    (0..rows).map(|r| row(n as u64 + r as u64, n)).collect();
                all.push((0..n).map(|i| i as f32).collect());
                all.push((0..n).map(|i| -(i as f32)).collect());
                // Equal maxima at the boundaries a deal over eight units may draw, and the last.
                for &i in &[1023usize, 1024, 32 * 32 * 64 - 1, 32 * 32 * 64, n - 1] {
                    if i < n {
                        all[0][i] = 30.0;
                    }
                }
                let (got, report) = on_card(&d, &all, k);
                assert_native_model(&report);
                // The partials' op and the choice's at least: one op is a row within one run.
                assert!(
                    report.op("topk/ids").map_or(0, |s| s.jobs) > 1,
                    "[{}, {n}]: partials, then the choice",
                    all.len()
                );
                for (r, v) in all.iter().enumerate() {
                    let what = format!("[{}, {n}] top-{k}: row {r}", all.len());
                    assert_eq!(got[r], topk::host(v, k), "{what}");
                }
            }
        }
    });
}

/// The ids' tensor, whose padding is undefined (`tensor::TopKIds`), chained into a gather of the
/// chosen values and a reduction over a ragged shape (each row's largest chosen value: exact, so
/// held bit for bit): the padding reaches neither.
#[test]
fn the_ids_chain_into_a_gather_and_a_reduction() {
    with_device(config(), |d| {
        let (rows, n, k) = (5usize, 100usize, 13usize);
        let all: Vec<Vec<f32>> = (0..rows).map(|r| row(r as u64 * 5 + 1, n)).collect();
        let x = Tensor::<TtBackend, 2>::from_data(TensorData::new(all.concat(), [rows, n]), &d);
        let ((values, largest), report) = burn_tt::with_report(|| {
            let ids = burn_tt::top_k_ids(&x, k).expect("a native top-k");
            let values = x.clone().gather(1, ids);
            (
                values.clone().into_data().to_vec::<f32>().unwrap(),
                values.max_dim(1).into_data().to_vec::<f32>().unwrap(),
            )
        });
        assert_native_model(&report);
        for (r, v) in all.iter().enumerate() {
            let want: Vec<u32> = topk::host(v, k).iter().map(|&c| v[c].to_bits()).collect();
            let got: Vec<u32> = values[r * k..(r + 1) * k]
                .iter()
                .map(|x| x.to_bits())
                .collect();
            assert_eq!(got, want, "row {r}: the chosen values");
            let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert_eq!(largest[r].to_bits(), max.to_bits(), "row {r}: the largest");
        }
    });
}

/// `row`'s 16 best by the host's rule, best first, as the card writes them: values (`-0` as `+0`,
/// a NaN the positive quiet one) then places.
fn host_pairs(row: &[f32]) -> Vec<u32> {
    let mut order: Vec<usize> = Vec::new();
    for k in 1..=16 {
        let next = topk::host(row, k).into_iter().find(|i| !order.contains(i));
        order.push(next.expect("one more"));
    }
    let key = |x: f32| match x {
        x if x.is_nan() => 0x7fc0_0000,
        0.0 => 0,
        x => x.to_bits(),
    };
    let values = order.iter().map(|&i| key(row[i]));
    let places = order.iter().map(|&i| (i as f32).to_bits());
    values.chain(places).collect()
}

#[test]
fn a_row_s_best_come_with_their_values_whole_or_in_two_parts() {
    with_device(config(), |d| {
        let widths: &[usize] = match cfg!(feature = "silicon") {
            true => &[16, 100, 1000, 4097, 101_024],
            false => &[16, 100, 1000, 4097],
        };
        for &n in widths {
            let all: Vec<Vec<f32>> = cases(n).into_iter().map(|(_, v)| v).collect();
            let rows = all.len();
            let x = Tensor::<TtBackend, 2>::from_data(TensorData::new(all.concat(), [rows, n]), &d);
            let bits = |t: Tensor<TtBackend, 2>| -> Vec<u32> {
                let v = t.into_data().to_vec::<f32>().unwrap();
                v.into_iter().map(f32::to_bits).collect()
            };
            let (got, report) =
                burn_tt::with_report(|| bits(burn_tt::top_k_pairs(&x).expect("native pairs")));
            assert_native_model(&report);
            assert!(report.op("topk/pairs").map_or(0, |s| s.jobs) > 0);
            for (r, v) in all.iter().enumerate() {
                assert_eq!(got[32 * r..][..32], host_pairs(v), "[{rows}, {n}]: row {r}");
            }
            // The control: one of a row's best lowered below them all.
            let mut other = all[0].clone();
            other[f32::from_bits(got[16]) as usize] = f32::NEG_INFINITY;
            assert_ne!(got[..32], host_pairs(&other));
            // Two parts of whole tiles, the second's places counted from the row's start.
            let cut = (n / 2).next_multiple_of(32);
            if n < cut + 16 {
                continue;
            }
            let part = |from: usize, len: usize| {
                let y = burn_tt::top_k_pairs(&x.clone().narrow(1, from, len)).expect("a part's");
                // The places alone moved: an addition of zero flushes a subnormal value.
                let places = y.clone().narrow(1, 16, 16) + from as f32;
                Tensor::cat(vec![y.narrow(1, 0, 16), places], 1)
            };
            let both = Tensor::cat(vec![part(0, cut), part(cut, n - cut)], 1);
            let of = bits(burn_tt::top_k_of_pairs(&both).expect("pairs of pairs"));
            assert_eq!(of, got, "[{rows}, {n}] in two parts at {cut}");
        }
    });
}

#[test]
fn the_k_th_best_lowered_is_the_other_set() {
    with_device(config(), |d| {
        let (n, k) = (128, 8);
        let mut v = row(13, n);
        let first = topk::host(&v, k);
        // The k-th best: the worst of the chosen.
        let worst = *first
            .iter()
            .min_by(|&&a, &&b| v[a].total_cmp(&v[b]))
            .unwrap();
        v[worst] = -100.0;
        let second = topk::host(&v, k);
        assert_ne!(first, second);
        let (got, _) = on_card(&d, &[v], k);
        assert_eq!(got[0], second);
    });
}

/// Rows of `n` values, `most` of whose largest lie 512 columns apart, a run's own way apart where it
/// takes every sixty-fifth tile.
fn crowded(n: usize, most: usize) -> Vec<f32> {
    let mut row = row(17, n);
    for i in 0..most {
        row[(i * 65 * 32) % n] = 50.0 + i as f32;
    }
    row
}

#[test]
fn a_row_s_short_lists_hold_its_largest_or_say_they_may_not() {
    use tt_kernels::sfpu::candidates;
    with_device(config(), |d| {
        let widths: &[usize] = match cfg!(feature = "silicon") {
            true => &[20, 1000, 4096, 16_640, 101_024],
            false => &[20, 1000, 4096, 16_640],
        };
        let (mut held, mut short) = (0, 0);
        for &n in widths {
            let mut all: Vec<Vec<f32>> = cases(n).into_iter().map(|(_, v)| v).collect();
            all.push(crowded(n, 3));
            all.push(crowded(n, 8));
            // Into a second tile row.
            all.extend((all.len()..37).map(|r| row(r as u64, n)));
            let rows = all.len();
            let x = Tensor::<TtBackend, 2>::from_data(TensorData::new(all.concat(), [rows, n]), &d);
            let (got, report) = burn_tt::with_report(|| {
                let lists = burn_tt::top_k_candidates(&x).expect("native candidates");
                lists.into_data().to_vec::<f32>().unwrap()
            });
            assert_native_model(&report);
            assert!(report.op("topk/candidates").map_or(0, |s| s.jobs) > 0);
            let runs = candidates::runs(n.div_ceil(32), tt_kernels::tensor::TOP_K_RUN_MAX);
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            let lists: Vec<&[f32]> = got.chunks_exact(runs * candidates::WIDTH).collect();
            assert_eq!(lists.len(), rows);
            for (r, (v, lists)) in all.iter().zip(&lists).enumerate() {
                assert_eq!(
                    bits(lists),
                    bits(&candidates::host(v, runs)),
                    "[{rows}, {n}]: row {r}"
                );
                let parts = [(0, *lists)];
                assert_eq!(burn_tt::first_of_candidates(&parts), topk::host(v, 1)[0]);
                for k in [1, 16, 64].into_iter().filter(|&k| k <= n) {
                    let Some(kept) = burn_tt::largest_of_candidates(&parts, k) else {
                        short += 1;
                        continue;
                    };
                    held += 1;
                    let x = Tensor::<Flex, 2>::from_data(
                        TensorData::new(v.clone(), [1, n]),
                        &FlexDevice,
                    );
                    let edge = x.sort_descending(1).into_data().to_vec::<f32>().unwrap()[k - 1];
                    let of = v.iter().copied().enumerate().filter(|&(_, x)| x >= edge);
                    // Equal as numbers: a list's zero has no sign.
                    assert_eq!(
                        kept,
                        of.collect::<Vec<_>>(),
                        "[{rows}, {n}]: row {r}, top {k}"
                    );
                }
            }
            // The controls: eight of the largest in one lane's list, and another row's lists.
            if n == 16_640 {
                let crowd = cases(n).len() + 1;
                assert!(burn_tt::largest_of_candidates(&[(0, lists[crowd - 1])], 3).is_some());
                assert!(burn_tt::largest_of_candidates(&[(0, lists[crowd])], 8).is_none());
                assert_ne!(bits(lists[rows - 1]), bits(lists[rows - 2]));
            }
        }
        assert!(held > 100 && short > 0, "{held} rows held, {short} short");
    });
}
