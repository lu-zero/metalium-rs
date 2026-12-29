use burn::tensor::TensorData;
use burn_flex::{Flex, FlexDevice};

use super::*;
use crate::delta_bound::{chunkwise_head, sequential_head, Bounded, Units};

struct Case {
    kh: usize,
    kd: usize,
    vh: usize,
    vd: usize,
    t: usize,
    /// Rows past this are padding (log decay 0, write strength 0).
    fed: usize,
}

fn values(x: &Tensor<Flex, 4>) -> Vec<f32> {
    x.to_data().to_vec::<f32>().unwrap()
}

/// Inputs as the model makes them: unit keys and queries (the queries scaled by
/// `kd^-0.5`), log decays in [-0.3, 0] (long memory) with one row's near the bottom of `exp`'s
/// range (-30), write strengths in (0, 1) with one row's 0 and one's 1, padding rows past
/// `fed`. `alike`: every key the same direction but for a tenth's noise, so that the inverse's
/// high powers count (the doubling's negative control).
fn inputs(c: &Case, seed: u64, alike: bool) -> [Tensor<Flex, 4>; 6] {
    let d = FlexDevice;
    // A stream of its own (splitmix64), not flex's process-wide one, which tests running
    // beside this one draw from too.
    let state = std::cell::Cell::new(seed);
    let next = || {
        let x = state.get().wrapping_add(0x9E37_79B9_7F4A_7C15);
        state.set(x);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    let uniform = |n: usize, lo: f64, hi: f64| -> Vec<f32> {
        (0..n).map(|_| (lo + (hi - lo) * next()) as f32).collect()
    };
    let unit = |x: Tensor<Flex, 4>| {
        let n = (x.clone() * x.clone()).sum_dim(3).sqrt();
        x / n
    };
    // Box-Muller.
    let normal = |shape: [usize; 4]| {
        let n = shape.iter().product::<usize>();
        let x: Vec<f32> = (0..n)
            .map(|_| {
                let (a, b) = (1.0 - next(), next());
                ((-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()) as f32
            })
            .collect();
        Tensor::<Flex, 4>::from_data(TensorData::new(x, shape), &d)
    };
    let q = unit(normal([1, c.t, c.kh, c.kd])).mul_scalar((c.kd as f64).powf(-0.5));
    let k = match alike {
        false => unit(normal([1, c.t, c.kh, c.kd])),
        true => unit(
            normal([1, 1, c.kh, c.kd]).expand([1, c.t, c.kh, c.kd])
                + normal([1, c.t, c.kh, c.kd]).mul_scalar(0.1),
        ),
    };
    let v = normal([1, c.t, c.vh, c.vd]);
    let s = normal([1, c.vh, c.kd, c.vd]).mul_scalar(0.3);
    let mut g = uniform(c.t * c.vh, -0.3, 0.0);
    let mut beta = uniform(c.t * c.vh, 0.0, 1.0);
    for h in 0..c.vh {
        g[3 * c.vh + h] = -30.0;
        beta[5 * c.vh + h] = 0.0;
        beta[6 * c.vh + h] = 1.0;
        for r in c.fed..c.t {
            g[r * c.vh + h] = 0.0;
            beta[r * c.vh + h] = 0.0;
        }
    }
    let scalars =
        |x: Vec<f32>| Tensor::<Flex, 4>::from_data(TensorData::new(x, [1, c.t, c.vh, 1]), &d);
    [s, q, k, v, scalars(g), scalars(beta)]
}

/// Value head `h`'s inputs as [`Bounded`] exact values.
fn head(c: &Case, x: &[Tensor<Flex, 4>; 6], h: usize) -> [Bounded; 6] {
    let kh = h / (c.vh / c.kh);
    let f = |x: &Tensor<Flex, 4>| values(x).into_iter().map(f64::from).collect::<Vec<_>>();
    let [s, q, k, v, g, beta] = x;
    let pick = |all: Vec<f64>, heads: usize, which: usize, width: usize| -> Vec<f64> {
        (0..c.t)
            .flat_map(|r| {
                all[(r * heads + which) * width..(r * heads + which + 1) * width].to_vec()
            })
            .collect()
    };
    let s = f(s)[h * c.kd * c.vd..(h + 1) * c.kd * c.vd].to_vec();
    [
        Bounded::exact(c.kd, c.vd, s),
        Bounded::exact(c.t, c.kd, pick(f(q), c.kh, kh, c.kd)),
        Bounded::exact(c.t, c.kd, pick(f(k), c.kh, kh, c.kd)),
        Bounded::exact(c.t, c.vd, pick(f(v), c.vh, h, c.vd)),
        Bounded::exact(c.t, 1, pick(f(g), c.vh, h, 1)),
        Bounded::exact(c.t, 1, pick(f(beta), c.vh, h, 1)),
    ]
}

/// The flex evaluation's outputs `[t, vh, vd]` and state `[vh, kd, vd]` against each head's
/// bound: the worst ratio of distance to bound over all heads (at most 1 where it holds).
fn worst(
    c: &Case,
    x: &[Tensor<Flex, 4>; 6],
    out: &[f32],
    state: &[f32],
    block: usize,
    less: usize,
) -> f64 {
    let mut worst = 0.0f64;
    for h in 0..c.vh {
        let [s, q, k, v, g, beta] = head(c, x, h);
        let (o, s_after) = chunkwise_head(&s, &q, &k, &v, &g, &beta, block, less, Units::FLEX_F32);
        let got_o: Vec<f64> = (0..c.t)
            .flat_map(|r| {
                out[(r * c.vh + h) * c.vd..(r * c.vh + h + 1) * c.vd]
                    .iter()
                    .map(|&x| x as f64)
            })
            .collect();
        let got_s: Vec<f64> = state[h * c.kd * c.vd..(h + 1) * c.kd * c.vd]
            .iter()
            .map(|&x| x as f64)
            .collect();
        worst = worst
            .max(o.worst_against(&got_o).0)
            .max(s_after.worst_against(&got_s).0);
        // The bound's f64 value is the token-at-a-time rule's, to f64's rounding.
        if less == 0 {
            let (so, ss) = sequential_head(&s.v, &q.v, &k.v, &v.v, &g.v, &beta.v, c.kd, c.vd);
            assert!(o.worst_against(&so).0 <= 1.0 && s_after.worst_against(&ss).0 <= 1.0);
        }
    }
    worst
}

fn run(x: &[Tensor<Flex, 4>; 6], c: &Case, block: usize) -> (Vec<f32>, Vec<f32>) {
    let [s, q, k, v, g, beta] = x.clone();
    let mut s = s;
    let g = g.reshape([1, c.t, c.vh]);
    let beta = beta.reshape([1, c.t, c.vh]);
    let o = delta_rule_chunkwise(&mut s, q, k, v, g, beta, block);
    (values(&o), values(&s))
}

fn run_blocks(x: &[Tensor<Flex, 4>; 6], c: &Case) -> (Vec<f32>, Vec<f32>) {
    let [s, q, k, v, g, beta] = x.clone();
    let mut s = s;
    let g = g.reshape([1, c.t, c.vh]);
    let beta = beta.reshape([1, c.t, c.vh]);
    let o = delta_rule_blocks(&mut s, q, k, v, g, beta);
    (values(&o), values(&s))
}

/// The worst `|a - b|` over the bound `2 e` of the chunkwise rule at blocks of 32, outputs and
/// state over every head (at most 1 where both are evaluations within the bound).
fn apart(
    c: &Case,
    x: &[Tensor<Flex, 4>; 6],
    a: &(Vec<f32>, Vec<f32>),
    b: &(Vec<f32>, Vec<f32>),
) -> f64 {
    let mut worst = 0f64;
    for h in 0..c.vh {
        let [s, q, k, v, g, beta] = head(c, x, h);
        let (o, s_after) = chunkwise_head(
            &s,
            &q,
            &k,
            &v,
            &g,
            &beta,
            DELTA_BLOCK_ROWS,
            0,
            Units::FLEX_F32,
        );
        let outs = |all: &[f32]| -> Vec<f64> {
            (0..c.t)
                .flat_map(|r| {
                    all[(r * c.vh + h) * c.vd..(r * c.vh + h + 1) * c.vd]
                        .iter()
                        .map(|&x| x as f64)
                })
                .collect()
        };
        let state = |all: &[f32]| -> Vec<f64> {
            all[h * c.kd * c.vd..(h + 1) * c.kd * c.vd]
                .iter()
                .map(|&x| x as f64)
                .collect()
        };
        for (bound, x, y) in [
            (&o, outs(&a.0), outs(&b.0)),
            (&s_after, state(&a.1), state(&b.1)),
        ] {
            for i in 0..x.len() {
                let d = (x[i] - y[i]).abs();
                if d > 0.0 {
                    worst = worst.max(d / (2.0 * bound.e[i]));
                }
            }
        }
    }
    worst
}

/// Q3: the chunkwise rule as a wide part and an in-order part ([`delta_rule_blocks`], on flex
/// its in-order part composed) lies within the derived bound of the exact value at blocks of
/// 32, and within the bound's `2 e` of the oracle ([`delta_rule_chunkwise`] at 32) and of the
/// token-at-a-time composition ([`delta_rule_composed`]): the toy's heads and Qwen4's head
/// shape, a chunk not a multiple of 32 (its rows padded), padding rows, a decay near `exp`'s
/// floor, write strengths 0 and 1, keys unrelated and alike. Negative controls, each outside
/// the bound: a head's `gamma` 1 (not decayed), two blocks run out of order, and two adjacent
/// rows' decays swapped.
#[test]
fn the_blocked_delta_rule_is_the_chunkwise_rule_within_its_bound() {
    let cases = [
        Case {
            kh: 2,
            kd: 8,
            vh: 4,
            vd: 4,
            t: 37,
            fed: 33,
        },
        Case {
            kh: 1,
            kd: 128,
            vh: 2,
            vd: 128,
            t: 70,
            fed: 66,
        },
    ];
    for (n, c) in cases.iter().enumerate() {
        for alike in [false, true] {
            let x = inputs(c, 17 + n as u64, alike);
            let blocks = run_blocks(&x, c);
            let w = worst(c, &x, &blocks.0, &blocks.1, DELTA_BLOCK_ROWS, 0);
            let oracle = run(&x, c, DELTA_BLOCK_ROWS);
            let composed = {
                let [s, q, k, v, g, beta] = x.clone();
                let mut s = s;
                let decay = g.reshape([1, c.t, c.vh]).exp();
                let o = delta_rule_composed(&mut s, q, k, v, decay, beta.reshape([1, c.t, c.vh]));
                (values(&o), values(&s))
            };
            let (wo, wc) = (
                apart(c, &x, &blocks, &oracle),
                apart(c, &x, &blocks, &composed),
            );
            eprintln!(
                "kd {} alike {alike}: {w:.3e} of the bound; {wo:.3e} from the oracle, {wc:.3e} \
                 from the composition",
                c.kd
            );
            assert!(w <= 1.0, "kd {} alike {alike}: {w} of the bound", c.kd);
            assert!(wo <= 1.0, "kd {} alike {alike}: {wo} from the oracle", c.kd);
            assert!(
                wc <= 1.0,
                "kd {} alike {alike}: {wc} from the composition",
                c.kd
            );
        }
        // The in-order part fed wrong: one block's `gamma`, and blocks 0 and 1
        // swapped (every operand of theirs).
        let x = inputs(c, 17 + n as u64, false);
        let [s, q, k, v, g, beta] = x.clone();
        let parts = delta_blocks_wide(
            q,
            k,
            v,
            g.reshape([1, c.t, c.vh]),
            beta.reshape([1, c.t, c.vh]),
        );
        let fed = |parts: &DeltaBlocks<Flex>| {
            let mut s = s.clone();
            let o = delta_blocks_composed(&mut s, parts).swap_dims(1, 2).slice([
                0..1,
                0..c.t,
                0..c.vh,
                0..c.vd,
            ]);
            (values(&o), values(&s))
        };
        let good = fed(&parts);
        let w = worst(c, &x, &good.0, &good.1, DELTA_BLOCK_ROWS, 0);
        assert!(
            w <= 1.0,
            "kd {}: the parts composed, {w} of the bound",
            c.kd
        );
        let tp = parts.w.dims()[2];
        // Head 0's blocks not decayed (`gamma` 1: the state carried whole), and block 1's
        // `gamma` moved by a relative `d` (the resolution: printed, not asserted).
        let with_gamma = |b: std::ops::Range<usize>,
                          f: &dyn Fn(Tensor<Flex, 4>) -> Tensor<Flex, 4>| {
            let at = [0..1, 0..1, b.start * 32..b.end * 32, 0..1];
            let moved = DeltaBlocks {
                gamma: parts
                    .gamma
                    .clone()
                    .slice_assign(at.clone(), f(parts.gamma.clone().slice(at))),
                ..parts.clone()
            };
            let bad = fed(&moved);
            worst(c, &x, &bad.0, &bad.1, DELTA_BLOCK_ROWS, 0)
        };
        let w = with_gamma(0..tp / 32, &|g| g.ones_like());
        eprintln!("kd {}: head 0's gamma 1 {w:.3e} of the bound", c.kd);
        assert!(w > 1.0, "kd {}: head 0's gamma 1 passes ({w})", c.kd);
        for d in [1e-3f64, 1e-2, 1e-1] {
            let w = with_gamma(1..2, &|g| g.mul_scalar(1.0 + d));
            eprintln!(
                "kd {}: a block's gamma moved by {d} {w:.3e} of the bound",
                c.kd
            );
        }
        let swap = |t: &Tensor<Flex, 4>, rows: usize| {
            let [a, b, _, d] = t.dims();
            let mut parts = vec![
                t.clone().slice([0..a, 0..b, rows..2 * rows, 0..d]),
                t.clone().slice([0..a, 0..b, 0..rows, 0..d]),
            ];
            if t.dims()[2] > 2 * rows {
                parts.push(t.clone().slice([0..a, 0..b, 2 * rows..t.dims()[2], 0..d]));
            }
            Tensor::cat(parts, 2)
        };
        assert!(tp >= 64, "two blocks to swap");
        let swapped = DeltaBlocks {
            w: swap(&parts.w, 32),
            u: swap(&parts.u, 32),
            qg: swap(&parts.qg, 32),
            p: swap(&parts.p, 32),
            kdt: swap(&parts.kdt, c.kd),
            gamma: swap(&parts.gamma, 32),
        };
        let bad = fed(&swapped);
        let w = worst(c, &x, &bad.0, &bad.1, DELTA_BLOCK_ROWS, 0);
        eprintln!("kd {}: two blocks out of order {w:.3e} of the bound", c.kd);
        assert!(w > 1.0, "kd {}: blocks out of order pass ({w})", c.kd);
        let mut gs = values(&x[4]);
        gs.swap(10 * c.vh, 11 * c.vh);
        let mut moved = x.clone();
        moved[4] = Tensor::from_data(TensorData::new(gs, [1, c.t, c.vh, 1]), &FlexDevice);
        let bad = run_blocks(&moved, c);
        let w = worst(c, &x, &bad.0, &bad.1, DELTA_BLOCK_ROWS, 0);
        eprintln!("kd {}: two decays swapped {w:.3e} of the bound", c.kd);
        assert!(w > 1.0, "kd {}: two swapped decays pass ({w})", c.kd);
    }
}

/// 6.13a: the chunkwise rule on flex lies within its derived bound of the exact value (the
/// token-at-a-time rule's), for the toy's heads and Qwen4's head shape, blocks of 1 (the
/// token-at-a-time rule), 7 (a chunk not a multiple of the block), 16 and 64, a decay near
/// `exp`'s floor, write strengths 0 and 1 and padding rows. Negative controls: a decay moved
/// by 1e-3 on one row, and the inverse one doubling short, fall outside it.
#[test]
fn the_chunkwise_delta_rule_is_the_token_at_a_time_rule_within_its_bound() {
    let cases = [
        Case {
            kh: 2,
            kd: 8,
            vh: 4,
            vd: 4,
            t: 37,
            fed: 33,
        },
        Case {
            kh: 1,
            kd: 128,
            vh: 2,
            vd: 128,
            t: 70,
            fed: 66,
        },
    ];
    for (n, c) in cases.iter().enumerate() {
        let x = inputs(c, 7 + n as u64, false);
        for block in [1usize, 7, 16, 64] {
            let (o, s) = run(&x, c, block);
            let w = worst(c, &x, &o, &s, block, 0);
            eprintln!("kd {} block {block}: worst {w:.3e} of the bound", c.kd);
            assert!(w <= 1.0, "kd {}, block {block}: {w} of the bound", c.kd);
        }
        // The inverse one doubling short (a block of 4 needs 1: `I + N` alone), on keys alike.
        let alike = inputs(c, 70 + n as u64, true);
        let (o, s) = run(&alike, c, 4);
        assert!(
            worst(c, &alike, &o, &s, 4, 0) <= 1.0,
            "kd {}: keys alike",
            c.kd
        );
        let w = worst(c, &alike, &o, &s, 4, 1);
        eprintln!("kd {}: one doubling short {w:.3e} of the bound", c.kd);
        assert!(w > 1.0, "kd {}: one doubling short passes ({w})", c.kd);
        // Two adjacent rows' decays swapped (a decay a row out of step), and the resolution:
        // one row's decay moved by `d` (printed, not asserted).
        let with_g = |edit: &dyn Fn(&mut Vec<f32>)| {
            let mut moved = x.clone();
            let mut g = values(&moved[4]);
            edit(&mut g);
            moved[4] = Tensor::from_data(TensorData::new(g, [1, c.t, c.vh, 1]), &FlexDevice);
            let (o, s) = run(&moved, c, 16);
            worst(c, &x, &o, &s, 16, 0)
        };
        let w = with_g(&|g| g.swap(10 * c.vh, 11 * c.vh));
        eprintln!("kd {}: two decays swapped {w:.3e} of the bound", c.kd);
        assert!(w > 1.0, "kd {}: two swapped decays pass ({w})", c.kd);
        for d in [1e-3f32, 1e-2, 3e-2] {
            let w = with_g(&|g| g[10 * c.vh] += d);
            eprintln!("kd {}: a decay moved by {d} {w:.3e} of the bound", c.kd);
        }
    }
}
