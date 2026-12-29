//! The flash op's block part reads a block of keys and values once a job (`tt_kernels::attention::
//! attention_partials`, `docs/guide/attention.md`): the items that read one block go in
//! one job of up to `PARTIALS_MAX_ROUNDS` rounds, the first reading the block, the rest finding it in
//! its slots. Qwen4's 1,024-row chunk read each 256-key block 256 times a key/value head (screen
//! `1797872768`, read-bound).
//!
//! **Bit for bit one round a job** (`tt_kernels::attention::probe_partials_rounds(Some(1))`, every
//! item its own job, as before): chunks of whole tile rows and of a head's rows, F32 keys, a block
//! every row masks, and blocks the card chooses (a sliding window's index), against fewer jobs (the
//! rounds reached: jobs under the items). And bit for bit the composition (`set_attention_rows(false)`).
//!
//! **Negative control** (run by hand, 2026-12-21, on main `d3e16b1a`): with the block left out of
//! the grouping key (any `rounds` items in order a job, its later rounds computing on the first
//! round's block), both tests fail on their first case's bits ("rounds against one round a job").

use burn::tensor::{Bool, DType, Int, Tensor, TensorData};
use burn_tt::{TileChoice, TtBackend};
use tt_models::attention_sinks::{attention_sinks_flash, attention_sinks_window};
use tt_tests::burn_device::{assert_native_model, with_device, Config};

fn values(seed: u64, n: usize, extremes: bool) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            match i % 97 {
                5 => -0.0,
                11 => 0.0,
                23 => f32::from_bits(0x0000_1234),
                41 if extremes => 37.5,
                67 if extremes => -52.25,
                _ => ((x >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0,
            }
        })
        .collect()
}

fn resident<const D: usize>(
    d: &burn_tt::TtDevice,
    shape: [usize; D],
    data: Vec<f32>,
) -> Tensor<TtBackend, D> {
    let x = Tensor::<TtBackend, D>::from_data(TensorData::new(data, shape), d);
    let _ = (x.clone() * 1.0).sum().into_data();
    x
}

fn bits(t: Tensor<TtBackend, 4>) -> Vec<u32> {
    t.into_data()
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

struct Case {
    what: String,
    q: Tensor<TtBackend, 4>,
    k: Tensor<TtBackend, 4>,
    v: Tensor<TtBackend, 4>,
    mask: Tensor<TtBackend, 4, Bool>,
    bias: Tensor<TtBackend, 4>,
    sink: Tensor<TtBackend, 4>,
    scale: f64,
}

/// `heads` query heads over `kv` key/value heads of `dim`, `len` positions of which `lo..hi` are
/// attended, `t` query rows a head: row `r` sees `lo..hi - (t - 1 - r)`, a chunk's causal ends
/// (one row: a decode step).
#[allow(clippy::too_many_arguments)]
fn case(
    d: &burn_tt::TtDevice,
    heads: usize,
    kv: usize,
    dim: usize,
    len: usize,
    t: usize,
    [lo, hi]: [usize; 2],
    seed: u64,
    bf16: bool,
) -> Case {
    let q = resident(d, [1, heads, t, dim], values(seed, heads * t * dim, false));
    let seen = |p: usize| p >= lo && p < hi;
    let cache = |s: u64, extremes: bool| {
        let mut data = values(s, len * kv * dim, extremes);
        for (i, x) in data.iter_mut().enumerate() {
            if !seen(i / (kv * dim)) {
                *x = if i % 2 == 0 { 3.0e38 } else { -2.5e38 };
            }
        }
        let t = resident(d, [1, len, kv * dim], data)
            .reshape([1, len, kv, dim])
            .swap_dims(1, 2);
        if bf16 {
            t.cast(DType::BF16)
        } else {
            t
        }
    };
    let (k, v) = (cache(seed + 1, false), cache(seed + 2, true));
    let masked: Vec<bool> = (0..t * len)
        .map(|i| {
            let (r, p) = (i / len, i % len);
            !(seen(p) && p + (t - 1 - r) < hi)
        })
        .collect();
    let mask = Tensor::<TtBackend, 4, Bool>::from_data(TensorData::new(masked, [1, 1, t, len]), d);
    let bias = resident(
        d,
        [1, heads, t, len],
        values(seed + 3, heads * t * len, true),
    );
    let sinks: Vec<f32> = (0..heads * t)
        .map(|i| match (i / t) % 4 {
            1 => 120.0,
            3 if hi > lo => f32::NEG_INFINITY,
            _ => values(seed + 4 + i as u64, 1, false)[0],
        })
        .collect();
    let sink = resident(d, [1, heads, t, 1], sinks);
    Case {
        what: format!(
            "{heads} heads over {kv}, d {dim}, {len} positions, {t} rows, {lo}..{hi} seen, {} KV",
            if bf16 { "BF16" } else { "F32" }
        ),
        q,
        k,
        v,
        mask,
        bias,
        sink,
        scale: (dim as f64).powf(-0.5),
    }
}

/// The attention's bits and the op's jobs (`probe_partials_last`), `rounds` a job (`None`: the
/// op's own rule), composed where `one_op` is off; over the chosen `blocks` where given.
fn run(
    c: &Case,
    one_op: bool,
    rounds: Option<usize>,
    blocks: Option<&Tensor<TtBackend, 2, Int>>,
) -> (Vec<u32>, u64) {
    burn_tt::set_attention_rows(one_op);
    tt_kernels::attention::probe_partials_rounds(rounds);
    let call = || match blocks {
        None => attention_sinks_flash(
            c.q.clone(),
            c.k.clone(),
            c.v.clone(),
            c.mask.clone(),
            c.bias.clone(),
            c.sink.clone(),
            c.scale,
        ),
        Some(b) => attention_sinks_window(
            c.q.clone(),
            c.k.clone(),
            c.v.clone(),
            c.mask.clone(),
            c.bias.clone(),
            c.sink.clone(),
            c.scale,
            b.clone(),
        ),
    };
    let _ = bits(call());
    let (out, report) = burn_tt::with_report(call);
    // Read before the probes are cleared: the device's thread builds the op's jobs after the call.
    let out = bits(out);
    let jobs = tt_kernels::attention::probe_partials_last().1 as u64;
    burn_tt::set_attention_rows(true);
    tt_kernels::attention::probe_partials_rounds(None);
    assert_native_model(&report);
    let ran = report.op("attention/partials").map_or(0, |s| s.jobs);
    assert!(
        !one_op || ran > 0,
        "{}: the op did not run as one op: {:?}",
        c.what,
        burn_tt::attention_fallbacks_named()
    );
    (out, jobs)
}

/// Two units: a chunk's items leave each several rounds a job.
fn config() -> Config {
    Config {
        tiles: Some(TileChoice::Count(2)),
        ..Config::default()
    }
}

fn same_bits_fewer_jobs(c: &Case, blocks: Option<&Tensor<TtBackend, 2, Int>>) {
    let (one, one_jobs) = run(c, true, Some(1), blocks);
    let (many, jobs) = run(c, true, None, blocks);
    assert_eq!(many, one, "{}: rounds against one round a job", c.what);
    assert!(
        jobs < one_jobs,
        "{}: {jobs} jobs with rounds, {one_jobs} without: no rounds reached",
        c.what
    );
    let (composed, _) = run(c, false, None, blocks);
    assert_eq!(many, composed, "{}: against the composition", c.what);
}

#[test]
fn a_chunks_rows_read_each_key_block_once_a_job() {
    with_device(config(), |d| {
        // Whole tile rows a job: 8 query heads over 2, a 128-row chunk, 512 positions (blocks of
        // 256 or fewer), its last block masked for every row.
        let c = case(&d, 8, 2, 32, 512, 128, [0, 384], 11, false);
        same_bits_fewer_jobs(&c, None);
        // Face rows (rows not whole tiles), a query head's rows a job where a key/value head's do
        // not fit one list: 20 rows, eight heads over two, blocks of 64 (192 positions).
        let c = case(&d, 8, 2, 32, 192, 20, [16, 192], 13, false);
        same_bits_fewer_jobs(&c, None);
    })
}

#[test]
fn chosen_blocks_are_read_once_a_job() {
    with_device(config(), |d| {
        // Four blocks of 256 (1,024 positions), the window's two read through the index.
        let c0 = case(&d, 8, 2, 32, 1024, 64, [256, 768], 17, false);
        let b = tt_models::attention_sinks::flash_block(1024);
        let window = [1usize, 2];
        let blocks = Tensor::<TtBackend, 2, Int>::from_data(
            TensorData::new(window.iter().map(|&x| x as i32).collect::<Vec<_>>(), [1, 2]),
            &d,
        );
        let cols = |x: Tensor<TtBackend, 4>| {
            Tensor::cat(
                window
                    .iter()
                    .map(|&j| x.clone().narrow(3, j * b, b))
                    .collect(),
                3,
            )
        };
        let cb = |x: Tensor<TtBackend, 4, Bool>| {
            Tensor::cat(
                window
                    .iter()
                    .map(|&j| x.clone().narrow(3, j * b, b))
                    .collect(),
                3,
            )
        };
        let c = Case {
            what: format!("{} through an index of 2 blocks", c0.what),
            mask: cb(c0.mask.clone()),
            bias: cols(c0.bias.clone()),
            ..c0
        };
        same_bits_fewer_jobs(&c, Some(&blocks));
    })
}
