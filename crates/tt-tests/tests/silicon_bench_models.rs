//! What a forward pass of each model of the ladder costs on a card, to set the order of the
//! performance work (`docs/plans/roadmap.md`, Track 2).
//!
//! Each benchmark loads a pretrained model, runs two warm-ups and nine timed forward passes, and
//! reports the median in milliseconds with its spread, timed from host dispatch through the final
//! readback (the convention of the other silicon benchmarks). One more pass runs under
//! `with_report`: its reported device operations (views included), the jobs it queued on the server
//! thread, and the server thread's busy time, with a table of that time by the Burn op that queued
//! each job (`burn_tt::server_report`). Outputs are validated outside the timing
//! (the same finite logits and the same top-1 as burn-flex).
//!
//! `smollm2_decode_without_the_embedding_lookup` feeds the model a precomputed embedding row. The
//! lookup cost 15 s a token when it was measured (`probe_embedding_cost`, 2026-10-12: `select`
//! staged the whole table for every element), and the point was to see what the other three
//! thousand operations of a decoded token cost. `smollm2_decode_with_the_embedding_lookup` is the
//! whole step from a token id, which the row select (`step171_select_rows`) made affordable.
//!
//! Silicon only, `#[ignore]`d (run with `cargo xtask bench --filter silicon_bench_models`), and
//! independent of each other, so two can run at once on two cards. Each runs on every tile of its
//! card ([`bench_config`]), as burn-tt opens a card by default; `TT_TILES` chooses fewer.

#![cfg(feature = "silicon")]

use std::time::Instant;

use burn::tensor::{DType, Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use burn_tt::TtBackend;
use tt_models::image_input::{load_chw, HALF_MEAN, HALF_STD, IMAGENET_MEAN, IMAGENET_STD};
use tt_models::llama::{Llama, Precision, SMOLLM2_135M, SMOLLM2_1_7B_INSTRUCT};
use tt_models::resnet::ResNet18;
use tt_models::vit::{VitTiny, FULL_DEPTH};
use tt_tests::bench::{git_sha, report, Stats};
use tt_tests::burn_device::{with_device, Config};

const WARMUPS: usize = 2;
const SAMPLES: usize = 9;

fn conditions(card: usize) {
    println!(
        "BENCH {{\"kind\":\"conditions\",\"git\":\"{}\",\"release\":{},\"card\":{card},\"warmups\":{WARMUPS},\"samples\":{SAMPLES},\"timing\":\"host dispatch through final readback; validation outside timing\",\"model_inputs\":\"cats.jpg, pretrained weights, batch 1\",\"column_weights\":{},\"even_deal\":{},\"deal_probe\":\"{}\"}}",
        git_sha(),
        !cfg!(debug_assertions),
        std::env::var("TT_WEIGHT_COLUMNS").map_or(true, |v| v != "0"),
        std::env::var("TT_EVEN_DEAL").map_or(true, |v| v != "0"),
        std::env::var("TT_PROBE_DEAL").unwrap_or_else(|_| "off".into()),
    );
}

/// The device a model benchmark attaches: every tile of the card, as burn-tt opens one by default
/// (`TtConfig`'s default), unless `TT_TILES` says otherwise. The gate tile alone
/// cannot hold a 1.7B step's programs: a capture overflows its program cache.
fn bench_config() -> Config {
    Config {
        tiles: std::env::var("TT_TILES")
            .is_err()
            .then_some(burn_tt::TileChoice::All),
        ..Config::default()
    }
}

/// [`bench_config`], attached under the contract the bench's traces are captured under
/// ([`bench_contract`]). A bench that compares a trace with the eager schedule needs it: the
/// model's own contract is a scope on the calling thread, which the eager ops of `burn_tt::Tt` do
/// not see (`burn_tt::with_numerics`), so they would run under the reference contract.
fn contract_config() -> Config {
    Config {
        numerics: weight_storage_probe().is_none().then(|| bench_contract().0),
        ..bench_config()
    }
}

fn card() -> usize {
    std::env::var("TT_SILICON_DEVICE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
}

/// Time `forward` (milliseconds), with its operation count from one reported pass.
fn measure(key: &str, mut forward: impl FnMut() -> Vec<f32>) -> Vec<f32> {
    for _ in 0..WARMUPS {
        forward();
    }
    let mut last = Vec::new();
    let mut ms = Vec::new();
    for _ in 0..SAMPLES {
        let t0 = Instant::now();
        last = forward();
        ms.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    report(key, "ms", "host", Stats::of(ms));
    burn_tt::server_report_reset();
    let t0 = Instant::now();
    let (_, ops) = burn_tt::with_report(&mut forward);
    let wall = t0.elapsed();
    eprintln!("{ops}");
    // Operations the report lists as run on the device (a view counts, though it submits nothing).
    let reported: u64 = ops.0.iter().map(|s| s.on_device).sum();
    let calls: u64 = ops.0.iter().map(|s| s.calls).sum();
    // Jobs queued on the server thread, each charged to the innermost Burn op that queued it.
    let jobs: u64 = ops.0.iter().map(|s| s.jobs).sum();
    report(
        &format!("{key} reported device ops"),
        "ops",
        "count",
        Stats::of([reported as f64]),
    );
    report(
        &format!("{key} server jobs"),
        "jobs",
        "count",
        Stats::of([jobs as f64]),
    );
    // Where the server thread's time went, by the op that queued the work. The forward's readback
    // waited for every job it depends on; frees queued after it may still be running.
    let server = burn_tt::server_report();
    let busy: std::time::Duration = server.iter().map(|s| s.time).sum();
    eprintln!(
        "server thread: {:.1} ms busy of a {:.1} ms pass",
        busy.as_secs_f64() * 1e3,
        wall.as_secs_f64() * 1e3
    );
    eprintln!("{:<34} {:>8} {:>10} {:>10}", "op", "jobs", "ms", "us/job");
    for s in &server {
        let ms = s.time.as_secs_f64() * 1e3;
        eprintln!(
            "{:<34} {:>8} {:>10.2} {:>10.1}",
            s.op,
            s.jobs,
            ms,
            ms * 1e3 / s.jobs.max(1) as f64
        );
    }
    report(
        &format!("{key} server thread busy"),
        "ms",
        "host",
        Stats::of([busy.as_secs_f64() * 1e3]),
    );
    report(
        &format!("{key} backend calls"),
        "calls",
        "count",
        Stats::of([calls as f64]),
    );
    last
}

/// What a captured trace is made of (`docs/guide/traced-execution.md`): its ops, the
/// barriers among them, how many units each op ran on (a unit whose share of the op is only the
/// barrier entry sat it out), and by the Burn op that queued each (`OpRecord::label`). Reported as
/// `BENCH` counts under `key`; the table goes to stderr, and the whole list, one op a line, to the
/// file `TT_TRACE_OPS` names if set.
fn trace_shape(key: &str, trace: &burn_tt::TracedInference) {
    let ops = trace.ops().unwrap();
    let ran = |o: &tt_kernels::trace::OpRecord| {
        let fixed = o.barrier as usize;
        o.entries.iter().filter(|r| r.len() > fixed).count()
    };
    let barriers = ops.iter().filter(|o| o.barrier).count();
    let units = ops.first().map_or(0, |o| o.entries.len());
    let entries: Vec<usize> = (0..units)
        .map(|u| ops.iter().map(|o| o.entries[u].len()).sum())
        .collect();
    report(
        &format!("{key} trace ops"),
        "ops",
        "count",
        Stats::of([ops.len() as f64]),
    );
    report(
        &format!("{key} trace barriers"),
        "barriers",
        "count",
        Stats::of([barriers as f64]),
    );
    report(
        &format!("{key} trace units an op ran on"),
        "units",
        "count",
        Stats::of(ops.iter().map(|o| ran(o) as f64).collect::<Vec<_>>()),
    );
    eprintln!(
        "trace: {} ops, {barriers} barriers, {units} units; stream entries on unit 0 {}, most {}",
        ops.len(),
        entries.first().copied().unwrap_or(0),
        entries.iter().max().copied().unwrap_or(0)
    );
    // By label: ops, the units they ran on, and their entries summed over every unit.
    let mut by: std::collections::BTreeMap<&str, (usize, usize, usize)> = Default::default();
    for o in &ops {
        let r = by.entry(o.label).or_default();
        r.0 += 1;
        r.1 += ran(o);
        r.2 += o.entries.iter().map(|e| e.len()).sum::<usize>();
    }
    let mut rows: Vec<_> = by.into_iter().collect();
    rows.sort_by_key(|&(label, (n, _, _))| (std::cmp::Reverse(n), label));
    eprintln!(
        "{:<34} {:>6} {:>10} {:>10}",
        "label", "ops", "units/op", "entries"
    );
    for (label, (n, units, entries)) in rows {
        eprintln!(
            "{:<34} {:>6} {:>10.1} {:>10}",
            label,
            n,
            units as f64 / n as f64,
            entries
        );
    }
    if let Ok(path) = std::env::var("TT_TRACE_OPS") {
        let mut out = String::from("index\tlabel\twhat\tunits_ran\tunit0_entries\tbarrier\n");
        for (i, o) in ops.iter().enumerate() {
            out += &format!(
                "{i}\t{}\t{}\t{}\t{}\t{}\n",
                o.label,
                o.what,
                ran(o),
                o.entries[0].len(),
                o.barrier
            );
        }
        std::fs::write(&path, out).unwrap();
        eprintln!("trace ops written to {path}");
    }
}

/// Medians of a trace's replays split as `run_timed` measures them (`GenericTraceRun`): the input
/// write, the replay to its end, the output read.
fn report_split(key: &str, runs: &[burn_tt::GenericTraceRun]) {
    let ms = |f: fn(&burn_tt::GenericTraceRun) -> std::time::Duration| {
        Stats::of(
            runs.iter()
                .map(|r| f(r).as_secs_f64() * 1e3)
                .collect::<Vec<_>>(),
        )
    };
    report(
        &format!("{key}, input write"),
        "ms",
        "host",
        ms(|r| r.write),
    );
    report(&format!("{key}, replay"), "ms", "host", ms(|r| r.replay));
    report(&format!("{key}, output read"), "ms", "host", ms(|r| r.read));
}

/// The same forward pass on burn-flex (the host), timed the same way: the baseline a device number
/// is held against.
fn baseline(key: &str, mut forward: impl FnMut() -> Vec<f32>) -> Vec<f32> {
    for _ in 0..WARMUPS {
        forward();
    }
    let mut last = Vec::new();
    let mut ms = Vec::new();
    for _ in 0..SAMPLES {
        let t0 = Instant::now();
        last = forward();
        ms.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    report(
        &format!("{key} (burn-flex, host)"),
        "ms",
        "host",
        Stats::of(ms),
    );
    last
}

fn argmax(v: &[f32]) -> usize {
    (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap()
}

#[test]
#[ignore = "a benchmark: cargo xtask bench --filter silicon_bench_models"]
fn resnet18_forward() {
    let x = load_chw("cats.jpg", 224, IMAGENET_MEAN, IMAGENET_STD).unwrap();
    let host = {
        let (m, _) = ResNet18::<Flex>::pretrained(&FlexDevice).unwrap();
        baseline("resnet18 224x224 batch 1 forward", || {
            let t = Tensor::<Flex, 4>::from_data(
                TensorData::new(x.clone(), [1, 3, 224, 224]),
                &FlexDevice,
            );
            m.forward(t).into_data().to_vec::<f32>().unwrap()
        })
    };
    with_device(bench_config(), |d| {
        conditions(card());
        let (m, _) = ResNet18::<TtBackend>::pretrained(&d).unwrap();
        let got = measure("resnet18 224x224 batch 1 forward", || {
            let t =
                Tensor::<TtBackend, 4>::from_data(TensorData::new(x.clone(), [1, 3, 224, 224]), &d);
            m.forward(t).into_data().to_vec::<f32>().unwrap()
        });
        assert_eq!(argmax(&got), argmax(&host));
    });
}

/// `forward` on a `[1, 3, 224, 224]` image as a trace (`burn_tt::Trace`): one eager forward first (what
/// a model makes and keeps on first use -- relaid weights, tap indices, a causal mask -- is made
/// then), one captured, then each timed pass a replay that writes the image and reads the logits
/// back, with no op submitted by the host. Its logits equal the eager forward's bit for bit (the same
/// ops), and its top-1 burn-flex's (`host`). Until traces are segmented the capture fits only where
/// the programs are spread over enough tiles; otherwise it is skipped with the reason printed.
fn traced_image_forward(
    key: &str,
    d: &burn_tt::TtDevice,
    x: &[f32],
    host: &[f32],
    forward: impl Fn(Tensor<TtBackend, 4>) -> Tensor<TtBackend, 2>,
) {
    use burn::tensor::TensorPrimitive;
    let input = Tensor::<TtBackend, 4>::from_data(TensorData::new(x.to_vec(), [1, 3, 224, 224]), d);
    let eager = forward(input.clone()).into_data().to_vec::<f32>().unwrap();
    let TensorPrimitive::Float(image) = input.clone().into_primitive() else {
        unreachable!()
    };
    let captured = burn_tt::Trace::capture(&image, || {
        let TensorPrimitive::Float(y) = forward(input.clone()).into_primitive() else {
            unreachable!()
        };
        y
    });
    let (trace, first) = match captured {
        Ok(t) => t,
        Err(e) => {
            // A forward's programs fit the program cache only when spread over enough tiles
            // (every tile with the default spread does; one tile does not) until traces are
            // segmented (roadmap Track 2, "Trace segmentation"): that is reported, not timed.
            let cause = format!(
                "{:?}",
                <TtBackend as burn::tensor::backend::Backend>::sync(d)
            );
            assert!(cause.contains("do not fit"), "capture failed: {e}; {cause}");
            eprintln!(
                "SKIP {key}: the forward's programs do not fit one tile's program cache (run \
                 with TT_TILES=all until traces are segmented): {cause}"
            );
            return;
        }
    };
    assert_eq!(first, eager, "the capture's run is the eager forward");
    for _ in 0..WARMUPS {
        trace.run(x.to_vec()).unwrap();
    }
    let mut ms = Vec::new();
    let mut got = Vec::new();
    for _ in 0..SAMPLES {
        let t0 = Instant::now();
        got = trace.run(x.to_vec()).unwrap();
        ms.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    report(key, "ms", "host", Stats::of(ms));
    assert_eq!(got, eager, "a replay is the eager forward");
    assert_eq!(argmax(&got), argmax(host));
    print_measured(key);
}

/// Each product question `TT_MATMUL_BLOCK=measured` timed in this process
/// (`tt_kernels::tensor::measured`): its choice, and `Auto`'s time against the choice's.
fn print_measured(key: &str) {
    for (q, choice, times) in tt_kernels::tensor::measured() {
        let times = times.map_or("not timed".into(), |[auto, chosen]| {
            format!(
                "Auto {auto:.1} us, chosen {chosen:.1} us ({:.3}x)",
                auto / chosen
            )
        });
        println!(
            "MEASURE {key}: measured {:?} {:?} on {}: {choice:?}; {times}",
            q.tiles, q.transposed, q.units
        );
        // `TT_GEN_MEASURED_TRIALS=1`: every candidate the measurement timed, fastest first.
        if std::env::var("TT_GEN_MEASURED_TRIALS").is_ok_and(|v| v == "1") {
            if let Some((mut timed, refused)) = tt_kernels::tensor::measured_trials(&q) {
                timed.sort_by(|x, y| x.1.total_cmp(&y.1));
                let list: Vec<String> = timed
                    .iter()
                    .map(|(c, us)| format!("{:?}{} {us:.1}", c.block, reuse_tag(c.reuse)))
                    .collect();
                println!(
                    "MEASURE {key}: trials {:?}: {} timed: {}; {} refused",
                    q.tiles,
                    timed.len(),
                    list.join(", "),
                    refused.len()
                );
            }
        }
    }
}

/// A candidate's operand reuse, short: empty for none.
fn reuse_tag(r: tt_kernels::tensor::Reuse) -> &'static str {
    match r {
        tt_kernels::tensor::Reuse::Off => "",
        tt_kernels::tensor::Reuse::Pull { .. } => " pull",
        _ => " other",
    }
}

/// `resnet18_forward` as a trace ([`traced_image_forward`]).
#[test]
#[ignore = "a benchmark: cargo xtask bench --filter silicon_bench_models"]
fn resnet18_forward_traced() {
    let x = load_chw("cats.jpg", 224, IMAGENET_MEAN, IMAGENET_STD).unwrap();
    let host = {
        let (m, _) = ResNet18::<Flex>::pretrained(&FlexDevice).unwrap();
        baseline("resnet18 224x224 batch 1 forward, traced", || {
            let t = Tensor::<Flex, 4>::from_data(
                TensorData::new(x.clone(), [1, 3, 224, 224]),
                &FlexDevice,
            );
            m.forward(t).into_data().to_vec::<f32>().unwrap()
        })
    };
    with_device(bench_config(), |d| {
        conditions(card());
        let (m, _) = ResNet18::<TtBackend>::pretrained(&d).unwrap();
        traced_image_forward(
            "resnet18 224x224 batch 1 forward, traced",
            &d,
            &x,
            &host,
            |t| m.forward(t),
        );
    });
}

/// `vit_tiny_forward` as a trace ([`traced_image_forward`]).
#[test]
#[ignore = "a benchmark: cargo xtask bench --filter silicon_bench_models"]
fn vit_tiny_forward_traced() {
    let x = load_chw("cats.jpg", 224, HALF_MEAN, HALF_STD).unwrap();
    let host = {
        let (m, _) = VitTiny::<Flex>::pretrained(FULL_DEPTH, &FlexDevice).unwrap();
        baseline("vit-tiny 224x224 batch 1 forward, traced", || {
            let t = Tensor::<Flex, 4>::from_data(
                TensorData::new(x.clone(), [1, 3, 224, 224]),
                &FlexDevice,
            );
            m.forward(t).into_data().to_vec::<f32>().unwrap()
        })
    };
    with_device(bench_config(), |d| {
        conditions(card());
        let (m, _) = VitTiny::<TtBackend>::pretrained(FULL_DEPTH, &d).unwrap();
        traced_image_forward(
            "vit-tiny 224x224 batch 1 forward, traced",
            &d,
            &x,
            &host,
            |t| m.forward(t),
        );
    });
}

#[test]
#[ignore = "a benchmark: cargo xtask bench --filter silicon_bench_models"]
fn vit_tiny_forward() {
    let x = load_chw("cats.jpg", 224, HALF_MEAN, HALF_STD).unwrap();
    let host = {
        let (m, _) = VitTiny::<Flex>::pretrained(FULL_DEPTH, &FlexDevice).unwrap();
        baseline("vit-tiny 224x224 batch 1 forward", || {
            let t = Tensor::<Flex, 4>::from_data(
                TensorData::new(x.clone(), [1, 3, 224, 224]),
                &FlexDevice,
            );
            m.forward(t).into_data().to_vec::<f32>().unwrap()
        })
    };
    with_device(bench_config(), |d| {
        conditions(card());
        let (m, _) = VitTiny::<TtBackend>::pretrained(FULL_DEPTH, &d).unwrap();
        let got = measure("vit-tiny 224x224 batch 1 forward", || {
            let t =
                Tensor::<TtBackend, 4>::from_data(TensorData::new(x.clone(), [1, 3, 224, 224]), &d);
            m.forward(t).into_data().to_vec::<f32>().unwrap()
        });
        assert_eq!(argmax(&got), argmax(&host));
    });
}

#[test]
#[ignore = "a benchmark: cargo xtask bench --filter silicon_bench_models"]
fn smollm2_decode_without_the_embedding_lookup() {
    // The embedding of " Paris" (token 7042), read from the host model: the input of a decode step.
    let row: Vec<f32> = {
        let (m, _) = Llama::<Flex>::smollm2_135m(1, Precision::F32, &FlexDevice).unwrap();
        let ids = Tensor::<Flex, 2, burn::tensor::Int>::from_data(
            TensorData::new(vec![7042i32], [1, 1]),
            &FlexDevice,
        );
        m.embed(ids).into_data().to_vec::<f32>().unwrap()
    };
    assert_eq!(row.len(), SMOLLM2_135M.hidden);
    // The host, doing the same decode steps (a fresh cache after sixty, as below).
    {
        let (m, _) =
            Llama::<Flex>::smollm2_135m(SMOLLM2_135M.layers, Precision::F32, &FlexDevice).unwrap();
        let mut cache = m.cache(64, DType::F32, &FlexDevice);
        let mut step = 0usize;
        baseline(
            "smollm2-135m decode step without the embedding lookup",
            || {
                let x = Tensor::<Flex, 3>::from_data(
                    TensorData::new(row.clone(), [1, 1, SMOLLM2_135M.hidden]),
                    &FlexDevice,
                );
                step += 1;
                if step > 60 {
                    cache = m.cache(64, DType::F32, &FlexDevice);
                    step = 1;
                }
                m.forward_embedded(x, &mut cache, DType::F32)
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap()
            },
        );
    }
    with_device(bench_config(), |d| {
        conditions(card());
        let (m, _) =
            Llama::<TtBackend>::smollm2_135m(SMOLLM2_135M.layers, Precision::F32, &d).unwrap();
        // A cache holding a five-token prompt's worth of positions would need the prompt run; a
        // decode step at position 0 has the same operations, with a one-position attention.
        let mut cache = m.cache(64, DType::F32, &d);
        let mut step = 0usize;
        let got = measure(
            "smollm2-135m decode step without the embedding lookup",
            || {
                let x = Tensor::<TtBackend, 3>::from_data(
                    TensorData::new(row.clone(), [1, 1, SMOLLM2_135M.hidden]),
                    &d,
                );
                step += 1;
                if step > 60 {
                    cache = m.cache(64, DType::F32, &d);
                    step = 1;
                }
                m.forward_embedded(x, &mut cache, DType::F32)
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap()
            },
        );
        assert!(got.iter().all(|v| v.is_finite()));
    });
}

/// `smollm2_decode_without_the_embedding_lookup` with fixed shapes (`Llama::step_fixed`: the position
/// a tensor, attention over a 64-position cache with the later positions masked), first eagerly,
/// then as a trace: one step captured at position 1 with the cache as state written back in place
/// (`TracedInference::capture_with_state`), each timed pass a replay that writes the next
/// position's embedding and position and reads the logits back, with no op submitted by the host.
/// Every replay's logits equal the eager fixed step's at that position bit for bit. Skipped, with
/// the reason, where the step's programs do not fit the program cache.
#[test]
#[ignore = "a benchmark: cargo xtask bench --filter silicon_bench_models"]
fn smollm2_decode_traced() {
    use burn::tensor::{Int, TensorPrimitive};
    use burn_tt::{InputPayload, OutputPayload, TracedInference, TtTensor};
    const MAX_LEN: usize = 64;
    let row: Vec<f32> = {
        let (m, _) = Llama::<Flex>::smollm2_135m(1, Precision::F32, &FlexDevice).unwrap();
        let ids = Tensor::<Flex, 2, burn::tensor::Int>::from_data(
            TensorData::new(vec![7042i32], [1, 1]),
            &FlexDevice,
        );
        m.embed(ids).into_data().to_vec::<f32>().unwrap()
    };
    {
        let (m, _) =
            Llama::<Flex>::smollm2_135m(SMOLLM2_135M.layers, Precision::F32, &FlexDevice).unwrap();
        let mut cache = m.cache(MAX_LEN, DType::F32, &FlexDevice);
        baseline("smollm2-135m decode step, traced", || {
            let x = Tensor::<Flex, 3>::from_data(
                TensorData::new(row.clone(), [1, 1, SMOLLM2_135M.hidden]),
                &FlexDevice,
            );
            m.forward_embedded(x, &mut cache, DType::F32)
                .into_data()
                .to_vec::<f32>()
                .unwrap()
        });
    }
    with_device(bench_config(), |d| {
        conditions(card());
        let dtype = DType::F32;
        let (m, _) =
            Llama::<TtBackend>::smollm2_135m(SMOLLM2_135M.layers, Precision::F32, &d).unwrap();
        let x = || {
            Tensor::<TtBackend, 3>::from_data(
                TensorData::new(row.clone(), [1, 1, SMOLLM2_135M.hidden]),
                &d,
            )
        };
        let at = |p: usize| {
            Tensor::<TtBackend, 1, Int>::from_data(TensorData::new(vec![p as i32], [1]), &d)
        };
        let positions = 2 + WARMUPS + SAMPLES;
        // Eager fixed steps: the reference logits at every position, and their cost.
        let mut cache = m.fixed_cache(MAX_LEN, dtype, &d);
        let mut eager = Vec::new();
        let mut ms = Vec::new();
        for p in 0..positions {
            let t0 = Instant::now();
            eager.push(
                m.step_fixed(x(), at(p), &mut cache, dtype)
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap(),
            );
            ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        report(
            "smollm2-135m decode step, fixed shapes, eager",
            "ms",
            "host",
            Stats::of(ms[2 + WARMUPS..].to_vec()),
        );
        // The trace: an eager step at 0 makes the cache resident, the step at 1 is captured.
        let mut cache = m.fixed_cache(MAX_LEN, dtype, &d);
        let _ = m.step_fixed(x(), at(0), &mut cache, dtype).into_data();
        let (xin, pin) = (x(), at(1));
        let TensorPrimitive::Float(xp) = xin.clone().into_primitive() else {
            unreachable!()
        };
        xp.ensure_resident();
        let pp = pin.clone().into_primitive();
        pp.ensure_resident();
        let float = |t: Tensor<TtBackend, 4>| match t.into_primitive() {
            TensorPrimitive::Float(t) => t,
            _ => unreachable!(),
        };
        let old: Vec<TtTensor> = cache.state().into_iter().map(float).collect();
        let captured = TracedInference::capture_with_state(&[&xp, &pp], || {
            let TensorPrimitive::Float(y) = m
                .step_fixed(xin.clone(), pin.clone(), &mut cache, dtype)
                .into_primitive()
            else {
                unreachable!()
            };
            let new = cache.state().into_iter().map(float);
            (vec![y], new.zip(old.iter().cloned()).collect())
        });
        let (trace, first) = match captured {
            Ok(t) => t,
            Err(e) => {
                let cause = format!(
                    "{:?}",
                    <TtBackend as burn::tensor::backend::Backend>::sync(&d)
                );
                assert!(cause.contains("do not fit"), "capture failed: {e}; {cause}");
                eprintln!(
                    "SKIP smollm2-135m decode step, traced: the step's programs do not fit one \
                     tile's program cache (run with TT_TILES=all until traces are segmented): {cause}"
                );
                return;
            }
        };
        let logits = |o: &[OutputPayload]| match &o[0] {
            OutputPayload::F32(v) => v.clone(),
            other => panic!("logits as {other:?}"),
        };
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&logits(&first)), bits(&eager[1]), "the capture's run");
        trace_shape("smollm2-135m decode step, traced", &trace);
        let mut ms = Vec::new();
        let mut split = Vec::new();
        for (p, want) in eager.iter().enumerate().skip(2) {
            let t0 = Instant::now();
            let got = trace
                .run_timed(vec![
                    InputPayload::F32(row.clone()),
                    InputPayload::Bits(vec![p as u32]),
                ])
                .unwrap();
            ms.push(t0.elapsed().as_secs_f64() * 1e3);
            assert_eq!(
                bits(&logits(&got.outputs)),
                bits(want),
                "replay at position {p}"
            );
            split.push(got);
        }
        report(
            "smollm2-135m decode step, traced",
            "ms",
            "host",
            Stats::of(ms[WARMUPS..].to_vec()),
        );
        report_split("smollm2-135m decode step, traced", &split[WARMUPS..]);
    });
}

/// Decode steps reported by the length each attends to (`steps`, sorted: a step at `position`
/// attends to the smallest length above it): `times` is `runs` runs' steps end to end, each run's
/// first step at position `start`.
fn report_by_bucket(name: &str, steps: &[usize], start: usize, runs: usize, times: &[f64]) {
    let mut steps = steps.to_vec();
    steps.sort_unstable();
    let per = times.len() / runs.max(1);
    let mut by: std::collections::BTreeMap<usize, Vec<f64>> = Default::default();
    for (i, &t) in times.iter().enumerate() {
        let pos = start + i % per.max(1);
        let len = *steps
            .iter()
            .find(|&&l| l > pos)
            .unwrap_or(steps.last().unwrap());
        by.entry(len).or_default().push(t);
    }
    for (len, v) in by {
        report(
            &format!("{name}, decode step attending {len}, traced"),
            "ms",
            "host",
            Stats::of(v),
        );
    }
}

/// The chunk size of a traced prefill (`Llama::step_chunk`: `c` prompt tokens from a start position,
/// both tensors): for each `c` of `PREFILL_CHUNKS`, one chunk captured on a fresh 512-position cache
/// with the cache as state, then replays timed. A prompt of `len` tokens costs `ceil(len / c)`
/// replays, so the replay's time and its time a token decide the chunk. One replay at the second
/// chunk's start is checked bit for bit against the eager chunk there. A chunk whose programs do not
/// fit the program cache is reported and skipped.
#[test]
#[ignore = "a benchmark: cargo xtask bench --filter silicon_bench_models"]
fn smollm2_prefill_chunk_sweep() {
    use burn::tensor::{Int, TensorPrimitive};
    use burn_tt::{InputPayload, OutputPayload, TracedInference, TtTensor};
    const MAX_LEN: usize = 512;
    const PREFILL_CHUNKS: [usize; 5] = [1, 32, 64, 128, 256];
    let row: Vec<f32> = {
        let (m, _) = Llama::<Flex>::smollm2_135m(1, Precision::F32, &FlexDevice).unwrap();
        let ids = Tensor::<Flex, 2, burn::tensor::Int>::from_data(
            TensorData::new(vec![7042i32], [1, 1]),
            &FlexDevice,
        );
        m.embed(ids).into_data().to_vec::<f32>().unwrap()
    };
    // burn-flex's whole prefill of a prompt of each length, for the cost a token.
    {
        let (m, _) =
            Llama::<Flex>::smollm2_135m(SMOLLM2_135M.layers, Precision::F32, &FlexDevice).unwrap();
        for len in [32, 128, 256] {
            let values: Vec<f32> = (0..len).flat_map(|_| row.iter().copied()).collect();
            baseline(&format!("smollm2-135m prefill of {len} tokens"), || {
                let mut cache = m.cache(len, DType::F32, &FlexDevice);
                let x = Tensor::<Flex, 3>::from_data(
                    TensorData::new(values.clone(), [1, len, SMOLLM2_135M.hidden]),
                    &FlexDevice,
                );
                m.forward_embedded(x, &mut cache, DType::F32)
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap()
            });
        }
    }
    with_device(bench_config(), |d| {
        conditions(card());
        let dtype = DType::F32;
        let (m, _) =
            Llama::<TtBackend>::smollm2_135m(SMOLLM2_135M.layers, Precision::F32, &d).unwrap();
        let at = |p: usize| {
            Tensor::<TtBackend, 1, Int>::from_data(TensorData::new(vec![p as i32], [1]), &d)
        };
        let float = |t: Tensor<TtBackend, 4>| match t.into_primitive() {
            TensorPrimitive::Float(t) => t,
            _ => unreachable!(),
        };
        let logits = |o: &[OutputPayload]| match &o[0] {
            OutputPayload::F32(v) => v.clone(),
            other => panic!("logits as {other:?}"),
        };
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for c in PREFILL_CHUNKS {
            let values: Vec<f32> = (0..c).flat_map(|_| row.iter().copied()).collect();
            let x = || {
                Tensor::<TtBackend, 3>::from_data(
                    TensorData::new(values.clone(), [1, c, SMOLLM2_135M.hidden]),
                    &d,
                )
            };
            // The eager chunks at 0 and `c`: the reference for the replay at `c`.
            let want = {
                let mut cache = m.fixed_cache(MAX_LEN, dtype, &d);
                let _ = m
                    .step_chunk(x(), at(0), at(c - 1), &mut cache, dtype)
                    .into_data();
                m.step_chunk(x(), at(c), at(c - 1), &mut cache, dtype)
                    .into_data()
                    .to_vec::<f32>()
                    .unwrap()
            };
            let mut cache = m.fixed_cache(MAX_LEN, dtype, &d);
            for t in cache.state() {
                float(t).ensure_resident();
            }
            let (xin, sin, lin) = (x(), at(0), at(c - 1));
            let TensorPrimitive::Float(xp) = xin.clone().into_primitive() else {
                unreachable!()
            };
            xp.ensure_resident();
            let (sp, lp) = (sin.clone().into_primitive(), lin.clone().into_primitive());
            sp.ensure_resident();
            lp.ensure_resident();
            let old: Vec<TtTensor> = cache.state().into_iter().map(float).collect();
            let captured = TracedInference::capture_with_state(&[&xp, &sp, &lp], || {
                let TensorPrimitive::Float(y) = m
                    .step_chunk(xin.clone(), sin.clone(), lin.clone(), &mut cache, dtype)
                    .into_primitive()
                else {
                    unreachable!()
                };
                let new = cache.state().into_iter().map(float);
                (vec![y], new.zip(old.iter().cloned()).collect())
            });
            let (trace, _) = match captured {
                Ok(t) => t,
                Err(e) => {
                    let cause = format!(
                        "{:?}",
                        <TtBackend as burn::tensor::backend::Backend>::sync(&d)
                    );
                    assert!(cause.contains("do not fit"), "capture failed: {e}; {cause}");
                    // The attachment's error is sticky, and a larger chunk has more programs.
                    eprintln!(
                        "SKIP smollm2 prefill chunks of {c} and up: do not fit the program \
                         cache: {cause}"
                    );
                    break;
                }
            };
            let run = |start: usize| {
                trace
                    .run_timed(vec![
                        InputPayload::F32(values.clone()),
                        InputPayload::Bits(vec![start as u32]),
                        InputPayload::Bits(vec![c as u32 - 1]),
                    ])
                    .unwrap()
            };
            assert_eq!(
                bits(&logits(&run(c).outputs)),
                bits(&want),
                "chunk {c}: the replay at {c}"
            );
            trace_shape(
                &format!("smollm2-135m prefill chunk of {c}, traced"),
                &trace,
            );
            for _ in 0..WARMUPS {
                run(0);
            }
            let mut ms = Vec::new();
            let mut split = Vec::new();
            for _ in 0..SAMPLES {
                let t0 = Instant::now();
                split.push(run(0));
                ms.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            report_split(
                &format!("smollm2-135m prefill chunk of {c}, traced"),
                &split,
            );
            let per_token: Vec<f64> = ms.iter().map(|t| t / c as f64).collect();
            report(
                &format!("smollm2-135m prefill chunk of {c}, traced replay"),
                "ms",
                "host",
                Stats::of(ms),
            );
            report(
                &format!("smollm2-135m prefill chunk of {c}, traced, a token"),
                "ms",
                "host",
                Stats::of(per_token),
            );
            drop(trace);
        }
    });
}

#[test]
#[ignore = "a benchmark: cargo xtask bench --filter silicon_bench_models"]
fn smollm2_decode_with_the_embedding_lookup() {
    use burn::tensor::Int;
    // A whole decode step from a token id: the lookup, the thirty layers and the output head.
    let ids = |data: Vec<i32>| TensorData::new(data, [1, 1]);
    {
        let (m, _) =
            Llama::<Flex>::smollm2_135m(SMOLLM2_135M.layers, Precision::F32, &FlexDevice).unwrap();
        let mut cache = m.cache(64, DType::F32, &FlexDevice);
        let mut step = 0usize;
        baseline("smollm2-135m decode step from a token id", || {
            let t = Tensor::<Flex, 2, Int>::from_data(ids(vec![7042]), &FlexDevice);
            step += 1;
            if step > 60 {
                cache = m.cache(64, DType::F32, &FlexDevice);
                step = 1;
            }
            m.forward(t, &mut cache, DType::F32)
                .into_data()
                .to_vec::<f32>()
                .unwrap()
        });
    }
    with_device(bench_config(), |d| {
        conditions(card());
        let (m, _) =
            Llama::<TtBackend>::smollm2_135m(SMOLLM2_135M.layers, Precision::F32, &d).unwrap();
        let mut cache = m.cache(64, DType::F32, &d);
        let mut step = 0usize;
        let got = measure("smollm2-135m decode step from a token id", || {
            let t = Tensor::<TtBackend, 2, Int>::from_data(ids(vec![7042]), &d);
            step += 1;
            if step > 60 {
                cache = m.cache(64, DType::F32, &d);
                step = 1;
            }
            m.forward(t, &mut cache, DType::F32)
                .into_data()
                .to_vec::<f32>()
                .unwrap()
        });
        assert!(got.iter().all(|v| v.is_finite()));
    });
}

/// Traced generation end to end (`tt_models::generate::TracedGenerator`, gate
/// `step187_traced_generation`): SmolLM2, 30 layers, a 512-position cache. Token ids go in and
/// logits come out; the lookup runs inside the trace and the cache stays on the card.
///
/// Two things are measured:
/// 1. **What the traces cost together:** the step and the chunks (`TT_GEN_BUCKETS`, default
///    the cache's, `Shapes::for_cache`: `64,128,256` at 512) over a cache of `TT_GEN_MAX_LEN` positions (default 512), captured in one
///    attachment. The report gives the program-cache bytes held on the fullest unit and the trace
///    streams' GDDR bytes. A capture that does not fit fails its attachment for good, so the bench
///    then stops and names the sizes.
/// 2. **A generation's time:** prompts of 32, 128 and 256 tokens, each followed by `NEW` tokens.
///    Reported are:
///    - the driver's build time (the eager warm-up and the captures);
///    - the time to the first token (the prefill and its logits read);
///    - the median decode step;
///    - the whole generation.
///
///    burn-flex's eager growing-cache generation of the same prompts is timed in the same run.
///
/// Validated outside the timing:
/// - a 32-token prompt's first 4 tokens, bit for bit against the eager fixed-shape schedule on
///   the card (`generate_fixed`);
/// - every timed run produces the same tokens.
///
/// The model runs on `burn_tt::Tt` (burn-fusion over `TtBackend`, with its fusers) for the
/// warm-up, the captures and the validation; `TT_GEN_FUSION=0` runs it on `TtBackend` itself,
/// its rows named "on TtBackend" (`docs/guide/kernel-fusion.md`; gates
/// `step193_fusion_decode_trace`, `step194_fused_sigmoid_silu`).
#[test]
#[ignore = "a benchmark: cargo xtask bench --filter silicon_bench_models"]
fn traced_generation() {
    let max_len: usize = std::env::var("TT_GEN_MAX_LEN")
        .map(|v| v.parse().unwrap())
        .unwrap_or(512);
    // The model (`TT_GEN_MODEL`): its preset and the weights `cargo xtask fetch-weights` puts in
    // place. burn-flex's baseline takes `TT_GEN_FLEX_SAMPLES` samples (SmolLM2-1.7B on the host
    // takes about a minute a sample; 0 leaves the baseline out), and each generation `TT_GEN_NEW`
    // tokens. `TT_GEN_CHECKPOINT` times a quantized checkpoint of the model ([`quantized`]).
    let name = std::env::var("TT_GEN_MODEL").unwrap_or_else(|_| "smollm2-135m".into());
    let config = match name.as_str() {
        "smollm2-135m" => SMOLLM2_135M,
        "smollm2-1.7b-instruct" => SMOLLM2_1_7B_INSTRUCT,
        other => panic!("TT_GEN_MODEL={other}: smollm2-135m or smollm2-1.7b-instruct"),
    };
    let env = |key: &str, default: usize| -> usize {
        std::env::var(key)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let flex_samples = env("TT_GEN_FLEX_SAMPLES", SAMPLES);
    let new = env("TT_GEN_NEW", 64);
    // burn-flex, eager, growing cache.
    if flex_samples > 0 {
        let (m, _) =
            Llama::<Flex>::pretrained(&config, &name, Precision::F32, &FlexDevice).unwrap();
        for len in GEN_PROMPTS {
            let p = gen_prompt(len, config.vocab);
            let (mut first, mut step, mut total) = (Vec::new(), Vec::new(), Vec::new());
            for i in 0..WARMUPS.min(flex_samples) + flex_samples {
                let t0 = Instant::now();
                let g = m.generate(&p, new, Precision::F32, &FlexDevice);
                let all = t0.elapsed();
                if i >= WARMUPS.min(flex_samples) {
                    first.push(ms(g.times[0]));
                    step.push(decode_ms(&g));
                    total.push(ms(all));
                }
            }
            let key = format!("{name} generation, {len}-token prompt, {new} tokens");
            report(
                &format!("{key}, prefill (burn-flex, host)"),
                "tokens/s",
                "host",
                Stats::of([len as f64 * 1e3 / median(&first)]),
            );
            report(
                &format!("{key}, decode (burn-flex, host)"),
                "tokens/s",
                "host",
                Stats::of([1e3 / median(&step)]),
            );
            report(
                &format!("{key}, first token (burn-flex, host)"),
                "ms",
                "host",
                Stats::of(first),
            );
            report(
                &format!("{key}, decode step (burn-flex, host)"),
                "ms",
                "host",
                Stats::of(step),
            );
            report(
                &format!("{key}, total (burn-flex, host)"),
                "ms",
                "host",
                Stats::of(total),
            );
        }
    }
    // The chunk sizes a prompt is fed in (`TT_GEN_BUCKETS`; default the cache's,
    // `Shapes::for_cache`).
    let buckets: Vec<usize> = std::env::var("TT_GEN_BUCKETS")
        .map(|v| v.split(',').map(|b| b.trim().parse().unwrap()).collect())
        .unwrap_or_else(|_| tt_models::generate::Shapes::for_cache(max_len).chunks);
    let run = GenRun {
        name,
        config,
        max_len,
        buckets,
        new,
    };
    with_device(contract_config(), |d| {
        conditions(card());
        if std::env::var("TT_GEN_FUSION").is_ok_and(|v| v == "0") {
            traced_generation_on::<TtBackend>(&d, &run, " on TtBackend");
        } else {
            traced_generation_on::<burn_tt::Tt>(&d, &run, "");
        }
    });
}

/// Batched decode (`crates/tt-models/README.md`): `TT_GEN_MODEL` decoding a
/// batch of sequences together (`tt_models::batched::TracedBatch`), every one at one shared
/// position, at each batch of `TT_GEN_BATCH` (`1,8,16,32`), after each of [`GEN_PROMPTS`].
///
/// What is timed: a step of the batch, host-timed, each sequence's next token chosen on the card
/// and only the `n` ids read back (`TracedBatch::decode_tokens`). It is reported as ms a step, as
/// tokens/s (the batch's), and as tokens/s a user (one sequence's); and end to end, the prefill with the
/// steps, as tokens/s. The prefill is timed both ways, a median of the passes each: the prompts
/// together (a chunk of every prompt a replay, W3), which the end-to-end row takes, and one at a
/// time (the batch-1 chunks, each cache then written into its block). Beside it, in the same
/// process, batch 1 alone through `TracedGenerator::generate_tokens`, as [`traced_generation`]
/// times it.
///
/// Validated outside the timing:
/// - every sequence's first tokens and logits equal its own batch-1 run, bit for bit;
/// - every timed pass chooses the same tokens.
///
/// The contract is [`bench_contract`]'s, the cache `TT_GEN_MAX_LEN` (512), `TT_GEN_NEW` tokens a
/// pass (64), prompts of `TT_GEN_PROMPTS` tokens ([`GEN_PROMPTS`]), `TT_GEN_SAMPLES` timed passes
/// ([`SAMPLES`]). Each sequence's prompt is different.
///
/// `TT_PROBE_A=skip` makes it a probe, **timing only**: every product's `A` gathers are skipped
/// ([`tt_kernels::tensor::probe_skip_a_reads`], set before the captures), so the products are
/// wrong and nothing is validated. The step with `A`'s reads made free: what sharing `A` could
/// save at best (W3 P1).
#[test]
#[ignore = "a benchmark: cargo xtask bench --filter silicon_bench_models"]
fn traced_batched_generation() {
    use tt_models::batched::TracedBatch;
    use tt_models::generate::Shapes;
    let env = |key: &str, default: usize| -> usize {
        std::env::var(key)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let max_len = env("TT_GEN_MAX_LEN", 512);
    let new = env("TT_GEN_NEW", 64);
    let name = std::env::var("TT_GEN_MODEL").unwrap_or_else(|_| "smollm2-135m".into());
    let config = match name.as_str() {
        "smollm2-135m" => SMOLLM2_135M,
        "smollm2-1.7b-instruct" => SMOLLM2_1_7B_INSTRUCT,
        other => panic!("TT_GEN_MODEL={other}: smollm2-135m or smollm2-1.7b-instruct"),
    };
    let batches: Vec<usize> = std::env::var("TT_GEN_BATCH")
        .unwrap_or_else(|_| "1,8,16,32".into())
        .split(',')
        .map(|b| {
            b.trim()
                .parse()
                .expect("TT_GEN_BATCH: a list of batch sizes")
        })
        .collect();
    let skip_a = match std::env::var("TT_PROBE_A").as_deref() {
        Err(_) => false,
        Ok("skip") => true,
        Ok(v) => panic!("TT_PROBE_A={v}: skip, or unset"),
    };
    // Long prompts (W3: decode at 4K and 8K positions, where each step reads every sequence's
    // cache): `TT_GEN_PROMPTS`, and fewer passes with `TT_GEN_SAMPLES`.
    let lengths: Vec<usize> = std::env::var("TT_GEN_PROMPTS").map_or(GEN_PROMPTS.to_vec(), |v| {
        v.split(',')
            .map(|n| n.trim().parse().expect("TT_GEN_PROMPTS: a list of lengths"))
            .collect()
    });
    let samples = env("TT_GEN_SAMPLES", SAMPLES);
    assert!(
        lengths.iter().all(|&l| l + new <= max_len),
        "TT_GEN_PROMPTS: a prompt and its {new} tokens past TT_GEN_MAX_LEN ({max_len})"
    );
    let free = probe_free_ops();
    let probe = if skip_a {
        format!(", A's gathers skipped (timing only){free}")
    } else {
        free.clone()
    };
    // Sequence `s`'s prompt: [`gen_prompt`]'s ids shifted by the sequence.
    let prompt = |s: usize, len: usize| -> Vec<i32> {
        gen_prompt(len, config.vocab)
            .into_iter()
            .map(|t| ((t as usize + 101 * s) % config.vocab) as i32)
            .collect()
    };
    with_device(bench_config(), |d| {
        conditions(card());
        let (m, _) = Llama::<burn_tt::Tt>::pretrained(&config, &name, Precision::F32, &d).unwrap();
        let m = bench_model(m, true);
        let shapes = Shapes::for_cache(max_len);
        tt_kernels::tensor::probe_skip_a_reads(skip_a);
        for &batch in &batches {
            let t0 = Instant::now();
            let b = TracedBatch::<_, burn_tt::Tt>::new(&m, &shapes, batch, &d)
                .unwrap_or_else(|e| panic!("{e}"));
            let key = format!("{name} batched generation, batch {batch}{probe}");
            report(
                &format!("{key}, build ({max_len}-position cache)"),
                "ms",
                "host",
                Stats::of([ms(t0.elapsed())]),
            );
            // What each one-tile-row product's measurement chose (`A` pulled from how many
            // holders, `K` streamed in which block, or unshared), with every candidate's time.
            for (q, choice, timed) in tt_kernels::tensor::thin_measured() {
                println!(
                    "MEASURE one-tile-row product m={} {:?} on {} units: {choice:?} of {}",
                    q.m,
                    q.tiles,
                    q.units,
                    timed
                        .iter()
                        .map(|(h, us)| format!("{h:?} {us:.1} us"))
                        .collect::<Vec<_>>()
                        .join(", ")
                );
            }
            // Validation: each sequence's first tokens and logits are its batch-1 run's.
            let len = lengths[0];
            let prompts: Vec<Vec<i32>> = (0..batch).map(|s| prompt(s, len)).collect();
            let refs: Vec<&[i32]> = prompts.iter().map(Vec::as_slice).collect();
            let got = b.generate(&refs, 4).unwrap();
            for (s, p) in prompts.iter().enumerate().filter(|_| !skip_a) {
                let alone = b.single().generate(p, 4).unwrap();
                assert_eq!(
                    got[s].tokens, alone.tokens,
                    "batch {batch}, sequence {s}: tokens"
                );
                for (i, (x, y)) in got[s].logits.iter().zip(&alone.logits).enumerate() {
                    assert!(
                        x.iter().zip(y).all(|(a, c)| a.to_bits() == c.to_bits()),
                        "batch {batch}, sequence {s}: logits {i}"
                    );
                }
            }
            for &len in &lengths {
                let prompts: Vec<Vec<i32>> = (0..batch).map(|s| prompt(s, len)).collect();
                let refs: Vec<&[i32]> = prompts.iter().map(Vec::as_slice).collect();
                // The prefill, both ways, each the same first tokens: one prompt at a time
                // through the batch-1 chunks, each cache then written into its block (before W3's
                // several prompts in one chunk), then together, a chunk of every prompt a replay
                // (`TracedBatch::prefill_tokens`, only the `n` ids read back), which the decode
                // then follows.
                let argmax = |l: &Vec<f32>| {
                    (0..l.len())
                        .max_by(|&x, &y| l[x].total_cmp(&l[y]).then(y.cmp(&x)))
                        .unwrap() as i32
                };
                let mut each = Vec::new();
                let mut first: Option<Vec<i32>> = None;
                for pass in 0..WARMUPS + samples {
                    let t0 = Instant::now();
                    let ids: Vec<i32> = b.prefill_each(&refs).unwrap().iter().map(argmax).collect();
                    if pass >= WARMUPS {
                        each.push(t0.elapsed());
                    }
                    match &first {
                        None => first = Some(ids),
                        Some(f) if !skip_a => {
                            assert_eq!(f, &ids, "batch {batch}: a prefill's tokens")
                        }
                        Some(_) => {}
                    }
                }
                let mut together = Vec::new();
                for pass in 0..WARMUPS + samples {
                    let t0 = Instant::now();
                    let ids = b.prefill_tokens(&refs).unwrap();
                    if pass >= WARMUPS {
                        together.push(t0.elapsed());
                    }
                    if !skip_a {
                        assert_eq!(
                            first.as_ref(),
                            Some(&ids),
                            "batch {batch}: the prompts together, against one at a time"
                        );
                    }
                }
                let first = first.expect("a prefill");
                let prefill = median_ms(&together);
                // Each pass decodes the same positions from the same first tokens: the cache rows
                // it reads are its own.
                let mut chosen: Option<Vec<Vec<i32>>> = None;
                let mut steps = Vec::new();
                for pass in 0..WARMUPS + samples {
                    let mut next = first.clone();
                    let mut tokens = vec![next.clone()];
                    for step in 0..new - 1 {
                        let t0 = Instant::now();
                        next = b.decode_tokens(&next, len + step).unwrap();
                        if pass >= WARMUPS {
                            steps.push(t0.elapsed());
                        }
                        tokens.push(next.clone());
                    }
                    match &chosen {
                        None => chosen = Some(tokens),
                        Some(c) if !skip_a => {
                            assert_eq!(c, &tokens, "batch {batch}: a pass's tokens")
                        }
                        Some(_) => {}
                    }
                }
                let step = median_ms(&steps);
                let at = format!("{key}, {len}-token prompts, {new} tokens");
                report(
                    &format!("{at}, decode step, traced"),
                    "ms",
                    "host",
                    Stats::of(steps.iter().map(|&t| ms(t))),
                );
                report(
                    &format!("{at}, decode, traced"),
                    "tokens/s",
                    "host",
                    Stats::of([batch as f64 * 1e3 / step]),
                );
                report(
                    &format!("{at}, decode a user, traced"),
                    "tokens/s",
                    "host",
                    Stats::of([1e3 / step]),
                );
                report(
                    &format!("{at}, prefill, one at a time"),
                    "ms",
                    "host",
                    Stats::of(each.iter().map(|&t| ms(t))),
                );
                let how = if b.prefills_together(len) {
                    "together"
                } else {
                    "together refused: one at a time"
                };
                report(
                    &format!("{at}, prefill, {how}"),
                    "ms",
                    "host",
                    Stats::of(together.iter().map(|&t| ms(t))),
                );
                // End to end: the batch's `new` tokens each, the first from the prefill and the
                // rest from `new - 1` median steps.
                report(
                    &format!("{at}, end to end (prefill and decode)"),
                    "tokens/s",
                    "host",
                    Stats::of([(batch * new) as f64 * 1e3 / (prefill + (new - 1) as f64 * step)]),
                );
                if batch == 1 {
                    // Batch 1 alone, as `traced_generation` times it, in this process.
                    let mut alone = Vec::new();
                    for pass in 0..WARMUPS + samples {
                        let g = b.single().generate_tokens(&prompts[0], new).unwrap();
                        if pass >= WARMUPS {
                            alone.extend_from_slice(&g.times[1..]);
                        }
                    }
                    report(
                        &format!("{name} batched generation, batch 1 alone (TracedGenerator){probe}, {len}-token prompts, {new} tokens, decode step, traced"),
                        "ms",
                        "host",
                        Stats::of(alone.iter().map(|&t| ms(t))),
                    );
                }
            }
        }
        probe_free_ops_report(&free);
    });
    probe_free_ops_done();
}

/// The prompt lengths [`traced_generation`] times.
const GEN_PROMPTS: [usize; 3] = [32, 128, 256];

/// What [`traced_generation`] runs: the model, the cache, the chunk sizes and the tokens a
/// generation.
struct GenRun {
    name: String,
    config: tt_models::llama::LlamaConfig,
    max_len: usize,
    buckets: Vec<usize>,
    new: usize,
}

/// A prompt of `len` token ids below `vocab`.
fn gen_prompt(len: usize, vocab: usize) -> Vec<i32> {
    (0..len)
        .map(|i| ((7 + 7919 * i + 104_729 * i * i) % vocab) as i32)
        .collect()
}

/// The median of `v`.
fn median(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// The median of `times`, in ms.
fn median_ms(times: &[std::time::Duration]) -> f64 {
    let mut d: Vec<f64> = times.iter().map(|t| t.as_secs_f64() * 1e3).collect();
    d.sort_by(f64::total_cmp);
    d[d.len() / 2]
}

/// The median decode step of `g`, in ms.
fn decode_ms(g: &tt_models::generate::Generation) -> f64 {
    let mut d: Vec<f64> = g.times[1..].iter().map(|t| t.as_secs_f64() * 1e3).collect();
    d.sort_by(f64::total_cmp);
    d[d.len() / 2]
}

/// `TT_WEIGHT_STORAGE`: a probe outside the numeric contracts, every weight but the embedding
/// table stored in one format (`Llama::with_stored_weights`) and the model made for no contract:
/// `bf16` (the SmolLM2 checkpoints are BF16, so the logits are the F32 model's bit for bit,
/// `step234`), `bfp8`, `bfp4`, `bfp2` (block floating point, which rounds the weights: the logits
/// are those of the F32 model holding the rounded values, `step240`), or `f32` (kept F32). Unset:
/// the contract decides ([`bench_contract`]).
fn weight_storage_probe() -> Option<Option<tt_models::quant::Format>> {
    use tt_models::quant::Format;
    let v = std::env::var("TT_WEIGHT_STORAGE").ok()?;
    Some(match v.as_str() {
        "bf16" => Some(Format::Bf16Stored),
        "bfp8" => Some(Format::Bfp8),
        "bfp4" => Some(Format::Bfp4),
        "bfp2" => Some(Format::Bfp2),
        "f32" => None,
        other => panic!("TT_WEIGHT_STORAGE={other}: bf16, bfp8, bfp4, bfp2 or f32"),
    })
}

/// `TT_PROBE_FREE_OPS` (comma-separated Burn op labels, the profile mode's: `float_add`,
/// `tt_silu_mul`, `float_cast`, ...): every element-wise op charged to one of them is left out, its
/// result one of its operands or a stand-in ([`burn_tt::probe_free`]): a fusion family's bound, the
/// step as if those ops were fused away for nothing (`burn_tt::probe_free`,
/// `docs/guide/kernel-fusion.md`). **Timing only.** Returns the tag to add to a run's
/// name ("" when unset).
fn probe_free_ops() -> String {
    let labels: Vec<&'static str> = std::env::var("TT_PROBE_FREE_OPS").map_or(Vec::new(), |v| {
        v.split(',')
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(|l| &*Box::leak(l.to_string().into_boxed_str()))
            .collect()
    });
    burn_tt::probe_free(&labels);
    if labels.is_empty() {
        String::new()
    } else {
        format!(", {} free (timing only)", labels.join("+"))
    }
}

/// How many ops [`probe_free_ops`] left out; called where the run's work ran (inside
/// `with_device`'s fork, whose count the parent never sees).
fn probe_free_ops_report(tag: &str) {
    // Which fusions ran in the process (G2.1's A/B reads `tt_chain` from it).
    eprintln!("fused: {:?}", burn_tt::fused_counts());
    if tag.contains(" free (timing only)") {
        println!(
            "PROBE FREE{tag}: {} ops left out",
            burn_tt::probe_free_count()
        );
    }
}

/// The probe off.
fn probe_free_ops_done() {
    burn_tt::probe_free(&[]);
}

/// The numeric contract a model bench runs under (ADR 0006): `TT_NUMERICS` (`reference` or
/// `performance`), by default `performance`, the inference contract; `TT_MLP_BFP4=1` its named
/// option, BFP4 for `gate|up`; `TT_F32_ACTIVATIONS=1` its products' activations F32, the
/// baseline of its BF16 ones (roadmap W1, `WeightOptions::f32_activations`); `TT_UNTIED_HEAD=1` a
/// tied model's head stored apart from its table, the two-copy option
/// (`WeightOptions::untied_head`).
fn bench_contract() -> (burn_tt::Numerics, tt_models::quant::WeightOptions) {
    let numerics = burn_tt::Numerics::from_env()
        .unwrap_or(Ok(burn_tt::Numerics::Performance))
        .unwrap_or_else(|e| panic!("{e}"));
    let mlp_bfp4 = match std::env::var("TT_MLP_BFP4").as_deref() {
        Err(_) | Ok("0") => false,
        Ok("1") => true,
        Ok(other) => panic!("TT_MLP_BFP4={other}: expected 0 or 1"),
    };
    let f32_activations = match std::env::var("TT_F32_ACTIVATIONS").as_deref() {
        Err(_) | Ok("0") => false,
        Ok("1") => true,
        Ok(other) => panic!("TT_F32_ACTIVATIONS={other}: expected 0 or 1"),
    };
    let untied_head = match std::env::var("TT_UNTIED_HEAD").as_deref() {
        Err(_) | Ok("0") => false,
        Ok("1") => true,
        Ok(other) => panic!("TT_UNTIED_HEAD={other}: expected 0 or 1"),
    };
    let f32_kv_cache = match std::env::var("TT_KV_CACHE").as_deref() {
        Err(_) | Ok("bf16") => false,
        Ok("f32") => true,
        Ok(other) => panic!("TT_KV_CACHE={other}: expected bf16 or f32"),
    };
    (
        numerics,
        tt_models::quant::WeightOptions {
            mlp_bfp4,
            f32_activations,
            untied_head,
            f32_kv_cache,
        },
    )
}

/// The checkpoint `tt-quant export` wrote that [`traced_generation`] and
/// [`traced_generation_stream_ceiling`] time in place of `TT_GEN_MODEL`'s own weights:
/// `TT_GEN_CHECKPOINT`, its absolute directory.
fn quantized() -> Option<(String, tt_models::quant::QuantManifest)> {
    let dir = std::env::var("TT_GEN_CHECKPOINT").ok()?;
    let manifest = tt_models::quant::QuantManifest::read(dir.as_ref());
    Some((dir, manifest.unwrap_or_else(|e| panic!("{e}"))))
}

/// The plan a bench's model is stored by: [`weight_storage_probe`]'s, else a [`quantized`]
/// checkpoint's, else [`bench_contract`]'s.
fn bench_plan() -> tt_models::quant::Plan {
    use tt_models::quant::Plan;
    if let (None, Some((_, manifest))) = (weight_storage_probe(), quantized()) {
        // The manifest names the fused matrices, `weight_bytes` counts the unfused ones.
        let parts = [
            ("qkv", &["q_proj", "k_proj", "v_proj"][..]),
            ("gate_up", &["gate_proj", "up_proj"]),
            ("embed_tokens", &["embed_tokens", "lm_head"]),
        ];
        return manifest
            .formats
            .iter()
            .fold(Plan::new(), |plan, (name, f)| {
                match parts.iter().find(|(whole, _)| name.contains(whole)) {
                    Some((whole, parts)) => parts
                        .iter()
                        .fold(plan, |plan, part| plan.rule(&name.replace(whole, part), *f)),
                    None => plan.rule(name, *f),
                }
            });
    }
    match weight_storage_probe() {
        Some(Some(format)) => Plan::stored_weights(format),
        Some(None) => Plan::new(),
        None => {
            let (numerics, options) = bench_contract();
            Plan::for_numerics(numerics, options)
        }
    }
}

/// `m` (fused unless `fused` is false) as a bench runs it, its conditions printed: under the
/// contract ([`bench_contract`], `Llama::for_inference`), or in [`weight_storage_probe`]'s format
/// for no contract. `for_inference` fuses, so an unfused model is a probe's.
fn bench_model<B: burn_tt::storage::StorageBackend>(m: Llama<B>, fused: bool) -> Llama<B> {
    let probe = weight_storage_probe();
    if let Some(format) = probe.or_else(|| (!fused).then(bench_plan_format)) {
        println!(
            "BENCH {{\"kind\":\"conditions\",\"numerics\":\"none\",\"weight_storage\":\"{}\"}}",
            format.map_or("f32".into(), |f| format!("{f:?}"))
        );
        let m = if fused { m.fused() } else { m };
        return match format {
            Some(format) => m.with_stored_weights(format),
            None => m,
        };
    }
    let (numerics, options) = bench_contract();
    if let Some((dir, manifest)) = quantized() {
        println!(
            "BENCH {{\"kind\":\"conditions\",\"numerics\":\"{}\",\"checkpoint\":\"{dir}\"}}",
            numerics.name()
        );
        return m.for_inference_as(numerics, options, &manifest.plan());
    }
    println!(
        "BENCH {{\"kind\":\"conditions\",\"numerics\":\"{}\",\"mlp_bfp4\":{},\"untied_head\":{},\"f32_kv_cache\":{}}}",
        numerics.name(),
        options.mlp_bfp4,
        options.untied_head,
        options.f32_kv_cache
    );
    m.for_inference(numerics, options)
}

/// The one format of an unfused bench under the contract: the reference's BF16, else a probe.
fn bench_plan_format() -> Option<tt_models::quant::Format> {
    match bench_contract() {
        (burn_tt::Numerics::Reference, _) => Some(tt_models::quant::Format::Bf16Stored),
        _ => panic!("an unfused model (TT_GEN_FUSED=0) is a probe: set TT_WEIGHT_STORAGE"),
    }
}

/// The bytes a decode step reads at least: every parameter of `m` (before fusing, whose views
/// count twice) once, in the format [`bench_plan`] stores it in. The embedding table counts in the
/// head's format: a step reads one row of it, and a tied head (the table transposed) whole.
fn weight_bytes<B: burn::tensor::backend::Backend>(m: &Llama<B>) -> f64 {
    use burn::module::{Module, ModuleVisitor, Param};
    use tt_isa::format::TileFormat;
    use tt_models::quant::Format;
    struct Count(Vec<String>, tt_models::quant::Plan, f64);
    impl<B: burn::tensor::backend::Backend> ModuleVisitor<B> for Count {
        fn enter_module(&mut self, name: &str, _: &str) {
            self.0.push(name.into());
        }
        fn exit_module(&mut self, _: &str, _: &str) {
            self.0.pop();
        }
        fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<B, D>>) {
            let path = self.0.join(".");
            let path = if path.contains("embed_tokens") {
                "lm_head.weight".to_string()
            } else {
                path
            };
            let format = match self.1.format(&path) {
                Format::Bf16Stored | Format::Bf16 => TileFormat::BF16,
                Format::Bfp8 => TileFormat::BFP8,
                Format::Bfp4 => TileFormat::BFP4,
                Format::Bfp2 => TileFormat::BFP2,
                _ => TileFormat::FP32,
            };
            let datum = format.data_bytes() as f64 / TileFormat::TILE_DATUMS as f64;
            self.2 += p.val().shape().num_elements() as f64 * datum;
        }
    }
    let mut c = Count(Vec::new(), bench_plan(), 0.0);
    m.visit(&mut c);
    c.2
}

/// The bytes a Qwen3.5 decode step reads at least: every matrix once in the format `plan` stores
/// it in, the tied head's F32 table once, vectors and taps in F32.
fn qwen_step_bytes<B: burn::tensor::backend::Backend>(
    m: &tt_models::qwen35::Qwen35<B>,
    plan: &tt_models::quant::Plan,
) -> f64 {
    use burn::module::{Module, ModuleVisitor, Param};
    use tt_isa::format::TileFormat;
    use tt_models::quant::Format;
    struct Count<'a>(Vec<String>, &'a tt_models::quant::Plan, f64);
    impl<B: burn::tensor::backend::Backend> ModuleVisitor<B> for Count<'_> {
        fn enter_module(&mut self, name: &str, _: &str) {
            self.0.push(name.into());
        }
        fn exit_module(&mut self, _: &str, _: &str) {
            self.0.pop();
        }
        fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<B, D>>) {
            let format = match (D, self.1.format(&self.0.join("."))) {
                (2, Format::Bf16Stored | Format::Bf16) => TileFormat::BF16,
                (2, Format::Bfp8) => TileFormat::BFP8,
                (2, Format::Bfp4) => TileFormat::BFP4,
                (2, Format::Bfp2) => TileFormat::BFP2,
                _ => TileFormat::FP32,
            };
            let datum = format.data_bytes() as f64 / TileFormat::TILE_DATUMS as f64;
            self.2 += p.val().shape().num_elements() as f64 * datum;
        }
    }
    let mut c = Count(Vec::new(), plan, 0.0);
    m.visit(&mut c);
    c.2
}

fn ms(t: std::time::Duration) -> f64 {
    t.as_secs_f64() * 1e3
}

/// [`traced_generation`]'s device half, with the model on `B` while it is warmed up, captured
/// and validated; `suffix` names `B` in the rows (empty for `TtBackend`).
fn traced_generation_on<B: tt_models::generate::TracedBackend>(
    d: &burn_tt::TtDevice,
    run: &GenRun,
    suffix: &str,
) {
    use tt_models::generate::{generate_fixed, Shapes, TracedGenerator};
    let GenRun {
        name,
        config,
        max_len,
        buckets,
        new,
    } = run;
    let (name, max_len, new) = (name.as_str(), *max_len, *new);
    let prompt = |len: usize| gen_prompt(len, config.vocab);
    {
        let d = *d;
        let weights = quantized().map_or(name.to_string(), |(dir, _)| dir);
        let (m, _) = Llama::<B>::pretrained(config, &weights, Precision::F32, &d).unwrap();
        // What a decode step reads at least: every parameter once, in its stored format (counted
        // before fusing).
        let weight_bytes = weight_bytes(&m);
        // `q|k|v` and `gate|up` one product each (`Llama::fused`, bit for bit the unfused model;
        // `TT_GEN_FUSED=0` keeps them apart, a probe's).
        let fused = std::env::var("TT_GEN_FUSED").map_or(true, |v| v != "0");
        println!("BENCH {{\"kind\":\"conditions\",\"fused_projections\":{fused}}}");
        // The weights in the contract's formats (`TT_NUMERICS`, the performance contract by
        // default), or a probe's (`TT_WEIGHT_STORAGE`).
        let m = bench_model(m, fused);
        let t0 = Instant::now();
        // Decode steps attending to 64, 128, ... positions (`TT_GEN_STEPS`, "64,128,256"; empty
        // for the whole cache at every step).
        let mut shapes = Shapes::new(max_len, buckets);
        if let Ok(v) = std::env::var("TT_GEN_STEPS") {
            let steps: Vec<usize> = v
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().parse().unwrap())
                .collect();
            shapes = shapes.with_steps(&steps);
        }
        let g = match TracedGenerator::<_, B>::new(&m, &shapes, &d) {
            Ok(g) => g,
            Err(e) => {
                // A capture that does not fit fails the attachment for good: rerun with fewer.
                eprintln!("SKIP chunks {buckets:?} and the step do not capture together: {e} (set TT_GEN_BUCKETS)");
                return;
            }
        };
        let traces = format!(
            "chunks {buckets:?}, steps {:?}, {max_len}-position cache{suffix}",
            shapes.steps
        );
        report(
            &format!("{name} traced generation, build ({traces})"),
            "ms",
            "host",
            Stats::of([ms(t0.elapsed())]),
        );
        // Which block each product question chose in the build (roadmap Track 2 follow-up 1, H14).
        print_measured(&format!("{name} traced generation ({traces})"));
        // What the traces hold together: the program cache bounds which chunk sizes fit.
        for set in g.footprint().unwrap() {
            let (held, size) = set.cache_held_bytes();
            eprintln!("{traces}: program cache {held} of {size} bytes on the fullest unit");
            for (key, units) in &set.traces {
                let most = units
                    .iter()
                    .flatten()
                    .map(|u| u.program_bytes)
                    .max()
                    .unwrap_or(0);
                let gddr: u64 = units.iter().flatten().map(|u| u.gddr_bytes).sum();
                // What the streams hold: every entry is 32 bytes (`chunked`'s padding included), and
                // each `PAIR_CALL` names a reader and a writer section, each stored on its own.
                let real: u64 = units
                    .iter()
                    .flatten()
                    .map(|u| u.stream.entries as u64 * 32)
                    .sum();
                let sections: u64 = units
                    .iter()
                    .flatten()
                    .map(|u| {
                        2 * *u.stream.heads.get(&tt_isa::dm::op::PAIR_CALL).unwrap_or(&0) as u64
                    })
                    .sum();
                let unit_traces = units.iter().flatten().count();
                eprintln!(
                    "  {key}: at most {most} program bytes a unit, {gddr} stream bytes in all, \
                     {real} bytes of entries ({:.1}x), {sections} sections over {unit_traces} units \
                     ({:.0} bytes a section allocated)",
                    gddr as f64 / real.max(1) as f64,
                    gddr as f64 / (sections + unit_traces as u64).max(1) as f64,
                );
                report(
                    &format!("{name} traced generation, {key} entry bytes ({traces})"),
                    "bytes",
                    "count",
                    Stats::of([real as f64]),
                );
                report(
                    &format!("{name} traced generation, {key} stream bytes ({traces})"),
                    "bytes",
                    "count",
                    Stats::of([gddr as f64]),
                );
            }
            report(
                &format!("{name} traced generation, program cache held ({traces})"),
                "bytes",
                "count",
                Stats::of([held as f64]),
            );
            report(
                &format!("{name} traced generation, trace streams ({traces})"),
                "bytes",
                "count",
                Stats::of([set.gddr_bytes() as f64]),
            );
        }
        // Validation: the eager schedule on the card, bit for bit.
        let p = prompt(GEN_PROMPTS[0]);
        let want = generate_fixed(&m, &p, 4, &shapes, &d).unwrap();
        let got = g.generate(&p, 4).unwrap();
        assert_eq!(got.tokens, want.tokens, "tokens against the eager schedule");
        for (i, (a, b)) in got.logits.iter().zip(&want.logits).enumerate() {
            assert!(
                a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                "logits {i} against the eager schedule"
            );
        }
        for len in GEN_PROMPTS {
            let p = prompt(len);
            // Timed: each token chosen on the card, only the token read back
            // (`TracedGenerator::generate_tokens`); the logits path's tokens are the check.
            let want = g.generate(&p, new).unwrap().tokens;
            let (mut first, mut step, mut total) = (Vec::new(), Vec::new(), Vec::new());
            let (mut restored, mut mover_restored, mut restore_ms, mut restore_drain_ms) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            // A host stage's milliseconds, count and PCIe write calls so far (`HostStage::Restore`,
            // `RestoreDrain`, `RestoreQueue`).
            let stage = |name: &str| {
                burn_tt::host_stage_times(d)
                    .unwrap()
                    .into_iter()
                    .find(|(s, ..)| s == name)
                    .map_or([0.0; 3], |(_, ms, n, w)| [ms, n as f64, w as f64])
            };
            let stage_ms = |name: &str| stage(name)[0];
            let (mut restore_queue_ms, mut restore_calls, mut restore_writes) =
                (Vec::new(), Vec::new(), Vec::new());
            for i in 0..WARMUPS + SAMPLES {
                let r0 = burn_tt::probe_restored_bytes(d).unwrap();
                let (s0, sd0) = (stage("Restore"), stage_ms("RestoreDrain"));
                let sq0 = stage_ms("RestoreQueue");
                let t0 = Instant::now();
                let out = g.generate_tokens(&p, new).unwrap();
                let all = t0.elapsed();
                assert_eq!(out.tokens, want, "a run's tokens, against the logits path");
                if i >= WARMUPS {
                    first.push(ms(out.times[0]));
                    step.push(median_ms(&out.times[1..]));
                    total.push(ms(all));
                    let r1 = burn_tt::probe_restored_bytes(d).unwrap();
                    restored.push((r1.0 - r0.0) as f64);
                    mover_restored.push((r1.1 - r0.1) as f64);
                    let s1 = stage("Restore");
                    restore_ms.push(s1[0] - s0[0]);
                    restore_calls.push(s1[1] - s0[1]);
                    restore_writes.push(s1[2] - s0[2]);
                    restore_queue_ms.push(stage_ms("RestoreQueue") - sq0);
                    restore_drain_ms.push(stage_ms("RestoreDrain") - sd0);
                }
            }
            let key = format!("{name} generation, {len}-token prompt, {new} tokens ({traces})");
            // Program bytes the replays put back a generation: the traces' programs paged through
            // the units' caches when they do not fit together, by the host (`Session::restored_bytes`,
            // the card idle) and by the B movers from GDDR (`Session::mover_restored_bytes`).
            report(
                &format!("{key}, restored program bytes a generation, traced"),
                "bytes",
                "count",
                Stats::of(restored),
            );
            report(
                &format!("{key}, mover-restored program bytes a generation, traced"),
                "bytes",
                "count",
                Stats::of(mover_restored),
            );
            // The host's time putting them back, the card idle meanwhile, and the part of it spent
            // draining a unit first (H15, `docs/learnings/dataflow-compiler.md` §13).
            report(
                &format!("{key}, program restore a generation, traced"),
                "ms",
                "host",
                Stats::of(restore_ms),
            );
            report(
                &format!("{key}, program restore drains a generation, traced"),
                "ms",
                "host",
                Stats::of(restore_drain_ms),
            );
            report(
                &format!("{key}, program restore queueing a generation, traced"),
                "ms",
                "host",
                Stats::of(restore_queue_ms),
            );
            report(
                &format!("{key}, program restores (unit replays) a generation, traced"),
                "count",
                "count",
                Stats::of(restore_calls),
            );
            report(
                &format!("{key}, program restore PCIe write calls a generation, traced"),
                "count",
                "count",
                Stats::of(restore_writes),
            );
            let step_ms = median(&step);
            report(
                &format!("{key}, prefill, traced"),
                "tokens/s",
                "host",
                Stats::of([len as f64 * 1e3 / median(&first)]),
            );
            report(
                &format!("{key}, decode, traced"),
                "tokens/s",
                "host",
                Stats::of([1e3 / step_ms]),
            );
            // The F32 weights read a decode step, over its time: how near decode is to GDDR's bound.
            report(
                &format!("{key}, decode weight bandwidth, traced"),
                "GB/s",
                "host",
                Stats::of([weight_bytes / step_ms / 1e6]),
            );
            report(
                &format!("{key}, first token, traced"),
                "ms",
                "host",
                Stats::of(first),
            );
            report(
                &format!("{key}, decode step, traced"),
                "ms",
                "host",
                Stats::of(step),
            );
            report(
                &format!("{key}, total, traced"),
                "ms",
                "host",
                Stats::of(total),
            );
        }
    }
}

/// The weight stream's feasibility probe (`docs/guide/matmul.md`): what a decode step costs
/// with its weight stream made free, and what its ops cost under a stream. **Timing only**: under
/// the probe the products read no weights, so the tokens are not checked.
///
/// `TT_PROBE_STREAM` picks the mode, one a run (so `--profile` attributes one set of traces):
/// - `off`: today's step, as [`traced_generation`] times it;
/// - `skip`: products read no `B` and nothing prefetches ([`tt_kernels::tensor::probe_skip_weight_reads`]);
/// - `skip-bg:<units>`: as `skip`, with `<units>` units from [`tt_kernels::session::THIN_STREAM_UNITS`]
///   reading GDDR all step ([`tt_kernels::session::probe_background_stream`]), `TT_PROBE_BG_TILES`
///   tiles a unit a replay (default 16,384: ~68 MB, ~10 ms at ~7 GB/s a unit).
///
/// With `TT_PROBE_ATTENTION_SPLIT=1`, each head's attention runs as two halves of its positions on
/// two units with no exchange ([`tt_kernels::attention::probe_split`]; flash-decode's P0, timing only).
///
/// With `TT_PROBE_FREE_OPS` (comma-separated Burn op labels, e.g. `float_add,tt_silu_mul`), those
/// element-wise ops are left out, for any model ([`probe_free_ops`]): the step with them made free,
/// a fusion family's bound (H10, `docs/learnings/dataflow-compiler.md`).
/// Timing only.
///
/// With `TT_PROBE_UNORDER` (comma-separated op labels, e.g. `tt_silu_mul`), captures drop the
/// barriers on either side of those ops ([`tt_kernels::barriers::probe_unorder`]): each unit runs
/// on into them as soon as its own work before is done, the overlap H5's pipeline could take with
/// today's placement (F6.4). Timing only.
///
/// **Over two cards** (`TT_TOPOLOGY=tp:0,1`, `docs/guide/multi-card.md`), the
/// step is decomposed: after each prompt's timed generations, one more (untimed) runs with the
/// exchange meter armed ([`report_tp_meter`]: each exchange of one replay of the decode step, by
/// what made the gathered result, its bytes and its stages on the E1 counters); with
/// `TT_TP_EXCHANGES=none` every gather but the greedy pick's is the exchange op alone
/// (`burn_tt::tp::probe_no_exchanges`: the step's compute, the exchanges taken out in place;
/// **timing only**, the tokens wrong and not checked); and under `--profile` (`TT_PROFILE`), each
/// card's per-op device time of the step, the exchange ops (`tp gather: ...`, each card's wait for
/// the other's half) among them ([`report_tp_profile`]).
///
/// Every capture also prints its space report (`SPACE` lines, [`tt_kernels::session::probe_space_report`]):
/// what its ops take of a unit's `DATA`, the program cache and the stream. With `TT_PROBE_RESIDENCY=1`,
/// its residency plan too (`RESIDENCY` lines, [`tt_kernels::residency::probe_residency_plan`]: what
/// could stay in L1 between ops; `docs/guide/l1-residency.md`).
///
/// The model is `TT_GEN_MODEL` (default SmolLM2-1.7B-Instruct), over a `TT_GEN_MAX_LEN`-position
/// cache with the cache's default chunks (`Shapes::for_cache`, or the comma-separated
/// `TT_GEN_CHUNKS`); prompts of 32 and 256
/// tokens (or the comma-separated `TT_GEN_PROMPTS`), `TT_GEN_NEW` tokens each, each timed for its
/// prefill and its median decode step over `TT_GEN_SAMPLES` samples (default 9). Chunks attend to
/// the step lengths (or the comma-separated `TT_GEN_PREFIXES`, `none` for the whole cache).
/// NC's waits over one generation of `new` tokens from a `len`-token prompt
/// (`burn_tt::probe_nc_waits`), per decode step (the prompt's replays included): the units' mean
/// and the busiest unit's, in us at the profile mode's measured 1350 ticks/us.
fn report_nc_waits(waits: &[[u32; 8]], len: usize, new: usize) {
    let us = |c: f64| c / 1350.0 / new as f64;
    let names = ["fetch", "credits", "drain", "issue", "call", "B pump"];
    let busy: Vec<&[u32; 8]> = waits.iter().filter(|w| w.iter().any(|&c| c > 0)).collect();
    let mut line = format!(
        "NC waits, {len}-token prompt, {} units, us a step:",
        busy.len()
    );
    // The pump's issuing turns, a step, and the longest one, in us.
    let turns = busy.iter().map(|w| w[6]).max().unwrap_or(0);
    let longest = busy.iter().map(|w| w[7]).max().unwrap_or(0);
    line += &format!(
        " B pump turns max {} a step, longest {:.1} us;",
        turns as usize / new,
        longest as f64 / 1350.0
    );
    for (k, name) in names.iter().enumerate() {
        let sum: f64 = busy.iter().map(|w| w[k] as f64).sum();
        let max = busy.iter().map(|w| w[k]).max().unwrap_or(0) as f64;
        line += &format!(
            " {name} mean {:.1} max {:.1};",
            us(sum / busy.len().max(1) as f64),
            us(max)
        );
    }
    println!("{line}");
}

/// E1's counter rate on these cards (`silicon_bench_eth_hop`, run `1795960778`).
const E1_MHZ: f64 = 1350.0;

/// One replay of the decode step, exchange by exchange (`burn_tt::tp::probe_exchange_meter`,
/// `tt_kernels::mesh::meter`), summed by what made each gathered result (its label,
/// `tp gather: <made>[, read by <reader>]`) and by sender: exchanges, transfers, pieces and
/// bytes; on the sender's E1 the pieces' reads (NoC-in), the data and record latched (wire), the
/// rest of each transfer until its acknowledgement (flight, landing, NoC-out, signal, ack:
/// `remote`), the gaps between an exchange's transfers, and its whole span; on the receiver's
/// E1 landing, NoC-out and signal. All in us a step on each E1's own counter. A card's wait at
/// the exchange op is the profile mode's ([`report_tp_profile`]).
fn report_tp_meter(key: &str, meters: &[burn_tt::tp::TraceMeter]) {
    // Each decode step's trace (`Step(<len>)`, one a length the generation reached).
    let steps: Vec<_> = meters
        .iter()
        .filter(|m| m.trace.starts_with("Step("))
        .collect();
    if steps.is_empty() {
        println!("MEASURE {key}, tp exchanges: no step trace metered");
    }
    for step in steps {
        report_tp_step(&format!("{key}, {}", step.trace), step);
    }
}

/// [`report_tp_meter`]'s lines for one step trace's last metered replay.
fn report_tp_step(key: &str, step: &burn_tt::tp::TraceMeter) {
    let m = &step.last;
    let spans = m.spans();
    let us = |cycles: u64| cycles as f64 / E1_MHZ;
    println!(
        "MEASURE {key}, tp exchanges: {} exchanges, {} replays metered, numbered {}, \
         rings filled {:?} ({} events a ring at most: a filled ring's exchanges past it unrecorded)",
        spans.len(),
        step.replays,
        m.numbered(),
        m.filled,
        tt_isa::eth::mover::TRACE_EVENTS,
    );
    // Kinds in the order the step first makes them.
    let mut kinds: Vec<&str> = Vec::new();
    for x in &spans {
        if !kinds.contains(&x.record.label.as_str()) {
            kinds.push(&x.record.label);
        }
    }
    for s in 0..2 {
        let mut all = tt_kernels::mesh::Stages::default();
        let (mut bytes, mut recorded, mut idle) = (0u64, 0usize, 0u64);
        for kind in &kinds {
            let of: Vec<_> = spans.iter().filter(|x| x.record.label == *kind).collect();
            let n = of.len();
            let transfers: u32 = of.iter().map(|x| x.record.transfers[s]).sum();
            let pieces: u32 = of.iter().map(|x| x.record.pieces[s]).sum();
            let b: u64 = of.iter().map(|x| x.record.bytes[s]).sum();
            let got: Vec<tt_kernels::mesh::Stages> =
                of.iter().filter_map(|x| x.stages[s]).collect();
            let mut t = tt_kernels::mesh::Stages::default();
            for g in &got {
                t.noc_in += g.noc_in;
                t.wire += g.wire;
                t.remote += g.remote;
                t.landing += g.landing;
                t.noc_out += g.noc_out;
                t.signal += g.signal;
                t.gaps += g.gaps;
                t.span += g.span;
                idle += g.idle_before.unwrap_or(0);
            }
            for (a, x) in [
                (&mut all.noc_in, t.noc_in),
                (&mut all.wire, t.wire),
                (&mut all.remote, t.remote),
                (&mut all.landing, t.landing),
                (&mut all.noc_out, t.noc_out),
                (&mut all.signal, t.signal),
                (&mut all.gaps, t.gaps),
                (&mut all.span, t.span),
            ] {
                *a += x;
            }
            bytes += b;
            recorded += got.len();
            let gbps = |cycles: u64| match cycles {
                0 => 0.0,
                c => b as f64 / us(c) / 1e3,
            };
            println!(
                "MEASURE {key}, tp exchanges, card {s} sends, {kind}: {n} exchanges ({} recorded), \
                 {transfers} transfers, {pieces} pieces, {:.1} KiB; us a step: span {:.1} \
                 ({:.1} each, {:.2} GB/s) = NoC-in {:.1} + wire {:.1} + remote {:.1} + gaps {:.1}; \
                 receiver: landing {:.1}, NoC-out {:.1}, signal and ack {:.1}",
                got.len(),
                b as f64 / 1024.0,
                us(t.span),
                us(t.span) / got.len().max(1) as f64,
                gbps(t.span),
                us(t.noc_in),
                us(t.wire),
                us(t.remote),
                us(t.gaps),
                us(t.landing),
                us(t.noc_out),
                us(t.signal),
            );
        }
        println!(
            "MEASURE {key}, tp exchanges, card {s} sends, all: {} exchanges ({recorded} \
             recorded), {:.1} KiB; us a step: span {:.1} = NoC-in {:.1} + wire {:.1} + remote \
             {:.1} + gaps {:.1}; receiver: landing {:.1}, NoC-out {:.1}, signal and ack {:.1}; \
             sender idle between exchanges {:.1}",
            spans.len(),
            bytes as f64 / 1024.0,
            us(all.span),
            us(all.noc_in),
            us(all.wire),
            us(all.remote),
            us(all.gaps),
            us(all.landing),
            us(all.noc_out),
            us(all.signal),
            us(idle),
        );
    }
}

/// Each card's per-op device time of the decode step in the profile mode (medians over the
/// replays that stamped each op), summed by label: the `top` labels, every `tp gather: ...`
/// label (the exchange op: its card's bell to the other card's half arriving, plus the op), and
/// the step's sum.
fn report_tp_profile(key: &str, profiles: &[burn_tt::profile::Profile]) {
    const TOP: usize = 12;
    for (c, p) in profiles.iter().enumerate() {
        let step = p
            .names
            .iter()
            .filter(|(_, n)| n.starts_with("Step("))
            .filter_map(|(id, n)| p.device.traces.get(id).map(|t| (n, t)))
            .max_by_key(|(_, t)| t.replays);
        let Some((name, t)) = step else {
            println!("MEASURE {key}, profile card {c}: no step trace profiled");
            continue;
        };
        let mut by: std::collections::BTreeMap<&str, (usize, u64)> = Default::default();
        for (info, m) in t.ops.iter().zip(t.medians()) {
            let e = by.entry(info.label).or_default();
            e.0 += 1;
            e.1 += m.map_or(0, |m| m.span);
        }
        let us = |ticks: u64| ticks as f64 / p.device.ticks_per_us;
        let total: u64 = by.values().map(|v| v.1).sum();
        let mut rows: Vec<(&str, (usize, u64))> = by.into_iter().collect();
        rows.sort_by_key(|(_, v)| std::cmp::Reverse(v.1));
        println!(
            "MEASURE {key}, profile card {c}, {name}: {} ops, {:.1} us a step summed ({} replays)",
            t.ops.len(),
            us(total),
            t.replays
        );
        for (i, (label, (n, ticks))) in rows.iter().enumerate() {
            if i < TOP || label.starts_with("tp gather") {
                let label = if label.is_empty() {
                    "(unlabelled)"
                } else {
                    label
                };
                println!(
                    "MEASURE {key}, profile card {c}, {name}, {label}: {n} ops, {:.1} us a step",
                    us(*ticks)
                );
            }
        }
    }
}

#[test]
#[ignore = "a probe: cargo xtask bench --filter silicon_bench_models::traced_generation_stream_ceiling"]
fn traced_generation_stream_ceiling() {
    use tt_kernels::session::{
        probe_background_stream, probe_space_report, ProbeBackground, THIN_STREAM_UNITS,
    };
    use tt_kernels::tensor::probe_skip_weight_reads;
    use tt_models::generate::{Shapes, TracedGenerator};
    let env = |key: &str, default: usize| -> usize {
        std::env::var(key)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let mode = std::env::var("TT_PROBE_STREAM").unwrap_or_else(|_| "off".into());
    let background = match mode.as_str() {
        "off" | "skip" => None,
        m => {
            let units = m
                .strip_prefix("skip-bg:")
                .and_then(|u| u.parse().ok())
                .unwrap_or_else(|| panic!("TT_PROBE_STREAM={m}: off, skip or skip-bg:<units>"));
            Some(ProbeBackground {
                first: THIN_STREAM_UNITS,
                units,
                tiles_per_unit: env("TT_PROBE_BG_TILES", 16_384),
            })
        }
    };
    let name = std::env::var("TT_GEN_MODEL").unwrap_or_else(|_| "smollm2-1.7b-instruct".into());
    let config = match name.as_str() {
        "smollm2-135m" => SMOLLM2_135M,
        "smollm2-1.7b-instruct" => SMOLLM2_1_7B_INSTRUCT,
        other => panic!("TT_GEN_MODEL={other}: smollm2-135m or smollm2-1.7b-instruct"),
    };
    let (max_len, new) = (env("TT_GEN_MAX_LEN", 512), env("TT_GEN_NEW", 64));
    probe_skip_weight_reads(mode != "off");
    // The bound on sharing attention's batched products' `A` reads (`roadmap.md`, "F4b's
    // leftovers"): their `A` gathers skipped, the products wrong.
    // `TT_PROBE_BATCHED_A=1` skips every `A` read, `rereads` only those past each row strip's
    // first column block (what a pull could save).
    let batched_a = std::env::var("TT_PROBE_BATCHED_A").unwrap_or_default();
    tt_kernels::tensor::probe_skip_batched_a_reads(batched_a == "1");
    tt_kernels::tensor::probe_skip_batched_a_rereads(batched_a == "rereads");
    // The bound on a narrower KV cache (`roadmap.md`, "A BF16 KV cache"): `TT_PROBE_BATCHED_B=1`
    // skips the batched products' `B` reads, attention's keys and values past `attention_rows`'
    // lengths, the products wrong.
    let batched_b = std::env::var("TT_PROBE_BATCHED_B").is_ok_and(|v| v == "1");
    tt_kernels::tensor::probe_skip_batched_b_reads(batched_b);
    probe_background_stream(background);
    // `TT_PROBE_CONTIGUOUS_B=<entry bytes>`: each one-row product's weight stream read from a
    // contiguous scratch in entries of that size, under B's own cap (`TT_IN_FLIGHT_CAP`), its
    // products wrong (`tt_kernels::tensor::probe_contiguous_b`, `docs/guide/matmul.md`).
    let contiguous: Option<u32> = std::env::var("TT_PROBE_CONTIGUOUS_B")
        .ok()
        .filter(|v| v != "off")
        .map(|v| {
            v.parse()
                .unwrap_or_else(|_| panic!("TT_PROBE_CONTIGUOUS_B={v}: off or an entry's bytes"))
        });
    tt_kernels::tensor::probe_contiguous_b(contiguous);
    // `TT_PROBE_DEAL=even|<file>`: X10's probe, each one-row product's in-span columns dealt over
    // its prefetching units too, evenly or by the file's per-unit weights (whitespace-separated,
    // by unit index), over the session's own choice (`TT_EVEN_DEAL`, even by default); bit for bit
    // (`tt_kernels::tensor::probe_deal`, `docs/guide/matmul.md`).
    let deal: Option<Vec<u32>> = std::env::var("TT_PROBE_DEAL")
        .ok()
        .filter(|v| v != "off")
        .map(|v| match v.as_str() {
            "even" => Vec::new(),
            path => std::fs::read_to_string(path)
                .unwrap_or_else(|e| panic!("TT_PROBE_DEAL={path}: {e}"))
                .split_whitespace()
                .map(|w| {
                    w.parse()
                        .unwrap_or_else(|_| panic!("TT_PROBE_DEAL={path}: `{w}` is no weight"))
                })
                .collect(),
        });
    tt_kernels::tensor::probe_deal(deal);
    probe_space_report(true);
    let split = std::env::var("TT_PROBE_ATTENTION_SPLIT").is_ok_and(|v| v == "1");
    tt_kernels::attention::probe_split(split);
    // The labels outlive the run: the probe holds them process-wide.
    let unordered: Vec<&'static str> = std::env::var("TT_PROBE_UNORDER").map_or(Vec::new(), |v| {
        v.split(',')
            .map(|l| &*Box::leak(l.trim().to_string().into_boxed_str()))
            .collect()
    });
    tt_kernels::barriers::probe_unorder(&unordered);
    let free_ops = probe_free_ops();
    let mut dropped: Vec<String> = unordered.iter().map(|l| format!("{l} unordered")).collect();
    if let Ok(ops) = std::env::var("TT_PROBE_FREE_OPS") {
        dropped.extend(
            ops.split(',')
                .map(|l| l.trim().to_string())
                .filter(|l| !l.is_empty()),
        );
    }
    let tag = if dropped.is_empty() {
        mode.clone()
    } else {
        format!("{mode}, {} free", dropped.join("+"))
    };
    let tag = match batched_a.as_str() {
        "1" => format!("{tag}, batched A skipped"),
        "rereads" => format!("{tag}, batched A re-reads skipped"),
        _ => tag,
    };
    let tag = match batched_b {
        true => format!("{tag}, batched B skipped"),
        false => tag,
    };
    let tag = match contiguous {
        Some(entry) => format!("{tag}, contiguous B in {entry}-byte reads"),
        None => tag,
    };
    let residency = std::env::var("TT_PROBE_RESIDENCY").is_ok_and(|v| v == "1");
    let nc_waits = std::env::var("TT_PROBE_NC_WAITS").is_ok_and(|v| v == "1");
    tt_kernels::residency::probe_residency_plan(residency);
    // Over two cards: the step's meter (`TT_TOPOLOGY=tp:<a>,<b>`), and its compute alone
    // (`TT_TP_EXCHANGES=none`, read by the engine; timing only).
    let tp = std::env::var("TT_TOPOLOGY").is_ok_and(|v| v.starts_with("tp"));
    let no_exchanges = std::env::var("TT_TP_EXCHANGES").is_ok_and(|v| v == "none");
    let tag = match no_exchanges {
        true => format!("{tag}, no exchanges (timing only)"),
        false => tag,
    };
    // The Megatron layout's one-card oracle, named in the keys.
    let tag = match std::env::var("TT_ROW_PARALLEL").as_deref() {
        Ok("halves") => format!("{tag}, row-parallel halves"),
        _ => tag,
    };
    with_device(bench_config(), |d| {
        conditions(card());
        println!(
            "BENCH {{\"kind\":\"conditions\",\"probe_stream\":\"{mode}\",\"attention_split\":{split},\"batched_a_skipped\":\"{batched_a}\",\"free\":\"{}\",\"contiguous_b\":{},\"in_flight_cap\":\"{}\",\"stream_cap_bf16\":\"{}\"}}",
            dropped.join(","),
            contiguous.unwrap_or(0),
            std::env::var("TT_IN_FLIGHT_CAP").unwrap_or_default(),
            std::env::var("TT_STREAM_CAP_BF16").unwrap_or_default(),
        );
        let weights = quantized().map_or(name.clone(), |(dir, _)| dir);
        let (m, _) =
            Llama::<burn_tt::Tt>::pretrained(&config, &weights, Precision::F32, &d).unwrap();
        let m = bench_model(m, true);
        // `TT_GEN_PROGRAM_LOG=<file>`: every unit's program cache calls through the builds and the
        // generations, one `unit<TAB>event` a line (`tt_kernels::program_cache::Event`): what
        // placed, evicted and refused each program.
        let program_log = std::env::var("TT_GEN_PROGRAM_LOG").ok();
        if program_log.is_some() {
            burn_tt::probe_program_log(d, true).unwrap();
        }
        // Written at the end, and where a build fails (the refusal, with what led to it).
        let write_log = || {
            let Some(path) = &program_log else {
                return;
            };
            use std::fmt::Write as _;
            let mut out = String::new();
            for (u, events) in burn_tt::probe_program_log(d, false)
                .unwrap()
                .iter()
                .enumerate()
            {
                for e in events {
                    let _ = writeln!(out, "{u}\t{}", e.line());
                }
            }
            std::fs::write(path, out).unwrap();
            println!("PROGRAM LOG written to {path}");
        };
        // The chunk sizes a prompt is fed in (`TT_GEN_CHUNKS`; default the cache's,
        // `Shapes::for_cache`).
        let chunks: Vec<usize> = std::env::var("TT_GEN_CHUNKS").map_or_else(
            |_| Shapes::for_cache(max_len).chunks,
            |v| v.split(',').map(|n| n.trim().parse().unwrap()).collect(),
        );
        // The lengths a chunk attends to (`TT_GEN_PREFIXES`, comma-separated; `none` for the
        // whole cache; `docs/guide/attention.md`; default the step lengths).
        let shapes = match std::env::var("TT_GEN_PREFIXES").as_deref() {
            Ok("none") => Shapes::new(max_len, &chunks).with_prefixes(&[]),
            Ok(v) => Shapes::new(max_len, &chunks).with_prefixes(
                &v.split(',')
                    .map(|n| n.trim().parse().unwrap())
                    .collect::<Vec<usize>>(),
            ),
            Err(_) => Shapes::new(max_len, &chunks),
        };
        // The build, and a second one (with residency on, its plans cached: one capture a trace;
        // `docs/guide/l1-residency.md`).
        let build = |what: &str| {
            let t = std::time::Instant::now();
            let g = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                TracedGenerator::<_, burn_tt::Tt>::new(&m, &shapes, &d)
                    .unwrap_or_else(|e| panic!("{e}"))
            }))
            .unwrap_or_else(|p| {
                write_log();
                std::panic::resume_unwind(p)
            });
            report(
                &format!("{name} stream ceiling ({tag}), {what} build"),
                "ms",
                "host",
                Stats::of(vec![t.elapsed().as_secs_f64() * 1e3]),
            );
            // What the weights, the cache and the traces leave of GDDR (`docs/guide/l1-residency.md`).
            let (fullest, all) = burn_tt::gddr_free_bytes(d).unwrap();
            report(
                &format!("{name} stream ceiling ({tag}), {what} build, GDDR free"),
                "GB",
                "host",
                Stats::of([all as f64 / 1e9]),
            );
            report(
                &format!(
                    "{name} stream ceiling ({tag}), {what} build, GDDR free on the fullest channel"
                ),
                "GB",
                "host",
                Stats::of([fullest as f64 / 1e9]),
            );
            g
        };
        drop(build("first"));
        let g = build("second");
        // Which block each product question chose in the builds (roadmap Track 2 follow-up 1, H14).
        print_measured(&format!("{name} stream ceiling ({tag})"));
        let prompts: Vec<usize> = std::env::var("TT_GEN_PROMPTS").map_or(vec![32, 256], |v| {
            v.split(',').map(|n| n.trim().parse().unwrap()).collect()
        });
        // A long prompt's prefill takes tens of seconds a sample: `TT_GEN_SAMPLES` takes fewer.
        let samples = env("TT_GEN_SAMPLES", SAMPLES);
        for len in prompts {
            let p = gen_prompt(len, config.vocab);
            let (mut prefill, mut step, mut restored) = (Vec::new(), Vec::new(), Vec::new());
            // Every generation's tokens, against the first's: a schedule that changes them fails
            // here, and the digest compares runs (a probe against its baseline) bit for bit.
            let mut first: Option<Vec<i32>> = None;
            for i in 0..WARMUPS + samples {
                let r0 = burn_tt::probe_restored_bytes(d).unwrap();
                // With `TT_PROBE_NC_WAITS=1`, NC's waits over one measured generation (firmware
                // built with the profile feature): what B's waits for its writer are made of.
                let nc_waits = nc_waits && i == WARMUPS;
                if nc_waits {
                    burn_tt::probe_nc_waits(d).unwrap();
                }
                let out = g.generate_tokens(&p, new).unwrap();
                if nc_waits {
                    report_nc_waits(&burn_tt::probe_nc_waits(d).unwrap(), len, new);
                }
                // Not under the free-op probe: a freed norm's tail is storage no op writes, so its
                // tokens can change from one generation to the next (timing only); nor with the
                // exchanges taken out (each card keeps stale columns).
                match &first {
                    None => first = Some(out.tokens.clone()),
                    Some(t) if free_ops.is_empty() && !no_exchanges => {
                        assert_eq!(&out.tokens, t, "{len}-token prompt, generation {i}")
                    }
                    Some(_) => {}
                }
                if i >= WARMUPS {
                    prefill.push(ms(out.times[0]));
                    step.push(median_ms(&out.times[1..]));
                    // Program bytes the generation's replays put back (host and B movers): what
                    // the traces' layout in the program caches costs it.
                    let r1 = burn_tt::probe_restored_bytes(d).unwrap();
                    restored.push((r1.0 - r0.0 + r1.1 - r0.1) as f64);
                }
            }
            let tokens = first.unwrap_or_default();
            // FNV-1a over the tokens' bytes.
            let digest = tokens
                .iter()
                .flat_map(|t| t.to_le_bytes())
                .fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
                    (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
                });
            println!(
                "TOKENS {name} ({tag}), {len}-token prompt: {} tokens, digest {digest:016x}, first {:?}",
                tokens.len(),
                &tokens[..tokens.len().min(8)]
            );
            // The prompt's chunks and the first token read back (`generate_tokens`' first time).
            report(
                &format!("{name} stream ceiling ({tag}), {len}-token prompt, prefill"),
                "ms",
                "host",
                Stats::of(prefill.clone()),
            );
            report(
                &format!("{name} stream ceiling ({tag}), {len}-token prompt, prefill rate"),
                "tokens/s",
                "host",
                Stats::of([len as f64 * 1e3 / median(&prefill)]),
            );
            report(
                &format!("{name} stream ceiling ({tag}), {len}-token prompt, decode step"),
                "ms",
                "host",
                Stats::of(step),
            );
            report(
                &format!(
                    "{name} stream ceiling ({tag}), {len}-token prompt, restored program bytes"
                ),
                "bytes",
                "host",
                Stats::of(restored),
            );
            // One more generation, untimed, with the exchange meter armed: one replay of the
            // decode step decomposed exchange by exchange.
            if tp {
                burn_tt::tp::probe_exchange_meter(d, true).unwrap();
                let out = g.generate_tokens(&p, new);
                let meters = burn_tt::tp::probe_exchange_meter(d, false).unwrap();
                out.unwrap();
                report_tp_meter(&format!("{name} ({tag}), {len}-token prompt"), &meters);
            }
        }
        if tp && std::env::var_os("TT_PROFILE").is_some() {
            report_tp_profile(
                &format!("{name} ({tag})"),
                &burn_tt::profile::profile_reports(d).unwrap(),
            );
        }
        write_log();
        // In the device's process (a fork), where the probe counted.
        if contiguous.is_some() {
            let [moved, ahead] = tt_kernels::tensor::probe_contiguous_b_bytes();
            println!(
                "CONTIGUOUS B: {:.1} GB moved to contiguous reads, {:.1} GB left read ahead ({:.1}%)",
                moved as f64 / 1e9,
                ahead as f64 / 1e9,
                100.0 * ahead as f64 / (moved + ahead).max(1) as f64
            );
        }
        probe_free_ops_report(&free_ops);
    });
    tt_kernels::tensor::probe_contiguous_b(None);
    tt_kernels::tensor::probe_deal(None);
    probe_skip_weight_reads(false);
    tt_kernels::tensor::probe_skip_batched_a_reads(false);
    tt_kernels::tensor::probe_skip_batched_a_rereads(false);
    tt_kernels::tensor::probe_skip_batched_b_reads(false);
    probe_background_stream(None);
    probe_space_report(false);
    probe_free_ops_done();
    tt_kernels::barriers::probe_unorder(&[]);
    tt_kernels::residency::probe_residency_plan(false);
}

/// Qwen3.5-4B's traced generation (`tt_models::qwen35::HybridCache`, gate `step263_qwen35_traced`):
/// the model of `step260_qwen35` with its matrices stored BF16 (the 1.7B's shipped
/// configuration), on `burn_tt::Tt` (`TT_GEN_FUSION=0`: `TtBackend`), a `TT_GEN_MAX_LEN`-position
/// cache (default 512), chunks of `TT_GEN_CHUNKS` (default 16) attending to the whole cache, decode
/// steps attending to 64, 128, ... positions. Prompts of `TT_GEN_PROMPTS` tokens (default 32 and
/// 256), `TT_GEN_NEW` tokens each (default 32), `TT_GEN_SAMPLES` timed generations (default 3).
///
/// Reported: the build, the program cache the traces hold, each trace's ops, and for each prompt
/// the prefill (`generate_tokens`' first time) and the median decode step, with the bytes a step
/// reads at least over its time: every matrix in BF16 and the tied head's F32 table.
///
/// Validated outside the timing: the 32-token prompt's first 3 tokens bit for bit against the eager
/// fixed-shape schedule on the card, and every timed run's tokens against the logits path's.
#[test]
#[ignore = "a benchmark: cargo xtask bench --filter silicon_bench_models::qwen35_traced_generation"]
fn qwen35_traced_generation() {
    if std::env::var("TT_GEN_FUSION").is_ok_and(|v| v == "0") {
        qwen35_traced_generation_on::<TtBackend>(" on TtBackend");
    } else {
        qwen35_traced_generation_on::<burn_tt::Tt>("");
    }
}

fn qwen35_traced_generation_on<B: tt_models::generate::TracedBackend>(suffix: &str) {
    let free = probe_free_ops();
    let suffix = &format!("{suffix}{free}");
    qwen35_traced_generation_in::<B>(suffix);
    probe_free_ops_done();
}

fn qwen35_traced_generation_in<B: tt_models::generate::TracedBackend>(suffix: &str) {
    use tt_models::generate::{generate_fixed, Shapes, TracedGenerator};
    use tt_models::qwen35::{Qwen35, QWEN3_5_4B};
    let env = |key: &str, default: &str| std::env::var(key).unwrap_or_else(|_| default.into());
    let list = |v: String| -> Vec<usize> {
        v.split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().parse().unwrap())
            .collect()
    };
    let max_len: usize = env("TT_GEN_MAX_LEN", "512").parse().unwrap();
    let chunks = list(env("TT_GEN_CHUNKS", "16"));
    let prompts = list(env("TT_GEN_PROMPTS", "32,256"));
    let new: usize = env("TT_GEN_NEW", "32").parse().unwrap();
    let samples: usize = env("TT_GEN_SAMPLES", "3").parse().unwrap();
    let name = "qwen3.5-4b";
    // Every tile, as the 1.7B's numbers are taken (`TT_TILES=all`), unless `TT_TILES` says
    // otherwise.
    let config = Config {
        tiles: std::env::var_os("TT_TILES")
            .is_none()
            .then_some(burn_tt::TileChoice::All),
        ..contract_config()
    };
    with_device(config, |d| {
        conditions(card());
        // The contract's weights (`TT_NUMERICS`, the performance contract by default); the tied
        // head is the BF16 table its lookup reads, under both (`Qwen35::for_inference`, since
        // 2026-11-12; the F32 table before).
        let (numerics, options) = bench_contract();
        println!(
            "BENCH {{\"kind\":\"conditions\",\"numerics\":\"{}\",\"mlp_bfp4\":{},\"head\":\"bf16 table\"}}",
            numerics.name(),
            options.mlp_bfp4
        );
        let (m, _) = Qwen35::<B>::qwen3_5_4b(QWEN3_5_4B.layers, Precision::F32, &d).unwrap();
        // What a step reads at least: every matrix once in its stored format, the tied head's BF16
        // table once.
        let step_bytes =
            qwen_step_bytes(&m, &tt_models::quant::Plan::for_numerics(numerics, options));
        let m = m.for_inference(numerics, options);
        let shapes = Shapes::new(max_len, &chunks).with_prefixes(&[]);
        let traces = format!(
            "chunks {chunks:?}, steps {:?}, {max_len}-position cache{suffix}",
            shapes.steps
        );
        let t0 = Instant::now();
        let g = TracedGenerator::<_, B>::new(&m, &shapes, &d).unwrap_or_else(|e| panic!("{e}"));
        report(
            &format!("{name} traced generation, build ({traces})"),
            "ms",
            "host",
            Stats::of([ms(t0.elapsed())]),
        );
        // Which block each product question chose in the build (roadmap Track 2 follow-up 1, H14).
        print_measured(&format!("{name} traced generation ({traces})"));
        for set in g.footprint().unwrap() {
            let (held, size) = set.cache_held_bytes();
            eprintln!("{traces}: program cache {held} of {size} bytes on the fullest unit");
            report(
                &format!("{name} traced generation, program cache held ({traces})"),
                "bytes",
                "count",
                Stats::of([held as f64]),
            );
        }
        for (key, ops) in g.trace_ops().unwrap() {
            // The ops by the Burn op that queued each, most first.
            let mut by: std::collections::BTreeMap<String, usize> = Default::default();
            for o in &ops {
                *by.entry(format!("{} ({})", o.label, o.what)).or_default() += 1;
            }
            let mut by: Vec<_> = by.into_iter().collect();
            by.sort_by_key(|e| std::cmp::Reverse(e.1));
            let barriers = ops.iter().filter(|o| o.barrier).count();
            eprintln!("{key}: {} ops, {barriers} barriers; by label:", ops.len());
            for (label, n) in by.iter().take(40) {
                eprintln!("  {n:>6}  {label}");
            }
            report(
                &format!("{name} traced generation, {key} ops ({traces})"),
                "ops",
                "count",
                Stats::of([ops.len() as f64]),
            );
        }
        let prompt = |len: usize| gen_prompt(len, QWEN3_5_4B.vocab);
        // Validation: the eager schedule on the card, bit for bit.
        let p = prompt(32);
        let want = generate_fixed(&m, &p, 3, &shapes, &d).unwrap();
        let got = g.generate(&p, 3).unwrap();
        assert_eq!(got.tokens, want.tokens, "tokens against the eager schedule");
        for (i, (a, b)) in got.logits.iter().zip(&want.logits).enumerate() {
            assert!(
                a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                "logits {i} against the eager schedule"
            );
        }
        for len in prompts {
            let p = prompt(len);
            let want = g.generate(&p, new).unwrap().tokens;
            let (mut first, mut step) = (Vec::new(), Vec::new());
            for i in 0..WARMUPS.min(samples) + samples {
                let out = g.generate_tokens(&p, new).unwrap();
                assert_eq!(out.tokens, want, "a run's tokens, against the logits path");
                if i >= WARMUPS.min(samples) {
                    first.push(ms(out.times[0]));
                    step.push(median_ms(&out.times[1..]));
                }
            }
            let key = format!("{name} generation, {len}-token prompt, {new} tokens ({traces})");
            let step_ms = median(&step);
            report(
                &format!("{key}, prefill, traced"),
                "ms",
                "host",
                Stats::of(first),
            );
            report(
                &format!("{key}, decode step, traced"),
                "ms",
                "host",
                Stats::of(step),
            );
            report(
                &format!("{key}, decode, traced"),
                "tokens/s",
                "host",
                Stats::of([1e3 / step_ms]),
            );
            report(
                &format!("{key}, decode weight bandwidth, traced"),
                "GB/s",
                "host",
                Stats::of([step_bytes / step_ms / 1e6]),
            );
        }
        probe_free_ops_report(suffix);
    });
}

/// Inkling 2 Mini's decode step on `Tt` (performance contract, BFP4 experts, every tile), as
/// `step278_inkling`'s gate times it but with no agreement asserted, so that
/// [`probe_free_ops`] (`TT_PROBE_FREE_OPS`) can leave ops out (review G2.0). Traces built as the
/// gate builds them (`Shapes::new(64, &[8])`, capture reuse on); then `TT_GEN_SAMPLES` greedy
/// runs (default 3) of 32 tokens from its first prompt, every step past each run's first timed.
/// `TT_PROBE_STREAM=skip` makes the weight stream free (timing only, as
/// [`traced_generation_stream_ceiling`]); over two cards one more, untimed run meters each
/// exchange ([`report_tp_meter`]). The startup report (with `TT_PROBE_TRACE_DIGEST=1`, each
/// trace's digest, and each mesh trace's exchange list against what it fits) goes to stderr.
/// `TT_SPACE_REPORT=1` prints each capture's space report too (`SPACE` lines,
/// [`tt_kernels::session::probe_space_report`]), as `step224` does: the stall dossier's L1 and
/// program-cache audit. `TT_GEN_LAYERS=n` screens the first n layers (1 to 6) by kind
/// ([`tt_tests::layer_screen`]).
#[test]
#[ignore = "a benchmark: cargo xtask bench --filter silicon_bench_models"]
fn inkling_traced_generation() {
    use tt_models::generate::{Shapes, TracedGenerator};
    use tt_models::inkling::{Inkling, INKLING_2_MINI};
    use tt_models::prompt_sets::inkling_2_mini::CASES;
    use tt_models::quant::Format;
    let samples: usize = std::env::var("TT_GEN_SAMPLES").map_or(3, |v| v.parse().unwrap());
    let free = probe_free_ops();
    // `TT_INKLING_EXPERTS=bfp8`: BFP8 experts (default BFP4). On a tensor-parallel device
    // (`TT_TOPOLOGY=tp:0,1`) the experts are dealt by expert in two halves
    // (`docs/guide/multi-card.md`); BFP8 fits only so.
    let experts = match std::env::var("TT_INKLING_EXPERTS").as_deref() {
        Ok("bfp8") => Format::Bfp8,
        _ => Format::Bfp4,
    };
    with_device(bench_config(), |d| {
        conditions(card());
        let tp = burn_tt::tp::cards_of(&burn_tensor::Tensor::<burn_tt::Tt, 1>::zeros([1], &d)) > 1;
        // `TT_GEN_LAYERS=n`: the first n layers (at most the six before the loop, the sixth a full
        // one), at prefixes that give ms a layer by kind (`tt_tests::layer_screen`).
        let kind = |layer: usize| match INKLING_2_MINI.is_full(layer) {
            true => "full-attention",
            false => "sliding",
        };
        let full = INKLING_2_MINI
            .visits()
            .iter()
            .filter(|v| INKLING_2_MINI.is_full(v.layer))
            .count();
        let mut screen = tt_tests::layer_screen::LayerScreen::from_env(
            (0..INKLING_2_MINI.loop_start).map(kind).collect(),
            vec![
                ("full-attention", full),
                ("sliding", INKLING_2_MINI.visits().len() - full),
            ],
            INKLING_2_MINI.layers,
        );
        let mut screened = String::new();
        for layers in screen.prefixes() {
            let config = tt_models::inkling::InklingConfig {
                expert_halves: tp,
                layers,
                ..INKLING_2_MINI
            };
            let (model, _) = Inkling::<burn_tt::Tt>::pretrained_for_inference(
                &config,
                burn_tt::Numerics::Performance,
                experts,
                &d,
            )
            .unwrap();
            let model = model.place_experts_if_halves().unwrap();
            burn_tt::set_capture_reuse(d, true).unwrap();
            if std::env::var("TT_SPACE_REPORT").as_deref() == Ok("1") {
                tt_kernels::session::probe_space_report(true);
            }
            // `TT_CHAIN_FUSION=0`: element-wise graphs not fused (G2.1's A/B in one build).
            let chains = match std::env::var("TT_CHAIN_FUSION").as_deref() {
                Ok("0") => ", chain fusion off",
                _ => "",
            };
            let cards = if tp { ", two cards" } else { "" };
            // `TT_PROBE_STREAM=skip`: products with a packed `A` read no `B` (the routed experts'
            // indexed gathers included: their `GATHER`s are dropped before they are routed) and
            // nothing prefetches, the step with its weight stream made free. Timing only.
            let skip = match std::env::var("TT_PROBE_STREAM").as_deref() {
                Err(_) | Ok("off") => false,
                Ok("skip") => true,
                Ok(m) => panic!("TT_PROBE_STREAM={m}: off or skip"),
            };
            tt_kernels::tensor::probe_skip_weight_reads(skip);
            let skipped = if skip {
                ", weights skipped (timing only)"
            } else {
                ""
            };
            screened = format!("inkling-2-mini, {experts:?} experts{cards}{free}{chains}{skipped}");
            let name = format!("{screened}{}", screen.suffix(layers));
            burn_tt::reset_fusion_counters();
            let t0 = Instant::now();
            // The shapes (defaults: a 64-position cache, chunks of 8 attending to all of it, steps
            // the cache's): `TT_GEN_MAX_LEN`, `TT_GEN_CHUNKS`, `TT_GEN_STEPS` and `TT_GEN_PREFIXES`
            // (comma lists; the cache's length is added to the last two), for long prompts.
            let list = |k: &str, default: &[usize]| -> Vec<usize> {
                std::env::var(k).map_or(default.to_vec(), |v| {
                    v.split(',')
                        .filter(|s| !s.is_empty())
                        .map(|s| s.parse().unwrap())
                        .collect()
                })
            };
            let max_len: usize = std::env::var("TT_GEN_MAX_LEN").map_or(64, |v| v.parse().unwrap());
            let mut shapes = Shapes::new(max_len, &list("TT_GEN_CHUNKS", &[8]))
                .with_prefixes(&list("TT_GEN_PREFIXES", &[]));
            if std::env::var("TT_GEN_STEPS").is_ok() {
                shapes = shapes.with_steps(&list("TT_GEN_STEPS", &[]));
            }
            eprintln!("shapes: {shapes:?}");
            let g = TracedGenerator::new(&model, &shapes, &d).unwrap_or_else(|e| panic!("{e}"));
            report(
                &format!("{name}, build"),
                "ms",
                "host",
                Stats::of(vec![t0.elapsed().as_secs_f64() * 1e3]),
            );
            // The build's stages and, with `TT_PROBE_TRACE_DIGEST=1`, each trace's digest: an A/B
            // that should leave the traces alone compares these.
            eprintln!("{}", burn_tt::startup::report());
            // What fused while the traces were built, and the tokens, which an A/B of bit-for-bit
            // fusions must leave the same.
            eprintln!("fused at build: {:?}", burn_tt::fused_counts());
            let mut steps = Vec::new();
            for i in 0..samples {
                let run = g.generate_tokens(CASES[0].prompt, 32).unwrap();
                if i == 0 {
                    eprintln!("tokens: {:?}", run.tokens);
                }
                steps.extend(run.times[1..].iter().map(|t| t.as_secs_f64() * 1e3));
            }
            let steps = Stats::of(steps);
            screen.took("decode step", layers, steps.median);
            report(&format!("{name}, decode step, traced"), "ms", "host", steps);
            // `TT_GEN_PREFILLS=n`: n prefills of a `TT_GEN_PREFILL_LEN`-token prompt (default 56: the
            // prompt set's tokens, end to end, repeated; seven chunks of 8 in the 64-position cache),
            // each timed to its first token: the first and the steady median are reported apart
            // (`report_prefills`; 3 or more for a steady median of two), and under `--profile`
            // enough chunk replays for its windows to stamp a whole chunk (~13 entries a replay).
            // `TT_GEN_DEEP=k`: each prefill then decodes k more tokens, timed as decode steps after
            // the prompt.
            let prefills: usize =
                std::env::var("TT_GEN_PREFILLS").map_or(0, |v| v.parse().unwrap());
            // `TT_GEN_PREFILL_LEN` may list several lengths ("56,120,248"): each its own prefills,
            // reported by its length (a sweep of the chunk's cost by the length it attends).
            let prefill_lens = list("TT_GEN_PREFILL_LEN", &[56]);
            let deep: usize = std::env::var("TT_GEN_DEEP").map_or(0, |v| v.parse().unwrap());
            for &prefill_len in prefill_lens.iter().filter(|_| prefills > 0) {
                let prompt: Vec<i32> = CASES
                    .iter()
                    .flat_map(|c| c.prompt.iter().chain(c.continuation))
                    .copied()
                    .cycle()
                    .take(prefill_len)
                    .collect();
                let (mut first, mut after, mut readback) = (Vec::new(), Vec::new(), Vec::new());
                for i in 0..prefills {
                    let run = g.generate_tokens(&prompt, 1 + deep).unwrap();
                    if i == 0 {
                        // An A/B that changes the prefill's arithmetic compares these.
                        eprintln!("tokens after {prefill_len}: {:?}", run.tokens);
                    }
                    first.push(run.times[0].as_secs_f64() * 1e3);
                    readback.push(run.readback[0].as_secs_f64() * 1e3);
                    after.extend(run.times[1..].iter().map(|t| t.as_secs_f64() * 1e3));
                }
                let steady = report_prefills(&name, prefill_len, &first, &readback);
                screen.took(&format!("prefill of {prefill_len} tokens"), layers, steady);
                if deep > 0 {
                    report(
                        &format!("{name}, decode step after {prefill_len} tokens, traced"),
                        "ms",
                        "host",
                        Stats::of(after.clone()),
                    );
                    report_by_bucket(&name, &shapes.steps, prefill_len, prefills, &after);
                }
            }
            // `TT_GEN_LONG_DECODE=n`: the prompt set's first prompt, then n tokens, every decode step
            // reported by the length it attends to (crossing every step bucket and the sliding
            // layers' window); its first 32 tokens must be the 32-token runs'.
            let long: usize = std::env::var("TT_GEN_LONG_DECODE").map_or(0, |v| v.parse().unwrap());
            if long > 0 {
                let run = g.generate_tokens(CASES[0].prompt, long).unwrap();
                let times: Vec<f64> = run.times[1..]
                    .iter()
                    .map(|t| t.as_secs_f64() * 1e3)
                    .collect();
                report_by_bucket(&name, &shapes.steps, CASES[0].prompt.len(), 1, &times);
                let n = run.tokens.len();
                let tail = &run.tokens[n.saturating_sub(512)..];
                let distinct = tail.iter().collect::<std::collections::BTreeSet<_>>().len();
                eprintln!(
                "long decode: {n} tokens; first 32 {:?}; the last {}: {distinct} distinct, {:?}",
                &run.tokens[..n.min(32)],
                tail.len(),
                &tail[tail.len().saturating_sub(64)..]
            );
            }
            // Over two cards, one more generation, untimed, with the exchange meter armed: one
            // replay of the decode step decomposed exchange by exchange.
            if tp {
                burn_tt::tp::probe_exchange_meter(d, true).unwrap();
                let out = g.generate_tokens(CASES[0].prompt, 32);
                let meters = burn_tt::tp::probe_exchange_meter(d, false).unwrap();
                out.unwrap();
                report_tp_meter(&name, &meters);
            }
            if std::env::var_os("TT_PROFILE").is_some() {
                report_tp_profile(&name, &burn_tt::profile::profile_reports(d).unwrap());
            }
        }
        screen.report(&screened);
        probe_free_ops_report(&free);
    });
    tt_kernels::tensor::probe_skip_weight_reads(false);
    probe_free_ops_done();
}

/// Qwen4-35B-A3B as a layer pipeline over cards 0 and 1 (`tt_models::pipeline::TracedPipeline`), the
/// first half of `TT_QWEN4_LAYERS` layers (default all forty) on card 0: what
/// [`qwen4_traced_generation`] times with `TT_TOPOLOGY=tp:0,1`, by the same variables
/// (`TT_GEN_MAX_LEN`, `TT_GEN_CHUNKS`, `TT_GEN_PREFIXES`, `TT_GEN_STEPS`, `TT_GEN_SAMPLES`,
/// `TT_GEN_PREFILLS`, `TT_GEN_PREFILL_LEN`), so that the two are arms of one comparison.
/// `TT_GEN_GUESS=1` loads the multi-token-prediction layer too. With it or with `TT_GEN_GUESS=0`,
/// greedy and sampled tokens over every prompt of the set are timed after the steps (`TT_GEN_NEW`
/// tokens each, default 64), by rounds of guesses or by steps. Every slot
/// of each prefill length's last run is printed first: each card's replay, how much the two
/// overlapped, how long one waited for the other, and the hop.
#[test]
#[ignore = "a benchmark: cargo xtask bench --filter silicon_bench_models::qwen4_pipeline_generation_on_cards"]
fn qwen4_pipeline_generation_on_cards() {
    if std::env::var("TT_GEN_FUSION").is_ok_and(|v| v == "0") {
        qwen4_pipeline_generation_on_cards_on::<TtBackend>(", on TtBackend");
    } else {
        qwen4_pipeline_generation_on_cards_on::<burn_tt::Tt>("");
    }
}

fn qwen4_pipeline_generation_on_cards_on<B: tt_models::generate::TracedBackend>(backend: &str) {
    use tt_models::generate::Shapes;
    use tt_models::pipeline::TracedPipeline;
    use tt_models::prompt_sets::qwen4_35b_a3b::CASES;
    use tt_models::qwen4::model::Qwen4;
    use tt_models::qwen4::{QWEN4_35B_A3B, QWEN4_35B_A3B_FILES, QWEN4_35B_A3B_MODEL};
    let number = |key: &str, default: usize| {
        std::env::var(key).map_or(default, |v| {
            v.parse().unwrap_or_else(|_| panic!("{key}={v}"))
        })
    };
    let list = |key: &str| -> Option<Vec<usize>> {
        let v = std::env::var(key).ok()?;
        let items = v.split(',').map(str::trim).filter(|s| !s.is_empty());
        Some(items.map(|s| s.parse().unwrap()).collect())
    };
    let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
    tt_tests::burn_device::with_mesh_pair(bench_config(), |d| {
        conditions(card());
        let layers = number("TT_QWEN4_LAYERS", QWEN4_35B_A3B.mixer.layers);
        let config = QWEN4_35B_A3B.with_layers(layers);
        let name = format!("qwen4-35b-a3b, {layers} layers, pipeline{backend}");
        let one = |what: &str, took: std::time::Duration| {
            let stats = Stats::of(vec![ms(took)]);
            report(&format!("{name}, {what}"), "ms", "host", stats);
        };
        let t0 = Instant::now();
        let mut stages = [(0..layers / 2, d[0]), (layers / 2..layers, d[1])].map(|(span, d)| {
            burn_tt::set_capture_reuse(d, true).unwrap();
            let stage = Qwen4::<B>::stage_for_inference(
                &config,
                span,
                QWEN4_35B_A3B_MODEL,
                &QWEN4_35B_A3B_FILES,
                burn_tt::Numerics::Performance,
                burn_tt::Zeros::Last,
                &d,
            );
            stage.unwrap().0
        });
        if number("TT_GEN_GUESS", 0) > 0 {
            let (weights, files) = (QWEN4_35B_A3B_MODEL, &QWEN4_35B_A3B_FILES);
            tt_models::qwen4::mtp::Mtp::guess_for(&mut stages, &config, weights, files, &d[1])
                .unwrap();
        }
        one("load", t0.elapsed());
        let max_len = number("TT_GEN_MAX_LEN", 64);
        let chunks = list("TT_GEN_CHUNKS").unwrap_or(vec![8, 16]);
        let mut shapes = Shapes::new(max_len, &chunks);
        if let Some(v) = list("TT_GEN_PREFIXES").or((max_len == 64).then(Vec::new)) {
            shapes = shapes.with_prefixes(&v);
        }
        if let Some(v) = list("TT_GEN_STEPS") {
            shapes = shapes.with_steps(&v);
        }
        let t0 = Instant::now();
        let g = TracedPipeline::<_, B>::new([&stages[0], &stages[1]], &shapes, d).unwrap();
        one("build", t0.elapsed());
        eprintln!("{}", burn_tt::startup::report());
        eprint!("{}", g.fit_report().unwrap());
        for d in d {
            let (channel, all) = burn_tt::gddr_free_bytes(d).unwrap();
            eprintln!(
                "FIT traces, {d}: {:.2} GB free on the fullest channel, {:.2} on all eight",
                channel as f64 / 1e9,
                all as f64 / 1e9
            );
        }
        for n in list("TT_GEN_PREFILL_LEN").unwrap_or(vec![56]) {
            let prefills = number("TT_GEN_PREFILLS", 0);
            if prefills == 0 {
                break;
            }
            assert!(n < max_len, "a {n}-token prompt in {max_len} positions");
            let tokens = CASES
                .iter()
                .flat_map(|c| c.prompt.iter().chain(c.continuation));
            let prompt: Vec<i32> = tokens.copied().cycle().take(n).collect();
            let runs = (0..prefills).map(|_| {
                let run = g.generate_tokens(&prompt, 1).unwrap();
                ms(run.times[0])
            });
            let runs = Stats::of(runs.collect::<Vec<f64>>());
            let slots = g.slot_times();
            for (i, s) in slots.iter().enumerate() {
                let [a, b] = [0, 1].map(|c| s.replay[c].map_or(0.0, ms));
                eprintln!(
                    "{n} tokens, slot {i}: card 0 {a:.2} ms, card 1 {b:.2} ms, slot {:.2} ms, \
                     overlap at least {:.2} ms, difference {:.2} ms, hop {:.2} ms, host before it \
                     {:.2} ms, state kept {:.2} + {:.2} ms",
                    ms(s.wall),
                    ms(s.overlap()),
                    ms(s.difference()),
                    ms(s.hop),
                    ms(s.host),
                    ms(s.kept[0]),
                    ms(s.kept[1])
                );
            }
            // The slots in which both cards work: the others' difference is the pipeline's ends.
            let both = || {
                slots
                    .iter()
                    .filter(|s| s.replay.iter().all(Option::is_some))
            };
            for (what, of) in [
                (
                    "overlap at least",
                    both().map(|s| ms(s.overlap())).sum::<f64>(),
                ),
                (
                    "stages' difference",
                    both().map(|s| ms(s.difference())).sum(),
                ),
                ("hops", slots.iter().map(|s| ms(s.hop)).sum()),
                ("host between slots", slots.iter().map(|s| ms(s.host)).sum()),
                (
                    "state kept",
                    slots.iter().flat_map(|s| &s.kept).map(|d| ms(*d)).sum(),
                ),
            ] {
                let key = format!("{name}, prefill of {n} tokens: {what}, its slots' sum");
                report(&key, "ms", "host", Stats::of(vec![of]));
            }
            let key = format!("{name}, prefill of {n} tokens, traced");
            report(&key, "ms", "host", runs);
        }
        let mut steps = Vec::new();
        let mut phases: [Vec<tt_models::pipeline::SlotTime>; 2] = Default::default();
        for i in 0..number("TT_GEN_SAMPLES", 3) {
            let run = g.generate_tokens(CASES[0].prompt, 32).unwrap();
            let slots = g.slot_times();
            for two in slots[slots.len() - 2 * 31..].chunks(2) {
                (0..2).for_each(|c| phases[c].push(two[c].clone()));
            }
            if i == 0 {
                eprintln!("tokens: {:?}", run.tokens);
            }
            steps.extend(run.times[1..].iter().copied().map(ms));
        }
        type Phase = fn(&tt_models::pipeline::SlotTime, usize) -> std::time::Duration;
        let of: [(&str, Phase); 6] = [
            ("host before it", |s, _| s.host),
            ("input write", |s, c| s.write[c]),
            ("replay", |s, c| s.replay[c].unwrap_or_default()),
            ("output read", |s, c| s.read[c]),
            ("slot", |s, _| s.wall),
            ("hop", |s, _| s.hop),
        ];
        for (c, slots) in phases.iter().enumerate() {
            for (what, phase) in of {
                let key = format!("{name}, decode step, stage {c}: {what}");
                let stats = Stats::of(slots.iter().map(|s| ms(phase(s, c))).collect::<Vec<_>>());
                report(&key, "ms", "host", stats);
            }
        }
        let key = format!("{name}, decode step, traced");
        report(&key, "ms", "host", Stats::of(steps));
        if std::env::var_os("TT_GEN_GUESS").is_some() {
            guessed_generation(&g, &name, number("TT_GEN_NEW", 64));
        }
    });
}

/// Rounds of guesses over the prompt set, greedy and sampled: the time a round and a token, and the
/// tokens a round.
fn guessed_generation<B: tt_models::generate::TracedBackend>(
    g: &tt_models::pipeline::TracedPipeline<'_, tt_models::qwen4::model::Qwen4<B>, B>,
    name: &str,
    new: usize,
) {
    use tt_models::generate::{Draws, Sampler};
    use tt_models::prompt_sets::qwen4_35b_a3b::CASES;
    let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
    let drawn = Sampler::Sample {
        temperature: 0.6,
        top_k: Some(20),
        top_p: Some(0.95),
        seed: 7,
    };
    for (how, sampler) in [("greedy", Sampler::Greedy), ("sampled", drawn)] {
        let (mut rounds, mut a_token) = (Vec::new(), Vec::new());
        let mut slots: [Vec<f64>; 3] = Default::default();
        let before = g.rounds();
        for (i, case) in CASES.iter().enumerate() {
            let mut draws = Draws::new(7);
            let new = new.min(g.max_len() - case.prompt.len());
            let mut next = (g.prefill_token_with(case.prompt, &sampler, &mut draws)).unwrap();
            // The first case warms up: not timed.
            let mut timed = Vec::new();
            for step in 0..new - 1 {
                let (t0, r0) = (Instant::now(), g.rounds().rounds);
                let at = case.prompt.len() + step;
                next = (g.decode_token_with(next, at, &sampler, &mut draws)).unwrap();
                timed.push((ms(t0.elapsed()), g.rounds().rounds > r0));
            }
            let all = g.slot_times();
            let of_rounds = all.len() - all.len() % 3;
            if i == 0 {
                continue;
            }
            rounds.extend(timed.iter().filter(|t| t.1).map(|t| t.0));
            a_token.push(timed.iter().map(|t| t.0).sum::<f64>() / timed.len() as f64);
            let mine = timed.iter().filter(|t| t.1).count() * 3;
            for three in all[all.len() - mine.min(of_rounds)..].chunks(3) {
                (0..3)
                    .for_each(|s| slots[s].push(ms(three[s].host + three[s].wall + three[s].hop)));
            }
        }
        report(
            &format!("{name}, {how}, a token"),
            "ms",
            "host",
            Stats::of(a_token),
        );
        let all = g.rounds();
        let (n, chosen) = (all.rounds - before.rounds, all.tokens - before.tokens);
        if n == 0 {
            continue;
        }
        println!(
            "MEASURE {name}, {how}: {chosen} tokens in {n} rounds, {:.3} a round",
            chosen as f64 / n as f64
        );
        for (what, slot) in ["the guesses", "stage 0", "stage 1"].iter().zip(slots) {
            report(
                &format!("{name}, {how} round: {what}"),
                "ms",
                "host",
                Stats::of(slot),
            );
        }
        report(
            &format!("{name}, {how} round"),
            "ms",
            "host",
            Stats::of(rounds),
        );
    }
}

/// Qwen4-35B-A3B's decode step (performance contract, BFP8 experts and matrices), as
/// `silicon_tp_qwen4`'s whole-model gate times it but with no agreement asserted, so that
/// probes can leave work out: `TT_QWEN4_LAYERS` layers (default all forty, which need two cards:
/// `TT_TOPOLOGY=tp:0,1`, the experts then dealt by id; four fit card 0), on `burn_tt::Tt`
/// (burn-fusion over `TtBackend`, with its fusers) as the gate runs it, or on `TtBackend` itself
/// (`TT_GEN_FUSION=0`, its rows named "on TtBackend"). Traces built as the gate builds them
/// (`Shapes::new(64, &[8, 16])`, capture reuse on); then `TT_GEN_SAMPLES` greedy runs (default 3)
/// of 32 tokens from the prompt set's first prompt, every step past each run's first timed;
/// `TT_GEN_PREFILLS` prefills of `TT_GEN_PREFILL_LEN` tokens (default 56; a comma list for
/// several lengths).
///
/// **Long contexts:** `TT_GEN_MAX_LEN` positions (default 64) in chunks of `TT_GEN_CHUNKS`
/// (default `8,16`), chunks attending to 64, 128, ... positions as decode steps do (none past 64
/// at the default; `TT_GEN_PREFIXES` and `TT_GEN_STEPS` list the lengths below the cache's that
/// chunks and decode steps attend to, each length a trace); then for each length in `TT_GEN_CONTEXTS` (none by default) one greedy run of
/// `TT_GEN_NEW` tokens (default 128) from a prompt of that many tokens (the prompt set's tokens end
/// to end, repeated): its prefill, its decode steps, and the steps of its last 16 tokens (the
/// deepest). Past 2,051 positions every attention layer's QSA selection runs.
///
/// `TT_PROBE_STREAM=skip` makes the weight stream free
/// and `TT_PROBE_FREE_OPS` leaves ops out (timing only); over two cards one more, untimed run
/// meters each exchange. The startup report (with `TT_PROBE_TRACE_DIGEST=1`, each trace's
/// digest) goes to stderr.
#[test]
#[ignore = "a benchmark: cargo xtask bench --filter silicon_bench_models::qwen4_traced_generation"]
fn qwen4_traced_generation() {
    if std::env::var("TT_GEN_FUSION").is_ok_and(|v| v == "0") {
        qwen4_traced_generation_on::<TtBackend>(", on TtBackend");
    } else {
        qwen4_traced_generation_on::<burn_tt::Tt>("");
    }
}

fn qwen4_traced_generation_on<B: tt_models::generate::TracedBackend>(backend: &str) {
    use tt_models::generate::{Shapes, TracedGenerator};
    use tt_models::prompt_sets::qwen4_35b_a3b::CASES;
    use tt_models::qwen4::model::Qwen4;
    use tt_models::qwen4::QWEN4_35B_A3B;
    let samples: usize = std::env::var("TT_GEN_SAMPLES").map_or(3, |v| v.parse().unwrap());
    let layers: usize =
        std::env::var("TT_QWEN4_LAYERS").map_or(QWEN4_35B_A3B.mixer.layers, |v| v.parse().unwrap());
    let free = probe_free_ops();
    with_device(bench_config(), |d| {
        conditions(card());
        let tp = burn_tt::tp::cards_of(&burn_tensor::Tensor::<B, 1>::zeros([1], &d)) > 1;
        // `TT_GEN_LAYERS=n`: the first n layers, at prefixes that give ms a layer by kind
        // (`tt_tests::layer_screen`); `TT_QWEN4_LAYERS=n` is one run of n.
        let kind = |layer: usize| match layer {
            l if QWEN4_35B_A3B.mixer.is_full(l) => "full-attention",
            l if l == QWEN4_35B_A3B.ple_layer => "DeltaNet with n-gram rows",
            _ => "DeltaNet",
        };
        let kinds: Vec<&'static str> = (0..QWEN4_35B_A3B.mixer.layers).map(kind).collect();
        let whole = ["DeltaNet", "DeltaNet with n-gram rows", "full-attention"]
            .map(|k| (k, kinds.iter().filter(|l| **l == k).count()))
            .to_vec();
        let mut screen = tt_tests::layer_screen::LayerScreen::from_env(kinds, whole, layers);
        let mut screened = String::new();
        for layers in screen.prefixes() {
            let t0 = Instant::now();
            let (mut model, _) = Qwen4::<B>::qwen4_35b_a3b_for_inference(
                layers,
                burn_tt::Numerics::Performance,
                tp,
                &d,
            )
            .unwrap();
            // `TT_GEN_ROUNDS=n`: `n` rounds of three tokens after a short prompt, two of them kept
            // (`TracedGenerator::round`: what speculative decoding of two guesses runs).
            let rounds: usize = std::env::var("TT_GEN_ROUNDS").map_or(0, |v| v.parse().unwrap());
            if rounds > 0 {
                model.set_held_rows(3);
            }
            report(
                &format!("qwen4-35b-a3b, {layers} layers, load"),
                "ms",
                "host",
                Stats::of(vec![t0.elapsed().as_secs_f64() * 1e3]),
            );
            burn_tt::set_capture_reuse(d, true).unwrap();
            let skip = match std::env::var("TT_PROBE_STREAM").as_deref() {
                Err(_) | Ok("off") => false,
                Ok("skip") => true,
                Ok(m) => panic!("TT_PROBE_STREAM={m}: off or skip"),
            };
            tt_kernels::tensor::probe_skip_weight_reads(skip);
            let skipped = if skip {
                ", weights skipped (timing only)"
            } else {
                ""
            };
            let cards = if tp { ", two cards" } else { "" };
            // `TT_PROBE_NGRAM_COLD=1`: the n-gram rows dropped from the page cache before every
            // generation, so each step's lookups read the SSD as a served sequence's new n-grams do.
            let cold = std::env::var("TT_PROBE_NGRAM_COLD").is_ok_and(|v| v == "1");
            let evict = || {
                if cold {
                    let pages = model.probe_evict_ngram_rows().unwrap();
                    eprintln!("n-gram rows evicted: [resident before, after, all] pages {pages:?}");
                }
            };
            let cold_name = if cold { ", n-gram rows cold" } else { "" };
            screened = format!("qwen4-35b-a3b{cards}{backend}{free}{skipped}{cold_name}");
            let name =
                format!("qwen4-35b-a3b, {layers} layers{cards}{backend}{free}{skipped}{cold_name}");
            let env =
                |key: &str, default: &str| std::env::var(key).unwrap_or_else(|_| default.into());
            let list = |v: String| -> Vec<usize> {
                v.split(',')
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| s.trim().parse().unwrap())
                    .collect()
            };
            let max_len: usize = env("TT_GEN_MAX_LEN", "64").parse().unwrap();
            let chunks = list(env("TT_GEN_CHUNKS", "8,16"));
            let contexts = list(env("TT_GEN_CONTEXTS", ""));
            let new: usize = env("TT_GEN_NEW", "128").parse().unwrap();
            let mut shapes = match max_len {
                64 => Shapes::new(64, &chunks).with_prefixes(&[]),
                _ => Shapes::new(max_len, &chunks),
            };
            // Fewer traces for a long cache: the lengths chunks and decode steps attend to below it.
            if let Ok(v) = std::env::var("TT_GEN_PREFIXES") {
                shapes = shapes.with_prefixes(&list(v));
            }
            if let Ok(v) = std::env::var("TT_GEN_STEPS") {
                shapes = shapes.with_steps(&list(v));
            }
            burn_tt::reset_fusion_counters();
            // `TT_SPACE_REPORT=1`: each capture's program bytes a unit, by op (`SPACE` lines).
            let space = std::env::var("TT_SPACE_REPORT").is_ok_and(|v| v == "1");
            tt_kernels::session::probe_space_report(space);
            let t0 = Instant::now();
            let g =
                TracedGenerator::<_, B>::new(&model, &shapes, &d).unwrap_or_else(|e| panic!("{e}"));
            report(
                &format!("{name}, build"),
                "ms",
                "host",
                Stats::of(vec![t0.elapsed().as_secs_f64() * 1e3]),
            );
            tt_kernels::session::probe_space_report(false);
            match burn_tt::gddr_free_bytes(d) {
                Ok((fullest, all)) => eprintln!(
                    "{name}, built: GDDR free {:.4} GB, {:.4} GB on the fullest channel",
                    all as f64 / 1e9,
                    fullest as f64 / 1e9
                ),
                Err(e) => eprintln!("{name}, built: GDDR free unknown ({e})"),
            }
            // Program bytes written back since `before`, by the host and by the B movers.
            let restored = |before: (u64, u64), what: &str| {
                let now = burn_tt::probe_restored_bytes(d).unwrap();
                let (host, movers) = (now.0 - before.0, now.1 - before.1);
                eprintln!("{name}, {what}: restored program bytes {host} host, {movers} movers");
                now
            };
            eprintln!("{}", burn_tt::startup::report());
            eprintln!("fused at build: {:?}", burn_tt::fused_counts());
            let mut steps = Vec::new();
            let mut put_back = burn_tt::probe_restored_bytes(d).unwrap();
            for i in 0..samples {
                evict();
                let run = g.generate_tokens(CASES[0].prompt, 32).unwrap();
                if i == 0 {
                    eprintln!("tokens: {:?}", run.tokens);
                }
                steps.extend(run.times[1..].iter().map(|t| t.as_secs_f64() * 1e3));
            }
            put_back = restored(put_back, &format!("{samples} generations of 32 tokens"));
            if rounds > 0 {
                let prompt = CASES[0].prompt;
                g.prefill(prompt).unwrap();
                let mut took = Vec::new();
                for i in 0..rounds {
                    let tokens = [prompt[i % prompt.len()]; 3];
                    let t0 = Instant::now();
                    g.round(&tokens, prompt.len() + 2 * i).unwrap();
                    took.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                report(
                    &format!("{name}, a round of 3"),
                    "ms",
                    "host",
                    Stats::of(took),
                );
            }
            let steps = Stats::of(steps);
            screen.took("decode step", layers, steps.median);
            report(&format!("{name}, decode step, traced"), "ms", "host", steps);
            // `TT_GEN_PREFILLS=n`: n prefills of a `TT_GEN_PREFILL_LEN`-token prompt (default 56: the
            // prompt set's tokens end to end, repeated; chunks of 16 and 8 in the 64-position cache),
            // each timed to its first token, the first and the steady median reported apart
            // (`report_prefills`). Several lengths ("56,1016") are each their own prefills.
            let prefills: usize =
                std::env::var("TT_GEN_PREFILLS").map_or(0, |v| v.parse().unwrap());
            for &prefill_len in list(env("TT_GEN_PREFILL_LEN", "56"))
                .iter()
                .filter(|_| prefills > 0)
            {
                assert!(
                prefill_len < max_len,
                "a {prefill_len}-token prompt and its token in {max_len} positions (TT_GEN_MAX_LEN)"
            );
                let prompt: Vec<i32> = CASES
                    .iter()
                    .flat_map(|c| c.prompt.iter().chain(c.continuation))
                    .copied()
                    .cycle()
                    .take(prefill_len)
                    .collect();
                // `TT_GEN_PREFILL_PROMPT=fresh`: each prefill its own prompt whose n-grams repeat
                // neither within it nor across prefills (token `i` of prefill `k` is `1000 + m_k i`
                // modulo 150,000, `m_k` the `k`th prime from 7,919), as a server's new prompts are.
                // The prompt set's repeats keep its rows in the page cache; with
                // `TT_PROBE_NGRAM_COLD=1` these are read from the SSD. Timing only: the tokens mean
                // nothing.
                let fresh = match env("TT_GEN_PREFILL_PROMPT", "set").as_str() {
                    "set" => false,
                    "fresh" => true,
                    m => panic!("TT_GEN_PREFILL_PROMPT={m}: set or fresh"),
                };
                let primes =
                    (7919u64..).filter(|&p| (2..p).take_while(|d| d * d <= p).all(|d| p % d != 0));
                let fresh_prompt = |k: usize| -> Vec<i32> {
                    let m = primes.clone().nth(k).unwrap();
                    (0..prefill_len as u64)
                        .map(|i| ((1000 + m * i) % 150_000) as i32)
                        .collect()
                };
                let pname = if fresh {
                    format!("{name}, fresh prompts")
                } else {
                    name.clone()
                };
                // `TT_GEN_DEEP=k`: each prefill then decodes k more tokens, so that prefills and
                // decode steps alternate as a server's requests do (a prefill after decode steps
                // finds the program caches as they left them).
                let deep: usize = env("TT_GEN_DEEP", "0").parse().unwrap();
                let (mut after, mut readback) = (Vec::new(), Vec::new());
                let (mut waited_first, mut waited_all) = (Vec::new(), Vec::new());
                let first: Vec<f64> = (0..prefills)
                    .map(|k| {
                        evict();
                        let prompt = if fresh {
                            fresh_prompt(k)
                        } else {
                            prompt.clone()
                        };
                        let run = g.generate_tokens(&prompt, 1 + deep).unwrap();
                        after.extend(run.times[1..].iter().map(|t| t.as_secs_f64() * 1e3));
                        readback.push(run.readback[0].as_secs_f64() * 1e3);
                        let (w1, wall) = tt_models::generate::rows_waited();
                        waited_first.push(w1.as_secs_f64() * 1e3);
                        waited_all.push(wall.as_secs_f64() * 1e3);
                        run.times[0].as_secs_f64() * 1e3
                    })
                    .collect();
                let what = format!("{prefills} prefills of {prefill_len} tokens");
                put_back = restored(put_back, &what);
                let steady = report_prefills(&pname, prefill_len, &first, &readback);
                // What the prefill waited on the host for its n-gram rows: the first chunk's wait
                // (nothing hides it) and every chunk's (a chunk's rows are made while the chunk
                // before runs). Each prefill, the first then the steady ones.
                if waited_all.iter().any(|&w| w > 0.0) {
                    let ms = |v: &[f64]| {
                        v.iter()
                            .map(|w| format!("{w:.1}"))
                            .collect::<Vec<_>>()
                            .join(" / ")
                    };
                    eprintln!(
                        "{pname}, prefill of {prefill_len} tokens: waited for host rows, first \
                         chunk {} ms; all chunks {} ms",
                        ms(&waited_first),
                        ms(&waited_all)
                    );
                    report(
                        &format!("{pname}, prefill of {prefill_len} tokens: first chunk's host rows wait"),
                        "ms",
                        "host",
                        Stats::of(waited_first),
                    );
                }
                screen.took(&format!("prefill of {prefill_len} tokens"), layers, steady);
                if deep > 0 {
                    report(
                        &format!("{name}, decode step after {prefill_len} tokens, traced"),
                        "ms",
                        "host",
                        Stats::of(after),
                    );
                }
            }
            // Long contexts: a prompt of each length, then `new` tokens; the prefill, every decode
            // step, and the last 16 (the deepest positions).
            for &n in &contexts {
                assert!(
                    n + new <= max_len,
                    "a {n}-token prompt and {new} tokens in {max_len} positions (TT_GEN_MAX_LEN)"
                );
                let prompt: Vec<i32> = CASES
                    .iter()
                    .flat_map(|c| c.prompt.iter().chain(c.continuation))
                    .copied()
                    .cycle()
                    .take(n)
                    .collect();
                evict();
                let run = g.generate_tokens(&prompt, new).unwrap();
                let ms = |t: &std::time::Duration| t.as_secs_f64() * 1e3;
                report(
                    &format!("{name}, {n}-token prompt in {max_len} positions: prefill"),
                    "ms",
                    "host",
                    Stats::of(vec![ms(&run.times[0])]),
                );
                report(
                    &format!(
                    "{name}, {n}-token prompt in {max_len} positions: decode step, {new} tokens"
                ),
                    "ms",
                    "host",
                    Stats::of(run.times[1..].iter().map(ms).collect::<Vec<f64>>()),
                );
                let deep = run.times.len().saturating_sub(16).max(1);
                report(
                    &format!(
                        "{name}, {n}-token prompt in {max_len} positions: decode step, last 16"
                    ),
                    "ms",
                    "host",
                    Stats::of(run.times[deep..].iter().map(ms).collect::<Vec<f64>>()),
                );
                eprintln!(
                    "{n}-token prompt: the first tokens {:?}",
                    &run.tokens[..run.tokens.len().min(16)]
                );
            }
            if tp {
                burn_tt::tp::probe_exchange_meter(d, true).unwrap();
                let out = g.generate_tokens(CASES[0].prompt, 32);
                let meters = burn_tt::tp::probe_exchange_meter(d, false).unwrap();
                out.unwrap();
                report_tp_meter(&name, &meters);
            }
            if std::env::var_os("TT_PROFILE").is_some() {
                report_tp_profile(&name, &burn_tt::profile::profile_reports(d).unwrap());
            }
        }
        screen.report(&screened);
        probe_free_ops_report(&free);
    });
    tt_kernels::tensor::probe_skip_weight_reads(false);
    probe_free_ops_done();
}

/// Reports `times`, a run's prefills of `len` tokens in order, ms: the first apart, and the steady
/// prefill, the median of the others (of the one there is, with a single prefill). A trace's first
/// replays settle its program restores on the host (`Session::restore_programs`: 0.3 s of a
/// 1,024-row chunked 8k prefill), which a median of two would report as the prefill. Three or more
/// prefills give a steady median of two. Returns the steady median. `readback`: of each of
/// `times`, the profile mode's reading its stamps back (`Tokens::readback`), said beside each line
/// of a profiled run: its walls are not timings.
fn report_prefills(name: &str, len: usize, times: &[f64], readback: &[f64]) -> f64 {
    let steady = Stats::of(times.iter().skip(usize::from(times.len() > 1)).copied());
    let median = steady.median;
    let profiled = readback.iter().any(|&r| r > 0.0);
    let said = |which: &[f64]| {
        let ms: Vec<String> = which.iter().map(|r| format!("{r:.0}")).collect();
        println!(
            "  (profiled: includes {} ms of read-back, which varies with each replay's stamp \
             window; not a timing)",
            ms.join(" / ")
        );
    };
    if times.len() > 1 {
        report(
            &format!("{name}, first prefill of {len} tokens, traced"),
            "ms",
            "host",
            Stats::of([times[0]]),
        );
        if profiled {
            said(&readback[..1]);
        }
    }
    report(
        &format!("{name}, prefill of {len} tokens, traced"),
        "ms",
        "host",
        steady,
    );
    if profiled {
        said(&readback[usize::from(times.len() > 1)..]);
    }
    median
}
