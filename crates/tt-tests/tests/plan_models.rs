//! Plans of the model benchmarks (`silicon_bench_models`): each model's traces built on dummy
//! cards as the benchmark builds them on a card, and its plan written (`tt_tests::plan`). Run by
//! `cargo xtask plan --filter <benchmark>`, which names the benchmark's test here.
//!
//! Not in a silicon build: a plan never opens a card, and the silicon suite has nothing to learn
//! from one.
#![cfg(not(feature = "silicon"))]

use std::time::Instant;

use tt_models::generate::{TracedBackend, TracedGenerator};
use tt_tests::burn_device::Config;
use tt_tests::plan::{with_dummy_device, write_plan, CostModel, TracePlan};

/// Write `g`'s plan as `bench`'s (`tt_tests::plan::write_plan`) to `TT_PLAN_DIR`, printing each
/// trace's digest and size, and return the traces: what a gate checks.
fn finish_plan<M: tt_models::generate::FixedShapeDecoder<B>, B: TracedBackend>(
    bench: &str,
    g: &TracedGenerator<'_, M, B>,
) -> Vec<TracePlan> {
    let traces = traces_of(g);
    let report = burn_tt::startup::report();
    let dir = tt_tests::plan::plan_dir();
    let written = write_plan(&dir, bench, &traces, &report, &CostModel::from_env()).unwrap();
    eprintln!("plan written: {} files in {}", written.len(), dir.display());
    traces
}

/// `g`'s traces, as a plan takes them.
fn traces_of<M: tt_models::generate::FixedShapeDecoder<B>, B: TracedBackend>(
    g: &TracedGenerator<'_, M, B>,
) -> Vec<TracePlan> {
    let ops: std::collections::HashMap<String, Vec<burn_tt::OpRecord>> =
        g.trace_ops().unwrap().into_iter().collect();
    let footprints: std::collections::HashMap<String, _> = g
        .footprint()
        .unwrap()
        .into_iter()
        .flat_map(|s| s.traces)
        .collect();
    g.trace_ids()
        .into_iter()
        .map(|(name, id)| TracePlan {
            ops: ops.get(&name).cloned().unwrap_or_default(),
            footprint: footprints.get(&name).cloned().unwrap_or_default(),
            name,
            id,
        })
        .collect()
}

/// [`finish_plan`]; with `held`, also the same build by the residency fit alone
/// (`residency::probe_put_back`), to whose estimate every trace is held: bytes spared are not time,
/// and a plan that spares more can be slower (see
/// `docs/guide/l1-residency.md`).
fn finish_plan_held<'m, M: tt_models::generate::FixedShapeDecoder<B> + 'm, B: TracedBackend>(
    bench: &str,
    held: bool,
    build: impl Fn() -> TracedGenerator<'m, M, B>,
) {
    let alone = held.then(|| {
        tt_kernels::residency::probe_put_back(false);
        let traces = traces_of(&build());
        tt_kernels::residency::probe_put_back(true);
        traces
    });
    let filled = finish_plan(bench, &build());
    let cost = CostModel::from_env();
    let mut slower = Vec::new();
    for (a, f) in alone.iter().flatten().zip(&filled) {
        assert_eq!(a.name, f.name);
        let (fit, put_back) = (a.est_us(&cost), f.est_us(&cost));
        let line = format!(
            "{}: {put_back:.1} us with the put-back, {fit:.1} without, {} and {} barriers",
            f.name,
            f.ops.len(),
            a.ops.len()
        );
        eprintln!("PUT-BACK {line}");
        if put_back > fit {
            slower.push(line);
        }
    }
    assert!(slower.is_empty(), "the put-back slows a plan: {slower:#?}");
}

/// What a gate plans where the caller names nothing else.
fn env_default(pairs: &[(&str, &str)]) {
    for (key, value) in pairs {
        if std::env::var_os(key).is_none() {
            std::env::set_var(key, value);
        }
    }
}

/// The residency put-back raises no trace's estimate, for Qwen4's first four layers over two cards:
/// decode steps and a 256-row chunk at 8,448 positions. **It compares modelled times, not measured
/// ones:** unless `TT_PLAN_COST` names a fitted model, a flat 25 us a barrier run decides most of it. A
/// guard against surprises (filling every candidate plan and keeping the one that spared the most
/// failed it, on 15 more barriers a step), not evidence that a plan is faster. Run it with a change to
/// `residency.rs`: it needs the weights, so no CI runs it.
#[test]
#[ignore = "a gate on plans: cargo xtask plan --blocks none --filter the_put_back_slows_no_qwen4_plan"]
fn the_put_back_slows_no_qwen4_plan() {
    env_default(&[
        ("TT_TOPOLOGY", "tp:0,1"),
        ("TT_QWEN4_LAYERS", "4"),
        ("TT_GEN_MAX_LEN", "8448"),
        ("TT_GEN_CHUNKS", "256"),
        ("TT_GEN_PREFIXES", ""),
        ("TT_GEN_STEPS", "64"),
    ]);
    qwen4_on_default(true);
}

/// [`the_put_back_slows_no_qwen4_plan`] for Inkling 2 Mini's first six layers: decode steps and a
/// 512-row chunk.
#[test]
#[ignore = "a gate on plans: cargo xtask plan --blocks none --filter the_put_back_slows_no_inkling_plan"]
fn the_put_back_slows_no_inkling_plan() {
    env_default(&[
        ("TT_TOPOLOGY", "tp:0,1"),
        ("TT_INKLING_LAYERS", "6"),
        ("TT_INKLING_EXPERTS", "bfp8"),
        ("TT_SECTIONS", "1"),
        ("TT_GEN_MAX_LEN", "9216"),
        ("TT_GEN_CHUNKS", "512"),
        ("TT_GEN_STEPS", "64"),
    ]);
    inkling_on(true);
}

/// `silicon_bench_models::bench_config`: every tile, unless `TT_TILES` says otherwise.
fn bench_config() -> Config {
    Config {
        tiles: std::env::var("TT_TILES")
            .is_err()
            .then_some(burn_tt::TileChoice::All),
        ..Config::default()
    }
}

/// `silicon_bench_models::qwen4_traced_generation`'s build: `TT_QWEN4_LAYERS` layers of
/// Qwen4-35B-A3B under the performance contract, its traces built as the benchmark builds them
/// (`TT_GEN_MAX_LEN`, `TT_GEN_CHUNKS`, `TT_GEN_PREFIXES`, `TT_GEN_STEPS`, capture reuse on), on
/// `burn_tt::Tt` or `TtBackend` (`TT_GEN_FUSION=0`). No generation.
#[test]
#[ignore = "a plan: cargo xtask plan --filter qwen4_traced_generation"]
fn qwen4_traced_generation() {
    qwen4_on_default(false);
}

/// [`qwen4_on`] on Qwen4's default backend, `burn_tt::Tt`, or `TtBackend` with `TT_GEN_FUSION=0`
/// (as `silicon_bench_models::qwen4_traced_generation` chooses).
fn qwen4_on_default(held: bool) {
    if std::env::var("TT_GEN_FUSION").is_ok_and(|v| v == "0") {
        qwen4_on::<burn_tt::TtBackend>(held);
    } else {
        qwen4_on::<burn_tt::Tt>(held);
    }
}

fn qwen4_on<B: TracedBackend>(held: bool) {
    use tt_models::generate::Shapes;
    use tt_models::qwen4::model::Qwen4;
    use tt_models::qwen4::QWEN4_35B_A3B;
    let layers: usize =
        std::env::var("TT_QWEN4_LAYERS").map_or(QWEN4_35B_A3B.mixer.layers, |v| v.parse().unwrap());
    with_dummy_device(bench_config(), |d| {
        let tp = burn_tt::tp::cards_of(&burn_tensor::Tensor::<B, 1>::zeros([1], &d)) > 1;
        let t0 = Instant::now();
        let (model, _) =
            Qwen4::<B>::qwen4_35b_a3b_for_inference(layers, burn_tt::Numerics::Performance, tp, &d)
                .unwrap();
        eprintln!("load: {:.1} s", t0.elapsed().as_secs_f64());
        burn_tt::set_capture_reuse(d, true).unwrap();
        let env = |key: &str, default: &str| std::env::var(key).unwrap_or_else(|_| default.into());
        let list = |v: String| -> Vec<usize> {
            v.split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().parse().unwrap())
                .collect()
        };
        let max_len: usize = env("TT_GEN_MAX_LEN", "64").parse().unwrap();
        let chunks = list(env("TT_GEN_CHUNKS", "8,16"));
        let mut shapes = match max_len {
            64 => Shapes::new(64, &chunks).with_prefixes(&[]),
            _ => Shapes::new(max_len, &chunks),
        };
        if let Ok(v) = std::env::var("TT_GEN_PREFIXES") {
            shapes = shapes.with_prefixes(&list(v));
        }
        if let Ok(v) = std::env::var("TT_GEN_STEPS") {
            shapes = shapes.with_steps(&list(v));
        }
        burn_tt::reset_fusion_counters();
        burn_tt::set_count_trace_bytes(d, true).unwrap();
        finish_plan_held("qwen4_traced_generation", held, || {
            let t0 = Instant::now();
            let g = TracedGenerator::<_, B>::new(&model, &shapes, &d);
            eprintln!("build: {:.1} s", t0.elapsed().as_secs_f64());
            eprintln!("{}", burn_tt::startup::report());
            g.unwrap()
        });
    });
}

/// `silicon_bench_models::qwen4_pipeline_generation_on_cards`'s build on two dummy cards: whether two
/// stages of `TT_QWEN4_LAYERS` layers (default all forty) fit a card each, with their caches and traces
/// (`TT_GEN_MAX_LEN`, `TT_GEN_CHUNKS`, `TT_GEN_PREFIXES`, `TT_GEN_STEPS`). Prints each card's free GDDR
/// after the weights and after the traces, and each trace's fullest unit's programs. No generation.
#[test]
#[ignore = "a plan: cargo xtask plan --filter qwen4_pipeline_generation"]
fn qwen4_pipeline_generation() {
    use tt_models::generate::Shapes;
    use tt_models::pipeline::TracedPipeline;
    use tt_models::qwen4::model::Qwen4;
    use tt_models::qwen4::{QWEN4_35B_A3B, QWEN4_35B_A3B_FILES, QWEN4_35B_A3B_MODEL};
    let list = |key: &str| -> Option<Vec<usize>> {
        let v = std::env::var(key).ok()?;
        let items = v.split(',').map(str::trim).filter(|s| !s.is_empty());
        Some(items.map(|s| s.parse().unwrap()).collect())
    };
    let number = |key: &str, default: usize| list(key).map_or(default, |v| v[0]);
    let layers = number("TT_QWEN4_LAYERS", QWEN4_35B_A3B.mixer.layers);
    let d = [0, 1].map(burn_tt::TtDevice::new);
    let _guards = burn_tt::mesh_pair::attach_with_opener(
        tt_dummy::DummyOpener::new(tt_dummy::Fixture::from_env().unwrap()),
        d,
        burn_tt::TileChoice::All,
        burn_tt::mesh_pair::PairConfig::default(),
    )
    .unwrap();
    burn_tt::startup::reset();
    let free = |when: &str| {
        for d in d {
            let (free, total) = burn_tt::gddr_free_bytes(d).unwrap();
            let gb = |b: u64| b as f64 / 1e9;
            eprintln!(
                "FIT {when}, {d}: {:.2} GB free on the fullest channel, {:.2} on all eight",
                gb(free),
                gb(total)
            );
        }
    };
    free("empty");
    let config = QWEN4_35B_A3B.with_layers(layers);
    let stages = [(0..layers / 2, d[0]), (layers / 2..layers, d[1])].map(|(span, d)| {
        burn_tt::set_capture_reuse(d, true).unwrap();
        let stage = Qwen4::<burn_tt::TtBackend>::stage_for_inference(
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
    free("weights");
    let max_len = number("TT_GEN_MAX_LEN", 8448);
    let mut shapes = Shapes::new(max_len, &list("TT_GEN_CHUNKS").unwrap_or(vec![256]));
    shapes = shapes.with_prefixes(&list("TT_GEN_PREFIXES").unwrap_or_default());
    if let Some(v) = list("TT_GEN_STEPS") {
        shapes = shapes.with_steps(&v);
    }
    let t0 = Instant::now();
    let g = TracedPipeline::<_, burn_tt::TtBackend>::new([&stages[0], &stages[1]], &shapes, d);
    eprintln!("build: {:.1} s", t0.elapsed().as_secs_f64());
    free("traces");
    eprintln!("{}", burn_tt::startup::report());
    let g = g.expect("both stages' traces build");
    eprint!("{}", g.fit_report().unwrap());
    burn_tt::snapshot::wait();
    eprintln!("{} stages put back", burn_tt::snapshot::restored());
}

/// Qwen4's weights alone on two dummy cards, a stage each, as the server loads them: how long the host takes, by
/// stage of the load. `TT_QWEN4_LAYERS` (default all forty). What a card's own DMA and its packing take is not in it.
#[test]
#[ignore = "pretrained weights, dummy cards: cargo test --release -p tt-tests --test plan_models -- --ignored qwen4_load"]
fn qwen4_load() {
    use tt_models::qwen4::model::Qwen4;
    use tt_models::qwen4::{QWEN4_35B_A3B, QWEN4_35B_A3B_FILES, QWEN4_35B_A3B_MODEL};
    let layers =
        std::env::var("TT_QWEN4_LAYERS").map_or(QWEN4_35B_A3B.mixer.layers, |v| v.parse().unwrap());
    let d = [0, 1].map(burn_tt::TtDevice::new);
    let _guards = burn_tt::mesh_pair::attach_with_opener(
        tt_dummy::DummyOpener::new(tt_dummy::Fixture::from_env().unwrap()),
        d,
        burn_tt::TileChoice::All,
        burn_tt::mesh_pair::PairConfig::default(),
    )
    .unwrap();
    burn_tt::startup::reset();
    let config = QWEN4_35B_A3B.with_layers(layers);
    let t0 = Instant::now();
    let stages = tt_models::pipeline::load_stages(&d, |s, d| {
        Qwen4::<burn_tt::TtBackend>::stage_for_inference(
            &config,
            [0..layers / 2, layers / 2..layers][s].clone(),
            QWEN4_35B_A3B_MODEL,
            &QWEN4_35B_A3B_FILES,
            burn_tt::Numerics::Performance,
            burn_tt::Zeros::Last,
            &d,
        )
        .map(|(stage, _)| stage)
    })
    .unwrap();
    let queued = t0.elapsed().as_secs_f64();
    let left = d.map(|d| burn_tt::gddr_free_bytes(d).unwrap());
    eprintln!(
        "load: {:.1} s, its last job queued after {queued:.1} s; free {left:?}",
        t0.elapsed().as_secs_f64()
    );
    eprintln!("{}", burn_tt::startup::report());
    drop(stages);
}

/// Two conversations decoded in turn on Qwen4's pipeline, built as the server builds it, put no more programs
/// back into a card's caches than one does: a call of `step_slots` runs a pass of each through a stage, so at
/// most what a round of one alone, two calls, puts back. Slots whose traces hold a program at different places
/// put it back at every turn, 10-13 MB a call on the second card where one capture was refused as scattered
/// (`docs/guide/multi-card.md`). `TT_QWEN4_LAYERS` (default 4), `TT_GEN_MAX_LEN`, `TT_GEN_CHUNKS`; the
/// whole model fills the caches as the cards do only with their block choices (`TT_BLOCK_CHOICES`).
#[test]
#[ignore = "pretrained weights, dummy cards: cargo test --release -p tt-tests --test plan_models -- --ignored qwen4_slots"]
fn qwen4_slots_in_turn_put_back_what_one_does() {
    use tt_models::generate::{Draws, Sampler, Shapes};
    use tt_models::pipeline::TracedPipeline;
    use tt_models::qwen4::model::Qwen4;
    use tt_models::qwen4::{QWEN4_35B_A3B, QWEN4_35B_A3B_FILES, QWEN4_35B_A3B_MODEL};
    let list = |key: &str, or: &str| -> Vec<usize> {
        let v = std::env::var(key).unwrap_or(or.into());
        v.split(',').map(|s| s.parse().unwrap()).collect()
    };
    let layers = list("TT_QWEN4_LAYERS", "4")[0];
    let d = [0, 1].map(burn_tt::TtDevice::new);
    let _guards = burn_tt::mesh_pair::attach_with_opener(
        tt_dummy::DummyOpener::new(tt_dummy::Fixture::from_env().unwrap()),
        d,
        burn_tt::TileChoice::All,
        burn_tt::mesh_pair::PairConfig::default(),
    )
    .unwrap();
    burn_tt::startup::reset();
    let config = QWEN4_35B_A3B.with_layers(layers);
    let (weights, files) = (QWEN4_35B_A3B_MODEL, &QWEN4_35B_A3B_FILES);
    let mut stages = tt_models::pipeline::load_stages(&d, |s, d| {
        burn_tt::set_capture_reuse(d, true).unwrap();
        let span = [0..layers / 2, layers / 2..layers][s].clone();
        let (contract, zeros) = (burn_tt::Numerics::Performance, burn_tt::Zeros::Last);
        Qwen4::<burn_tt::Tt>::stage_for_inference(
            &config, span, weights, files, contract, zeros, &d,
        )
        .map(|(stage, _)| stage)
    })
    .unwrap();
    tt_models::qwen4::mtp::Mtp::guess_for(&mut stages, &config, weights, files, &d[1]).unwrap();
    let shapes = Shapes::new(
        list("TT_GEN_MAX_LEN", "9216")[0],
        &list("TT_GEN_CHUNKS", "64,256,1024"),
    )
    .with_prefixes(&[])
    .with_steps(&[]);
    let t0 = Instant::now();
    let g = TracedPipeline::<_, burn_tt::Tt>::with_slots([&stages[0], &stages[1]], &shapes, d, 2);
    eprintln!("build: {:.1} s", t0.elapsed().as_secs_f64());
    eprintln!(
        "free after it, fullest channel and all: {:?}",
        d.map(|d| burn_tt::gddr_free_bytes(d).unwrap())
    );
    eprintln!("{}", burn_tt::startup::report());
    let g = g.unwrap();
    eprint!("{}", g.fit_report().unwrap());
    let put_back = || {
        d.map(|d| burn_tt::probe_restored_bytes(d).unwrap())
            .map(|(h, m)| h + m)
    };
    burn_tt::snapshot::wait();
    eprintln!("{} stages put back", burn_tt::snapshot::restored());
    let mut rounds = Vec::new();
    for of in [&[0][..], &[1], &[0, 1]] {
        let mut at = [None; 2];
        for &s in of {
            let pick = (&Sampler::Greedy, &mut Draws::new(0));
            let first = g.prefill_slot(s, &[9; 40], 0, Some(pick)).unwrap();
            at[s] = Some((first.unwrap(), 40));
        }
        let mut each = Vec::new();
        for _ in 0..16 {
            let before = put_back();
            let mut draws = [Draws::new(0), Draws::new(0)];
            let mut draws = draws.iter_mut();
            let mut picks = at.map(|a| a.and(draws.next().map(|d| (&Sampler::Greedy, d))));
            let next = g.step_slots(&at, &mut picks).unwrap();
            for (a, next) in at.iter_mut().zip(next) {
                if let (Some(a), Some(&last)) = (a, next.last()) {
                    *a = (last, a.1 + next.len());
                }
            }
            let after = put_back();
            each.push([0, 1].map(|c| after[c] - before[c]));
        }
        eprintln!("PUT BACK slots {of:?}, bytes a call [card 0, card 1]: {each:?}");
        // The first calls put back what the prompts' chunks took. One slot's round is two calls.
        let settled = each[4..].chunks(3 - of.len());
        let round = |c: usize| {
            settled
                .clone()
                .map(move |r| r.iter().map(|b| b[c]).sum::<u64>())
        };
        rounds.push([0, 1].map(|c| round(c).max().unwrap()));
    }
    let [a, b, both] = rounds[..] else {
        unreachable!("three runs")
    };
    for c in 0..2 {
        assert!(
            both[c] <= a[c].max(b[c]),
            "card {c}: {both:?} bytes a round, alone {a:?} and {b:?}"
        );
    }
}

/// `step305_qwen4::the_first_four_layers_trace_under_the_performance_contract_as_flex_emulates_them`'s
/// build: Qwen4-35B-A3B's first four layers on `TtBackend` under the performance contract, every
/// tile, its traces built as the gate builds them (`Shapes::new(64, &[8, 16])`, no prefixes,
/// capture reuse off). No generation. The plan whose trace table a card run of the gate is
/// checked against (`crates/tt-dummy/README.md`).
#[test]
#[ignore = "a plan: cargo xtask plan --filter step305_four_layers_traced"]
fn step305_four_layers_traced() {
    use tt_models::generate::Shapes;
    use tt_models::qwen4::model::Qwen4;
    let config = Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Config::default()
    };
    with_dummy_device(config, |d| {
        burn_tt::startup::reset();
        let t0 = Instant::now();
        let (model, _) = Qwen4::<burn_tt::TtBackend>::qwen4_35b_a3b_for_inference(
            4,
            burn_tt::Numerics::Performance,
            false,
            &d,
        )
        .unwrap();
        eprintln!("loaded in {:.1} s", t0.elapsed().as_secs_f64());
        burn_tt::set_count_trace_bytes(d, true).unwrap();
        let t0 = Instant::now();
        let shapes = Shapes::new(64, &[8, 16]).with_prefixes(&[]);
        let g = TracedGenerator::<_, burn_tt::TtBackend>::new(&model, &shapes, &d);
        eprintln!("traces built in {:.1} s", t0.elapsed().as_secs_f64());
        eprintln!("{}", burn_tt::startup::report());
        let g = g.unwrap();
        finish_plan("step305_four_layers_traced", &g);
    });
}

/// Does a long cache fit? Qwen4's first four layers (`TT_QWEN4_LAYERS` to change) with a cache of
/// 8,192 positions and prefill chunks of 1,024 rows (`Shapes::new(8192, &[1024])`, its default
/// prefixes and steps), capture reuse on, as `qwen4_traced_generation` builds them with
/// `TT_GEN_MAX_LEN=8192 TT_GEN_CHUNKS=1024` on its default backend, `burn_tt::Tt`: the build
/// either fits, its plan written, or fails by name (a refusal for room, GDDR).
#[test]
#[ignore = "a plan: cargo xtask plan --filter fits_8192_with_chunks_of_1024"]
fn fits_8192_with_chunks_of_1024() {
    use tt_models::generate::Shapes;
    use tt_models::qwen4::model::Qwen4;
    let layers: usize = std::env::var("TT_QWEN4_LAYERS").map_or(4, |v| v.parse().unwrap());
    with_dummy_device(bench_config(), |d| {
        let (model, _) = Qwen4::<burn_tt::Tt>::qwen4_35b_a3b_for_inference(
            layers,
            burn_tt::Numerics::Performance,
            false,
            &d,
        )
        .unwrap();
        burn_tt::set_capture_reuse(d, true).unwrap();
        burn_tt::set_count_trace_bytes(d, true).unwrap();
        let t0 = Instant::now();
        let g = TracedGenerator::<_, burn_tt::Tt>::new(&model, &Shapes::new(8192, &[1024]), &d);
        eprintln!("build: {:.1} s", t0.elapsed().as_secs_f64());
        eprintln!("{}", burn_tt::startup::report());
        let g = g.unwrap_or_else(|e| panic!("8,192 positions in chunks of 1,024 do not fit: {e}"));
        finish_plan("fits_8192_with_chunks_of_1024", &g);
    });
}

/// `silicon_bench_models::inkling_traced_generation`'s build on dummy cards:
/// Inkling 2 Mini under the performance contract (`TT_INKLING_EXPERTS=bfp8`, halves on two
/// cards), its traces built as the benchmark builds them. No generation.
#[test]
#[ignore = "a plan: cargo xtask plan --filter inkling_traced_generation"]
fn inkling_traced_generation() {
    inkling_on(false);
}

fn inkling_on(held: bool) {
    use tt_models::generate::Shapes;
    use tt_models::inkling::{Inkling, INKLING_2_MINI};
    use tt_models::quant::Format;
    let experts = match std::env::var("TT_INKLING_EXPERTS").as_deref() {
        Ok("bfp8") => Format::Bfp8,
        _ => Format::Bfp4,
    };
    with_dummy_device(bench_config(), |d| {
        let tp = burn_tt::tp::cards_of(&burn_tensor::Tensor::<burn_tt::Tt, 1>::zeros([1], &d)) > 1;
        let mut config = tt_models::inkling::InklingConfig {
            expert_halves: tp,
            ..INKLING_2_MINI
        };
        // `TT_INKLING_LAYERS=n`: the first n layers, no loop (host memory beside other runs).
        if let Ok(n) = std::env::var("TT_INKLING_LAYERS") {
            // At most `loop_start` (6): a model stops before the loop or contains it.
            config.layers = n.parse().unwrap();
        }
        let t0 = Instant::now();
        let (model, _) = Inkling::<burn_tt::Tt>::pretrained_for_inference(
            &config,
            burn_tt::Numerics::Performance,
            experts,
            &d,
        )
        .unwrap();
        let model = model.place_experts_if_halves().unwrap();
        eprintln!("load: {:.1} s", t0.elapsed().as_secs_f64());
        burn_tt::set_capture_reuse(d, true).unwrap();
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
        burn_tt::reset_fusion_counters();
        burn_tt::set_count_trace_bytes(d, true).unwrap();
        finish_plan_held("inkling_traced_generation", held, || {
            let t0 = Instant::now();
            let g = TracedGenerator::new(&model, &shapes, &d);
            eprintln!("build: {:.1} s", t0.elapsed().as_secs_f64());
            eprintln!("{}", burn_tt::startup::report());
            g.unwrap()
        });
    });
}

/// What an eager prefill chunk costs the host, by stage (`docs/learnings/failed-approaches.md`):
/// Inkling 2 Mini as `inkling_traced_generation` loads it, then `TT_EAGER_PASSES` (default 3) eager
/// chunks of `TT_GEN_CHUNKS`'s first size (default 512) over a `TT_GEN_MAX_LEN` cache (default
/// 1,024), each synced. Prints each pass's wall time and the session's host stages
/// (`burn_tt::host_stage_times`, card 0) over the last pass alone: a warm pass, not a warm-up's.
/// A dummy card moves nothing and its writes are memory, so this is the host's own work; the PCIe
/// writes it would make on a card are priced apart, from the stages' write calls. No plan written.
#[test]
#[ignore = "a measurement: cargo test -p tt-tests --release --test plan_models -- --ignored inkling_eager_chunk_host_stages"]
fn inkling_eager_chunk_host_stages() {
    use burn_tensor::{Int, Tensor, TensorData};
    use tt_models::generate::FixedShapeDecoder;
    use tt_models::inkling::{Inkling, INKLING_2_MINI};
    use tt_models::quant::Format;
    let experts = match std::env::var("TT_INKLING_EXPERTS").as_deref() {
        Ok("bfp4") => Format::Bfp4,
        _ => Format::Bfp8,
    };
    let env = |k: &str, d: usize| std::env::var(k).map_or(d, |v| v.parse().unwrap());
    let c = std::env::var("TT_GEN_CHUNKS")
        .ok()
        .and_then(|v| v.split(',').next().map(|s| s.parse().unwrap()))
        .unwrap_or(512);
    let max_len = env("TT_GEN_MAX_LEN", 1024);
    let passes = env("TT_EAGER_PASSES", 3);
    with_dummy_device(bench_config(), |d| {
        let tp = burn_tt::tp::cards_of(&Tensor::<burn_tt::Tt, 1>::zeros([1], &d)) > 1;
        let mut config = tt_models::inkling::InklingConfig {
            expert_halves: tp,
            ..INKLING_2_MINI
        };
        if let Ok(n) = std::env::var("TT_INKLING_LAYERS") {
            config.layers = n.parse().unwrap();
        }
        let t0 = Instant::now();
        let (model, _) = Inkling::<burn_tt::Tt>::pretrained_for_inference(
            &config,
            burn_tt::Numerics::Performance,
            experts,
            &d,
        )
        .unwrap();
        let model = model.place_experts_if_halves().unwrap();
        eprintln!(
            "load: {:.1} s; tensor parallel: {tp}",
            t0.elapsed().as_secs_f64()
        );
        let cache = model.new_cache(max_len, &d);
        let stages = || burn_tt::host_stage_times(d).unwrap();
        let mut before = Vec::new();
        for pass in 0..passes {
            if pass + 1 == passes {
                before = stages();
            }
            let t = Instant::now();
            let tokens = Tensor::<burn_tt::Tt, 2, Int>::from_data(
                TensorData::new((0..c as i32).map(|i| 1 + i % 1000).collect(), [1, c]),
                &d,
            );
            let start =
                Tensor::<burn_tt::Tt, 1, Int>::from_data(TensorData::new(vec![0i32], [1]), &d);
            let last = Tensor::<burn_tt::Tt, 1, Int>::from_data(
                TensorData::new(vec![c as i32 - 1], [1]),
                &d,
            );
            let (logits, _) = burn_tt::with_numerics(burn_tt::Numerics::Performance, || {
                model.chunk(tokens, start, last, max_len, &cache)
            });
            let _ = logits.into_data();
            eprintln!(
                "EAGER pass {pass}: chunk {c} rows over {max_len}: {:.1} ms",
                t.elapsed().as_secs_f64() * 1e3
            );
        }
        let after = stages();
        for (name, ms, count, writes) in &after {
            let (b_ms, b_count, b_writes) = before
                .iter()
                .find(|s| &s.0 == name)
                .map_or((0.0, 0, 0), |s| (s.1, s.2, s.3));
            eprintln!(
                "EAGER stage {name}: {:.1} ms x{} writes {}",
                ms - b_ms,
                count - b_count,
                writes - b_writes
            );
        }
    });
}

/// The host's part of a chunk replay, by stage, on one dummy card: `TT_QWEN4_LAYERS` layers of
/// Qwen4-35B-A3B prefilling `TT_REPLAY_CHUNKS` chunks of `TT_GEN_CHUNKS` rows over a cache of
/// `TT_GEN_MAX_LEN` positions, one trace replayed again and again as a long prompt's is, each
/// chunk's stages (`Session::host_times`) listed by their median and least. The dummy takes every
/// list the moment it is queued, so this is what the host computes, not what it waits for or what
/// its writes cost over PCIe. `TT_PROBE_REPLAY_WALK=1` is the arm that keeps no records.
///
/// First the records themselves, on a model's own traces: two prompts, each followed by decode
/// steps, whose trace's programs take the chunk's room, every kept record checked against the walk
/// (`check_replay_records`): a wrong one fails the replay. The third chunk of a prompt on is kept.
#[test]
#[ignore = "a measurement: cargo test -p tt-tests --release --test plan_models -- --ignored chunk_replay_host_stages"]
fn chunk_replay_host_stages() {
    use tt_models::generate::{Draws, Shapes};
    use tt_models::qwen4::model::Qwen4;
    type B = burn_tt::TtBackend;
    let env = |k: &str, d: usize| std::env::var(k).map_or(d, |v| v.parse().unwrap());
    let (layers, rows) = (env("TT_QWEN4_LAYERS", 4), env("TT_GEN_CHUNKS", 256));
    let (max_len, chunks) = (env("TT_GEN_MAX_LEN", 8448), env("TT_REPLAY_CHUNKS", 24));
    with_dummy_device(bench_config(), |d| {
        let (model, _) = Qwen4::<B>::qwen4_35b_a3b_for_inference(
            layers,
            burn_tt::Numerics::Performance,
            false,
            &d,
        )
        .unwrap();
        burn_tt::set_capture_reuse(d, true).unwrap();
        let shapes = Shapes::new(max_len, &[rows])
            .with_prefixes(&[])
            .with_steps(&[]);
        let g = TracedGenerator::<_, B>::new(&model, &shapes, &d).unwrap();
        let prompt: Vec<i32> = (0..(rows * chunks) as i32).map(|i| 1 + i % 1000).collect();
        let stage = |name: &str| {
            let all = burn_tt::host_stage_times(d).unwrap();
            all.into_iter().find(|s| s.0 == name).unwrap().2
        };
        tt_kernels::session::check_replay_records(true);
        for _ in 0..2 {
            let (kept, all) = (stage("RestoreKept"), stage("Restore"));
            let mut draws = Draws::new(0);
            g.prefill_token(&prompt, &mut draws).unwrap();
            let (kept, all) = (stage("RestoreKept") - kept, stage("Restore") - all);
            eprintln!("CHECKED {layers} layers: {kept} of {all} unit restores kept");
            if std::env::var("TT_PROBE_REPLAY_WALK").is_err() {
                assert!(kept > 0, "no replay's records were kept");
            }
            let before = stage("RestoreKept");
            for step in 0..3 {
                g.decode_token(1, prompt.len() + step, &mut draws).unwrap();
            }
            eprintln!("decode steps: {} kept", stage("RestoreKept") - before);
        }
        tt_kernels::session::check_replay_records(false);
        let mut seen: std::collections::BTreeMap<String, Vec<f64>> = Default::default();
        let totals = || burn_tt::host_stage_times(d).unwrap();
        for pass in 0..env("TT_REPLAY_PASSES", 5) {
            let before = totals();
            let t = Instant::now();
            g.prefill_token(&prompt, &mut Draws::new(0)).unwrap();
            let wall = t.elapsed().as_secs_f64() * 1e3 / chunks as f64;
            eprintln!("pass {pass}: {wall:.2} ms a chunk");
            for ((name, ms, ..), (_, b, ..)) in totals().into_iter().zip(before) {
                seen.entry(name).or_default().push((ms - b) / chunks as f64);
            }
        }
        for (name, mut ms) in seen {
            ms.sort_by(f64::total_cmp);
            if ms[ms.len() - 1] > 0.0 {
                eprintln!(
                    "STAGE {layers} layers, {rows} rows, {name}: median {:.3} ms a chunk, least {:.3}",
                    ms[ms.len() / 2],
                    ms[0]
                );
            }
        }
    });
}

/// `silicon_bench_glimmer::glimmer_half_layers`'s traces: `TT_GEN_LAYERS` (1), `TT_GEN_MAX_LEN`
/// (1024), `TT_GEN_SLOTS` (1), `TT_GEN_CHUNKS` (`960`) and `TT_GEN_ROUNDS` (none). Every capture must be its plan's: one that is
/// not runs without L1 residency.
#[test]
#[ignore = "a plan: cargo xtask plan --filter glimmer_half_layers"]
fn glimmer_half_layers() {
    use tt_models::glimmer::checkpoint::Checkpoint;
    use tt_models::glimmer::dflash::{DFlashConfig, MUSE_GLIMMER_1_5_DFLASH};
    use tt_models::glimmer::sharded::ShardedGlimmer;
    use tt_models::glimmer::traced::{card_storage, Plan, Traced};
    use tt_models::glimmer::MUSE_GLIMMER_1_5;
    let number = |key: &str, default: usize| -> usize {
        std::env::var(key).map_or(default, |v| v.parse().unwrap())
    };
    let depth = number("TT_GEN_LAYERS", 1);
    with_dummy_device(bench_config(), |d| {
        burn_tt::set_capture_reuse(d, true).unwrap();
        let weights = Checkpoint::muse_glimmer_1_5(depth).unwrap();
        let config = &MUSE_GLIMMER_1_5;
        let model =
            ShardedGlimmer::<burn_tt::Tt>::lone(config, depth, &weights, &card_storage(), &d, 2);
        // With `TT_GEN_ROUNDS`, the draft too, as `silicon_bench_glimmer` gives it to few layers.
        let rounds: Vec<usize> = std::env::var("TT_GEN_ROUNDS").map_or(Vec::new(), |v| {
            v.split(',').map(|r| r.trim().parse().unwrap()).collect()
        });
        let model = match rounds.is_empty() {
            true => model,
            false => {
                let taps = MUSE_GLIMMER_1_5_DFLASH.taps.iter();
                let taps: Vec<usize> = taps.map(|&l| l.min(depth - 1)).collect();
                let config = DFlashConfig {
                    taps: taps.leak(),
                    ..MUSE_GLIMMER_1_5_DFLASH
                };
                let weights = Checkpoint::muse_glimmer_1_5_draft().unwrap();
                model.with_draft(&config, &weights, &card_storage())
            }
        };
        let mut plan = Plan::for_context(
            number("TT_GEN_MAX_LEN", 1024),
            number("TT_GEN_SLOTS", 1),
            &std::env::var("TT_GEN_CHUNKS").map_or(vec![960], |v| {
                v.split(',').map(|c| c.parse().unwrap()).collect()
            }),
        );
        plan.rounds = rounds;
        let t0 = Instant::now();
        let g = Traced::new(&model, &plan).unwrap();
        eprintln!("build: {:.1} s", t0.elapsed().as_secs_f64());
        let lists = g.lists().unwrap();
        let mb = |b: u64| b as f64 / 1e6;
        for (what, bytes) in g.taken() {
            let of = lists.iter().find(|(key, _)| key == what);
            let [l, p] = of.map_or([0; 2], |&(_, b)| b);
            eprintln!(
                "TAKEN {what}: {:.1} MB, of it lists {:.1}, programs {:.1}",
                mb(*bytes),
                mb(l),
                mb(p)
            );
        }
        let (fullest, all) = burn_tt::gddr_free_bytes(d).unwrap();
        eprintln!("FIT: GDDR free {all} B, {fullest} B on the fullest channel");
        let report = burn_tt::startup::report().to_string();
        eprintln!("{report}");
        assert!(
            !report.contains("capture refused"),
            "a trace without its L1 plan"
        );
    });
}

/// Muse Glimmer's weights alone on two dummy cards, as the server loads them: how long the host takes, by stage of
/// the load. `TT_GEN_LAYERS` (default all).
#[test]
#[ignore = "pretrained weights, dummy cards: cargo test --release -p tt-tests --test plan_models -- --ignored glimmer_load"]
fn glimmer_load() {
    use tt_models::glimmer::checkpoint::Checkpoint;
    use tt_models::glimmer::sharded::ShardedGlimmer;
    use tt_models::glimmer::traced::card_storage;
    use tt_models::glimmer::MUSE_GLIMMER_1_5;
    use tt_models::parallel::RingLink;
    let depth =
        std::env::var("TT_GEN_LAYERS").map_or(MUSE_GLIMMER_1_5.layers, |v| v.parse().unwrap());
    let d = [0, 1].map(burn_tt::TtDevice::new);
    let _guards = burn_tt::mesh_pair::attach_with_opener(
        tt_dummy::DummyOpener::new(tt_dummy::Fixture::from_env().unwrap()),
        d,
        burn_tt::TileChoice::All,
        burn_tt::mesh_pair::PairConfig::default(),
    )
    .unwrap();
    burn_tt::startup::reset();
    let t0 = Instant::now();
    let weights = Checkpoint::muse_glimmer_1_5(depth).unwrap();
    let model = ShardedGlimmer::<burn_tt::Tt>::new(
        &MUSE_GLIMMER_1_5,
        depth,
        &weights,
        &card_storage(),
        &d,
        std::sync::Arc::new(RingLink),
    );
    let queued = t0.elapsed().as_secs_f64();
    let left = d.map(|d| burn_tt::gddr_free_bytes(d).unwrap());
    eprintln!(
        "load: {:.1} s, its last job queued after {queued:.1} s; free {left:?}",
        t0.elapsed().as_secs_f64()
    );
    eprintln!("{}", burn_tt::startup::report());
    drop(model);
}

/// `tt-serve`'s Muse Glimmer 1.5 on two dummy cards joined by their links, half of every layer on
/// each: a capture on both cards at once with the cards' exchanges in it, and what its caches and traces
/// take. `TT_GEN_LAYERS` (2), `TT_GEN_MAX_LEN` (1024), `TT_GEN_SLOTS` (1), `TT_GEN_CHUNKS` (`960`) and
/// `TT_GEN_ROUNDS` (none; with few layers the draft taps the last of them). Every capture must be its
/// plan's, as in [`glimmer_half_layers`].
#[test]
#[ignore = "a plan: cargo xtask plan --filter glimmer_on_a_pair"]
fn glimmer_on_a_pair() {
    use tt_models::glimmer::checkpoint::Checkpoint;
    use tt_models::glimmer::dflash::{DFlashConfig, MUSE_GLIMMER_1_5_DFLASH};
    use tt_models::glimmer::sharded::ShardedGlimmer;
    use tt_models::glimmer::traced::{card_storage, Plan, Traced};
    use tt_models::glimmer::MUSE_GLIMMER_1_5;
    use tt_models::parallel::RingLink;
    let list = |key: &str| -> Option<Vec<usize>> {
        let v = std::env::var(key).ok()?;
        Some(v.split(',').map(|s| s.trim().parse().unwrap()).collect())
    };
    let number = |key: &str, default: usize| list(key).map_or(default, |v| v[0]);
    let depth = number("TT_GEN_LAYERS", 2);
    let devices = [0, 1].map(burn_tt::TtDevice::new);
    let _guards = burn_tt::mesh_pair::attach_with_opener(
        tt_dummy::DummyOpener::new(tt_dummy::Fixture::from_env().unwrap()),
        devices,
        burn_tt::TileChoice::All,
        burn_tt::mesh_pair::PairConfig {
            fidelity: tt_models::glimmer::traced::FIDELITY,
            ..Default::default()
        },
    )
    .unwrap();
    for d in devices {
        burn_tt::set_capture_reuse(d, true).unwrap();
    }
    let free = |when: &str| {
        let (fullest, all) = burn_tt::gddr_free_bytes(devices[0]).unwrap();
        let [fullest, all] = [fullest, all].map(|b| b as f64 / 1e9);
        eprintln!("FIT {when}: {all:.3} GB free a card, {fullest:.3} on the fullest channel");
    };
    free("empty");
    let weights = Checkpoint::muse_glimmer_1_5(depth).unwrap();
    let model = ShardedGlimmer::<burn_tt::Tt>::new(
        &MUSE_GLIMMER_1_5,
        depth,
        &weights,
        &card_storage(),
        &devices,
        std::sync::Arc::new(RingLink),
    );
    let rounds = list("TT_GEN_ROUNDS").unwrap_or_default();
    let model = match rounds.is_empty() {
        true => model,
        false => {
            let taps = MUSE_GLIMMER_1_5_DFLASH.taps.iter();
            let taps: Vec<usize> = taps.map(|&l| l.min(depth - 1)).collect();
            let config = DFlashConfig {
                taps: taps.leak(),
                ..MUSE_GLIMMER_1_5_DFLASH
            };
            let weights = Checkpoint::muse_glimmer_1_5_draft().unwrap();
            model.with_draft(&config, &weights, &card_storage())
        }
    };
    free("loaded");
    let mut plan = Plan::for_context(
        number("TT_GEN_MAX_LEN", 1024),
        number("TT_GEN_SLOTS", 1),
        &list("TT_GEN_CHUNKS").unwrap_or(vec![960]),
    );
    plan.rounds = rounds;
    let t0 = Instant::now();
    let g = Traced::new(&model, &plan).unwrap();
    eprintln!("build: {:.1} s", t0.elapsed().as_secs_f64());
    for (what, bytes) in g.taken() {
        eprintln!("TAKEN {what}: {:.1} MB a card", *bytes as f64 / 1e6);
    }
    free("built");
    let left = || devices.map(|d| burn_tt::gddr_free_bytes(d).unwrap());
    let before = left();
    for slot in (0..plan.slots).cycle().take(2 * plan.slots) {
        let t = Instant::now();
        g.park(slot, 0).unwrap();
        eprintln!(
            "PARK slot {slot}: {:.2} ms",
            t.elapsed().as_secs_f64() * 1e3
        );
    }
    assert_eq!(left(), before, "GDDR the first request still had to take");
    burn_tt::snapshot::wait();
    eprintln!("{} builds put back", burn_tt::snapshot::restored());
    let report = burn_tt::startup::report().to_string();
    eprintln!("{report}");
    assert!(
        !report.contains("capture refused"),
        "a trace without its L1 plan"
    );
}
