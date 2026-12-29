//! Muse Glimmer 1.5 on two cards, tensor parallel, against its reference (crates/tt-models/src/glimmer/README.md).

use std::ops::Range;
use std::sync::Arc;

use burn::tensor::backend::Backend;
use burn::tensor::{DType, Int, Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use burn_tt::storage::{RowSource, Rows};
use burn_tt::Tt;
use tt_models::generate::{Draws, Sampler};
use tt_models::glimmer::checkpoint::Checkpoint;
use tt_models::glimmer::sharded::{Eager, Like, Likeness, Reads, ShardedGlimmer, Storage, Weights};
use tt_models::glimmer::traced::{card_storage, Plan, Traced, TracedTexts, FIDELITY};
use tt_models::glimmer::{Glimmer, MUSE_GLIMMER_1_5};
use tt_models::llama::Precision;
use tt_models::parallel::{RingLink, SameDevice};
use tt_models::prompt_sets::{agreement, muse_glimmer_1_5::CASES, pearson};
use tt_models::quant::{bfp_round_trip, Format};
use tt_tests::burn_device::{with_device, with_mesh_pair, Config};

/// burn-flex's F32 logits at every position that predicts a continuation token, each case in one
/// teacher-forced pass, each layer read from the checkpoint once.
fn teacher() -> Vec<Vec<Vec<f32>>> {
    let (shell, _) = Glimmer::<Flex>::muse_glimmer_1_5(0, Precision::F32, &FlexDevice).unwrap();
    let forced = |c: &tt_models::prompt_sets::Case| {
        [c.prompt, &c.continuation[..c.continuation.len() - 1]].concat()
    };
    let ids: Vec<Vec<i32>> = CASES.iter().map(forced).collect();
    let ids: Vec<&[i32]> = ids.iter().map(Vec::as_slice).collect();
    let layer =
        |i| Glimmer::<Flex>::muse_glimmer_1_5_layer(i, Precision::F32, &FlexDevice).map(|(l, _)| l);
    let logits = shell
        .streamed_logits_of(
            &ids,
            MUSE_GLIMMER_1_5.layers,
            DType::F32,
            &FlexDevice,
            layer,
        )
        .unwrap();
    let rows = |(c, logits): (&tt_models::prompt_sets::Case, Tensor<Flex, 2>)| {
        let [_, vocab] = logits.dims();
        let flat = logits.into_data().to_vec::<f32>().unwrap();
        let rows = flat.chunks(vocab).skip(c.prompt.len() - 1);
        rows.map(<[f32]>::to_vec).collect()
    };
    CASES.iter().zip(logits).map(rows).collect()
}

/// The model's matrices and what holds them: BFP8, or as `tt-quant export` left them in
/// `TT_QUANT_CHECKPOINT`.
fn whole_checkpoint() -> (String, Checkpoint) {
    let depth = MUSE_GLIMMER_1_5.layers;
    match std::env::var_os("TT_QUANT_CHECKPOINT") {
        None => ("BFP8".into(), Checkpoint::muse_glimmer_1_5(depth).unwrap()),
        Some(dir) => {
            let dir = std::path::PathBuf::from(dir);
            let read = Checkpoint::muse_glimmer_1_5_quantized(&dir, depth).unwrap();
            (dir.display().to_string(), read)
        }
    }
}

/// The whole model under the performance contract (BFP8 matrices, BF16 activations, table, keys and
/// values), teacher-forced over HuggingFace's prompt set: each case's prompt a chunk into the
/// staging cache and a slot of its own, then the four continuations decoded **at once**, a token of
/// each a step; then again by passes of eight tokens a slot, as a round checks its drafts
/// (crates/tt-models/src/glimmer/README.md).
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask fetch-weights --model muse-glimmer-1.5, then cargo xtask silicon --release --device 0 --filter step398_glimmer::four_seq"
)]
fn four_sequences_on_two_cards_agree_with_transformers() {
    let flex = tt_ttsim::outside_fork(teacher);
    with_mesh_pair(whole_grid(), |devices| {
        for d in devices {
            burn_tt::set_capture_reuse(d, true).unwrap();
        }
        let (held, weights) = whole_checkpoint();
        let model = ShardedGlimmer::<Tt>::new(
            &MUSE_GLIMMER_1_5,
            MUSE_GLIMMER_1_5.layers,
            &weights,
            &card_storage(),
            &devices,
            Arc::new(RingLink),
        );
        const ROWS: usize = 8;
        let plan = Plan {
            checks: vec![ROWS],
            ..Plan::for_context(3840, CASES.len(), &[960])
        };
        let g = Traced::new(&model, &plan).unwrap();
        let mut got: Vec<Vec<Vec<f32>>> = Vec::new();
        for (slot, case) in CASES.iter().enumerate() {
            got.push(vec![g.chunk_logits(case.prompt, 0).unwrap()]);
            g.commit(slot, case.prompt.len()).unwrap();
        }
        let longest = CASES.iter().map(|c| c.continuation.len()).max().unwrap();
        for i in 0..longest - 1 {
            // A finished case's slot goes on with a token at position 0.
            let going = |c: &&tt_models::prompt_sets::Case| i + 1 < c.continuation.len();
            let at = |c: &tt_models::prompt_sets::Case| match going(&c) {
                true => (c.continuation[i], c.prompt.len() + i),
                false => (0, 0),
            };
            let (tokens, positions): (Vec<_>, Vec<_>) = CASES.iter().map(at).unzip();
            let rows = g.step_logits(&tokens, &positions).unwrap();
            for ((got, row), case) in got.iter_mut().zip(rows).zip(&CASES) {
                if going(&case) {
                    got.push(row);
                }
            }
        }
        // The same positions again by passes, from the prompts read again: the slot of the case that
        // finished first has had its prompt's first position written over since.
        let mut checked: Vec<Vec<Vec<f32>>> = Vec::new();
        for (slot, case) in CASES.iter().enumerate() {
            checked.push(vec![g.chunk_logits(case.prompt, 0).unwrap()]);
            g.commit(slot, case.prompt.len()).unwrap();
        }
        for i in (0..longest - 1).step_by(ROWS) {
            let (mut tokens, mut positions) = (Vec::new(), Vec::new());
            let fed = |c: &tt_models::prompt_sets::Case| {
                let fed = &c.continuation[..c.continuation.len() - 1];
                fed.get(i..fed.len().min(i + ROWS)).unwrap_or(&[]).to_vec()
            };
            for c in &CASES {
                let mut row = fed(c);
                positions.push(if row.is_empty() {
                    0
                } else {
                    c.prompt.len() + i
                });
                row.resize(ROWS, 0);
                tokens.extend(row);
            }
            let rows = g.check_logits(&tokens, &positions).unwrap();
            for ((checked, rows), c) in checked.iter_mut().zip(rows.chunks(ROWS)).zip(&CASES) {
                checked.extend_from_slice(&rows[..fed(c).len()]);
            }
        }
        for (how, got) in [
            ("a token a step", got),
            ("checked eight at a time", checked),
        ] {
            for i in 0..CASES.len() {
                let of = i..i + 1;
                let a = agreement(&CASES[of.clone()], &got[of.clone()], &flex[of]);
                println!("case {i}, {how}: {a}");
            }
            let a = agreement(&CASES, &got, &flex);
            println!("AGREEMENT Muse Glimmer 1.5, {held}, two cards, four slots, {how}: {a}");
            assert!(a.top1 >= TOP1 && a.top5 >= TOP5, "{how}: {a}");
            assert!(a.pcc_mean >= PCC, "{how}: {a}");
        }
    });
}

/// The least agreement held: the rule of the other models' gates (`step269`) with burn-flex in F32,
/// HuggingFace's own choices, as the baseline.
const TOP1: f64 = 0.98;
const TOP5: f64 = 0.98;
const PCC: f64 = 0.995;

/// The reference's answer to the first case opens so; for a few layers they are any tokens.
const FORCED: [i32; 6] = [328, 19669, 200023, 2991, 1657, 3168];
const POSITIONS: usize = 3840;
const CHUNK: usize = 960;

/// burn-flex's F32 logits of the model's first `depth` layers after `prompt` and after each of
/// [`FORCED`].
fn first_layers(depth: usize, prompt: &[i32]) -> Vec<Vec<f32>> {
    let (model, _) = Glimmer::<Flex>::muse_glimmer_1_5(depth, Precision::F32, &FlexDevice).unwrap();
    let ids = [prompt, &FORCED].concat();
    let n = ids.len();
    let ids = TensorData::new(ids, [1, n]);
    let hidden = model.hidden(
        Tensor::from_data(ids, &FlexDevice),
        &mut model.cache(n, DType::F32, &FlexDevice),
        DType::F32,
    );
    let (width, rows) = (hidden.dims()[2], FORCED.len() + 1);
    let last = hidden.narrow(1, n - rows, rows);
    let logits = model.logits(last.reshape([rows, width]));
    let flat = logits.into_data().to_vec::<f32>().unwrap();
    let vocab = flat.len() / rows;
    flat.chunks(vocab).map(<[f32]>::to_vec).collect()
}

/// The same rows by `model`'s passes run eagerly: the prompt a chunk, then a step a token.
fn eagerly(model: &ShardedGlimmer<Tt>) -> Vec<Vec<f32>> {
    let devices = model.devices();
    let mut cache = model.cache(POSITIONS, 1, CHUNK);
    let ids = |v: Vec<i32>| -> Vec<Tensor<Tt, 2, Int>> {
        let data = TensorData::new(v.clone(), [1, v.len()]);
        let on = devices.iter().map(|d| Tensor::from_data(data.clone(), d));
        on.collect()
    };
    let at = |p: usize| -> Vec<Tensor<Tt, 1, Int>> {
        let data = TensorData::new(vec![p as i32], [1]);
        let on = devices.iter().map(|d| Tensor::from_data(data.clone(), d));
        on.collect()
    };
    let read = |parts: Vec<Tensor<Tt, 2>>| -> Vec<f32> {
        let parts = parts.into_iter().map(|p| p.into_data().convert::<f32>());
        parts.flat_map(|p| p.to_vec::<f32>().unwrap()).collect()
    };
    let prompt = CASES[0].prompt;
    burn_tt::with_numerics(burn_tt::Numerics::Performance, || {
        let mut padded = prompt.to_vec();
        padded.resize(CHUNK, 0);
        let last = at(prompt.len() - 1);
        let (y, state) = model.chunk(&ids(padded), &at(0), &last, POSITIONS, &cache);
        cache.set_state(state);
        let mut got = vec![read(y)];
        for (i, &token) in FORCED.iter().enumerate() {
            let own = at(prompt.len() + i);
            let (y, state) = model.step(&ids(vec![token]), &own, POSITIONS, &cache);
            cache.set_state(state);
            got.push(read(y));
        }
        got
    })
}

/// The same rows by `model`'s traces, `prompt` read a chunk at a time.
fn traced(model: &ShardedGlimmer<Tt>, plan: &Plan, prompt: &[i32]) -> Vec<Vec<f32>> {
    let g = Traced::new(model, plan).unwrap();
    let mut last = Vec::new();
    for (i, chunk) in prompt.chunks(CHUNK).enumerate() {
        last = g.chunk_logits(chunk, i * CHUNK).unwrap();
    }
    let mut got = vec![last];
    for (i, &token) in FORCED.iter().enumerate() {
        got.extend(g.step_logits(&[token], &[prompt.len() + i]).unwrap());
    }
    got
}

/// The least correlation of `got`'s rows with `want`'s, `-1` where one is not a number.
fn least(name: &str, got: &[Vec<f32>], want: &[Vec<f32>]) -> f64 {
    let rows = got.iter().zip(want).enumerate().map(|(i, (got, want))| {
        let bad = got.iter().filter(|x| !x.is_finite()).count();
        let r = pearson(got, want);
        println!("{name}, row {i}: correlation {r:.6}, {bad} not finite");
        if r.is_nan() {
            -1.0
        } else {
            r
        }
    });
    rows.fold(f64::INFINITY, f64::min)
}

fn whole_grid() -> Config {
    Config {
        tiles: Some(burn_tt::TileChoice::All),
        fidelity: FIDELITY,
        ..Config::default()
    }
}

/// The first layers of the model, both halves on one card and eagerly, each row's logits against
/// burn-flex's F32 model of as many layers. Layers 0 to 2 slide and 3 is global, so one layer and
/// four are every kind of layer, and tell the two apart. The answer of so few layers is noise, so
/// the logits are held by their correlation.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask fetch-weights --model muse-glimmer-1.5, then cargo xtask silicon --release --device 0 --filter step398_glimmer::the_first"
)]
fn the_first_layers_on_one_card_are_burn_flex_s() {
    let depths = [1, 4];
    let want = tt_ttsim::outside_fork(|| depths.map(|d| first_layers(d, CASES[0].prompt)));
    with_device(whole_grid(), |d| {
        for (depth, want) in depths.into_iter().zip(&want) {
            let weights = Checkpoint::muse_glimmer_1_5(depth).unwrap();
            let model = ShardedGlimmer::<Tt>::new(
                &MUSE_GLIMMER_1_5,
                depth,
                &weights,
                &card_storage(),
                &[d, d],
                Arc::new(SameDevice),
            );
            let least = least(&format!("{depth} layers"), &eagerly(&model), want);
            assert!(least >= PCC, "{least}");
        }
    });
}

/// The F32 values of a source.
fn filled(s: &dyn RowSource) -> Vec<f32> {
    let [rows, cols] = s.shape();
    let mut w = vec![0f32; rows * cols];
    s.fill(0..rows, 0..cols, &mut w, cols);
    w
}

/// `base` with its first layer's matrix of `parts` rounded to `format`, as a bank gives one.
struct Coarse<'a> {
    base: &'a Checkpoint,
    parts: &'a [&'a str],
    format: Format,
}

impl Weights for Coarse<'_> {
    fn joined(&self, parts: &[(&str, Range<usize>)], inputs: Range<usize>) -> Arc<dyn RowSource> {
        let source = self.base.joined(parts, inputs);
        match parts[0].0.strip_prefix("layers.0.") {
            Some(part) if self.parts.contains(&part) => {
                let w = bfp_round_trip(&filled(&*source), source.shape()[1], self.format);
                Arc::new(Rows::new(w, source.shape()))
            }
            _ => source,
        }
    }

    fn vector(&self, name: &str) -> Vec<f32> {
        self.base.vector(name)
    }
}

/// What each matrix of the first layer costs in BFP4 and in BFP2, against the layer all BFP8, over the
/// rows `reads` gives of a text: the mean divergence, what the mean correlation lacks of 1, and the
/// share of likeliest tokens that move. What `tt_quant::glimmer` measures.
fn costs<B: Backend>(reads: &mut dyn Reads<B>, base: &Checkpoint) -> Vec<(String, [f64; 3])> {
    let text = &CASES[0].prompt[..TEXT];
    let like = Likeness::new(reads.read(text).unwrap());
    let mut out = Vec::new();
    for (name, parts) in [
        ("self_attn.qkvg", &["self_attn.q_proj"]),
        ("self_attn.o_proj", &["self_attn.o_proj"]),
        ("mlp.gate_up", &["mlp.gate_proj"]),
        ("mlp.down_proj", &["mlp.down_proj"]),
    ] {
        for format in [Format::Bfp4, Format::Bfp2] {
            // A joined source goes by its first part.
            let coarse = Coarse {
                base,
                parts,
                format,
            };
            reads.hold(0, name, &coarse).unwrap();
            let apart = like.compare(&reads.read(text).unwrap());
            let of = |l: &Like| [l.kl, 1.0 - l.pcc, f64::from(u8::from(!l.top1))];
            let mean = [0, 1, 2].map(|i| {
                let sum: f64 = apart.iter().map(|l| of(l)[i]).sum();
                sum / apart.len() as f64
            });
            out.push((format!("{name} {format:?}"), mean));
        }
        reads.hold(0, name, base).unwrap();
        let still = like.divergence(&reads.read(text).unwrap());
        assert!(still.iter().all(|d| d.abs() < 1e-5), "put back: {still:?}");
    }
    out
}

/// Tokens of the text, `burn_tt::attention_bounded`'s whole tiles.
const TEXT: usize = 128;

/// What a matrix costs in fewer bits, as the solver measures it: one trace of a card's half of the
/// first layer (`Echo`: not the model's answer, but every product of it), the matrix written over the
/// one it reads. Against burn-flex with the values each format holds. The solver ranks costs that lie
/// orders of magnitude apart, so a tenth of one is no matter to it; the control is the spread itself,
/// and that each matrix put back is the first one again.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask fetch-weights --model muse-glimmer-1.5, then cargo xtask silicon --release --device 0 --filter step398_glimmer::a_matrix_in"
)]
fn a_matrix_in_fewer_bits_costs_on_a_card_what_it_does_on_the_host() {
    let rows: Vec<usize> = (3..TEXT).step_by(4).collect();
    let want = tt_ttsim::outside_fork(|| {
        let base = Checkpoint::muse_glimmer_1_5(1).unwrap();
        fn held(s: Arc<dyn RowSource>, bfp8: bool, d: &FlexDevice) -> Tensor<Flex, 2> {
            let mut w = filled(&*s);
            if bfp8 {
                w = bfp_round_trip(&w, s.shape()[1], Format::Bfp8);
            }
            Tensor::from_data(TensorData::new(w, s.shape()), d)
        }
        let storage = Storage {
            matrix: &|s, _, d| held(s, true, d),
            table: &|s, d| held(s, false, d),
            operand: DType::F32,
            parts: None,
            kv: DType::F32,
        };
        let mut model =
            ShardedGlimmer::<Flex>::lone(&MUSE_GLIMMER_1_5, 1, &base, &storage, &FlexDevice, 2);
        costs(&mut Eager::new(&mut model, &storage, &rows), &base)
    });
    with_device(whole_grid(), |d| {
        let base = Checkpoint::muse_glimmer_1_5(1).unwrap();
        let storage = card_storage();
        let got = burn_tt::with_numerics(burn_tt::Numerics::Performance, || {
            let model = ShardedGlimmer::<Tt>::lone(&MUSE_GLIMMER_1_5, 1, &base, &storage, &d, 2);
            let mut reads = TracedTexts::new(&model, TEXT, &rows).unwrap();
            let started = std::time::Instant::now();
            let got = costs(&mut reads, &base);
            println!("COSTS in {:.1?}", started.elapsed());
            got
        });
        for ((name, got), (_, want)) in got.iter().zip(&want) {
            println!("COST {name}: {got:.6?} on the card, {want:.6?} on the host");
        }
        let sizes = want.iter().map(|w| w.1[0]);
        let (least, most) = sizes.fold((f64::INFINITY, 0f64), |(a, b), x| (a.min(x), b.max(x)));
        assert!(most > 10.0 * least, "the costs do not differ: {want:?}");
        for ((name, got), (_, want)) in got.iter().zip(&want) {
            for i in 0..2 {
                let far = (got[i] - want[i]).abs();
                assert!(far <= 0.1 * want[i], "{name}: {got:?}, {want:?}");
            }
        }
    });
}

/// Shard 0's traced logits after a prompt chunk and six steps, four layers, with the chunk's products
/// as weight streams (`tt_kernels::matmul::weight_stream`) and as blocked ones: the same bits. One
/// card, so not the model's answer (`glimmer::sharded::Echo`), but every product of a chunk.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask fetch-weights --model muse-glimmer-1.5, then cargo xtask silicon --release --device 0 --filter step398_glimmer::a_chunk_s"
)]
fn a_chunk_s_streamed_products_keep_every_logit() {
    use tt_kernels::matmul::weight_stream::built;
    // Each arm is a process: the switch is read as its session opens, the logits left in a file.
    let arm = |stream: bool| {
        let at = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("step398-{}-{stream}", std::process::id()));
        std::env::set_var("TT_WEIGHT_STREAM", if stream { "1" } else { "0" });
        with_device(whole_grid(), |d| {
            burn_tt::set_capture_reuse(d, true).unwrap();
            let weights = Checkpoint::muse_glimmer_1_5(4).unwrap();
            let storage = card_storage();
            let model = ShardedGlimmer::<Tt>::lone(&MUSE_GLIMMER_1_5, 4, &weights, &storage, &d, 2);
            let plan = Plan::for_context(POSITIONS, 1, &[CHUNK]);
            let got = traced(&model, &plan, CASES[0].prompt);
            println!("STREAMS {stream}: {} products built", built());
            // Four products a layer, or none.
            assert!(if stream { built() >= 16 } else { built() == 0 });
            let bytes: Vec<u8> = got.concat().iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(&at, bytes).unwrap();
        });
        let bytes = std::fs::read(&at).unwrap();
        std::fs::remove_file(&at).unwrap();
        let bits = |b: &[u8]| u32::from_le_bytes(b.try_into().unwrap());
        bytes.chunks_exact(4).map(bits).collect::<Vec<u32>>()
    };
    let (want, got) = (arm(false), arm(true));
    std::env::remove_var("TT_WEIGHT_STREAM");
    assert_eq!(want.len(), got.len());
    assert!(want.iter().all(|&x| f32::from_bits(x).is_finite()));
    let first = &want[..want.len() / (FORCED.len() + 1)];
    assert!(first.iter().any(|x| x != &first[0]), "logits of one value");
    let differ = want.iter().zip(&got).filter(|(x, y)| x != y).count();
    assert_eq!(differ, 0, "of {} logits", want.len());
}

/// The first four layers with a half on each card, eagerly and by their traces: what
/// [`the_first_layers_on_one_card_are_burn_flex_s`] leaves out is the exchange, and the captures.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask fetch-weights --model muse-glimmer-1.5, then cargo xtask silicon --release --device 0 --filter step398_glimmer::four_layers"
)]
fn four_layers_on_two_cards_are_burn_flex_s() {
    let want = tt_ttsim::outside_fork(|| first_layers(4, CASES[0].prompt));
    with_mesh_pair(whole_grid(), |devices| {
        for d in devices {
            burn_tt::set_capture_reuse(d, true).unwrap();
        }
        let weights = Checkpoint::muse_glimmer_1_5(4).unwrap();
        let model = ShardedGlimmer::<Tt>::new(
            &MUSE_GLIMMER_1_5,
            4,
            &weights,
            &card_storage(),
            &devices,
            Arc::new(RingLink),
        );
        let eager = least("eager", &eagerly(&model), &want);
        let traced = least(
            "traced",
            &traced(
                &model,
                &Plan::for_context(POSITIONS, 1, &[CHUNK]),
                CASES[0].prompt,
            ),
            &want,
        );
        assert!(eager >= PCC && traced >= PCC, "{eager} {traced}");
        checks_drafted_tokens(&model, CASES[0].prompt, &want);
    });
}

/// `prompt` in one slot of two and [`FORCED`] after it by passes of eight tokens a slot, as a draft's
/// are checked: two right ones and six others, then from the first refused on, the other four and two
/// more. Each right token's row is `want`'s; the control, a refused token's, is not.
fn checks_drafted_tokens(model: &ShardedGlimmer<Tt>, prompt: &[i32], want: &[Vec<f32>]) {
    const ROWS: usize = 8;
    let plan = Plan {
        slots: 2,
        checks: vec![ROWS],
        ..Plan::for_context(POSITIONS, 2, &[CHUNK])
    };
    let g = Traced::new(model, &plan).unwrap();
    let mut got = vec![g.chunk_logits(prompt, 0).unwrap()];
    g.commit(1, prompt.len()).unwrap();
    let other = 1000;
    let mut refused = Vec::new();
    for (from, right) in [(0, 2), (2, 4)] {
        let mut tokens = vec![other; 2 * ROWS];
        tokens[ROWS..ROWS + right].copy_from_slice(&FORCED[from..from + right]);
        let rows = g.check_logits(&tokens, &[0, prompt.len() + from]).unwrap();
        got.extend_from_slice(&rows[ROWS..ROWS + right]);
        if from == 0 {
            refused = rows[ROWS + right].clone();
        }
    }
    let least = least("checked eight at a time", &got, want);
    let refused = pearson(&refused, &want[3]);
    println!("after a refused token: {refused:.6}");
    assert!(least >= PCC && refused < least, "{least} {refused}");
    draws_from_short_lists_as_from_every_logit(&g, prompt);
}

/// A pass whose rows are drawn reads back short lists of each: the tokens are those drawn from every
/// logit, which the pass left on the cards ([`Traced::choose_again`]). The control draws with another
/// number.
fn draws_from_short_lists_as_from_every_logit(g: &Traced<'_, Tt>, prompt: &[i32]) {
    let sampler = Sampler::Sample {
        temperature: 1.0,
        top_k: Some(64),
        top_p: Some(0.95),
        seed: 0,
    };
    let again = |slot, position, draws: &mut Draws| {
        g.choose_again(slot, position, &|_| true, &sampler, draws)
            .unwrap()
    };
    let last = prompt.len() - 1;
    let (mut drawn, mut apart) = (Vec::new(), 0);
    for seed in 0..24 {
        let [mut draws, mut same, mut other] = [seed, seed, seed + 1000].map(Draws::new);
        let token = g.chunk(prompt, 0, Some((&sampler, &mut draws))).unwrap();
        let token = token.expect("a token drawn");
        assert_eq!(token, again(0, last, &mut same), "seed {seed}");
        apart += usize::from(token != again(0, last, &mut other));
        drawn.push(token);
    }
    drawn.sort_unstable();
    drawn.dedup();
    println!("{} tokens drawn, {apart} of 24 apart", drawn.len());
    assert!(drawn.len() > 1 && apart > 0, "every draw is one token");
}

/// A prompt of 4,797 tokens through the first four layers on both cards, by their traces: past the
/// sliding layers' window (2,048), round their ring (the window before a chunk, and the chunk), five
/// chunks with the last one padded, and steps on both sides of position 4,800, where the global layer
/// goes over to the plan's next length. Against burn-flex, which keeps every position and masks the
/// window. The controls: each row is nearer burn-flex's answer to the prompt than its answers to two
/// altered ones, one before the window, which only the global layer sees, and one at the window's far
/// edge, in rows written before the ring came round.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask fetch-weights --model muse-glimmer-1.5, then cargo xtask silicon --release --device 0 --filter step398_glimmer::a_long"
)]
fn a_long_prompt_past_the_window_on_two_cards_is_burn_flex_s() {
    // The cases' prompts over and over: ordinary text, no two windows of it alike.
    let words = CASES.iter().flat_map(|c| c.prompt.iter().copied());
    let words: Vec<i32> = words.collect();
    let prompt: Vec<i32> = (0..4797)
        .map(|i| words[(i + i / 700) % words.len()])
        .collect();
    let [want, before, edge] = tt_ttsim::outside_fork(|| {
        [0..0, 1200..2200, 2800..2900].map(|stretch| {
            let mut prompt = prompt.clone();
            prompt[stretch].reverse();
            first_layers(4, &prompt)
        })
    });
    let plan = Plan::for_context(17_280, 1, &[CHUNK]);
    assert_eq!(plan.lens, [17_280, 4_800]);
    with_mesh_pair(whole_grid(), |devices| {
        for d in devices {
            burn_tt::set_capture_reuse(d, true).unwrap();
        }
        let weights = Checkpoint::muse_glimmer_1_5(4).unwrap();
        let model = ShardedGlimmer::<Tt>::new(
            &MUSE_GLIMMER_1_5,
            4,
            &weights,
            &card_storage(),
            &devices,
            Arc::new(RingLink),
        );
        let got = traced(&model, &plan, &prompt);
        let least = least("a long prompt", &got, &want);
        for (i, got) in got.iter().enumerate() {
            let [own, before, edge] = [&want, &before, &edge].map(|w| pearson(got, &w[i]));
            println!(
                "row {i}: {own:.6}; altered before the window {before:.6}, at its edge {edge:.6}"
            );
            assert!(own > before && own > edge, "row {i}");
        }
        assert!(least >= PCC, "{least}");
        goes_on_from_a_slot(&model, &plan, &prompt, &want);
        goes_on_from_the_host(&model, &plan, &prompt);
    });
}

/// `prompt` and [`FORCED`] left in a slot, by a chunk's commit and by steps, and gone on from after
/// other slots have been stepped and the staging cache has held another prompt: the slot copied back
/// and only what is past its last whole chunk read again, for `want`'s last row. The control: another
/// slot copied back.
fn goes_on_from_a_slot(model: &ShardedGlimmer<Tt>, plan: &Plan, prompt: &[i32], want: &[Vec<f32>]) {
    let slots = 3;
    let plan = Plan {
        slots,
        ..plan.clone()
    };
    let g = Traced::new(model, &plan).unwrap();
    let read = |prompt: &[i32]| {
        for (i, chunk) in prompt.chunks(CHUNK).enumerate() {
            g.chunk_logits(chunk, i * CHUNK).unwrap();
        }
    };
    let mut other = prompt.to_vec();
    other.reverse();
    read(&other);
    g.commit(2, other.len()).unwrap();
    read(prompt);
    g.commit(1, prompt.len()).unwrap();
    for (i, &token) in FORCED.iter().enumerate() {
        g.step_logits(&[0, token, 0], &[0, prompt.len() + i, prompt.len()])
            .unwrap();
    }
    // The slot idle, its dummy fed after what it holds; and the staging cache another's.
    let whole = [prompt, &FORCED].concat();
    for i in 0..3 {
        g.step_logits(&[1, 0, 1], &[i, whole.len(), prompt.len() + i])
            .unwrap();
    }
    read(&other[..CHUNK + 1]);
    let at = g.resumes(1, whole.len(), whole.len());
    assert_eq!(at, whole.len() / CHUNK * CHUNK);
    let from = |slot: usize, at: usize| {
        g.reload(slot, whole.len(), at).unwrap();
        let got = g.chunk_logits(&whole[at..], at).unwrap();
        pearson(&got, want.last().unwrap())
    };
    let [own, control] = [1, 2].map(|slot| from(slot, at));
    println!("gone on from slot 1 at {at}: {own:.6}; from another {control:.6}");
    assert!(own >= PCC && control < own, "{own} {control}");
    // A reply that went round the rings, then dropped: only the rings the prompt left hold the window
    // before its last whole chunk. The control: the slot's own.
    let long = 4 * CHUNK;
    for i in FORCED.len()..long {
        g.step_logits(&[0, 7, 0], &[0, prompt.len() + i, 0])
            .unwrap();
    }
    let held = prompt.len() + long;
    let at = g.resumes(1, held, prompt.len());
    assert_eq!(at, prompt.len() / CHUNK * CHUNK);
    let again = |held: usize| {
        g.reload(1, held, at).unwrap();
        g.chunk_logits(&prompt[at..], at).unwrap()
    };
    let [dropped, control] = [held, prompt.len()].map(|h| pearson(&again(h), &want[0]));
    println!("gone on from its prompt alone at {at}: {dropped:.6}; by its own rings {control:.6}");
    assert!(dropped >= PCC && control < dropped, "{dropped} {control}");
}

/// A conversation whose slot and staging cache were both given to another, gone on from by what the
/// host's memory kept of it: the logits of its next prompt are, bit for bit, those of reading it whole,
/// for one slot and for several, and only its last chunk is read again. The controls: the same tail read
/// after the other conversation, and a store with no room, which recalls nothing.
fn goes_on_from_the_host(model: &ShardedGlimmer<Tt>, plan: &Plan, prompt: &[i32]) {
    for slots in [1, 2] {
        let plan = Plan {
            slots,
            ..plan.clone()
        };
        let g = Traced::new(model, &plan).unwrap();
        let read = |prompt: &[i32], from: usize| {
            let mut last = Vec::new();
            for (i, chunk) in prompt[from..].chunks(CHUNK).enumerate() {
                last = g.chunk_logits(chunk, from + i * CHUNK).unwrap();
            }
            last
        };
        let next = [prompt, &FORCED, &prompt[..CHUNK / 2]].concat();
        let mut other = next.clone();
        other.reverse();
        let whole = read(&next, 0);

        assert_eq!(g.keep_on_host(0).unwrap(), 0);
        read(prompt, 0);
        g.commit(0, prompt.len()).unwrap();
        assert_eq!(g.recalls(&next, next.len() - 1), 0);

        assert!(g.keep_on_host(8 << 30).unwrap() >= plan.max_len);
        read(prompt, 0);
        g.commit(0, prompt.len()).unwrap();
        // A reply, which goes round the rings of the slot, and with one slot of the staging cache too.
        for (i, &token) in FORCED.iter().enumerate() {
            let (mut tokens, mut positions) = (vec![0; slots], vec![0; slots]);
            (tokens[0], positions[0]) = (token, prompt.len() + i);
            g.step_logits(&tokens, &positions).unwrap();
        }
        for slot in 0..slots {
            read(&other, 0);
            g.commit(slot, other.len()).unwrap();
        }
        let at = prompt.len() / CHUNK * CHUNK;
        let control = read(&next, at);
        assert_eq!(g.recalls(&next, next.len() - 1), at);
        // One that parts from it earlier has no rings to go on from.
        assert_eq!(g.recalls(&next, at - 1), 0);
        let t0 = std::time::Instant::now();
        assert_eq!(g.recall(&next, next.len() - 1).unwrap(), at);
        let took = t0.elapsed();
        let again = read(&next, at);
        println!(
            "{slots} slots, gone on from the host's memory at {at} in {took:?}: PCC {:.6}, the control {:.6}",
            pearson(&again, &whole),
            pearson(&control, &whole)
        );
        assert!(again == whole, "not the bits of reading it whole");
        assert!(control != whole, "the control");
    }
}

/// A prompt set aside in its slot after three chunks ([`Traced::park`]), past the window's ring, while
/// others are read and every slot is stepped, its own idle: brought back, the rest of it gives the logits
/// of reading it in one go, bit for bit. The control: the slot of the other prompt brought back.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier (cards 0 and 1): cargo xtask fetch-weights --model muse-glimmer-1.5, then cargo xtask silicon --release --device 0 --filter step398_glimmer::a_prompt_set_aside"
)]
fn a_prompt_set_aside_goes_on_bit_for_bit_on_two_cards() {
    let words = CASES.iter().flat_map(|c| c.prompt.iter().copied());
    let words: Vec<i32> = words.collect();
    let prompt: Vec<i32> = (0..5 * CHUNK + 300)
        .map(|i| words[(i + i / 700) % words.len()])
        .collect();
    let mut other = prompt[..4 * CHUNK + 100].to_vec();
    other.reverse();
    let plan = Plan {
        slots: 3,
        ..Plan::for_context(17_280, 1, &[CHUNK])
    };
    with_mesh_pair(whole_grid(), |devices| {
        for d in devices {
            burn_tt::set_capture_reuse(d, true).unwrap();
        }
        let weights = Checkpoint::muse_glimmer_1_5(4).unwrap();
        let model = ShardedGlimmer::<Tt>::new(
            &MUSE_GLIMMER_1_5,
            4,
            &weights,
            &card_storage(),
            &devices,
            Arc::new(RingLink),
        );
        let g = Traced::new(&model, &plan).unwrap();
        let read = |prompt: &[i32], from: usize| {
            let mut last = Vec::new();
            for (i, chunk) in prompt[from..].chunks(CHUNK).enumerate() {
                last = g.chunk_logits(chunk, from + i * CHUNK).unwrap();
            }
            last
        };
        let whole = read(&prompt, 0);
        for at in [CHUNK, 4 * CHUNK] {
            read(&prompt[..at], 0);
            g.park(1, at).unwrap();
            read(&other, 0);
            g.commit(2, other.len()).unwrap();
            for i in 0..8 {
                g.step_logits(&[7, 0, 9], &[i, at, other.len() + i])
                    .unwrap();
            }
            let back = |slot: usize| {
                g.reload(slot, at, at).unwrap();
                read(&prompt, at)
            };
            let (control, got) = (back(2), back(1));
            println!(
                "set aside at {at}: PCC {:.6}, the control {:.6}",
                pearson(&got, &whole),
                pearson(&control, &whole)
            );
            assert!(got == whole, "not the bits of reading it in one go");
            assert!(control != whole, "the control");
        }
    });
}
