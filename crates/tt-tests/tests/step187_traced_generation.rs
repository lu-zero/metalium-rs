//! Traced generation for any fixed-shape decoder (`tt_models::generate`): token ids in, logits
//! out, a decoder's step and its prefill chunks captured once as traces over one key/value cache
//! on the card (`burn_tt::SharedStateTraces`), then replayed for any prompt.
//!
//! The claims:
//! - **a traced generation equals the eager one, token for token and bit for bit.** The eager one
//!   is the same schedule run op by op (`generate_fixed`), and for a Llama-architecture model also
//!   the growing cache (`Llama::generate`).
//! - **The driver is not one model's.** It is checked on Llama shapes SmolLM2 does not have:
//!   - multi-head attention, and grouped-query attention 4:1;
//!   - head widths 32 and 128;
//!   - an untied head;
//!   - other rotary bases;
//!   - a width and a vocabulary that are not whole tiles.
//!
//!   It is also checked on a decoder that is not a Llama at all: GPT-2 style, with LayerNorm,
//!   learned positions, a fused QKV projection with biases and GELU. SmolLM2's checkpoint runs too,
//!   with the `weights` feature.
//! - **Prompts are covered in every way the schedule feeds them:** one chunk exactly, one chunk
//!   padded, several chunks with a remainder through either size.
//! - **One driver serves many prompts:** cache rows left by a longer earlier generation (and by the
//!   captures' own runs) never reach a later one.
//! - **Only the logits come back.** The lookup runs inside the trace, the host builds no op while
//!   generating, and the captures run natively.
//! - **Negative control:** the chunks captured over a cache the step never reads
//!   (`TracedGenerator::with_private_prefill`) give a different generation. The prefill's logits
//!   still agree; the decode steps do not.

mod ladder_support;

use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::tensor::activation::gelu;
use burn::tensor::backend::Backend;
use burn::tensor::module::attention;
use burn::tensor::ops::AttentionModuleOptions;
use burn::tensor::{Int, Tensor};
use burn_tt::{TtBackend, TtDevice};
use ladder_support::{assert_same, bits, generate, prompt, traced, traced_equals_eager};
use tt_models::generate::{
    generate_fixed, FixedShapeCache, FixedShapeDecoder, GenerateError, Shapes, TracedGenerator,
};
use tt_models::kv_cache::FixedCache;
use tt_models::llama::{Llama, LlamaConfig, Precision, SMOLLM2_135M};
use tt_tests::burn_device::{with_device, Config};

const MAX_LEN: usize = 16;
const BUCKETS: [usize; 2] = [4, 8];

/// Chunks of `BUCKETS` over a cache of `MAX_LEN` positions, decode steps attending to all of them.
fn shapes() -> Shapes {
    Shapes::new(MAX_LEN, &BUCKETS)
}
/// Prompt lengths: one chunk exactly (4, 8), one padded (1, 3, 5), a chunk of 8 and the rest
/// through the 4 (9, 12).
const LENGTHS: [usize; 7] = [1, 3, 4, 5, 8, 9, 12];
/// Decode steps per prompt (the tokens chosen; one fewer are fed back).
const STEPS: usize = 3;

/// Shapes SmolLM2 does not have, each two layers.
fn synthetic_configs() -> Vec<(&'static str, LlamaConfig)> {
    let base = LlamaConfig {
        hidden: 64,
        heads: 2,
        kv_heads: 2,
        head_dim: 32,
        ff: 96,
        vocab: 100,
        layers: 2,
        rope_theta: 10_000.0,
        eps: 1e-5,
        tied_head: true,
    };
    vec![
        ("multi-head, tied, ragged vocabulary", base),
        (
            "grouped-query 4:1, untied",
            LlamaConfig {
                hidden: 128,
                heads: 4,
                kv_heads: 1,
                ff: 160,
                vocab: 64,
                rope_theta: 100_000.0,
                tied_head: false,
                ..base
            },
        ),
        (
            "head width 128, ragged width, untied",
            LlamaConfig {
                hidden: 96,
                heads: 2,
                kv_heads: 1,
                head_dim: 128,
                ff: 200,
                vocab: 77,
                rope_theta: 500_000.0,
                tied_head: false,
                ..base
            },
        ),
    ]
}

/// A Llama `model`'s traced generation of every prompt length against the eager fixed-shape
/// schedule and the growing cache.
fn check_llama(model: &Llama<TtBackend>, what: &str, lengths: &[usize], d: &TtDevice) {
    traced_equals_eager(model, &shapes(), lengths, STEPS, what, d);
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --filter step187_traced_generation"
)]
fn synthetic_llamas_generate_as_eagerly() {
    with_device(Config::default(), |d| {
        for (what, config) in synthetic_configs() {
            let model = Llama::<TtBackend>::new(&config, &d);
            check_llama(&model, what, &LENGTHS, &d);
        }
    });
}

/// The performance contract's Llama (`Llama::for_inference`): BFP8 weights, BF16 activations into
/// the products, a tied table stored once in BF16, and a BF16 KV cache whose keys and values are
/// rounded once as they are written and read as they lie by attention. Its traced generation equals
/// the eager fixed-shape schedule, token for token and bit for bit, on every synthetic shape (the
/// growing cache is F32, so it is not this contract's). The cache the generator made is BF16.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --filter step187_traced_generation"
)]
fn a_performance_contract_llama_generates_as_eagerly() {
    use burn::tensor::DType;
    with_device(Config::default(), |d| {
        for (what, config) in synthetic_configs() {
            let model = Llama::<TtBackend>::new(&config, &d)
                .for_inference(burn_tt::Numerics::Performance, Default::default());
            assert_eq!(
                model.kv_dtype(),
                DType::BF16,
                "{what}: the contract's cache"
            );
            assert_eq!(
                model.new_cache(MAX_LEN, &d).state()[0].dtype(),
                DType::BF16,
                "{what}: the cache made"
            );
            let g = traced(&model, &shapes(), &d);
            for &len in &LENGTHS {
                let p = prompt(len, config.vocab);
                let got = generate(&g, &p, STEPS);
                let fixed = generate_fixed(&model, &p, STEPS, &shapes(), &d).unwrap();
                assert_same(
                    &got,
                    &fixed,
                    &format!("{what} (performance contract), prompt {len}, eager fixed schedule"),
                );
            }
        }
    });
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --filter step187_traced_generation"
)]
fn one_driver_serves_many_prompts() {
    with_device(Config::default(), |d| {
        let (_, config) = synthetic_configs()[1];
        let model = Llama::<TtBackend>::new(&config, &d);
        let g = traced(&model, &shapes(), &d);
        // A generation filling the cache, then shorter ones over what it left.
        for (len, steps) in [(12, 5), (3, 4), (9, 2), (1, MAX_LEN)] {
            let p = prompt(len, config.vocab);
            let got = generate(&g, &p, steps);
            let want = model.generate(&p, steps, Precision::F32, &d);
            assert_same(&got, &want, &format!("prompt {len}, {steps} steps"));
        }
    });
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --filter step187_traced_generation"
)]
fn chunks_over_an_unshared_cache_diverge() {
    with_device(Config::default(), |d| {
        let (_, config) = synthetic_configs()[0];
        let model = Llama::<TtBackend>::new(&config, &d);
        let g = TracedGenerator::with_private_prefill(&model, &shapes(), &d).unwrap();
        let p = prompt(5, config.vocab);
        let got = g.generate(&p, STEPS).unwrap();
        let want = model.generate(&p, STEPS, Precision::F32, &d);
        assert_eq!(
            bits(&got.logits[0]),
            bits(&want.logits[0]),
            "the prefill itself"
        );
        assert!(
            got.logits[1..]
                .iter()
                .zip(&want.logits[1..])
                .any(|(g, w)| bits(g) != bits(w)),
            "a step that never reads the prefill's cache must diverge"
        );
    });
}

/// A chunk size whose capture the device refuses is dropped with the larger ones, the build
/// keeping the rest (`tt_models::generate::probe_refuse_chunks_from` refuses as the device would:
/// chunks past a mesh exchange's descriptors): the generator's chunks are the
/// smaller ones, and it generates as one built with them alone, bit for bit. The smallest refused
/// fails the build by name.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --filter step187_traced_generation"
)]
fn a_refused_chunk_size_is_dropped_and_the_rest_generate() {
    use tt_models::generate::probe_refuse_chunks_from;
    with_device(Config::default(), |d| {
        let (_, config) = synthetic_configs()[0];
        let model = Llama::<TtBackend>::new(&config, &d);
        let p = prompt(12, config.vocab);
        let run = |g: &TracedGenerator<'_, _, _>| {
            let r = g.generate(&p, STEPS).unwrap();
            (
                r.tokens,
                r.logits.iter().map(|l| bits(l)).collect::<Vec<_>>(),
            )
        };
        let want = run(&TracedGenerator::new(&model, &Shapes::new(MAX_LEN, &[4]), &d).unwrap());
        probe_refuse_chunks_from(Some(8));
        let g = TracedGenerator::new(&model, &shapes(), &d);
        probe_refuse_chunks_from(None);
        let g = g.expect("built with the chunks that fit");
        assert_eq!(g.shapes().chunks, vec![4], "the refused size dropped");
        assert_eq!(run(&g), want, "as built with chunks of 4");
        drop(g);
        probe_refuse_chunks_from(Some(4));
        let refused = TracedGenerator::new(&model, &shapes(), &d);
        probe_refuse_chunks_from(None);
        match refused {
            Ok(_) => panic!("a build whose smallest chunk is refused was kept"),
            Err(e) => assert!(e.to_string().contains("chunks of 4 rows"), "{e}"),
        }
    });
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --filter step187_traced_generation"
)]
fn requests_that_do_not_fit_are_refused_by_name() {
    with_device(Config::default(), |d| {
        let (_, config) = synthetic_configs()[0];
        let model = Llama::<TtBackend>::new(&config, &d);
        assert!(matches!(
            TracedGenerator::new(&model, &Shapes::new(MAX_LEN, &[4, MAX_LEN + 1]), &d),
            Err(GenerateError::Refused(_))
        ));
        let g = TracedGenerator::new(&model, &shapes(), &d).unwrap();
        assert!(matches!(
            g.generate(&prompt(12, config.vocab), 6),
            Err(GenerateError::Capacity {
                needed: 17,
                max_len: MAX_LEN
            })
        ));
        assert!(matches!(
            g.decode(0, MAX_LEN),
            Err(GenerateError::Capacity { .. })
        ));
    });
}

/// A decoder that is not a Llama: GPT-2's block (LayerNorm, learned positions, a fused QKV
/// projection with biases, multi-head attention, a GELU MLP, an untied head), over the same
/// architecture-neutral cache.
#[derive(Module, Debug)]
struct Gpt<B: Backend> {
    wte: Embedding<B>,
    wpe: Embedding<B>,
    blocks: Vec<GptBlock<B>>,
    ln_f: LayerNorm<B>,
    head: Linear<B>,
    heads: usize,
}

#[derive(Module, Debug)]
struct GptBlock<B: Backend> {
    ln_1: LayerNorm<B>,
    qkv: Linear<B>,
    proj: Linear<B>,
    ln_2: LayerNorm<B>,
    fc: Linear<B>,
    out: Linear<B>,
}

const GPT_HIDDEN: usize = 48;
const GPT_HEADS: usize = 3;
const GPT_VOCAB: usize = 90;
/// Learned positions: as many as the longest cache it runs over.
const GPT_POSITIONS: usize = LONG;

impl<B: Backend> Gpt<B> {
    fn new(layers: usize, device: &B::Device) -> Self {
        let h = GPT_HIDDEN;
        Self {
            wte: EmbeddingConfig::new(GPT_VOCAB, h).init(device),
            wpe: EmbeddingConfig::new(GPT_POSITIONS, h).init(device),
            blocks: (0..layers)
                .map(|_| GptBlock {
                    ln_1: LayerNormConfig::new(h).init(device),
                    qkv: LinearConfig::new(h, 3 * h).init(device),
                    proj: LinearConfig::new(h, h).init(device),
                    ln_2: LayerNormConfig::new(h).init(device),
                    fc: LinearConfig::new(h, 4 * h).init(device),
                    out: LinearConfig::new(4 * h, h).init(device),
                })
                .collect(),
            ln_f: LayerNormConfig::new(h).init(device),
            head: LinearConfig::new(h, GPT_VOCAB)
                .with_bias(false)
                .init(device),
            heads: GPT_HEADS,
        }
    }

    /// `c` tokens at `positions` (`[c]`, clamped into the table) through every block: the last
    /// block's output and the new state.
    fn blocks_fixed(
        &self,
        tokens: Tensor<B, 2, Int>,
        positions: Tensor<B, 1, Int>,
        cache: &GptCache<B>,
        write: &tt_models::kv_cache::FixedWrite<B>,
    ) -> (Tensor<B, 3>, Vec<Tensor<B, 4>>) {
        let [_, c] = tokens.dims();
        let (h, heads) = (GPT_HIDDEN, self.heads);
        let d = h / heads;
        let mut x = self.wte.forward(tokens) + self.wpe.forward(positions.reshape([1, c]));
        let mut state = Vec::with_capacity(2 * self.blocks.len());
        for (i, b) in self.blocks.iter().enumerate() {
            let qkv = b.qkv.forward(b.ln_1.forward(x.clone()));
            let part = |j: usize| {
                qkv.clone()
                    .slice([0..1, 0..c, j * h..(j + 1) * h])
                    .reshape([1, c, heads, d])
                    .swap_dims(1, 2)
            };
            let (k_cache, v_cache) = cache.kv.layer(i);
            let k = write.write(k_cache, part(1));
            let v = write.write(v_cache, part(2));
            let ctx = attention(
                part(0),
                write.attended(k.clone()),
                write.attended(v.clone()),
                Some(write.later()),
                None,
                AttentionModuleOptions {
                    scale: None,
                    softcap: None,
                    is_causal: false,
                },
            );
            x = x + b.proj.forward(ctx.swap_dims(1, 2).reshape([1, c, h]));
            x = x.clone() + b.out.forward(gelu(b.fc.forward(b.ln_2.forward(x))));
            state.extend([k, v]);
        }
        (x, state)
    }
}

#[derive(Clone, Debug)]
struct GptCache<B: Backend> {
    kv: FixedCache<B>,
}

impl<B: Backend> FixedShapeCache<B> for GptCache<B> {
    fn max_len(&self) -> usize {
        self.kv.max_len()
    }
    fn state(&self) -> Vec<Tensor<B, 4>> {
        self.kv.state()
    }
    fn set_state(&mut self, state: Vec<Tensor<B, 4>>) {
        self.kv.set_state(state)
    }
    fn running(&self) -> Vec<usize> {
        Vec::new()
    }
}

impl<B: Backend> FixedShapeDecoder<B> for Gpt<B> {
    type Cache = GptCache<B>;

    fn snapshot_identity(&self) -> Option<burn_tt::snapshot::Identity> {
        None
    }

    fn new_cache(&self, max_len: usize, device: &B::Device) -> GptCache<B> {
        assert!(
            max_len <= GPT_POSITIONS,
            "learned positions for {GPT_POSITIONS}"
        );
        let dtype = self.head.weight.val().dtype();
        GptCache {
            kv: FixedCache::zeros(
                self.blocks.len(),
                self.heads,
                GPT_HIDDEN / self.heads,
                max_len,
                dtype,
                device,
            ),
        }
    }

    fn chunk(
        &self,
        tokens: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        len: usize,
        cache: &GptCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let [_, c] = tokens.dims();
        let (write, own) = cache.kv.chunk_write_within(start, c, len);
        let positions = own.clamp_max(cache.kv.max_len() as i64 - 1);
        let (x, state) = self.blocks_fixed(tokens, positions, cache, &write);
        let row = self
            .ln_f
            .forward(x)
            .reshape([c, GPT_HIDDEN])
            .select(0, last)
            .reshape([1, GPT_HIDDEN]);
        (self.head.forward(row), state)
    }

    fn step(
        &self,
        token: Tensor<B, 2, Int>,
        position: Tensor<B, 1, Int>,
        len: usize,
        cache: &GptCache<B>,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let write = cache.kv.step_write_within(position.clone(), len);
        let (x, state) = self.blocks_fixed(token, position, cache, &write);
        let row = self.ln_f.forward(x).reshape([1, GPT_HIDDEN]);
        (self.head.forward(row), state)
    }
}

#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --filter step187_traced_generation"
)]
fn a_decoder_that_is_not_a_llama_generates_as_eagerly() {
    with_device(Config::default(), |d| {
        let model = Gpt::<TtBackend>::new(2, &d);
        let g = traced(&model, &shapes(), &d);
        for len in LENGTHS {
            let p = prompt(len, GPT_VOCAB);
            let got = generate(&g, &p, STEPS);
            let want = generate_fixed(&model, &p, STEPS, &shapes(), &d).unwrap();
            assert_same(&got, &want, &format!("GPT, prompt {len}"));
        }
    });
}

/// A cache long enough for decode steps of two lengths: 32 positions, then all 64.
const LONG: usize = 64;

fn long_shapes() -> Shapes {
    Shapes::new(LONG, &BUCKETS).with_steps(&[32])
}

/// Generations whose decode steps cross from the 32-position step to the 64-position one: equal
/// to the growing cache (a Llama) and to the same schedule attending to the whole cache at every
/// step (any decoder), so a step that attends to fewer positions changes no bit.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --filter step187_traced_generation"
)]
fn decode_steps_attend_only_to_the_positions_in_use() {
    with_device(Config::default(), |d| {
        let whole = Shapes::new(LONG, &BUCKETS).with_steps(&[]);
        assert_eq!(long_shapes().steps, [32, LONG]);
        assert_eq!(whole.steps, [LONG]);
        let (_, config) = synthetic_configs()[1];
        let llama = Llama::<TtBackend>::new(&config, &d);
        let g = traced(&llama, &long_shapes(), &d);
        for (len, steps) in [(28, 10), (31, 3), (33, 2)] {
            let p = prompt(len, config.vocab);
            let got = generate(&g, &p, steps);
            let growing = llama.generate(&p, steps, Precision::F32, &d);
            assert_same(
                &got,
                &growing,
                &format!("Llama, prompt {len}, growing cache"),
            );
            let all = generate_fixed(&llama, &p, steps, &whole, &d).unwrap();
            assert_same(&got, &all, &format!("Llama, prompt {len}, whole cache"));
        }
        let gpt = Gpt::<TtBackend>::new(2, &d);
        let g = traced(&gpt, &long_shapes(), &d);
        let p = prompt(28, GPT_VOCAB);
        let got = generate(&g, &p, 10);
        let all = generate_fixed(&gpt, &p, 10, &whole, &d).unwrap();
        assert_same(&got, &all, "GPT, prompt 28, whole cache");
    });
}

/// Negative control: the 32-position step replayed at a position past 32 does not see the token
/// it is given (nor the ones before it past 32), so its logits differ from the step that does.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --filter step187_traced_generation"
)]
fn a_step_attending_to_too_few_positions_diverges() {
    with_device(Config::default(), |d| {
        let (_, config) = synthetic_configs()[1];
        let model = Llama::<TtBackend>::new(&config, &d);
        let g = TracedGenerator::new(&model, &long_shapes(), &d).unwrap();
        let p = prompt(36, config.vocab);
        let _ = g.prefill(&p).unwrap();
        let short = g.decode_within(5, 36, 32).unwrap();
        let right = g.decode(5, 36).unwrap();
        let want = model.forced(&p, &[5], Precision::F32, &d).logits[1].clone();
        assert_eq!(
            bits(&right),
            bits(&want),
            "the step that attends to position 36"
        );
        assert_ne!(
            bits(&short),
            bits(&want),
            "a step attending to 32 positions must diverge"
        );
    });
}

/// Chunks attending to 8, 32 and then all 64 positions (`docs/guide/attention.md`), decode
/// steps to 32 and 64.
fn prefix_shapes() -> Shapes {
    long_shapes().with_prefixes(&[8, 32])
}

/// Prompts fed by chunks that attend to fewer positions than the cache holds: one chunk at 8 (5),
/// a chunk at 8 then one at 32 (12), chunks up to 32 and a padded one (30), and one past 32 (36,
/// whose last chunk attends to all 64). Equal to the growing cache (a Llama) and to the same
/// schedule with every chunk attending to the whole cache (any decoder), so a chunk that attends
/// to fewer positions changes no bit.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --filter step187_traced_generation"
)]
fn chunks_attend_only_to_the_positions_in_use() {
    with_device(Config::default(), |d| {
        let shapes = prefix_shapes();
        let whole = long_shapes().with_prefixes(&[]);
        assert_eq!(shapes.prefixes, [8, 32, LONG]);
        assert_eq!(whole.prefixes, [LONG]);
        let (_, config) = synthetic_configs()[1];
        let llama = Llama::<TtBackend>::new(&config, &d);
        let g = traced(&llama, &shapes, &d);
        let keys = g.footprint().unwrap()[0]
            .traces
            .iter()
            .filter(|(k, _)| k.starts_with("Chunk"))
            .count();
        assert_eq!(
            keys, 6,
            "a chunk trace for each size and each length that holds it"
        );
        for (len, steps) in [(5, 3), (12, 3), (30, 4), (36, 2)] {
            let p = prompt(len, config.vocab);
            let got = generate(&g, &p, steps);
            let growing = llama.generate(&p, steps, Precision::F32, &d);
            assert_same(
                &got,
                &growing,
                &format!("Llama, prompt {len}, growing cache"),
            );
            let all = generate_fixed(&llama, &p, steps, &whole, &d).unwrap();
            assert_same(&got, &all, &format!("Llama, prompt {len}, whole cache"));
        }
        let gpt = Gpt::<TtBackend>::new(2, &d);
        let g = traced(&gpt, &shapes, &d);
        let p = prompt(30, GPT_VOCAB);
        let got = generate(&g, &p, 4);
        let all = generate_fixed(&gpt, &p, 4, &whole, &d).unwrap();
        assert_same(&got, &all, "GPT, prompt 30, whole cache");
    });
}

/// Negative control: a chunk of 8 at position 8 attending to only 8 positions sees neither itself
/// nor anything before it but the first chunk's rows, so its logits differ from the chunk that
/// attends to 16, which equal the growing cache's.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --filter step187_traced_generation"
)]
fn a_chunk_attending_to_too_few_positions_diverges() {
    with_device(Config::default(), |d| {
        let (_, config) = synthetic_configs()[1];
        let model = Llama::<TtBackend>::new(&config, &d);
        let p = prompt(16, config.vocab);
        let ids = |t: &[i32]| {
            Tensor::<TtBackend, 2, Int>::from_data(
                burn::tensor::TensorData::new(t.to_vec(), [1, t.len()]),
                &d,
            )
        };
        let at = |i: usize| {
            Tensor::<TtBackend, 1, Int>::from_data(
                burn::tensor::TensorData::new(vec![i as i32], [1]),
                &d,
            )
        };
        let mut cache = model.new_cache(LONG, &d);
        let (_, state) = model.chunk(ids(&p[..8]), at(0), at(7), 8, &cache);
        cache.set_state(state);
        let second = |len| {
            let (l, _) = model.chunk(ids(&p[8..]), at(8), at(7), len, &cache);
            l.into_data().to_vec::<f32>().unwrap()
        };
        let (short, right) = (second(8), second(16));
        let want = model.generate(&p, 1, Precision::F32, &d).logits[0].clone();
        assert_eq!(
            bits(&right),
            bits(&want),
            "the chunk that attends to its own rows"
        );
        assert_ne!(
            bits(&short),
            bits(&want),
            "a chunk attending to 8 positions must diverge"
        );
    });
}

/// SmolLM2's checkpoint: on silicon all thirty layers over every tile, every prompt length (about
/// 20 s, part of `--smoke`).
///
/// A model workload: it does not run on the simulator (`docs/learnings/test-tiers.md`).
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "pretrained model, silicon tier: cargo xtask fetch-weights, then cargo xtask silicon --release --filter step187_traced_generation"
)]
fn smollm2_generates_as_eagerly() {
    let (layers, lengths, config) = if cfg!(feature = "silicon") {
        (
            SMOLLM2_135M.layers,
            &LENGTHS[..],
            Config {
                tiles: Some(burn_tt::TileChoice::All),
                ..Config::default()
            },
        )
    } else {
        (1, &[3, 9][..], Config::default())
    };
    with_device(config, |d| {
        let (model, _) = Llama::<TtBackend>::smollm2_135m(layers, Precision::F32, &d).unwrap();
        check_llama(&model, "SmolLM2", lengths, &d);
    });
}
