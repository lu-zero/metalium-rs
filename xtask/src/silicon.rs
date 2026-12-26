//! `cargo xtask silicon`: run the silicon suite one test per process, with a log
//! that survives the host dying.
//!
//! Every rule in here was paid for during Phase 1's bring-up
//! (`docs/learnings/silicon-operating-notes.md`):
//!
//! * **One test per process, one thread.** All gates share one physical card, and
//!   window allocation is global card state. Running them one at a time is also
//!   what identified the failing access when the host went down — the output of a
//!   whole-suite run died with the session.
//! * **A log `fsync`'d after every line, carrying `boot_id`.** A hard kill loses
//!   the journal's last minutes and unflushed file data, so the last `START` line
//!   without a matching `END` names the test that took the machine down, and a
//!   changed `boot_id` on the next run makes a reboot evidence rather than
//!   inference.
//! * **Stop at the first failure** unless told otherwise. A failing silicon gate
//!   may have left the card in a state the next gate should not inherit.
//!
//! The test binaries are built once and run directly, not through `cargo test`,
//! so a run does not rebuild between tests and the per-test timeout measures the
//! test rather than cargo.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::testrun::{build, list_all, run_one, Built, Verdict};
use crate::util::workspace_root;

struct Opts {
    devices: Vec<u16>,
    filters: Vec<String>,
    include_ignored: bool,
    keep_going: bool,
    list_only: bool,
    release: bool,
    /// Extra `tt-tests` features for the build, beyond `silicon`.
    features: Vec<String>,
    timeout: Duration,
    /// `--timeout-secs` was given: it holds for every test, [`LONG`] included.
    timeout_given: bool,
    /// Run each test in burn-tt's profile mode (`TT_PROFILE`), each into a directory of its own.
    profile: bool,
    /// `--device all` was given.
    device_all: bool,
    /// `--dry-run`: select and check against the card lock, then stop before any card is touched.
    dry_run: bool,
}

fn parse(args: impl Iterator<Item = String>) -> Result<Opts, String> {
    let mut o = Opts {
        devices: vec![0],
        filters: Vec::new(),
        include_ignored: false,
        keep_going: false,
        list_only: false,
        release: false,
        features: Vec::new(),
        timeout: Duration::from_secs(120),
        timeout_given: false,
        profile: false,
        device_all: false,
        dry_run: false,
    };
    let mut smoke = false;
    let mut args = args.peekable();
    while let Some(a) = args.next() {
        let mut value = |name: &str| {
            args.next()
                .ok_or_else(|| format!("`{name}` needs a value\n\n{USAGE}"))
        };
        match a.as_str() {
            "--device" => {
                let v = value("--device")?;
                o.device_all = v == "all";
                o.devices = if v == "all" {
                    all_devices()?
                } else {
                    vec![v
                        .parse()
                        .map_err(|_| format!("`--device {v}`: expected a number or `all`"))?]
                };
            }
            "--filter" => o.filters.push(value("--filter")?),
            "--feature" => o.features.push(value("--feature")?),
            "--timeout-secs" => {
                let v = value("--timeout-secs")?;
                o.timeout = Duration::from_secs(
                    v.parse()
                        .map_err(|_| format!("`--timeout-secs {v}`: expected a number"))?,
                );
                o.timeout_given = true;
            }
            "--smoke" => smoke = true,
            "--include-ignored" => o.include_ignored = true,
            "--keep-going" => o.keep_going = true,
            "--list" => o.list_only = true,
            "--dry-run" => o.dry_run = true,
            "--release" => o.release = true,
            "--profile" => {
                // The profile mode needs firmware that can stamp (`tt-tests`'s `profile`).
                o.profile = true;
                o.features.push("profile".to_string());
            }
            "--help" | "-h" => return Err(USAGE.to_string()),
            other => return Err(format!("unknown option `{other}`\n\n{USAGE}")),
        }
    }
    if smoke {
        o.filters.extend(SMOKE.iter().map(|s| s.to_string()));
    }
    Ok(o)
}

/// What `--smoke` runs, in order: the device backend against `burn-flex`,
/// cheapest claim first, so a broken op fails before a training run spends a
/// minute finding it. Simulator validation is plain `cargo test`; this is the
/// tier that says burn-tt still computes what Burn's CPU backend computes, on
/// the hardware it is for.
/// Gates that need longer than the default limit, by `binary::test`, with the least time each
/// is given unless `--timeout-secs` says otherwise: about 1.7x its last measured run.
const LONG: &[(&str, u64)] = &[
    // Data-parallel training on cards 0 and 1 (docs/guide/multi-card.md):
    // generous, so a slow first run is not killed holding both cards.
    (
        "step294_dp_mnist::the_mlp_trains_data_parallel_on_two_cards",
        600,
    ),
    (
        "step294_dp_mnist::the_traced_data_parallel_run_is_the_eager_one",
        600,
    ),
    (
        "step294_dp_mnist::the_transformer_trains_data_parallel_traced_as_eager",
        600,
    ),
    (
        "step294_dp_mnist::training_over_ethernet_is_the_host_staged_run",
        600,
    ),
    (
        "step294_dp_mnist::resident_batches_train_as_the_written_ones",
        600,
    ),
    // 2,138 s on card 0, 1,472 of it burn-flex's 8,192-position reference (`1792941361`).
    (
        "step188_smollm2_1_7b::the_native_context_agrees_with_flex",
        3600,
    ),
    // 127-137 s on card 0 (`1793118783`, `1793123581`, `1793216293`): past the default, so it
    // timed out unless a run raised the limit (`1793216268`).
    (
        "step188_smollm2_1_7b::traced_generation_equals_the_eager_one",
        240,
    ),
    // 116-135 s on card 0 (`1793030672`, `1793123716`): about the default, so it timed out at
    // 120.16 s in a run that otherwise passed (`1793216912`).
    ("step188_smollm2_1_7b::device_agrees_with_flex", 240),
    // 120.01 s passing on card 0 (a tp-mesh checkout, 2026-11-29) and a timeout at 120.41 s in a
    // smoke run that otherwise passed (`1795979110`, `w9-replay-start` `62970fd`): at the default.
    ("step168_smollm2_mixed_precision::f16_weights", 240),
    // The performance contract's model gate: burn-flex's F32 run and six traced 1.7B builds (three
    // until F32 activations, the untied head and the F32 KV cache were added). The smoke run's two
    // prompts: 678 s on card 0 (`1795961753`; it timed out at the old 500 s, `1795961127`). All
    // eight prompts: 357 s with three builds (`1794287910`), not re-measured with six; its limit
    // scales the smoke run's by the same ratio.
    (
        "step269_performance_contract::smollm2_1_7b_agrees_with_huggingface_under_each_contract",
        1400,
    ),
    (
        "step269_performance_contract::smollm2_1_7b_agrees_with_huggingface_smoke",
        1150,
    ),
    // The withheld gather waits out the mesh's deadline before it is reported.
    // Tensor parallelism's model gate (cards 0 and 1): three 1.7B loads and traced
    // builds (the oracle and the default on card 0, Megatron over both), burn-flex's
    // teacher-forced run twice, and the controls' two-layer runs. Passed on `598b418`.
    (
        "silicon_tp_decode::the_megatron_decode_is_the_one_card_oracles_bit_for_bit",
        1200,
    ),
    (
        "silicon_tp_decode::a_withheld_gather_is_reported_not_hung",
        600,
    ),
    // Serving (`crates/tt-serve/README.md`): the 1.7B loaded and traced on card 0, the server's
    // requests and the generator's own replies; on two cards after the one-card oracle; Inkling 2
    // Mini on two cards (not in `SMOKE`), its load and its traces at the served context.
    (
        "silicon_serve::smollm2_serves_its_own_greedy_reply_on_one_card",
        1200,
    ),
    // Stopped once its first trace is stored: a load, a trace or two.
    (
        "silicon_serve::a_stop_ends_a_build_and_the_card_is_well_after",
        900,
    ),
    (
        "silicon_serve::smollm2_serves_on_two_cards_its_sampled_choices_the_one_card_oracles",
        1800,
    ),
    ("silicon_serve::inkling_serves_on_two_cards", 9000),
    // Qwen4-35B-A3B as a layer pipeline over cards 0 and 1 (not in `SMOKE`), at the served context.
    ("silicon_serve::qwen4_serves_on_two_cards", 3600),
    ("silicon_serve::glimmer_serves_four_users_on_two_cards", 7200),
    ("silicon_serve::qwen4_serves_two_users_on_two_cards", 7200),
    ("silicon_serve::qwen4_makes_the_calls_it_is_asked_for", 3600),
    ("silicon_serve::glimmer_makes_the_calls_it_is_asked_for", 7200),
    // Inkling 2 Mini's decode bench (crates/tt-models/src/inkling/README.md): on two cards under `--profile`,
    // a plan pass and a planned capture a trace, 1,007 s (`1796757350`); a run killed at its limit
    // mid-capture wedges both cards' uploads until a reset.
    ("silicon_bench_models::inkling_traced_generation", 1800),
    // Qwen4-35B-A3B's decode bench (crates/tt-models/src/qwen4/README.md): a load of ~110 s and a build of
    // ~215 s on two cards, more under `--profile`.
    ("silicon_bench_models::qwen4_traced_generation", 3600),
    // Half of Muse Glimmer's layers on one card (crates/tt-models/src/glimmer/README.md).
    ("silicon_bench_glimmer::glimmer_half_layers", 3600),
    // The whole of it on both (59.6 GB of weights read and narrowed, two traces a card).
    ("silicon_bench_glimmer::glimmer_on_cards", 7200),
    // As served at 262,144 positions, a prompt that fills them read: 1,700 s (`1798115367`).
    ("silicon_glimmer_long::glimmer_reads_a_prompt_that_fills_its_caches", 7200),
    // Its first layers against burn-flex's, on one card (125 s) and on both (210 s), and the whole of
    // it against its reference's four sequences (810 s), 2026-12-23.
    (
        "step398_glimmer::the_first_layers_on_one_card_are_burn_flex_s",
        240,
    ),
    // Two loads and builds of four layers' traces, one card.
    (
        "step398_glimmer::a_chunk_s_streamed_products_keep_every_logit",
        1200,
    ),
    (
        "step398_glimmer::four_layers_on_two_cards_are_burn_flex_s",
        360,
    ),
    // Three passes of burn-flex over 4,803 tokens: not yet timed.
    (
        "step398_glimmer::a_long_prompt_past_the_window_on_two_cards_is_burn_flex_s",
        1800,
    ),
    // A load and a build of four layers' traces, both cards, three slots.
    (
        "step398_glimmer::a_prompt_set_aside_goes_on_bit_for_bit_on_two_cards",
        1200,
    ),
    (
        "step398_glimmer::four_sequences_on_two_cards_agree_with_transformers",
        1400,
    ),
    ("silicon_bench_models::qwen4_pipeline_generation_on_cards", 3600),
    // Two cards: Inkling 2 Mini loaded and traced twice (BFP4 on card 0, then on both),
    // or with BFP8 experts on both after burn-flex's emulated teacher-forced run.
    (
        "silicon_tp_inkling::bfp4_experts_on_two_cards_are_the_one_card_oracles_bit_for_bit",
        7200,
    ),
    (
        "silicon_tp_inkling::bfp8_experts_on_two_cards_agree_with_transformers",
        7200,
    ),
    // Qwen4-35B-A3B (cards 0 and 1; `step305_qwen4` on card 0): the first four layers loaded and
    // traced on both cards then on card 0 (309 s, `1796430918`'s retry), or the whole model after
    // burn-flex's emulated teacher-forced run.
    (
        "silicon_tp_qwen4::four_layers_on_two_cards_are_the_one_card_oracles_bit_for_bit",
        1800,
    ),
    ("silicon_tp_qwen4::the_whole_model_on_two_cards_agrees_with_transformers", 7200),
    // The same four layers as two stages, two a card, then all on card 0.
    (
        "silicon_pipeline_qwen4::four_layers_in_two_stages_are_one_cards_bit_for_bit",
        1800,
    ),
    // Guessed tokens: rounds against the same rounds with their tokens given.
    ("silicon_pipeline_qwen4::four_layers_rounds_choose_as_when_given", 1800),
    ("silicon_pipeline_qwen4::four_layers_rounds_over_blocks_choose_as_when_given", 1800),
    ("silicon_pipeline_qwen4::the_whole_models_rounds_choose_as_when_given", 7200),
    ("silicon_pipeline_qwen4::the_whole_models_rounds_over_blocks_choose_as_when_given", 7200),
    ("silicon_pipeline_qwen4::four_layers_in_two_slots_decode_as_each_alone", 1800),
    ("silicon_pipeline_qwen4::the_whole_model_in_two_slots_decodes_as_each_alone", 7200),
    ("silicon_tp_qwen4::the_whole_model_in_chunks_of_32_rows_agrees_with_transformers", 7200),
    // 512-row chunks, which reach the online attention; its emulated reference is its own key.
    ("silicon_tp_qwen4::the_whole_model_in_chunks_of_512_rows_agrees_with_transformers", 7200),
    ("silicon_tp_qwen4::the_whole_model_as_two_stages_agrees_with_transformers", 7200),
    ("silicon_tp_qwen4::the_whole_models_rounds_agree_with_transformers", 7200),
    // The whole model as stages, its overlapped chunks against the same one at a time over a real text;
    // then the tensor-parallel model over that text against the scores the first left.
    (
        "silicon_pipeline_qwen4::the_whole_models_overlapped_chunks_are_the_chunks_one_at_a_time_bit_for_bit",
        7200,
    ),
    (
        "silicon_pipeline_qwen4::the_pipeline_scores_a_text_as_the_tensor_parallel_model_does",
        7200,
    ),
    (
        "silicon_pipeline_qwen4::a_prompt_read_by_chosen_blocks_predicts_a_text_as_one_read_under_a_mask_does",
        7200,
    ),
    ("step305_qwen4::the_first_four_layers_run_eagerly_on_the_card_as_on_flex", 1200),
    (
        "step305_qwen4::the_first_four_layers_trace_under_the_performance_contract_as_flex_emulates_them",
        1200,
    ),
    // Phase 6's QSA past the dense range (a 64-token budget, a 100-token prompt): eagerly, and
    // traced under the performance contract.
    (
        "step305_qwen4::past_the_dense_range_the_first_four_layers_select_on_the_card_as_on_flex",
        1800,
    ),
    (
        "step305_qwen4::past_the_dense_range_the_first_four_layers_trace_their_selection_as_flex_emulates_it",
        1800,
    ),
    // The same on `Tt`, the backend it is served on: cut off at the default 120 s beside a host build
    // (`1798041594`, 2026-12-23).
    (
        "step305_qwen4::past_the_dense_range_the_first_four_layers_trace_their_selection_on_tt_as_flex_emulates_it",
        1200,
    ),
    (
        "step305_qwen4::the_first_four_layers_trace_on_tt_as_flex_emulates_them",
        1200,
    ),
    ("step305_qwen4::what_a_round_refuses_leaves_no_trace", 1200),
    // G0's model-scale gate: the 1.7B's traced build (~10 min on card 0, `1795884839`'s first build
    // 635 s) and Qwen3.5-4B's first four layers, each capture's graph checked against its oracle.
    (
        "step283_l2_graph::models::the_1_7b_s_captures_agree_with_the_oracle",
        1200,
    ),
    (
        "step283_l2_graph::models::qwen3_5_s_first_layers_captures_agree_with_the_oracle",
        1200,
    ),
    // 383 s on card 0 (`1793550834`), beside a bench on card 1: it timed out at the default 120 s,
    // and its child, still holding the card, failed the next gate's attach (`1793550535`).
    (
        "step224_long_context::traced_generation_equals_the_eager_one_at_long_context",
        660,
    ),
    // Pretrained gates that timed out at the default 120 s on card 0 (2026-12-05, `1796445023`,
    // `1796445147`, `1796445369`), measured alone: Inkling's whole model routed and dense 596 s
    // (`1796448371`), Qwen3.5-4B traced 473 s (`1796448967`), in F32 226 s and BF16 245 s
    // (`1796449441`). Inkling's prelude (89 s, near the default) and its whole model traced against
    // HuggingFace (1,047 s) on card 0 (`1796449918`, `1796450009`).
    (
        "step278_inkling::the_model_s_routed_experts_are_its_dense_form_bit_for_bit",
        1200,
    ),
    ("step278_inkling::the_pretrained_prelude_runs_on_the_card_as_on_flex", 300),
    // Inkling's timed decode, eager and on fusion: 199.8 s and 173.3 s on card 0 (`1796750635`);
    // the default 120 s timed the first out with gates run without `--include-ignored`
    // (`1796767647`, 2026-12-08).
    ("step278_inkling::decode_timed", 600),
    ("step278_inkling::decode_timed_fusion", 600),
    // Its model traced on fusion against HuggingFace: 681 s on card 0 (`1796751952`).
    (
        "step278_inkling::the_model_traced_on_fusion_agrees_with_transformers",
        1200,
    ),
    (
        "step278_inkling::the_model_traced_under_the_performance_contract_agrees_with_transformers",
        2400,
    ),
    // Its BFP8 experts eagerly against HuggingFace: 714 s on card 0 (`1796753374`); the default
    // 120 s timed it out (`1796793341`, 2026-12-09).
    (
        "step278_inkling::the_model_with_bfp8_experts_agrees_with_transformers_eagerly",
        1500,
    ),
    // Its trace-footprint probe: 843 s on card 0 (`1796750635`); the default 120 s timed it out
    // (`1796809477`, 2026-12-09).
    ("step278_inkling::trace_footprint", 1500),
    // The two-card context probe builds a generator a cache length (its doc gives 7,200 s); run
    // without the flag, the default timed it out mid-run and the next run hung (`1796828813`,
    // 2026-12-09).
    ("silicon_tp_inkling::probe_context_capacity_on_two_cards", 7200),
    (
        "step263_qwen35_traced::traced_generation_equals_the_eager_one_and_agrees_with_flex",
        1000,
    ),
    ("step260_qwen35::qwen35_in_f32_on_the_device_agrees_with_flex", 500),
    ("step260_qwen35::qwen35_with_bf16_weights_on_the_device_agrees_with_flex", 500),
];

pub const SMOKE: &[&str] = &[
    // The retired host-encoded read is refused as an unknown op (step172).
    "step172_encoded_reads::",
    "step173_mover_differential::",
    "step19_eltwise::",
    // Reductions, a line past one run's 219 tiles included (the continuations).
    "step31_reduce::",
    "step389_split_reductions::",
    "step27_burn_eltwise::",
    "step32_burn_softmax::",
    "step35_burn_rank_n::",
    "step47_burn_activations::",
    "step11_burn::",
    // Burn's own backend tests (`crates/burn-tt-conformance`, B11): whole upstream
    // modules, each a single-op claim checked against literals Burn's CPU backend
    // meets. Only modules with no entry in `expected-failures.toml`, so every test
    // matched here is meant to pass; on card 0, since they use `TtDevice::default()`.
    // Upstream's own `#[ignore]`d tests are not run (the runner does not list them).
    "tensor::float::ops::matmul::",
    "tensor::float::ops::add::",
    "tensor::float::ops::sub::",
    "tensor::float::ops::mul::",
    "tensor::float::ops::div::",
    "tensor::float::ops::exp::",
    "tensor::float::ops::neg::",
    "tensor::float::activation::relu::",
    "tensor::float::ops::aggregation::",
    "tensor::float::ops::transpose::",
    "tensor::float::ops::permute::",
    "tensor::float::ops::reshape::",
    "tensor::float::ops::expand::",
    "tensor::float::ops::slice_assign::",
    "tensor::int::ops::add::",
    "tensor::int::ops::matmul::",
    "tensor::int::ops::slice::",
    "tensor::multi_threads::",
    "autodiff::base::matmul::",
    "autodiff::base::relu::",
    "autodiff::base::add::",
    "autodiff::base::slice::",
    // Conformance modules that found gaps (docs/guide/burn-conformance.md).
    "tensor::float::activation::softmax::",
    "tensor::float::ops::mask::",
    "tensor::float::ops::powf::",
    "tensor::float::ops::fmod::",
    "tensor::float::ops::cat::",
    "tensor::int::ops::cat::",
    "tensor::bool::ops::cat::",
    "tensor::bool::ops::argwhere_nonzero::",
    "tensor::bool::ops::reshape::",
    "tensor::int::ops::reshape::",
    "tensor::int::ops::stack::",
    "tensor::float::ops::one_hot::",
    "autodiff::base::nonzero::",
    "autodiff::base::reshape::",
    "tensor::float::module::nearest_interpolate::",
    "tensor::float::module::bilinear_interpolate::",
    "tensor::float::module::bicubic_interpolate::",
    "tensor::float::module::lanczos3_interpolate::",
    "autodiff::base::nearest_interpolate::",
    "tensor::float::ops::gather_scatter_nd::",
    "tensor::int::ops::gather_scatter_nd::",
    "autodiff::base::gather_scatter_nd::",
    // The gates written for them: exact oracles, exact traffic, each watched failing.
    "step149_softmax_nd::",
    "step150_int_bool_reshape::",
    "step151_broadcast_mask_pow::",
    "step152_empty_tensors::",
    "step153_argwhere::",
    "step154_conv_transpose_padding_out::",
    "step155_interpolate::",
    "step156_scatter_nd_reduce::",
    "step157_conv3d::",
    "step158_matmul_accumulation::",
    "step159_exact_matmul::",
    "step160_deform_conv2d::",
    "step161_fusion_scalar_guard::",
    "step162_f16_arithmetic::",
    // What that gate made pass in Burn's own suite.
    // `test_conv3d_complex` and `_groups` are `precision` entries; the rest of the module passes.
    "tensor::float::module::conv3d::test_conv3d_simple",
    "tensor::float::module::conv_transpose3d::",
    "autodiff::base::conv3d::",
    "autodiff::base::conv_transpose3d::",
    "tensor::float::module::deform_conv2d::",
    "autodiff::base::deform_conv2d::",
    // The same suites with a BF16 float element (D2), silicon only: ttsim refuses the BF16
    // narrowing. Modules with no entry in `expected-failures-silicon.toml`.
    "tensor_bf16::bf16::ops::add::",
    "tensor_bf16::bf16::ops::mul::",
    "tensor_bf16::bf16::ops::exp::",
    "tensor_bf16::bf16::ops::cat::",
    "tensor_bf16::bf16::ops::gather_scatter::",
    "tensor_bf16::bf16::ops::sort_argsort::",
    "tensor_bf16::bf16::ops::grid_sample::",
    "tensor_bf16::bf16::module::avgpool2d::",
    "tensor_bf16::bf16::module::maxpool2d::",
    "tensor_bf16::bf16::module::conv_transpose2d::",
    "autodiff_bf16::base::add::",
    "autodiff_bf16::base::mul::",
    "autodiff_bf16::base::matmul::",
    "step164_grid_sample_bf16::",
    // The model ladder (`crates/tt-models`): pretrained weights, so `silicon` implies the `weights`
    // feature. SmolLM2 in F32 (33 s) and the mixed-precision plans (about 3 minutes) are here since the row
    // select (`step171`) took the embedding lookup from 15 s a token to 0.3 ms; the BF16 gate (229 s) is not,
    // as the BF16 lookup still stages its table (roadmap, "Gather without staging").
    "step171_select_rows::",
    // The same through a dense copy of the table, where its rows are picked many times over.
    "step368_dense_select::",
    // Chunk-free convolution and max pooling (roadmap Track 2 item 2): the tap select, then
    // one product a convolution and one fold a pool, on NHWC views.
    "step178_select_taps::",
    "step179_nhwc_conv_pool::",
    // A native `cat` and `repeat_dim`: one row gather or one element repack, not a zero-fill
    // and a `slice_assign` a piece.
    "step180_native_cat::",
    // `slice_assign` of whole rows (a cache's positions) as one row gather.
    "step181_region_assign::",
    // Slices and swaps as views, ragged views copied by tiles.
    "step182_region_views::",
    // Attention's products one job each: a ragged `m`, heads stacked by rows
    // gathered once.
    "step183_attention_jobs::",
    "step184_ragged_batched_matmul::",
    // SmolLM2's decode step with fixed shapes, traced and replayed at every position (roadmap
    // Track 2 item 6).
    "step185_fixed_decode::",
    // A buffer read transposed as a matmul's `B` is transposed once.
    "step186_kept_transpose::",
    // Traced generation for any fixed-shape decoder: a step and prefill chunks over one cache
    // (roadmap Track 2 item 6, next steps 2 and 3).
    "step187_traced_generation::",
    // `scatter_nd` with `Assign` as one row scatter at resident indices (NC's `SCATTER_ROWS`): a
    // fixed cache's write of one row a head, not the whole cache (roadmap Track 2 item 6, step 6).
    "step189_scatter_rows::",
    "step387_unordered_row_scatter::",
    // A row's k best without a sort, as Qwen4's QSA indexer chooses key groups.
    "step391_leave_out::each_row",
    "step470_host_slots",
    // Many tensors copied into others in one op: how a sequence's running state is kept.
    "step471_copies_in_one_op",
    // What a session leaves in the Vector Unit, which no reset bit may clear on Blackhole.
    "step472_vector_unit_reset::",
    "step391_leave_out::the_mask_s_rows",
    "step391_leave_out::burn_s_op",
    // The ids of a row's k best at any length, as a tree of short choices, and the rows they name
    // gathered from a cache a block a read: a sparse attention's step (ADR 0009).
    "step434_wide_top_k::one_level",
    "step434_wide_top_k::two_levels",
    "step434_wide_top_k::three_levels",
    "step434_wide_top_k::burn_s_op",
    "step435_select_blocks::each_id_s_rows",
    "step435_select_blocks::burn_s_op",
    // A cache laid by block: positions written, blocks taken, and a prompt chunk's rows each over
    // the blocks it chose, on BF16 (which ttsim cannot pack) and through Burn.
    "step436_chosen_attention::every_row",
    "step437_block_cache::a_",
    "step438_burn_block_cache::",
    // A short convolution as one op: each tap's shifted rows laid into `Dst` by the unpacker's
    // counters, bit for bit the composition (l1-dataflow track 3B).
    "step393_causal_conv::",
    // A matmul reads only the rows of `A`'s last tile row it uses.
    "step190_thin_matmul::",
    // `Llama::fused`: `q|k|v` and `gate|up` one product each, bit for bit the unfused model.
    "step191_fused_projections::",
    // Element-wise ops on block views read in place, and RoPE on a projection's heads by tile
    // copies.
    "step192_block_views::",
    // A decode step traced on `Fusion<TtBackend>`, bit for bit `TtBackend`'s.
    "step193_fusion_decode_trace::",
    // Burn's default sigmoid, silu and silu(gate) * up fused on `Tt` (docs/guide/kernel-fusion.md).
    "step194_fused_sigmoid_silu::",
    // `burn_tt::sigmoid`: the native sigmoid on `Tt` where the stream strands Burn's composition
    // after a block no fuser takes (Qwen4's hyper injection weights).
    "step425_tt_native_sigmoid::",
    // Fused L1-resident grouped MoE expert-page stage (Slice 1 of prefill co-design).
    "step426_moe_fused::",
    // Fused L1-resident hyper-connection residual boundaries (Slice 2 of prefill co-design).
    "step427_hyper_fused::",
    "step428_delta_wy_raw::",
    // Slice 4 firmware primitives: 2-D repeated copies, chunk-local LOOP, role runtime args.
    "step429_repeated_copies::",
    "step430_loop_record::",
    "step431_role_runtime_args::",
    // RMSNorm up to its scale as one kernel on `Tt`.
    "step195_fused_rms_norm::",
    // RMSNorm's statistic over only the row groups a tile row's rows occupy.
    "step196_row_limited_rms::",
    // A traced decode step's GDDR bytes, counted at its store: each weight
    // read once.
    "step197_trace_bytes::",
    // A traced decode step's cache written in place, a stale read
    // refused by name.
    "step199_in_place_cache_write::",
    // Element-wise ops on a decode row's row groups only.
    "step200_row_limited_eltwise::",
    // A matmul's transposed `B` transposed by the unpacker, bit for bit the mover's.
    "step201_unpacker_transposed_b::",
    // A native repack's reads in flight together.
    "step202_repack_reads::",
    // A product's last tile row computes only its rows.
    "step203_live_rows::",
    // A one-row product reads a packed `A`, and a blocked `K` streams.
    "step204_packed_thin_a::",
    // A captured product's weights prefetched on idle units.
    "step205_weight_prefetch::",
    // A column operand broadcast by the SFPU, read as it lies.
    "step206_sfpu_col_broadcast::",
    // A one-row result written packed by the op that makes it.
    "step207_packed_twin::",
    // Barriers released by unit 0's multicast, each unit waiting on its own L1.
    "step208_barrier_release::",
    // A decode step's attention a key/value head on one unit, bit for bit.
    "step209_attention_rows::",
    // A decode row's RMSNorm statistic and `DIV` as one op.
    "step210_rms_divide::",
    // A row's argmax as one native op; the token chosen on the card; RoPE as one op.
    "step211_argmax_row::",
    "step212_device_sampling::",
    "step213_rope::",
    // The weight stream probe's switches: weights skipped, a background stream.
    "step214_stream_ceiling_probe::",
    // B's prefetch reads on a transaction ID of their own.
    "step215_prefetch_txn::",
    // A product's own units reading their first job's `B` ahead, in a capture (opt-in).
    "step216_busy_prefetch::",
    // A captured graph's L1 residency plan, reported only.
    "step217_residency_plan::",
    // NC writing another tile's L1.
    "step218_l1_write_records::",
    // A planned capture keeping its tensors in L1, its region
    // sized by its plan and its plan cached.
    "step219_residency_decode::",
    // A row read whole on many units, delivered by each scheme.
    "step220_row_delivery::",
    // The L1 map: nothing writes the old or the new mailboxes outside
    // their blocks.
    "step221_l1_map::",
    // A capture leaves the program slots alone, and the eager runtime writes them again after
    // one.
    "step222_programs_for_traces::",
    // A trace with more programs than the cache, replayed in a row with its records kept, after
    // anything else used the cache, and after a failed replay.
    "step354_program_segments::",
    // A grouped-query mask read as a block of whole tile rows, not a
    // row gather.
    "step227_block_broadcast::",
    // Attention's softmax over rows of any length as one op, bit for bit the
    // composition.
    "step230_softmax_rows::",
    "step231_ttinsn_push::",
    // An embedding's gradient at resident indices, three ops an index in index order, where the
    // mask loop took ~20 (the tt-mnist transformer 92 -> 26 ms/step).
    "step236_select_add_rows::",
    // A gather and a scatter-add of one index a row (cross-entropy's), 2 and 6 jobs where 8 and 18.
    "step237_column_picks::",
    // Hypothesis H3 (docs/learnings/dataflow-compiler.md): the fidelity phases the operand
    // formats need give HiFi4's bits.
    "step238_exact_fidelity::",
    // F1c: a weight stored in any packed format (BF16, BFP8/4/2) multiplies as its decoded
    // values on every product path, and H3 for TF32 beside BFP.
    "step239_packed_weight_products::",
    // F1c through burn-tt: a model with BFP-stored weights is the F32 model holding the values
    // they decode to, bit for bit, eager and traced, with no weight widened.
    "step240_bfp_weight_storage::",
    // F2: cross-core channels; pages handed over by NoC atomic credits (remote, broadcast and
    // GDDR rings), a missing credit stalls and is cancelled, malformed credits refused.
    "step242_channel_credits::",
    // F4b: operand reuse; a blocked product's readers copy `A` from a holder's L1 under credits,
    // bit for bit the unshared product, eager and replayed, every credit word back at zero.
    "step244_operand_reuse::",
    // W2: operand multicast over a grid rectangle; a row's sender multicasts `A`, a column's `B`,
    // credited both ways (a ready word), bit for bit the unshared product, eager and replayed,
    // misroutes caught, a stall recovered, every credit word back at zero.
    "step274_operand_multicast::",
    // Weight streams: a chunk's product over resident strips of `A`, its partials kept in `Dst`, one
    // unit a rectangle reading and multicasting `B`; bit for bit the blocked product, eager, chosen
    // in a capture and replayed, among ops without barriers; misroutes caught.
    "step445_weight_stream::",
    // F4b.2: a measured block choice; the chosen candidate runs bit for bit, a question is
    // timed once, and a capture paused to measure records what it would unpaused.
    "step245_measured_block::",
    // F5: `Dst` subblocks under half-sync (the default product kernel) are the one-tile kernel
    // bit for bit, every format and model shape; clearing both halves or overlapping them fails.
    "step246_dst_subblocks::",
    // Roadmap 2b, Phase C1: weights laid by column (the default for stored weights); one-row
    // products read by column and blocks a tile at a time, bit for bit against interleaved,
    // eager and replayed; the weight holds what was stored; its channels rotated give other bits.
    "step268_column_weights::",
    // Roadmap W1, native BF16 arithmetic: a BF16 edge is its widened edge over every pattern;
    // BF16 tensors in their own slots; element-wise ops on BF16 operands are their widened op
    // rounded once, bit for bit, and without the quantize differ.
    "step270_native_bf16::",
    // Roadmap W1, defect 5: `expand` of a trailing axis of one past the 65,536 column tiles a
    // record names (3.1M rows) goes in chunks, every element its source's.
    "step271_wide_expand::",
    // A row's top-k indices as one native op, a MoE router's choice (mixture-of-experts.md).
    "step279_topk::",
    // A wide row folded into dense rows as one op (a sampled token's logits).
    "step304_fold_row::",
    // `gather` as row lookups of single elements, the out-of-range refusal included.
    "step303_flat_gather::",
    // A routed product: the blocks of a weight the top-k ids name, read by `GATHER_INDEXED` (mixture-of-experts.md).
    "step280_routed_matmul::",
    // Attention with a bias and sinks as one op (attention.md).
    "step281_attention_sinks::",
    // Flash-style attention's block part as one op, decode and chunk rows (attention.md).
    "step332_attention_flash::",
    // A refused attention is named and its composition charged as one row.
    "step380_attention_fallback_named::",
    // Flash attention's blocks op at any block count.
    "step385_flash_any_length::",
    // The chunkwise delta rule as one fused op: its solve in F32 on the SFPU, the op, its slices and the
    // whole rule.
    "step400_unit_lower_solve::",
    "step401_delta_wy::",
    // An L2 clip as one op on `Tt` (kernel-fusion.md).
    "step282_l2_clip::",
    // Element-wise chains as single ops on `Tt`.
    "step285_element_wise_chains::",
    "step167_smollm2::smollm2_in_f32",
    "step168_smollm2_mixed_precision::",
    // Batched decode: a batch of sequences decoded together, each bit for bit its own batch-1 run
    // (`crates/tt-models/README.md`).
    "step277_batched_decode::",
    // ADR 0006, roadmap W1: the performance contract's model gate on its first two prompts
    // (the 1.7B traced under each contract, teacher-forced against HuggingFace).
    "step269_performance_contract::smollm2_1_7b_agrees_with_huggingface_smoke",
    // Serving (`crates/tt-serve/README.md`): OpenAI's chat API on the 1.7B, card 0, each streamed
    // greedy reply the traced generator's own.
    "silicon_serve::smollm2_serves_its_own_greedy_reply_on_one_card",
    // A server stopped while its traces are built closes the card, which computes after.
    "silicon_serve::a_stop_ends_a_build_and_the_card_is_well_after",
    // Tensor parallelism (`docs/guide/multi-card.md`): the 1.7B's decode over cards 0
    // and 1 in the Megatron layout, bit for bit its one-card oracle
    // (`TT_ROW_PARALLEL=halves` on card 0 alone; it opens both cards whatever `--device` says).
    "silicon_tp_decode::the_megatron_decode_is_the_one_card_oracles_bit_for_bit",
    // `docs/guide/traced-execution.md`: the L2 graph agrees with the
    // residency graph, op by op, for single ops and for the 1.7B's traced captures.
    "step283_l2_graph::an_",
    "step283_l2_graph::a_",
    "step283_l2_graph::models::the_1_7b_s_captures_agree_with_the_oracle",
    "step165_resnet18::",
    "step166_vit_tiny::",
    "step170_checkpoint_round_trip::",
    "step20_many_tiles::eltwise",
    "step20_many_tiles::column_sums",
    "silicon_card_lock::a_second",
    "silicon_lazy_attach::",
    "step12_mnist::the_first_forward_pass",
    "step12_mnist::the_mlp_trains_on_a_reduced_dataset",
    "step12_mnist::the_mlp_trains_on_four_tiles",
    // Model workloads that left the simulator tier (docs/learnings/test-tiers.md): their only
    // routine run is this one.
    "step12_mnist::compare_all_four_execution_modes",
    "step12_mnist::the_mlp_trains_sharded_over_two_chips",
    // Data-parallel training (docs/guide/multi-card.md): the all-reduce across cards 0
    // and 1, the MNIST MLP and the small transformer trained on both, each a replica, eager and
    // traced (two cards, as the mesh gates).
    "step293_dp_all_reduce::",
    "step294_dp_mnist::",
    "step295_dp_traced::",
    // ... and over the cards' Ethernet, one trace a card (`burn_tt::mesh_pair`).
    "step296_dp_ethernet::",
    // A layer pipeline's hop between the cards, and its stages overlapped (`burn_tt::mesh_pair`).
    "step388_layer_pipeline::",
    // Traces put back in another process (traced-execution.md, "Trace snapshots").
    "step471_trace_snapshot::",
    "step474_pair_snapshot::",
    // A batch selected on the card from a resident dataset (`burn_tt::resident`).
    "step300_resident_batch::",
    // A decode step's keys and values, a head a row, written into a position-major cache's row by
    // one segment scatter, no repack (attention.md).
    "step309_kv_write_segments::",
    // A short convolution's state advanced in place by one row run write, no write-back
    // (the Inkling README); its two-card test is ttsim's only.
    "step318_short_conv::",
    // A router's scores as one op (docs/guide/mixture-of-experts.md): bit for
    // bit the product then the sum over rows; a reordered sum caught; each way's time; a router's
    // `t` rows as one op, a column each, a lost lane caught.
    "step324_route::products::",
    // Grouped experts' operand reuse (docs/guide/mixture-of-experts.md): pages that hold no tokens
    // read nothing, and nothing in the layer reads their rows.
    "step381_skipped_pages::",
    // What one expert page computes for on a unit, its reads left out.
    "step382_page_compute::",
    // A grouped product reads a weight laid by column in large pieces: the
    // interleaved weight's bits, and the exact product.
    "step383_grouped_by_column::",
    "step384_grouped_experts_reuse::",
    // ... and on one card with no zero block: unused pages name a block past the weight's and are
    // skipped, the last page too (`route::Unused::Skipped`).
    "step410_one_card_skipped_pages::",
    // A trace's BF16 output read widened, its eager op's bits (ttsim cannot pack BF16).
    "step421_traced_bf16_outputs::",
    // A grouped RMSNorm with a scale a column as one op (Qwen4's hyper-connection stream norms):
    // the composition group by group, bit for bit, and its derived bound of a host oracle.
    "step370_grouped_rms_norm::",
    "step390_split_row_statistic::",
    // Attention over bounded scores, a kernel a block of keys: bit for bit its model, and on `Tt`.
    "step397_attention_bounded::",
    // Muse Glimmer 1.5: its first layers against burn-flex, both halves on one card.
    "step398_glimmer::the_first_layers_on_one_card",
    // Its traced chunk with the products streaming their weights and without: the same logits.
    "step398_glimmer::a_chunk_s_streamed",
    "step399_sum_norm_add::",
    // A product of a few rows reading them stacked, bit for bit the product of `A`'s own tiles.
    "step406_stacked_rows::",
    "step34_batching::several_lists_per_unit_queued",
    "step40_burn_trace::transformer_traced_training",
    "step174_trace_footprint::",
    "step59_burn_transformer::",
    "step60_batched_blocks::",
    "step61_burn_gather::",
    "step62_gather_rows::",
    "step63_burn_full_reduce::",
    "step66_burn_small_ops::",
    "step67_general_reduce::",
    "step68_k_block_matmul::",
    "step69_reduction_primitives::",
    "step70_native_norms::",
    "step71_integer_alu::",
    "step72_round_cast::",
    "step73_fpu_transpose::",
    "step74_bf16_storage::",
    "step75_fpu_pooling::",
    "step76_burn_bf16::",
    "step77_bf16_matmul::",
    "step78_burn_pooling::",
    "step79_extremum_scans::",
    "step80_integer_reductions::",
    "step81_hardware_rounding::",
    "step82_integer_division::",
    "step83_attention::",
    "step84_slice_assignment::",
    "step85_convolution::",
    "step86_resident_indices::",
    "step87_src_transpose::",
    "step88_mesh_module_reference::",
    "step89_mnist_cnn::",
    "step90_matrix_eltwise::",
    "step91_seeded_prng::",
    "step92_bfp_formats::",
    "step93_exponent_history::",
    "step94_bfp_storage::",
    "step95_burn_bfp::",
    "step96_mixed_bfp_mnist::",
    "step97_matrix_register_moves::",
    "step98_adc_copy::",
    "step99_adc_planes::",
    "step100_scalar_config::",
    "step101_l1_movement::",
    "step102_xmov_tensor::",
    "step103_source_banks::",
    "step104_unpacker_handover::",
    "step130_float_extremum_scans::",
    "step131_int_scans::",
    "step132_int_arg::",
    "step125_int_bool_views::",
    "step126_int_mask_abs::",
    "step127_nd_indexing::",
    "step128_cross_int_matmul::",
    "step129_prelu_residency::",
    "step133_remainder::",
    "step134_burn_remainder::",
    "step105_mutex::probe_uncontended_acquire_release_survives",
    "step105_mutex::uncontended_t",
    "step105_mutex::state_does_not_leak_from_one_run_into_the_next",
    "step105_mutex::silicon_release_of_unheld_and_reacquire_complete_without_effect",
    "step105_mutex::contended_handoff_follows_round_robin_for_every_mutex_and_holder",
    "step105_mutex::control_an_unlocked_waiter_is_not_excluded_and_the_gate_notices",
    "step105_mutex::control_a_waiter_on_another_mutex_is_not_excluded",
    "step105_mutex::deadline_reports_blocked_and_the_host_release_completes_the_role",
    "step106_l1_atomics::silicon_gates::probe_",
    "step106_l1_atomics::silicon_gates::atincget_wraps",
    "step106_l1_atomics::silicon_gates::control_atincget",
    "step106_l1_atomics::silicon_gates::atincget_is_atomic",
    "step106_l1_atomics::silicon_gates::atswap_group_form",
    "step106_l1_atomics::silicon_gates::control_atswap",
    "step106_l1_atomics::silicon_gates::atcas_with_the_compare_already_met",
    "step106_l1_atomics::silicon_gates::atincgetptr_follows",
    "step106_l1_atomics::silicon_gates::atcas_blocks_until_the_host",
    "step106_l1_atomics::silicon_gates::blocked_atomic_monopolizes_the_scalar_unit",
    "step106_l1_atomics::silicon_gates::atcas_is_freed_by_the_other_roles_risc_v_core",
    "step106_l1_atomics::silicon_gates::atincgetptr_pop_blocks_until_the_write_counter_is_poked",
    "step106_l1_atomics::silicon_gates::atincgetptr_push_blocks_until_the_read_counter_is_poked",
    "step105_mutex::a_poke_stores_a_word_from_the_runner_core",
    "step110_sfploadmacro::s0",
    "step110_sfploadmacro::s1",
    "step110_sfploadmacro::s_restore",
    "step119_device_write_fence::silicon_gates::posted_then_fenced_l1_writes_read_back_exactly",
    "step114_bf16_unpack_to_dst::silicon_probe_bf16_unpack_to_dst_isolated",
    "step114_bf16_unpack_to_dst::bf16_unpack_to_dst_reads_back_widened",
    "step114_bf16_unpack_to_dst::silicon_bf16_dst16_pack_round_trip",
    "step112_packer_relu_edge::silicon_",
    "step112_packer_relu_edge::packer_",
    "step112_packer_relu_edge::relu_unspecified_classes",
    "step113_unpacker_modes::silicon_probe_",
    "step113_unpacker_modes::tileize_strips_match_the_row_stride_model",
    "step113_unpacker_modes::unpacker_transpose_swaps_row_and_column_low_nibbles",
    "step143_fp16_storage::raw_fp16",
    "step143_fp16_storage::widen",
    "step143_fp16_storage::narrowing_matches",
    "step143_fp16_storage::physical_fp16",
    "step144_burn_fp16::",
    "step116_noc_atomics::silicon::silicon_noc_atomic_",
    "step116_noc_atomics::silicon::silicon_rejects_",
    "step117_niu_completion::silicon::silicon_niu_rtz_minimal_probe",
    "step117_niu_completion::silicon::silicon_niu_rtz_source_follows_completion",
    "step117_niu_completion::silicon::silicon_niu_rtz_source_is_sticky_until_cleared",
    "step117_niu_completion::silicon::silicon_niu_rtz_is_not_a_multicast_completion",
    "step118_mover_fast_path::silicon::silicon_x6_fast_read_path_matches_the_slow_one",
    "step118_mover_fast_path::silicon::silicon_x6_rejects_a_skipped_destination",
    "step118_mover_fast_path::silicon::silicon_x6_oracle_rejects_a_flipped_bit",
    "step115_noc_multicast::silicon::",
    "step107_mmio_regs::silicon::",
    "step140_prng_model::lane_initialisation_matches_the_model",
    "step141_random_kernel::",
    "step142_burn_random::",
    "step145_approx_math::",
    "step146_burn_approx::",
    "step147_mesh_trace::",
    // The mesh's bring-up proof (both cards): links reset in one call, or not reset, pass it and
    // carry exchanges each way (`TT_LINK_BRINGUP` unset is its `fresh` mode).
    "silicon_link_bringup::",
    "step111_matrix_debug::probe_movdbga2d_minimal_survives",
    "step111_matrix_debug::movdbga2d_addr_mod_",
    "step111_matrix_debug::mova2d_control_addr_mod_",
    "step111_matrix_debug::movdbga2d_eight_rows",
    "step111_matrix_debug::movdbga2d_one_row",
    "step111_matrix_debug::movdbga2d_addr_mod_1_two_blocks",
    "step111_matrix_debug::movdbga2d_format_override",
    "step111_matrix_debug::movdbga2d_denormal",
    "step111_matrix_debug::movdbga2d_data_mutants",
    "step111_matrix_debug::mova2d_control_one_row",
    "step111_matrix_debug::movdbga2d_reads_a_bank",
    "step111_matrix_debug::probe_gatesrcrst",
    "step111_matrix_debug::gatesrcrst_stale",
    "step135_sort::",
    "step136_burn_sort::",
    "step9_matmul::elw_broadcast_assignment_and_destination_fields",
    "step9_matmul::elw_oracles_reject_safe_instruction_mutants",
];

pub const USAGE: &str = "\
usage: cargo xtask silicon [options]

  Runs only under the shared hosts' card lock (tt-lock.sh 0|1|all, which sets
  TT_LOCK_CARD); a listing (--list) needs none. Under a single card's lock it
  refuses another --device, --device all, a TT_TOPOLOGY naming another card, and
  any selected test that opens both cards (by its binary or name: mesh, two
  cards, Ethernet, tensor- and data-parallel); `cargo xtask card-reset` resets
  only the lock's cards.

  --device N|all        which /dev/tenstorrent/N to run against (default 0);
                        `all` runs the whole selection on each card in turn
  --filter S            run only tests whose `binary::test` name contains S;
                        repeatable, and the selection runs in filter order. S
                        selects from the binaries whose name contains its part
                        before `::` (only those are built); S whose part names
                        no binary selects from all of them
  --smoke               the everyday smoke test: burn-tt against burn-flex,
                        from single ops up to the reduced training runs
                        (adds the filters in `SMOKE`, after any given)
  --include-ignored     also run #[ignore] tests (the exploratory probes)
  --keep-going          do not stop at the first failure
  --timeout-secs N      per-test wall-clock limit (default 120; the few gates listed
                        in `LONG` get at least theirs unless this is given)
  --feature NAME        also build `tt-tests` with this feature (repeatable): the opt-in
                        experiment `ttinsn-experiment`
  --release             build the suite optimised; every timing worth quoting
                        comes from this, since the dev build is not a baseline
  --profile             run each test in burn-tt's profile mode (`TT_PROFILE`): where the
                        device's and the host's time goes, by Burn op, eager and traced,
                        written to target/silicon/profile/<stamp>/<test>/chip<N>/
  --dry-run             build and select, check the card lock covers the job,
                        and stop before any card is touched
  --list                print the selection and exit without touching a card";

/// Every card the driver has enumerated.
fn all_devices() -> Result<Vec<u16>, String> {
    let mut v: Vec<u16> = std::fs::read_dir("/dev/tenstorrent")
        .map_err(|e| format!("/dev/tenstorrent: {e}"))?
        .filter_map(|e| e.ok()?.file_name().to_str()?.parse().ok())
        .collect();
    v.sort();
    if v.is_empty() {
        return Err("no cards under /dev/tenstorrent".into());
    }
    Ok(v)
}

pub fn run(args: impl Iterator<Item = String>) -> Result<(), String> {
    let o = parse(args)?;
    let (_, results) = run_opts(&o)?;
    if results.iter().all(|r| r.2 == Verdict::Pass) {
        Ok(())
    } else {
        Err("silicon suite failed".into())
    }
}

/// What `cargo xtask bench` runs by default, in order: device-timed memory,
/// the core path, the Ethernet counter's own gate, then Ethernet -- which
/// needs that gate to have passed -- and the host link last.
pub const BENCH: &[&str] = &[
    "silicon_bench_memory::",
    "silicon_bench_path::",
    "silicon_eth_clock::",
    "silicon_bench_eth::",
    // F2: a hop and a two-card exchange driven by the E1s (`docs/guide/multi-card.md`).
    "silicon_bench_eth_hop::",
    "silicon_bench_mesh_exchange::",
    "silicon_perf::pcie_l1",
    "silicon_perf::pcie_dram",
    // `tt-mnist`'s training as the binary runs it (MNIST at both sizes, the transformer), beside
    // burn-flex: the scoreboard's rows went stale for three weeks without it.
    "bench_training::",
];

pub const BENCH_USAGE: &str = "\
usage: cargo xtask bench [silicon options]

  Runs the firmware benchmarks (`BENCH` in xtask/src/silicon.rs, or the
  given --filter selection) as `cargo xtask silicon --release
  --include-ignored`, with a 900 s per-test limit unless --timeout-secs says
  otherwise, then collects every `BENCH {json}` line the tests printed into

    target/silicon/bench/<stamp>.jsonl   one record per line, with its test
    target/silicon/bench/<stamp>.md      the same as a table

  Takes every `cargo xtask silicon` option; see `cargo xtask silicon --help`.";

/// `cargo xtask bench`: the benchmark preset of the silicon runner, plus the
/// collection of what the benchmarks reported.
pub fn bench(args: impl Iterator<Item = String>) -> Result<(), String> {
    let args: Vec<String> = args.collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        return Err(BENCH_USAGE.into());
    }
    let mut o = parse(args.iter().cloned())?;
    o.release = true;
    o.include_ignored = true;
    if !args.iter().any(|a| a == "--timeout-secs") {
        o.timeout = Duration::from_secs(900);
    }
    if o.filters.is_empty() {
        o.filters.extend(BENCH.iter().map(|s| s.to_string()));
    }
    let (stamp, results) = run_opts(&o)?;
    if o.list_only || o.dry_run {
        return Ok(());
    }
    let dir = workspace_root().join("target/silicon/bench");
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut jsonl = String::new();
    let mut md = String::from(
        "| test | dev | result | timed | median | unit | p10 | p90 | GB/s | % of peak | peak |\n\
         |---|--:|---|---|--:|---|--:|--:|--:|--:|---|\n",
    );
    let mut conditions = String::new();
    for (dev, full, verdict, out) in &results {
        let text = std::fs::read_to_string(out).unwrap_or_default();
        for rec in text.lines().filter_map(|l| l.strip_prefix("BENCH ")) {
            jsonl += &format!("{{\"test\":\"{full}\",\"dev\":{dev},\"verdict\":\"{verdict}\",\"record\":{rec}}}\n");
            if rec.contains("\"kind\":\"conditions\"") {
                if conditions.is_empty() {
                    conditions = rec.to_string();
                }
                continue;
            }
            let f = |k: &str| json_field(rec, k).unwrap_or_default();
            md += &format!(
                "| {} | {dev} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
                full.split("::").last().unwrap_or(full),
                f("key"),
                f("timed"),
                num(&f("median")),
                f("unit"),
                num(&f("p10")),
                num(&f("p90")),
                f("gbps"),
                f("pct_of_peak"),
                f("peak"),
            );
        }
    }
    let jsonl_path = dir.join(format!("{stamp}.jsonl"));
    let md_path = dir.join(format!("{stamp}.md"));
    std::fs::write(&jsonl_path, jsonl).map_err(|e| format!("{}: {e}", jsonl_path.display()))?;
    std::fs::write(&md_path, format!("conditions: `{conditions}`\n\n{md}"))
        .map_err(|e| format!("{}: {e}", md_path.display()))?;
    println!(
        "benchmarks collected into {} and {}",
        jsonl_path.display(),
        md_path.display()
    );
    if results.iter().all(|r| r.2 == Verdict::Pass) {
        Ok(())
    } else {
        Err("a benchmark failed; what the others reported was still collected".into())
    }
}

/// A value from one flat JSON object, as its text, quotes removed.
pub(crate) fn json_field(obj: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\":");
    let start = obj.find(&pat)? + pat.len();
    let rest = &obj[start..];
    if let Some(r) = rest.strip_prefix('"') {
        return Some(r[..r.find('"')?].to_string());
    }
    let end = rest.find([',', '}']).unwrap_or(rest.len());
    Some(rest[..end].to_string())
}

fn num(s: &str) -> String {
    s.parse::<f64>()
        .map_or(s.to_string(), |v| format!("{v:.3}"))
}

type Results = Vec<(u16, String, Verdict, PathBuf)>;

fn run_opts(o: &Opts) -> Result<(u64, Results), String> {
    let root = workspace_root();
    // Refuse a job its card lock does not cover before building anything (a listing needs no lock).
    let lock = std::env::var("TT_LOCK_CARD").ok();
    let topology = std::env::var("TT_TOPOLOGY").ok();
    if !o.list_only {
        lock_guard(
            lock.as_deref(),
            &o.devices,
            o.device_all,
            topology.as_deref(),
        )?;
    }
    let binaries = build(
        &root,
        o.release,
        &select(&o.features, &targets(&root, &o.filters)),
    )?;

    let mut selection = Vec::new();
    for (b, tests) in binaries.iter().zip(list_all(&binaries, o.include_ignored)?) {
        for test in tests {
            let full = format!("{}::{test}", b.name);
            selection.push((full, b.clone(), test));
        }
    }
    if !o.filters.is_empty() {
        // Filter order is run order, so a caller can say "Phase 2, then Phase 3"
        // and have the riskier group gate the next one.
        // A filter that matches nothing is a typo or a renamed test, and with
        // `--smoke` a stale preset entry; either way, say so rather than run less.
        let unmatched: Vec<&String> = o
            .filters
            .iter()
            .filter(|f| !selection.iter().any(|s| s.0.contains(f.as_str())))
            .collect();
        if !unmatched.is_empty() {
            return Err(format!("no test matches the filter(s) {unmatched:?}"));
        }
        let mut ordered = Vec::new();
        for f in &o.filters {
            for s in &selection {
                if s.0.contains(f.as_str()) && !ordered.iter().any(|o: &(String, _, _)| o.0 == s.0)
                {
                    ordered.push(s.clone());
                }
            }
        }
        selection = ordered;
    }
    if selection.is_empty() {
        return Err("no tests selected".into());
    }
    if o.list_only {
        for (full, _, _) in &selection {
            println!("{full}");
        }
        return Ok((0, Vec::new()));
    }

    let names: Vec<String> = selection.iter().map(|s| s.0.clone()).collect();
    lock_guard_tests(lock.as_deref(), &names)?;
    if o.dry_run {
        for full in &names {
            println!("would run on {:?}: {full}", o.devices);
        }
        println!(
            "dry run: the card lock (TT_LOCK_CARD={}) covers the job",
            lock.as_deref().unwrap_or("-")
        );
        return Ok((0, Vec::new()));
    }
    preflight(&o.devices)?;

    let dir = root.join("target/silicon");
    std::fs::create_dir_all(dir.join("out")).map_err(|e| format!("{}: {e}", dir.display()))?;
    let stamp = claim_stamp(&dir)?;
    let log_path = dir.join(format!("{stamp}.log"));
    let mut log = Log::open(&log_path)?;
    let boot = boot_id();
    println!("logging to {}", log_path.display());
    // A timing in the log is only comparable with one from the same profile.
    let profile = if o.release { "release" } else { "dev" };
    log.line(&format!("{} boot={boot} PROFILE {profile}", unix_secs()))?;

    let mut results = Vec::new();
    'cards: for &dev in &o.devices {
        for (full, bin, test) in &selection {
            if dev != 0 && card0_only(bin) {
                println!("dev{dev} SKIP    {full}: runs on card 0 only");
                continue;
            }
            log.line(&format!(
                "{} boot={boot} dev={dev} START {full}",
                unix_secs()
            ))?;
            let out_path = dir
                .join("out")
                .join(format!("{stamp}-dev{dev}-{}.txt", full.replace("::", "__")));
            let started = Instant::now();
            // `cargo test` runs a package's tests from its own directory.
            let mut env = vec![("TT_SILICON_DEVICE", dev.to_string())];
            if o.profile {
                let at = dir
                    .join("profile")
                    .join(stamp.to_string())
                    .join(full.replace("::", "__"));
                println!("dev{dev} profile {}", at.display());
                env.push(("TT_PROFILE", at.display().to_string()));
            }
            let timeout = match LONG.iter().find(|(name, _)| *name == full) {
                Some(&(_, secs)) if !o.timeout_given => o.timeout.max(Duration::from_secs(secs)),
                _ => o.timeout,
            };
            let verdict = run_one(&bin.exe, test, &bin.dir, &env, timeout, &out_path)?;
            let secs = started.elapsed().as_secs_f64();
            log.line(&format!(
                "{} boot={boot} dev={dev} END {full} {verdict} {secs:.2}s",
                unix_secs()
            ))?;
            println!("dev{dev} {verdict:<7} {secs:>7.2}s  {full}");
            let failed = verdict != Verdict::Pass;
            results.push((dev, full.clone(), verdict, out_path));
            if failed && !o.keep_going {
                break 'cards;
            }
        }
    }

    let failures: Vec<_> = results.iter().filter(|r| r.2 != Verdict::Pass).collect();
    println!(
        "\n{} run, {} passed, {} failed",
        results.len(),
        results.len() - failures.len(),
        failures.len()
    );
    for (dev, full, verdict, out) in &failures {
        println!("  dev{dev} {verdict} {full}\n    output: {}", out.display());
    }
    Ok((stamp, results))
}

/// The cargo selection for the silicon test binaries: `tt-tests` with its `silicon`
/// feature (and any experiment features the caller asked for), the Burn
/// conformance suite built for silicon too, whose smoke subset `SMOKE` lists, and
/// `tt-mnist`'s benchmarks; only the test binaries `targets` names, if it names any.
fn select(features: &[String], targets: &Option<Vec<String>>) -> Vec<String> {
    let features: Vec<String> = std::iter::once("silicon".to_string())
        .chain(features.iter().cloned())
        .map(|f| format!("tt-tests/{f}"))
        .chain(std::iter::once("burn-tt-conformance/silicon".to_string()))
        .collect();
    let mut select: Vec<String> = vec![
        "-p".into(),
        "tt-tests".into(),
        "-p".into(),
        "burn-tt-conformance".into(),
        // Its training benchmarks (`crates/tt-mnist/tests/bench_training.rs`, ignored: run by
        // `cargo xtask bench`), which run the `tt-mnist` binary cargo builds beside them.
        "-p".into(),
        "tt-mnist".into(),
        "--features".into(),
        features.join(","),
    ];
    for t in targets.iter().flatten() {
        select.extend(["--test".into(), t.clone()]);
    }
    select
}

/// The test binaries the filters can select from, so a filtered run builds only
/// those (linking all of them takes minutes). A filter selects from the binaries
/// whose name contains its first `::`-separated part. `None`, build everything,
/// when there are no filters or a filter's first part is in no binary's name: it
/// may be a test path, matched in any binary.
fn targets(root: &Path, filters: &[String]) -> Option<Vec<String>> {
    if filters.is_empty() {
        return None;
    }
    let names: Vec<String> = ["tt-tests", "burn-tt-conformance", "tt-mnist"]
        .iter()
        .flat_map(|c| std::fs::read_dir(root.join("crates").join(c).join("tests")).into_iter())
        .flatten()
        .filter_map(|e| {
            let p = e.ok()?.path();
            (p.extension()? == "rs").then_some(())?;
            Some(p.file_stem()?.to_str()?.to_string())
        })
        .collect();
    let mut want = std::collections::BTreeSet::new();
    for f in filters {
        let bin = f.split("::").next().unwrap_or_default();
        let hits: Vec<&String> = names.iter().filter(|n| n.contains(bin)).collect();
        if bin.is_empty() || hits.is_empty() {
            return None;
        }
        want.extend(hits.into_iter().cloned());
    }
    Some(want.into_iter().collect())
}

/// Test binaries every test of which opens both cards: the mesh's, Ethernet's, and the tensor- and
/// data-parallel engines'.
const TWO_CARD_BINARIES: &[&str] = &[
    "step2_multichip",
    "step291_mesh_gather",
    "step396_link_bringup",
    "silicon_link_bringup",
    "step292_tp_engine",
    "step293_dp_all_reduce",
    "step294_dp_mnist",
    "step296_dp_ethernet",
    "step388_layer_pipeline",
    "step474_pair_snapshot",
    "silicon_two_cards",
    "silicon_eth_link",
    "silicon_eth_clock",
    "silicon_bench_eth",
    "silicon_bench_eth_hop",
    "silicon_bench_eth_ring",
    "silicon_bench_mesh_exchange",
    "silicon_mesh_stream",
    "silicon_tp_decode",
    "silicon_tp_gather",
    "silicon_tp_inkling",
    "silicon_tp_qwen4",
    "silicon_pipeline_qwen4",
];

/// Words in a test's name that say it opens both cards, in any binary.
const TWO_CARD_WORDS: &[&str] = &[
    "two_card",
    "two_chips",
    "both_card",
    "on_cards",
    "mesh",
    "multichip",
    "data_parallel",
    "tensor_parallel",
];

/// Whether test `full` (`binary::path::name`) opens both cards, as far as its name says. A test this
/// misses is still refused where it opens the other card (`tt_kmd`'s `TT_LOCK_CARD` check).
fn two_card(full: &str) -> bool {
    let bin = full.split("::").next().unwrap_or("");
    TWO_CARD_BINARIES.contains(&bin) || TWO_CARD_WORDS.iter().any(|w| full.contains(w))
}

/// The shared hosts' card lock (`tt-lock.sh 0|1|all`, which exports `TT_LOCK_CARD`) must cover the
/// job: a single-card lock lets the other card run another job at the same time, so a job under it
/// may touch no other card. Refused: no lock; under `0` or `1`, `--device all` or another card, or a
/// `TT_TOPOLOGY` naming another card. Under `all`, anything.
fn lock_guard(
    lock: Option<&str>,
    devices: &[u16],
    device_all: bool,
    topology: Option<&str>,
) -> Result<(), String> {
    let Some(lock) = lock else {
        return Err(
            "no card lock: run card jobs under tt-lock.sh 0|1|all, which sets \
                    TT_LOCK_CARD (a listing, --list, needs none)"
                .into(),
        );
    };
    if lock == "all" {
        return Ok(());
    }
    let card: u16 = lock
        .parse()
        .map_err(|_| format!("TT_LOCK_CARD={lock}: expected 0, 1 or all"))?;
    let all = "the lock of every card (tt-lock.sh all)";
    if device_all {
        return Err(format!(
            "--device all under a lock of card {card} only: a job on every card needs {all}"
        ));
    }
    if let Some(&d) = devices.iter().find(|&&d| d != card) {
        return Err(format!(
            "--device {d} under a lock of card {card} only: take card {d}'s lock"
        ));
    }
    if let Some(t) = topology {
        let others: Vec<u16> = t
            .split(|c: char| !c.is_ascii_digit())
            .filter_map(|n| n.parse().ok())
            .filter(|&n| n != card)
            .collect();
        if !others.is_empty() {
            return Err(format!(
                "TT_TOPOLOGY={t} names card(s) {others:?} under a lock of card {card} only: \
                 a job on two cards needs {all}"
            ));
        }
    }
    Ok(())
}

/// [`lock_guard`] for the selected tests: under a single-card lock, none that opens both cards.
fn lock_guard_tests(lock: Option<&str>, tests: &[String]) -> Result<(), String> {
    if matches!(lock, None | Some("all")) {
        return Ok(());
    }
    let two: Vec<&String> = tests.iter().filter(|t| two_card(t)).collect();
    if two.is_empty() {
        return Ok(());
    }
    Err(format!(
        "under a lock of card {} only, these tests open both cards: {two:?}; run them under \
         tt-lock.sh all, or narrow the filter",
        lock.unwrap_or("?")
    ))
}

/// `cargo xtask card-reset [--dry-run]` (also `reset-cards`): reset the cards the job's lock holds
/// (`TT_LOCK_PCI`, set by tt-lock.sh) and no other, in ONE call of tt-smi (`TT_SMI`, else
/// `~/.tenstorrent-venv/bin/tt-smi`, else `tt-smi` on the path). Refused without a lock: a reset of
/// a card another job holds kills that job.
///
/// Under the lock of both cards it then checks the links between them ([`crate::card_links`]):
/// every end of the first two links must expect TT-link sequence number 0, read by
/// `crates/tt-kmd/examples/link_seq.rs` (built before the reset) and printed; while an end does
/// not, the reset is repeated at most twice more as card 0, then card 1, a call each
/// ([`crate::card_links::reset_calls`]), then refused by name. Under one card's lock the card is reset
/// alone and its links are not read (the other card belongs to another job).
pub fn card_reset(args: impl Iterator<Item = String>) -> Result<(), String> {
    let args: Vec<String> = args.collect();
    if args.iter().any(|a| a == "--help" || a == "-h") || args.iter().any(|a| a != "--dry-run") {
        return Err(
            "usage: cargo xtask card-reset [--dry-run]\n\n  Resets the cards the \
                    job's card lock holds (TT_LOCK_PCI, set by tt-lock.sh 0|1|all), and no other, \
                    in one tt-smi call;\n  under tt-lock.sh all it then checks that every end of \
                    the two cards' links expects TT-link sequence 0,\n  resetting again at most \
                    twice more (card 0, then card 1, a call each)."
                .into(),
        );
    }
    let lock = std::env::var("TT_LOCK_CARD").ok();
    let pci = std::env::var("TT_LOCK_PCI").ok();
    let cmd = reset_command(lock.as_deref(), pci.as_deref())?;
    let smi = std::env::var("TT_SMI").ok().unwrap_or_else(|| {
        let venv = std::env::var("HOME").unwrap_or_default() + "/.tenstorrent-venv/bin/tt-smi";
        if Path::new(&venv).exists() {
            venv
        } else {
            "tt-smi".into()
        }
    });
    let both = lock.as_deref() == Some("all");
    let bdfs: Vec<String> = cmd[1..].to_vec();
    let build = [
        "build",
        "--release",
        "-q",
        "-p",
        "tt-kmd",
        "--features",
        "dev-lock",
        "--example",
        "link_seq",
    ];
    let read: Vec<String> = [
        "run",
        "--release",
        "-q",
        "-p",
        "tt-kmd",
        "--features",
        "dev-lock",
    ]
    .iter()
    .chain(&["--example", "link_seq", "--"])
    .map(|s| s.to_string())
    .chain(bdfs.iter().cloned())
    .collect();
    println!("card-reset: first {smi} {}", cmd.join(" "));
    if both {
        println!(
            "card-reset: then cargo {}; while an end does not expect 0, at most twice more: \
             {smi} -r {}, then {smi} -r {}, and the read again",
            read.join(" "),
            bdfs[0],
            bdfs[1]
        );
    } else {
        println!(
            "card-reset: one card's lock: its links are not read. A mesh needs both cards reset \
             in one call (tt-lock.sh all cargo xtask card-reset): the other card's ends still \
             expect this card's old TT-link sequence numbers, and Mesh::new refuses the links"
        );
    }
    if args.iter().any(|a| a == "--dry-run") {
        return Ok(());
    }
    let root = workspace_root();
    if both {
        let status = std::process::Command::new("cargo")
            .args(build)
            .current_dir(&root)
            .status()
            .map_err(|e| format!("cargo build of link_seq: {e}"))?;
        if !status.success() {
            return Err(format!("cargo {}: {status}", build.join(" ")));
        }
    }
    let reset = |attempt: u32| {
        for call in crate::card_links::reset_calls(attempt, &bdfs) {
            println!("card-reset: reset {attempt}: {smi} {}", call.join(" "));
            let status = std::process::Command::new(&smi)
                .args(&call)
                .status()
                .map_err(|e| format!("{smi}: {e}"))?;
            if !status.success() {
                return Err(format!("{smi} {}: {status}", call.join(" ")));
            }
        }
        Ok(())
    };
    if !both {
        reset(1)?;
        println!(
            "card-reset: one card reset alone: the other card may now hold old packets; the next \
             two-card job must run cargo xtask card-reset under tt-lock.sh all"
        );
        return Ok(());
    }
    let check = || {
        let out = std::process::Command::new("cargo")
            .args(&read)
            .current_dir(&root)
            .output()
            .map_err(|e| format!("link_seq: {e}"))?;
        let text = String::from_utf8_lossy(&out.stdout);
        if !out.status.success() {
            return Err(format!(
                "link_seq failed ({}): {}{}",
                out.status,
                text.trim(),
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        let read = crate::card_links::parse(&text)?;
        println!(
            "card-reset: read: {} links up; {}",
            read.links,
            crate::card_links::summary(&read)
        );
        crate::card_links::verdict(&read)
    };
    let (summary, retries) = crate::card_links::reset_until_fresh(reset, check)?;
    println!("card-reset: all four ends at 0 after {retries} retries ({summary})");
    Ok(())
}

/// tt-smi's arguments resetting the PCI functions `pci` names, which must be the lock's cards.
fn reset_command(lock: Option<&str>, pci: Option<&str>) -> Result<Vec<String>, String> {
    let (Some(lock), Some(pci)) = (lock, pci) else {
        return Err(
            "no card lock (TT_LOCK_CARD, TT_LOCK_PCI unset): reset only under \
                    tt-lock.sh 0|1|all, and only its cards"
                .into(),
        );
    };
    let functions: Vec<&str> = pci.split_whitespace().collect();
    let want = if lock == "all" { 2 } else { 1 };
    if functions.len() != want
        || !functions.iter().all(|f| {
            f.len() == 12
                && f.chars()
                    .all(|c| c.is_ascii_hexdigit() || c == ':' || c == '.')
        })
    {
        return Err(format!(
            "TT_LOCK_PCI={pci:?} does not name the {want} PCI function(s) of TT_LOCK_CARD={lock}"
        ));
    }
    let mut out = vec!["-r".to_string()];
    out.extend(functions.iter().map(|f| f.to_string()));
    Ok(out)
}

/// Binaries whose tests always run on card 0 (`TtDevice::default()`), whatever
/// `--device` says: running them on another card would test card 0 again.
fn card0_only(bin: &Built) -> bool {
    bin.dir.ends_with("burn-tt-conformance")
}

/// Refuse to start against a card that is not there, and say out loud whether the
/// ARC watchdog is armed.
pub(crate) fn preflight(devices: &[u16]) -> Result<(), String> {
    for d in devices {
        let p = format!("/dev/tenstorrent/{d}");
        if !Path::new(&p).exists() {
            return Err(format!("{p} does not exist"));
        }
    }
    let param = "/sys/module/tenstorrent/parameters/auto_reset_timeout";
    match std::fs::read_to_string(param).map(|v| v.trim().to_string()) {
        Ok(v) if v == "0" => {
            println!("auto_reset_timeout=0: a hung NoC wedges the card, not the host")
        }
        Ok(v) => println!(
            "note: auto_reset_timeout={v} -- the ARC watchdog is armed, so a hung NoC \
             resets the chip and drops the PCIe link"
        ),
        Err(e) => println!("note: cannot read {param} ({e})"),
    }
    Ok(())
}

pub(crate) struct Log(File);

impl Log {
    pub(crate) fn open(path: &Path) -> Result<Self, String> {
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map(Log)
            .map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Append and `fsync`: a line that is not on disk when the host dies is a line
    /// that was never written.
    pub(crate) fn line(&mut self, s: &str) -> Result<(), String> {
        writeln!(self.0, "{s}").map_err(|e| e.to_string())?;
        self.0.sync_all().map_err(|e| e.to_string())
    }
}

pub(crate) fn boot_id() -> String {
    std::fs::read_to_string("/proc/sys/kernel/random/boot_id")
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "unknown".into())
}

/// A run ID no other run has: the clock, bumped past any `<stamp>.log` that already exists. The
/// file is created exclusively, so two runs that finish building in the same second (one job per
/// card, in parallel) take different IDs instead of sharing a log and overwriting each other's
/// collected benchmark files.
fn claim_stamp(dir: &Path) -> Result<u64, String> {
    let mut stamp = unix_secs();
    loop {
        let path = dir.join(format!("{stamp}.log"));
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(_) => return Ok(stamp),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => stamp += 1,
            Err(e) => return Err(format!("{}: {e}", path.display())),
        }
    }
}

pub(crate) fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod lock_tests {
    use super::*;

    /// What opens more than one card in a test's source: tt-tests' multi-card helpers, a mesh, the
    /// second card by number, or a two-card topology.
    const OPENERS: &[&str] = &[
        "with_mesh_device(",
        "with_devices(",
        "with_mesh_pair(",
        "attach_mesh(",
        "Mesh::new(",
        "open_card(1)",
        "\"tp:",
    ];

    /// One function of a source file: its name, the text of its attributes and its body.
    struct Func<'a> {
        name: &'a str,
        attrs: &'a str,
        body: &'a str,
    }

    /// The end of the braced block opening at `open` (`src[open] == '{'`): past its `}`. Skips
    /// strings, raw strings, character literals and comments.
    fn block_end(src: &str, open: usize) -> usize {
        let b = src.as_bytes();
        let (mut i, mut depth) = (open, 0usize);
        while i < b.len() {
            match b[i] {
                b'/' if b.get(i + 1) == Some(&b'/') => {
                    while i < b.len() && b[i] != b'\n' {
                        i += 1;
                    }
                }
                b'/' if b.get(i + 1) == Some(&b'*') => {
                    i = src[i + 2..].find("*/").map_or(b.len(), |e| i + 2 + e + 1);
                }
                b'r' if matches!(b.get(i + 1), Some(b'"' | b'#'))
                    && !b[i.saturating_sub(1)].is_ascii_alphanumeric() =>
                {
                    let hashes = b[i + 1..].iter().take_while(|&&c| c == b'#').count();
                    let close = format!("\"{}", "#".repeat(hashes));
                    let start = i + 2 + hashes;
                    i = src[start..]
                        .find(&close)
                        .map_or(b.len(), |e| start + e + close.len() - 1);
                }
                b'"' => {
                    i += 1;
                    while i < b.len() && b[i] != b'"' {
                        i += if b[i] == b'\\' { 2 } else { 1 };
                    }
                }
                b'\'' if b.get(i + 2) == Some(&b'\'') => i += 2,
                b'\'' if b.get(i + 1) == Some(&b'\\') => {
                    i = src[i + 2..].find('\'').map_or(b.len(), |e| i + 2 + e);
                }
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        return i + 1;
                    }
                }
                _ => {}
            }
            i += 1;
        }
        b.len()
    }

    /// Every function of `src`, nested ones too.
    fn funcs(src: &str) -> Vec<Func<'_>> {
        let mut out = Vec::new();
        let mut at = 0;
        while let Some(k) = src[at..].find("fn ") {
            let k = at + k;
            at = k + 3;
            if k > 0
                && (src.as_bytes()[k - 1].is_ascii_alphanumeric() || src.as_bytes()[k - 1] == b'_')
            {
                continue;
            }
            let rest = &src[k + 3..];
            let len = rest
                .find(|c: char| !(c.is_alphanumeric() || c == '_'))
                .unwrap_or(0);
            if len == 0 {
                continue;
            }
            let name = &rest[..len];
            // Its body: the first `{` after the name, unless a `;` (a declaration) comes first.
            let Some(open) = src[k..].find(['{', ';']).map(|o| k + o) else {
                break;
            };
            if src.as_bytes()[open] == b';' {
                continue;
            }
            // Its attributes: back to the end of the item before it.
            let before = &src[..k];
            let from = before.rfind(['}', ';']).map_or(0, |p| p + 1);
            let end = block_end(src, open);
            out.push(Func {
                name,
                attrs: &src[from..k],
                body: &src[open..end],
            });
        }
        out
    }

    /// The tests of a silicon build in `src` that open more than one card, directly or through a
    /// function of the same file.
    fn multi_card_tests(src: &str) -> Vec<String> {
        if src.contains("#![cfg(not(feature = \"silicon\"))]") {
            return Vec::new();
        }
        let fs = funcs(src);
        let mut multi: Vec<bool> = fs
            .iter()
            .map(|f| OPENERS.iter().any(|o| f.body.contains(o)))
            .collect();
        loop {
            let mut grew = false;
            for i in 0..fs.len() {
                if multi[i] {
                    continue;
                }
                let calls = |g: &Func| {
                    [format!("{}(", g.name), format!("{}::<", g.name)]
                        .iter()
                        .any(|c| {
                            fs[i].body.match_indices(c.as_str()).any(|(p, _)| {
                                p == 0 || {
                                    let c = fs[i].body.as_bytes()[p - 1];
                                    !(c.is_ascii_alphanumeric() || c == b'_')
                                }
                            })
                        })
                };
                if fs
                    .iter()
                    .zip(&multi)
                    .any(|(g, &m)| m && g.name != fs[i].name && calls(g))
                {
                    multi[i] = true;
                    grew = true;
                }
            }
            if !grew {
                break;
            }
        }
        fs.iter()
            .zip(multi)
            .filter(|(f, m)| {
                *m && f.attrs.contains("#[test]")
                    && !f.attrs.contains("#[cfg(not(feature = \"silicon\"))]")
            })
            .map(|(f, _)| f.name.to_string())
            .collect()
    }

    /// Every test of tt-tests that opens more than one card is classified two-card ([`two_card`]),
    /// found from its source: a test that calls a multi-card helper, a mesh, or card 1, itself or
    /// through a function of its file. A new two-card test cannot run under `tt-lock.sh 0|1` unseen
    /// (`step12_mnist`'s sharded test did, 2026-12-18).
    #[test]
    fn every_test_that_opens_two_cards_is_classified_so() {
        let dir = workspace_root().join("crates/tt-tests/tests");
        let mut found = Vec::new();
        let mut missed = Vec::new();
        let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|e| e == "rs"))
            .collect();
        files.sort();
        for path in files {
            let bin = path.file_stem().unwrap().to_string_lossy().to_string();
            let src = std::fs::read_to_string(&path).unwrap();
            for name in multi_card_tests(&src) {
                let full = format!("{bin}::{name}");
                if !two_card(&full) {
                    missed.push(full.clone());
                }
                found.push(full);
            }
        }
        assert!(
            found.iter().any(|t| t.starts_with("step294_dp_mnist::")),
            "the scan found no known two-card test: {found:?}"
        );
        assert!(
            missed.is_empty(),
            "these tests open more than one card, but the card lock's classifier (TWO_CARD_BINARIES, \
             TWO_CARD_WORDS) does not say so: {missed:#?}"
        );
    }

    /// The scan follows a test's calls into its file's functions, skips tests a silicon build leaves
    /// out, and a brace in a string or a comment does not end a function.
    #[test]
    fn the_scan_follows_calls_and_skips_simulator_only_tests() {
        let src = r##"
            fn helper(n: usize) { let s = "}"; /* } */ with_mesh_device(Config::default(), n, |d| {}); }
            fn indirect() { helper(2) }
            #[test]
            fn on_two() { indirect(); }
            #[test]
            #[cfg(not(feature = "silicon"))]
            fn on_ttsim() { helper(2) }
            #[test]
            fn on_one() { let c = '}'; with_device(Config::default(), |d| {}); }
        "##;
        assert_eq!(multi_card_tests(src), ["on_two"]);
    }

    /// The card lock refuses what it does not cover, and lets through what it does.
    #[test]
    fn the_card_lock_refuses_what_it_does_not_cover() {
        // No lock: refused.
        assert!(lock_guard(None, &[0], false, None)
            .unwrap_err()
            .contains("no card lock"));
        // Card 0's lock: card 0 runs, card 1, `--device all` and a two-card topology do not.
        assert!(lock_guard(Some("0"), &[0], false, None).is_ok());
        assert!(lock_guard(Some("0"), &[0], false, Some("tp:0")).is_ok());
        assert!(lock_guard(Some("0"), &[1], false, None)
            .unwrap_err()
            .contains("--device 1"));
        assert!(lock_guard(Some("1"), &[0], false, None).is_err());
        assert!(lock_guard(Some("0"), &[0, 1], true, None)
            .unwrap_err()
            .contains("--device all"));
        assert!(lock_guard(Some("0"), &[0], false, Some("tp:0,1"))
            .unwrap_err()
            .contains("TT_TOPOLOGY"));
        assert!(lock_guard(Some("1"), &[1], false, Some("tp:1,0")).is_err());
        assert!(
            lock_guard(Some("2"), &[0], false, None).is_err()
                && lock_guard(Some("x"), &[0], false, None).is_err()
        );
        // Every card's lock: anything.
        assert!(lock_guard(Some("all"), &[0, 1], true, Some("tp:0,1")).is_ok());
        // Two-card tests under a single-card lock: refused by binary or by name.
        let t = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let one = t(&["step324_route::products::a_lost_lane_is_caught"]);
        assert!(lock_guard_tests(Some("0"), &one).is_ok());
        for two in [
            "step324_route::two_cards_run_the_router_as_the_composition",
            "step291_mesh_gather::anything",
            "silicon_tp_qwen4::four_layers_on_two_cards_are_the_one_card_oracles_bit_for_bit",
            "step147_mesh_trace::x",
            "silicon_bench_eth::y",
        ] {
            let e = lock_guard_tests(Some("0"), &t(&[two])).unwrap_err();
            assert!(e.contains(two), "{e}");
            assert!(lock_guard_tests(Some("all"), &t(&[two])).is_ok());
        }
        // A reset names the lock's own cards and nothing else.
        assert_eq!(
            reset_command(Some("0"), Some("0000:01:00.0")).unwrap(),
            ["-r", "0000:01:00.0"]
        );
        assert_eq!(
            reset_command(Some("all"), Some("0000:01:00.0 0000:02:00.0"))
                .unwrap()
                .len(),
            3
        );
        assert!(reset_command(None, None).is_err());
        assert!(reset_command(Some("0"), Some("0000:01:00.0 0000:02:00.0")).is_err());
        assert!(reset_command(Some("0"), Some("0")).is_err());
    }
}
