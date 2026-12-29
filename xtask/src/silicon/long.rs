//! The gates that need more than the default time limit.

/// Gates that need longer than the default limit, by `binary::test`, with the least time each
/// is given unless `--timeout-secs` says otherwise: about 1.7x its last measured run.
pub(super) const LONG: &[(&str, u64)] = &[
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
    // One of that gate's builds, over a quantized checkpoint, after burn-flex's F32 run: 237 s on
    // card 0 (`1798323231`).
    (
        "step475_quantized_checkpoint::a_quantized_checkpoint_agrees_with_huggingface",
        400,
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
    // One layer sixteen times over 128 tokens, on burn-flex and on one card: not yet timed.
    (
        "step398_glimmer::a_matrix_in_fewer_bits_costs_on_a_card_what_it_does_on_the_host",
        600,
    ),
    // Two loads and builds of four layers' traces, one card.
    (
        "step398_glimmer::a_chunk_s_streamed_products_keep_every_logit",
        1200,
    ),
    // 102 s to 496 s, by how busy the host is; ended at 360 s while still at work (`1798405331`).
    (
        "step398_glimmer::four_layers_on_two_cards_are_burn_flex_s",
        1200,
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
    // The reference alone is some 12 minutes on the host; 1,345 s of a mix whose blocks were not yet
    // timed (`1798377544`), and its limit must not end a run with both cards at work.
    (
        "step398_glimmer::four_sequences_on_two_cards_agree_with_transformers",
        3600,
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
    // Pretrained gates that the default 120 s ended while still at work (`1798499806`), then measured with a higher
    // limit: 260 s and 262 s (`1798511131`, `1798511648`), 235 s and 238 s (the same runs).
    ("step261_gemma4::gemma4_in_f32_on_the_device_agrees_with_flex", 450),
    (
        "step262_moss_image::a_transformer_step_and_a_decode_on_the_device_agree_with_flex",
        450,
    ),
    // 21 s with the checkpoint in the page cache (`1798511131`), 390 s without (`1798511648`).
    ("step263_qwen35_traced::the_first_layers_trace_as_they_run_eagerly", 700),
    // 390 s and 407 s (`1798528834`, `1798529457`).
    ("step362_logit_bits::inkling_2_mini", 700),
];
