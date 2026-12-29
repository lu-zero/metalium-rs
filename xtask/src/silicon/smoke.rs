//! What `cargo xtask silicon --smoke` runs. A new gate goes beside those of its kind.

/// What `--smoke` runs, in order: the device backend against `burn-flex`,
/// cheapest claim first, so a broken op fails before a training run spends a
/// minute finding it. Simulator validation is plain `cargo test`; this is the
/// tier that says burn-tt still computes what Burn's CPU backend computes, on
/// the hardware it is for.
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
    "step480_failed_ops_keep_nothing::",
    "step481_leases::",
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
    // Lists that equal another live trace's, read from its region, which outlives it.
    "step482_shared_sections::",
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
    // What its matrices cost in BFP4 and BFP2, as `tt-quant solve` measures it, against burn-flex.
    "step398_glimmer::a_matrix_in_fewer",
    // Its traced chunk with the products streaming their weights and without: the same logits.
    "step398_glimmer::a_chunk_s_streamed",
    "step399_sum_norm_add::",
    // A filter of a draft's over blocks of rows, bit for bit its programs, eager and replayed.
    "step483_grouped_filter::",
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
    "step143_fp16_storage::narrowing_on_several",
    "step143_fp16_storage::physical_fp16",
    "step144_burn_fp16::",
    "step116_noc_atomics::silicon::silicon_noc_atomic_",
    "step116_noc_atomics::silicon::silicon_rejects_",
    "step117_niu_completion::silicon::silicon_niu_rtz_minimal_probe",
    "step117_niu_completion::silicon::silicon_niu_rtz_source_follows_completion",
    "step117_niu_completion::silicon::silicon_niu_rtz_source_is_sticky_until_cleared",
    "step117_niu_completion::silicon::silicon_niu_rtz_is_not_a_multicast_completion",
    "step118_mover_fast_path::silicon::",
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
