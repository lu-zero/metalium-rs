# Kernel fusion

Three separate mechanisms are called fusion here:

1. **Burn-level fusers** (`burn_tt::fusion`): several Burn ops of a model become one device op.
2. **Fused kernels** (`tt_kernels`): one op whose program does several steps with the intermediates in `Dst` or L1.
   Fusers call these, and so do burn-tt's custom ops.
3. **The fused push** (`tt_isa::ttinsn`): the same math program, delivered to the coprocessor faster. It changes no
   op.

Fusion pays by removing traffic or many small ops. Removing one small op saves only its fixed cost, a few
microseconds, so check [failed approaches](../learnings/failed-approaches.md) and the
[profile](../learnings/profiling.md) before writing a fused form.

## `Tt` and `TtBackend`

| | `TtBackend` | `Tt` = `burn_fusion::Fusion<TtBackend>` |
|---|---|---|
| Ops run | as called | when the stream is flushed, after the fusers have looked at them |
| Fused forms | the backend's own overrides (`silu`, `softmax`, `sigmoid`...) | the fusers', plus custom ops |
| `with_numerics`, `with_matmul_mode` | apply on the calling thread | do **not** reach the ops, which run later. Set the contract on the attachment (`TtConfig::numerics`, `TT_NUMERICS`) |

`Tt` needs the `fusion` feature, which is on by default; without it `Tt` is `TtBackend`. `tt_models::generate` traces
on `Tt` by default, and resolving an output inside a capture flushes the stream, so the trace holds the fused ops.

burn-fusion 0.21 does not forward every op to the backend. Where it does not, Burn's default composition arrives, on
`Tt` only:

- `sigmoid` as eight ops between two casts, `softmax` as `max_dim`, `sub`, `exp`, `sum_dim`, `div`, `neg` as
  `mul_scalar(-1)`, `embedding` as `float_select`;
- `clamp_max(c)` as `greater_elem` and `mask_fill`, which keeps a NaN where `TtBackend` returns the bound. The two
  backends differ in bits there.

So compare a model's profile on both backends before crediting a fuser with a difference: `Tt` can also avoid, or
cause, a slow path of the backend's own op. `burn_tt::sigmoid` is one op on both.

## The fusers

`TtFusionRuntime::fusers` (`crates/burn-tt/src/fusion/mod.rs`) lists them. burn-fusion groups connected ops into
blocks, offers each op to every fuser, and runs the ready match with the highest score.

| Fuser | Finds | Counter |
|---|---|---|
| `ElementWiseFuser` (`eltwise.rs`) | `relu`, and `add` then `relu` | `tt_relu`, `tt_add_relu` |
| `ChainFuser(SILU_MUL)` (`chain.rs`) | Burn's `sigmoid`; `silu`; `silu(x) * y` | `tt_sigmoid`, `tt_silu`, `tt_silu_mul` |
| `RMS_NORM` | Burn's `RmsNorm` up to its scale | `tt_rms_norm` |
| `MUL_ADD` | `a b + c d` | `tt_mul_add` |
| `L2_CLIP` | `x min(t / (norm(x) + eps), cap)` | `tt_l2_clip` |
| `SOFTMAX`, `SCALED_SOFTMAX` | a short row's softmax, with or without a scale before it | `tt_softmax` |
| `PICK_NORMALIZE`, `PICK_RENORMALIZE` | a router's picks, normalised | `tt_pick_normalize` |
| `SUM_PRODUCTS` | `(x * w)` summed over rows, `x` a column | `tt_sum_products` |
| `DagFuser` (`dag.rs`) | any graph of element-wise ops that becomes fewer ops | `tt_chain`, `tt_chain_ops` |

`burn_tt::fused_counts()` reports how often each ran fused; a match that fell back is not counted.
`BURN_FUSION_LOG=full` prints the blocks burn-fusion made. `TT_CHAIN_FUSION=0` drops the `DagFuser`,
`TT_CHAIN_REACH=0` limits it to operands of one shape.

### Rules every fuser keeps

- **Same bits as the ops it replaces** under the reference contract. A chain link runs its kind's own program and
  hands over raw words, so a chain equals its ops one by one.
- **Every intermediate must die inside the match** (last read, or dropped). Only the result is registered, so an
  intermediate read later would have no handle. A result that must survive goes in `Pattern::keep`.
- **Scalars are unknown while matching.** They arrive as ids and are bound at execution, because a plan is cached and
  reused with other values. A match records what each must be (`Expect::Exact`) or that it reads it (`Expect::Bind`),
  and checks before running.
- **Decide before running, then run whole or not at all.** If a scalar, dtype, storage format or shape does not fit,
  the original operations run (`run_unfused`, `chain_runs`). There is no private fallback arithmetic. Packed (BF16,
  BFP) operands usually take the unfused route.
- **Read a handle with the status the match saw**, not its last status in the stream (`fusion::global`). Taking the
  latter consumes a handle that is still needed.
- **Do not hold a block open.** A fuser that stays open changes which blocks the other fusers see. That is why a chain
  may pass over at most one leading op (`MAX_LEAD`), and only one that another fuser already holds open.

### Bounding one first

`burn_tt::probe_free(&["float_add", ...])`, or `TT_PROBE_FREE_OPS` in the model benches that read it, leaves out every
element-wise op charged to the labels you name, labels as the profile prints them. The step then runs as if those ops
had been fused away for nothing: an upper bound on what any fusion of them saves. Values are wrong by design, so it is
for timing only. Gate: `step284_probe_free`.

### Adding one

1. Dump the stream with `BURN_FUSION_LOG=full`: match what arrives, not what the model source says.
2. If the ops are element-wise, the `DagFuser` probably takes them already. To add a kind, make it `linkable`
   (`crates/tt-kernels/src/sfpu/chain.rs`): one F32 pass that writes only `OUT_ROW` and the spill rows.
3. For a linear pattern, add a `Pattern` and `ChainKind` in `chain/patterns.rs`, its execution in `execute_chain`, any
   precondition in `chain_runs` (both in `execute.rs`), and the fuser in `fusers()`.
4. Add a gate that compares `Tt` with the unfused ops and an independent oracle, asserts the counter moved, and has
   a near miss that must not fuse. Then follow [adding an op](adding-an-op.md).

Fused ops belong in fusers, matching structure that any model may have, not in one model's code. Keep the individual
ops fast too, since anything can break a match.

### When a fuser cannot do it: custom ops

Some shapes cannot be recovered from the stream: a `Reshape` starts a block of its own, and an op no fuser takes can
split one. For these burn-tt has explicit ops, called by the model: `rms_norm_as`, `silu_mul_as`, `matmul_as`,
`matmul_stored`, `rope_as`, `sum_norm_add`, `grouped_filter`, the attention ops, the grouped and routed products, `moe_grouped_fused`, `hyper_read_mix`,
`hyper_write_norm` and others (`crates/burn-tt/src/lib.rs` re-exports them).

Each has a form for `Tt`, registered in the stream by `fusion::custom::register`. **A model runs on `Tt` only if every
op it calls has one.** The `_as` forms round the result once, as the op packs it, which is how a BF16 activation is
made without a cast.

**Write broadcasts as operands.** `x * w` with `w` of `[rows, 1]` or `[1, cols]` is broadcast by the kernel;
`x * w.expand(shape)` copies `w` on the card first, and no fuser removes that when a reshape or `cat` lies between.

## Fused kernels

- **SFPU programs** (`tt_kernels::sfpu`) hold their operands in fixed `Dst` rows: `A_ROW` 0, `B_ROW` 64, `OUT_ROW`
  128, `C_ROW` 192, `SPILL_ROW` 256, and the rows chains hold results in (`chain::HOLDS`, 320 to 511). The unpacker
  writes the operands and the packer reads only `OUT_ROW`.
- **Chains** (`sfpu::chain`) are SFPU kinds made at run time: `plan` cuts a graph wherever a run would need more than
  three operands, a result is read outside, or the program outgrows its slot. `SUM_ROWS` sums a tile's rows as a link.
- **Multi-step ops** (`softmax`, `sfpu::norm`, `attention*`, `delta_*`, `moe_fused`, `hyper_fused`, `sandwich`) keep
  intermediates in L1 between kernels of one job, declared through `l1::Requirements`.
- **Between ops**, keeping a result in L1 is not fusion: see [L1 residency](l1-residency.md).

## The fused `.ttinsn` push

The math role (T1) normally loads each Tensix word of its program from L1 and stores it to the coprocessor: about 3.3
cycles a word. `.ttinsn` is one RISC-V instruction that pushes a word held in the instruction itself: about 1.2. So
the host turns long math programs into RISC-V code of such instructions, with the program's loops as real loops, and
places it in the program cache. T1 calls it. The coprocessor receives the same words in the same order.

It is on by default (`TT_TTINSN=0` or `Session::set_ttinsn(false)` turns it off), for programs that push at least
`session::FUSE_MIN_WORDS` (256) words. A program with no fused form is pushed as before. It helps only kernels limited
by their push rate; the profile's push table shows those as few cycles a word (matmuls wait for the Matrix Unit).

### Safety rules

The firmware's build-time instruction gate cannot see code written at run time. These rules replace it:

- **`Code::fused` (`crates/tt-kernels/src/code.rs`) is the only maker.** It emits the code, checks it with
  `tt_isa::ttinsn::validate`, and runs it on the host (`execute`) against the program's own expansion, word for word.
- **Nothing else writes code to the program cache.** The one exception copies those same validated words back from
  GDDR when a replay restores programs.
- **T1 invalidates its instruction cache once a run, before the first call** (`tt_firmware::fused`, ~330 cycles). The
  program cache reuses addresses, and the core's cache is not coherent with L1: without this it runs the previous
  program.
- **`FUSED` in the length word is for T1 only.** T0 and T2 refuse it; never set it for them.
- **The accepted form is closed:** table instructions rotated left two bits (never ending in `0b11`, the compressed
  space these cores lack), counted loops on `t0` and `t1` at most two deep, and one return at the end. Change it only
  together with `validate`'s mutation tests in `crates/tt-isa/src/ttinsn.rs`.
- **Instruction gathering stays off.** Every Tensix image disables it at start and reports a panic code if it stayed
  on: the hardware can corrupt a `REPLAY` record window when it gathers the pushes. It gives no speed here.

The `ttinsn-experiment` cargo feature builds a separate probe image, `ttinsn_t1`, in which the core writes such code
itself. It is never in a shippable build; its gate is `probe_ttinsn_push`. The measurements behind all this are in the
[operating notes](../learnings/silicon-operating-notes.md#pushing-instructions-and-ttinsn).

## Gates

| Gate (`crates/tt-tests/tests/`) | Covers |
|---|---|
| `step194_fused_sigmoid_silu`, `step195_fused_rms_norm`, `step282_l2_clip`, `step321_softmax_short`, `step323_pick_normalize` | the chain patterns |
| `step285_element_wise_chains`, `step308_moe_glue_chain` | graphs of element-wise ops |
| `step193_fusion_decode_trace` | a traced decode step on `Tt` equals `TtBackend`'s |
| `step12_mnist` | `add` then `relu` in training |
| `step231_ttinsn_push` | fused against pushed bits, a mutated control, a reused address |

Unit tests beside the code cover near misses, `emit` / `validate` / `execute`, and the rows links may touch.
