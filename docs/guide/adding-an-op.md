# Adding a kernel or an operation

What a new kernel or Burn operation must have before it is done, and how to get there. If the work starts from a
failing conformance test, read [burn-conformance.md](burn-conformance.md) first; it leads here. The contracts and
limits of the operations that exist are in [burn-op-notes.md](burn-op-notes.md).

Before a new kernel, look for a cheaper way, in this order: compose operations that exist; widen a guard that is too
narrow; reuse a sibling's path. `interpolate`, `deform_conv2d`, 3-D convolution and `scatter_nd`'s reductions needed
no kernel.

## The contract

Every line holds, or the change says why it does not apply.

1. **Encodings are typed.** A new instruction gets a helper in `crates/tt-isa` with a unit test of its bits, and its
   hazards are in the type or refused by name, never in a comment (examples below). An `UNVERIFIED` or Wormhole-only
   layout is not evidence about Blackhole: run it on ttsim, then alone in an isolated silicon gate, before anything
   uses it.
2. **The oracle is not an epsilon.**
   - Where the arithmetic is documented the result is predicted *bit for bit*: `tt_isa::numerics` (`fma_bh` for
     anything shaped like `SFPMAD`, the ports in `numerics/sfpu.rs` and `numerics/stochastic.rs`, `mvmul_reference`
     for the Matrix Unit) and `tt_kernels::sfpu::interp`, which runs a whole SFPU program. The ports are checked
     against the specification's own C (`fma_oracle`, `sfpu_models_oracle`).
   - An approximation is held twice: bit for bit to its own program under the interpreter, and within a bound of the
     true function that is **derived** in a comment beside the gate (polynomial remainder, Newton's convergence, the
     range reduction's error). Never a guessed number.
   - Data movement is bit for bit, over values that expose a misread word: `i32::MIN`, `-1`, `-0.0`, NaNs with
     payloads, infinities, subnormals.
   - Say which numeric contract the operation runs under
     ([ADR 0006](../adr/0006-two-numeric-contracts-reference-and-performance.md),
     [ADR 0008](../adr/0008-the-performance-contract-is-held-to-the-base-model-not-to-bits.md)).
3. **A simulator gate** in `crates/tt-tests/tests/stepNNN_<what>.rs`, inside `fork_scope`, seen failing at least once
   for the reason you expect, with a negative control that must fail.
4. **A silicon gate**: the same test through `cargo xtask silicon --release --device 0 --filter stepNNN`. One card is
   enough; both only for multi-card work.
5. **Native Burn routing** with no host fallback, no unexpected transfer, and an entry in the smoke tier.
6. **Padding declared**: what the operation needs of each input's padding and what it leaves in its output's.
7. **Findings recorded**: a simulator refusal or disagreement in
   [ttsim-divergence.md](../learnings/ttsim-divergence.md), a measured hardware fact in
   [silicon-operating-notes.md](../learnings/silicon-operating-notes.md), a new instruction in
   [isa-coverage.md](../learnings/isa-coverage.md).

If ttsim refuses an instruction the operation needs, the simulator line is waived: the gate is
`#[cfg(feature = "silicon")]` and names its divergence row. Everything the simulator can still check, it checks.

## Where the pieces go

| Piece | Where |
|---|---|
| Encoding, register, numeric port | `crates/tt-isa/src/` |
| An element-wise SFPU operation | a number in `crates/tt-kernels/src/sfpu/ops/kind_sfpu.rs`, its element types and operands in `sfpu/ops.rs`, its program in the module of `sfpu/ops/` for its family (`exact.rs`, `trig.rs`, ...) and its arm in `sfpu/ops/dispatch.rs`; it then runs through the shared element-wise builder |
| Another kernel | a module of `crates/tt-kernels/src/`: the role programs, the jobs (B's reads, T0/T1/T2, NC's writes), and a `Session` method |
| L1 buffers and semaphores | declared through `tt_kernels::l1::Requirements`; fixed regions are `tt_isa::l1` |
| Padding rules | `impl OpPadding` beside the kernel; the trait and the common rules are in `crates/tt-kernels/src/tensor/padding.rs` |
| The engine call | the `Engine` trait in `crates/burn-tt/src/server/engine.rs`, implemented by `CardEngine` in `server/card/engine.rs` over a `DramBuffers` method in `server/buffers/`; the function that queues it in `server/client/` |
| The Burn method | a module of `crates/burn-tt/src/ops/`: `float.rs` and `float/`, `int.rs`, `bool.rs`, `module.rs`, `activation.rs`, or the operation's own |
| Routing | `OVERRIDDEN` in `xtask/src/gen_burn.rs`, then `cargo xtask gen-burn-ops` and `cargo xtask burn-coverage` |
| Status of a method that always refuses | a `[-]` reason in `xtask/src/burn_coverage.rs` |
| Smoke entry | `SMOKE` in `xtask/src/silicon/smoke.rs` |

An operation no Burn trait names is a function of `burn-tt` that takes `Tensor<B, D>` and returns `None` for what it
does not take, so that a model can compose instead (`burn_tt::rms_norm`, `top_k_ids`). On `Fusion<TtBackend>` it is a
custom operation or a fuser: [kernel-fusion.md](kernel-fusion.md).

An op's jobs run on different units and nothing orders them: the barrier comes after the op. Steps that read what an
earlier one wrote go in the same job, or in a second op. ttsim runs the units in turn and hides the mistake, so a debug
build refuses an op one unit of which reads GDDR that another writes; gate a new op on several units
(`TileChoice::Count`), not only on one.

The jobs the shared builders emit are pinned word for word in `crates/tt-kernels/golden/`. A deliberate change is
re-blessed with `TT_BLESS=1 cargo test -p tt-kernels golden`; look at the full dump under `target/tile_op_golden/`
first.

### Hazards belong in the API

Violating one of these is not an error you can catch: the card hangs, or the bits are wrong. The existing API makes
them unrepresentable or refuses them, and a new helper must do the same:

- `PushesTo<Th>` exists only for the core and thread pairs that may push instructions; others lock the core.
- `grid::is_tensix_geometry` says a tile could exist; `grid::Tensix::contains` that this chip has it, and only the ARC
  can give you a `Tensix`. Accessing a fused-off tile can hang the NoC and the host.
- `matrix::Banks` tracks who owns each `Src` bank; mixing up a flip reads the last run's data without a diagnostic.
- `backend::{block, cond}` pair a wait's condition with the block bit it needs; without it the wait stops nothing.
- A write to `STATE_RESET_EN` zeroes the configuration and is refused; so are misaligned 128-bit `WRCFG`s, which the
  hardware would silently round to another address.

Establish every piece of state the kernel uses. Silicon keeps configuration between programs and processes; the
simulator starts clean, so a missing write passes there.

### GDDR held by handles

A `DramTensor` holds its slots until its last handle is dropped, so an op may fail at any `?` and keep nothing
([ADR 0010](../adr/0010-a-tensor-holds-its-gddr-until-its-last-handle-drops.md)). Drop a temporary, or `Session::free`
it, once the ops that use it are queued: its slots wait for them and for any trace. Do not store a `DramTensor` in the
session on behalf of another tensor: a `WeakTensor` or `Slots` does not keep that one alive. An op over two cards undoes
both where one refuses (`TpEngine::each`, `crates/burn-tt/src/tp/run.rs`). Add an op of several allocations to `step480_failed_ops_keep_nothing`, which
refuses each of them in turn.

### Padding declared

A tensor whose shape is not a multiple of 32 has padding in its last tiles: `Pad::Zero` or `Pad::Undefined`. A
reduction or a matmul's `K` sums over whole tiles, so undefined padding becomes a wrong number with no error.
`OpPadding::requires` says what the operation needs of each input (`PadNeed`), and `produces` what its output holds,
derived from its algebra (`f(0) == 0`). Gate it by chaining a ragged result into a reduction or a matmul. Repairing
the padding of a view must not change what its parent claims.

### Burn routing

- `OVERRIDDEN` makes the generator dispatch the method to your function. The generated wrapper also widens BF16 and
  F16 operands and rounds the result once; add the method to `NATIVE_BF16` only if the kernel reads BF16 itself with
  the same bits.
- Refuse what you cannot do with `unsupported::fail(op, ...)`, giving shapes and dtypes. Never compute on the host.
- Prove it stayed on the card: `tensor_traffic()` before and after with exact numbers, `computed_on_device()` on the
  result (a cached host copy cannot fake it), and no output from `TT_TRACE_FALLBACK=1`.
- Capture it in a trace and replay with other inputs if a model will.

## The gate

The comment at the top of the file states the claim, the oracle and the negative control, and claims only what the
test asserts.

- **Shapes:** ragged against 32 and whole tiles; every rank the operation takes; an extent of 1; transposed, permuted
  and sliced views; the limit itself, and the next size refused *by the operation's name*.
- **A negative control:** the same comparison against a wrong answer must fail (another axis, a reversed order, a
  swapped operand). Check that it *can* fail on your data: `min` does not depend on order, and one pixel looks the
  same through every normalized filter.
- **Watch it fail.** Break the implementation, not only the input: a wrong constant, two operands swapped, a dropped
  wait. Confirm that the mutation is in the file you built, that the gate fails for the reason you expect, and restore
  it.
- Unit tests beside the code cover what needs no device: encodings, planners, limits.

Then run what the change touches ([tt-tests](../../crates/tt-tests/README.md), [xtask](../../xtask/README.md)): the
gate on ttsim and on card 0, `cargo xtask conformance --release --filter <module>`, the generators' `--check`, and for
arithmetic, routing or execution order `cargo xtask silicon --release --device 0 --filter step12_mnist`. Measure on
release silicon with output validation ([performance-scoreboard.md](../learnings/performance-scoreboard.md)).

## Cross-check against SFPI (development only)

SFPI is Tenstorrent's GCC toolchain (`riscv-tt-elf-g++`, `github.com/tenstorrent/sfpi`): it compiles C++ `vFloat`
kernels to SFPU instructions. Nothing here is built with it. It is an independent check of what we encode, a
development-only oracle like the C specification models.

- **It can tell you** whether a word we encode is the one Tenstorrent's compiler emits for Blackhole (opcode, field
  positions and widths), and how many instructions an equivalent kernel takes.
- **It cannot tell you** results, since it schedules and allocates registers its own way, nor how silicon behaves. An
  `UNVERIFIED` encoding is still promoted only by a measurement: `xtask/src/gen_isa/Bits32_BH.py` with its evidence
  in `measured.rs` and a gate.

```cpp
// k.cc: the stub stands in for tt-metal's ckernel headers, which SFPI's headers expect
#include <cstdint>
namespace ckernel { extern volatile std::uint32_t instrn_buffer[]; }
#include <sfpi.h>
using namespace sfpi;
void square_plus_one() {
    for (int i = 0; i < 8; i++) { vFloat x = dst_reg[0]; dst_reg[0] = x * x + 1.0f; dst_reg++; }
}
```

```sh
SFPI=/opt/tenstorrent/sfpi
$SFPI/compiler/bin/riscv-tt-elf-g++ -mcpu=tt-bh-tensix -O2 -std=c++17 -fno-exceptions -fno-rtti \
    -I$SFPI/include -c -o k.o k.cc
$SFPI/compiler/bin/riscv-tt-elf-objdump -d k.o
```

Tensix instructions appear in `.ttinsn` form, rotated left by two bits. Rotate right by two before comparing with
`tt_isa::isa` (`ttinsn_word` in `crates/tt-isa/src/isa/mod.rs` is the inverse). For the kernel above, SFPI 7.83.0
gives:

| Compiler word | Rotated right 2 | Reads as |
|---|---|---|
| `sfpload L0,0,0,7` `0xc0038001` | `0x7000e000` | opcode `0x70`, `AddrMod` 7 in Blackhole's 3-bit field at bit 13 |
| `sfpmad L0,L0,L0,L10,0` `0x10002802` | `0x84000a00` | opcode `0x84`, `VA` 0, `VB` 0, `VC` 10, `VD` 0, `Mod1` 0 |
| `sfpstore L0,0,0,7` `0xc8038001` | `0x7200e000` | opcode `0x72`, fields as `SFPLOAD` |
| `ttincrwc 0,2,0,0` `0xe0020000` | `0x38008000` | opcode `0x38`, `DstInc` 2 at bit 14 |

- `-mcpu=tt-bh-tensix` is for compute, `tt-bh` for data movement.
- Use the headers of the SFPI you run: another release's headers may not compile.
- No gate uses SFPI. One that does must first pin its version and hash in `PINS.toml`, with a `cargo xtask fetch-*`
  task, because an oracle that can change without the pin noticing is not an oracle. No shipped crate may need it to
  build. Until then, quote `riscv-tt-elf-g++ --version` beside any result.
