# Instruction and hardware-feature coverage

Which Tensix instructions, baby RISC-V features and tile hardware this stack drives, through which API, checked by which
gate, and what it leaves out and why. Read it before adding an encoding or asking "can the tile do X?".

- Behaviour measured on the cards: [silicon-operating-notes.md](silicon-operating-notes.md).
- What the simulator refuses or gets wrong ("row N" below): [ttsim-divergence.md](ttsim-divergence.md).
- Which Burn method runs as which op: [burn-op-coverage.md](../guide/burn-op-coverage.md),
  [burn-op-notes.md](../guide/burn-op-notes.md).

Gates are `crates/tt-tests/tests/step<N>_*.rs`. "Silicon only" means that ttsim refuses the form, so the gate proves
nothing under plain `cargo test`.

## Where an encoding comes from

`tt_isa::isa::generated` is produced by `cargo xtask gen-isa` from the specification's `Bits32.py`. Each encoding
carries a `Provenance`, and a test in `crates/tt-isa/src/isa/mod.rs` pins how many there are of each:

| Provenance | Meaning |
|---|---|
| `Blackhole`, `SharedWithWormhole` | Documented for this chip, alone or alike with Wormhole. The only two that count as documented |
| `SupersededOnBlackhole` | Wormhole's form of an instruction Blackhole draws differently; kept under `defs::wormhole` |
| `Measured` | Only Wormhole's form is drawn, and it is wrong here. The layout is in `xtask/src/gen_isa/Bits32_BH.py` with its evidence: two forms of `UNPACR_NOP`, whose page gives Blackhole's bits in words |
| `WormholeOnly` | **`UNVERIFIED`**: a hypothesis. Never send one to silicon before ttsim and an isolated gate |

Nineteen of the documented layouts were measured here before the specification drew them. `gen-isa` holds each drawing
to its measurement (`CORROBORATED` in `xtask/src/gen_isa/measured.rs`) and the generated table names the gates. Three
parts of those drawings are documented and unmeasured: the third bit of the pooling instructions' `AddrMod` (bit 17), and
`ZEROACC`'s `Revert` (bit 17) and third `Mode` bit (21). The `ZEROACC` encoder does not offer `Revert`.

One page of the specification's `TensixTile/` describes Wormhole, Blackhole and Quasar together:

- It speaks for Blackhole except where it says otherwise, in a sentence, a heading or a `TTArchitecture` condition.
- A layout, a sentence or a branch it gives for Wormhole alone is a hypothesis until measured. One for Quasar alone does
  not apply: that chip reuses opcodes, so its encodings are left out of the table.
- What is still under `BlackholeA0/` or `WormholeB0/` is about that chip, unless it says that it is shared.

Read `Glossary.md` first: `UndefinedBehavior` there includes physical damage, and there is no illegal-instruction trap.
In `cfg_defines.h`, sections headed `// Registers for THREAD` index `ThreadConfig` (written by `SETC16`); every other
section indexes `Config` (written by `WRCFG`).

## Vector Unit (SFPU)

Every SFPU instruction is supported. Kernels are built with `tt_kernels::sfpu::Program`, whose methods hide the
encodings and place the required waits; `sfpu::interp::Vector` interprets any program and is the oracle (step26).

| Group | Instructions | `Program` methods |
|---|---|---|
| Load, store, immediates | `SFPLOAD`, `SFPSTORE`, `SFPLOADI`, `SFPCONFIG`, `SFPMOV` | `load`, `store`, `loadi`, `loadi_bits`, `constant`, `mov` |
| Float arithmetic | `SFPMAD`, `SFPADD`, `SFPMUL`, `SFPADDI`, `SFPMULI`, `SFPARECIP`, `SFPLUT`, `SFPLUTFP32` | `mad`, `add`, `sub`, `mul`, `nmad`, `addi`, `muli`, `approx_recip`, `recip`, `lut`, `lut_fp32` |
| Integer and bits | `SFPIADD`, `SFPMUL24`, `SFPAND`, `SFPOR`, `SFPXOR`, `SFPNOT`, `SFPSHFT`, `SFPLZ` | `iadd`, `isub_from`, `iadd_imm`, `mul24`, `and`, `or`, `xor`, `not`, `shl`, `shr_by`, `shl_by`, `leading_zeros` |
| Fields and sign | `SFPEXEXP`, `SFPEXMAN`, `SFPSETEXP`, `SFPSETMAN`, `SFPDIVP2`, `SFPABS`, `SFPSETSGN` | `exponent`, `mantissa`, `set_exponent`, `scale_by_pow2`, `abs`, `neg`, `set_sign`, `copy_sign` |
| Condition codes | `SFPSETCC`, `SFPENCC`, `SFPPUSHC`, `SFPPOPC`, `SFPCOMPC`, `SFPGT`, `SFPLE` | `if_`, `if_else` |
| Lane movement | `SFPSHFT2`, `SFPTRANSP`, `SFPSWAP` | `rotate_row`, `broadcast_col`, `transpose4`, `min_max` |
| Conversion and rounding | `SFPCAST`, `SFPSTOCHRND` | `sm32_to_float`, `hardware_round` (step72, step81) |
| Macro issue | `SFPLOADMACRO`, `SFPNOP` | `tt_isa::sfpu::load_macro`; schedule model `sfpu::macro_sched` (step110, silicon only). No shipped kernel uses it |

## Matrix Unit

`tt_isa::matrix::Banks<A, B>` tracks each `Src` bank as `Empty`, `Filling` or `Loaded` in its type, so a program that
reads a bank the unpacker still owns, or hands one over twice, does not compile.

| Instructions | API | Gate |
|---|---|---|
| `MVMUL` | `Banks::mvmul*`; `tt_kernels::matmul` | step9, step10, step18 |
| `ELWADD`, `ELWSUB`, `ELWMUL` | `ElementwiseMode::Matrix` (opt-in) | step90 |
| `GAPOOL` | `Banks::gapool`; BF16 average pooling (`tt_kernels::fpu`) | step75, step78 |
| `GMPOOL` | `Banks::gmpool`, diagnostic: its packed ArgMax returns no index bits, so max pooling runs on the SFPU | step75 |
| `MOVA2D`, `MOVB2D`, `MOVD2A`, `MOVD2B`, `MOVB2A` | `Banks::mov*`; `Session::matrix_eltwise_chain` | step73, step97 |
| `TRNSPSRCB`, `SHIFTXB` | `Banks::transpose_b`, `Banks::shiftxb` | step87, step103 |
| `ZEROSRC`, `UNPACR_NOP_ZEROSRC`, `CLEARDVALID` | `Banks::zerosrc_*`, `unpacr_nop_zerosrc_*`, `cleardvalid_*`. Only a clear to zero, and only `Reset = 0`, `KeepReadingSameSrc = 0` | step103 |
| `CLREXPHIST` | `matrix::clear_exponent_history` | step93 |
| `MOVDBGA2D` | `matrix::debug`, diagnostic | step111, silicon only |
| `ZEROACC`, `SETRWC`, `INCRWC` | used throughout `tt_kernels::datapath` | step8, step9 |

A one-row `Src` to `Dst` move must name an **even** `AddrMod` entry: with instruction bit 14 set, the move writes a
four-row aligned block (`probe_addr_mod_sweep`).

## Unpackers and packer

| Instructions or mode | API | Gate |
|---|---|---|
| `UNPACR_Regular` into `SrcA`, `SrcB` or `Dst` | `Banks::unpack_*`; `unpack_to_dst` needs `SrcA` `Empty`, because it overwrites that bank | step8, step114 |
| `UNPACR_NOP_SETDVALID` | `Banks::handover_a`, `handover_b`: the measured mode `0x1e9`, from `Filling` only | step104, silicon only |
| `PACR` | `tt_kernels::datapath` | step8, step74, step92 |
| `SETADC`, `SETADCXX`, `SETADCXY`, `SETADCZW` | `tt_kernels::datapath` | step8 |
| `INCADCXY`, `ADDRCRXY` | `tt_isa::adc`; `Session::copy_rect_adc` | step98 |
| `INCADCZW`, `ADDRCRZW` | `tt_isa::adc`; `Session::copy_planes_adc` | step99 |
| Packer ReLU and edge masking | `tt_isa::packer` | step112 |
| Unpacker tileize and transpose | `tt_isa::unpacker` | step113, step367 |

There is no unpacker broadcast mode. `Src` broadcasts are `matrix::SrcBroadcast`.

Never emit Wormhole's `UNPACR_NOP` mode 7 (`0x43000007`). On Blackhole it is a stream pop, and it reboots the host.

## Frontend and synchronization

| Instructions | API | Gate |
|---|---|---|
| `REPLAY` | `tt_isa::frontend::{record, replay}`, 32 entries a thread | step26 |
| `MOP`, `MOP_CFG` | `frontend::mop::MopConfig`, `mop::expand` (model), loop planner `tt_kernels::loops` | step36, step37 |
| `SEMINIT`, `SEMPOST`, `SEMGET`, `SEMWAIT` | `tt_isa::sync`: `post`, `take`, `wait_nonzero`, `post_after` | step10 (three concurrent roles) |
| `STALLWAIT` | `backend::wait_for_*` with an explicit `Before`; `sync::post_after` | step121 |
| `ATGETM`, `ATRELM` | `sync::mutex::Mutex`, indices 0, 2, 3 and 4 only | step105 |

`tt_isa::hazard` states which unit runs each instruction and which wait covers it, and checks a program against that.
step121 runs it over every program builder and requires no missing wait.

## Configuration and Scalar Unit

| Instructions | API | Gate |
|---|---|---|
| `WRCFG`, `SETC16`, `RDCFG`, `CFGSHIFTMASK` | `tt_isa::backend` | step100 |
| `SETDMAREG`, `ADDDMAREG` | `backend::set_gpr`; matmul address stepping | step38 |
| `SUBDMAREG`, `MULDMAREG`, `CMPDMAREG`, `SHIFTDMAREG`, `BITWOPDMAREG` | `tt_isa::scalar` | step100 |
| `LOADIND`, `STOREIND` to L1, `DMANOP` | `scalar::{load_indirect, store_indirect_l1, dma_nop}` | step101 |
| `XMOV` (the Mover) | the `Session` copy and zero operations | step101, step102 |
| `ATCAS`, `ATSWAP`, `ATINCGET`, `ATINCGETPTR` | `scalar::atomic` | step106, silicon only |
| `LOADREG`, `STOREREG`, `STOREIND` to MMIO | `scalar::mmio`: only the PIC scratch words `SW_INT_PC[28..31]` can be named | step107, silicon only |

- **Widths.** `STOREIND`'s size codes on Blackhole are 0 = 16 bytes, 1 = 2, 2 = 4, 3 = 1. `LOADIND`'s are 0 = 16, 1 = 4,
  2 = 2, 3 = 1. `TransferWidth` maps both.
- **Completion.** Wait on C0 for the Scalar Unit, C9 for the Mover and C12 for configuration writes. The Wormhole `XMOV`
  page's advice to wait for the Mover on C12 is wrong here.
- **Parked atomics.** A thread waiting in `ATCAS` or `ATINCGETPTR` holds the shared Scalar Unit, so no other Tensix
  thread can issue even a `SETDMAREG`. Only the host or a RISC-V store can free it: never use them between Tensix threads.
- **`WRCFG`** refuses `STATE_RESET_EN` (any write there clears the whole `Config`) and an unaligned 128-bit write (the
  hardware rounds the address down silently).

## Not supported, and the alternative

Reopen one only with a concrete consumer and an independent Blackhole gate.

| Instruction or feature | Why | Use instead |
|---|---|---|
| `DOTPV` | The specification itself prefers `MVMUL` | `MVMUL` |
| `SHIFTXA` | Documented as unsupported: its input row depends on the preceding instruction | Repacking, or SFPU lane movement |
| `GATESRCRST` | Runs safely, with no observable effect to test (step111) | A normal `SrcB` load |
| `SETDVALID` | Its implied-format handover is unsupported on Blackhole | `UNPACR` with `FlipSrc`, or `Banks::handover_*` |
| `REG2FLOP_ADC` | Documented as unsupported | `SETADC*` |
| `UNPACR_NOP_SETREG`, `PACR_SETREG` | They use TDMA-RISC state that has no Blackhole page; ttsim refuses them (step108) | `WRCFG`, `SETC16`, `PACR` with `Last` |
| `STREAMWAIT`, `STREAMWRCFG` | No Blackhole overlay register map is pinned, and a wrong overlay write reboots the host | L1 credits, `SEMWAIT`, `LOADREG` + `WRCFG` |
| `RMWCIB0..3` | ttsim has no handler | `WRCFG`, `CFGSHIFTMASK` |
| `FLUSHDMA` | Holds the shared Scalar Unit while it waits | `STALLWAIT` on C0 to C3 |
| Single-register `ATSWAP` | Its lane placement follows no consistent rule | The four-register group form |
| L1 tag-search accelerator | An armed trigger load hangs the baby core, and the block stays armed across resets until a board reset. `tt_isa::tag_search` is for the host and ttsim; step120's silicon tests are ignored and must not be run | A software search |
| NoC completion interrupts | Not needed | Polling (step117) |
| L2CPU tiles (x280) | Their harts leave reset once per power cycle | [Proposal](../proposals/x280-on-card-dispatch.md) |
| The chip's PCIe DMA engines | No register documentation | Movers reading and writing pinned host memory (step57) |
| A debugger stub | No Blackhole bit layouts for the debug interface | Mailbox status words and `pc` snapshots |

## NoC and other tile hardware

| Feature | API | Gate |
|---|---|---|
| Multicast writes | `tt_isa::noc::multicast`; `op::WRITE_L1_MCAST` on NC | step115, step274 |
| Atomics (21 forms) | `tt_isa::noc::atomic`; barriers and credits use the increment | step33, step116, step242 |
| Completion by polling | NIU counters. The return-to-zero source bit stays set until cleared, and a multicast sets it at its *first* acknowledgement, so it does not signal a multicast's completion | step117 |
| Request initiators that keep their registers | The read-loop probe (`noc::issue_read`); not the mover, where it saved 3-4% an entry | step118 |
| Debug timestamper | `tt_device::trace`, `tt_kernels::profile`; the profile mode | step23, silicon only |
| Performance counters | `tt_isa::perf` | step403, step405, `probe_counters` |
| Hardware PRNG | `tt_kernels::prng`: seeded by a RISC-V store, a fence and a settling delay. A `WRCFG` to the seed register does not restart the stream | step91, step140 to step142 |

## Baby RISC-V cores

Implemented: RV32IM, Zicsr, Zaamo (local L1 only), Zba, Zbb, a partial F and Zfh, `.ttinsn`, and `mret` on B and NC; T2
also has part of RVV. Missing: compressed instructions, `lr`/`sc`, `fdiv`, `fsqrt`, `fence.i` and `pause`. `misa` is
wrong and `mhartid` reads 0 on every core. The build refuses an image that contains an unimplemented instruction
([tt-firmware-images](../../crates/tt-firmware-images/README.md)).

**Tier 1: cores.** The numbers are cited elsewhere.

| # | Hazard | Handling |
|--:|---|---|
| 1 | Interrupt handlers cannot write CSRs | No interrupts are used |
| 2 | After a Manual TTSync load starts, another load from the PCBuf or mailbox ranges must wait for it; otherwise wrong results or a hang | The load and its consumer are one `asm!` block |
| 3 | Auto TTSync does not order a Tensix push before a later load of config, GPRs or TDMA state | A `fence` |
| 4 | `pmacfg` ranges always select the whole address space | Not used |
| 5 | `intp_restore_pc` is a copy: writing it does not redirect `mret` | Not used |
| 6 | Two unretired writers of one register can starve operand forwarding and hang forever | Neither encoded nor probed |
| 7 | The L0 data cache is not coherent with the NoC, the unpackers, the packer or other cores | Every L1 poll fences |
| 8 | A store and a later load of different bytes are unordered | A `fence` where order matters; not checked |
| 9 | A T core that stores to `INSTRN1_BUF` or `INSTRN2_BUF` hangs | `tt_isa::tensix::PushesTo<Th>` has no such impl |
| 10 | Heavy `WRCFG` traffic from one thread starves the others' configuration access | Not checked |

**Tier 2: Tensix units.**

| Hazard | Handling |
|---|---|
| `SFPMAD`'s automatic stall misses some cases | `Program` inserts the wait |
| `SFPLUTFP32`'s three-entry FP16 mode writes `LReg[LReg[7] & 15]`, not `VD` | `Program::lut_fp32` sets `LReg[7]` |
| Complex `SFPPOPC` modes fail on a full condition stack | `Program` never emits them |
| `SFPSTOCHRND` is biased away from zero, and its toward-zero mode sometimes rounds away | The models reproduce it: match them, do not correct them |
| `SFPCAST`'s `IntAbs` encoding computes an absolute value | `Program::abs` uses `SFPABS` |
| `CLEARDVALID` with `Reset` drops banks (tt-metal#22383) | The API has no such form |

Also:

- Soft-reset registers have no atomic bit operations, so two processes must not reset one tile's cores at once.
- `DISABLE_RISC_BP_Disable_bmp_clear_*` must stay false.
- `pc` snapshots are speculative: they suit sampling, not fault addresses.
- B's entry point is hardwired to L1 address 0.
- NC cannot invalidate its own instruction cache.

## Item ids

Comments and documents cite these ids. Those from other documents (`R1` of operand-reuse, `S5` of decode-small-ops, `F3`
of the dataflow compiler) name their document beside them.

| Id | What it names | Where |
|---|---|---|
| X1, X2 | `REPLAY`; `MOP` and its configuration | `tt_isa::frontend`, `tt_kernels::loops` |
| X3 | Device-side profile from the timestamper | `tt_kernels::profile` |
| X4a, X4b, X4c | The mover's list queue; barriers by NoC atomics; batching | `tt_isa::dm`, `tt_kernels::session` (step33, step34) |
| X4d, X4e | Traces; optimizing a captured graph | `tt_kernels::trace`, `tt_kernels::graph` (step39) |
| X5 | Recovery of a wedged tile (`RunError::Wedged` if it fails: reset the board) | `session::unwedge_tile` (step41) |
| X6 | Reads through an initiator that keeps its registers | `noc::issue_read`, the read-loop probe's (step118) |
| X7 | Host transfers by DMA; fences for posted host writes | `Session` (step57), `Device::write_fenced` (step119) |
| X8 | Block repeats in the role runner | `mailbox::loops`, `tt_kernels::code` |
| P1, P2 | Rank-N tensors and batched products; blocking a matmul over `K` | step35, step60; step68 |
| P9 | The hazard table and its checker | `tt_isa::hazard` (step121) |
| F0 | Padding declared by every op | `tensor::{Pad, OpPadding}` (step24) |
| F1 | Whole-tile round trip through `Dst` | step25 |
| F2, F3, F5 | SFPU program builder; SFPU tile kernel; interpreter as oracle | `tt_kernels::sfpu` (step26) |
| F4, F6 | New kinds without new firmware; the generated Burn coverage table | `record::{READ_RUN, WRITE_RUN}`; `cargo xtask burn-coverage` |
| S1, S2 | Element-wise arithmetic; compare, select, sign | `sfpu::ops` (step19, step27, step43) |
| S3, S4 | Reciprocal and division; transcendentals | `sfpu::ops` (step28, step44 to step46) |
| S5, S6 | Integer arithmetic, checked division, exact remainder; casts and rounding | step71, step82, step133; step72, step81 |
| S7 | Random numbers on the device; refused inside a trace | `tt_kernels::prng` (step140 to step142) |
| S8, S9 | Lane movement; `SFPLOADMACRO` | step26; step110 |
| S10 | `MathMode::{Precise, Approx}` (`TT_MATH=approx`) | `sfpu::approx` (step145, step146) |
| M1, M2 | Matrix Unit element-wise; pooling | step90; step75, step78 |
| M3 | Transpose. No Tensix route keeps every payload (`SrcA` normalizes -0, subnormals and low bits); the B mover's `READ_TRANSPOSED` does | step73, step87, step113 |
| M4 | `SHIFTXB` | step103 |
| R1, R2 | Reductions, scans, arg-extrema and sort (`sfpu::sort`, an axis of at most 1,024); softmax and losses | step31, step63, step67, step130 to step136; step32 |
| R3, R4 | Norms; attention, and traces across a mesh | step70; step83, step147 |
| D1, D2 | BF16 and FP16 storage; BFP8, BFP4, BFP2 storage | step74, step143; step92 to step96 |
| D3 | Integer and boolean storage: 32-bit datums, a boolean as 0 or 1 | `tensor::Elem` (step42) |
| D4, D5, D6 | Indexing on the B mover; tilize on the card (`Session::set_tilize`, off by default); convolution | step61, step62, step127; step58; step85 |
| 10.2a | The SFPU instructions behind S2 to S4 | step26 |
| 10.2c, 10.2d, 10.2e, 10.2f | S2; algebraic functions; the exponential family; trigonometry | step43; step44; step45; step46 |
| 9.7c | The resident program cache | `tt_kernels::program_cache` (step22) |
| 9.14, 9.15, 9.17 | Cost of a mover request; moves overlapping kernels (step54); host time per op | [performance-log.md](performance-log.md) |

"Phase N" in a comment names a stage of the bring-up: 1 host access, 2 RISC-V firmware, 3 SFPU instructions, 4 tile
layout, 5 element-wise, 6 matmul, 7 Burn, 8 Ethernet and meshes, 9 tensors in GDDR and streaming, 10 this inventory.

## Known gaps

- FP16 packing of special values has a model, but no gate against silicon constants (`measured::SILICON` in step143).
- `BFP8a`, `BFP4a`, `BFP2a`, FP8 and 8- and 16-bit integer storage do not exist
  ([storage-formats.md](../guide/storage-formats.md#formats-the-card-has-and-nothing-stores)).
- ttsim is not known to model the Tier 1 hazards.
