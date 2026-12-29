# Simulator divergence log

Where ttsim (pinned at v1.10.9 in `PINS.toml`) and the hardware differ, where ttsim declines to model something, and
what was measured because no document says it. What the hardware itself does is in
[silicon-operating-notes.md](silicon-operating-notes.md).

**Row numbers are permanent.** Code and tests cite them. Never renumber or reuse one, and keep a refuted row as one
line. New rows start at 129; 80, 81, 91, 93-98 and 103 were never used, and two early rows share 35 and 36 (marked).

How to read a ttsim result:

- **A refusal ends the process** with `UnimplementedFunctionality`, `UnsupportedFunctionality`,
  `UntestedFunctionality`, `NonContractualBehavior` or `UndefinedBehavior` and the name of its handler. It is not
  evidence that silicon refuses. A missing symbol name in the library is not evidence of a missing model either; read
  the diagnostic.
- **A silent difference is the dangerous kind.** ttsim passes and silicon does not: rows 34, 45, 46, 47, 48, 51, 52,
  65, 73, 100, 104, 107, 108, 116, AA and T. Each rule has a home in the operating notes.
- **ttsim is synchronous.** It finishes a unit's work, a NoC request and a multicast's acknowledgements before the
  next thing looks (rows 34, 46, 72, 109). A missing wait, a race or a counter overflow cannot show there.
- **It is bit exact on the compute path** wherever it runs a program (row I), and has no notion of time (row 11).

When a gate hits a refusal: route around it if the program does not need it, or make the gate silicon-only, keep a
small `fork_scope` probe that asserts the refusal beside a surviving control, and add a row.

## Not modelled, or modelled differently

| # | What | ttsim | Silicon or specification, and what the code does |
|--:|---|---|---|
| 1 | `libttsim_tile_rd_bytes` / `wr_bytes` | refused on Blackhole | No back door into tile memory: everything goes through TLB windows. |
| 2 | `NOC_ENDPOINT_ID` (`+0x048`) | refused | No tile discovery by probing. The grid was measured (`tt_isa::noc::grid`). |
| 3 | `pc` snapshots (`0xFFB1_3138` on) | refused | `step3_heartbeat`'s check of where a core runs is silicon-only. |
| 4 | TLB `strided[32]` (`0x1FC0_09D8`) | not decoded | No non-rectangular multicast; `tt_ttsim::transport` refuses it by name. |
| 5 | TLB config word 2 outside `0xE7` | refused | A window targets NoC #0 only, without `linked` or static-VC bits. |
| 6 | PCI config space from `0x40` | refused | No capability list. `ConfigOffset` is a closed enum. |
| 7 | `SFPLOADMACRO` | refused: "explicitly out of scope" | Works on silicon. `step5_corpus::instructions_ttsim_declines_to_execute`; see 82. |
| 12 | RISC-V reads of `Dst` from a core other than T1 | refused (`tensix_dst_rd32: pipe=N`) | The corpus firmware runs on T1 there. |
| 13 | `RISC_DEST_ACCESS_CTRL_SEC1.fmt` outside {0, 2, 3}, or `unsigned_int` | refused | The reset value 0 (FP32) is what is used. |
| 14 | `pause` (`fence w, 0`) | refused | Not in Blackhole's ISA either. The image gate rejects it; `tt_firmware::spin` avoids `spin_loop()`. |
| 15 | `fence` orderings other than `iorw,iorw`, `rw,rw`, `rw,w`, `r,rw` | refused | The image gate (`tt-firmware-images/build.rs`) allows only those four. |
| 16 | `SOFT_RESET_0` bits outside `0x4_7800` | refused | The backend reset bits are silicon-only. |
| 17 | `SFPMUL` with `Mod1 > 1` | refused; `SFPMAD` accepts up to 3 | `tt_isa::sfpu` emits the `SFPMAD` spelling for any modified multiply. |
| 19 | RISC-V reads of `ThreadConfig` | refused | `cfg::active_bank` cannot run there; such firmware assumes bank 0. |
| 20 | `Config` bank 1 through the RISC-V aperture | refused (the decode hardcodes bank 0) | As 19. |
| 21 | `Config` registers not modelled one by one | refused (`tensix_cfg_wr32: reg=N`) | `DEST_REGW_BASE_Base` (6) is one: programs omit that write on the simulator, whose base is zero. |
| 24 | `fence.i` | refused | Blackhole has no Zifencei. The image gate rejects it. |
| 25 | NoC-visible local RAM, `0xFFB1_4000..0xFFB1_DFFF` | refused | Staging local RAM is silicon-only (`step6_local_ram`). |
| 26 | `RISCV_DEBUG_REG_DISABLE_RESET` (`0xFFB1_2224`) | refused both ways | As 25. |
| 28 | `Config`: only 49 of 223 registers | the rest refused | `probe_config_coverage` prints the map. |
| 29 | Words 2 and 3 of a `TileDescriptor` | refused (`reg=66`) | They are zero in every descriptor used, so ttsim skips them. Silicon must write all four words: reset values are not zero by right. |
| 30 | Retired: a "hidden output base" in unpacker 0 | - | It was our base pointing at the tile header (`datapath::tile_base_units`). All three agree. |
| 31 | `UnpackToDst` from 16-bit or block-float formats, tileize included | refused; only `(0,0)`, `(0,4)`, `(8,8)` run | BF16 works on silicon and reads through the FP32 view as the bits shifted left 16 (`step114`, `step367`). |
| 32 | `THCON_SEC0_REG1_Sub_l1_tile_header_size` | refused | The packer always skips one 16-byte unit, so `L1_Dest_addr` is set one unit low on both targets. |
| 33 | Non-zero `pack_per_xy_plane` or `pack_xys_per_tile`; zero `pack_reads_per_xy_plane` | refused, by value | Only `pack_reads_per_xy_plane` is used. |
| 34 | The packer's and unpacker's `STALLWAIT` | no effect: units are synchronous | The waits are needed on silicon. A simulator pass says nothing about them. |
| 35 (first table) | Retired: a 16-byte output base on the `Src` path | - | As 30: the tile header read as datums. |
| 36 (first table) | Most of unpacker 1's configuration | words 46, 47, 58, 60, 61, 122-143 (several), non-zero `Unpack_if_sel_cntx*`, `Unpack_Src_Reg_Set_Upd`, `SRCB_SET_Base` refused | A flat `SrcB` unpack does not need them; multi-row staging uses bank turnover. `probe_src::map_the_src_path_configuration_surface`. |
| 37 | One-row `MOVA2D`, `MOVD2A`, `MOVD2B`, `MOVB2A` | refused; only eight-row `MOVA2D` and four-row Dst-to-Src moves run | Silicon-only. A face-order reorder of a tileized `SrcA` by one-row `MOVA2D`s gave zeros from row 8 on: the one-row form reads `SrcA` rows 16 to 31 and 48 to 63 as zeros (`MOVA2D.md`, a hardware bug). |
| 38 | Retired: "`MOVB2D` with `Move4Rows` moves one row" | - | Our encoding. On Blackhole `Move4Rows` is bit 13 and bit 14 is `AddrMod`'s low bit (`probe_src::movb2d_move4_rows_is_bit_13_on_blackhole`). |
| 39 | FP16 into `SrcB` | the exponent is 32 too high and a mantissa bit is lost | A ttsim bug: silicon gives `SrcA`'s value. Unused. |
| 40 | `ZEROACC` with the Wormhole `UseDst32b` bit (21) | refused | Blackhole has `UseDst32b` at 18, `AddrMod` at 14 and a three-bit mode at 19-21 (`ZEROACC_BH`; `step9_matmul`). |
| 41 | `MVMUL` with `SrcA` at row 8 | refused; wants 16-row alignment | Legal by the page. Kernels keep `SrcA` 16-aligned. |
| 42 | `AddrMod` in the Matrix Unit's instructions | follows Blackhole | Bits 14-16 (entries 0-7) on Blackhole, one lower and one wider than the Wormhole diagrams. `GMPOOL` and `GAPOOL` start at 15. Gates in `step9_matmul` and `probe_src` (`xtask/src/gen_isa/measured.rs`, `CORROBORATED`). |
| 43 | `NCRISC_RESET_PC_OVERRIDE` | refused | NC cannot be parked or moved from `0x1_2000` there. T0-T2's overrides are modelled. |
| 45 | `UNPACR` takes its X counters | from the issuing thread | Silicon and the specification: from thread 0's ADCs. The harness unpacks on T0 on silicon and T1 on ttsim (row 12). |
| 46 | Units run concurrently | synchronous | A wait must block the consumer that follows it. `backend::wait_for_*` require a `Before`. |
| 47 | Thread state between programs | starts at zero | Silicon keeps `ThreadConfig`, RWCs, ADCs and `Dst`. The harness runs `datapath::thread_state_reset`. |
| 48 | The operating point | none | At idle clocks silicon misreads `Src`. `Device::open` sends `AICLK_GO_BUSY` ([power](silicon-operating-notes.md#power-and-clocks)). |
| 49 | `STATE_RESET_EN` | refused (`reg=4`) | `backend::reset_config` issues it on silicon only. |
| 50 | `DOTPV`, `SHIFTXB`, `MOVDBGA2D` | refused | All behave as documented; silicon-only gates (`step9_matmul`, `step111`). |
| 51 | One-row `ZEROACC` in a 32-bit `Dst` | clears the 32-bit row | Silicon clears the *physical* row, so nothing may read zero. Pass `Adj32(row)`, or clear eight-row halves with sixteen-row mode. |
| 52 | One-row `ZEROACC` with an odd `AddrMod` | clears one row | Silicon clears eight physical rows. |
| 54 | The timestamper's event stream | refused; the wall clock works | Tracing is silicon-only, and firmware traces only when its mailbox says so. |
| 55 | A push into a full instruction FIFO, or reading `INSTRN_BUF_STATUS` | fatal | Silicon stalls the core. The role runner drains every `mailbox::SIM_PUSH_WINDOW` (16) pushes on the simulator, never on silicon. |
| 56 | Ethernet queues in TT-link mode | 0 and 1 only | Silicon: all three. We use queue 2 (`eth::DATA_QUEUE`), so the simulator's gate is the looser. ttsim models neither a reset nor sequence numbers. |
| 57 | Most TX-queue registers and the TX header table | reads refused | Silicon answers. Firmware's header entry is left as it is (`probe_eth`). |
| 58 | The chip-info exchange | zeros | Silicon: boot results 247-254 name the cable partner. ttsim's link map is measured by sending (`step13_ethernet`). |
| 59 | `NOC_ID_LOGICAL` at Ethernet X 7 and 10 | raw coordinate | Silicon translates every enabled tile. |
| 60 | Topology | `bh_x2`: chip 0 X 2 - chip 1 X 12, chip 0 X 15 - chip 1 X 5. `bh_x4`: a ring, two links a pair | The two cabled cards: X 3 - X 3 and X 13 - X 13. `tt_tests::topology`. |
| 61 | A NoC read without `RESP_MARKED` | refused | The page says it is ignored. Every request sets it. |
| 62 | RX queue counters and `RX_SEQ_NUM` | refused | The E1 mover's landing wait runs on silicon only, and `Mesh::new`'s link proof names no sequence numbers on ttsim (`step396` forges lost directions). |
| 63 | GDDR at or above `0xFF00_0000` in a channel | refused | `dram::CHANNEL_BYTES` gives up the top 16 MiB on both targets. |
| 64 | A GDDR read congruent mod 32 but not mod 64 | refused | Agrees with the ISA documentation's rule for Blackhole (`NoC/Alignment.md`, C64); used everywhere (`dram::ALIGN`). |
| 65 | A thread blocked in `SEMWAIT` across the backend pulse | the pulse is refused (16) | It survives on silicon. `session::reset_thread_state` releases every semaphore first (`step17_resident`). |
| 66 | `SFPDIVP2` adding 128 or more | refused | Silicon wraps mod 256. `scale_by_pow2` takes 0-127. |
| 67 | `ADDDMAREG`'s immediate form | refused | Runs on silicon (`step38_gpr_add`). Kernels use the register form. |
| 68 | A large `MOP` expansion | overflows its FIFO, fatal | Silicon stalls. Such kernels are lowered without the `MOP` on ttsim (`allow_mop`). |
| 69 | Recovery of a tile whose Matrix Unit starved | reproduces the wedge, cannot finish the recovery | The session reports `RunError::Wedged` there; the rest is silicon's (`step41_unwedge`, row AH). |
| 70 | `SFPLUTFP32` other than the six-entry FP16 table | refused | Silicon runs every table as the page draws it. Unused. |
| 71 | Cycle-counter CSRs on E1 | refused | E1's only clock; tracing is silicon-only (`silicon_eth_clock`). |
| 72 | NoC requests in flight | each completes before the next issues | The 8-bit counter's wrap, its cap and a credit racing its data are silicon's to show (`step49`, `step242`). |
| 73 | One GDDR endpoint fed by both NoCs | completes | Silicon hangs. The API gives each endpoint one NoC ([ownership](silicon-operating-notes.md#ownership-of-gddr-endpoints)). |
| 74 | `ADDRCRXY` with an empty mask | refused | A no-op on silicon. Never emitted. |
| 75 | `ADDRCRZW` with an empty mask | refused | As 74. |
| 76 | Mutexes 2, 3, 4; `ATRELM` of an unheld mutex | refused | 0, 2, 3 and 4 work on silicon. `check_scope` rejects the misuse on the host (`step105`). |
| 77 | `ATCAS`, `ATSWAP`, `ATINCGET`, `ATINCGETPTR`, `LOADIND`, `STOREIND` | refused | Silicon-only (`step106`, `step101`). See 124. |
| 78 | `LOADREG`, `STOREREG`, `STOREIND` to MMIO; the PIC from the host | refused | Silicon-only (`step107`). |
| 79 | `PACR_SETREG`, `UNPACR_NOP_SETREG` | refused | Not adopted (`step108`). |
| 82 | A configured `SFPLOADMACRO` | accepts the configuration, refuses the macro | Gated on silicon (`step110`). |
| 83 | `MOVDBGA2D`, every form | refused | As 50 (`step111`). |
| 84 | `GATESRCRST` | accepted; no operand cache is modelled | No observable effect on silicon either. |
| 85 | Packer ReLU on NaNs | compares as integers by sign | Agrees with silicon (`step112`). |
| 86 | Partial edge-mask columns, -inf edge fill | refused | Pass on silicon (`step112`). |
| 87 | BF16 `UnpackToDst`; transpose with `UnpackToDst` | refused | BF16 works on silicon (31); the transpose is undefined there. |
| 88 | NoC atomics beyond the full-width increment | refused | All 21 forms pass on silicon (`step116`). |
| 89 | NoC multicast writes | run; need `PATH_RESERVE`, ordered corners, a rectangle inside the Tensix grid | Same on silicon, NoC #1 with swapped corners. Concurrency is silicon's alone (`step274`), and so is the hang of a sender's multicasts back to back ([operating notes](silicon-operating-notes.md#a-multicast-that-never-ends)); linked requests land on both (`step218`). |
| 90 | `NIU_TRANS_COUNT_RTZ_*` | refused | The bit is sticky on silicon (`step117`). |
| 92 | L1 tag search configuration, words 212-219 | refused | Hangs the core on silicon. Not adopted (`step120`). |
| 99 | PRNG lanes after a restart | lane `i` = `advance^(96-2i)(seed)` | Silicon: `advance^(98-2i)(seed)`. Draws are reproducible per target only (`step140`). |
| 100 | Restarting the PRNG | on any seed store, a `WRCFG` included, at once | Silicon: a RISC-V store, a fence and 512 NOPs; never a `WRCFG`. A read-modify-write of the seed is refused on ttsim (`reg=186`); use a full-width store (`step91`, `step141`). |
| 101 | FP16 pack and unpack | the raw packer equals silicon's; no rounding packer; FP16 through `SrcA` is not converted | Shipped casts are SFPU programs that avoid both (`step143`). |
| 102 | Approximate SFPU math | agrees | `SFPLE` cannot take `LReg` 12 or above first; `SFPARECIP` gives +0 for NaN and magnitudes from 2^126. Asserted when programs are built. |
| 104 | A GPR stepped by `ADDDMAREG`, read by the next `WRCFG` | reads the new value | Silicon can read the old one. `datapath::gpr_settled` between them. |
| 105 | `THCON_SEC1_REG1` (word 118), unpacker 1's throttle | refused | Probed on unpacker 0 only. |
| 106 | NIU counter 3 (`+0x20C`), and an Ethernet tile's `+0x210` | refused | Nothing reads them on ttsim; `Mover::niu` refuses there (`step290`). |
| 107 | `UnpackToDst` beside running `MVMUL`s; an unsettled GPR between two tiles | right | Wrong on silicon. The kernel keeps reloads apart and settles (`step246_dst_subblocks`). |
| 109 | A multicast's acknowledgements | counted before the issuer can look | The bounded wait and its cancel are gated on silicon only (`step218`). |
| 110 | A host read of `NOC_BRCST_EXCLUDE` (`+0x2C`) | refused; the ten registers below answer | `step173` compares those ten. |
| 111 | `PACR` `ReadIntfSel` other than 1, 3, 5, 7, 10, 15 | refused | Silicon runs all. An untilize is silicon-only (`step369`). |
| 112 | A non-zero output ADC `Z` on `PACR` | refused | As 111. |
| 113 | `PACR` `DstAccessMode` | needs swizzle and remap set; then `0b0011` reads rows `r` and `r + 16` | With both set, silicon's mode 0 addressing moves too (rows 8, 9 for 4, 5), as `Dst.md`'s `Adj32` says: `Dst` must be written under them as well. Do not use. |
| 114 | Not a divergence: a `PACR` mask is relative to `StartRow` | same as silicon | `PACR.md`'s `(StartRow & ~3) \| i` is wrong. Builders keep `StartRow` a multiple of four. |
| 115 | A refusal inside a launched pair | the role's thread stays parked and the next kernel reports `Wedged` | No backend pulse there (16). Silicon's recovery should clear it; `step413` computes again on silicon only. |
| 117 | **BF16 late narrowing**: a BF16 pack from 32-bit `Dst` (`PACR` mode `0x105`) | refused | Every BF16 *result* is silicon-only; BF16 storage, copies, widening through `SrcA` and products have simulator gates (`step74`, `step270`). |
| 118 | Signed BF16 through `SrcB` and `MOVB2D` | wrong datums (`c3808086` for `c3800000`), cause unknown | Right on silicon (`step73`). TF32 agrees on both. |
| 119 | `GMPOOL` with `ArgMax` | refused | Silicon returns the maxima but no index bits. Both targets need bit 19 set in `GMPOOL` and `GAPOOL` (`step75`). |
| 120 | `SFPSTOCHRND` stochastic, toward-zero and TF32 modes | refused | All six pass on silicon (`step81`). |
| 121 | Block-float pairs | an unpack from one format to another is refused as a mismatch; a BFP2 `MVMUL` operand is refused | Formats match in and out. BFP2 products are silicon-only (`step94`, `step239`-`241`); `step96` stores BFP4 on ttsim. |
| 122 | `ENABLE_ACC_STATS` | refused (`setc16_reg=45`) | The exponent histogram is silicon-only (`step93`). |
| 123 | Matrix register moves (step97): an unaligned `MOVD2A` row; `BLOCK_DEST_MOV`; `SFPENCC(0,0,2)`; the `Src` row a four-row move *writes* | refused; refused; refused; aligned down | On silicon the read row aligns down and the written `Src` row does not. Kernels use aligned rows (`step97_matrix_register_moves`). |
| 124 | `XMOV` and the mover's set-up; `STALLWAIT` on C9 | refused (`tensix_decode_xmov`, `reg=88`, `wait_res=0x200`) | Silicon-only (`step102`); code for both targets zeroes with a mover `FILL`. `STOREIND_L1` sizes 1 and 2 are 2 and 4 bytes on Blackhole, not the Wormhole page's order. |
| 125 | `ZEROSRC` of the unpacker's current bank | refused (`write_mode=0`) | Works on silicon. `UNPACR_NOP_ZEROSRC` in its measured layout works on both (`step103`). |
| 126 | The explicit `Src` handover (`0x4300_01e9`, `0x4380_01e9`) and a wait on C6 | refused | Silicon-only (`step104`). The refused Wormhole word `0x4300_0007` reboots a real host. |
| 127 | Scalar forms: `SUB`, `CMP`, `SHIFT` and `BITWOP` on GPRs; immediate `MULDMAREG`; `CFGSHIFTMASK` other than Add, preserve, width 32, rotation 0; debug reads of words 209-211 | refused | All agree with the page models on silicon (`step100_scalar_config`). |
| 128 | The five hardware counter banks, the L1 mux register, NIU counters 3, 5, 8, 50, 51 | refused; the wall clock and NIU counters 1, 2, 16-31 answer | Silicon-only (`probe_counters`). |
| 129 | `LaneConfig`'s `DISABLE_BACKDOOR_LOAD`; `SFPPUSHC` onto a full flag stack | refused; refused | Both work on silicon as the pages say. `datapath::empty_flag_stack` needs them, so `step472_vector_unit_reset` runs it on silicon only; `vector_unit_registers`, the rest of the reset, runs here too. |
| 130 | `Config` words 203 to 208, the instruction prefetchers' limits and enables | a write is refused (`tensix_cfg_wr32: reg=203`) | Writes and reads back as `InstructionCache.md` says (`1798271930`). Nothing of ours sets them but the thread reset, to 0. |

## Behaviour worth knowing

| # | What | Note |
|--:|---|---|
| 8 | GDDR tiles fault on Tensix NIU addresses | Probably faithful. Grid scans fork per coordinate. |
| 9 | BAR bases are compile-time constants | BAR writes are accepted and change nothing. `Simulator::probe_chips` checks them per chip. |
| 10 | Every contract violation calls `_Exit` | No unwinding, no destructors. Tests run in `fork_scope`; `tt-ttsim/tests/fatality.rs` pins five fatal cases. |
| 11 | Timing is not modelled | No performance number may come from ttsim. |
| 18 | The backend soft reset is not modelled | `release_tensix_backend` does nothing there; silicon needs it. |
| 22 | Multi-chip addresses | Chip `i`'s BARs are at `i * 0x10_0000_0000`, its bdf 0:`i`.0. Only `LibTtsim::paddr` knows. |
| 23 | One clock advances every chip | Tick through one device or the `Simulator`, or time runs double. |
| 27 | `SETDMAREG`, `WRCFG`, `SETC16` execute | Handlers are named after what they do (`tensix_setgpr`). |
| 35 (grid) | **ttsim models an unharvested chip: 140 Tensix tiles** | These cards have 120. An access to a missing tile hangs the NoC, and the chip reset that follows takes a passed-through host down. Read the grid from the ARC ([discovery](silicon-operating-notes.md#discovery-and-harvesting)). |
| 36 (telemetry) | `HARVESTING_STATE` (tag 4) reads zero on both cards | Use `ENABLED_TENSIX_COL` (tag 34). |
| 44 | Local RAM does not answer the NoC while its core is in reset | Silicon only: it hung the NoC and took the host down. `tt-device` refuses it. |
| 53 | The three threads interleave on ttsim | It catches a missing semaphore. On silicon the cores must be released together to show the same (`Device::load_and_start_together`). |
| 108 | GDDR starts zeroed | Silicon's holds old bytes, so copying undefined bytes passes here. A gate that needs stale bytes writes them itself. |
| 116 | Its clock does not move between host writes | A mover's start cannot race its old image here, and `session::reset_tile` returns at once. `step368` plants stale words instead. |
| AR | `cfg0` survives a core reset | The specification says it clears; silicon is untested. Images set the bits they need every time. |

## Measured, not quoted

Facts no Blackhole document states, or that disagree with one.

| # | Fact | Evidence |
|--:|---|---|
| A | Tensix tiles are at raw NoC #0 X 1-7 and 10-16, Y 2-11 | `probe_niu` (the simulator's full grid); sizes match the documents |
| B | Y 1 is Ethernet, X 0 and 9 are GDDR, X 8 is neither | as A |
| E | `CFGREG_RDDATA` is `0xFFB1_2078`, eight words after `CFGREG_RD_CNTL` (`0xFFB1_2058`): the host's only way to read `Config` | `probe_cfgreg` |
| F | `UNPACR` bit 0 (`last`) must be set, as the diagram fixes it | `probe_unpack::unpacr_without_its_fixed_last_bit_is_refused` |
| G | Format codes 0 = FP32, 4 = TF32, 8 = INT32 | `probe_unpack::survey_the_data_format_codes` |
| H | Format codes 1 = FP16, 5 = BF16 (6, 7, 15 = BFP8, BFP4, BFP2: `step92`) | `probe_src` |
| I | ttsim and both cards agree bit for bit through a whole training run | `step12_mnist`, pinned in `tests/golden/mnist_reduced.txt` |
| J | Endpoint `Ei` is at raw X `[1, 16, 2, 15, 3, 14, 4, 13, 5, 12, 6, 11, 7, 10]`; ARC tag 35 is the enabled mask (`0x3edf` here: E5 and E8 harvested) | `silicon_eth_survey` |
| K | Base firmware uses Ethernet L1 `0x6000-0x7000` and `0x7_2000-0x7_F000`; E0 runs, E1 is held | `silicon_eth_survey::ethernet_l1_occupancy`; `eth::FIRMWARE_L1` refuses those pages |
| L | Eight GDDR channels at 16 GT/s, all trained (tags 36, 22, 23), at translated X 17-18, Y 12-23; a channel's three endpoints are one memory | `step15_dram` |
| M | Host MMIO is uncached under this KVM passthrough: about 210 ns a store of any width, at best 226 MB/s into GDDR and 38 MB/s reading. The card's own DMA does about 20 GB/s up and 27 down | `silicon_perf::{pcie_l1, pcie_dram}`; `dm::op::HOST_READ` |
| N | The Tensix clock is 1,350 MHz on both cards | `step23_profile` |
| P | `LReg[8]` holds `0x3f56594b`; NaN payloads cross `Dst`, `SFPLOAD`, `SFPSTORE` and the packer intact | `step26_sfpu_isa` |
| T | **A host write to GDDR is not visible through another port of the channel until read back through that port** | Stale batches in training; `Device::dram_write` reads back, whatever its length, through every one NoC #0 owns. `step34_batching` guards the path and does not reproduce the race. |
| AA | **A host write to a tile's L1 is posted and unordered against other writers**; only a read back through the same path says it landed | `silicon_eth_link`: 6 failures in 60 with one end fenced, 0 with both |
| AB | The role runner pushes a word in 2.8-3.5 cycles in batches, 7.6 one at a time; the busiest role's words set a kernel's pace until the backend binds | `silicon_perf::role_push_rate` |
| AE | A matmul gains nothing from the `MOP`: it is bound by the backend | [failed-approaches.md](failed-approaches.md) |
| AF | RISCV B's per-entry cost moves with code layout | `silicon_perf::mover_read_shapes`; [placement](silicon-operating-notes.md#riscv-bs-code-placement) |
| AH | A Matrix Unit instruction starved of `Src` survives the backend pulse; four `UNPACR`s free it | `step41_unwedge`; `session::unwedge_tile` |
| AP | Products of subnormals do not accumulate into a normal result (`2^-70 x 2^-62`, 128 times, gives 0) | `step68_k_block_matmul`, simulator |
| AQ | ttsim runs fused `.ttinsn` words, baked or written at run time, with silicon's results, but has no instruction cache: stale code cannot show | `probe_ttinsn_push`, `step231_ttinsn_push` |

These rows were performance history or coverage notes. Their numbers are in [performance-log.md](performance-log.md):

- O, R, U, V, X, Z: where a training step's and an inference batch's time went.
- Q, S, AL: cost of element-wise ops, softmax and transcendentals.
- W, Y: a mover entry's cost and the optimised firmware.
- AC, AD: the matmul with replayed loops.
- AG, AM: traces and streaming ownership.
- AI, AJ, AK: training with each activation.
- AN, AO: parity of the small Burn ops and general reductions, with no divergence.

## Numerics

| # | Behaviour | Consequence |
|--:|---|---|
| C | The SFPU multiply loses the sign of a zero result: `-1.0 * 0.0` is `+0.0` | `tt_isa::sfpu::mul` negates the zero addend (`SFPMAD_MOD1_NEGATE_VC`), which restores IEEE's result. |
| D | Subnormal operands and results flush to zero; arithmetic turns every NaN into `0x7FC0_0000` | Moving a datum keeps its bits (row P). |
| E | `SFPMAD` is not fused: the product keeps four bits past FP32 and a sticky one | `fma(a, b, -fl(ab))` is not the rounding error. Use Dekker's split (`ops::split12`). |
| F | A product in the subnormal range is dropped inside `SFPMAD`, even if the sum is normal | Write corrections as products of normals: `E (1 - lo)`. |
| G | The reference can be the wrong side: `f32::atanh` in std loses up to 9 ulps near -1 | Gates against Flex add Flex's derived error (`flex_atanh_error`). |

Rows C to G here and rows E to G above are different facts with the same letter; code that cites row C or D means
these.
