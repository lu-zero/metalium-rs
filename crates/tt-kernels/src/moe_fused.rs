//! Fused L1-resident grouped MoE expert-page stage (Slice 1 of the prefill co-design plan).
//!
//! For each 32-row expert page `p` on its owning unit `u`:
//! 1. **Phase 0 (gather `A`):** Read `pid[p]`, `wp[p]`, `page_rows[p]`, and gather page `p`'s 32
//!    token rows from `dense_x` via `SELECT_ROWS_DENSE` + `op::TILIZE` directly into `a_page`
//!    (eliminating the standalone `x.select(0, pages.rows)` op and its GDDR round-trip).
//! 2. **Phase 1 (`gate`):** Multiply `a_page @ gate[e]` (`GATHER_INDEXED`, `GATHER_A_RESIDENT`)
//!    directly into `g_page` in L1 (zero GDDR writes).
//! 3. **Phase 2 (`up`):** Multiply `a_page @ up[e]` (`GATHER_INDEXED`, `GATHER_A_RESIDENT`)
//!    directly into `u_page` in L1 (zero GDDR writes; `a_page` is still resident in L1).
//! 4. **Phase 3 (`swiglu * wp`):** Compute `h_page[j] = (silu(g_page[j]) * u_page[j]) * wp_col0`
//!    in L1 (zero GDDR reads or writes), packing `h_page` as F32 (bit-exact oracle) or BF16
//!    (performance contract, rounded via [`crate::bf16::quantize_code`]).
//! 5. **Phase 4 (`down`):** Multiply `h_page @ down[e]` (`GATHER_INDEXED`, `GATHER_A_RESIDENT`)
//!    and write dense output rows via [`tensor::dense_row_writes`] into the `DenseRows` table
//!    consumed unchanged by [`Session::combine_dense`].
//!
//! Zero `tt-isa` or `tt-firmware` changes: every phase runs on existing checked mover records
//! and role kernels. Where a shape does not fit `crate::l1::arena()`, returns
//! `Err(TensorError::Shape(_))` so callers fall back cleanly to the unfused path.

use std::sync::Arc;

use tt_isa::backend::{self, set_gpr, Before};
use tt_isa::dm::{op, record, TILE_DATA, TILE_SLOT};
use tt_isa::format::TileFormat;
use tt_isa::isa::Instruction;
use tt_isa::sync::{self, Unit};

use crate::code::Loop;
use crate::datapath::{
    pack_dest_units, pack_tile_from_dst_gpr_as, state_id, tile_base_units, unpack_datums_to_dst_gpr,
};
use crate::l1::{Placed, Requirements};
use crate::matmul::{self, Fidelity, LiveRows, MatmulSemaphores, Out, PackLayout, SrcRoute};
use crate::sfpu::kernel::{SfpuSemaphores, A_ROW, B_ROW, C_ROW, OUT_ROW, SPILL_ROW};
use crate::sfpu::{self, Format, LReg, Program};
use crate::tensor::{
    self, DramAlloc, DramTensor, Elem, Job, Layout, Result, Routed, RowsWrite, Step, TensorError,
    Work,
};
use tt_isa::dm::fill;

/// The most tiles `SELECT_ROWS_DENSE` + `op::TILIZE` stages at once in Phase 0 (8 tiles = 32 KiB).
const TILIZE_WIDTH: usize = 8;

/// GPRs for Phase 3's fused `swiglu * wp_col0` kernel (disjoint from `datapath::SCRATCH_GPR`
/// and matmul's 24..28).
const A_GPR: u32 = 32;
const B_GPR: u32 = 33;
const C_GPR: u32 = 34;
const UNPACK_STRIDE_GPR: u32 = 35;
const OUT_GPR: u32 = 36;
const PACK_STRIDE_GPR: u32 = 37;

/// Gate-only negative control bitmask:
/// - bit 0: skip multiplying by `wp` in Phase 3
/// - bit 1: zero `u_page` multiplication (emit `silu(g) * wp` instead of `silu(g) * u * wp`)
static PROBE_BITS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[doc(hidden)]
pub fn probe_moe_fused(skip_wp: bool, drop_u: bool) {
    let bits = u8::from(skip_wp) | (u8::from(drop_u) << 1);
    PROBE_BITS.store(bits, std::sync::atomic::Ordering::Relaxed);
}

fn probe_bits() -> u8 {
    PROBE_BITS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The math SFPU program for `out = (silu(a) * b) * c`, where `c` has already been
/// column-broadcast into `C_ROW`. Matches `SILU_MUL` followed by `MUL` bit for bit:
/// - `SILU_MUL`: `sigmoid(a)` -> `L7`, `t = a * L7`, `m = t * b`, stored in `OUT_ROW`
/// - `MUL`: `m * c`, stored in `OUT_ROW`.
///
/// Leaves `C_ROW` untouched.
pub(crate) fn swiglu_mul_col_math(out: Out, skip_wp: bool, drop_u: bool) -> crate::code::Code {
    let mut p = Program::new();
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Fp32, A_ROW + o);
        sfpu::ops::sigmoid_program(p, SPILL_ROW + o);
        p.load(LReg::L0, Format::Fp32, A_ROW + o);
        p.mul(LReg::L0, LReg::L7, LReg::L2);
        if !drop_u {
            p.load(LReg::L1, Format::Fp32, B_ROW + o);
            p.mul(LReg::L2, LReg::L1, LReg::L2);
        }
        if !skip_wp {
            p.load(LReg::L1, Format::Fp32, C_ROW + o);
            p.mul(LReg::L2, LReg::L1, LReg::L2);
        }
        p.store(LReg::L2, Format::Fp32, OUT_ROW + o);
    });
    let code = p.finish_code();
    if out.quantized() {
        code.then(crate::bf16::quantize_code(OUT_ROW))
    } else {
        code
    }
}

/// The three roles for Phase 3 (`swiglu_mul_col`), operating wholly in L1:
/// reads `ft` tiles from `g_at` (F32 slot stride) and `u_at` (F32 slot stride), reads one tile
/// from `wp_at` (column 0 broadcast across all columns into `C_ROW` on tile 0), and packs `ft`
/// tiles into `h_at` at `h_slot` stride (`Out::Fp32`, `Out::Bf16`, or `Out::Bf16AsFp32`).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn swiglu_mul_col_roles(
    ft: usize,
    g_at: u64,
    u_at: u64,
    wp_at: u64,
    h_at: u64,
    h_slot: u64,
    out: Out,
    sems: SfpuSemaphores,
) -> Result<([Vec<Instruction>; 3], [Vec<Loop>; 3])> {
    let f32_stride = tile_base_units(TILE_SLOT);
    let h_stride = tile_base_units(h_slot);
    let back = |units: u32, s: u32| units.checked_sub(s).expect("slot below arena");
    let base = tile_base_units;
    let set = |p: &mut Vec<Instruction>, gpr: u32, v: u32| p.extend(set_gpr(gpr, v).unwrap());
    let probes = probe_bits();
    let skip_wp = probes & 1 != 0;
    let drop_u = probes & 2 != 0;

    let mut unpack = crate::datapath::thread_config();
    unpack.extend(crate::datapath::clear_unpacker0_adcs());
    let mut words = backend::ConfigWords::new();
    crate::datapath::tile_unpack_config(&mut words, g_at);
    unpack.extend(crate::datapath::config_program(&words));
    set(&mut unpack, UNPACK_STRIDE_GPR, f32_stride);
    set(&mut unpack, A_GPR, back(base(g_at), f32_stride));
    set(&mut unpack, B_GPR, back(base(u_at), f32_stride));
    set(&mut unpack, C_GPR, base(wp_at));

    // Tile 0: unpack `wp_at` once into `C_ROW`, plus `g[0]` and `u[0]`.
    unpack.extend(sync::take(sems.free, Before::UNPACKER));
    unpack.extend(unpack_datums_to_dst_gpr(
        C_GPR,
        None,
        crate::datapath::TILE_DATUMS,
        C_ROW,
    ));
    unpack.extend(unpack_datums_to_dst_gpr(
        A_GPR,
        Some(UNPACK_STRIDE_GPR),
        crate::datapath::TILE_DATUMS,
        A_ROW,
    ));
    unpack.extend(unpack_datums_to_dst_gpr(
        B_GPR,
        Some(UNPACK_STRIDE_GPR),
        crate::datapath::TILE_DATUMS,
        B_ROW,
    ));
    unpack.extend(sync::post_after(Unit::Unpacker0, sems.unpacked));

    let mut unpack_loops = Vec::new();
    if ft > 1 {
        let u_block = unpack.len() as u32;
        unpack.extend(sync::take(sems.free, Before::UNPACKER));
        unpack.extend(unpack_datums_to_dst_gpr(
            A_GPR,
            Some(UNPACK_STRIDE_GPR),
            crate::datapath::TILE_DATUMS,
            A_ROW,
        ));
        unpack.extend(unpack_datums_to_dst_gpr(
            B_GPR,
            Some(UNPACK_STRIDE_GPR),
            crate::datapath::TILE_DATUMS,
            B_ROW,
        ));
        unpack.extend(sync::post_after(Unit::Unpacker0, sems.unpacked));
        unpack_loops.push(Loop {
            start: u_block,
            len: unpack.len() as u32 - u_block,
            count: (ft - 1) as u32,
        });
    }
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());

    // Math role: broadcast column 0 of `C_ROW` once on tile 0, then compute `silu(g)*u*wp`.
    let mut bcast_p = Program::with_policy(sfpu::LoopPolicy::Unrolled);
    bcast_p.broadcast_col0(C_ROW);
    let bcast_code = bcast_p.finish_code();
    let math_code = swiglu_mul_col_math(out, skip_wp, drop_u);

    let mut math = vec![state_id()];
    math.extend(sync::take(sems.unpacked, Before::SFPU));
    let mut math_loops = Vec::new();
    let bcast_at = math.len() as u32;
    math.extend_from_slice(&bcast_code.ins);
    math_loops.extend(bcast_code.loops.iter().map(|l| Loop {
        start: l.start + bcast_at,
        ..*l
    }));
    let body0_at = math.len() as u32;
    math.extend_from_slice(&math_code.ins);
    math.extend(sync::post_after(Unit::Sfpu, sems.computed));
    math_loops.extend(math_code.loops.iter().map(|l| Loop {
        start: l.start + body0_at,
        ..*l
    }));
    if ft > 1 {
        let m_block = math.len() as u32;
        math.extend(sync::take(sems.unpacked, Before::SFPU));
        let body_at = math.len() as u32;
        math.extend_from_slice(&math_code.ins);
        math.extend(sync::post_after(Unit::Sfpu, sems.computed));
        math_loops.push(Loop {
            start: m_block,
            len: math.len() as u32 - m_block,
            count: (ft - 1) as u32,
        });
        math_loops.extend(math_code.loops.iter().map(|l| Loop {
            start: l.start + body_at,
            ..*l
        }));
    }

    // Pack role: pack `ft` tiles from `OUT_ROW` into `h_at` at `h_slot` stride.
    let pack_fmt = match out {
        Out::Bf16 | Out::Bf16Unrounded => tt_isa::tile::L1Format::Bf16,
        Out::Bfp8 => tt_isa::tile::L1Format::Bfp8,
        Out::Fp32 | Out::Bf16AsFp32 => tt_isa::tile::L1Format::Fp32,
    };
    let mut pack = vec![state_id()];
    set(&mut pack, PACK_STRIDE_GPR, h_stride);
    set(
        &mut pack,
        OUT_GPR,
        back(pack_dest_units(h_at + TILE_DATA), h_stride),
    );
    let p_block = pack.len() as u32;
    pack.extend(sync::take(sems.computed, Before::PACKER));
    pack.extend(pack_tile_from_dst_gpr_as(
        OUT_GPR,
        Some(PACK_STRIDE_GPR),
        OUT_ROW,
        pack_fmt,
    ));
    pack.extend(sync::post_after(Unit::Packer, sems.free));
    let pack_loops = vec![Loop {
        start: p_block,
        len: pack.len() as u32 - p_block,
        count: ft as u32,
    }];
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());

    let loops = [unpack_loops, math_loops, pack_loops];
    let code = [unpack, math, pack];
    for t in 0..3 {
        crate::code::check(&loops[t], code[t].len() as u32)
            .map_err(|e| TensorError::Shape(format!("moe_fused swiglu*wp role {t}: {e}")))?;
    }
    Ok((code, loops))
}

/// Build a single `GATHER` record (5 entries) for one `[1, kt, cols]` block of a product with
/// `GATHER_A_RESIDENT` (so B reads only `B`'s columns/rows, never `A`).
#[allow(clippy::too_many_arguments)]
fn build_b_gather(
    a: &DramTensor,
    b: &DramTensor,
    b_tile_row: usize,
    b_tile_col: usize,
    kt: usize,
    cols: usize,
    b_at: u64,
    route: SrcRoute,
    b_by_column: bool,
) -> Vec<[u32; 8]> {
    let mut ra = a.tensor_ref();
    let rb = b.tensor_ref();
    let a_fmt = route
        .packed_a()
        .map_or(tt_isa::tile::L1Format::Fp32, |f| f.l1());
    let b_fmt = route
        .packed_b()
        .map_or(tt_isa::tile::L1Format::Fp32, |f| f.l1());
    let flags = record::GATHER_A_RESIDENT
        | ((kt as u32) << 8)
        | record::gather_a_format(a_fmt).expect("supported gather A format")
        | record::gather_b_format(b_fmt).expect("supported gather B format");
    ra.first = 0;
    let ra_enc = ra.encode();
    let mut rb_enc = rb.encode();
    if b_by_column {
        rb_enc[0][4] |= record::REF_L1_BY_COLUMN;
    }
    let head = [
        record::GATHER,
        flags,
        0,
        b_at as u32,
        0,
        1,
        b_tile_col as u32,
        cols as u32,
    ];
    let mut v = vec![head, ra_enc[0], ra_enc[1], rb_enc[0], rb_enc[1]];
    if b_tile_row > 0 {
        v[3][2] = (b_tile_row * b.grid()[1]) as u32 + b_tile_col as u32;
    }
    v
}

/// Build the roles and loops for one block `[1, kt, cols]` with `A` resident at `a_at`, `B` in
/// `b_at`, and output packed to `out_at` (with `Out` and `PackLayout`).
#[allow(clippy::too_many_arguments)]
fn matmul_block_roles(
    kt: usize,
    cols: usize,
    a_at: u64,
    b_at: u64,
    out_at: u64,
    route: SrcRoute,
    fidelity: Fidelity,
    b_by_column: bool,
    out: Out,
    pack: PackLayout,
    sems: MatmulSemaphores,
) -> (
    [Vec<Instruction>; 3],
    [Option<tt_isa::frontend::mop::MopConfig>; 3],
) {
    let slots = route.slots();
    let outputs: Vec<matmul::OutputTile> = (0..cols)
        .map(|j| matmul::OutputTile {
            pairs: (0..kt)
                .map(|kk| {
                    let b_idx = if b_by_column {
                        j * kt + kk
                    } else {
                        kk * cols + j
                    };
                    (a_at + kk as u64 * slots.a, b_at + b_idx as u64 * slots.b)
                })
                .collect(),
            out: out_at + j as u64 * TILE_SLOT + TILE_DATA,
        })
        .collect();
    matmul::matmul_kernel_as(
        &outputs,
        sems,
        route.src_formats(),
        fidelity,
        false,
        false,
        LiveRows::All,
        out,
        pack,
    )
}

/// Candidate block widths for gate/up in `1..=max_nb`, preferring divisors of `ft` (so `ft`
/// splits evenly without uneven remainder kernels) and then remaining widths descending.
fn nb_gu_candidates(ft: usize, max_nb: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(max_nb);
    for c in (1..=max_nb).rev() {
        if ft % c == 0 {
            out.push(c);
        }
    }
    for c in (1..=max_nb).rev() {
        if ft % c != 0 {
            out.push(c);
        }
    }
    out
}

/// Whether a fused grouped MoE stage for the given geometry and formats fits in the current L1
/// arena and program cache.
pub fn fits(
    h_cols: usize,
    ff: usize,
    b_fmt_gu: TileFormat,
    b_fmt_down: TileFormat,
    h_elem: Elem,
    dense_out_how: RowsWrite,
) -> bool {
    let ht = h_cols.div_ceil(32);
    let ft = ff / 32;
    if ht == 0 || ft == 0 || ff % 32 != 0 {
        return false;
    }
    let h_slot = match h_elem {
        Elem::BF16 => TileFormat::BF16.slot_bytes(),
        _ => TILE_SLOT,
    };
    let b_slot_gu = b_fmt_gu.slot_bytes();
    let b_slot_down = b_fmt_down.slot_bytes();
    let arena = crate::l1::arena();
    let arena_len = arena.len();
    let w_tilize = 1usize << TILIZE_WIDTH.min(ht).min(32).ilog2();
    let tilize_bytes = w_tilize as u64 * 32 * 128 + 64;
    let fixed_gu = 2 * TILE_SLOT + (ht + 2 * ft) as u64 * TILE_SLOT + 512;
    let Some(nb_gu) = nb_gu_candidates(ft, ft.min(8))
        .into_iter()
        .find(|&c| fixed_gu + c as u64 * ht as u64 * b_slot_gu <= arena_len)
    else {
        return false;
    };
    let fixed_down = TILE_SLOT + ft as u64 * h_slot + 512;
    let max_nb_down = match dense_out_how {
        RowsWrite::FaceRows => ht.min(tensor::FACE_ROWS_RUN),
        RowsWrite::Untilize => ht.min(32),
    };
    let mut cand_down = 1usize << max_nb_down.ilog2();
    loop {
        if fixed_down + cand_down as u64 * (ft as u64 * b_slot_down + TILE_SLOT) <= arena_len {
            let mut req = Requirements::new(5);
            let _ = req.scratch("moe_fused pid", TILE_SLOT, 64, 0..5);
            let _ = req.scratch("moe_fused wp", TILE_SLOT, 64, 0..4);
            let _ = req.scratch("moe_fused row_idx", TILE_SLOT, 64, 0..1);
            let _ = req.scratch("moe_fused tilize", tilize_bytes, 64, 0..1);
            let _ = req.scratch("moe_fused a_page", ht as u64 * TILE_SLOT, 64, 0..3);
            let _ = req.scratch("moe_fused g_page", ft as u64 * TILE_SLOT, 64, 1..4);
            let _ = req.scratch("moe_fused u_page", ft as u64 * TILE_SLOT, 64, 2..4);
            let _ = req.scratch("moe_fused h_page", ft as u64 * h_slot, 64, 3..5);
            let _ = req.scratch(
                "moe_fused b_ring_gu",
                nb_gu as u64 * ht as u64 * b_slot_gu,
                64,
                1..3,
            );
            let out_dn_r =
                req.scratch("moe_fused out_down", cand_down as u64 * TILE_SLOT, 64, 4..5);
            let _ = req.scratch(
                "moe_fused b_ring_down",
                cand_down as u64 * ft as u64 * b_slot_down,
                64,
                4..5,
            );
            let _ = MatmulSemaphores::declare(&mut req, 1..5);
            let _ = req.semaphore("moe_fused sf unpacked", 0, 3..4);
            let _ = req.semaphore("moe_fused sf computed", 0, 3..4);
            let _ = req.semaphore("moe_fused sf free", 1, 3..4);
            if let Ok(plan) = req.plan(arena) {
                let out_addr = plan.addr(out_dn_r);
                let fits_untilize = dense_out_how != RowsWrite::Untilize
                    || matmul::untilized_fits(out_addr + TILE_DATA, cand_down);
                if fits_untilize {
                    return true;
                }
            }
        }
        if cand_down == 1 {
            return false;
        }
        cand_down /= 2;
    }
}

/// Build the fused grouped MoE expert-page stage over `pages` 32-row pages.
///
/// `dense_x` is the `DenseRows::slots()` of `x` (`[x_rows, hidden]` F32). Returns a `Work` whose
/// output is the `[pages * 32 * 32, ht.div_ceil(32) * 32]` F32 dense table consumed directly by
/// [`crate::session::Session::combine_dense`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_grouped_fused(
    alloc: &mut DramAlloc,
    dense_x: &DramTensor,
    x_rows: usize,
    page_rows: &DramTensor,
    wp: &DramTensor,
    gate: &DramTensor,
    up: &DramTensor,
    down: &DramTensor,
    pid: &DramTensor,
    block: usize,
    route_gu: SrcRoute,
    route_down: SrcRoute,
    fidelity_gu: Fidelity,
    fidelity_down: Fidelity,
    h_out: Out,
    units: usize,
    skip: Option<usize>,
    dense_out_how: RowsWrite,
) -> Result<Work> {
    let h_elem = match h_out {
        Out::Bf16 | Out::Bf16Unrounded => Elem::BF16,
        Out::Bfp8 => Elem::BFP8,
        Out::Fp32 | Out::Bf16AsFp32 => Elem::F32,
    };
    let edge = |p: Option<TileFormat>| p.map_or(Elem::F32, Elem::Packed);
    gate.expect("moe_fused gate", edge(route_gu.packed_b()))?;
    up.expect("moe_fused up", edge(route_gu.packed_b()))?;
    down.expect("moe_fused down", edge(route_down.packed_b()))?;
    dense_x.expect("moe_fused dense_x", Elem::F32)?;
    page_rows.expect("moe_fused page_rows", Elem::I32)?;
    wp.expect("moe_fused wp", Elem::F32)?;
    pid.expect("moe_fused pid", Elem::I32)?;

    if route_gu.packed_a().is_some() {
        return Err(TensorError::Shape(
            "moe_fused expects F32 dense_x input (a_page is F32)".into(),
        ));
    }
    if route_down.packed_a()
        != match h_elem {
            Elem::BF16 => Some(TileFormat::BF16),
            _ => None,
        }
    {
        return Err(TensorError::Shape(
            "moe_fused down route does not match h_page element type".into(),
        ));
    }

    let [gr, gc] = gate.grid();
    let [dr, dc] = down.grid();
    let ht = gr;
    let ft = block;
    let bound = gc / block.max(1);
    let pages = page_rows.cols / 32;
    if block == 0
        || ht == 0
        || bound == 0
        || pages == 0
        || page_rows.rows != 1
        || page_rows.cols != pages * 32
        || wp.rows != pages * 32
        || wp.cols != 1
        || pid.rows < pages
        || x_rows == 0
        || x_rows > i32::MAX as usize
        || dense_x.grid() != [x_rows, ht.div_ceil(32)]
        || up.grid() != [gr, gc]
        || gc % block != 0
        || dr % block != 0
        || dc != ht
        || dr / block != bound
    {
        return Err(TensorError::Shape(format!(
            "moe_fused shape mismatch: x_rows={x_rows}, pages={pages}, block={block}, \
             gate={:?}, up={:?}, down={:?}, dense_x={:?}, page_rows={:?}, wp={:?}, pid={:?}",
            gate.grid(),
            up.grid(),
            down.grid(),
            dense_x.grid(),
            page_rows.grid(),
            wp.grid(),
            pid.grid()
        )));
    }
    if let Some(s) = skip {
        if s == 0 || s > bound {
            return Err(TensorError::Shape(format!(
                "moe_fused skip {s} outside 1..={bound}"
            )));
        }
    }

    let (gate_first, up_first, down_first) = (
        gate.tensor_ref().first,
        up.tensor_ref().first,
        down.tensor_ref().first,
    );
    if gate_first != 0 || up_first != 0 || down_first != 0 {
        return Err(TensorError::Shape(format!(
            "moe_fused expects zero-offset expert weights, got first=({gate_first}, {up_first}, {down_first})"
        )));
    }

    let h_slot = match h_elem {
        Elem::BF16 => TileFormat::BF16.slot_bytes(),
        _ => TILE_SLOT,
    };
    let b_slot_gu = route_gu.b_slot();
    let b_slot_down = route_down.b_slot();
    let gate_by_col = gate.placement.layout() == Layout::ByColumn;
    let up_by_col = up.placement.layout() == Layout::ByColumn;
    let dn_by_col = down.placement.layout() == Layout::ByColumn;
    let dn_pack = match dense_out_how {
        RowsWrite::Untilize => PackLayout::Rows,
        RowsWrite::FaceRows => PackLayout::Tiles,
    };

    // Size `w_tilize`, `nb_gu`, and `nb_down` inside `crate::l1::arena()`.
    let arena = crate::l1::arena();
    let arena_len = arena.len();
    let w_tilize = TILIZE_WIDTH.min(ht).min(32);
    let w_tilize = 1usize << w_tilize.ilog2();
    let tilize_bytes = w_tilize as u64 * 32 * 128 + 64;

    // Phase 0..3 peak (leaving `b_ring_gu`): idx + wp + a_page + g_page + u_page.
    // (`h_page` lives in phases 3..5, disjoint from `b_ring_gu`'s 1..3.)
    let fixed_gu = 2 * TILE_SLOT + (ht + 2 * ft) as u64 * TILE_SLOT + 512;
    let max_nb_gu = ft.min(8);
    let gu_candidates = nb_gu_candidates(ft, max_nb_gu);
    let mut nb_gu = None;
    for cand in gu_candidates {
        if fixed_gu + cand as u64 * ht as u64 * b_slot_gu > arena_len {
            continue;
        }
        // Check program-cache admission for `(ht, cand)` gate/up kernels.
        let dummy_sems = MatmulSemaphores {
            ready: tt_isa::sync::Semaphore::new(0).unwrap(),
            free: tt_isa::sync::Semaphore::new(1).unwrap(),
        };
        let (gr, _) = matmul_block_roles(
            ht,
            cand,
            arena.base,
            arena.base,
            arena.base,
            route_gu,
            fidelity_gu,
            gate_by_col,
            Out::Fp32,
            PackLayout::Tiles,
            dummy_sems,
        );
        let (ur, _) = if up_by_col == gate_by_col {
            (gr.clone(), [None; 3])
        } else {
            matmul_block_roles(
                ht,
                cand,
                arena.base,
                arena.base,
                arena.base,
                route_gu,
                fidelity_gu,
                up_by_col,
                Out::Fp32,
                PackLayout::Tiles,
                dummy_sems,
            )
        };
        if gr
            .iter()
            .all(|p| p.is_empty() || crate::program_cache::admitted(p.len()))
            && ur
                .iter()
                .all(|p| p.is_empty() || crate::program_cache::admitted(p.len()))
        {
            nb_gu = Some(cand);
            break;
        }
    }
    let nb_gu = nb_gu.ok_or_else(|| {
        TensorError::Shape(format!(
            "moe_fused: H={} ff={} does not fit gate/up ring and program cache in {arena_len}-byte arena",
            ht * 32,
            ft * 32
        ))
    })?;

    // Phase 4 peak: idx + h_page + out_scratch_down + b_ring_down.
    // Prefer powers of 2 so `Untilize` blocks stay aligned within 32-tile-col slots, and
    // verify both program-cache admission and actual post-plan `untilized_fits`.
    let fixed_down = TILE_SLOT + ft as u64 * h_slot + 512;
    let max_nb_down = match dense_out_how {
        RowsWrite::FaceRows => ht.min(tensor::FACE_ROWS_RUN),
        RowsWrite::Untilize => ht.min(32),
    };
    let start_nb_down = 1usize << max_nb_down.ilog2();
    let mut cand_down = start_nb_down;
    let planned = loop {
        let room_ok =
            fixed_down + cand_down as u64 * (ft as u64 * b_slot_down + TILE_SLOT) <= arena_len;
        let cache_ok = if room_ok {
            let dummy_sems = MatmulSemaphores {
                ready: tt_isa::sync::Semaphore::new(0).unwrap(),
                free: tt_isa::sync::Semaphore::new(1).unwrap(),
            };
            let (dr, _) = matmul_block_roles(
                ft,
                cand_down,
                arena.base,
                arena.base,
                arena.base,
                route_down,
                fidelity_down,
                dn_by_col,
                Out::Fp32,
                dn_pack,
                dummy_sems,
            );
            dr.iter()
                .all(|p| p.is_empty() || crate::program_cache::admitted(p.len()))
        } else {
            false
        };
        if room_ok && cache_ok {
            let mut req = Requirements::new(5);
            let idx_r = req.scratch("moe_fused pid", TILE_SLOT, 64, 0..5);
            let wp_r = req.scratch("moe_fused wp", TILE_SLOT, 64, 0..4);
            let row_idx_r = req.scratch("moe_fused row_idx", TILE_SLOT, 64, 0..1);
            let tilize_r = req.scratch("moe_fused tilize", tilize_bytes, 64, 0..1);
            let a_r = req.scratch("moe_fused a_page", ht as u64 * TILE_SLOT, 64, 0..3);
            let g_r = req.scratch("moe_fused g_page", ft as u64 * TILE_SLOT, 64, 1..4);
            let u_r = req.scratch("moe_fused u_page", ft as u64 * TILE_SLOT, 64, 2..4);
            let h_r = req.scratch("moe_fused h_page", ft as u64 * h_slot, 64, 3..5);
            let b_gu_r = req.scratch(
                "moe_fused b_ring_gu",
                nb_gu as u64 * ht as u64 * b_slot_gu,
                64,
                1..3,
            );
            // Declare `out_dn_r` BEFORE `b_dn_r` so `out_scratch_down` sits low in the arena
            // (packer stride limit checks the actual address).
            let out_dn_r =
                req.scratch("moe_fused out_down", cand_down as u64 * TILE_SLOT, 64, 4..5);
            let b_dn_r = req.scratch(
                "moe_fused b_ring_down",
                cand_down as u64 * ft as u64 * b_slot_down,
                64,
                4..5,
            );
            let mm_sems_r = MatmulSemaphores::declare(&mut req, 1..5);
            let sf_unpacked = req.semaphore("moe_fused sf unpacked", 0, 3..4);
            let sf_computed = req.semaphore("moe_fused sf computed", 0, 3..4);
            let sf_free = req.semaphore("moe_fused sf free", 1, 3..4);

            if let Ok(plan) = req.plan(arena) {
                let out_addr = plan.addr(out_dn_r);
                let fits_untilize = dense_out_how != RowsWrite::Untilize
                    || matmul::untilized_fits(out_addr + TILE_DATA, cand_down);
                if fits_untilize {
                    break Ok((
                        cand_down,
                        req,
                        plan,
                        idx_r,
                        wp_r,
                        row_idx_r,
                        tilize_r,
                        a_r,
                        g_r,
                        u_r,
                        h_r,
                        b_gu_r,
                        out_dn_r,
                        b_dn_r,
                        mm_sems_r,
                        sf_unpacked,
                        sf_computed,
                        sf_free,
                    ));
                }
            }
        }
        if cand_down == 1 {
            break Err(TensorError::Shape(format!(
                "moe_fused: H={} ff={} does not fit down ring, program cache, or untilize stride in {arena_len}-byte arena",
                ht * 32,
                ft * 32
            )));
        }
        cand_down /= 2;
    };
    let (
        nb_down,
        req,
        plan,
        idx_r,
        wp_r,
        row_idx_r,
        tilize_r,
        a_r,
        g_r,
        u_r,
        h_r,
        b_gu_r,
        out_dn_r,
        b_dn_r,
        mm_sems_r,
        sf_unpacked,
        sf_computed,
        sf_free,
    ) = planned?;

    let idx_slot = plan.addr(idx_r);
    let wp_slot = plan.addr(wp_r);
    let row_idx_slot = plan.addr(row_idx_r);
    let rows_at = plan.addr(tilize_r) + TILE_DATA;
    let a_page = plan.addr(a_r);
    let g_page = plan.addr(g_r);
    let u_page = plan.addr(u_r);
    let h_page = plan.addr(h_r);
    let b_ring_gu = plan.addr(b_gu_r);
    let b_ring_down = plan.addr(b_dn_r);
    let out_scratch_down = plan.addr(out_dn_r);

    // `SELECT_ROWS_DENSE` and `op::TILIZE` require `DATA` / `LISTED` containment.
    if !tt_isa::l1::LISTED.contains(row_idx_slot, TILE_SLOT)
        || !tt_isa::l1::LISTED.contains(rows_at, w_tilize as u64 * 32 * 128)
        || !tt_isa::l1::LISTED.contains(a_page, ht as u64 * TILE_SLOT)
    {
        return Err(TensorError::Shape(
            "moe_fused: tilize buffers outside LISTED L1 region".into(),
        ));
    }

    let mm_sems = MatmulSemaphores::planned(&plan, mm_sems_r);
    let mm_init = vec![(mm_sems.ready, 0, 15), (mm_sems.free, 1, 15)];
    let sf_sems = SfpuSemaphores {
        unpacked: plan.semaphore(sf_unpacked),
        computed: plan.semaphore(sf_computed),
        free: plan.semaphore(sf_free),
    };
    let sf_init = vec![
        (sf_sems.unpacked, 0, 15),
        (sf_sems.computed, 0, 15),
        (sf_sems.free, 1, 15),
    ];
    let _ = Placed::new(Arc::new(req), plan, 0);

    // Pre-build shared role programs (deduplicated via `Arc`).
    // Pre-build Phase 1 (gate) and Phase 2 (up) kernels per `(j0, cols)`.
    let mut gate_kernels = Vec::new();
    let mut up_kernels = Vec::new();
    let mut j0 = 0;
    while j0 < ft {
        let cols = nb_gu.min(ft - j0);
        let (gr, gm) = matmul_block_roles(
            ht,
            cols,
            a_page,
            b_ring_gu,
            g_page + j0 as u64 * TILE_SLOT,
            route_gu,
            fidelity_gu,
            gate_by_col,
            Out::Fp32,
            PackLayout::Tiles,
            mm_sems,
        );
        gate_kernels.push((j0, cols, Arc::new(gr), gm));
        let (ur, um) = matmul_block_roles(
            ht,
            cols,
            a_page,
            b_ring_gu,
            u_page + j0 as u64 * TILE_SLOT,
            route_gu,
            fidelity_gu,
            up_by_col,
            Out::Fp32,
            PackLayout::Tiles,
            mm_sems,
        );
        up_kernels.push((j0, cols, Arc::new(ur), um));
        j0 += cols;
    }

    // Pre-build Phase 3 (`swiglu * wp`) kernel.
    let (sf_roles, sf_loops) =
        swiglu_mul_col_roles(ft, g_page, u_page, wp_slot, h_page, h_slot, h_out, sf_sems)?;
    let sf_roles = Arc::new(sf_roles);
    let sf_loops = Arc::new(sf_loops);

    // Pre-build Phase 4 (`down`) kernels per unique column width `cols`.
    let mut dn_kernels = std::collections::HashMap::new();
    let mut dj0 = 0;
    while dj0 < ht {
        let cols = nb_down.min(ht - dj0);
        dn_kernels.entry(cols).or_insert_with(|| {
            let (dr, dm) = matmul_block_roles(
                ft,
                cols,
                h_page,
                b_ring_down,
                out_scratch_down,
                route_down,
                fidelity_down,
                dn_by_col,
                Out::Fp32,
                dn_pack,
                mm_sems,
            );
            (Arc::new(dr), dm)
        });
        dj0 += cols;
    }

    // Allocate dense output table (identical layout to `matmul_grouped_dense`).
    let c = DramTensor::alloc_elem(alloc, pages * 32 * 32, ht.div_ceil(32) * 32, Elem::F32)?;

    let units = units.max(1).min(pages);
    let mut per_unit: Vec<Job> = vec![Vec::new(); units];
    let dense_ref = dense_x.tensor_ref().encode();
    let pid_ref = pid.tensor_ref().encode();
    let pid_ct = pid.grid()[1];
    let dummy_a = DramTensor {
        placement: dense_x.placement.clone(),
        rows: 32,
        cols: ht * 32,
        elem: Elem::F32,
        pad: std::cell::Cell::new(tensor::Pad::Zero),
    };
    let dummy_h = DramTensor {
        placement: dense_x.placement.clone(),
        rows: 32,
        cols: ft * 32,
        elem: h_elem,
        pad: std::cell::Cell::new(tensor::Pad::Zero),
    };
    let c_ref = c.tensor_ref();

    for p in 0..pages {
        let u = page_unit(p, units);
        let job = &mut per_unit[u];
        let page_skip = skip.filter(|&s| p + 1 < pages || s == bound);

        // --- Phase 0: read `pid`, `wp`, `page_rows`, and tilize `a_page` from `dense_x`. ---
        let mut p0 = Vec::new();
        // `pid` tile for page `p` (into `idx_slot`).
        p0.push([
            record::READ_RUN,
            ((p / 32) * pid_ct) as u32,
            1,
            idx_slot as u32,
            0,
            pid_ct as u32,
            0,
            0,
        ]);
        p0.extend_from_slice(&pid_ref);
        // `wp` tile for page `p` (into `wp_slot`).
        let wp_tile = wp.tile(p, 0);
        p0.push([
            op::READ,
            wp_tile.channel().index() as u32,
            0,
            wp_tile.offset() as u32,
            wp_slot as u32,
            wp_tile.len() as u32,
            0,
            0,
        ]);
        // `page_rows` tile for page `p` (into `row_idx_slot`).
        let pr_tile = page_rows.tile(0, p);
        p0.push([
            op::READ,
            pr_tile.channel().index() as u32,
            1 % tt_isa::dram::PORTS as u32,
            pr_tile.offset() as u32,
            row_idx_slot as u32,
            pr_tile.len() as u32,
            0,
            0,
        ]);
        // Gather 32 token rows of `dense_x` and tilize directly into `a_page`.
        let mut tj0 = 0;
        while tj0 < ht {
            let cols = w_tilize.min(32 - (tj0 % 32)).min(ht - tj0);
            p0.push([
                record::SELECT_ROWS,
                row_idx_slot as u32,
                32,
                x_rows as u32,
                (tj0 / 32) as u32,
                cols as u32,
                rows_at as u32,
                record::SELECT_ROWS_DENSE | ((tj0 % 32) as u32) << record::SELECT_ROWS_ASIDE_SHIFT,
            ]);
            p0.extend_from_slice(&dense_ref);
            for k in 0..cols {
                p0.push([
                    op::TILIZE,
                    (rows_at + k as u64 * 128) as u32,
                    cols as u32 * 128,
                    (a_page + (tj0 + k) as u64 * TILE_SLOT + TILE_DATA) as u32,
                    fill::param(32, 32),
                    0,
                    0,
                    0,
                ]);
            }
            tj0 += cols;
        }
        job.push(Step::List {
            what: "moe_fused gather a_page",
            entries: p0,
        });

        // Index row offset for page `p` inside `idx_slot`.
        let q = p % 32;
        let idx_at = idx_slot as u32 + ((q / 16 * 512 + q % 16 * 16) * 4) as u32;

        let push_indexed = |job: &mut Job,
                            b_tensor: &DramTensor,
                            kt: usize,
                            j0: usize,
                            cols: usize,
                            b_at: u64,
                            route: SrcRoute,
                            by_col: bool,
                            mode: Routed,
                            roles: Arc<[Vec<Instruction>; 3]>,
                            mop: [Option<tt_isa::frontend::mop::MopConfig>; 3],
                            scatter: Vec<[u32; 8]>,
                            what_g: &'static str,
                            what_s: &'static str| {
            let dummy = if mode == Routed::Columns {
                &dummy_a
            } else {
                &dummy_h
            };
            let mut rec = build_b_gather(dummy, b_tensor, 0, j0, kt, cols, b_at, route, by_col);
            rec[0][0] = record::GATHER_INDEXED;
            rec.push([
                idx_at,
                0,
                block as u32,
                bound as u32,
                match mode {
                    Routed::Columns => record::GATHER_INDEXED_COLUMNS,
                    Routed::Rows => record::GATHER_INDEXED_ROWS,
                },
                page_skip.map_or(0, |s| s as u32),
                0,
                0,
            ]);
            job.push(Step::List {
                what: what_g,
                entries: rec,
            });
            job.push(Step::Kernel {
                roles,
                init: mm_init.clone(),
                mop: Box::new(mop),
                loops: Arc::new([Vec::new(), Vec::new(), Vec::new()]),
                half: None,
            });
            job.push(Step::List {
                what: what_s,
                entries: scatter,
            });
        };

        // --- Phase 1: gate (`a_page @ gate[e] -> g_page`, 0 GDDR writes). ---
        for &(j0, cols, ref roles, mop) in &gate_kernels {
            push_indexed(
                job,
                gate,
                ht,
                j0,
                cols,
                b_ring_gu,
                route_gu,
                gate_by_col,
                Routed::Columns,
                roles.clone(),
                mop,
                Vec::new(),
                "moe_fused gate",
                "moe_fused gate l1",
            );
        }

        // --- Phase 2: up (`a_page @ up[e] -> u_page`, 0 GDDR writes). ---
        for &(j0, cols, ref roles, mop) in &up_kernels {
            push_indexed(
                job,
                up,
                ht,
                j0,
                cols,
                b_ring_gu,
                route_gu,
                up_by_col,
                Routed::Columns,
                roles.clone(),
                mop,
                Vec::new(),
                "moe_fused up",
                "moe_fused up l1",
            );
        }

        // --- Phase 3: swiglu(g_page, u_page) * wp_slot -> h_page (0 GDDR reads/writes). ---
        job.push(Step::List {
            what: "moe_fused swiglu*wp",
            entries: Vec::new(),
        });
        job.push(Step::Kernel {
            roles: sf_roles.clone(),
            init: sf_init.clone(),
            mop: Box::new([None; 3]),
            loops: sf_loops.clone(),
            half: None,
        });
        job.push(Step::List {
            what: "moe_fused swiglu*wp l1",
            entries: Vec::new(),
        });

        // --- Phase 4: down (`h_page @ down[e] -> dense_out`). ---
        let mut dj0 = 0;
        while dj0 < ht {
            let cols = nb_down.min(ht - dj0);
            let (roles, mop) = &dn_kernels[&cols];
            // Build SCATTER header for `dense_row_writes` to rewrite into dense row writes.
            let enc = c_ref.encode();
            let scatter_rec = vec![
                [
                    record::SCATTER,
                    (out_scratch_down + TILE_DATA) as u32,
                    TILE_SLOT as u32,
                    0,
                    1,
                    dj0 as u32,
                    cols as u32,
                    0,
                ],
                enc[0],
                enc[1],
            ];
            let mut one_job = [vec![Step::List {
                what: "moe_fused down out",
                entries: scatter_rec,
            }]];
            tensor::dense_row_writes(&mut one_job, c_ref, p, &c, dense_out_how)?;
            let Step::List {
                entries: scatter, ..
            } = one_job[0].pop().unwrap()
            else {
                unreachable!()
            };
            push_indexed(
                job,
                down,
                ft,
                dj0,
                cols,
                b_ring_down,
                route_down,
                dn_by_col,
                Routed::Rows,
                roles.clone(),
                *mop,
                scatter,
                "moe_fused down",
                "moe_fused down dense",
            );
            dj0 += cols;
        }
    }

    let desc = crate::graph::OpDesc::new(
        "moe_grouped_fused",
        [dense_x, page_rows, wp, gate, up, down, pid],
        [&c],
    );
    Ok(Work {
        out: c,
        jobs: per_unit,
        desc,
    })
}

/// The unit that runs page `p` of `units`: the pages in turn from the last unit to the first.
///
/// Every page costs its unit a gather, its kernels and its writes, used or not, so what is left over
/// of a round falls on some units as one page more. With every unit reading, GDDR serves the units
/// by position: a page takes ~1,000 us in the grid's top row, where unit 0 is, and ~740 in the
/// bottom one (`docs/learnings/silicon-operating-notes.md`, "Units reading GDDR together are served
/// unevenly"). So the last units take the pages left over. The used pages come first, so a unit gets
/// at most one more of them than another, however many there are.
fn page_unit(p: usize, units: usize) -> usize {
    units - 1 - p % units
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sfpu::interp::Vector;
    use crate::sfpu::ops::kind_sfpu;

    /// [`page_unit`]: every page on a unit there is, no unit more than one page ahead of another at
    /// any number of used pages (a prefix), and a page left over never on an earlier unit than one
    /// without.
    #[test]
    fn the_pages_left_over_go_to_the_last_units() {
        for units in [1usize, 2, 7, 8, 64, 120] {
            let mut dealt = vec![0usize; units];
            for p in 0..3 * units + 2 {
                dealt[page_unit(p, units)] += 1;
                assert!(dealt.is_sorted(), "{p} on {units}: {dealt:?}");
                assert!(
                    dealt[units - 1] - dealt[0] <= 1,
                    "{p} on {units}: {dealt:?}"
                );
            }
        }
    }

    /// `swiglu_mul_col_math` equals `SILU_MUL` followed by `MUL` with column 0 broadcast, bit for
    /// bit, across normals, signed zeros, infinities, NaNs and subnormals.
    #[test]
    fn swiglu_mul_col_math_matches_unfused_bits() {
        let mut g = [0f32; 1024];
        let mut u = [0f32; 1024];
        let mut wp = [0f32; 1024];
        let special = [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -2.5,
            10.0,
            -10.0,
            1e-38,
            -1e-40,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            3.25,
            -0.125,
            42.0,
        ];
        for i in 0..1024 {
            g[i] = special[i % special.len()];
            u[i] = special[(i * 7 + 3) % special.len()];
            if i % 32 == 0 {
                wp[i] = special[(i / 32 + 1) % special.len()];
            }
        }
        // Broadcast column 0 into wp_full (what `broadcast_col0` does).
        let mut wp_full = [0f32; 1024];
        for r in 0..32 {
            for c in 0..32 {
                wp_full[r * 32 + c] = wp[r * 32];
            }
        }
        let to_tile = |vals: &[f32; 1024]| -> Vec<u32> {
            let mut t = vec![0u32; 1024];
            for r in 0..32 {
                for c in 0..32 {
                    let face = (r / 16) * 2 + (c / 16);
                    t[face * 256 + (r % 16) * 16 + (c % 16)] = vals[r * 32 + c].to_bits();
                }
            }
            t
        };
        let (gt, ut, wpt) = (to_tile(&g), to_tile(&u), to_tile(&wp_full));

        // Oracle: `SILU_MUL` then `MUL`.
        let (_, silu_mul) =
            sfpu::ops::code_for(kind_sfpu::SILU_MUL, [0.0, 0.0], sfpu::ops::Broadcast::None)
                .unwrap();
        let (_, mul) =
            sfpu::ops::code_for(crate::kind::MUL, [0.0, 0.0], sfpu::ops::Broadcast::None).unwrap();
        let mut v_ref = Vector::new();
        v_ref.put_tile(A_ROW as usize, &gt);
        v_ref.put_tile(B_ROW as usize, &ut);
        v_ref.run(&silu_mul.expand()).unwrap();
        let silu_out = v_ref.tile(OUT_ROW as usize);
        v_ref.put_tile(A_ROW as usize, &silu_out);
        v_ref.put_tile(B_ROW as usize, &wpt);
        v_ref.run(&mul.expand()).unwrap();
        let want = v_ref.tile(OUT_ROW as usize);

        // Fused program with `broadcast_col0` on `C_ROW`.
        let mut v_got = Vector::new();
        v_got.put_tile(A_ROW as usize, &gt);
        v_got.put_tile(B_ROW as usize, &ut);
        v_got.put_tile(C_ROW as usize, &to_tile(&wp));
        let mut bp = Program::with_policy(sfpu::LoopPolicy::Unrolled);
        bp.broadcast_col0(C_ROW);
        let bp_ins = bp.finish_code().expand();
        v_got.run(&bp_ins).unwrap();
        let fused = swiglu_mul_col_math(Out::Fp32, false, false);
        v_got.run(&fused.expand()).unwrap();
        let got = v_got.tile(OUT_ROW as usize);
        assert_eq!(
            got, want,
            "swiglu_mul_col must match SILU_MUL + MUL bit for bit"
        );

        // Negative control: `skip_wp` must differ.
        let mut v_bad = Vector::new();
        v_bad.put_tile(A_ROW as usize, &gt);
        v_bad.put_tile(B_ROW as usize, &ut);
        v_bad.put_tile(C_ROW as usize, &to_tile(&wp));
        v_bad.run(&bp_ins).unwrap();
        v_bad
            .run(&swiglu_mul_col_math(Out::Fp32, true, false).expand())
            .unwrap();
        assert_ne!(v_bad.tile(OUT_ROW as usize), want);
    }
}
