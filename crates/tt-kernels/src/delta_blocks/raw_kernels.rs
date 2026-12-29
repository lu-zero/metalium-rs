//! The kernels of a raw job: a block's wide tensors, computed in L1, then its recurrence.

use std::sync::Arc;

use tt_isa::dm::{TILE_DATA, TILE_SLOT};
use tt_isa::tile::L1Format;

use super::raw::{plan_raw_slots, probing_raw, raw_tiles_needed};
use super::{build_kernels, shape_error, slot};
use crate::matmul::{self, Fidelity, LiveRows, OutputTile, SrcRoute, Staging};
use crate::sfpu::kernel as sk;
use crate::sfpu::ops::Broadcast;
use crate::tensor::{Result, Step, TensorError};

/// `Dst` row holding `g_scan` (`G[i]` broadcast across columns) in `prep_g_beta` while `OUT_ROW`
/// computes `exp(G[i])`. Disjoint from `A_ROW..SPILL_ROW` (0..320); well inside 32-bit `Dst` (512).
pub(super) const G_SCAN_ROW: u32 = 320;

/// GPRs for multi-tile unpack/pack helpers in `delta_blocks_raw`.
pub(super) const RAW_A_GPR: u32 = 32;
pub(super) const RAW_B_GPR: u32 = 33;
pub(super) const RAW_OUT_GPR: u32 = 34;

/// Pack one `Dst` tile base (`row`) to L1 slot `dst` using `RAW_OUT_GPR`.
fn pack_one_tile(pack: &mut Vec<tt_isa::isa::Instruction>, dst: u64, row: u32) {
    use tt_isa::backend::set_gpr;
    pack.extend(
        set_gpr(
            RAW_OUT_GPR,
            crate::datapath::pack_dest_units(dst + TILE_DATA),
        )
        .unwrap(),
    );
    pack.extend(crate::datapath::pack_tile_from_dst_gpr_as(
        RAW_OUT_GPR,
        None,
        row,
        L1Format::Fp32,
    ));
}

/// Unpack one L1 tile at `src` into `Dst` at `dst_row` using `gpr`.
pub(super) fn unpack_one_tile(
    unpack: &mut Vec<tt_isa::isa::Instruction>,
    src: u64,
    dst_row: u32,
    gpr: u32,
) {
    use tt_isa::backend::set_gpr;
    unpack.extend(set_gpr(gpr, crate::datapath::tile_base_units(src)).unwrap());
    unpack.extend(crate::datapath::unpack_datums_to_dst_gpr(
        gpr,
        None,
        crate::datapath::TILE_DATUMS,
        dst_row,
    ));
}

/// SFPU math body for K0a (`prep_g_beta`):
/// - Inputs: `A_ROW` (`g_tile`), `B_ROW` (`beta_tile`).
/// - Outputs:
///   - `B_ROW`: `beta_col` (`beta[i]` broadcast across all 32 cols)
///   - `G_SCAN_ROW`: `g_scan` (`G[i] = cumsum(g)[i]` broadcast across all 32 cols)
///   - `OUT_ROW`: `grow` (`exp(G[i])`)
///   - `C_ROW`: `gamma` (`exp(G[31])`)
///   - `SPILL_ROW`: `tail` (`exp(G[31] - G[i])`)
pub(crate) fn prep_g_beta_code(col: u32, skip_decay: bool) -> crate::code::Code {
    use crate::sfpu::{Format, LReg, LoopPolicy, Program};
    use sk::{A_ROW, B_ROW, C_ROW, OUT_ROW, SPILL_ROW};
    let mut p = Program::with_policy(LoopPolicy::Replay);
    // 1. Broadcast `beta[:, col]` in `B_ROW` and `g[:, col]` in `A_ROW`.
    p.broadcast_col(B_ROW, col);
    p.broadcast_col(A_ROW, col);

    // 2. Inclusive sum scan along rows `0..32` on col-half 0 (identical across all cols).
    //    Matches `sfpu::scan::ScanOp::Sum`'s exact `transpose4` + `add` order.
    p.loadi_bits(LReg::L4, 0);
    for g in 0..8u32 {
        let row = if g < 4 { 4 * g } else { 32 + 4 * (g - 4) };
        p.load(LReg::L0, Format::Fp32, A_ROW + row);
        p.transpose4();
        for reg in [LReg::L0, LReg::L1, LReg::L2, LReg::L3] {
            p.add(LReg::L4, reg, LReg::L4);
            p.mov(LReg::L4, reg);
        }
        p.transpose4();
        for d in [0u32, 2, 16, 18] {
            p.store(LReg::L0, Format::Int32, G_SCAN_ROW + row + d);
            p.store(LReg::L0, Format::Int32, OUT_ROW + row + d);
        }
    }

    // 3. Broadcast `G[31]` (lane row 3 of `G_SCAN_ROW + 44`) into every row & col of `C_ROW`.
    p.load(LReg::L0, Format::Int32, G_SCAN_ROW + 44);
    p.transpose4();
    p.mov(LReg::L3, LReg::L0);
    p.mov(LReg::L3, LReg::L1);
    p.mov(LReg::L3, LReg::L2);
    p.transpose4();
    p.for_each_row_group(64, |p, o| {
        p.store(LReg::L0, Format::Int32, C_ROW + o);
    });

    // 4. `SPILL_ROW = C_ROW - G_SCAN_ROW` (`G[31] - G[i]`), or zeroed under `skip_decay`.
    p.for_each_row_group(64, |p, o| {
        if skip_decay {
            p.store(LReg::ZERO, Format::Int32, SPILL_ROW + o);
        } else {
            p.load(LReg::L0, Format::Fp32, C_ROW + o);
            p.load(LReg::L1, Format::Fp32, G_SCAN_ROW + o);
            p.sub(LReg::L0, LReg::L1, LReg::L0);
            p.store(LReg::L0, Format::Fp32, SPILL_ROW + o);
        }
    });

    // 5. `exp` on `OUT_ROW` (`grow`), `C_ROW` (`gamma`), `SPILL_ROW` (`tail`).
    for dst in [OUT_ROW, C_ROW, SPILL_ROW] {
        p.for_each_row_group(64, |p, o| {
            if skip_decay {
                p.store(LReg::ONE, Format::Fp32, dst + o);
            } else {
                p.load(LReg::L0, Format::Fp32, dst + o);
                crate::sfpu::ops::exp_program(p, LReg::L0, LReg::L7);
                p.store(LReg::L7, Format::Fp32, dst + o);
            }
        });
    }
    p.finish_code()
}

/// SFPU math body for K0b (`decay_masks`):
/// - Input: `A_ROW` (`g_scan`, where every column of row `i` holds `G[i]`).
/// - Outputs:
///   - `OUT_ROW`: `strict` (`i > j ? exp(G[i] - G[j]) : 0.0`)
///   - `C_ROW`: `lower` (`i >= j ? exp(G[i] - G[j]) : 0.0`)
pub(crate) fn decay_masks_code(skip_decay: bool) -> crate::code::Code {
    use crate::sfpu::{Cond, Format, LReg, LoopPolicy, Program};
    use sk::{A_ROW, B_ROW, C_ROW, OUT_ROW, SPILL_ROW};
    let mut p = Program::with_policy(LoopPolicy::Replay);

    // 1. Construct `G_col[i, j] = G[j]` in `B_ROW` across the 4 8-column blocks.
    //    `SFPTRANSP` transposes both `L0..L3` and `L4..L7`, so keep the running `G_col`
    //    row in `SPILL_ROW` across each `transpose4()` and match `2 * col_lane = LANE_X2 & 14`.
    for face_col in 0..2u32 {
        for parity in 0..2u32 {
            let block_off = 16 * face_col + 2 * parity;
            p.store(LReg::ZERO, Format::Int32, SPILL_ROW);
            for k in 0..4u32 {
                let g_src = 4 * face_col + k;
                let row_src = if g_src < 4 {
                    4 * g_src
                } else {
                    32 + 4 * (g_src - 4)
                };
                p.load(LReg::L0, Format::Int32, A_ROW + row_src);
                p.mov(LReg::L0, LReg::L1);
                p.mov(LReg::L0, LReg::L2);
                p.mov(LReg::L0, LReg::L3);
                p.transpose4();
                let (even_r, odd_r) = if parity == 0 {
                    (LReg::L0, LReg::L2)
                } else {
                    (LReg::L1, LReg::L3)
                };
                p.load(LReg::L4, Format::Int32, SPILL_ROW);
                p.loadi_bits(LReg::L6, 14);
                p.and(LReg::LANE_X2, LReg::L6, LReg::L5);
                p.iadd_imm(LReg::L5, -(4 * k as i32), LReg::L6);
                p.if_(Cond::Eq0(LReg::L6), |p| p.mov(even_r, LReg::L4));
                p.iadd_imm(LReg::L5, -(4 * k as i32 + 2), LReg::L6);
                p.if_(Cond::Eq0(LReg::L6), |p| p.mov(odd_r, LReg::L4));
                p.store(LReg::L4, Format::Int32, SPILL_ROW);
            }
            p.load(LReg::L4, Format::Int32, SPILL_ROW);
            for row_base in [0u32, 32] {
                for r in 0..4u32 {
                    p.store(
                        LReg::L4,
                        Format::Int32,
                        B_ROW + row_base + block_off + 4 * r,
                    );
                }
            }
        }
    }

    // 2. Compute `diff = A_ROW - B_ROW` into `SPILL_ROW`, zero `OUT_ROW` and `C_ROW`.
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Fp32, A_ROW + o);
        p.load(LReg::L1, Format::Fp32, B_ROW + o);
        p.sub(LReg::L0, LReg::L1, LReg::L0);
        p.store(LReg::L0, Format::Fp32, SPILL_ROW + o);
        p.store(LReg::ZERO, Format::Int32, OUT_ROW + o);
        p.store(LReg::ZERO, Format::Int32, C_ROW + o);
    });

    // 3. `exp(diff)` via ONE `REPLAY`-looped row group over all 64 rows, then zero F1 (16..32).
    //    `F2` (32..48) has all `i > j`; `F0`/`F3` get masked in step 4.
    p.for_each_row_group(64, |p, o| {
        if skip_decay {
            p.store(LReg::ONE, Format::Fp32, OUT_ROW + o);
            p.store(LReg::ONE, Format::Fp32, C_ROW + o);
        } else {
            p.load(LReg::L0, Format::Fp32, SPILL_ROW + o);
            crate::sfpu::ops::exp_program(p, LReg::L0, LReg::L7);
            p.store(LReg::L7, Format::Fp32, OUT_ROW + o);
            p.store(LReg::L7, Format::Fp32, C_ROW + o);
        }
    });
    for r in 0..4u32 {
        for half in [0u32, 2] {
            let o = 16 + 4 * r + half;
            p.store(LReg::ZERO, Format::Int32, OUT_ROW + o);
            p.store(LReg::ZERO, Format::Int32, C_ROW + o);
        }
    }

    // 4. Mask upper triangle of F0 (0..16) and F3 (48..64): `strict` zeros `i <= j`, `lower` zeros `i < j`.
    //    Inside a 16x16 face: `row = 4 * r + lane_row`, `col = 2 * col_lane + parity`.
    p.loadi_bits(LReg::L4, (-4i32) as u32);
    p.mov(LReg::LANE_X2, LReg::L5);
    p.shr_by(LReg::L4, LReg::L5); // L5 = lane_row (0..3)
    p.loadi_bits(LReg::L6, 14);
    p.and(LReg::LANE_X2, LReg::L6, LReg::L6); // L6 = 2 * col_lane (0,2,..,14)
    for r in 0..4u32 {
        p.iadd_imm(LReg::L5, 4 * r as i32, LReg::L1); // L1 = row (0..15)
        for parity in 0..2u32 {
            let half = 2 * parity;
            if parity == 0 {
                p.mov(LReg::L6, LReg::L2);
            } else {
                p.iadd_imm(LReg::L6, 1, LReg::L2);
            }
            p.isub_from(LReg::L1, LReg::L2); // L2 = row - col
                                             // lower (`C_ROW`): zero where `row - col < 0`.
            p.if_(Cond::Lt0(LReg::L2), |p| {
                for face in [0u32, 48] {
                    p.store(LReg::ZERO, Format::Int32, C_ROW + face + 4 * r + half);
                }
            });
            // strict (`OUT_ROW`): zero where `row - col - 1 < 0` (i.e., `row <= col`).
            p.iadd_imm(LReg::L2, -1, LReg::L3);
            p.if_(Cond::Lt0(LReg::L3), |p| {
                for face in [0u32, 48] {
                    p.store(LReg::ZERO, Format::Int32, OUT_ROW + face + 4 * r + half);
                }
            });
        }
    }
    p.finish_code()
}

/// Build the 3-role program for K0a (`prep_g_beta`).
#[allow(clippy::too_many_arguments)]
fn prep_g_beta_step(
    g_at: u64,
    beta_at: u64,
    beta_col_at: u64,
    g_scan_at: u64,
    grow_at: u64,
    gamma_at: u64,
    tail_at: u64,
    col: u32,
    sems: sk::SfpuSemaphores,
    init: Vec<(tt_isa::sync::Semaphore, u8, u8)>,
    skip_decay: bool,
) -> Result<Step> {
    use tt_isa::backend::{self, Before};
    use tt_isa::sync::{self, Unit};
    let mut unpack = crate::datapath::thread_config();
    unpack.extend(crate::datapath::clear_unpacker0_adcs());
    let mut words = backend::ConfigWords::new();
    crate::datapath::tile_unpack_config(&mut words, g_at);
    unpack.extend(crate::datapath::config_program(&words));
    unpack.extend(sync::take(sems.free, Before::UNPACKER));
    unpack_one_tile(&mut unpack, g_at, sk::A_ROW, RAW_A_GPR);
    unpack_one_tile(&mut unpack, beta_at, sk::B_ROW, RAW_B_GPR);
    unpack.extend(sync::post_after(Unit::Unpacker0, sems.unpacked));
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());

    let body = prep_g_beta_code(col, skip_decay);
    let mut math = vec![crate::datapath::state_id()];
    math.extend(sync::take(sems.unpacked, Before::SFPU));
    let at = math.len() as u32;
    math.extend_from_slice(&body.ins);
    let math_loops: Vec<crate::code::Loop> = body
        .loops
        .iter()
        .map(|l| crate::code::Loop {
            start: l.start + at,
            ..*l
        })
        .collect();
    math.extend(sync::post_after(Unit::Sfpu, sems.computed));

    let mut pack = vec![crate::datapath::state_id()];
    pack.extend(sync::take(sems.computed, Before::PACKER));
    pack_one_tile(&mut pack, beta_col_at, sk::B_ROW);
    pack_one_tile(&mut pack, g_scan_at, G_SCAN_ROW);
    pack_one_tile(&mut pack, grow_at, sk::OUT_ROW);
    pack_one_tile(&mut pack, gamma_at, sk::C_ROW);
    pack_one_tile(&mut pack, tail_at, sk::SPILL_ROW);
    pack.extend(sync::post_after(Unit::Packer, sems.free));
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());

    let loops = [Vec::new(), math_loops, Vec::new()];
    let roles = [unpack, math, pack];
    for t in 0..3 {
        crate::code::check(&loops[t], roles[t].len() as u32)
            .map_err(|e| shape_error(format!("prep_g_beta role {t}: {e}")))?;
    }
    Ok(Step::Kernel {
        roles: Arc::new(roles),
        init,
        mop: Box::new([None; 3]),
        loops: Arc::new(loops),
        half: None,
    })
}

/// Build the 3-role program for K0b (`decay_masks`).
fn decay_masks_step(
    g_scan_at: u64,
    strict_at: u64,
    lower_at: u64,
    sems: sk::SfpuSemaphores,
    init: Vec<(tt_isa::sync::Semaphore, u8, u8)>,
    skip_decay: bool,
) -> Result<Step> {
    use tt_isa::backend::{self, Before};
    use tt_isa::sync::{self, Unit};
    let mut unpack = crate::datapath::thread_config();
    unpack.extend(crate::datapath::clear_unpacker0_adcs());
    let mut words = backend::ConfigWords::new();
    crate::datapath::tile_unpack_config(&mut words, g_scan_at);
    unpack.extend(crate::datapath::config_program(&words));
    unpack.extend(sync::take(sems.free, Before::UNPACKER));
    unpack_one_tile(&mut unpack, g_scan_at, sk::A_ROW, RAW_A_GPR);
    unpack.extend(sync::post_after(Unit::Unpacker0, sems.unpacked));
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());

    let body = decay_masks_code(skip_decay);
    let mut math = vec![crate::datapath::state_id()];
    math.extend(sync::take(sems.unpacked, Before::SFPU));
    let at = math.len() as u32;
    math.extend_from_slice(&body.ins);
    let math_loops: Vec<crate::code::Loop> = body
        .loops
        .iter()
        .map(|l| crate::code::Loop {
            start: l.start + at,
            ..*l
        })
        .collect();
    math.extend(sync::post_after(Unit::Sfpu, sems.computed));

    let mut pack = vec![crate::datapath::state_id()];
    pack.extend(sync::take(sems.computed, Before::PACKER));
    pack_one_tile(&mut pack, strict_at, sk::OUT_ROW);
    pack_one_tile(&mut pack, lower_at, sk::C_ROW);
    pack.extend(sync::post_after(Unit::Packer, sems.free));
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());

    let loops = [Vec::new(), math_loops, Vec::new()];
    let roles = [unpack, math, pack];
    for t in 0..3 {
        crate::code::check(&loops[t], roles[t].len() as u32)
            .map_err(|e| shape_error(format!("decay_masks role {t}: {e}")))?;
    }
    Ok(Step::Kernel {
        roles: Arc::new(roles),
        init,
        mop: Box::new([None; 3]),
        loops: Arc::new(loops),
        half: None,
    })
}

/// Hardware L1 tile transpose (`kt` tiles from `src` to `dst`) via `unpack_src_transposed_config`
/// (`Haloize_mode = 1`, TF32 matching `outer`'s `SrcRoute::Tf32FromFp32`) + `MOVA2D(move8_rows=1)`.
fn transpose_kdt_step(
    src_base: u64,
    dst_base: u64,
    kt: usize,
    route: SrcRoute,
    sems: sk::SfpuSemaphores,
    init: Vec<(tt_isa::sync::Semaphore, u8, u8)>,
) -> Result<Step> {
    use tt_isa::backend::{self, Before};
    use tt_isa::cfg::generated::alu;
    use tt_isa::isa::generated::encode;
    use tt_isa::matrix::Banks;
    use tt_isa::sync::{self, Unit};
    let mut unpack = crate::datapath::src_thread_config();
    unpack.extend(crate::datapath::clear_unpacker0_adcs());
    let mut math = matmul::math_prelude();
    let mut pack = vec![crate::datapath::state_id()];

    let mut banks = Banks::after_reset();
    for t in 0..kt {
        let src = src_base + t as u64 * TILE_SLOT;
        let dst = dst_base + t as u64 * TILE_SLOT;
        for (out_f, src_f) in [0u32, 2, 1, 3].into_iter().enumerate() {
            let last_face = out_f == 3;
            unpack.extend(sync::take(sems.free, Before::UNPACKER));
            let mut words = backend::ConfigWords::new();
            crate::datapath::unpack_src_transposed_config(
                &mut words,
                crate::datapath::flat_descriptor(256),
                src + src_f as u64 * 1024,
                route.formats().1,
            )
            .map_err(|e| shape_error(format!("transpose_kdt config: {e:?}")))?;
            words.set(alu::ALU_ACC_CTRL_Fp32_enabled, 1).unwrap();
            words
                .set(alu::ALU_ACC_CTRL_Zero_Flag_disabled_src, 1)
                .unwrap();
            unpack.extend(crate::datapath::config_program(&words));
            unpack.push(crate::datapath::set_adc_x(
                crate::datapath::Unpacker::SrcA,
                0,
                255,
            ));
            let (u, next) = banks
                .unpack_a(encode::UnpacrRegular::ZERO.multi_context_mode(1))
                .unwrap();
            unpack.push(u);
            unpack.extend(sync::post_after(Unit::Unpacker0, sems.unpacked));

            math.extend(sync::take(sems.unpacked, Before::MATRIX));
            let (m0, next) = next
                .mova2d(
                    encode::Mova2D::ZERO
                        .move8_rows(1)
                        .src_row(0)
                        .dst_row(out_f as u32 * 16),
                )
                .unwrap();
            math.push(m0);
            let (m1, next) = next
                .mova2d(
                    encode::Mova2D::ZERO
                        .move8_rows(1)
                        .src_row(8)
                        .dst_row(out_f as u32 * 16 + 8),
                )
                .unwrap();
            math.push(m1);
            math.push(backend::wait_for_matrix(Before::EVERYTHING).unwrap());
            let (rel, next) = next.release_a().unwrap();
            math.push(rel);
            banks = next;
            math.extend(sync::post_after(
                Unit::Matrix,
                if last_face { sems.computed } else { sems.free },
            ));
        }
        pack.extend(sync::take(sems.computed, Before::PACKER));
        pack_one_tile(&mut pack, dst, 0);
        pack.extend(sync::post_after(Unit::Packer, sems.free));
    }
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());

    let roles = [unpack, math, pack];
    let loops = [Vec::new(), Vec::new(), Vec::new()];
    for t in 0..3 {
        crate::code::check(&loops[t], roles[t].len() as u32)
            .map_err(|e| shape_error(format!("transpose_kdt role {t}: {e}")))?;
    }
    Ok(Step::Kernel {
        roles: Arc::new(roles),
        init,
        mop: Box::new([None; 3]),
        loops: Arc::new(loops),
        half: None,
    })
}

/// Build the 17 `col`-independent kernels for [`delta_blocks_raw`] (memoized once per
/// `(tiles, route, fidelity, arena.end, probing_solve, probing_raw)`).
///
/// [`delta_blocks_raw`]: super::delta_blocks_raw
fn raw_shared_kernels(
    [kt, vt]: [usize; 2],
    route: SrcRoute,
    fidelity: Fidelity,
) -> Result<Arc<Vec<Step>>> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    type Key = ([usize; 2], SrcRoute, Fidelity, u64, bool, bool);
    type Built = (Arc<Vec<Step>>, crate::l1::Planned);
    static MEMO: OnceLock<Mutex<HashMap<Key, Built>>> = OnceLock::new();
    let key = (
        [kt, vt],
        route,
        fidelity,
        crate::l1::arena().end,
        crate::sfpu::solve::probing(),
        probing_raw(),
    );
    let memo = MEMO.get_or_init(Default::default);
    if let Some((k, p)) = memo.lock().unwrap_or_else(|p| p.into_inner()).get(&key) {
        crate::l1::note_planned(*p);
        return Ok(k.clone());
    }
    let before = crate::l1::take_planned();
    let built = (|| -> Result<Vec<Step>> {
        let at =
            plan_raw_slots([kt, vt]).ok_or_else(|| shape_error("a raw job does not fit L1"))?;
        crate::l1::note_planned_top(
            crate::l1::arena().base + raw_tiles_needed([kt, vt]) as u64 * TILE_SLOT,
        );
        let skip_decay = probing_raw();
        let planned_1 = sk::plan_layout(1, sk::Operands::Binary).map_err(shape_error)?;
        let masks = decay_masks_step(
            at.g_scan,
            at.strict,
            at.lower,
            planned_1.sems,
            planned_1.init.clone(),
            skip_decay,
        )?;

        let sfpu_on = |kind: u32, bcast: Broadcast, tiles: usize, a: u64, b: u64, out: u64| {
            let (operands, code) = crate::sfpu::ops::code_for_rows(kind, [0.0, 0.0], bcast, 32)
                .ok_or_else(|| shape_error(format!("no program for kind {kind:#x}")))?;
            let planned = sk::plan_layout(tiles, operands).map_err(shape_error)?;
            let layout = sk::Layout {
                tiles,
                a_at: a,
                b_at: Some(b),
                b_once: bcast == Broadcast::Col,
                b_per: None,
                c_at: None,
                out_at: out,
                sems: planned.sems,
                init: planned.init,
            };
            let (roles, loops) = sk::roles_code(&layout, operands, &code);
            Ok::<_, TensorError>(Step::Kernel {
                roles: Arc::new(roles),
                init: layout.init,
                mop: Box::new([None; 3]),
                loops: Arc::new(loops),
                half: None,
            })
        };

        let kbeta = sfpu_on(
            crate::kind::MUL,
            Broadcast::Col,
            kt,
            at.k_raw,
            at.beta_col,
            at.kbeta,
        )?;
        let rw = sfpu_on(
            crate::kind::MUL,
            Broadcast::Col,
            kt,
            at.kbeta,
            at.grow,
            at.inner.r,
        )?;
        let ru = sfpu_on(
            crate::kind::MUL,
            Broadcast::Col,
            vt,
            at.v_raw,
            at.beta_col,
            at.inner.r + kt as u64 * TILE_SLOT,
        )?;
        let qg = sfpu_on(
            crate::kind::MUL,
            Broadcast::Col,
            kt,
            at.q_raw,
            at.grow,
            at.inner.qg,
        )?;
        let kd_tmp = sfpu_on(
            crate::kind::MUL,
            Broadcast::Col,
            kt,
            at.k_raw,
            at.tail,
            at.kd_tmp,
        )?;

        // `A_raw = kbeta @ k_raw^T`, `P_raw = q_raw @ k_raw^T` (1 matmul kernel, `b_transposed = true`).
        let ap_layout = matmul::plan_layout_in([2, kt, 1], L1Format::Fp32, Staging::Slots)
            .map_err(shape_error)?;
        let ap_outs = vec![
            OutputTile {
                pairs: (0..kt)
                    .map(|kk| (slot(at.kbeta, kk), slot(at.k_raw, kk)))
                    .collect(),
                out: at.a_raw + TILE_DATA,
            },
            OutputTile {
                pairs: (0..kt)
                    .map(|kk| (slot(at.q_raw, kk), slot(at.k_raw, kk)))
                    .collect(),
                out: at.p_raw + TILE_DATA,
            },
        ];
        let (ap_roles, ap_mop) = matmul::matmul_kernel_with(
            &ap_outs,
            ap_layout.sems,
            route.src_formats(),
            fidelity,
            false,
            true,
            LiveRows::All,
        );
        let ap_mm = Step::Kernel {
            roles: Arc::new(ap_roles),
            init: ap_layout.init,
            mop: Box::new(ap_mop),
            loops: Default::default(),
            half: None,
        };

        let mask_a = sfpu_on(
            crate::kind::MUL,
            Broadcast::None,
            1,
            at.a_raw,
            at.strict,
            at.inner.a,
        )?;
        let mask_p = sfpu_on(
            crate::kind::MUL,
            Broadcast::None,
            1,
            at.p_raw,
            at.lower,
            at.inner.p,
        )?;
        let kdt = transpose_kdt_step(
            at.kd_tmp,
            at.inner.kdt,
            kt,
            route,
            planned_1.sems,
            planned_1.init.clone(),
        )?;

        let inner = build_kernels([kt, vt], route, fidelity)?;
        let mut all = vec![masks, kbeta, rw, ru, qg, kd_tmp, ap_mm, mask_a, mask_p, kdt];
        all.extend(inner);
        Ok(all)
    })();
    let p = crate::l1::take_planned();
    crate::l1::note_planned(before);
    crate::l1::note_planned(p);
    let built = Arc::new(built?);
    memo.lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(key, (built.clone(), p));
    Ok(built)
}

/// Build the full per-block kernel sequence for [`delta_blocks_raw`], sharing the 17
/// `col`-independent kernels by `Arc` across all `col` values.
///
/// [`delta_blocks_raw`]: super::delta_blocks_raw
pub(super) fn build_raw_kernels(
    [kt, vt]: [usize; 2],
    col: u32,
    route: SrcRoute,
    fidelity: Fidelity,
) -> Result<Vec<Step>> {
    let at = plan_raw_slots([kt, vt]).ok_or_else(|| shape_error("a raw job does not fit L1"))?;
    let skip_decay = probing_raw();
    let planned_1 = sk::plan_layout(1, sk::Operands::Binary).map_err(shape_error)?;
    let prep_g = prep_g_beta_step(
        at.g_tile,
        at.beta_tile,
        at.beta_col,
        at.g_scan,
        at.grow,
        at.inner.gamma,
        at.tail,
        col,
        planned_1.sems,
        planned_1.init,
        skip_decay,
    )?;
    let shared = raw_shared_kernels([kt, vt], route, fidelity)?;
    let mut all = Vec::with_capacity(1 + shared.len());
    all.push(prep_g);
    all.extend(shared.iter().cloned());
    Ok(all)
}

pub(super) fn raw_kernels(
    tiles: [usize; 2],
    col: u32,
    route: SrcRoute,
    fidelity: Fidelity,
) -> Result<Arc<Vec<Step>>> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    type Key = ([usize; 2], u32, SrcRoute, Fidelity, u64, bool, bool);
    type Built = (Arc<Vec<Step>>, crate::l1::Planned);
    static MEMO: OnceLock<Mutex<HashMap<Key, Built>>> = OnceLock::new();
    let key = (
        tiles,
        col,
        route,
        fidelity,
        crate::l1::arena().end,
        crate::sfpu::solve::probing(),
        probing_raw(),
    );
    let memo = MEMO.get_or_init(Default::default);
    if let Some((k, p)) = memo.lock().unwrap_or_else(|p| p.into_inner()).get(&key) {
        crate::l1::note_planned(*p);
        return Ok(k.clone());
    }
    let before = crate::l1::take_planned();
    let built = build_raw_kernels(tiles, col, route, fidelity);
    let p = crate::l1::take_planned();
    crate::l1::note_planned(before);
    crate::l1::note_planned(p);
    let built = Arc::new(built?);
    memo.lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(key, (built.clone(), p));
    Ok(built)
}
