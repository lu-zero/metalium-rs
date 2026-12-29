//! The kernels of the grouped norm: the sum of squares, then the scale.

use tt_isa::backend::{self, set_gpr, Before};
use tt_isa::dm::{TILE_DATA, TILE_SLOT};
use tt_isa::isa::Instruction;
use tt_isa::sync::{self, Unit};

use super::{
    ACC_ROW, A_GPR, B_FACE1_GPR, B_GPR, C_GPR, OUT_GPR, PACK_STRIDE_GPR, UNPACK_STRIDE_GPR,
};
use crate::code::Loop;
use crate::datapath::{
    pack_dest_units, pack_tile_from_dst_gpr_as, state_id, tile_base_units, unpack_datums_to_dst_gpr,
};
use crate::sfpu::kernel::{bias_row, SfpuSemaphores, A_ROW, B_ROW, C_ROW, OUT_ROW};
use crate::sfpu::norm::{self, Statistic};
use crate::sfpu::ops::kind_sfpu;
use crate::sfpu::reduce::{self, Axis, ReduceOp};
use crate::sfpu::{self, Format, LReg, LoopPolicy, Program};
use crate::tensor::{Result, TensorError};

/// Phase 0 math for one tile: `x_next = A + B * C` stored at `OUT_ROW`, and `sum_sq` accumulated
/// into `ACC_ROW` in exact tile order (`first` overwrites `ACC_ROW`, later tiles add).
pub(crate) fn write_sum_sq_math(first: bool, skip_w: bool) -> crate::code::Code {
    let mut p = Program::new();
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Fp32, A_ROW + o);
        p.load(LReg::L1, Format::Fp32, B_ROW + o);
        if !skip_w {
            p.load(LReg::L2, Format::Fp32, C_ROW + o);
            p.mul(LReg::L1, LReg::L2, LReg::L1);
        }
        p.add(LReg::L0, LReg::L1, LReg::L2);
        p.store(LReg::L2, Format::Fp32, OUT_ROW + o);
        p.mul(LReg::L2, LReg::L2, LReg::L3);
        if first {
            p.store(LReg::L3, Format::Fp32, ACC_ROW + o);
        } else {
            p.load(LReg::L4, Format::Fp32, ACC_ROW + o);
            p.add(LReg::L4, LReg::L3, LReg::L4);
            p.store(LReg::L4, Format::Fp32, ACC_ROW + o);
        }
    });
    p.finish_code()
}

/// Phase 0 final reduction: copies `ACC_ROW` to `OUT_ROW`, folds across columns, and computes
/// `sqrt(sum / h_cols + eps)` in exact `rms_norm_grouped` order.
pub(crate) fn finish_rms_math(h_cols: usize, eps: f32, live_rows: u32) -> crate::code::Code {
    let mut cp = Program::new();
    cp.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Int32, ACC_ROW + o);
        p.store(LReg::L0, Format::Int32, OUT_ROW + o);
    });
    let mut ins = cp.finish_code().expand();
    ins.extend(reduce::finish_rows(ReduceOp::Sum, Axis::Cols, live_rows));
    ins.extend(norm::statistic_of(
        h_cols,
        Statistic::Rms { eps },
        live_rows,
    ));
    crate::code::Code::plain(ins)
}

/// Phase 1 math for one tile: `OUT = (A / C) * row_broadcast(B)`, matching
/// `ops::code_for(DIV, Broadcast::Col)` followed by `ops::code_for(MUL, Broadcast::Row)` bit for bit.
pub(crate) fn norm_scale_math(skip_scale: bool) -> crate::code::Code {
    let mut div_p = Program::new();
    sfpu::ops::binary_constants(&mut div_p, kind_sfpu::DIV, [0.0; 2]);
    div_p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Fp32, A_ROW + o);
        p.load(LReg::L1, Format::Fp32, C_ROW + o);
        sfpu::ops::scale_large_divisor(p, LReg::L0, LReg::L1, LReg::L3, LReg::L4);
        p.recip(LReg::L1, LReg::L2, LReg::L3, LReg::L4, LReg::L6);
        sfpu::ops::divide(
            p,
            LReg::L0,
            LReg::L1,
            LReg::L2,
            LReg::L5,
            LReg::L3,
            LReg::L4,
            LReg::L7,
        );
        p.store(LReg::L5, Format::Fp32, OUT_ROW + o);
    });
    let code = div_p.finish_code();
    if skip_scale {
        return code;
    }
    let mut mul_p = Program::with_policy(LoopPolicy::Unrolled);
    mul_p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Fp32, OUT_ROW + o);
        p.load(LReg::L1, Format::Fp32, bias_row(o / 4) + (o & 2));
        p.mul(LReg::L0, LReg::L1, LReg::L2);
        p.store(LReg::L2, Format::Fp32, OUT_ROW + o);
    });
    code.then(mul_p.finish_code())
}

/// The residual write a Phase 0 strip makes before it sums: `y`'s tiles, the weights' tile and the
/// weight column (the stream).
#[derive(Copy, Clone, Debug)]
pub(super) struct Inject {
    pub(super) y_at: u64,
    pub(super) w_at: u64,
    pub(super) stream: u32,
}

/// Phase 0 math for one tile of a norm alone (no [`Inject`]): `A`'s squares accumulated into
/// `ACC_ROW` as [`write_sum_sq_math`] accumulates `x_next`'s.
pub(crate) fn sum_sq_math(first: bool) -> crate::code::Code {
    let mut p = Program::new();
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L2, Format::Fp32, A_ROW + o);
        p.mul(LReg::L2, LReg::L2, LReg::L3);
        if !first {
            p.load(LReg::L4, Format::Fp32, ACC_ROW + o);
            p.add(LReg::L4, LReg::L3, LReg::L3);
        }
        p.store(LReg::L3, Format::Fp32, ACC_ROW + o);
    });
    p.finish_code()
}

/// Roles for Phase 0 strip (`cols` tiles at `x_at`, the row's sum started where `first_strip` and
/// `stat_at` made from it when `finalize`). With `inject` the strip's tiles are `x + w y`, packed
/// back where `x` lay; without, `x`'s own, and only the statistic is packed.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(super) fn phase0_roles(
    x_at: u64,
    inject: Option<Inject>,
    stat_at: u64,
    cols: usize,
    first_strip: bool,
    finalize: Option<(usize, f32, u32)>,
    sems: SfpuSemaphores,
    skip_w: bool,
) -> Result<([Vec<Instruction>; 3], [Vec<Loop>; 3])> {
    let stride = tile_base_units(TILE_SLOT);
    let back = |u: u32| u.checked_sub(stride).expect("slot below arena");
    let set = |p: &mut Vec<Instruction>, gpr: u32, v: u32| p.extend(set_gpr(gpr, v).unwrap());

    let mut unpack = crate::datapath::thread_config();
    unpack.extend(crate::datapath::clear_unpacker0_adcs());
    let mut words = backend::ConfigWords::new();
    crate::datapath::tile_unpack_config(&mut words, x_at);
    unpack.extend(crate::datapath::config_program(&words));
    set(&mut unpack, UNPACK_STRIDE_GPR, stride);
    set(&mut unpack, A_GPR, back(tile_base_units(x_at)));
    if let Some(i) = &inject {
        set(&mut unpack, B_GPR, back(tile_base_units(i.y_at)));
        set(&mut unpack, C_GPR, tile_base_units(i.w_at));
    }
    let tile_in = |unpack: &mut Vec<Instruction>| {
        unpack.extend(unpack_datums_to_dst_gpr(
            A_GPR,
            Some(UNPACK_STRIDE_GPR),
            crate::datapath::TILE_DATUMS,
            A_ROW,
        ));
        if inject.is_some() {
            unpack.extend(unpack_datums_to_dst_gpr(
                B_GPR,
                Some(UNPACK_STRIDE_GPR),
                crate::datapath::TILE_DATUMS,
                B_ROW,
            ));
        }
        unpack.extend(sync::post_after(Unit::Unpacker0, sems.unpacked));
    };

    let mut unpack_loops = Vec::new();
    // Tile 0 (if `first_strip`, unpack `w_at` once into `C_ROW`).
    unpack.extend(sync::take(sems.free, Before::UNPACKER));
    if first_strip && inject.is_some() {
        unpack.extend(unpack_datums_to_dst_gpr(
            C_GPR,
            None,
            crate::datapath::TILE_DATUMS,
            C_ROW,
        ));
    }
    tile_in(&mut unpack);
    if cols > 1 {
        let blk = unpack.len() as u32;
        unpack.extend(sync::take(sems.free, Before::UNPACKER));
        tile_in(&mut unpack);
        unpack_loops.push(Loop {
            start: blk,
            len: unpack.len() as u32 - blk,
            count: (cols - 1) as u32,
        });
    }
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());

    let mut math = vec![state_id()];
    let mut math_loops = Vec::new();
    let body = |first: bool| match inject {
        Some(_) => write_sum_sq_math(first, skip_w),
        None => sum_sq_math(first),
    };
    let (body_first, body_next) = (body(true), body(false));
    // What a tile's sum ends in: its result to pack, or `Dst` free again (nothing to pack).
    let done = match inject {
        Some(_) => sems.computed,
        None => sems.free,
    };

    // Tile 0.
    math.extend(sync::take(sems.unpacked, Before::SFPU));
    if let (true, Some(i)) = (first_strip, &inject) {
        let mut bp = Program::with_policy(LoopPolicy::Unrolled);
        bp.broadcast_col(C_ROW, i.stream);
        math.extend(bp.finish());
    }
    let b0 = if first_strip { &body_first } else { &body_next };
    let at0 = math.len() as u32;
    math.extend_from_slice(&b0.ins);
    math_loops.extend(b0.loops.iter().map(|l| Loop {
        start: l.start + at0,
        ..*l
    }));
    math.extend(sync::post_after(Unit::Sfpu, done));

    if cols > 1 {
        let blk = math.len() as u32;
        math.extend(sync::take(sems.unpacked, Before::SFPU));
        let at = math.len() as u32;
        math.extend_from_slice(&body_next.ins);
        math.extend(sync::post_after(Unit::Sfpu, done));
        math_loops.push(Loop {
            start: blk,
            len: math.len() as u32 - blk,
            count: (cols - 1) as u32,
        });
        math_loops.extend(body_next.loops.iter().map(|l| Loop {
            start: l.start + at,
            ..*l
        }));
    }

    if let Some((h_cols, eps, live_rows)) = finalize {
        let fin = finish_rms_math(h_cols, eps, live_rows);
        math.extend(sync::take(sems.free, Before::SFPU));
        let at = math.len() as u32;
        math.extend_from_slice(&fin.ins);
        math_loops.extend(fin.loops.iter().map(|l| Loop {
            start: l.start + at,
            ..*l
        }));
        math.extend(sync::post_after(Unit::Sfpu, sems.computed));
    }

    let mut pack = vec![state_id()];
    let mut pack_loops = Vec::new();
    if inject.is_some() {
        set(&mut pack, PACK_STRIDE_GPR, stride);
        set(&mut pack, OUT_GPR, back(pack_dest_units(x_at + TILE_DATA)));
        let p_blk = pack.len() as u32;
        pack.extend(sync::take(sems.computed, Before::PACKER));
        pack.extend(pack_tile_from_dst_gpr_as(
            OUT_GPR,
            Some(PACK_STRIDE_GPR),
            OUT_ROW,
            tt_isa::tile::L1Format::Fp32,
        ));
        pack.extend(sync::post_after(Unit::Packer, sems.free));
        pack_loops.push(Loop {
            start: p_blk,
            len: pack.len() as u32 - p_blk,
            count: cols as u32,
        });
    }
    if finalize.is_some() {
        set(&mut pack, OUT_GPR, pack_dest_units(stat_at + TILE_DATA));
        pack.extend(sync::take(sems.computed, Before::PACKER));
        pack.extend(pack_tile_from_dst_gpr_as(
            OUT_GPR,
            None,
            OUT_ROW,
            tt_isa::tile::L1Format::Fp32,
        ));
        pack.extend(sync::post_after(Unit::Packer, sems.free));
    }
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());

    let code = [unpack, math, pack];
    let loops = [unpack_loops, math_loops, pack_loops];
    for t in 0..3 {
        crate::code::check(&loops[t], code[t].len() as u32)
            .map_err(|e| TensorError::Shape(format!("hyper_write_norm p0 role {t}: {e}")))?;
    }
    Ok((code, loops))
}

/// Roles for Phase 1 strip: `(x_buf / broadcast_col0(stat_slot)) * row_broadcast(scale)` -> `out_at`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(super) fn phase1_roles(
    x_at: u64,
    scale_at: u64,
    stat_at: u64,
    out_at: u64,
    cols: usize,
    sems: SfpuSemaphores,
    skip_scale: bool,
) -> Result<([Vec<Instruction>; 3], [Vec<Loop>; 3])> {
    let stride = tile_base_units(TILE_SLOT);
    let back = |u: u32| u.checked_sub(stride).expect("slot below arena");
    let set = |p: &mut Vec<Instruction>, gpr: u32, v: u32| p.extend(set_gpr(gpr, v).unwrap());

    let mut unpack = crate::datapath::thread_config();
    unpack.extend(crate::datapath::clear_unpacker0_adcs());
    let mut words = backend::ConfigWords::new();
    crate::datapath::tile_unpack_config(&mut words, x_at);
    unpack.extend(crate::datapath::config_program(&words));
    set(&mut unpack, UNPACK_STRIDE_GPR, stride);
    set(&mut unpack, A_GPR, back(tile_base_units(x_at)));
    set(&mut unpack, B_GPR, back(tile_base_units(scale_at)));
    set(
        &mut unpack,
        B_FACE1_GPR,
        back(tile_base_units(scale_at + 4 * 256)),
    );
    set(&mut unpack, C_GPR, tile_base_units(stat_at));

    let unpack_scale = |u: &mut Vec<Instruction>| {
        for (face, gpr) in [(0, B_GPR), (1, B_FACE1_GPR)] {
            for r in 0..4 {
                let step = if r == 0 {
                    Some(UNPACK_STRIDE_GPR)
                } else {
                    None
                };
                u.extend(unpack_datums_to_dst_gpr(
                    gpr,
                    step,
                    16,
                    B_ROW + 4 * face + r,
                ));
            }
        }
    };

    // Tile 0 unpacks `stat_at` once into `C_ROW`.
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
    unpack_scale(&mut unpack);
    unpack.extend(sync::post_after(Unit::Unpacker0, sems.unpacked));

    let mut unpack_loops = Vec::new();
    if cols > 1 {
        let blk = unpack.len() as u32;
        unpack.extend(sync::take(sems.free, Before::UNPACKER));
        unpack.extend(unpack_datums_to_dst_gpr(
            A_GPR,
            Some(UNPACK_STRIDE_GPR),
            crate::datapath::TILE_DATUMS,
            A_ROW,
        ));
        unpack_scale(&mut unpack);
        unpack.extend(sync::post_after(Unit::Unpacker0, sems.unpacked));
        unpack_loops.push(Loop {
            start: blk,
            len: unpack.len() as u32 - blk,
            count: (cols - 1) as u32,
        });
    }
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());

    let body = norm_scale_math(skip_scale);
    let mut math = vec![state_id()];
    let mut math_loops = Vec::new();
    math.extend(sync::take(sems.unpacked, Before::SFPU));
    let mut bp = Program::with_policy(LoopPolicy::Unrolled);
    bp.broadcast_col0(C_ROW);
    math.extend(bp.finish());
    let at0 = math.len() as u32;
    math.extend_from_slice(&body.ins);
    math_loops.extend(body.loops.iter().map(|l| Loop {
        start: l.start + at0,
        ..*l
    }));
    math.extend(sync::post_after(Unit::Sfpu, sems.computed));
    if cols > 1 {
        let blk = math.len() as u32;
        math.extend(sync::take(sems.unpacked, Before::SFPU));
        let at = math.len() as u32;
        math.extend_from_slice(&body.ins);
        math.extend(sync::post_after(Unit::Sfpu, sems.computed));
        math_loops.push(Loop {
            start: blk,
            len: math.len() as u32 - blk,
            count: (cols - 1) as u32,
        });
        math_loops.extend(body.loops.iter().map(|l| Loop {
            start: l.start + at,
            ..*l
        }));
    }

    let mut pack = vec![state_id()];
    set(&mut pack, PACK_STRIDE_GPR, stride);
    set(
        &mut pack,
        OUT_GPR,
        back(pack_dest_units(out_at + TILE_DATA)),
    );
    let p_blk = pack.len() as u32;
    pack.extend(sync::take(sems.computed, Before::PACKER));
    pack.extend(pack_tile_from_dst_gpr_as(
        OUT_GPR,
        Some(PACK_STRIDE_GPR),
        OUT_ROW,
        tt_isa::tile::L1Format::Fp32,
    ));
    pack.extend(sync::post_after(Unit::Packer, sems.free));
    let pack_loops = vec![Loop {
        start: p_blk,
        len: pack.len() as u32 - p_blk,
        count: cols as u32,
    }];
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());

    let code = [unpack, math, pack];
    let loops = [unpack_loops, math_loops, pack_loops];
    for t in 0..3 {
        crate::code::check(&loops[t], code[t].len() as u32)
            .map_err(|e| TensorError::Shape(format!("hyper_write_norm p1 role {t}: {e}")))?;
    }
    Ok((code, loops))
}
