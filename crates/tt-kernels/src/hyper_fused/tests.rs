use super::norm_kernels::{finish_rms_math, norm_scale_math, write_sum_sq_math};
use super::read_mix::mix_accum_math;
use crate::sfpu::interp::Vector;
use crate::sfpu::kernel::{A_ROW, B_ROW, C_ROW, OUT_ROW};
use crate::sfpu::norm::{self, Statistic};
use crate::sfpu::ops::{kind_sfpu, Broadcast};
use crate::sfpu::{self, LoopPolicy, Program};

fn to_tile(vals: &[f32; 1024]) -> Vec<u32> {
    let mut t = vec![0u32; 1024];
    for r in 0..32 {
        for c in 0..32 {
            let face = (r / 16) * 2 + (c / 16);
            t[face * 256 + (r % 16) * 16 + (c % 16)] = vals[r * 32 + c].to_bits();
        }
    }
    t
}

fn vals(seed: u64) -> [f32; 1024] {
    let special = [
        0.0f32, -0.0, 1.0, -1.0, 0.5, -2.5, 4.0, -3.5, 1e-30, -1e-20, 0.125, 3.25,
    ];
    let mut s = seed | 1;
    std::array::from_fn(|i| {
        if i < special.len() {
            return special[i];
        }
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
    })
}

#[test]
fn write_sum_sq_and_norm_scale_match_unfused_bits() {
    let x0 = to_tile(&vals(1));
    let x1 = to_tile(&vals(2));
    let y0 = to_tile(&vals(3));
    let y1 = to_tile(&vals(4));
    let w_raw = to_tile(&vals(5));
    let scale_row = to_tile(&vals(6));
    let eps = 1e-6f32;

    // Fused Phase 0 across 2 tiles on stream s=2.
    let mut vf = Vector::new();
    let mut bp = Program::with_policy(LoopPolicy::Unrolled);
    bp.broadcast_col(C_ROW, 2);
    vf.put_tile(C_ROW as usize, &w_raw);
    vf.run(&bp.finish()).unwrap();
    vf.put_tile(A_ROW as usize, &x0);
    vf.put_tile(B_ROW as usize, &y0);
    vf.run(&write_sum_sq_math(true, false).expand()).unwrap();
    let f_xn0 = vf.tile(OUT_ROW as usize);
    vf.put_tile(A_ROW as usize, &x1);
    vf.put_tile(B_ROW as usize, &y1);
    vf.run(&write_sum_sq_math(false, false).expand()).unwrap();
    let f_xn1 = vf.tile(OUT_ROW as usize);
    vf.run(&finish_rms_math(64, eps, 32).expand()).unwrap();
    let f_rms = vf.tile(OUT_ROW as usize);

    // Unfused oracle: MUL + ADD + norm::math.
    let (_, mul_code) = sfpu::ops::code_for(crate::kind::MUL, [0.0; 2], Broadcast::None).unwrap();
    let (_, add_code) = sfpu::ops::code_for(crate::kind::ADD, [0.0; 2], Broadcast::None).unwrap();
    let mul_ins = mul_code.expand();
    let add_ins = add_code.expand();
    let mut wb = Vector::new();
    wb.put_tile(0, &w_raw);
    let mut bpw = Program::with_policy(LoopPolicy::Unrolled);
    bpw.broadcast_col(0, 2);
    wb.run(&bpw.finish()).unwrap();
    let w_bcast = wb.tile(0);

    let run_write = |x: &[u32], y: &[u32]| {
        let mut v = Vector::new();
        v.put_tile(A_ROW as usize, y);
        v.put_tile(B_ROW as usize, &w_bcast);
        v.run(&mul_ins).unwrap();
        let prod = v.tile(OUT_ROW as usize);
        v.put_tile(A_ROW as usize, x);
        v.put_tile(B_ROW as usize, &prod);
        v.run(&add_ins).unwrap();
        v.tile(OUT_ROW as usize)
    };
    let o_xn0 = run_write(&x0, &y0);
    let o_xn1 = run_write(&x1, &y1);
    assert_eq!(f_xn0, o_xn0, "x_next tile 0 mismatch");
    assert_eq!(f_xn1, o_xn1, "x_next tile 1 mismatch");

    let (sq, fin) = norm::math_of(2, 32, Statistic::Rms { eps }, 32);
    let mut vr = Vector::new();
    vr.put_tile(A_ROW as usize, &o_xn0);
    vr.run(&sq[0]).unwrap();
    vr.put_tile(A_ROW as usize, &o_xn1);
    vr.run(&sq[1]).unwrap();
    vr.run(&fin).unwrap();
    let o_rms = vr.tile(OUT_ROW as usize);
    assert_eq!(f_rms, o_rms, "rms stat mismatch");

    // Fused Phase 1 vs DIV(Col) + MUL(Row).
    let mut vp = Vector::new();
    vp.put_tile(A_ROW as usize, &f_xn0);
    vp.put_tile(C_ROW as usize, &f_rms);
    for r in 0..4 {
        vp.dst[(B_ROW + r) as usize] = std::array::from_fn(|c| scale_row[c]);
        vp.dst[(B_ROW + 4 + r) as usize] = std::array::from_fn(|c| scale_row[256 + c]);
    }
    let mut bp0 = Program::with_policy(LoopPolicy::Unrolled);
    bp0.broadcast_col0(C_ROW);
    vp.run(&bp0.finish()).unwrap();
    vp.run(&norm_scale_math(false).expand()).unwrap();
    let f_out = vp.tile(OUT_ROW as usize);

    let (_, div_code) = sfpu::ops::code_for(kind_sfpu::DIV, [0.0; 2], Broadcast::Col).unwrap();
    let (_, mulr_code) = sfpu::ops::code_for(crate::kind::MUL, [0.0; 2], Broadcast::Row).unwrap();
    let mut vo = Vector::new();
    vo.put_tile(A_ROW as usize, &o_xn0);
    vo.put_tile(B_ROW as usize, &o_rms);
    vo.run(&div_code.expand()).unwrap();
    let quot = vo.tile(OUT_ROW as usize);
    vo.put_tile(A_ROW as usize, &quot);
    for r in 0..4 {
        vo.dst[(B_ROW + r) as usize] = std::array::from_fn(|c| scale_row[c]);
        vo.dst[(B_ROW + 4 + r) as usize] = std::array::from_fn(|c| scale_row[256 + c]);
    }
    vo.run(&mulr_code.expand()).unwrap();
    assert_eq!(
        f_out,
        vo.tile(OUT_ROW as usize),
        "Phase 1 norm*scale mismatch"
    );
}

#[test]
fn mix_accum_matches_unfused_bits() {
    let a = to_tile(&vals(11));
    let b = to_tile(&vals(12));
    let prev = to_tile(&vals(13));
    let inv = 0.25f32;

    let mut vf = Vector::new();
    vf.put_tile(A_ROW as usize, &a);
    vf.put_tile(B_ROW as usize, &b);
    vf.put_tile(C_ROW as usize, &prev);
    vf.run(&mix_accum_math(true, Some(inv), false, false).expand())
        .unwrap();
    let got = vf.tile(OUT_ROW as usize);

    let (_, sig) = sfpu::ops::code_for(kind_sfpu::SIGMOID, [0.0; 2], Broadcast::None).unwrap();
    let (_, mul) = sfpu::ops::code_for(crate::kind::MUL, [0.0; 2], Broadcast::None).unwrap();
    let (_, add) = sfpu::ops::code_for(crate::kind::ADD, [0.0; 2], Broadcast::None).unwrap();
    let (_, ms) =
        sfpu::ops::code_for(crate::kind::MUL_SCALAR, [inv, 0.0], Broadcast::None).unwrap();
    let mut vo = Vector::new();
    vo.put_tile(A_ROW as usize, &a);
    vo.run(&sig.expand()).unwrap();
    let sa = vo.tile(OUT_ROW as usize);
    vo.put_tile(A_ROW as usize, &sa);
    vo.put_tile(B_ROW as usize, &b);
    vo.run(&mul.expand()).unwrap();
    let prod = vo.tile(OUT_ROW as usize);
    vo.put_tile(A_ROW as usize, &prev);
    vo.put_tile(B_ROW as usize, &prod);
    vo.run(&add.expand()).unwrap();
    let sum = vo.tile(OUT_ROW as usize);
    vo.put_tile(A_ROW as usize, &sum);
    vo.run(&ms.expand()).unwrap();
    assert_eq!(got, vo.tile(OUT_ROW as usize), "mix_accum mismatch");
}
