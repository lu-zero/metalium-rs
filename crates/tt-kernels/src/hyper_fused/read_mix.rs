//! The hyper-connection's read: the streams gated and averaged.

use std::collections::HashMap;
use std::sync::Arc;

use tt_isa::backend::{self, set_gpr, Before};
use tt_isa::dm::{record, TILE_DATA, TILE_SLOT};
use tt_isa::isa::Instruction;
use tt_isa::sync::{self, Unit};

use super::{
    read_run, write_tiles, ReadMixWork, A_GPR, B_GPR, C_GPR, OUT_GPR, PACK_STRIDE_GPR,
    READ_MIX_PROBE, UNPACK_STRIDE_GPR,
};
use crate::code::Loop;
use crate::datapath::{
    pack_dest_units, pack_tile_from_dst_gpr_as, state_id, tile_base_units, unpack_datums_to_dst_gpr,
};
use crate::graph::OpDesc;
use crate::l1::{Placed, Requirements};
use crate::matmul::{self, Fidelity, LiveRows, MatmulSemaphores, Out, PackLayout, SrcRoute};
use crate::sfpu::kernel::{SfpuSemaphores, A_ROW, B_ROW, C_ROW, OUT_ROW, SPILL_ROW};
use crate::sfpu::{self, Format, LReg, Program};
use crate::tensor::{self, DramAlloc, DramTensor, Elem, Job, Layout, Result, Step, TensorError};

/// Math program for [`hyper_read_mix`] accumulation:
/// `g = sigmoid(A) * B` (+ `C` if `add_prev`, * `inv_s` if `Some(inv_s)`).
pub(crate) fn mix_accum_math(
    add_prev: bool,
    inv_s: Option<f32>,
    skip_sigmoid: bool,
    drop_this: bool,
) -> crate::code::Code {
    let mut p = Program::new();
    p.for_each_row_group(64, |p, o| {
        if drop_this {
            if add_prev {
                p.load(LReg::L2, Format::Fp32, C_ROW + o);
            } else {
                p.loadi_bits(LReg::L2, 0);
            }
        } else {
            p.load(LReg::L0, Format::Fp32, A_ROW + o);
            if skip_sigmoid {
                p.load(LReg::L1, Format::Fp32, B_ROW + o);
                p.mul(LReg::L0, LReg::L1, LReg::L2);
            } else {
                sfpu::ops::sigmoid_program(p, SPILL_ROW + o);
                p.load(LReg::L1, Format::Fp32, B_ROW + o);
                p.mul(LReg::L7, LReg::L1, LReg::L2);
            }
            if add_prev {
                p.load(LReg::L0, Format::Fp32, C_ROW + o);
                p.add(LReg::L0, LReg::L2, LReg::L2);
            }
        }
        if let Some(inv) = inv_s {
            p.loadi(LReg::L3, inv);
            p.mul(LReg::L2, LReg::L3, LReg::L2);
        }
        p.store(LReg::L2, Format::Fp32, OUT_ROW + o);
    });
    p.finish_code()
}

/// Roles for [`hyper_read_mix`] SFPU accumulation step.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn mix_accum_roles(
    logits_at: u64,
    xn_at: u64,
    acc_at: u64,
    cols: usize,
    add_prev: bool,
    inv_s: Option<f32>,
    sems: SfpuSemaphores,
    skip_sigmoid: bool,
    drop_this: bool,
) -> Result<([Vec<Instruction>; 3], [Vec<Loop>; 3])> {
    let stride = tile_base_units(TILE_SLOT);
    let back = |u: u32| u.checked_sub(stride).expect("slot below arena");
    let set = |p: &mut Vec<Instruction>, gpr: u32, v: u32| p.extend(set_gpr(gpr, v).unwrap());

    let mut unpack = crate::datapath::thread_config();
    unpack.extend(crate::datapath::clear_unpacker0_adcs());
    let mut words = backend::ConfigWords::new();
    crate::datapath::tile_unpack_config(&mut words, logits_at);
    unpack.extend(crate::datapath::config_program(&words));
    set(&mut unpack, UNPACK_STRIDE_GPR, stride);
    set(&mut unpack, A_GPR, back(tile_base_units(logits_at)));
    set(&mut unpack, B_GPR, back(tile_base_units(xn_at)));
    if add_prev {
        set(&mut unpack, C_GPR, back(tile_base_units(acc_at)));
    }
    let u_blk = unpack.len() as u32;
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
    if add_prev {
        unpack.extend(unpack_datums_to_dst_gpr(
            C_GPR,
            Some(UNPACK_STRIDE_GPR),
            crate::datapath::TILE_DATUMS,
            C_ROW,
        ));
    }
    unpack.extend(sync::post_after(Unit::Unpacker0, sems.unpacked));
    let unpack_loops = vec![Loop {
        start: u_blk,
        len: unpack.len() as u32 - u_blk,
        count: cols as u32,
    }];
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());

    let body = mix_accum_math(add_prev, inv_s, skip_sigmoid, drop_this);
    let mut math = vec![state_id()];
    let mut math_loops = Vec::new();
    let m_blk = math.len() as u32;
    math.extend(sync::take(sems.unpacked, Before::SFPU));
    let at = math.len() as u32;
    math.extend_from_slice(&body.ins);
    math.extend(sync::post_after(Unit::Sfpu, sems.computed));
    math_loops.push(Loop {
        start: m_blk,
        len: math.len() as u32 - m_blk,
        count: cols as u32,
    });
    math_loops.extend(body.loops.iter().map(|l| Loop {
        start: l.start + at,
        ..*l
    }));

    let mut pack = vec![state_id()];
    set(&mut pack, PACK_STRIDE_GPR, stride);
    set(
        &mut pack,
        OUT_GPR,
        back(pack_dest_units(acc_at + TILE_DATA)),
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
            .map_err(|e| TensorError::Shape(format!("hyper_read_mix sfpu role {t}: {e}")))?;
    }
    Ok((code, loops))
}

/// Fused L1-resident `mixed = mean_s(sigmoid(m_low @ W_up_s) * xn_s)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn hyper_read_mix(
    alloc: &mut DramAlloc,
    m_low: &DramTensor,
    w_up: &DramTensor,
    xn: &DramTensor,
    streams: usize,
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
) -> Result<ReadMixWork> {
    let b_edge = route.packed_b().map_or(Elem::F32, Elem::Packed);
    m_low.expect("hyper_read_mix m_low", Elem::F32)?;
    w_up.expect("hyper_read_mix w_up", b_edge)?;
    xn.expect("hyper_read_mix xn", Elem::F32)?;

    if route.packed_a().is_some() {
        return Err(TensorError::Shape(
            "hyper_read_mix expects F32 m_low input".into(),
        ));
    }
    let (t_rows, r_cols) = (m_low.rows, m_low.cols);
    let width = xn.cols;
    if streams == 0
        || width == 0
        || width % streams != 0
        || (width / streams) % 32 != 0
        || r_cols == 0
        || r_cols % 32 != 0
        || xn.rows != t_rows
        || w_up.rows != r_cols
        || w_up.cols != width
    {
        return Err(TensorError::Shape(format!(
            "hyper_read_mix shape mismatch: m=[{t_rows},{r_cols}] w_up=[{},{}] xn=[{},{}] S={streams}",
            w_up.rows, w_up.cols, xn.rows, xn.cols
        )));
    }
    let h_cols = width / streams;
    let ht = h_cols / 32;
    let rt = r_cols / 32;
    let mt = t_rows.div_ceil(32);
    let b_slot = route.b_slot();
    let up_by_col = w_up.placement.layout() == Layout::ByColumn;

    let arena = crate::l1::arena();
    let fixed = rt as u64 * TILE_SLOT + 512;
    let per_col = streams as u64 * rt as u64 * b_slot + 3 * TILE_SLOT;
    // Choose largest power-of-2 `bw` in `1..=ht.min(4)` fitting L1 and program cache.
    let mut cand_bw = 1usize << ht.min(4).ilog2();
    let bw = loop {
        let room_ok = fixed + cand_bw as u64 * per_col <= arena.len();
        let cache_ok = if room_ok {
            let dummy = MatmulSemaphores {
                ready: tt_isa::sync::Semaphore::new(0).unwrap(),
                free: tt_isa::sync::Semaphore::new(1).unwrap(),
            };
            let outs: Vec<matmul::OutputTile> = (0..cand_bw)
                .map(|j| matmul::OutputTile {
                    pairs: (0..rt)
                        .map(|kk| (arena.base, arena.base + (j * rt + kk) as u64 * b_slot))
                        .collect(),
                    out: arena.base + j as u64 * TILE_SLOT + TILE_DATA,
                })
                .collect();
            let (roles, _) = matmul::matmul_kernel_as(
                &outs,
                dummy,
                route.src_formats(),
                fidelity,
                false,
                false,
                LiveRows::All,
                Out::Fp32,
                PackLayout::Tiles,
            );
            roles
                .iter()
                .all(|p| p.is_empty() || crate::program_cache::admitted(p.len()))
        } else {
            false
        };
        if room_ok && cache_ok {
            break cand_bw;
        }
        if cand_bw == 1 {
            return Err(TensorError::Shape(format!(
                "hyper_read_mix: H={h_cols} R={r_cols} S={streams} does not fit {}-byte arena/cache",
                arena.len()
            )));
        }
        cand_bw /= 2;
    };

    let mut req = Requirements::new(3);
    let w_r = req.scratch(
        "hc_rm w_buf",
        streams as u64 * rt as u64 * bw as u64 * b_slot,
        64,
        0..3,
    );
    let m_r = req.scratch("hc_rm m_buf", rt as u64 * TILE_SLOT, 64, 1..3);
    let log_r = req.scratch("hc_rm logits", bw as u64 * TILE_SLOT, 64, 1..3);
    let xn_r = req.scratch("hc_rm xn_buf", bw as u64 * TILE_SLOT, 64, 2..3);
    let acc_r = req.scratch("hc_rm acc_buf", bw as u64 * TILE_SLOT, 64, 2..3);
    let mm_sems_r = MatmulSemaphores::declare(&mut req, 1..3);
    let sf_u = req.semaphore("hc_rm sf unpacked", 0, 1..3);
    let sf_c = req.semaphore("hc_rm sf computed", 0, 1..3);
    let sf_f = req.semaphore("hc_rm sf free", 1, 1..3);

    let plan = req
        .plan(arena)
        .map_err(|e| TensorError::Shape(format!("hyper_read_mix L1 plan: {e}")))?;
    let w_buf = plan.addr(w_r);
    let m_buf = plan.addr(m_r);
    let logits_buf = plan.addr(log_r);
    let xn_buf = plan.addr(xn_r);
    let acc_buf = plan.addr(acc_r);
    let mm_sems = MatmulSemaphores::planned(&plan, mm_sems_r);
    let mm_init = vec![(mm_sems.ready, 0, 15), (mm_sems.free, 1, 15)];
    let sf_sems = SfpuSemaphores {
        unpacked: plan.semaphore(sf_u),
        computed: plan.semaphore(sf_c),
        free: plan.semaphore(sf_f),
    };
    let sf_init = vec![
        (sf_sems.unpacked, 0, 15),
        (sf_sems.computed, 0, 15),
        (sf_sems.free, 1, 15),
    ];
    let _ = Placed::new(Arc::new(req), plan, 0);

    let probe = READ_MIX_PROBE.load(std::sync::atomic::Ordering::Relaxed);
    let skip_sigmoid = probe & 1 != 0;
    let drop_last = probe & 2 != 0;
    let inv_s = 1.0f32 / streams as f32;

    // Partition columns into blocks of width `<= bw`, and rows into `row_groups` to fill `units`.
    let mut col_ranges = Vec::new();
    let mut j0 = 0;
    while j0 < ht {
        let cols = bw.min(ht - j0);
        col_ranges.push((j0, cols));
        j0 += cols;
    }
    let col_blocks = col_ranges.len();
    let units = units.max(1);
    let row_groups = (units / col_blocks).clamp(1, mt);
    let total_jobs = col_blocks * row_groups;
    let active_units = units.min(total_jobs);
    let mut per_unit: Vec<Job> = vec![Vec::new(); active_units];

    let out = DramTensor::alloc_elem(alloc, t_rows, h_cols, Elem::F32)?;
    let dummy_a = DramTensor {
        placement: m_low.placement.clone(),
        rows: 32,
        cols: r_cols,
        elem: Elem::F32,
        pad: std::cell::Cell::new(tensor::Pad::Zero),
    };
    let a_fmt = tt_isa::tile::L1Format::Fp32;
    let b_fmt = route
        .packed_b()
        .map_or(tt_isa::tile::L1Format::Fp32, |f| f.l1());
    let g_flags = record::GATHER_A_RESIDENT
        | ((rt as u32) << 8)
        | record::gather_a_format(a_fmt).expect("supported A format")
        | record::gather_b_format(b_fmt).expect("supported B format");
    let mut ra = dummy_a.tensor_ref();
    ra.first = 0;
    let ra_enc = ra.encode();
    let mut rb_enc = w_up.tensor_ref().encode();
    if up_by_col {
        rb_enc[0][4] |= record::REF_L1_BY_COLUMN;
    }

    // Pre-build matmul & SFPU kernels keyed by `(cols, s)` / `(cols, add_prev, is_last)`.
    let mut mm_cache = HashMap::new();
    let mut sf_cache = HashMap::new();
    for &(j0, cols) in &col_ranges {
        let _ = j0;
        for s in 0..streams {
            mm_cache.entry((cols, s)).or_insert_with(|| {
                let w_s = w_buf + (s * rt * cols) as u64 * b_slot;
                let outs: Vec<matmul::OutputTile> = (0..cols)
                    .map(|j| matmul::OutputTile {
                        pairs: (0..rt)
                            .map(|kk| {
                                let b_idx = if up_by_col {
                                    j * rt + kk
                                } else {
                                    kk * cols + j
                                };
                                (m_buf + kk as u64 * TILE_SLOT, w_s + b_idx as u64 * b_slot)
                            })
                            .collect(),
                        out: logits_buf + j as u64 * TILE_SLOT + TILE_DATA,
                    })
                    .collect();
                let (roles, mop) = matmul::matmul_kernel_as(
                    &outs,
                    mm_sems,
                    route.src_formats(),
                    fidelity,
                    false,
                    false,
                    LiveRows::All,
                    Out::Fp32,
                    PackLayout::Tiles,
                );
                (Arc::new(roles), mop)
            });
            let add_prev = s > 0;
            let is_last = s + 1 == streams;
            sf_cache
                .entry((cols, add_prev, is_last))
                .or_insert_with(|| {
                    let (roles, loops) = mix_accum_roles(
                        logits_buf,
                        xn_buf,
                        acc_buf,
                        cols,
                        add_prev,
                        is_last.then_some(inv_s),
                        sf_sems,
                        skip_sigmoid,
                        drop_last && is_last,
                    )
                    .expect("hyper_read_mix sfpu roles");
                    (Arc::new(roles), Arc::new(loops))
                });
        }
    }

    let m_ct = m_low.grid()[1];
    let xn_ct = xn.grid()[1];
    for (ci, &(j0, cols)) in col_ranges.iter().enumerate() {
        for rg in 0..row_groups {
            let tr_start = rg * mt / row_groups;
            let tr_end = (rg + 1) * mt / row_groups;
            if tr_start >= tr_end {
                continue;
            }
            let u = (ci * row_groups + rg) % active_units;
            let job = &mut per_unit[u];

            // Phase 0: read all `S` streams of `W_up[0..rt, s*ht + j0 .. +cols]` ONCE per job.
            let mut w_gather = Vec::with_capacity(streams * 5);
            for s in 0..streams {
                let w_s = w_buf + (s * rt * cols) as u64 * b_slot;
                w_gather.push([
                    record::GATHER,
                    g_flags,
                    0,
                    w_s as u32,
                    0,
                    1,
                    (s * ht + j0) as u32,
                    cols as u32,
                ]);
                w_gather.extend_from_slice(&ra_enc);
                w_gather.extend_from_slice(&rb_enc);
            }
            job.push(Step::List {
                what: "hc_rm load w_up",
                entries: w_gather,
            });

            for tr in tr_start..tr_end {
                // Read `m_low[tr, 0..rt]` once per tile row.
                job.push(Step::List {
                    what: "hc_rm load m_low",
                    entries: read_run(m_low, tr * m_ct, rt, m_buf),
                });
                for s in 0..streams {
                    let (mm_roles, mop) = &mm_cache[&(cols, s)];
                    job.push(Step::List {
                        what: "hc_rm mm l1",
                        entries: Vec::new(),
                    });
                    job.push(Step::Kernel {
                        roles: mm_roles.clone(),
                        init: mm_init.clone(),
                        mop: Box::new(*mop),
                        loops: Arc::new([Vec::new(), Vec::new(), Vec::new()]),
                        half: None,
                    });
                    job.push(Step::List {
                        what: "hc_rm mm out",
                        entries: Vec::new(),
                    });

                    let add_prev = s > 0;
                    let is_last = s + 1 == streams;
                    let (sf_roles, sf_loops) = &sf_cache[&(cols, add_prev, is_last)];
                    let gather_xn = read_run(xn, tr * xn_ct + s * ht + j0, cols, xn_buf);
                    let scatter = if is_last {
                        write_tiles(&out, tr, j0, cols, acc_buf)
                    } else {
                        Vec::new()
                    };
                    job.push(Step::List {
                        what: "hc_rm load xn",
                        entries: gather_xn,
                    });
                    job.push(Step::Kernel {
                        roles: sf_roles.clone(),
                        init: sf_init.clone(),
                        mop: Box::new([None; 3]),
                        loops: sf_loops.clone(),
                        half: None,
                    });
                    job.push(Step::List {
                        what: "hc_rm write mixed",
                        entries: scatter,
                    });
                }
            }
        }
    }

    let desc = OpDesc::new("hyper_read_mix", [m_low, w_up, xn], [&out]);
    Ok(ReadMixWork {
        out,
        jobs: per_unit,
        desc,
    })
}
