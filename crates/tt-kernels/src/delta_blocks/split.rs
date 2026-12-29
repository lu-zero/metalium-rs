//! The raw rule in two stages (`delta_blocks_split`)
//!
//! `delta_blocks_raw` is one job a (value head, slice of its columns), so a chunk's blocks run one
//! after another on at most `vh * vd / 32` units. Of a block's kernels only the recurrence reads the
//! state: the rest is one item a (value head, block), dealt over every unit in a first op, and the
//! recurrence alone is the second. The kernels, their order within a block and so every bit are
//! `delta_blocks_raw`'s.

use std::sync::Arc;

use tt_isa::dm::{TILE_DATA, TILE_SLOT};
use tt_isa::tile::L1Format;

use super::raw::{check_raw, fits_raw, plan_raw_slots};
use super::raw_kernels::{raw_kernels, unpack_one_tile, RAW_A_GPR, RAW_B_GPR, RAW_OUT_GPR};
use super::{
    fits, kernels, plan_slots, read_run, shape_error, slices, write_rows, write_run, BLOCK,
};
use crate::matmul::{Fidelity, SrcRoute};
use crate::sfpu::kernel as sk;
use crate::tensor::{DramAlloc, DramTensor, Result, Step, Work};

/// `prep_g`, `masks`, `kbeta`, `rw`, `ru`, `qg`, `kd_tmp`, `ap`, `mask_a`, `mask_p`, `kdt` and the
/// solve: what [`raw_kernels`] runs before a block's recurrence.
const WIDE_KERNELS: usize = 12;

/// Gate-only: whether [`delta_blocks_split`] runs (1), never (2), or where it pays (0).
static SPLIT_PROBE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Force the raw rule's two stages on or off, or `None` for the choice. The same bits either way:
/// for gates and timing.
#[doc(hidden)]
pub fn probe_delta_split(on: Option<bool>) {
    let v = match on {
        None => 0,
        Some(true) => 1,
        Some(false) => 2,
    };
    SPLIT_PROBE.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// The wide stage's tiles of a (value head, block), in one tile row of the tensor between the
/// stages: `W | U` (`kt + vt`), `Qg` (`kt`), `P`, `Kd^T` (`kt`), `gamma`.
#[derive(Copy, Clone, Debug)]
struct Wide {
    kt: usize,
    vt: usize,
}

impl Wide {
    fn u(self) -> usize {
        self.kt
    }
    fn qg(self) -> usize {
        self.kt + self.vt
    }
    fn p(self) -> usize {
        self.qg() + self.kt
    }
    fn kdt(self) -> usize {
        self.p() + 1
    }
    fn gamma(self) -> usize {
        self.kdt() + self.kt
    }
    fn tiles(self) -> usize {
        self.gamma() + 1
    }
}

/// `S = gamma S + D` over `tiles` tiles in place (`gamma`'s column broadcast): `MUL` then `ADD` of
/// [`build_kernels`]' decay and add, the product kept in a register between them.
///
/// [`build_kernels`]: super::build_kernels
fn decay_add_math() -> crate::code::Code {
    use crate::sfpu::{Format, LReg, Program};
    let mut p = Program::new();
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Fp32, sk::A_ROW + o);
        p.load(LReg::L1, Format::Fp32, sk::C_ROW + o);
        p.mul(LReg::L0, LReg::L1, LReg::L0);
        p.load(LReg::L1, Format::Fp32, sk::B_ROW + o);
        p.add(LReg::L0, LReg::L1, LReg::L2);
        p.store(LReg::L2, Format::Fp32, sk::OUT_ROW + o);
    });
    p.finish_code()
}

/// The three roles of [`decay_add_math`] over `tiles` tiles at `s_at` (read and written) and `d_at`.
fn decay_add_step(
    s_at: u64,
    d_at: u64,
    gamma_at: u64,
    tiles: usize,
    sems: sk::SfpuSemaphores,
    init: Vec<(tt_isa::sync::Semaphore, u8, u8)>,
) -> Result<Step> {
    use crate::code::Loop;
    use crate::datapath::{
        pack_dest_units, pack_tile_from_dst_gpr_as, state_id, tile_base_units,
        unpack_datums_to_dst_gpr, TILE_DATUMS,
    };
    use tt_isa::backend::{self, set_gpr, Before};
    use tt_isa::sync::{self, Unit};
    const STRIDE_GPR: u32 = 36;
    const PACK_STRIDE_GPR: u32 = 38;
    let stride = tile_base_units(TILE_SLOT);
    let back = |u: u32| u.checked_sub(stride).expect("a slot below the arena");
    let block = |at: usize, len: usize, count: usize| Loop {
        start: at as u32,
        len: (len - at) as u32,
        count: count as u32,
    };

    let mut unpack = crate::datapath::thread_config();
    unpack.extend(crate::datapath::clear_unpacker0_adcs());
    let mut words = backend::ConfigWords::new();
    crate::datapath::tile_unpack_config(&mut words, s_at);
    unpack.extend(crate::datapath::config_program(&words));
    for (gpr, v) in [
        (STRIDE_GPR, stride),
        (RAW_A_GPR, back(tile_base_units(s_at))),
        (RAW_B_GPR, back(tile_base_units(d_at))),
    ] {
        unpack.extend(set_gpr(gpr, v).unwrap());
    }
    // `gamma`'s tile once, with `Dst` free, then the tiles.
    unpack.extend(sync::take(sems.free, Before::UNPACKER));
    unpack_one_tile(&mut unpack, gamma_at, sk::C_ROW, RAW_OUT_GPR);
    unpack.extend(sync::post_after(Unit::Unpacker0, sems.unpacked));
    let at = unpack.len();
    unpack.extend(sync::take(sems.free, Before::UNPACKER));
    for (gpr, row) in [(RAW_A_GPR, sk::A_ROW), (RAW_B_GPR, sk::B_ROW)] {
        unpack.extend(unpack_datums_to_dst_gpr(
            gpr,
            Some(STRIDE_GPR),
            TILE_DATUMS,
            row,
        ));
    }
    unpack.extend(sync::post_after(Unit::Unpacker0, sems.unpacked));
    let unpack_loops = vec![block(at, unpack.len(), tiles)];
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());

    let mut math = vec![state_id()];
    math.extend(sync::take(sems.unpacked, Before::SFPU));
    let mut spread = crate::sfpu::Program::with_policy(crate::sfpu::LoopPolicy::Unrolled);
    spread.broadcast_col0(sk::C_ROW);
    math.extend(spread.finish());
    math.extend(sync::post_after(Unit::Sfpu, sems.free));
    let body = decay_add_math();
    let at = math.len();
    math.extend(sync::take(sems.unpacked, Before::SFPU));
    let inner = math.len() as u32;
    math.extend_from_slice(&body.ins);
    math.extend(sync::post_after(Unit::Sfpu, sems.computed));
    let mut math_loops = vec![block(at, math.len(), tiles)];
    math_loops.extend(body.loops.iter().map(|l| Loop {
        start: l.start + inner,
        ..*l
    }));

    let mut pack = vec![state_id()];
    pack.extend(set_gpr(PACK_STRIDE_GPR, stride).unwrap());
    pack.extend(set_gpr(RAW_OUT_GPR, back(pack_dest_units(s_at + TILE_DATA))).unwrap());
    let at = pack.len();
    pack.extend(sync::take(sems.computed, Before::PACKER));
    pack.extend(pack_tile_from_dst_gpr_as(
        RAW_OUT_GPR,
        Some(PACK_STRIDE_GPR),
        sk::OUT_ROW,
        L1Format::Fp32,
    ));
    pack.extend(sync::post_after(Unit::Packer, sems.free));
    let pack_loops = vec![block(at, pack.len(), tiles)];
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());

    let roles = [unpack, math, pack];
    let mut loops = [unpack_loops, math_loops, pack_loops];
    if tiles == 1 {
        // One pass needs no loop.
        for l in &mut loops {
            l.retain(|l| l.count > 1);
        }
    }
    for t in 0..3 {
        crate::code::check(&loops[t], roles[t].len() as u32)
            .map_err(|e| shape_error(format!("decay_add role {t}: {e}")))?;
    }
    Ok(Step::Kernel {
        roles: Arc::new(roles),
        init,
        mop: Box::new([None; 3]),
        loops: Arc::new(loops),
        half: None,
    })
}

/// The recurrence's kernels for `[kt, vt]`: `W S`, `V'`, the outputs, `Kd^T V'` and
/// [`decay_add_step`], over [`plan_slots`]' slots.
fn recurrence_kernels(tiles: [usize; 2], route: SrcRoute, fidelity: Fidelity) -> Result<Vec<Step>> {
    let [kt, vt] = tiles;
    let at = plan_slots(tiles).ok_or_else(|| shape_error("a job does not fit L1"))?;
    let all = kernels(tiles, route, fidelity)?;
    let [_solve, ws, sub, o, _decay, outer, _add] = &all[..] else {
        return Err(shape_error("not seven kernels a block"));
    };
    let planned = sk::plan_layout(1, sk::Operands::Binary).map_err(shape_error)?;
    let decay_add = decay_add_step(
        at.s,
        at.outer,
        at.gamma,
        kt * vt,
        planned.sems,
        planned.init,
    )?;
    Ok(vec![
        ws.clone(),
        sub.clone(),
        o.clone(),
        outer.clone(),
        decay_add,
    ])
}

/// Whether [`delta_blocks_split`] beats [`delta_blocks_raw`] for `nb` blocks of `vh` heads in
/// `jobs` recurrence jobs on `units` units: from two blocks, where units would stand idle. At
/// Qwen4's shape on card 0 (performance contract, `step428_delta_wy_raw::probe_delta_split_times`,
/// 1798053482), one stage against two, us: one block 134.4 / 138.8, two 208.3 / 159.9, eight
/// 699.9 / 434.5, 32 2,674.0 / 1,242.8, 64 5,291.0 / 2,375.8.
///
/// [`delta_blocks_raw`]: super::delta_blocks_raw
pub(crate) fn split_pays(nb: usize, jobs: usize, units: usize) -> bool {
    match SPLIT_PROBE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => nb >= 2 && jobs < units,
    }
}

/// Whether both of [`delta_blocks_split`]'s stages fit L1 for heads of `[kd, vd]` whose recurrence
/// takes `job_vd` columns a job.
pub(crate) fn fits_split([kd, vd]: [usize; 2], job_vd: usize) -> bool {
    fits_raw([kd, vd]) && fits([kd, job_vd])
}

/// What [`delta_blocks_split`] returns: the wide stage, the recurrence (whose `Work::out` is the
/// rule's output), the state where the caller gave none to write, and the tensor between the
/// stages, the caller's to free once both are queued.
pub struct SplitWork {
    pub wide: Vec<crate::tensor::Job>,
    pub wide_desc: crate::graph::OpDesc,
    pub recurrence: Work,
    /// What the recurrence plans of L1, to note once the wide stage is submitted
    /// (`crate::l1::note_planned`): a capture keeps it an op.
    pub(crate) recurrence_planned: crate::l1::Planned,
    pub fresh: Option<DramTensor>,
    pub between: DramTensor,
}

/// [`delta_blocks_raw`], bit for bit, as two ops: its wide part, an item a (value head, block), over
/// `units` units; then the recurrence, a job a (value head, slice of its columns).
///
/// Both stages keep two batches in flight. The wide stage reads an item's rows while the item
/// before is in its solve, which reads none of their slots. The recurrence reads each operand of
/// the next block once this block's last kernel on its slot is done.
///
/// [`delta_blocks_raw`]: super::delta_blocks_raw
#[allow(clippy::too_many_arguments)]
pub fn delta_blocks_split(
    alloc: &mut DramAlloc,
    [s, q, k, v, g, beta]: [&DramTensor; 6],
    s_out: Option<&DramTensor>,
    [kh, vh, kd, vd_full]: [usize; 4],
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
) -> Result<SplitWork> {
    check_raw([s, q, k, v, g, beta], s_out, [kh, vh, kd, vd_full], route)?;
    let split = slices(vh, [kd, vd_full], units.max(1));
    let vd = vd_full / split;
    if !fits_split([kd, vd_full], vd) {
        return Err(shape_error(format!(
            "raw [{kd}, {vd_full}] in two stages does not fit L1"
        )));
    }
    let [kt, vt, vt_full] = [kd / 32, vd / 32, vd_full / 32];
    let raw = plan_raw_slots([kt, vt_full]).ok_or_else(|| shape_error("a wide item's slots"))?;
    let at = plan_slots([kt, vt]).ok_or_else(|| shape_error("a job does not fit L1"))?;
    let nb = q.rows / BLOCK;
    let groups = vh / kh;
    let z = Wide { kt, vt: vt_full };

    let mut make = |rows: usize, cols: usize| DramTensor::alloc(alloc, rows, cols);
    let out = make(q.rows, vh * vd_full)?;
    let fresh = match s_out {
        Some(_) => None,
        None => Some(make(s.rows, s.cols)?),
    };
    let between = make(vh * nb * BLOCK, z.tiles() * 32)?;
    let s_to = s_out.or(fresh.as_ref()).expect("a state to write");

    type Jobs = Vec<crate::tensor::Job>;
    let (wide, jobs, recurrence_planned) = {
        // A head's block's tiles `from..from + n` of `between`, read to or written from `slot`.
        let row = |h: usize, b: usize| (h * nb + b) * BLOCK;
        let push = |job: &mut crate::tensor::Job,
                    kernel: &Step,
                    [read, write]: [&'static str; 2],
                    gather: Vec<[u32; 8]>,
                    scatter: Vec<[u32; 8]>| {
            let half = Some((job.len() / 3 % 2) as u8);
            let Step::Kernel {
                roles,
                init,
                mop,
                loops,
                ..
            } = kernel
            else {
                unreachable!("a kernel step")
            };
            job.push(Step::List {
                what: read,
                entries: gather,
            });
            job.push(Step::Kernel {
                roles: roles.clone(),
                init: init.clone(),
                mop: mop.clone(),
                loops: loops.clone(),
                half,
            });
            job.push(Step::List {
                what: write,
                entries: scatter,
            });
        };

        let items = vh * nb;
        let wide_units = units.max(1).min(items);
        let mut wide: Jobs = vec![Vec::new(); wide_units];
        for item in 0..items {
            // A head's blocks in a row: a unit runs one head's programs (its column of `g`), or two.
            let (h, b) = (item / nb, item % nb);
            let u = item * wide_units / items;
            let steps = raw_kernels([kt, vt_full], (h % 32) as u32, route, fidelity)?;
            let (r0, k_head) = (b * BLOCK, h / groups);
            let mut gather: Vec<[u32; 8]> = Vec::new();
            for (t, to, what) in [(q, raw.q_raw, "a block's Q"), (k, raw.k_raw, "a block's K")] {
                gather.extend(read_run(t, [r0, k_head * kd], [BLOCK, kd], kt, to, what)?);
            }
            gather.extend(read_run(
                v,
                [r0, h * vd_full],
                [BLOCK, vd_full],
                vt_full,
                raw.v_raw,
                "a block's V",
            )?);
            let g_col0 = h / 32 * 32;
            let w = (vh - g_col0).min(BLOCK);
            for (t, to, what) in [
                (g, raw.g_tile, "a block's g"),
                (beta, raw.beta_tile, "a block's beta"),
            ] {
                gather.extend(read_run(t, [r0, g_col0], [BLOCK, w], 1, to, what)?);
            }
            let to = |from: usize, n: usize, slot: u64, what: &str| {
                write_run(
                    &between,
                    [row(h, b), 32 * from],
                    [BLOCK, 32 * n],
                    slot,
                    what,
                )
            };
            for (n, kernel) in steps[..WIDE_KERNELS].iter().enumerate() {
                // Each result once its kernel has packed it, so that it is written out before the
                // next item's kernels come round to its slot.
                let scatter = match n {
                    0 => to(z.gamma(), 1, raw.inner.gamma, "a block's gamma")?.to_vec(),
                    5 => to(z.qg(), kt, raw.inner.qg, "a block's Qg")?.to_vec(),
                    9 => to(z.p(), 1, raw.inner.p, "a block's P")?.to_vec(),
                    10 => to(z.kdt(), kt, raw.inner.kdt, "a block's Kd^T")?.to_vec(),
                    11 => to(0, kt + vt_full, raw.inner.w, "a block's W and U")?.to_vec(),
                    _ => Vec::new(),
                };
                push(
                    &mut wide[u],
                    kernel,
                    ["delta rule wide gather", "delta rule wide scatter"],
                    std::mem::take(&mut gather),
                    scatter,
                );
            }
        }
        for job in &mut wide {
            crate::tensor::share_semaphore_init(job);
        }

        let wide_planned = crate::l1::take_planned();
        let steps = recurrence_kernels([kt, vt], route, fidelity);
        let planned = crate::l1::take_planned();
        crate::l1::note_planned(wide_planned);
        let steps = steps?;
        let mut jobs: Jobs = Vec::with_capacity(vh * split);
        for (h, sj) in (0..vh).flat_map(|h| (0..split).map(move |j| (h, j))) {
            let c_off = sj * vd;
            let from = |b: usize, first: usize, n: usize, to: u64| {
                read_run(
                    &between,
                    [row(h, b), 32 * first],
                    [BLOCK, 32 * n],
                    n,
                    to,
                    "a block's wide results",
                )
            };
            // Block `b`'s operands, by the kernel of the block before (or of its own) whose gather
            // reads them: the kernel running then is past them.
            let w = |b| from(b, 0, kt, at.w);
            let u = |b| from(b, z.u() + sj * vt, vt, at.u);
            let qg = |b| from(b, z.qg(), kt, at.qg);
            let p = |b| from(b, z.p(), 1, at.p);
            let kdt = |b| from(b, z.kdt(), kt, at.kdt);
            let gamma = |b| from(b, z.gamma(), 1, at.gamma);
            let mut job = Vec::with_capacity(3 * steps.len() * nb);
            for b in 0..nb {
                let next = b + 1 < nb;
                for (n, kernel) in steps.iter().enumerate() {
                    let mut gather: Vec<[u32; 8]> = Vec::new();
                    match n {
                        0 if b == 0 => {
                            gather.extend(read_run(
                                s,
                                [h * kd, c_off],
                                [kd, vd],
                                vt,
                                at.s,
                                "a head's state",
                            )?);
                            for part in [w(0)?, u(0)?, qg(0)?, p(0)?, kdt(0)?, gamma(0)?] {
                                gather.extend(part);
                            }
                        }
                        0 => gather.extend(kdt(b)?),
                        1 if b > 0 => gather.extend(gamma(b)?),
                        2 if next => gather.extend(w(b + 1)?),
                        3 if next => gather.extend(u(b + 1)?),
                        4 if next => {
                            gather.extend(qg(b + 1)?);
                            gather.extend(p(b + 1)?);
                        }
                        _ => {}
                    }
                    let mut scatter: Vec<[u32; 8]> = Vec::new();
                    if n == 2 {
                        scatter.extend(write_run(
                            &out,
                            [b * BLOCK, h * vd_full + c_off],
                            [BLOCK, vd],
                            at.o,
                            "a block's token-major output",
                        )?);
                    }
                    if n + 1 == steps.len() && !next {
                        scatter.extend(write_rows(
                            s_to,
                            [h * kd, c_off],
                            [kd, vd],
                            at.s,
                            "a head's state written",
                        )?);
                    }
                    push(
                        &mut job,
                        kernel,
                        [
                            "delta rule recurrence gather",
                            "delta rule recurrence scatter",
                        ],
                        gather,
                        scatter,
                    );
                }
            }
            crate::tensor::share_semaphore_init(&mut job);
            jobs.push(job);
        }
        (wide, jobs, planned)
    };
    let wide_desc = crate::graph::OpDesc::new("delta_wy_wide", [q, k, v, g, beta], [&between]);
    let desc = crate::graph::OpDesc::new("delta_wy_recurrence", [s, &between], [&out, s_to]);
    Ok(SplitWork {
        wide,
        wide_desc,
        recurrence: Work { desc, out, jobs },
        recurrence_planned,
        fresh,
        between,
    })
}
