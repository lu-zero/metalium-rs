//! Fused L1-resident raw WY block stage (`delta_blocks_raw`, Slice 3B)
//!
//! Starts directly from token-major `(s, q, k, v, g, beta)`, computes all per-block WY wide
//! tensors wholly inside L1 (zero GDDR round-trips for `wy_wide` or `kdt`, zero `COPY_WORDS`,
//! zero `tt-isa`/`tt-firmware` edits), runs the exact 7 recurrence kernels of `delta_blocks`,
//! and writes `out` directly in token-major layout `[T, vh * vd_full]`.

use tt_isa::dm::TILE_SLOT;
use tt_isa::tile::L1Format;

use super::raw_kernels::raw_kernels;
use super::{
    fits, plan_slots, read_run, shape_error, slices, tiles_needed, write_rows, write_run, Slots,
    BLOCK,
};
use crate::matmul::{self, Fidelity, SrcRoute, Staging};
use crate::tensor::{DramAlloc, DramTensor, Elem, Result, Step, Work};

static RAW_PROBE_SKIP_DECAY: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Gate-only negative control for [`delta_blocks_raw`]: skips multiplying `A`/`P` by their
/// decay masks (`strict`/`lower`) and leaves `grow`/`tail` as raw `exp` bypass.
#[doc(hidden)]
pub fn probe_delta_wy_raw(skip_decay: bool) {
    RAW_PROBE_SKIP_DECAY.store(skip_decay, std::sync::atomic::Ordering::Relaxed);
}

#[doc(hidden)]
pub fn probing_raw() -> bool {
    RAW_PROBE_SKIP_DECAY.load(std::sync::atomic::Ordering::Relaxed)
}

#[derive(Copy, Clone, Debug)]
pub(super) struct RawSlots {
    pub(super) inner: Slots,
    pub(super) q_raw: u64,
    pub(super) k_raw: u64,
    pub(super) v_raw: u64,
    pub(super) g_tile: u64,
    pub(super) beta_tile: u64,
    pub(super) beta_col: u64,
    pub(super) g_scan: u64,
    pub(super) grow: u64,
    pub(super) tail: u64,
    pub(super) strict: u64,
    pub(super) lower: u64,
    pub(super) kbeta: u64,
    pub(super) kd_tmp: u64,
    pub(super) a_raw: u64,
    pub(super) p_raw: u64,
}

pub(super) fn raw_tiles_needed([kt, vt]: [usize; 2]) -> usize {
    tiles_needed([kt, vt]) + 4 * kt + vt + 10
}

pub(super) fn plan_raw_slots([kt, vt]: [usize; 2]) -> Option<RawSlots> {
    let arena = crate::l1::arena();
    if kt == 0 || vt == 0 || raw_tiles_needed([kt, vt]) as u64 * TILE_SLOT > arena.len() {
        return None;
    }
    let inner = plan_slots([kt, vt])?;
    let mut at = arena.base + tiles_needed([kt, vt]) as u64 * TILE_SLOT;
    let mut take = |n: usize| {
        let here = at;
        at += n as u64 * TILE_SLOT;
        here
    };
    Some(RawSlots {
        inner,
        q_raw: take(kt),
        k_raw: take(kt),
        v_raw: take(vt),
        g_tile: take(1),
        beta_tile: take(1),
        beta_col: take(1),
        g_scan: take(1),
        grow: take(1),
        tail: take(1),
        strict: take(1),
        lower: take(1),
        kbeta: take(kt),
        kd_tmp: take(kt),
        a_raw: take(1),
        p_raw: take(1),
    })
}

/// Whether [`delta_blocks_raw`] fits a `[kd, vd]`-tile job in L1 and program cache.
pub fn fits_raw([kd, vd]: [usize; 2]) -> bool {
    let [kt, vt] = [kd / 32, vd / 32];
    fits([kd, vd])
        && plan_raw_slots([kt, vt]).is_some()
        && matmul::plan_layout_in([2, kt, 1], L1Format::Fp32, Staging::Slots).is_ok()
}

/// What [`delta_blocks_raw`] refuses of its operands.
pub(super) fn check_raw(
    [s, q, k, v, g, beta]: [&DramTensor; 6],
    s_out: Option<&DramTensor>,
    [kh, vh, kd, vd_full]: [usize; 4],
    route: SrcRoute,
) -> Result<()> {
    for (t, what) in [
        (s, "state"),
        (q, "Q"),
        (k, "K"),
        (v, "V"),
        (g, "g"),
        (beta, "beta"),
    ] {
        t.expect(&format!("the raw delta rule's {what}"), Elem::F32)?;
    }
    if route != SrcRoute::Tf32FromFp32 {
        return Err(shape_error(format!("route {route:?}")));
    }
    let t_rows = q.rows;
    if t_rows == 0
        || t_rows % BLOCK != 0
        || kh == 0
        || vh == 0
        || vh % kh != 0
        || kd == 0
        || vd_full == 0
        || kd % 32 != 0
        || vd_full % 32 != 0
        || q.cols != kh * kd
        || k.rows != t_rows
        || k.cols != kh * kd
        || v.rows != t_rows
        || v.cols != vh * vd_full
        || g.rows != t_rows
        || g.cols != vh
        || beta.rows != t_rows
        || beta.cols != vh
        || s.rows != vh * kd
        || s.cols != vd_full
    {
        return Err(shape_error(format!(
            "raw shape mismatch: T={t_rows} kh={kh} vh={vh} kd={kd} vd={vd_full} q=[{},{}] k=[{},{}] v=[{},{}] g=[{},{}] beta=[{},{}] s=[{},{}]",
            q.rows, q.cols, k.rows, k.cols, v.rows, v.cols, g.rows, g.cols, beta.rows, beta.cols, s.rows, s.cols
        )));
    }
    if let Some(t) = s_out {
        t.expect("the raw delta rule's state written", Elem::F32)?;
        if [t.rows, t.cols] != [s.rows, s.cols] {
            return Err(shape_error(format!(
                "a [{}, {}] state written to [{}, {}]",
                s.rows, s.cols, t.rows, t.cols
            )));
        }
    }
    Ok(())
}

/// Fused L1-resident chunkwise delta rule starting directly from token-major
/// `[s, q, k, v, g, beta]` and writing token-major `out` `[T, vh * vd_full]` (`T = nb * 32`).
///
/// - `s`: `[vh * kd, vd_full]`
/// - `q`, `k`: `[T, kh * kd]` (`vh % kh == 0`)
/// - `v`: `[T, vh * vd_full]`
/// - `g`, `beta`: `[T, vh]` (padding rows already masked to `0.0`)
#[allow(clippy::too_many_arguments)]
pub fn delta_blocks_raw(
    alloc: &mut DramAlloc,
    [s, q, k, v, g, beta]: [&DramTensor; 6],
    s_out: Option<&DramTensor>,
    [kh, vh, kd, vd_full]: [usize; 4],
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
) -> Result<(Work, Option<DramTensor>)> {
    check_raw([s, q, k, v, g, beta], s_out, [kh, vh, kd, vd_full], route)?;
    let t_rows = q.rows;
    let split = slices(vh, [kd, vd_full], units.max(1));
    let vd = vd_full / split;
    if !fits_raw([kd, vd]) {
        return Err(shape_error(format!("raw [{kd}, {vd}] does not fit L1")));
    }
    let [kt, vt] = [kd / 32, vd / 32];
    let at = plan_raw_slots([kt, vt]).ok_or_else(|| shape_error("a raw job does not fit L1"))?;
    let nb = t_rows / BLOCK;
    let groups = vh / kh;

    let out = DramTensor::alloc(alloc, t_rows, vh * vd_full)?;
    let fresh = match s_out {
        Some(_) => None,
        None => Some(DramTensor::alloc(alloc, s.rows, s.cols)?),
    };
    let s_out = s_out.or(fresh.as_ref()).expect("a state to write");

    let jobs = {
        let mut jobs = Vec::with_capacity(vh * split);
        for h in 0..vh {
            let k_head = h / groups;
            let col = (h % 32) as u32;
            let g_col0 = (h / 32) * 32;
            let steps = raw_kernels([kt, vt], col, route, fidelity)?;
            let last_step = steps.len() - 1;
            for sj in 0..split {
                let c_off = sj * vd;
                let mut job = Vec::with_capacity(3 * steps.len() * nb);
                for b in 0..nb {
                    let r0 = b * BLOCK;
                    let mut gather: Vec<[u32; 8]> = Vec::new();
                    if b == 0 {
                        gather.extend(read_run(
                            s,
                            [h * kd, c_off],
                            [kd, vd],
                            vt,
                            at.inner.s,
                            "a head's state",
                        )?);
                    }
                    gather.extend(read_run(
                        q,
                        [r0, k_head * kd],
                        [BLOCK, kd],
                        kt,
                        at.q_raw,
                        "a block's Q",
                    )?);
                    gather.extend(read_run(
                        k,
                        [r0, k_head * kd],
                        [BLOCK, kd],
                        kt,
                        at.k_raw,
                        "a block's K",
                    )?);
                    gather.extend(read_run(
                        v,
                        [r0, h * vd_full + c_off],
                        [BLOCK, vd],
                        vt,
                        at.v_raw,
                        "a block's V",
                    )?);
                    let g_w = (g.cols - g_col0).min(BLOCK);
                    gather.extend(read_run(
                        g,
                        [r0, g_col0],
                        [BLOCK, g_w],
                        1,
                        at.g_tile,
                        "a block's g",
                    )?);
                    gather.extend(read_run(
                        beta,
                        [r0, g_col0],
                        [BLOCK, g_w],
                        1,
                        at.beta_tile,
                        "a block's beta",
                    )?);

                    let mut writes: Vec<[u32; 8]> = Vec::new();
                    writes.extend(write_run(
                        &out,
                        [r0, h * vd_full + c_off],
                        [BLOCK, vd],
                        at.inner.o,
                        "a block's token-major output",
                    )?);
                    if b + 1 == nb {
                        writes.extend(write_rows(
                            s_out,
                            [h * kd, c_off],
                            [kd, vd],
                            at.inner.s,
                            "a head's state written",
                        )?);
                    }
                    for (n, kernel) in steps.iter().enumerate() {
                        job.push(Step::List {
                            what: "delta rule raw gather",
                            entries: if n == 0 {
                                std::mem::take(&mut gather)
                            } else {
                                Vec::new()
                            },
                        });
                        job.push(kernel.clone());
                        job.push(Step::List {
                            what: "delta rule raw scatter",
                            entries: if n == last_step {
                                std::mem::take(&mut writes)
                            } else {
                                Vec::new()
                            },
                        });
                    }
                }
                crate::tensor::share_semaphore_init(&mut job);
                jobs.push(job);
            }
        }
        jobs
    };
    let desc = crate::graph::OpDesc::new("delta_wy_raw", [s, q, k, v, g, beta], [&out, s_out]);
    Ok((Work { desc, out, jobs }, fresh))
}
