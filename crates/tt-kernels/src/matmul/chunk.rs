//! The largest run that fits a tile, and a product cut into runs of it.

use super::layout::{plan_layout_route, Slots, Staging};
use super::live_rows::LiveRows;
use super::src_route::SrcRoute;
use super::{matmul_roles_with, programs, Fidelity};
use tt_isa::tile::L1Format;

/// The shape of every run a large matmul is split into, in 32x32 tiles:
/// `[mc, kc, nc]`. The last chunk along each axis may be smaller.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ChunkShape {
    pub tiles: [usize; 3],
}

/// Whether a `[mc, kc, nc]`-tile run fits: its L1 layout ([`plan_layout`]) and
/// every role program in its slot, measured by building the programs rather than
/// by a formula that could drift from them.
pub fn chunk_fits(tiles: [usize; 3], route: SrcRoute, fidelity: Fidelity) -> bool {
    chunk_fits_in(tiles, route, fidelity, Staging::Host)
}

/// [`chunk_fits`] for either [`Staging`]. Its probe plans both operands in FP32 slots: a
/// packed operand then lays out in no more room than the plan's, and a product with a BF16 `B` takes
/// an FP32 `B`'s columns, the same jobs in about half the bytes.
pub fn chunk_fits_in(
    tiles: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    staging: Staging,
) -> bool {
    let in_fmt = route.formats().0;
    // Slots hold FP32 and BF16, and any edge format a gather reads ([`SrcRoute::Edges`]).
    let slotted = matches!(in_fmt, L1Format::Fp32 | L1Format::Bf16)
        || matches!(route, SrcRoute::Edges { .. });
    if staging != Staging::Host && !slotted {
        return false;
    }
    let Ok(layout) = plan_layout_route(tiles, in_fmt, staging, Slots::FP32) else {
        return false;
    };
    let roles = programs(
        (tiles, staging),
        route,
        fidelity,
        layout.sems,
        LiveRows::All,
        || matmul_roles_with(&layout.outputs, layout.sems, route.src_formats(), fidelity),
    );
    roles
        .iter()
        .all(|p| p.len() <= tt_isa::mailbox::PROGRAM_MAX as usize)
}

/// The chunk shape for `A[m, k] @ B[k, n]`: `K` whole if at all possible,
/// because splitting it moves part of the accumulation to the host; then the
/// largest `mc * nc` that fits.
///
/// `None` only if not even a single `[1, 1, 1]`-tile run fits, which would be a
/// bug in this crate.
pub fn plan(mkn: [usize; 3], route: SrcRoute, fidelity: Fidelity) -> Option<ChunkShape> {
    plan_in(mkn, route, fidelity, Staging::Host)
}

/// [`plan`] for either [`Staging`], cached per process. It notes, hit or miss, the arena end its
/// answer needs ([`plan_floor`]), not the probes it made to find it.
pub fn plan_in(
    mkn: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    staging: Staging,
) -> Option<ChunkShape> {
    let (p, floor) = plan_floor(mkn, route, fidelity, staging);
    crate::l1::note_planned(crate::l1::Planned {
        top: 0,
        need: floor,
    });
    p
}

/// [`plan_in`] without noting, and the lowest arena end ([`crate::l1::arena`]) at which its
/// answer is the same: the chunk it chose is the widest that fits, so it stands while that chunk's
/// own probe layout fits (`A` unpacked, as [`chunk_fits_in`] lays it out), and a smaller arena
/// narrows it (`docs/guide/l1-residency.md`: at `K` = 2048, `DATA.end` less 110,464
/// bytes). [`Staging::SlotsHalf`] holds it in [`half`] the arena, which keeps it while the arena
/// is twice the probe on [`half`]'s 4096-byte boundary. 0 for [`Staging::Host`], whose layout is
/// not planned in the arena.
pub fn plan_floor(
    mkn: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    staging: Staging,
) -> (Option<ChunkShape>, u64) {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    // By the arena's end too (`crate::l1::arena`): what fits it.
    type Key = ([usize; 3], SrcRoute, Fidelity, Staging, u64);
    type Value = (Option<ChunkShape>, u64);
    static CACHE: OnceLock<Mutex<HashMap<Key, Value>>> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    let key = (mkn, route, fidelity, staging, crate::l1::arena().end);
    if let Some(p) = cache.lock().unwrap().get(&key) {
        return *p;
    }
    let p = crate::l1::unnoted(|| {
        let p = plan_uncached(mkn, route, fidelity, staging);
        let floor = match (p, staging) {
            (None, _) | (_, Staging::Host) => 0,
            (Some(s), _) => {
                crate::l1::take_planned();
                let laid =
                    plan_layout_route(s.tiles, route.formats().0, staging, Slots::FP32).is_ok();
                let need = crate::l1::take_planned().need;
                let base = tt_isa::l1::DATA.base;
                match staging {
                    _ if !laid || need <= base => 0,
                    Staging::SlotsHalf => base + 2 * (need - base).next_multiple_of(4096),
                    _ => need,
                }
            }
        };
        (p, floor)
    });
    cache.lock().unwrap().insert(key, p);
    p
}

/// [`plan_floor`] in an arena ending at `arena_end`: what a capture keeping a region down to there
/// would plan. Dev-facing: a probe reporting the block width a region leaves a product.
#[doc(hidden)]
pub fn probe_plan_at(
    arena_end: u64,
    mkn: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    staging: Staging,
) -> (Option<ChunkShape>, u64) {
    let was = crate::l1::set_arena_end(arena_end);
    let p = plan_floor(mkn, route, fidelity, staging);
    crate::l1::set_arena_end(was);
    p
}

fn plan_uncached(
    [m, k, n]: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    staging: Staging,
) -> Option<ChunkShape> {
    let [mt, kt, nt] = [m.div_ceil(32), k.div_ceil(32), n.div_ceil(32)].map(|t| t.max(1));
    let mut kc = kt;
    loop {
        // For each nc, the largest mc that fits, by bisection: fitting is
        // monotone in each axis.
        let mut best: Option<[usize; 3]> = None;
        for nc in (1..=nt).rev() {
            if let Some(b) = best {
                if nc * mt <= b[0] * b[2] {
                    break;
                }
            }
            let fits = |mc: usize| chunk_fits_in([mc, kc, nc], route, fidelity, staging);
            if !fits(1) {
                continue;
            }
            let (mut lo, mut hi) = (1, mt);
            while lo < hi {
                let mid = (lo + hi).div_ceil(2);
                if fits(mid) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            if best.is_none_or(|b| lo * nc > b[0] * b[2]) {
                best = Some([lo, kc, nc]);
            }
        }
        if let Some(tiles) = best {
            return Some(ChunkShape { tiles });
        }
        if kc == 1 {
            return None;
        }
        kc = kc.div_ceil(2);
    }
}

/// `A[m, k] @ B[k, n]`, row-major, in as many runs of `run` as [`plan`] says,
/// each on a row-major block `A[mi, ki] @ B[ki, nj]` given as `(a, b, [rows,
/// inner, cols])`.
///
/// When `K` is split, the partial products are summed on the host in FP32, in
/// `K` order, **which is not the accumulation order of one run** -- the device
/// sums the whole of `K` in `Dst` -- so a split matmul is not bit-identical to an
/// unsplit one unless every partial sum is exact. [`plan`] keeps `K` whole
/// whenever it can.
pub fn matmul_chunked<E>(
    a: &[f32],
    b: &[f32],
    [m, k, n]: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    mut run: impl FnMut(&[f32], &[f32], [usize; 3]) -> Result<Vec<f32>, E>,
) -> Result<Vec<f32>, E>
where
    E: From<crate::runtime::RunError>,
{
    assert_eq!(a.len(), m * k, "A is not [m, k]");
    assert_eq!(b.len(), k * n, "B is not [k, n]");
    let mut c = vec![0f32; m * n];
    if m == 0 || n == 0 {
        return Ok(c);
    }
    if k == 0 {
        return Ok(c);
    }
    let ChunkShape {
        tiles: [mc, kc, nc],
    } = plan([m, k, n], route, fidelity).ok_or(crate::runtime::RunError::DoesNotFit {
        what: "a single-tile matmul",
        bytes: 0,
        limit: 0,
    })?;
    let [mr, kr, nr] = [mc * 32, kc * 32, nc * 32];
    for i0 in (0..m).step_by(mr) {
        let rows = mr.min(m - i0);
        for j0 in (0..n).step_by(nr) {
            let cols = nr.min(n - j0);
            for (step, k0) in (0..k).step_by(kr).enumerate() {
                let inner = kr.min(k - k0);
                let sub_a: Vec<f32> = (i0..i0 + rows)
                    .flat_map(|r| a[r * k + k0..r * k + k0 + inner].iter().copied())
                    .collect();
                let sub_b: Vec<f32> = (k0..k0 + inner)
                    .flat_map(|r| b[r * n + j0..r * n + j0 + cols].iter().copied())
                    .collect();
                let part = run(&sub_a, &sub_b, [rows, inner, cols])?;
                for r in 0..rows {
                    for q in 0..cols {
                        let dst = &mut c[(i0 + r) * n + j0 + q];
                        let v = part[r * cols + q];
                        *dst = if step == 0 { v } else { *dst + v };
                    }
                }
            }
        }
    }
    Ok(c)
}
