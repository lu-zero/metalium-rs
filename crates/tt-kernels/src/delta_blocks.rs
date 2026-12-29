//! The Gated DeltaNet's delta rule chunkwise: the in-order part of its WY form, a 32-row block at a
//! time, as one op (`docs/learnings/prefill-prior-art.md`, section 1). Each value head's recurrent state
//! is read into L1 once, carried through every block of the chunk there, and written back once, as
//! [`crate::delta_rule`] carries it through tokens.
//!
//! Everything of the WY form that does not read the state is computed beforehand, wide, for every
//! head and block at once (`tt_models::qwen35::delta_wy_wide`). For value head `h` and block
//! `b` it hands this op, all F32 and whole tiles:
//! - `A` (`[32, 32]`): `strictly_lower(beta K K^T exp(G_i - G_j))`, what lies on and above the
//!   diagonal not read;
//! - `W`'s and `U`'s right-hand sides (`[32, kd]` and `[32, vd]`): `beta K exp(G)` and `beta V`;
//! - `Qg` (`[32, kd]`): `Q exp(G)`;
//! - `P` (`[32, 32]`): `lower_incl(Q K^T exp(G_i - G_j))`;
//! - `Kd^T` (`[kd, 32]`): `(K exp(G_last - G))^T`;
//! - `gamma`: `exp(G_last)`, down column 0 of a tile (its other columns are not read).
//!
//! The op then runs, for each block in order, with the state `S` (`[kd, vd]`) in L1:
//!
//! 0. `(I + A) [W | U] = [beta K exp(G) | beta V]` solved (forward substitution on the SFPU);
//! 1. `WS = W S` (a product);
//! 2. `V' = U - WS` (the SFPU's `SUB`);
//! 3. `O = Qg S + P V'` (one product accumulating both, `K` = `kd / 32 + 1` tile pairs);
//! 4. `S2 = gamma S` (`MUL`, `gamma` a column broadcast, as [`crate::delta_rule`]'s decay);
//! 5. `D = Kd^T V'` (a product of `K` = 1 tile);
//! 6. `S = S2 + D` (`ADD`).
//!
//! Every read is a run of whole tiles, every product [`matmul::matmul_kernel_with`] on the route
//! and fidelity the session's products take, every element-wise step the SFPU kind
//! ([`crate::sfpu::ops::code_for_rows`]) the composition uses. A block's outputs go to whole
//! tiles where its item says (a head-major `[vh rows, vd]` tensor: head `h`'s block `b` at row
//! `h rows + b 32`). A job is one head: its state, its blocks' reads, seven kernels a block,
//! its output tiles, and its state written back where `s_out` says (`s` itself, in place, a state
//! the open capture owns, or another tensor of its shape).
//!
//! **The solve** ([`crate::sfpu::solve`]) is in FP32: no `T = (I + A)^-1`, no product with it,
//! nothing on the Matrix Unit. It writes the slots the other six kernels read `W` and `U` from. Its
//! arithmetic is `SFPMAD`'s, each row's terms in ascending order. A job may be a slice of a head's value columns: the state's `vd` columns never
//! mix (`V'`, `U`, the outputs and the state are each column for column), so a job of columns
//! `c .. c + vd` of `[kd, VD]` states reads its state's, `U`'s and writes the outputs' and the
//! state's columns there, and solves all of `W` (every slice needs it) beside its `U` columns.
//!
//! Special values: a subnormal operand or result of the solve is a signed zero, as everywhere on
//! the SFPU. An infinity or NaN in a right-hand side reaches the block's later rows through every
//! term, `0 inf` included, and from there the state, as it does through the token op's own
//! recurrence (`step400_unit_lower_solve`, `sfpu::solve`'s tests).

use std::sync::Arc;

use tt_isa::dm::{record, TILE_DATA, TILE_SLOT};
use tt_isa::tile::L1Format;

use crate::matmul::{self, Fidelity, LiveRows, OutputTile, SrcRoute, Staging};
use crate::sfpu::kernel as sk;
use crate::sfpu::ops::Broadcast;
use crate::tensor::{block_ref, DramAlloc, DramTensor, Elem, Result, Step, TensorError, Work};

mod raw;
mod raw_kernels;
mod split;
#[cfg(test)]
mod tests;

pub use raw::{delta_blocks_raw, fits_raw, probe_delta_wy_raw, probing_raw};
pub use split::{delta_blocks_split, probe_delta_split, SplitWork};
pub(crate) use split::{fits_split, split_pays};

/// The rows of a block: one tile.
pub const BLOCK: usize = 32;

/// One block's operands of one value head, each the first element of its whole-tile block: `a`
/// and `p` `[32, 32]`, the right-hand sides `w` (`beta K exp(G)`, `[32, kd]`) and `u` (`beta V`,
/// `[32, vd]`), `qg` `[32, kd]`, `kdt` `[kd, 32]`, `gamma` `[32, 1]` (its value down the column),
/// and `o` where its `[32, vd]` outputs go.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Block {
    pub a: [usize; 2],
    pub w: [usize; 2],
    pub u: [usize; 2],
    pub qg: [usize; 2],
    pub p: [usize; 2],
    pub kdt: [usize; 2],
    pub gamma: [usize; 2],
    pub o: [usize; 2],
}

/// One value head: `s` the first element of its `[kd, vd]` state (whole tiles, in `s` and in
/// `s_out`), and its blocks in order. A chunk's padding rows are rows whose write strength and log
/// decay were 0 in the wide part: zero rows of `A`, the right-hand sides and `Kd^T`'s columns, which leave the state
/// as it was.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Item {
    pub s: [usize; 2],
    pub blocks: Vec<Block>,
}

/// A job's tile slots in the data arena.
#[derive(Copy, Clone, Debug)]
struct Slots {
    /// The state as read, then as written (`kt vt` each), the decayed state, and `Kd^T V'`.
    s: u64,
    s2: u64,
    outer: u64,
    /// A block's `W`, `Qg` (`kt` each, a row of tiles), `Kd^T` (`kt`, a column of tiles), `U`
    /// (`vt`, right after `W`'s, so a solve writes both as one run), `P` and `gamma` (one each).
    w: u64,
    qg: u64,
    kdt: u64,
    u: u64,
    p: u64,
    gamma: u64,
    /// `W S`, `V'` and the outputs (`vt` each).
    ws: u64,
    vp: u64,
    o: u64,
    /// The right-hand sides (`kt + vt`, `W`'s then `U`'s) and `A`.
    r: u64,
    a: u64,
}

/// A job's tiles for a `[kt, vt]`-tile state.
fn tiles_needed([kt, vt]: [usize; 2]) -> usize {
    3 * kt * vt + 4 * kt + 5 * vt + 3
}

fn plan_slots([kt, vt]: [usize; 2]) -> Option<Slots> {
    let arena = crate::l1::arena();
    if kt == 0 || vt == 0 || tiles_needed([kt, vt]) as u64 * TILE_SLOT > arena.len() {
        return None;
    }
    let mut at = arena.base;
    let mut take = |n: usize| {
        let here = at;
        at += n as u64 * TILE_SLOT;
        here
    };
    let (s, s2, outer) = (take(kt * vt), take(kt * vt), take(kt * vt));
    let w = take(kt + vt);
    Some(Slots {
        s,
        s2,
        outer,
        w,
        u: w + (kt as u64) * TILE_SLOT,
        qg: take(kt),
        kdt: take(kt),
        p: take(1),
        gamma: take(1),
        ws: take(vt),
        vp: take(vt),
        o: take(vt),
        r: take(kt + vt),
        a: take(1),
    })
}

fn slot(base: u64, n: usize) -> u64 {
    base + n as u64 * TILE_SLOT
}

fn shape_error(what: impl std::fmt::Display) -> TensorError {
    TensorError::Shape(format!("delta rule blocks: {what}"))
}

/// Whether [`delta_blocks`] takes a state of `[kd, vd]` (`vd` a job's columns): whole tiles, a
/// job's slots inside the data arena, and each kernel's plan placed.
pub fn fits([kd, vd]: [usize; 2]) -> bool {
    let [kt, vt] = [kd / 32, vd / 32];
    kd > 0
        && vd > 0
        && kd % 32 == 0
        && vd % 32 == 0
        && plan_slots([kt, vt]).is_some()
        && sk::plan_layout(kt * vt, sk::Operands::Binary).is_ok()
        && sk::plan_layout(kt + vt, sk::Operands::Binary).is_ok()
        && matmul::plan_layout_in([1, kt + 1, vt], L1Format::Fp32, Staging::Slots).is_ok()
        && matmul::plan_layout_in([kt, 1, vt], L1Format::Fp32, Staging::Slots).is_ok()
}

/// A job's kernels, memoised: they name only L1 addresses, so every head of every call with the
/// same tiles, route and fidelity shares them.
fn kernels(tiles: [usize; 2], route: SrcRoute, fidelity: Fidelity) -> Result<Arc<Vec<Step>>> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    type Key = ([usize; 2], SrcRoute, Fidelity, u64, bool);
    type Built = (Arc<Vec<Step>>, crate::l1::Planned);
    static MEMO: OnceLock<Mutex<HashMap<Key, Built>>> = OnceLock::new();
    let probe = crate::sfpu::solve::probing();
    let key = (tiles, route, fidelity, crate::l1::arena().end, probe);
    let memo = MEMO.get_or_init(Default::default);
    if let Some((k, p)) = memo.lock().unwrap_or_else(|p| p.into_inner()).get(&key) {
        crate::l1::note_planned(*p);
        return Ok(k.clone());
    }
    let before = crate::l1::take_planned();
    let built = build_kernels(tiles, route, fidelity);
    let p = crate::l1::take_planned();
    crate::l1::note_planned(before);
    crate::l1::note_planned(p);
    let built = Arc::new(built?);
    memo.lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(key, (built.clone(), p));
    Ok(built)
}

fn build_kernels([kt, vt]: [usize; 2], route: SrcRoute, fidelity: Fidelity) -> Result<Vec<Step>> {
    let at = plan_slots([kt, vt]).ok_or_else(|| shape_error("a job does not fit L1"))?;
    // The job's slots, up to its last: what the op reaches in `DATA` (as `delta_rule` notes its
    // own, so a busy unit's weight prefetch lands above them).
    crate::l1::note_planned_top(
        crate::l1::arena().base + tiles_needed([kt, vt]) as u64 * TILE_SLOT,
    );
    let fmts = route.src_formats();
    let matmul_step = |outputs: Vec<OutputTile>, shape: [usize; 3]| {
        let layout =
            matmul::plan_layout_in(shape, L1Format::Fp32, Staging::Slots).map_err(shape_error)?;
        let (roles, mop) = matmul::matmul_kernel_with(
            &outputs,
            layout.sems,
            fmts,
            fidelity,
            false,
            false,
            LiveRows::All,
        );
        Ok::<_, TensorError>(Step::Kernel {
            roles: Arc::new(roles),
            init: layout.init,
            mop: Box::new(mop),
            loops: Default::default(),
            half: None,
        })
    };
    // An element-wise kind over `tiles` whole tiles: `a`, then `b` (one column tile held once
    // where `bcast` is `Col`).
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
    // A row of `kt` tiles at `row` times the state, tile column `j`: its `K` pairs in order.
    let row_by_state = |row: u64, j: usize| -> Vec<(u64, u64)> {
        (0..kt)
            .map(|kk| (slot(row, kk), slot(at.s, kk * vt + j)))
            .collect()
    };
    let ws: Vec<OutputTile> = (0..vt)
        .map(|j| OutputTile {
            pairs: row_by_state(at.w, j),
            out: slot(at.ws, j) + TILE_DATA,
        })
        .collect();
    let ws = matmul_step(ws, [1, kt, vt])?;
    let sub = sfpu_on(crate::kind::SUB, Broadcast::None, vt, at.u, at.ws, at.vp)?;
    // `Qg S`, then `P V'` into the same accumulation.
    let o: Vec<OutputTile> = (0..vt)
        .map(|j| {
            let mut pairs = row_by_state(at.qg, j);
            pairs.push((at.p, slot(at.vp, j)));
            OutputTile {
                pairs,
                out: slot(at.o, j) + TILE_DATA,
            }
        })
        .collect();
    let o = matmul_step(o, [1, kt + 1, vt])?;
    let decay = sfpu_on(
        crate::kind::MUL,
        Broadcast::Col,
        kt * vt,
        at.s,
        at.gamma,
        at.s2,
    )?;
    // `Kd^T V'`: output tile `(r, j)` the tile `r` of `Kd^T` by tile `j` of `V'`, `K` = 1.
    let outer: Vec<OutputTile> = (0..kt)
        .flat_map(|r| {
            (0..vt).map(move |j| OutputTile {
                pairs: vec![(slot(at.kdt, r), slot(at.vp, j))],
                out: slot(at.outer, r * vt + j) + TILE_DATA,
            })
        })
        .collect();
    let outer = matmul_step(outer, [kt, 1, vt])?;
    let add = sfpu_on(
        crate::kind::ADD,
        Broadcast::None,
        kt * vt,
        at.s2,
        at.outer,
        at.s,
    )?;
    // `(I + A) [W | U] = R`: each of the `kt + vt` right-hand side tiles solved against the one
    // `A` tile, into `W`'s and `U`'s slots (one run).
    let tiles = kt + vt;
    let planned = sk::plan_layout(tiles, sk::Operands::Binary).map_err(shape_error)?;
    let layout = sk::Layout {
        tiles,
        a_at: at.r,
        b_at: Some(at.a),
        b_once: true,
        b_per: None,
        c_at: None,
        out_at: at.w,
        sems: planned.sems,
        init: planned.init,
    };
    let code = crate::code::Code::plain(crate::sfpu::solve::program());
    let (roles, loops) = sk::roles_code(&layout, sk::Operands::Binary, &code);
    let solve = Step::Kernel {
        roles: Arc::new(roles),
        init: layout.init,
        mop: Box::new([None; 3]),
        loops: Arc::new(loops),
        half: None,
    };
    Ok(vec![solve, ws, sub, o, decay, outer, add])
}

/// How many jobs a head's value columns are split over: the most, a power of
/// two dividing `vd`'s tiles, with `heads` heads' jobs within `units` units (at least one).
pub fn slices(heads: usize, [_, vd]: [usize; 2], units: usize) -> usize {
    let vt = vd / 32;
    let mut n = 1;
    while vt % (2 * n) == 0 && heads * 2 * n <= units {
        n *= 2;
    }
    n
}

/// `items` (each a head's `vd` columns) as `n` jobs a head, each `vd / n` columns: its state's,
/// `U`'s and its outputs' first column moved to its slice's. A block's other operands are the
/// head's.
pub fn sliced(items: &[Item], vd: usize, n: usize) -> Vec<Item> {
    assert!(
        n > 0 && vd % (32 * n) == 0,
        "{vd} columns in {n} slices of whole tiles"
    );
    let w = vd / n;
    items
        .iter()
        .flat_map(|it| {
            (0..n).map(move |j| Item {
                s: [it.s[0], it.s[1] + j * w],
                blocks: it
                    .blocks
                    .iter()
                    .map(|b| Block {
                        u: [b.u[0], b.u[1] + j * w],
                        o: [b.o[0], b.o[1] + j * w],
                        ..*b
                    })
                    .collect(),
            })
        })
        .collect()
}

/// A run of `count` whole tiles of `t`'s block at `at` (`extent` elements, `ct` tiles wide) into
/// the slots from `dst`.
fn read_run(
    t: &DramTensor,
    at: [usize; 2],
    extent: [usize; 2],
    ct: usize,
    dst: u64,
    what: &str,
) -> Result<[[u32; 8]; 3]> {
    let x = block_ref(t, at, extent, what)?;
    let count = extent[0].div_ceil(32) * extent[1].div_ceil(32);
    Ok([
        [
            record::READ_RUN,
            0,
            count as u32,
            dst as u32,
            0,
            ct as u32,
            0,
            0,
        ],
        x.encode()[0],
        x.encode()[1],
    ])
}

/// A run of `count` whole tiles from the slots at `src` to `t`'s block at `at` (`extent`
/// elements, one tile row or a run of whole tile rows as wide as `t`). A block of several tile
/// rows narrower than `t` is [`write_rows`].
fn write_run(
    t: &DramTensor,
    at: [usize; 2],
    extent: [usize; 2],
    src: u64,
    what: &str,
) -> Result<[[u32; 8]; 3]> {
    let x = block_ref(t, at, extent, what)?;
    let count = extent[0].div_ceil(32) * extent[1].div_ceil(32);
    Ok([
        [record::WRITE_RUN, 0, count as u32, src as u32, 0, 0, 0, 0],
        x.encode()[0],
        x.encode()[1],
    ])
}

/// [`write_run`] of a `[rows, cols]` block of whole tile rows, one run a tile row (`src`'s slots
/// row-major, `cols / 32` a row).
fn write_rows(
    t: &DramTensor,
    [r0, c0]: [usize; 2],
    [rows, cols]: [usize; 2],
    src: u64,
    what: &str,
) -> Result<Vec<[u32; 8]>> {
    let ct = cols / 32;
    let mut out = Vec::with_capacity(3 * rows / 32);
    for i in 0..rows / 32 {
        out.extend(write_run(
            t,
            [r0 + 32 * i, c0],
            [32, cols],
            slot(src, i * ct),
            what,
        )?);
    }
    Ok(out)
}

/// The in-order part of the chunkwise delta rule over the blocks and value heads of `items` (see
/// the module documentation), as one op: each head's state through L1 once for all its blocks, in
/// order; each block's outputs into whole tiles of a new `[out_rows, out_cols]` F32 tensor, each
/// head's state into `s_out` where given (`s` itself, in place), else into a new tensor of `s`'s
/// shape, returned beside the work. Every operand F32 (`[s, w, u, qg, p, kdt, gamma, a]`); `dims` is `[kd, vd]`, `vd` a
/// job's columns (the state's own width, or a slice of it), [`fits`]. Each item a job.
#[allow(clippy::too_many_arguments)]
pub fn delta_blocks(
    alloc: &mut DramAlloc,
    [s, w, u, qg, p, kdt, gamma, a]: [&DramTensor; 8],
    s_out: Option<&DramTensor>,
    items: &[Item],
    [out_rows, out_cols]: [usize; 2],
    [kd, vd]: [usize; 2],
    route: SrcRoute,
    fidelity: Fidelity,
) -> Result<(Work, Option<DramTensor>)> {
    if let Some(t) = s_out {
        t.expect("the delta rule's state written", Elem::F32)?;
        if [t.rows, t.cols] != [s.rows, s.cols] {
            return Err(shape_error(format!(
                "a [{}, {}] state written to [{}, {}]",
                s.rows, s.cols, t.rows, t.cols
            )));
        }
    }
    for (t, what) in [
        (s, "state"),
        (w, "W"),
        (u, "U"),
        (qg, "Qg"),
        (p, "P"),
        (kdt, "Kd^T"),
        (gamma, "gamma"),
        (a, "A"),
    ] {
        t.expect(&format!("the delta rule's {what}"), Elem::F32)?;
    }
    if route != SrcRoute::Tf32FromFp32 {
        return Err(shape_error(format!("route {route:?}")));
    }
    if !fits([kd, vd]) {
        return Err(shape_error(format!("a [{kd}, {vd}] state")));
    }
    let [kt, vt] = [kd / 32, vd / 32];
    // A job's state is whole tiles of a head's: the state's width is one head's, of which a job
    // takes all or a slice.
    if s.cols % vd != 0 {
        return Err(shape_error(format!(
            "a [{}, {}] state, for jobs {vd} wide",
            s.rows, s.cols
        )));
    }
    if items.is_empty() {
        return Err(shape_error("no heads"));
    }
    if items.iter().any(|it| it.blocks.is_empty()) {
        return Err(shape_error("a head with no blocks"));
    }
    // A block's output tiles are written as one run: whole tiles of one tile row.
    let out_ok = |[r, c]: [usize; 2]| r % 32 == 0 && r + BLOCK <= out_rows && c + vd <= out_cols;
    if let Some((h, x)) = items
        .iter()
        .enumerate()
        .find_map(|(h, it)| it.blocks.iter().find(|x| !out_ok(x.o)).map(|x| (h, x)))
    {
        return Err(shape_error(format!("head {h}'s block {x:?}: its outputs")));
    }
    let at = plan_slots([kt, vt]).ok_or_else(|| shape_error("a job does not fit L1"))?;
    let out = DramTensor::alloc(alloc, out_rows, out_cols)?;
    let fresh = match s_out {
        Some(_) => None,
        None => Some(DramTensor::alloc(alloc, s.rows, s.cols)?),
    };
    let s_out = s_out.or(fresh.as_ref()).expect("a state to write");
    let jobs = {
        let steps = kernels([kt, vt], route, fidelity)?;
        let mut jobs = Vec::with_capacity(items.len());
        for it in items {
            let blocks = it.blocks.len();
            let mut job = Vec::with_capacity(3 * steps.len() * blocks);
            for (i, x) in it.blocks.iter().enumerate() {
                let mut gather: Vec<[u32; 8]> = Vec::new();
                if i == 0 {
                    // The state, a run of whole tiles, once: it stays in L1 through the blocks.
                    gather.extend(read_run(s, it.s, [kd, vd], vt, at.s, "a head's state")?);
                }
                // `W`'s and `U`'s right-hand sides, one run, and `A`.
                gather.extend(read_run(w, x.w, [BLOCK, kd], kt, at.r, "a block's W")?);
                gather.extend(read_run(
                    u,
                    x.u,
                    [BLOCK, vd],
                    vt,
                    at.r + (kt as u64) * TILE_SLOT,
                    "a block's U",
                )?);
                gather.extend(read_run(a, x.a, [BLOCK, BLOCK], 1, at.a, "a block's A")?);
                gather.extend(read_run(qg, x.qg, [BLOCK, kd], kt, at.qg, "a block's Qg")?);
                gather.extend(read_run(
                    kdt,
                    x.kdt,
                    [kd, BLOCK],
                    1,
                    at.kdt,
                    "a block's Kd^T",
                )?);
                gather.extend(read_run(p, x.p, [BLOCK, BLOCK], 1, at.p, "a block's P")?);
                gather.extend(read_run(
                    gamma,
                    x.gamma,
                    [BLOCK, gamma.cols.min(BLOCK)],
                    1,
                    at.gamma,
                    "a block's gamma",
                )?);
                // The block's outputs; after the last, the state.
                let mut writes: Vec<[u32; 8]> = Vec::new();
                writes.extend(write_run(
                    &out,
                    x.o,
                    [BLOCK, vd],
                    at.o,
                    "a block's outputs",
                )?);
                if i + 1 == blocks {
                    writes.extend(write_rows(
                        s_out,
                        it.s,
                        [kd, vd],
                        at.s,
                        "a head's state written",
                    )?);
                }
                // A block's gather comes after the previous block's kernels (as `delta_rule`'s
                // tokens': `Session::execution_groups`, `op::RELEASED`), so it may refill the
                // block's slots.
                let last = steps.len() - 1;
                for (n, kernel) in steps.iter().enumerate() {
                    job.push(Step::List {
                        what: "delta rule blocks gather",
                        entries: if n == 0 {
                            std::mem::take(&mut gather)
                        } else {
                            Vec::new()
                        },
                    });
                    job.push(kernel.clone());
                    job.push(Step::List {
                        what: "delta rule blocks scatter",
                        entries: if n == last {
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
        jobs
    };
    let desc =
        crate::graph::OpDesc::new("delta_wy", [s, w, u, qg, p, kdt, gamma, a], [&out, s_out]);
    Ok((Work { desc, out, jobs }, fresh))
}
