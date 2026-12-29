//! The Gated DeltaNet's delta rule for a decode step's token or a prompt chunk's tokens, as one
//! op: each value head's recurrent state read into L1 once, carried through the rule's six steps
//! for every token in order there, and written back once (Qwen4's and Qwen3.5's
//! Gated DeltaNet).
//!
//! For value head `h` with state `S` (`[kd, vd]` F32), its key head's `q` and `k` (`[kd]`), its
//! `v` (`[vd]`), decay `a` and write strength `b`, the op is the composition
//! `qwen35::GatedDeltaNet::forward` runs, step for step:
//!
//! 1. `S = S a` (the SFPU's `MUL`, `a` a column broadcast down `S`);
//! 2. `p = k S` (a product);
//! 3. `d = (v - p) b` (`SUB`, then `MUL` with `b` a column broadcast);
//! 4. `S = S + k^T d` (a product of `K` = 1, then `ADD`);
//! 5. `o = q S` (a product).
//!
//! Bit for bit that composition, for the same reasons [`crate::attention`] is its own:
//! - the same kernels: each product [`matmul::matmul_kernel_with`] on the route and fidelity the
//!   session's products take, `A` the left operand (`k`, `k^T`, `q`) and `B` the right, `K`
//!   ascending; each element-wise step the same SFPU kind ([`crate::sfpu::ops::code_for_rows`]);
//! - the same operands where they matter: a product's output row depends only on its `A` row, so
//!   a head's `q`, `k` and `v` rows read into row 0 of slots whose other rows are zero compute the
//!   row the composition's stacked rows do; `k^T` is a column of `k` in column 0 of slots whose
//!   other columns are zero, and `d` a row over zero rows, the `K` = 1 product's operands as the
//!   composition pads them; the decay and write strength reach every row of their column, as the
//!   composition's broadcast leaves them, and the element-wise kinds are lanewise;
//! - the products of `k` run every row (zero rows give zero rows), so `d`'s rows past its first are
//!   zeros, never stale L1.
//!
//! The state goes back where `s_out` says: `s` itself (in place, a state the open capture owns) or
//! another tensor of its shape. A job is one head on one unit: a gather list (its state, rows and
//! scalars), seven kernels, and a scatter list (its output row and its state).

use std::sync::Arc;

use tt_isa::dm::{fill, op, record, TILE_DATA, TILE_SLOT};
use tt_isa::tile::L1Format;

use crate::matmul::{self, Fidelity, LiveRows, OutputTile, SrcRoute, Staging};
use crate::sfpu::kernel as sk;
use crate::sfpu::ops::Broadcast;
use crate::tensor::{block_ref, DramAlloc, DramTensor, Elem, Result, Step, TensorError, Work};

/// One token's operands of one value head, each the first element of its row: `q` and `k` its
/// key head's rows (`kd` values), `v` its row (`vd` values), `decay` and `beta` one value each,
/// and `o` where its output row (`vd` values) goes.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Rows {
    pub q: [usize; 2],
    pub k: [usize; 2],
    pub v: [usize; 2],
    pub decay: [usize; 2],
    pub beta: [usize; 2],
    pub o: [usize; 2],
}

/// One value head: `s` the first element of its `[kd, vd]` state (whole tiles, in `s` and in
/// `s_out`), and each token's rows in order. A chunk's padding rows are tokens whose decay is 1
/// and write strength 0, as the composition takes them.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Item {
    pub s: [usize; 2],
    pub tokens: Vec<Rows>,
}

/// A job's tile slots in the data arena.
#[derive(Copy, Clone, Debug)]
struct Slots {
    /// The state as read, then as written (`kt vt` each).
    a: u64,
    /// The decayed state.
    b: u64,
    /// `k^T d`.
    outer: u64,
    /// The rows of `q`, `k` (`kt` each), `k` as a column (`kt`) and `v` (`vt`).
    q: u64,
    k: u64,
    kcol: u64,
    v: u64,
    /// `k S`, `v - k S`, `d` (`vt` each).
    p: u64,
    d0: u64,
    d: u64,
    /// The decay's and the write strength's columns.
    dcol: u64,
    bcol: u64,
    /// `q S` (`vt`).
    o: u64,
}

/// A job's tiles for a `[kt, vt]`-tile state.
fn tiles_needed([kt, vt]: [usize; 2]) -> usize {
    3 * kt * vt + 3 * kt + 5 * vt + 2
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
    Some(Slots {
        a: take(kt * vt),
        b: take(kt * vt),
        outer: take(kt * vt),
        q: take(kt),
        k: take(kt),
        kcol: take(kt),
        v: take(vt),
        p: take(vt),
        d0: take(vt),
        d: take(vt),
        dcol: take(1),
        bcol: take(1),
        o: take(vt),
    })
}

fn slot(base: u64, n: usize) -> u64 {
    base + n as u64 * TILE_SLOT
}

fn shape_error(what: impl std::fmt::Display) -> TensorError {
    TensorError::Shape(format!("delta rule: {what}"))
}

/// Whether [`delta_rule`] takes a state of `[kd, vd]`: whole tiles, a job's slots inside the data
/// arena, and each kernel's plan placed.
pub fn fits([kd, vd]: [usize; 2]) -> bool {
    let [kt, vt] = [kd / 32, vd / 32];
    kd > 0
        && vd > 0
        && kd % 32 == 0
        && vd % 32 == 0
        && plan_slots([kt, vt]).is_some()
        && sk::plan_layout(kt * vt, sk::Operands::Binary).is_ok()
        && matmul::plan_layout_in([1, kt, vt], L1Format::Fp32, Staging::Slots).is_ok()
        && matmul::plan_layout_in([kt, 1, vt], L1Format::Fp32, Staging::Slots).is_ok()
}

/// A job's kernels, memoised: they name only L1 addresses, so every head of every call with the
/// same tiles, route and fidelity shares them.
fn kernels(tiles: [usize; 2], route: SrcRoute, fidelity: Fidelity) -> Result<Arc<Vec<Step>>> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    type Key = ([usize; 2], SrcRoute, Fidelity, u64);
    type Built = (Arc<Vec<Step>>, crate::l1::Planned);
    static MEMO: OnceLock<Mutex<HashMap<Key, Built>>> = OnceLock::new();
    let key = (tiles, route, fidelity, crate::l1::arena().end);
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
    // The job's slots, up to its last: what the op reaches in `DATA` (as `attention` notes its
    // own, so a busy unit's weight prefetch lands above them).
    crate::l1::note_planned_top(
        crate::l1::arena().base + tiles_needed([kt, vt]) as u64 * TILE_SLOT,
    );
    let fmts = route.src_formats();
    let matmul_step = |outputs: Vec<OutputTile>, shape: [usize; 3], live: LiveRows| {
        let layout =
            matmul::plan_layout_in(shape, L1Format::Fp32, Staging::Slots).map_err(shape_error)?;
        let (roles, mop) =
            matmul::matmul_kernel_with(&outputs, layout.sems, fmts, fidelity, false, false, live);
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
    // A row (`kt` tiles at `row`) times the state's `[kt, vt]` tiles at `state`, into `vt` tiles.
    let row_by_state = |row: u64, state: u64, out: u64| -> Vec<OutputTile> {
        (0..vt)
            .map(|j| OutputTile {
                pairs: (0..kt)
                    .map(|kk| (slot(row, kk), slot(state, kk * vt + j)))
                    .collect(),
                out: slot(out, j) + TILE_DATA,
            })
            .collect()
    };
    let decay = sfpu_on(
        crate::kind::MUL,
        Broadcast::Col,
        kt * vt,
        at.a,
        at.dcol,
        at.b,
    )?;
    // Every row of `k S`: the zero rows under `k` give zero rows under `p`.
    let ks = matmul_step(row_by_state(at.k, at.b, at.p), [1, kt, vt], LiveRows::All)?;
    let sub = sfpu_on(crate::kind::SUB, Broadcast::None, vt, at.v, at.p, at.d0)?;
    let beta = sfpu_on(crate::kind::MUL, Broadcast::Col, vt, at.d0, at.bcol, at.d)?;
    // `k^T d`: output tile `(r, j)` the column tile `r` of `k` by tile `j` of `d`, `K` = 1.
    let outer: Vec<OutputTile> = (0..kt)
        .flat_map(|r| {
            (0..vt).map(move |j| OutputTile {
                pairs: vec![(slot(at.kcol, r), slot(at.d, j))],
                out: slot(at.outer, r * vt + j) + TILE_DATA,
            })
        })
        .collect();
    let outer = matmul_step(outer, [kt, 1, vt], LiveRows::All)?;
    let add = sfpu_on(
        crate::kind::ADD,
        Broadcast::None,
        kt * vt,
        at.b,
        at.outer,
        at.a,
    )?;
    let qs = matmul_step(row_by_state(at.q, at.a, at.o), [1, kt, vt], LiveRows::Eight)?;
    Ok(vec![decay, ks, sub, beta, outer, add, qs])
}

/// 64-byte face row `half` of tile row `r` (0..32), from a tile's base.
fn face_row(r: usize, half: usize) -> u64 {
    TILE_DATA + ((2 * (r / 16) + half) * 1024 + (r % 16) * 64) as u64
}

/// One token's reads for one head into its job's slots: its `q`, `k` and `v` rows into row 0 of
/// their slots (the other rows zero), its decay and write strength down column 0 of theirs, and
/// `k` as a column (the other columns zero).
fn token_gather(
    [q, k, v, decay, beta]: [&DramTensor; 5],
    x: &Rows,
    at: Slots,
    [kt, vt]: [usize; 2],
) -> Vec<[u32; 8]> {
    let mut gather: Vec<[u32; 8]> = Vec::new();
    // A row of `n` tiles into row 0 of the slots at `dst`, its other rows zero.
    let mut row_into = |t: &DramTensor, [r, c]: [usize; 2], n: usize, dst: u64| {
        let rr = r % 32;
        for kk in 0..n {
            let src = t.tile(r / 32, c / 32 + kk);
            gather.push([
                op::FILL,
                0,
                fill::param(1, 32),
                slot(dst, kk) as u32,
                0,
                0,
                0,
                0,
            ]);
            for half in 0..2 {
                gather.push([
                    op::READ,
                    src.channel().index() as u32,
                    ((2 * kk + half) % tt_isa::dram::PORTS as usize) as u32,
                    (src.offset() + face_row(rr, half)) as u32,
                    (slot(dst, kk) + face_row(0, half)) as u32,
                    64,
                    0,
                    0,
                ]);
            }
        }
    };
    row_into(q, x.q, kt, at.q);
    row_into(k, x.k, kt, at.k);
    row_into(v, x.v, vt, at.v);
    // One value down column 0 of the tile at `dst` (its other columns zero), through the face row
    // holding it, read into `stage`.
    let mut column_of = |t: &DramTensor, [r, c]: [usize; 2], stage: u64, dst: u64| {
        let src = t.tile(r / 32, c / 32);
        let (rr, cc) = (r % 32, c % 32);
        gather.extend([
            [op::FILL, 0, fill::param(32, 1), dst as u32, 0, 0, 0, 0],
            [
                op::READ,
                src.channel().index() as u32,
                0,
                (src.offset() + face_row(rr, cc / 16)) as u32,
                (stage + TILE_DATA) as u32,
                64,
                0,
                0,
            ],
        ]);
        for face in [0u64, 2] {
            gather.push([
                op::COPY_WORDS,
                (stage + TILE_DATA + (cc % 16) as u64 * 4) as u32,
                (dst + TILE_DATA + face * 1024) as u32,
                16,
                0,
                64,
                0,
                0,
            ]);
        }
    };
    column_of(decay, x.decay, slot(at.p, 0), at.dcol);
    column_of(beta, x.beta, slot(at.d0, 0), at.bcol);
    // `k` as a column: tile `kk`'s row 0 (face 0 and face 1's first rows) down column 0 (faces 0
    // and 2), the other columns zero.
    for kk in 0..kt {
        gather.push([
            op::FILL,
            0,
            fill::param(32, 1),
            slot(at.kcol, kk) as u32,
            0,
            0,
            0,
            0,
        ]);
        for (from, to) in [(0u64, 0u64), (1, 2)] {
            gather.push([
                op::COPY_WORDS,
                (slot(at.k, kk) + TILE_DATA + from * 1024) as u32,
                (slot(at.kcol, kk) + TILE_DATA + to * 1024) as u32,
                16,
                4,
                64,
                0,
                0,
            ]);
        }
    }
    gather
}

/// The delta rule over the tokens and value heads of `items` (see the module documentation), as
/// one op: each head's state through L1 once for all its tokens, in order; each token's output
/// row into a new `[out_rows, out_cols]` F32 tensor (its padding undefined), each head's state into `s_out` where given (`s` itself, in
/// place), else into a new tensor of `s`'s shape, returned beside the work. Every operand F32;
/// `dims` is `[kd, vd]`, [`fits`]. Each head a job.
#[allow(clippy::too_many_arguments)]
pub fn delta_rule(
    alloc: &mut DramAlloc,
    [s, q, k, v, decay, beta]: [&DramTensor; 6],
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
        (q, "queries"),
        (k, "keys"),
        (v, "values"),
        (decay, "decay"),
        (beta, "write strength"),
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
    // A head's state is a run of whole tiles: the state's width is one head's.
    if s.cols != vd {
        return Err(shape_error(format!(
            "a [{}, {}] state, for heads {vd} wide",
            s.rows, s.cols
        )));
    }
    if items.is_empty() {
        return Err(shape_error("no heads"));
    }
    let row_fits =
        |t: &DramTensor, [r, c]: [usize; 2], n: usize| r < t.rows && c % 32 == 0 && c + n <= t.cols;
    let one = |t: &DramTensor, [r, c]: [usize; 2]| r < t.rows && c < t.cols;
    for (h, it) in items.iter().enumerate() {
        if it.tokens.is_empty() {
            return Err(shape_error(format!("head {h} has no tokens")));
        }
        for (i, x) in it.tokens.iter().enumerate() {
            if !row_fits(q, x.q, kd)
                || !row_fits(k, x.k, kd)
                || !row_fits(v, x.v, vd)
                || !(x.o[0] < out_rows && x.o[1] % 32 == 0 && x.o[1] + vd <= out_cols)
                || !one(decay, x.decay)
                || !one(beta, x.beta)
            {
                return Err(shape_error(format!(
                    "head {h}'s token {i}'s operands {x:?}"
                )));
            }
        }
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
            let rs = block_ref(s, it.s, [kd, vd], "a head's state")?;
            let rso = block_ref(s_out, it.s, [kd, vd], "a head's state written")?;
            let tokens = it.tokens.len();
            let mut job = Vec::with_capacity(3 * steps.len() * tokens);
            for (i, x) in it.tokens.iter().enumerate() {
                let mut gather = token_gather([q, k, v, decay, beta], x, at, [kt, vt]);
                if i == 0 {
                    // The state, a run of whole tiles, once: it stays in L1 through the tokens.
                    gather.splice(
                        0..0,
                        [
                            [
                                record::READ_RUN,
                                0,
                                (kt * vt) as u32,
                                at.a as u32,
                                0,
                                vt as u32,
                                0,
                                0,
                            ],
                            rs.encode()[0],
                            rs.encode()[1],
                        ],
                    );
                }
                // The token's output row, two 64-byte face rows a tile; after the last, the state.
                let mut writes: Vec<[u32; 8]> = Vec::new();
                let [or, oc] = x.o;
                for j in 0..vt {
                    let dst = out.tile(or / 32, oc / 32 + j);
                    for half in 0..2 {
                        writes.push([
                            op::WRITE,
                            dst.channel().index() as u32,
                            0,
                            (dst.offset() + face_row(or % 32, half)) as u32,
                            (slot(at.o, j) + face_row(0, half)) as u32,
                            64,
                            0,
                            0,
                        ]);
                    }
                }
                if i + 1 == tokens {
                    writes.extend([
                        [
                            record::WRITE_RUN,
                            0,
                            (kt * vt) as u32,
                            at.a as u32,
                            0,
                            0,
                            0,
                            0,
                        ],
                        rso.encode()[0],
                        rso.encode()[1],
                    ]);
                }
                // A token's gather comes after the previous token's kernels: within a job, a
                // block's gather waits for the previous block's unpack to retire and its pack
                // (and, for word copies, its writer's writes) to finish
                // (`Session::execution_groups`, `op::RELEASED`), so it may refill the row slots.
                let last = steps.len() - 1;
                for (s, kernel) in steps.iter().enumerate() {
                    job.push(Step::List {
                        what: "delta rule gather",
                        entries: if s == 0 {
                            std::mem::take(&mut gather)
                        } else {
                            Vec::new()
                        },
                    });
                    job.push(kernel.clone());
                    job.push(Step::List {
                        what: "delta rule scatter",
                        entries: if s == last {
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
    let desc = crate::graph::OpDesc::new("delta_rule", [s, q, k, v, decay, beta], [&out, s_out]);
    Ok((Work { desc, out, jobs }, fresh))
}
