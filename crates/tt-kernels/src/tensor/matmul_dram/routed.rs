//! Routed products: each row's `B` blocks chosen by an index on the card.

use tt_isa::dm::{record, TILE_DATA};
use tt_isa::format::TileFormat;

use super::block_model::chunk_plan;
use super::k_blocks::{packed_k_block, stream_chunk_fits, stream_chunks};
use super::probes::probing_skip_block_gathers;
use super::thin::thin_runs;
use crate::matmul::{self, Fidelity, SrcRoute};
use crate::tensor::alloc::DramAlloc;
use crate::tensor::error::{Result, TensorError};
use crate::tensor::packed_rows::packed_row_bytes;
use crate::tensor::padding::Pad;
use crate::tensor::work::{Job, Step, Work};
use crate::tensor::{DramTensor, Elem};
use crate::tile_op::distribute::Overlap;

/// How [`matmul_routed`]'s index moves its `B` ([`record::GATHER_INDEXED`]).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Routed {
    /// `B`'s column blocks: `[1, K] @ [K, experts block]`, the result `[1, k block]`, block `r`
    /// of it from `B`'s block `ids[r]` (a mixture-of-experts layer's `gate` or `up`).
    Columns,
    /// `B`'s row blocks: `[1, k block] @ [experts block, N]`, the result `[1, N]`, `A`'s block
    /// `r` against `B`'s block `ids[r]` (its `down`).
    Rows,
}

/// A routed product's jobs ([`crate::session::Session::matmul_routed`]): `a`, one row, packed as
/// `packed` ([`pack_row`]); `b` a whole matrix of `experts` blocks of `block` tiles (columns or
/// rows, `mode`); the blocks `ids[row, 0..k]` (an I32 tensor) chosen on the card. The product is
/// the plain one over `B`'s first `k` blocks, its column runs (or `K` chunks) cut at the blocks,
/// each `GATHER` then a [`record::GATHER_INDEXED`] of its block's index, so the card reads the
/// chosen blocks; each job first reads the index's tile into `idx_slot`, a tile slot no layout of
/// the job uses (the caller keeps it out of the arena). Each output tile's `K` chain is the plain
/// product's over the chosen blocks: ascending, through FP32 partials.
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_routed(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    packed: &DramTensor,
    b: &DramTensor,
    ids: &DramTensor,
    [row, k]: [usize; 2],
    block: usize,
    mode: Routed,
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
    idx_slot: u64,
    out: matmul::Out,
) -> Result<Work> {
    routed_checks(a, b, ids, [row, k], block, mode, route)?;
    if a.rows != 1 {
        return Err(TensorError::Shape(format!(
            "a routed matmul: [{}, {}] @ [{}, {}]: one row, whole tiles",
            a.rows, a.cols, b.rows, b.cols
        )));
    }
    let n = routed_n(b, k, block, mode);
    let c = DramTensor::alloc_elem(alloc, 1, n, crate::tile_op::matmul::result_elem(out))?;
    let jobs = routed_row_jobs(
        a,
        packed,
        b,
        ids,
        [row, k],
        block,
        mode,
        route,
        fidelity,
        units,
        idx_slot,
        out,
        &c,
        0,
    );
    // `A` is read from its packed row, and itself not at all; each job reads its index tile.
    let (jobs, tile) = jobs?;
    let desc = crate::graph::OpDesc::new("routed matmul", [packed, b, ids], [&c]).with_tile(tile);
    Ok(Work { out: c, jobs, desc })
}

/// The most rows [`matmul_routed_rows`] takes: one tile row of `A` and of the result.
pub const ROUTED_ROWS_MAX: usize = 32;

/// [`matmul_routed`] over `t` rows at once (`2..=`[`ROUTED_ROWS_MAX`]), one op: row `i` of the
/// `[t, N]` result is row `i` of `a` against the blocks `ids[row0 + i, 0..k]`, by the jobs the
/// one-row product of that row alone makes (the same tile op, schedule, `K` chains and fidelity:
/// bit for bit its result), each row's `A` its own packed row of `packed` ([`pack_rows`]). The
/// rows' jobs follow one another over the units, each row's continuing a unit's halves from the
/// jobs before (`TileOp::jobs_described`'s `first`). Each row's output lands in its own row of the
/// shared output tiles: its scatters, which would write whole tiles over the other rows', become
/// two face-row writes a tile from row 0 of its output slots ([`scatter_one_row_to_row`]). Rows
/// `t..32` of the result are not written (its padding undefined).
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_routed_rows(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    packed: &DramTensor,
    b: &DramTensor,
    ids: &DramTensor,
    [row0, k]: [usize; 2],
    block: usize,
    mode: Routed,
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
    idx_slot: u64,
    out: matmul::Out,
) -> Result<Work> {
    let t = a.rows;
    if !(2..=ROUTED_ROWS_MAX).contains(&t) {
        return Err(TensorError::Shape(format!(
            "a routed matmul of rows: {t} rows of `A` (2 to {ROUTED_ROWS_MAX}) with indices \
             {row0}..{} of {}",
            row0 + t,
            ids.rows
        )));
    }
    let mut joined = matmul_routed_joined(
        alloc,
        a,
        packed,
        &[b],
        ids,
        [row0, k],
        block,
        mode,
        route,
        fidelity,
        units,
        idx_slot,
        out,
    )?;
    let c = joined.outs.pop().expect("one product's result");
    Ok(Work {
        out: c,
        jobs: joined.jobs,
        desc: joined.desc,
    })
}

/// What [`matmul_routed_joined`] built: each product's result, in the order of its matrices, and
/// the one op's jobs and description.
pub(crate) struct JoinedWork {
    pub outs: Vec<DramTensor>,
    pub jobs: Vec<Job>,
    pub desc: crate::graph::OpDesc,
}

impl JoinedWork {
    /// One product's work.
    pub(crate) fn of(w: Work) -> JoinedWork {
        JoinedWork {
            outs: vec![w.out],
            jobs: w.jobs,
            desc: w.desc,
        }
    }
}

/// Several routed products of one `a` (`t` rows, `1..=`[`ROUTED_ROWS_MAX`]) against matrices `bs`
/// of one shape and format, as **one op** (`docs/guide/mixture-of-experts.md`): a
/// mixture-of-experts layer's `gate` and `up`. Product `p`'s result is the one a routed product of
/// `a` and `bs[p]` alone makes ([`matmul_routed`], [`matmul_routed_rows`]), by its own jobs (the
/// same tile op, schedule, `K` chains and fidelity: bit for bit, ADR 0005), each product's jobs
/// following the one before over the same units and continuing a unit's halves. `a` is read from
/// `packed`, packed once for all of them.
///
/// The products are the op's **ordered parts** (`graph::OpDesc::parts`): none reads or writes what
/// another writes, which their declarations say and the capture holds the moves to
/// (`barriers::check_parts`), so nothing inside the op needs a barrier.
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_routed_joined(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    packed: &DramTensor,
    bs: &[&DramTensor],
    ids: &DramTensor,
    [row0, k]: [usize; 2],
    block: usize,
    mode: Routed,
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
    idx_slot: u64,
    out: matmul::Out,
) -> Result<JoinedWork> {
    let t = a.rows;
    let first_b = *bs
        .first()
        .ok_or_else(|| TensorError::Shape("a routed op of no products".into()))?;
    if bs.iter().any(|b| {
        [b.rows, b.cols] != [first_b.rows, first_b.cols]
            || b.format() != first_b.format()
            || b.elem != first_b.elem
    }) {
        return Err(TensorError::Shape(
            "routed products in one op: every matrix of one shape and format".into(),
        ));
    }
    if !(1..=ROUTED_ROWS_MAX).contains(&t) || row0 + t > ids.rows {
        return Err(TensorError::Shape(format!(
            "a routed matmul of rows: {t} rows of `A` (1 to {ROUTED_ROWS_MAX}) with indices \
             {row0}..{} of {}",
            row0 + t,
            ids.rows
        )));
    }
    for i in 0..t {
        routed_checks(a, first_b, ids, [row0 + i, k], block, mode, route)?;
    }
    let kt = a.cols / 32;
    let rows_of = packed_rows_slots(kt);
    if t > 1 && packed.placement.tiles() < t * rows_of {
        return Err(TensorError::Shape(format!(
            "a routed matmul of {t} rows: their packed rows take {} tiles, not {}",
            t * rows_of,
            packed.placement.tiles()
        )));
    }
    let n = routed_n(first_b, k, block, mode);
    let elem = crate::tile_op::matmul::result_elem(out);
    let mut outs: Vec<DramTensor> = Vec::with_capacity(bs.len());
    for _ in bs {
        outs.push(DramTensor::alloc_elem(alloc, t, n, elem)?);
    }
    let swapped = ROWS_SWAPPED.load(std::sync::atomic::Ordering::Relaxed);
    let aliased = PARTS_ALIASED.load(std::sync::atomic::Ordering::Relaxed);
    let mut all: Vec<Job> = Vec::new();
    // The row of `A` each job reads.
    let mut rows = Vec::new();
    let mut parts = Vec::with_capacity(bs.len());
    let built: Result<()> = bs
        .iter()
        .zip(&outs)
        .enumerate()
        .try_for_each(|(p, (b, c))| {
            // The negative control: every product after the first writes the first one's result.
            let c = match aliased && p > 0 {
                true => &outs[0],
                false => c,
            };
            let mut tile0 = None;
            for i in 0..t {
                let row = match t {
                    1 => packed.clone(),
                    _ => packed_row_of(packed, i, kt),
                };
                let (mut jobs, tile) = routed_row_jobs(
                    a,
                    &row,
                    b,
                    ids,
                    [row0 + i, k],
                    block,
                    mode,
                    route,
                    fidelity,
                    units,
                    idx_slot,
                    out,
                    c,
                    all.len(),
                )?;
                if t > 1 {
                    let at = if swapped { t - 1 - i } else { i };
                    scatter_one_row_to_row(&mut jobs, c, at)?;
                }
                tile0.get_or_insert(tile);
                rows.extend(std::iter::repeat_n(i, jobs.len()));
                all.extend(jobs);
            }
            // `A` is read from its packed rows, and itself not at all; each job reads its index tile.
            let mut part = crate::graph::OpDesc::new("routed matmul", [packed, *b, ids], [c]);
            if let Some(tile) = tile0 {
                part = part.with_tile(tile);
            }
            parts.push(part);
            Ok(())
        });
    built?;
    // Job `g` runs on unit `g % units` after job `g - units`. A job holding its row's `A` in one
    // slot for all its blocks (a streamed product's `GATHER_A_RESIDENT`) first reads it there,
    // while the job before on the unit may still be computing from that slot (the run's slot-reuse
    // waits keep a gather off the two halves' slots only): harmless when that job's row is the
    // same (the same bytes, as a one-row product's jobs all are, and each product's of one row),
    // a race when it is another row's (seen on ttsim: the earlier row's result wrong). There, an
    // empty list ends the unit's run of blocks (`Session`'s ownership regions: a run's reader
    // waits for its kernels), and the next row's run starts once the last's kernels are done.
    let units = units.max(1);
    for g in (units..all.len()).rev() {
        if rows[g] != rows[g - units] && holds_a(&all[g]) {
            all[g].insert(
                0,
                Step::List {
                    what: "routed rows' break",
                    entries: Vec::new(),
                },
            );
        }
    }
    let desc = match parts.len() {
        1 => parts.pop().expect("one part"),
        _ => crate::graph::OpDesc::ordered("routed matmul", parts),
    };
    Ok(JoinedWork {
        outs,
        jobs: all,
        desc,
    })
}

static PARTS_ALIASED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A negative control for a joined routed op ([`matmul_routed_joined`]): every product after the
/// first writes the first one's result, and says so, so its parts write one tensor from different
/// units with no barrier between them. Refused at submission (`graph::OpDesc::part_conflict`), or,
/// with that check off (`graph::probe_parts_undeclared`), at the capture's end
/// (`barriers::check_parts`). **Results wrong.** Process-wide; never for real work.
#[doc(hidden)]
pub fn probe_joined_parts_aliased(on: bool) {
    PARTS_ALIASED.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether any of `job`'s gathers holds its `A` resident ([`record::GATHER_A_RESIDENT`]): read
/// into its slot once, before the blocks that use it.
pub(crate) fn holds_a(job: &Job) -> bool {
    job.iter().any(|step| match step {
        Step::List { entries, .. } => {
            let mut i = 0;
            let mut held = false;
            while i < entries.len() {
                let h = entries[i];
                held |= matches!(h[0], record::GATHER | record::GATHER_INDEXED)
                    && h[1] & record::GATHER_A_RESIDENT != 0;
                i += record::len(h[0]).max(1);
            }
            held
        }
        Step::Kernel { .. } | Step::Transfer { .. } => false,
    })
}

static ROWS_SWAPPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A negative control for [`matmul_routed_rows`]: each row's output written to the mirrored row's
/// place (row `i` of `t` to row `t - 1 - i`). **Results wrong.** Process-wide; never for real work.
#[doc(hidden)]
pub fn probe_routed_rows_swapped(on: bool) {
    ROWS_SWAPPED.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The checks every routed product makes of its operands, for row `row` of `ids`.
fn routed_checks(
    a: &DramTensor,
    b: &DramTensor,
    ids: &DramTensor,
    [row, k]: [usize; 2],
    block: usize,
    mode: Routed,
    route: SrcRoute,
) -> Result<()> {
    let edge = |packed: Option<TileFormat>| packed.map_or(Elem::F32, Elem::Packed);
    a.expect("a routed matmul", edge(route.packed_a()))?;
    b.expect("a routed matmul", edge(route.packed_b()))?;
    ids.expect("a routed matmul's indices", Elem::I32)?;
    let [br, bc] = b.grid();
    let refuse = |why: String| Err(TensorError::Shape(format!("a routed matmul: {why}")));
    if a.rows > ROUTED_ROWS_MAX
        || a.cols % 32 != 0
        || b.rows % 32 != 0
        || (b.cols % 32 != 0 && mode == Routed::Columns)
    {
        return refuse(format!(
            "[{}, {}] @ [{}, {}]: one tile row, whole tiles",
            a.rows, a.cols, b.rows, b.cols
        ));
    }
    if row >= ids.rows || k == 0 || k > ids.cols.min(32) || block == 0 {
        return refuse(format!(
            "indices {row}, 0..{k} of [{}, {}] in blocks of {block} tiles",
            ids.rows, ids.cols
        ));
    }
    let bound = match mode {
        Routed::Columns if b.rows == a.cols && bc % block == 0 => bc / block,
        Routed::Rows if a.cols == k * block * 32 && br % block == 0 => br / block,
        _ => {
            return refuse(format!(
                "{mode:?} of [{}, {}] @ [{}, {}], {k} blocks of {block} tiles",
                a.rows, a.cols, b.rows, b.cols
            ))
        }
    };
    if k > bound {
        return refuse(format!("{k} of {bound} blocks"));
    }
    Ok(())
}

/// A routed product's result columns: `k` blocks of `block` tiles (columns), or `b`'s (rows).
fn routed_n(b: &DramTensor, k: usize, block: usize, mode: Routed) -> usize {
    match mode {
        Routed::Columns => k * block * 32,
        Routed::Rows => b.cols,
    }
}

/// The jobs of one row's routed product ([`routed_checks`] passed), `a`'s row read from `packed`,
/// writing `c`'s first tile row (as its `[1, N]` result), its jobs the `first`-th on of their op
/// (`TileOp::jobs_described`).
#[allow(clippy::too_many_arguments)]
fn routed_row_jobs(
    a: &DramTensor,
    packed: &DramTensor,
    b: &DramTensor,
    ids: &DramTensor,
    [row, k]: [usize; 2],
    block: usize,
    mode: Routed,
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
    idx_slot: u64,
    out: matmul::Out,
    c: &DramTensor,
    first: usize,
) -> Result<(Vec<Job>, crate::graph::TileDesc)> {
    use crate::tile_op::matmul::{Schedule, Side};
    let edge = |packed: Option<TileFormat>| packed.map_or(Elem::F32, Elem::Packed);
    let [br, bc] = b.grid();
    let (kt, nt, bound) = match mode {
        Routed::Columns => (a.cols / 32, k * block, bc / block),
        Routed::Rows => (k * block, bc, br / block),
    };
    let [m, kk, n] = [1, kt * 32, nt * 32];
    let (staging, _, [_, kc, nc]) = chunk_plan([m, kk, n], route, fidelity, units, false, None)?;
    let schedule = match mode {
        // Each output column's `K` chain is the plain product's whatever the cut: column runs cut
        // at the blocks, `K` whole where it fits, or one column a job, `K` streamed.
        Routed::Columns if kc >= kt => {
            let runs = thin_runs([1, kt, nt], [kc, nc], staging, units).unwrap_or_else(|| {
                (0..nt)
                    .step_by(nc.max(1))
                    .map(|j| j..(j + nc).min(nt))
                    .collect()
            });
            let cut: Vec<std::ops::Range<usize>> = runs
                .into_iter()
                .flat_map(|r| {
                    let mut pieces = Vec::new();
                    let mut j = r.start;
                    while j < r.end {
                        let end = r.end.min((j / block + 1) * block);
                        pieces.push(j..end);
                        j = end;
                    }
                    pieces
                })
                .collect();
            let width = cut.iter().map(|r| r.len()).max().unwrap_or(1);
            Schedule::Blocks {
                block: [1, width],
                cols: Some(cut),
                staging,
                resident_a: false,
                b_by_column: false,
                allow_mop: false,
            }
        }
        Routed::Columns => {
            let limit = packed_k_block(kt, None, route, fidelity)?;
            let (kq, _) = stream_chunks(kt, limit, route, fidelity)?;
            Schedule::Stream { kq, cols: None }
        }
        // `K` in chunks that divide a block, so each chunk's gather lies in one: the largest whose
        // layout and programs fit, an even number of them (a unit's columns alternate halves).
        Routed::Rows => {
            let kq = (1..=block)
                .rev()
                .filter(|d| block % d == 0 && (kt / d) % 2 == 0)
                .find(|&d| stream_chunk_fits(kt, d, route, fidelity).is_some())
                .ok_or_else(|| {
                    TensorError::Shape(format!(
                        "a routed matmul: no chunk of a {block}-tile block streams {kt} K tiles"
                    ))
                })?;
            Schedule::Stream { kq, cols: None }
        }
    };
    let mut op = crate::tile_op::matmul(
        Side {
            at: a.tensor_ref(),
            transposed: false,
            elem: edge(route.packed_a()),
            live_rows: false,
        },
        Side {
            at: b.tensor_ref(),
            transposed: false,
            elem: edge(route.packed_b()),
            live_rows: false,
        },
        [m, kk, n],
        route,
        fidelity,
        false,
        Some(packed.tensor_ref()),
        schedule,
        out,
        crate::matmul::PackLayout::Tiles,
    )?;
    op.results[0].layout = crate::tile_op::Layout::Tiles(c.tensor_ref());
    let (jobs, tile) = op.jobs_described(units, Overlap::Off, first)?;
    let jobs = route_gathers(jobs, ids, [row, block, bound], mode, idx_slot, None, false)?;
    Ok((jobs, tile))
}

/// The tiles one packed row of `kt` tiles takes ([`packed_row_tensor`]).
fn packed_rows_slots(kt: usize) -> usize {
    kt.div_ceil(32)
}

/// Row `i`'s packed row in `packed`, a [`pack_rows`] result of `kt`-tile rows: a view of its tiles.
fn packed_row_of(packed: &DramTensor, i: usize, kt: usize) -> DramTensor {
    let s = packed_rows_slots(kt);
    DramTensor {
        rows: kt,
        cols: 32,
        elem: packed.elem,
        placement: packed.placement.borrowed_tiles(i * s, s),
        pad: std::cell::Cell::new(Pad::Undefined),
    }
}

/// A one-row product's jobs, built to write `c`'s first tile row whole (each [`record::SCATTER`]
/// of `c` one tile row from slots `stride` apart, the product's row in row 0 of each), made to
/// write only row `r` of `c` (`r < 32`): each scatter becomes, a tile column, two writes of row 0's
/// face-rows (faces 0 and 1) to row `r`'s (faces `2 (r / 16)` and `2 (r / 16) + 1`, row `r % 16`),
/// from the same slots on the same writer, so the other rows' outputs in the same tiles are left
/// as they are. Refused by name where a record names `c` in any other way (a partial's reload), or
/// a scatter is not one tile row.
fn scatter_one_row_to_row(jobs: &mut [Job], c: &DramTensor, r: usize) -> Result<()> {
    use tt_isa::dm::op;
    let enc = c.tensor_ref().encode();
    let nt = c.grid()[1];
    let row_bytes = packed_row_bytes(c.format());
    let face = 16 * row_bytes;
    let (r, ports) = (r as u64, tt_isa::dram::PORTS as u64);
    let names_c =
        |e: &[[u32; 8]], i: usize| e.get(i + 1) == Some(&enc[0]) && e.get(i + 2) == Some(&enc[1]);
    for job in jobs.iter_mut() {
        for step in job.iter_mut() {
            let Step::List { entries, .. } = step else {
                continue;
            };
            let mut out = Vec::with_capacity(entries.len());
            let mut i = 0;
            while i < entries.len() {
                let h = entries[i];
                let n = record::len(h[0]).max(1);
                if !(record::is_record(h[0]) && names_c(entries, i)) {
                    out.extend_from_slice(&entries[i..(i + n).min(entries.len())]);
                    i += n;
                    continue;
                }
                let [_, at, stride, i0, rows, j0, cols, _] = h.map(u64::from);
                if h[0] != record::SCATTER || i0 != 0 || rows != 1 || (j0 + cols) as usize > nt {
                    return Err(TensorError::Shape(format!(
                        "a routed matmul of rows: its record {:#x} names its result other than \
                         as one tile row's scatter",
                        h[0]
                    )));
                }
                for j in 0..cols {
                    let dst = c.tile(0, (j0 + j) as usize);
                    for half in 0..2 {
                        let f = 2 * (r / 16) + half;
                        out.push([
                            op::WRITE,
                            dst.channel().index() as u32,
                            ((j0 + j + half) % ports) as u32,
                            (dst.offset() + TILE_DATA + f * face + (r % 16) * row_bytes) as u32,
                            (at + j * stride + half * face) as u32,
                            row_bytes as u32,
                            0,
                            0,
                        ]);
                    }
                }
                i += 3;
            }
            *entries = out;
        }
    }
    Ok(())
}

/// Each of `jobs`' `GATHER`s as a [`record::GATHER_INDEXED`] of the block it reads (`B`'s first
/// `k` blocks stand for the chosen ones), each job reading the index's tile into `idx_slot` before
/// its first, or with `ids_once` the first job alone (the jobs run on one unit, in order, and the
/// slot is outside the arena): see [`matmul_routed`]. With `skip`, an index at or past it reads
/// nothing ([`matmul_grouped`]).
pub(crate) fn route_gathers(
    mut jobs: Vec<Job>,
    ids: &DramTensor,
    [row, block, bound]: [usize; 3],
    mode: Routed,
    idx_slot: u64,
    skip: Option<usize>,
    ids_once: bool,
) -> Result<Vec<Job>> {
    let ct = ids.grid()[1];
    let refs = ids.tensor_ref().encode();
    let read = [
        [
            record::READ_RUN,
            ((row / 32) * ct) as u32,
            1,
            idx_slot as u32,
            0,
            ct as u32,
            0,
            0,
        ],
        refs[0],
        refs[1],
    ];
    // Row `q` of the slot's tile, read as row 0 of an `idx_at` moved by its place in the face
    // layout (as `SELECT_ROWS` reads a row of indices).
    let q = row % 32;
    let idx_at = idx_slot as u32 + ((q / 16 * 512 + q % 16 * 16) * 4) as u32;
    let block = block as u32;
    let wrong = |why: &str| TensorError::Shape(format!("a routed matmul's gather {why}"));
    let mut first = true;
    for job in &mut jobs {
        first |= !ids_once;
        for step in job.iter_mut() {
            let entries = match step {
                Step::List { entries, .. } => entries,
                Step::Transfer { .. } | Step::Kernel { .. } => continue,
            };
            let mut out = Vec::with_capacity(entries.len() + 4);
            let mut i = 0;
            while i < entries.len() {
                let n = record::len(entries[i][0]).max(1);
                let mut rec = entries[i..(i + n).min(entries.len())].to_vec();
                i += n;
                if rec[0][0] != record::GATHER {
                    out.extend(rec);
                    continue;
                }
                if probing_skip_block_gathers() {
                    out.push([tt_isa::dm::op::WAIT, 0, 0, 0, 0, 0, 0, 0]);
                    continue;
                }
                let flags = rec[0][1];
                if flags & (2 | record::GATHER_B_RESIDENT | record::GATHER_PREFETCH) != 0 {
                    return Err(wrong("reads a transposed, resident or prefetched B"));
                }
                let r = match mode {
                    Routed::Columns => {
                        let (j0, cols) = (rec[0][6], rec[0][7]);
                        if j0 % block + cols > block {
                            return Err(wrong("crosses a block's columns"));
                        }
                        rec[0][6] = j0 % block;
                        j0 / block
                    }
                    Routed::Rows => {
                        let (at, ct) = (rec[3][2], rec[3][3]);
                        let tile_row = at / ct;
                        if tile_row % block + record::gather_kt(flags) > block {
                            return Err(wrong("crosses a block's rows"));
                        }
                        rec[3][2] = (tile_row % block) * ct + at % ct;
                        tile_row / block
                    }
                };
                if first {
                    out.extend_from_slice(&read);
                    first = false;
                }
                rec[0][0] = record::GATHER_INDEXED;
                rec.push([
                    idx_at,
                    r,
                    block,
                    bound as u32,
                    match mode {
                        Routed::Columns => record::GATHER_INDEXED_COLUMNS,
                        Routed::Rows => record::GATHER_INDEXED_ROWS,
                    },
                    skip.map_or(0, |s| s as u32),
                    0,
                    0,
                ]);
                out.extend(rec);
            }
            *entries = out;
        }
    }
    Ok(jobs)
}
