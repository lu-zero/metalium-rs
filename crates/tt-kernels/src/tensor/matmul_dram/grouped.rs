//! Grouped products: pages of rows, each page by the block its id names.

use tt_isa::dm::{record, TILE_DATA, TILE_SLOT};
use tt_isa::format::TileFormat;

use super::k_blocks::k_block_size;
use super::routed::{holds_a, route_gathers, Routed};
use crate::matmul::{self, Fidelity, SrcRoute, Staging};
use crate::tensor::alloc::DramAlloc;
use crate::tensor::error::{Result, TensorError};
use crate::tensor::layout::Layout;
use crate::tensor::work::{blocks, Job, Step, Work};
use crate::tensor::{DramTensor, Elem};

/// A **grouped** product (`docs/guide/mixture-of-experts.md`):
/// `a`'s tile rows are pages, each up to 32 tokens routed to one expert, and page `p` is multiplied
/// by the block of `b` that `pid`'s row `p` names on the card (an `[P, 1]` I32 tensor). `Columns`:
/// `[32, K] @ [K, block 32]`, a mixture-of-experts layer's `gate` or `up` for the page's expert,
/// into tile row `p` of a `[P 32, block 32]` result. `Rows`: `[32, block 32] @ [block 32, N]`, its
/// `down`, into tile row `p` of a `[P 32, N]` result. Each page is the plain product of its tile
/// row against block 0, its jobs' gathers then read the page's block
/// ([`record::GATHER_INDEXED`], [`route_gathers`]), so a page streams its expert's weights once
/// for all its tokens, where [`matmul_routed_rows`] streams a token's experts once a token. An
/// index at or past `b`'s blocks stops the mover (`DOMAIN`) before it reads: a page of no tokens
/// names a block the caller keeps zero, or any valid one (its rows are never read).
///
/// With `skip` (`docs/guide/mixture-of-experts.md`), a page whose id is that block or past it holds
/// no tokens (`route::Unused::ZeroBlock`'s id): it reads neither `A` nor `B`
/// ([`record::GATHER_INDEXED`]'s skip word) and its rows of the result are undefined, its kernels
/// run on what their slots hold. The last page, always unused, is still read and computed as named:
/// its last row is the slot every pick not on the card reads (a zero row against a zero weight).
/// Unless `skip` is `b`'s blocks (`route::Unused::Skipped`: one card, no zero block, no pick off
/// the card): then its id names no block and it is skipped as the others are.
///
/// With `dense` (`docs/guide/storage-formats.md`), the result is not tiles but its rows laid
/// dense, as [`crate::index::dense_rows_jobs`] lays a table's (`[pages 32, ceil(N / 1024)]`
/// slots of 1,024 datums, row `r`'s datums in order in tile row `r`'s slots), for
/// [`crate::index::select_dense_jobs`] to pick rows from with no copy: each page's 32 rows are
/// written into their slots by its runs' writers, as [`RowsWrite`] says. With the untilize only
/// the pack and the writes differ: the reads (blocking, order, `A` held) and every datum computed
/// are the tiled product's, so the bits are its own. Face rows also narrow the runs to
/// [`FACE_ROWS_RUN`] tile columns, the same datums (`K` whole). An FP32 result with `K` whole in
/// `Dst` only.
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_grouped(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    b: &DramTensor,
    pid: &DramTensor,
    block: usize,
    mode: Routed,
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
    idx_slot: u64,
    out: matmul::Out,
    skip: Option<usize>,
    dense: Option<RowsWrite>,
) -> Result<Work> {
    let narrow = (dense == Some(RowsWrite::FaceRows)).then_some(FACE_ROWS_RUN);
    grouped_runs(
        alloc, a, b, pid, block, mode, route, fidelity, units, idx_slot, out, skip, dense, narrow,
    )
}

/// The most tile columns a run of a grouped product written as face rows
/// ([`RowsWrite::FaceRows`]) packs: its 64 writes a tile and its reads fit one packet with the
/// block's credits ([`tt_isa::dm::LIST_MAX`] entries). `K` is whole in `Dst`, so a narrower run
/// gives the same datums.
pub(crate) const FACE_ROWS_RUN: usize = 4;

/// [`matmul_grouped`] with its runs at most `narrow` tile columns wide.
#[allow(clippy::too_many_arguments)]
pub(in crate::tensor) fn grouped_runs(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    b: &DramTensor,
    pid: &DramTensor,
    block: usize,
    mode: Routed,
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
    idx_slot: u64,
    out: matmul::Out,
    skip: Option<usize>,
    dense: Option<RowsWrite>,
    narrow: Option<usize>,
) -> Result<Work> {
    let edge = |packed: Option<TileFormat>| packed.map_or(Elem::F32, Elem::Packed);
    a.expect("a grouped matmul", edge(route.packed_a()))?;
    b.expect("a grouped matmul", edge(route.packed_b()))?;
    let [br, bc] = b.grid();
    let pages = a.rows / 32;
    let (k, n, bound) = match mode {
        Routed::Columns => (a.cols, block * 32, bc / block.max(1)),
        Routed::Rows => (block * 32, b.cols, br / block.max(1)),
    };
    if block == 0
        || a.rows % 32 != 0
        || pages == 0
        || a.cols % 32 != 0
        || b.cols % 32 != 0
        || b.rows % 32 != 0
        || bound == 0
        || match mode {
            Routed::Columns => a.cols != b.rows || bc % block != 0,
            Routed::Rows => a.cols != block * 32 || br % block != 0,
        }
    {
        return Err(TensorError::Shape(format!(
            "a grouped matmul: pages [{}, {}] against [{}, {}] in blocks of {block} tiles ({mode:?}): \
             whole tile rows of `A`, whole blocks of `B`",
            a.rows, a.cols, b.rows, b.cols
        )));
    }
    if pid.elem != Elem::I32 || pid.rows < pages {
        return Err(TensorError::Shape(format!(
            "a grouped matmul of {pages} pages: their ids an I32 [pages, 1] tensor, not {:?} [{}, {}]",
            pid.elem, pid.rows, pid.cols
        )));
    }
    if let Some(skip) = skip {
        if skip == 0 || skip > bound {
            return Err(TensorError::Shape(format!(
                "a grouped matmul skipping pages that name block {skip} or past: 1 to {bound}"
            )));
        }
    }
    let [mt, kt, nt] = [1, k / 32, n / 32];
    let shape = matmul::plan_in([32, k, n], route, fidelity, Staging::Slots)
        .ok_or_else(|| TensorError::Shape(format!("[32, {k}] @ [{k}, {n}] fits no chunk")))?;
    let [mc, kc, nc] = shape.tiles;
    // `K` blocks that never cross one of `B`'s row blocks (`Rows`: `K` is one block, so any cut of
    // it from 0 does not).
    let kc = if kc < kt {
        k_block_size(kc, route, fidelity)?
    } else {
        kc
    };
    // A page's blocks all on one unit, in a row, its `A` held across them
    // (`record::GATHER_A_RESIDENT`, `K` whole): the page reads its `A` once and its block once.
    // Its blocks dealt over the units instead read its `A` once a block (the first form:
    // 18 times a page at Inkling 2 Mini's `gate`, 518 of a product's 811 MB, profile
    // `1797668322`). Pages go to units in turn but the last ([`page_unit`]), a unit's pages one
    // after another.
    //
    // A `B` laid by column is read by column, each of a job's columns in pieces of up to 16 KiB
    // where it read a tile a request, and the page's id once, by its first job: 0.38 (one unit
    // reading) to 0.77 (120) of a page's time at Qwen4's shapes (card 0, `1797737273`;
    // `docs/guide/mixture-of-experts.md`).
    // `K` whole only: a `K` block is a part of a column.
    let by_column = b.placement.layout() == Layout::ByColumn && kc == kt;
    if dense.is_some() && (out != matmul::Out::Fp32 || kc < kt) {
        return Err(TensorError::Shape(format!(
            "a grouped matmul written as dense rows: an FP32 result with `K` whole in `Dst`, \
             not {out:?} with [32, {k}] @ [{k}, {n}] in `K` blocks of {kc} tiles"
        )));
    }
    let plan = crate::tile_op::matmul::Plan {
        tiles: [mt, kt, nt],
        m: 32,
        block: blocks([mt, nt], [mc, narrow.map_or(nc, |w| nc.min(w))], 1),
        k_block: kc,
        staging: Staging::Slots,
        units: 1,
        route,
        fidelity,
        allow_mop: false,
        thin: 0,
        resident_a: true,
        b_by_column: by_column,
        col_runs: None,
        unpack_b: false,
        packed_a: None,
        stream_k: false,
        busy: Vec::new(),
        deal: None,
        out,
        pack: match dense {
            Some(RowsWrite::Untilize) => matmul::PackLayout::Rows,
            Some(RowsWrite::FaceRows) | None => matmul::PackLayout::Tiles,
        },
        share: None,
    };
    let c = match dense {
        None => DramTensor::alloc_elem(
            alloc,
            pages * 32,
            n,
            crate::tile_op::matmul::result_elem(out),
        )?,
        // A slot a row for every 32 tile columns ([`crate::index::dense_rows_jobs`]).
        Some(_) => DramTensor::alloc_elem(alloc, pages * 32 * 32, nt.div_ceil(32) * 32, Elem::F32)?,
    };
    let units = units.max(1);
    // Each unit's jobs in order; job `r` of unit `u` is laid at `r units + u` (job `j` runs on
    // unit `j % units`), a unit with fewer jobs given empty ones.
    let mut per_unit: Vec<Vec<(usize, Job)>> = vec![Vec::new(); units.min(pages)];
    let name = match dense {
        None => "grouped matmul",
        Some(_) => "grouped matmul to dense rows",
    };
    let mut desc = crate::graph::OpDesc::new(name, [a, b, pid], [&c]);
    for p in 0..pages {
        let mut ra = a.tensor_ref();
        ra.first += (p * a.grid()[1]) as u32;
        // Dense rows: the scatters name the result's first tile and are then made writes of the
        // page's rows (`dense_row_writes`).
        let mut rc = c.tensor_ref();
        if dense.is_none() {
            rc.first += (p * nt) as u32;
        }
        // The page's jobs as one unit's (the plan's one unit: its later blocks hold `A`), then
        // routed to its block.
        let mut page = Vec::new();
        let built = plan
            .push_jobs(&mut page, [ra, b.tensor_ref(), rc], [false, false])
            .and_then(|tile| {
                if let Some(how) = dense {
                    dense_row_writes(&mut page, rc, p, &c, how)?;
                }
                let skip = skip.filter(|&s| p + 1 < pages || s == bound);
                let of = [p, block, bound];
                let page = route_gathers(page, pid, of, mode, idx_slot, skip, by_column)?;
                per_unit[page_unit(p, pages, units)].extend(page.into_iter().map(|job| (p, job)));
                Ok(tile)
            });
        let tile = built?;
        desc = desc.with_tile(tile)
    }
    let rounds = per_unit.iter().map(Vec::len).max().unwrap_or(0);
    let mut jobs: Vec<Job> = vec![Vec::new(); rounds * units];
    let mut page_of: Vec<usize> = vec![usize::MAX; rounds * units];
    for (u, js) in per_unit.into_iter().enumerate() {
        for (r, (p, job)) in js.into_iter().enumerate() {
            jobs[r * units + u] = job;
            page_of[r * units + u] = p;
        }
    }
    // As in [`matmul_routed_joined`]: a job holding its `A` resident while the job before on its
    // unit, another page's, may still compute from that slot waits for it.
    for g in (units..jobs.len()).rev() {
        if page_of[g] != page_of[g - units] && holds_a(&jobs[g]) {
            jobs[g].insert(
                0,
                Step::List {
                    what: "grouped pages' break",
                    entries: Vec::new(),
                },
            );
        }
    }
    Ok(Work { out: c, jobs, desc })
}

/// The unit that runs page `p` of a grouped product's `pages` ([`matmul_grouped`]): the pages in
/// turn, but the last to the unit least likely to hold a page that is read. A route table's used
/// pages come first and the last page is always read (it is never skipped), so that is, of the
/// units with the fewest pages, the one whose latest page is furthest on: the first idle unit, or
/// the last unit once every unit has one. No unit gets more pages than in turn, and no more of
/// them used, however many are (`the_last_page_goes_where_no_used_one_is`).
pub(crate) fn page_unit(p: usize, pages: usize, units: usize) -> usize {
    match p + 1 == pages {
        true => p.min(units - 1),
        false => p % units,
    }
}

/// How a grouped product written as dense rows ([`matmul_grouped`]'s `dense`) gets each run's
/// rows into their slots. Both write the same bytes to the same places.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum RowsWrite {
    /// The kernel packs its tiles as ever ([`matmul::PackLayout::Tiles`]); the writer writes
    /// each tile's 32 rows as their two 64-byte face rows: 64 writes a tile. What ttsim runs (it
    /// refuses the untilize), and on the card the untilize's cross-check; 64-byte writes are
    /// slow there (`docs/learnings/performance-log.md`).
    FaceRows,
    /// The kernel packs a run's tile row as 32 row-major rows, the packer's untilize
    /// ([`matmul::PackLayout::Rows`]), and the writer writes each row's piece of a slot in one
    /// write: 32 writes a run of up to 32 tile columns. Silicon only (`step369_pack_rows`).
    Untilize,
}

/// `jobs`' scatters of `rc` (one tile row of a page's result, from slots `stride` apart) made the
/// writes of page `page`'s rows into `dense` ([`crate::index::dense_rows_jobs`]' layout: tile row
/// `r` of the result is slot row `32 page + r`, its tile column `j` at slot `j / 32`, datums
/// `32 (j % 32)..`), as `how` says, from the same slots on the same writer. Refused by name where
/// a record names `rc` in any other way, or a scatter is not one tile row.
pub(crate) fn dense_row_writes(
    jobs: &mut [Job],
    rc: record::TensorRef,
    page: usize,
    dense: &DramTensor,
    how: RowsWrite,
) -> Result<()> {
    use tt_isa::dm::op;
    let enc = rc.encode();
    let names_rc =
        |e: &[[u32; 8]], i: usize| e.get(i + 1) == Some(&enc[0]) && e.get(i + 2) == Some(&enc[1]);
    let ports = tt_isa::dram::PORTS as u32;
    // A tile row's 32 FP32 datums.
    let row = 32 * 4u64;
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
                if !(record::is_record(h[0]) && names_rc(entries, i)) {
                    out.extend_from_slice(&entries[i..(i + n).min(entries.len())]);
                    i += n;
                    continue;
                }
                let [_, at, stride, i0, rows, j0, cols, _] = h.map(u64::from);
                if h[0] != record::SCATTER || i0 != 0 || rows != 1 {
                    return Err(TensorError::Shape(format!(
                        "a grouped matmul written as dense rows: its record {:#x} names its \
                         result other than as one tile row's scatter",
                        h[0]
                    )));
                }
                let mut port = 0u32;
                // Row `r`'s datums from `32 j + skip` on, `len` bytes from L1 `from`.
                let mut write = |r: u64, j: u64, skip: u64, from: u64, len: u64| {
                    let to = dense.tile(32 * page + r as usize, (j / 32) as usize);
                    out.push([
                        op::WRITE,
                        to.channel().index() as u32,
                        port,
                        (to.offset() + TILE_DATA + (j % 32) * row + 4 * skip) as u32,
                        from as u32,
                        len as u32,
                        0,
                        0,
                    ]);
                    port = (port + 1) % ports;
                };
                match how {
                    // Tile row `r` is face row `r % 16` of faces `2 (r / 16)` and `+ 1`.
                    RowsWrite::FaceRows => {
                        for k in 0..cols {
                            for r in 0..32 {
                                for half in 0..2 {
                                    let face = 2 * (r / 16) + half;
                                    let from = at + k * stride + (face * 256 + r % 16 * 16) * 4;
                                    write(r, j0 + k, 16 * half, from, row / 2);
                                }
                            }
                        }
                    }
                    // Row `r` of the run's block at `at + r 128 cols`, each piece within one slot.
                    RowsWrite::Untilize => {
                        if stride != TILE_SLOT {
                            return Err(TensorError::Shape(format!(
                                "a grouped matmul written as dense rows: its outputs {stride} \
                                 bytes apart, not a slot"
                            )));
                        }
                        let pitch = cols * row;
                        for r in 0..32 {
                            let mut j = j0;
                            while j < j0 + cols {
                                let end = (j0 + cols).min((j / 32 + 1) * 32);
                                write(r, j, 0, at + r * pitch + (j - j0) * row, (end - j) * row);
                                j = end;
                            }
                        }
                    }
                }
                i += 3;
            }
            *entries = out;
        }
    }
    Ok(())
}

/// What a grouped product's jobs ([`matmul_grouped`]) read and write, unit by unit, with the
/// pages' ids `pid` as the card would find them: each [`record::GATHER_INDEXED`] resolved by its
/// index (a skipped page's to nothing), each list counted as the movers expand it
/// ([`crate::profile_mode::OpBytes`]). The host's count: a capture's own count reads every index as 0.
pub(crate) fn grouped_bytes(
    jobs: &[Job],
    units: usize,
    pid: &[u32],
    idx_slot: u64,
) -> Vec<crate::profile_mode::OpBytes> {
    let units = units.max(1);
    let mut per_unit = vec![crate::profile_mode::OpBytes::default(); units];
    // The tile row of the ids each unit's index slot holds.
    let mut held = vec![0usize; units];
    for (j, job) in jobs.iter().enumerate() {
        let u = j % units;
        for step in job {
            let Step::List { entries, .. } = step else {
                continue;
            };
            let mut i = 0;
            while i < entries.len() {
                let n = record::len(entries[i][0]).max(1);
                let rec = &entries[i..(i + n).min(entries.len())];
                i += n;
                match rec[0][0] {
                    record::READ_RUN if u64::from(rec[0][3]) == idx_slot => {
                        held[u] = rec[0][1] as usize;
                        per_unit[u].count(rec);
                    }
                    record::GATHER_INDEXED => {
                        let row0 = held[u] * 32;
                        let mut index = |at: u32| {
                            let w = (u64::from(at) - idx_slot - TILE_DATA) / 4;
                            let (face, r) = (w / 256, (w % 256) / 16);
                            pid.get(row0 + (face / 2 * 16 + r) as usize)
                                .copied()
                                .unwrap_or(u32::MAX)
                        };
                        if let Ok(g) = record::indexed_gather(rec, &mut index) {
                            per_unit[u].count(&g);
                        }
                    }
                    _ => per_unit[u].count(rec),
                }
            }
        }
    }
    per_unit
}
