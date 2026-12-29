//! The indices of each row's largest `k` values, and the ops that take them.

use std::sync::Arc;

use tt_isa::dm::{record, TILE_SLOT};

use super::alloc::DramAlloc;
use super::error::{Result, TensorError};
use super::padding::{OpPadding, Pad, PadNeed};
use super::pick_normalize::{pick_normalize_fits, pick_normalize_jobs, PICK_NORMALIZE_TILES};
use super::work::{runs, share_semaphore_init, Job, Step, Work};
use super::{DramTensor, Elem};

/// [`top_k_ids`]' padding rules. It reads only each row's first `cols` columns (a column past the
/// end is the smallest key, never chosen) and computes the padding rows apart from the real ones,
/// so it needs nothing of the input's padding; its output's padding (columns `k..32`, rows past
/// the last) is undefined.
pub struct TopKIds;

impl OpPadding for TopKIds {
    fn requires(&self, _: usize) -> PadNeed {
        PadNeed::Any
    }
    fn produces(&self, _: &[&DramTensor]) -> Pad {
        Pad::Undefined
    }
}

/// Most tiles of a row one job of [`top_k_ids`] or [`top_k_partials`] reads: all of them sit in its
/// L1 at once, and its unpacker's program is a tile's each (as [`ARGMAX_RUN_MAX`]).
pub const TOP_K_RUN_MAX: usize = 32;

/// Most partials one job of [`top_k_fold`] or [`top_k_choose`] reads, all in its L1 at once (as
/// [`ARGMAX_FAN_IN`]): a row of up to `32 TOP_K_RUN_MAX TOP_K_FAN_IN` columns' partials are one
/// choice; a wider one's fold in levels first.
pub const TOP_K_FAN_IN: usize = 64;

/// One top-k job: row group `g` of tile row `tr` (which holds `rows` rows) of `input`, its tiles
/// `tiles`, through `prologue`, `body` a tile and `finish`, written to tile `(tr, at)` of `out`: the
/// whole tile where the tile row has one row group (four rows or fewer: the residency planner takes
/// such writes as it takes any op's), otherwise only the group's rows of the left face, and with
/// `both` of the right too (a partial's indices), each 256 bytes of face-rows.
#[allow(clippy::too_many_arguments)]
fn top_k_job(
    input: &DramTensor,
    group: [usize; 3],
    tiles: std::ops::Range<usize>,
    parts: [Vec<tt_isa::isa::Instruction>; 2],
    finish: &crate::code::Code,
    out: &DramTensor,
    at: usize,
    both: bool,
) -> Result<Job> {
    let arena = crate::l1::arena();
    top_k_job_in(input, group, tiles, parts, finish, out, at, both, arena).map(|(job, _)| job)
}

/// [`top_k_job`] with its slots planned in `arena`, and where they were placed: its input tiles
/// from `in_at`, its output tile at `out_at` ([`top_k_pick_normalize`] picks from them).
#[allow(clippy::too_many_arguments)]
fn top_k_job_in(
    input: &DramTensor,
    [tr, g, rows]: [usize; 3],
    tiles: std::ops::Range<usize>,
    [prologue, body]: [Vec<tt_isa::isa::Instruction>; 2],
    finish: &crate::code::Code,
    out: &DramTensor,
    at: usize,
    both: bool,
    arena: tt_isa::l1::Region,
) -> Result<(Job, crate::sfpu::reduce::Layout)> {
    use crate::sfpu::{reduce, topk};
    use tt_isa::dm::{op, TILE_DATA};
    let layout = reduce::plan_layout_in(1, tiles.len(), arena)
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (roles, loops) = topk::roles(
        &layout,
        tiles.len(),
        &prologue,
        &body,
        finish,
        &[crate::sfpu::kernel::OUT_ROW],
    );
    let ict = input.grid()[1];
    let ri = input.tensor_ref().encode();
    let gather = vec![
        [
            record::READ_RUN,
            (tr * ict + tiles.start) as u32,
            tiles.len() as u32,
            layout.in_at as u32,
            0,
            ict as u32,
            0,
            0,
        ],
        ri[0],
        ri[1],
    ];
    let oct = out.grid()[1];
    let write = if rows <= 4 {
        let ro = out.tensor_ref().encode();
        vec![
            [
                record::WRITE_RUN,
                (tr * oct + at) as u32,
                1,
                layout.out_at as u32,
                0,
                0,
                0,
                0,
            ],
            ro[0],
            ro[1],
        ]
    } else {
        let to = out.tile(tr, at);
        (0..if both { 2 } else { 1 })
            .map(|h| {
                let face_rows =
                    TILE_DATA + (((4 * g / 16) * 2 + h) * 1024 + (4 * g % 16) * 64) as u64;
                [
                    op::WRITE,
                    to.channel().index() as u32,
                    (g + h) as u32 % tt_isa::dram::PORTS as u32,
                    (to.offset() + face_rows) as u32,
                    (layout.out_at + face_rows) as u32,
                    256,
                    0,
                    0,
                ]
            })
            .collect()
    };
    let job = vec![
        Step::List {
            what: "top-k gather",
            entries: gather,
        },
        Step::Kernel {
            roles: Arc::new(roles),
            init: layout.init.clone(),
            mop: Box::new([None; 3]),
            loops: Arc::new(loops),
            half: None,
        },
        Step::List {
            what: "top-k write",
            entries: write,
        },
    ];
    Ok((job, layout))
}

/// Each tile row's rows and their row groups: `(tile row, group, rows in the tile row)`.
fn top_k_groups(rows: usize) -> impl Iterator<Item = [usize; 3]> {
    (0..rows.div_ceil(32)).flat_map(move |tr| {
        let n = (rows - 32 * tr).min(32);
        (0..n.div_ceil(4)).map(move |g| [tr, g, n])
    })
}

fn top_k_check(a: &DramTensor, k: usize) -> Result<()> {
    a.expect("a top-k", Elem::F32)?;
    if k == 0 || k > crate::sfpu::topk::MAX_K || k > a.cols {
        return Err(TensorError::Shape(format!(
            "a top-{k} of [{}, {}]: 1 to {} indices, at most the row's",
            a.rows,
            a.cols,
            crate::sfpu::topk::MAX_K
        )));
    }
    Ok(())
}

/// The indices of each row's `k` largest elements of the F32 `a` (`[rows, cols]`, at most
/// [`TOP_K_RUN_MAX`] tiles wide), ascending, as an I32 `[rows, k]` ([`crate::sfpu::topk`]: argmax's
/// order, the first of equal keys): one job a group of four rows of a tile row, over the row's
/// tiles. A wider row is [`top_k_partials`], then [`top_k_fold`] levels, then [`top_k_choose`]. The
/// result's padding is undefined. (Each job of a decode step's row writing only its rows, a traced
/// MoE's router made the residency planner's capture take minutes, `residency::assign`; its one job
/// writes the whole tile.)
pub fn top_k_ids(alloc: &mut DramAlloc, a: &DramTensor, k: usize) -> Result<Work> {
    use crate::sfpu::topk;
    top_k_check(a, k)?;
    let ct = a.grid()[1];
    if ct > TOP_K_RUN_MAX {
        return Err(TensorError::Shape(format!(
            "a top-{k} of [{}, {}] in one op: rows of at most {} columns (wider: partials first)",
            a.rows,
            a.cols,
            32 * TOP_K_RUN_MAX
        )));
    }
    let out = DramTensor::alloc_elem(alloc, a.rows, k, Elem::I32)?;
    let jobs = top_k_groups(a.rows)
        .map(|[tr, g, n]| {
            let parts = [topk::prologue(0, k), topk::accumulate(g, a.cols - 1, k)];
            top_k_job(
                a,
                [tr, g, n],
                0..ct,
                parts,
                &topk::finish(g, k),
                &out,
                0,
                false,
            )
        })
        .collect::<Result<Vec<_>>>();
    let jobs = jobs?;
    let desc = crate::graph::OpDesc::new("top-k ids", [a], [&out]);
    Ok(Work { out, jobs, desc })
}

/// The columns each row leaves out when it keeps its `k` best ([`crate::sfpu::choose`]): `dense` is
/// [`pack_rows`]' result for rows of `cols` whole-tile F32 scores, `limits` an I32 `[rows, 1]`, row
/// `r`'s complete columns its first `limits[r]`. The result is a Bool in `dense`'s form, 1 where a
/// complete column is left out, its padding undefined. One job a row.
pub fn leave_out_rows(
    alloc: &mut DramAlloc,
    dense: &DramTensor,
    cols: usize,
    limits: &DramTensor,
    k: usize,
) -> Result<Work> {
    use crate::sfpu::choose;
    use tt_isa::dm::{op, TILE_DATA};
    dense.expect("a choice's scores", Elem::F32)?;
    limits.expect("a choice's limits", Elem::I32)?;
    let (rows, n) = (limits.rows, choose::tiles(cols));
    if cols == 0
        || n > choose::MAX_TILES
        || !(1..2048).contains(&k)
        || rows == 0
        || limits.cols != 1
        || dense.grid() != [rows * n, 1]
    {
        return Err(TensorError::Shape(format!(
            "the {k} best of {cols} columns a row: dense scores [{}, {}] and limits [{}, {}]; 1 to \
             2,047 of at most {} columns",
            dense.rows,
            dense.cols,
            limits.rows,
            limits.cols,
            1024 * choose::MAX_TILES
        )));
    }
    let layout = choose::plan_layout_in(n, crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (roles, loops) = choose::roles(&layout, cols, k);
    let (roles, loops) = (Arc::new(roles), Arc::new(loops));
    let out = DramTensor {
        elem: Elem::Bool,
        placement: alloc.alloc_slots(rows * n, TILE_SLOT)?,
        pad: std::cell::Cell::new(Pad::Undefined),
        ..*dense
    };
    let run = |what: u32, t: &DramTensor, r: usize, at: u64| {
        let t = t.tensor_ref().encode();
        [
            [what, (r * n) as u32, n as u32, at as u32, 0, 1, 0, 0],
            t[0],
            t[1],
        ]
    };
    let jobs = (0..rows)
        .map(|r| {
            let mut gather = run(record::READ_RUN, dense, r, layout.in_at).to_vec();
            // The face row that holds row `r`'s limit, to the slot's first.
            let (from, in_tile) = (limits.tile(r / 32, 0), r % 32);
            gather.push([
                op::READ,
                from.channel().index() as u32,
                (r % tt_isa::dram::PORTS as usize) as u32,
                (from.offset() + TILE_DATA) as u32
                    + (in_tile / 16 * 2048 + in_tile % 16 * 64) as u32,
                (layout.limit_at + TILE_DATA) as u32,
                64,
                0,
                0,
            ]);
            vec![
                Step::List {
                    what: "choice gather",
                    entries: gather,
                },
                Step::Kernel {
                    roles: roles.clone(),
                    init: layout.init.clone(),
                    mop: Box::new([None; 3]),
                    loops: loops.clone(),
                    half: None,
                },
                Step::List {
                    what: "choice write",
                    entries: run(record::WRITE_RUN, &out, r, layout.out_at).to_vec(),
                },
            ]
        })
        .collect();
    let desc = crate::graph::OpDesc::new("leave out", [dense, limits], [&out]);
    Ok(Work { out, jobs, desc })
}

/// Whether [`top_k_pick_normalize`] takes a router's `[rows, cols]` scores and `k`: one top-k job
/// (at most four rows) over a row [`top_k_ids`] takes in one op, and a pick
/// [`pick_normalize_fits`] takes.
pub fn top_k_pick_normalize_fits(rows: usize, cols: usize, k: usize) -> bool {
    (1..=4).contains(&rows)
        && cols.div_ceil(32) <= TOP_K_RUN_MAX
        && k <= crate::sfpu::topk::MAX_K
        && k <= cols
        && pick_normalize_fits(rows, cols, k)
}

/// A router's choice and its weights as one op on one unit, `(ids, weights)`: the indices of each
/// row's `k` largest elements of `select` ([`top_k_ids`]), then `source`'s elements at them
/// normalised ([`pick_normalize_rows`]: `p / (sum p + eps) * scale`) -- bit for bit those two
/// ops, the pick reading the top-k's indices from the tile its packer wrote and `source`'s tiles
/// from the slots its gather filled, where the two ops round-trip both through GDDR
/// (`docs/guide/mixture-of-experts.md`). `select` is `source` (one read) for
/// a softmax router (`tt_models::moe::softmax_routing`), `source` plus the selection bias for a
/// sigmoid router's (`sigmoid_routing`, Inkling's). The indices are written as [`top_k_ids`]
/// writes them, for the routed products. Refused unless [`top_k_pick_normalize_fits`].
pub fn top_k_pick_normalize(
    alloc: &mut DramAlloc,
    select: &DramTensor,
    source: &DramTensor,
    k: usize,
    eps: Option<f32>,
    scale: Option<f32>,
) -> Result<(Work, DramTensor)> {
    use crate::sfpu::topk;
    top_k_check(select, k)?;
    source.expect("a pick's normalisation", Elem::F32)?;
    if [source.rows, source.cols] != [select.rows, select.cols]
        || !top_k_pick_normalize_fits(select.rows, select.cols, k)
    {
        return Err(TensorError::Shape(format!(
            "a top-{k} and its pick of [{}, {}] from [{}, {}]: one to four rows of the same shape, \
             at most {} columns",
            select.rows,
            select.cols,
            source.rows,
            source.cols,
            32 * TOP_K_RUN_MAX.min(PICK_NORMALIZE_TILES)
        )));
    }
    let ct = select.grid()[1];
    let ids = DramTensor::alloc_elem(alloc, select.rows, k, Elem::I32)?;
    let out = DramTensor::alloc_elem(alloc, select.rows, k, Elem::F32)?;
    let job = {
        let arena = crate::l1::arena();
        let parts = [
            topk::prologue(0, k),
            topk::accumulate(0, select.cols - 1, k),
        ];
        let (mut job, layout) = top_k_job_in(
            select,
            [0, 0, select.rows],
            0..ct,
            parts,
            &topk::finish(0, k),
            &ids,
            0,
            false,
            arena,
        )?;
        let after = |a: u64| a.next_multiple_of(tt_isa::dram::ALIGN);
        let mut end = after((layout.in_at + ct as u64 * TILE_SLOT).max(layout.out_at + TILE_SLOT));
        let source_at = if source.placement == select.placement {
            layout.in_at
        } else {
            // `source`'s tiles beside `select`'s, read in the top-k's gather.
            let at = end;
            end = after(at + ct as u64 * TILE_SLOT);
            let Some(Step::List { entries, .. }) = job.first_mut() else {
                unreachable!("a top-k job begins with its gather");
            };
            let rs = source.tensor_ref().encode();
            entries.extend([
                [
                    record::READ_RUN,
                    0,
                    ct as u32,
                    at as u32,
                    0,
                    ct as u32,
                    0,
                    0,
                ],
                rs[0],
                rs[1],
            ]);
            at
        };
        if end >= arena.end {
            return Err(TensorError::Shape("a top-k's pick past the arena".into()));
        }
        let rest = tt_isa::l1::Region {
            name: arena.name,
            base: end,
            end: arena.end,
        };
        let mut pick = pick_normalize_jobs(
            source,
            &ids,
            &out,
            eps,
            scale,
            Some([layout.out_at, source_at]),
            rest,
        )?;
        job.append(&mut pick[0]);
        share_semaphore_init(&mut job);
        job
    };
    let desc = crate::graph::OpDesc::new("top-k pick normalize", [select, source], [&ids, &out]);
    Ok((
        Work {
            out,
            jobs: vec![job],
            desc,
        },
        ids,
    ))
}

/// A wide row's top-k, its first phase: each row's runs of tiles dealt over `units`
/// ([`runs`], at most [`TOP_K_RUN_MAX`] a run), each run's `k` best of each row as a partial tile
/// of the `[rows, 32 runs]` result (keys in columns `0..k`, the row's own indices, as floats, in
/// `16..16 + k`: [`crate::sfpu::topk::partial_finish`]).
pub fn top_k_partials(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    k: usize,
    units: usize,
) -> Result<Work> {
    use crate::sfpu::topk;
    top_k_check(a, k)?;
    let all = runs(a.grid()[1], units, TOP_K_RUN_MAX);
    let out = DramTensor::alloc(alloc, a.rows, 32 * all.len())?;
    let jobs = top_k_groups(a.rows)
        .flat_map(|[tr, g, n]| {
            all.iter()
                .enumerate()
                .map(move |(j, run)| ([tr, g, n], j, run.clone()))
        })
        .map(|(trg, j, run)| {
            let parts = [
                topk::prologue(32 * run.start, k),
                topk::accumulate(trg[1], a.cols - 1, k),
            ];
            top_k_job(
                a,
                trg,
                run,
                parts,
                &topk::partial_finish(trg[1], k),
                &out,
                j,
                true,
            )
        })
        .collect::<Result<Vec<_>>>();
    let jobs = jobs?;
    let desc = crate::graph::OpDesc::new("top-k partials", [a], [&out]);
    Ok(Work { out, jobs, desc })
}

/// A middle level of a wide row's top-k, for more partials than one choice takes
/// ([`TOP_K_FAN_IN`]), or for one that holds a row's `k` best with their values
/// ([`Session::top_k_pairs`](crate::session::Session::top_k_pairs)): each row's partials in runs of
/// at most that many, each run's `k` best a partial again. The order is total and every index the row's own, so the levels choose what one
/// choice over every partial would.
pub fn top_k_fold(alloc: &mut DramAlloc, partials: &DramTensor, k: usize) -> Result<Work> {
    use crate::sfpu::topk;
    let pt = partials.grid()[1];
    if pt < 2 || k == 0 || k > topk::MAX_K {
        return Err(TensorError::Shape(format!(
            "a top-{k} level over {pt} partials: at least two, up to {} a row",
            topk::MAX_K
        )));
    }
    let all = runs(pt, 1, TOP_K_FAN_IN);
    let out = DramTensor::alloc(alloc, partials.rows, 32 * all.len())?;
    let jobs = top_k_groups(partials.rows)
        .flat_map(|trg| {
            all.iter()
                .enumerate()
                .map(move |(j, run)| (trg, j, run.clone()))
        })
        .map(|(trg, j, run)| {
            let parts = [topk::prologue(0, k), topk::accumulate_pairs(trg[1], k)];
            top_k_job(
                partials,
                trg,
                run,
                parts,
                &topk::partial_finish(trg[1], k),
                &out,
                j,
                true,
            )
        })
        .collect::<Result<Vec<_>>>();
    let jobs = jobs?;
    let desc = crate::graph::OpDesc::new("top-k fold", [partials], [&out]);
    Ok(Work { out, jobs, desc })
}

/// A wide row's top-k, its choice: each row's partials (at most [`TOP_K_FAN_IN`];
/// [`top_k_fold`] makes fewer) merged, the `k` chosen indices ascending as an I32 `[rows, k]`.
pub fn top_k_choose(alloc: &mut DramAlloc, partials: &DramTensor, k: usize) -> Result<Work> {
    use crate::sfpu::topk;
    let pt = partials.grid()[1];
    if pt == 0 || pt > TOP_K_FAN_IN {
        return Err(TensorError::Shape(format!(
            "a top-k's choice over {pt} partials: 1 to {TOP_K_FAN_IN}"
        )));
    }
    let out = DramTensor::alloc_elem(alloc, partials.rows, k, Elem::I32)?;
    let jobs = top_k_groups(partials.rows)
        .map(|trg| {
            let parts = [topk::prologue(0, k), topk::accumulate_pairs(trg[1], k)];
            top_k_job(
                partials,
                trg,
                0..pt,
                parts,
                &topk::finish(trg[1], k),
                &out,
                0,
                false,
            )
        })
        .collect::<Result<Vec<_>>>();
    let jobs = jobs?;
    let desc = crate::graph::OpDesc::new("top-k choose", [partials], [&out]);
    Ok(Work { out, jobs, desc })
}

/// Each row of the F32 `a` as short lists that mostly hold its largest elements and tell when they do
/// ([`crate::sfpu::candidates`]): an F32 `[rows, WIDTH runs]`, a job a run of a tile row, each
/// reading its tiles once. The result's padding is undefined.
pub fn top_k_candidates(alloc: &mut DramAlloc, a: &DramTensor) -> Result<Work> {
    use crate::sfpu::{candidates, reduce, topk};
    use tt_isa::dm::{op, TILE_SLOT};
    // An entry's place in its run is eight bits of a word.
    const { assert!(TOP_K_RUN_MAX * candidates::KEEP <= 256) };
    a.expect("a row's candidates", Elem::F32)?;
    let [rt, ct] = a.grid();
    let runs = candidates::runs(ct, TOP_K_RUN_MAX);
    let last = (a.cols % 32 != 0).then_some(a.cols - 1);
    let body = candidates::accumulate(last, runs);
    let finish = crate::code::Code::plain(candidates::finish());
    let out = DramTensor::alloc(alloc, a.rows, candidates::WIDTH * runs)?;
    let job = |tr: usize, j: usize| -> Result<Job> {
        let mine: Vec<usize> = (0..)
            .map(|n| candidates::tile_of(j, n, runs))
            .take_while(|&t| t < ct)
            .collect();
        let outs = candidates::OUT_ROWS.len();
        let layout = reduce::plan_layout(outs, mine.len().div_ceil(outs))
            .map_err(|e| TensorError::Shape(e.to_string()))?;
        let prologue = candidates::prologue(j);
        let outs = &candidates::OUT_ROWS;
        let (roles, loops) = topk::roles(&layout, mine.len(), &prologue, &body, &finish, outs);
        let gather = mine.iter().enumerate().map(|(n, &t)| {
            let from = a.tile(tr, t);
            [
                op::READ,
                from.channel().index() as u32,
                n as u32 % tt_isa::dram::PORTS as u32,
                from.offset() as u32,
                (layout.in_at + n as u64 * TILE_SLOT) as u32,
                TILE_SLOT as u32,
                0,
                0,
            ]
        });
        let at = tr * out.grid()[1] + 2 * j;
        let to = out.tensor_ref().encode();
        let write = [
            record::WRITE_RUN,
            at as u32,
            2,
            layout.out_at as u32,
            0,
            0,
            0,
            0,
        ];
        Ok(vec![
            Step::List {
                what: "candidates gather",
                entries: gather.collect(),
            },
            Step::Kernel {
                roles: Arc::new(roles),
                init: layout.init.clone(),
                mop: Box::new([None; 3]),
                loops: Arc::new(loops),
                half: None,
            },
            Step::List {
                what: "candidates write",
                entries: vec![write, to[0], to[1]],
            },
        ])
    };
    let all = (0..rt).flat_map(|tr| (0..runs).map(move |j| (tr, j)));
    let jobs = all.map(|(tr, j)| job(tr, j)).collect::<Result<_>>()?;
    let desc = crate::graph::OpDesc::new("top-k candidates", [a], [&out]);
    Ok(Work { out, jobs, desc })
}
