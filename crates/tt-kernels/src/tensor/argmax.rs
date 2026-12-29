//! The index of each row's largest value.

use std::sync::Arc;

use tt_isa::dm::record;

use super::alloc::DramAlloc;
use super::error::{Result, TensorError};
use super::work::{runs, Step, Work};
use super::{DramTensor, Elem};

/// Most tiles of a row one partial of [`argmax_partials`] reads: its programs are a tile's each.
pub const ARGMAX_RUN_MAX: usize = 32;

/// Phase 1 of a row's argmax ([`crate::sfpu::select`]): the `[rows, cols]` F32 rows `a` (`rows`
/// 1..=32, one tile row: a decode step's logits, or a batch's) dealt in runs of tiles over
/// `units`, each run's best key and its index (the row's own column) for each row, in a tile of
/// the `[rows, 32 runs]` result. One row takes the one-row programs, more the `*_rows` ones.
pub fn argmax_partials(alloc: &mut DramAlloc, a: &DramTensor, units: usize) -> Result<Work> {
    argmax_partials_from(alloc, a, units, 0)
}

/// [`argmax_partials`] of `a` read as columns `first..first + cols` of a wider row: each index
/// counted from `first`, so it is the wider row's own column (tensor parallelism's argmax of one
/// card's columns, `a` a column view of them). The partials combine with any other part's of the
/// row as one row's would: the order is total (the key, then the smaller index).
pub fn argmax_partials_from(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    units: usize,
    first: usize,
) -> Result<Work> {
    use crate::sfpu::{reduce, select};
    a.expect("an argmax", Elem::F32)?;
    if !(1..=32).contains(&a.rows) || a.cols == 0 {
        return Err(TensorError::Shape(format!(
            "an argmax of [{}, {}]: one tile row of rows",
            a.rows, a.cols
        )));
    }
    let rows = a.rows;
    let ct = a.grid()[1];
    let all = runs(ct, units, ARGMAX_RUN_MAX);
    let out = DramTensor::alloc(alloc, rows, 32 * all.len())?;
    let (ra, ro) = (a.tensor_ref(), out.tensor_ref());
    let mut jobs = Vec::with_capacity(all.len());
    let last = first + a.cols - 1;
    let (body, fold) = match rows {
        1 => (select::accumulate(last), select::fold()),
        _ => (select::accumulate_rows(last, rows), select::fold_rows(rows)),
    };
    for (j, run) in all.into_iter().enumerate() {
        let len = run.len();
        let layout = match reduce::plan_layout(1, len) {
            Ok(l) => l,
            Err(e) => {
                return Err(TensorError::Shape(e.to_string()));
            }
        };
        let (roles, loops) = select::roles(
            &layout,
            len,
            &match rows {
                1 => select::prologue(first + 32 * run.start),
                _ => select::prologue_rows(first + 32 * run.start, rows),
            },
            &body,
            &fold,
        );
        let (roles, loops) = (Arc::new(roles), Arc::new(loops));
        let gather = [
            [
                record::READ_RUN,
                run.start as u32,
                len as u32,
                layout.in_at as u32,
                0,
                ct as u32,
                0,
                0,
            ],
            ra.encode()[0],
            ra.encode()[1],
        ];
        let scatter = [
            [
                record::WRITE_RUN,
                j as u32,
                1,
                layout.out_at as u32,
                0,
                0,
                0,
                0,
            ],
            ro.encode()[0],
            ro.encode()[1],
        ];
        jobs.push(vec![
            Step::List {
                what: "argmax gather",
                entries: gather.to_vec(),
            },
            Step::Kernel {
                roles,
                init: layout.init.clone(),
                mop: Box::new([None; 3]),
                loops,
                half: None,
            },
            Step::List {
                what: "argmax scatter",
                entries: scatter.to_vec(),
            },
        ]);
    }
    let desc = crate::graph::OpDesc::new("argmax_partials", [a], [&out]);
    Ok(Work { out, jobs, desc })
}

/// Each row's argmax of a `[rows, cols]` F32 `a` of any number of rows, at most [`ARGMAX_RUN_MAX`]
/// tiles wide, as an I32 `[rows, 1]`: one op, a job a tile row that folds its tiles and chooses
/// ([`crate::sfpu::select::fold_index_rows`]).
pub fn argmax_tall(alloc: &mut DramAlloc, a: &DramTensor) -> Result<Work> {
    use crate::sfpu::{reduce, select};
    a.expect("an argmax", Elem::F32)?;
    let [rt, ct] = a.grid();
    if a.rows == 0 || a.cols == 0 || ct > ARGMAX_RUN_MAX {
        return Err(TensorError::Shape(format!(
            "an argmax of [{}, {}] in one op: rows of at most {} columns",
            a.rows,
            a.cols,
            32 * ARGMAX_RUN_MAX
        )));
    }
    let layout = reduce::plan_layout(1, ct).map_err(|e| TensorError::Shape(e.to_string()))?;
    let kernel = |rows: usize| {
        let (roles, loops) = select::roles(
            &layout,
            ct,
            &select::prologue_rows(0, rows),
            &select::accumulate_rows(a.cols - 1, rows),
            &select::fold_index_rows(rows),
        );
        Step::Kernel {
            roles: Arc::new(roles),
            init: layout.init.clone(),
            mop: Box::new([None; 3]),
            loops: Arc::new(loops),
            half: None,
        }
    };
    let out = DramTensor::alloc_elem(alloc, a.rows, 1, Elem::I32)?;
    let run = |what: u32, t: &DramTensor, first: usize, n: usize, at: u64| {
        let r = t.tensor_ref().encode();
        let stride = t.grid()[1] as u32;
        vec![
            [what, first as u32, n as u32, at as u32, 0, stride, 0, 0],
            r[0],
            r[1],
        ]
    };
    let whole = kernel(32);
    let jobs = (0..rt)
        .map(|tr| {
            let rows = (a.rows - 32 * tr).min(32);
            vec![
                Step::List {
                    what: "argmax gather",
                    entries: run(record::READ_RUN, a, tr * ct, ct, layout.in_at),
                },
                if rows == 32 {
                    whole.clone()
                } else {
                    kernel(rows)
                },
                Step::List {
                    what: "argmax scatter",
                    entries: run(record::WRITE_RUN, &out, tr, 1, layout.out_at),
                },
            ]
        })
        .collect();
    let desc = crate::graph::OpDesc::new("argmax_tall", [a], [&out]);
    Ok(Work { out, jobs, desc })
}

/// Most partials one job of [`argmax_fold`] or [`argmax_choose`] reads: all of them sit in its L1
/// at once, and its unpacker's program is a tile's each. A row of up to 2,048 tiles (65,536
/// columns) has at most this many partials ([`ARGMAX_RUN_MAX`] tiles a run over at most
/// `ARGMAX_UNITS` units), so its choice is one job; a wider row's partials fold in levels first.
pub const ARGMAX_FAN_IN: usize = 64;

/// One job of a row's argmax past its partials: `tiles` of `partials` (each a best key in row 0
/// and its index in row 4, or for more rows each row's in its even and odd columns) in order, the best kept as [`crate::sfpu::select::combine`] keeps it,
/// then `finish`, written to tile `at` of `out`.
fn argmax_combine_job(
    partials: &DramTensor,
    tiles: std::ops::Range<usize>,
    out: &DramTensor,
    at: usize,
    finish: &[tt_isa::isa::Instruction],
) -> Result<Vec<Step>> {
    use crate::sfpu::{reduce, select};
    let (len, pt) = (tiles.len(), partials.grid()[1]);
    let layout = reduce::plan_layout(1, len).map_err(|e| TensorError::Shape(e.to_string()))?;
    let rows = partials.rows;
    let (prologue, combine) = match rows {
        1 => (select::choice_prologue(), select::combine()),
        _ => (
            select::choice_prologue_rows(rows),
            select::combine_rows(rows),
        ),
    };
    let (roles, loops) = select::roles(&layout, len, &prologue, &combine, finish);
    let (rp, ro) = (partials.tensor_ref(), out.tensor_ref());
    let gather = [
        [
            record::READ_RUN,
            tiles.start as u32,
            len as u32,
            layout.in_at as u32,
            0,
            pt as u32,
            0,
            0,
        ],
        rp.encode()[0],
        rp.encode()[1],
    ];
    let scatter = [
        [
            record::WRITE_RUN,
            at as u32,
            1,
            layout.out_at as u32,
            0,
            0,
            0,
            0,
        ],
        ro.encode()[0],
        ro.encode()[1],
    ];
    Ok(vec![
        Step::List {
            what: "argmax choice gather",
            entries: gather.to_vec(),
        },
        Step::Kernel {
            roles: Arc::new(roles),
            init: layout.init.clone(),
            mop: Box::new([None; 3]),
            loops: Arc::new(loops),
            half: None,
        },
        Step::List {
            what: "argmax choice scatter",
            entries: scatter.to_vec(),
        },
    ])
}

/// A middle level of a row's argmax, for more partials than one choice takes
/// ([`ARGMAX_FAN_IN`]): `partials` in runs of at most that many, each run's best written as a
/// partial again ([`crate::sfpu::select::partial_out`]), one job a run. The best is a total
/// order's and every index is the row's own column, so the levels choose what one choice over
/// every partial would.
pub fn argmax_fold(alloc: &mut DramAlloc, partials: &DramTensor) -> Result<Work> {
    let pt = partials.grid()[1];
    if !(1..=32).contains(&partials.rows) || pt <= ARGMAX_FAN_IN {
        return Err(TensorError::Shape(format!(
            "an argmax level over [{}, {}]: one tile row of more than {ARGMAX_FAN_IN} partials",
            partials.rows, partials.cols
        )));
    }
    let all = runs(pt, 1, ARGMAX_FAN_IN);
    let out = DramTensor::alloc(alloc, partials.rows, 32 * all.len())?;
    let finish = match partials.rows {
        1 => crate::sfpu::select::partial_out(),
        rows => crate::sfpu::select::partial_out_rows(rows),
    };
    let jobs = all
        .into_iter()
        .enumerate()
        .map(|(j, run)| argmax_combine_job(partials, run, &out, j, &finish))
        .collect::<Result<Vec<_>>>()?;
    Ok(Work {
        desc: crate::graph::OpDesc::new("argmax_fold", [partials], [&out]),
        out,
        jobs,
    })
}

/// A row's partials (at most [`ARGMAX_FAN_IN`]) chosen among as one partial again, written to
/// tile `at` of `into` (an F32 tensor of the partials' rows the caller holds): one part of a row
/// split over cards, whose parts' partials, side by side, [`argmax_choose`] chooses among. The
/// work's `out` is an alias of `into`.
pub fn argmax_partial_into(partials: &DramTensor, into: &DramTensor, at: usize) -> Result<Work> {
    let pt = partials.grid()[1];
    let rows = partials.rows;
    if !(1..=32).contains(&rows) || pt == 0 || pt > ARGMAX_FAN_IN {
        return Err(TensorError::Shape(format!(
            "an argmax's partial over [{}, {}]: one tile row of at most {ARGMAX_FAN_IN} partials",
            partials.rows, partials.cols
        )));
    }
    into.expect("an argmax's partials", Elem::F32)?;
    if into.rows != rows || at >= into.grid()[1] {
        return Err(TensorError::Shape(format!(
            "an argmax's partial of {rows} rows into tile {at} of [{}, {}]",
            into.rows, into.cols
        )));
    }
    let finish = match rows {
        1 => crate::sfpu::select::partial_out(),
        _ => crate::sfpu::select::partial_out_rows(rows),
    };
    let job = argmax_combine_job(partials, 0..pt, into, at, &finish)?;
    Ok(Work {
        desc: crate::graph::OpDesc::new("argmax_partial", [partials], [into]),
        out: into.clone(),
        jobs: vec![job],
    })
}

/// Phase 2 of a row's argmax: one job over the partials' tiles, in order (at most
/// [`ARGMAX_FAN_IN`]; [`argmax_fold`] makes fewer); each row's chosen index as an I32 `[rows, 1]`.
pub fn argmax_choose(alloc: &mut DramAlloc, partials: &DramTensor) -> Result<Work> {
    let pt = partials.grid()[1];
    let rows = partials.rows;
    if !(1..=32).contains(&rows) || pt == 0 || pt > ARGMAX_FAN_IN {
        return Err(TensorError::Shape(format!(
            "an argmax's choice over [{}, {}]: one tile row of at most {ARGMAX_FAN_IN} partials",
            partials.rows, partials.cols
        )));
    }
    let out = DramTensor::alloc_elem(alloc, rows, 1, Elem::I32)?;
    let finish = match rows {
        1 => crate::sfpu::select::index_out(),
        _ => crate::sfpu::select::index_out_rows(rows),
    };
    let job = argmax_combine_job(partials, 0..pt, &out, 0, &finish)?;
    Ok(Work {
        desc: crate::graph::OpDesc::new("argmax_choose", [partials], [&out]),
        out,
        jobs: vec![job],
    })
}
