//! A statistic of each row (RMS and its kin), whole or from parts.

use std::sync::Arc;

use tt_isa::dm::record;
use tt_isa::isa::Instruction;

use super::alloc::DramAlloc;
use super::error::{Result, TensorError};
use super::work::{Step, Work};
use super::{DramTensor, Elem};

/// Each row's `sqrt(mean(a a) + eps)` over its columns, `[rows, 1]`, on the SFPU
/// (`crate::sfpu::norm`): bit for bit `MUL(a, a)`, the sum over columns, `MUL_SCALAR(1/cols)`,
/// `ADD_SCALAR(eps)` and `SQRT`, with no tensor between them. A reduction's kernel, one job a
/// tile row: the mover reads the row, the kernel sums its squares and takes the statistic, the
/// mover writes the column. A row longer than one job takes (`sfpu::norm::fits`) is refused.
pub fn sfpu_rms(alloc: &mut DramAlloc, a: &DramTensor, eps: f32) -> Result<Work> {
    sfpu_row_statistic(alloc, a, crate::sfpu::norm::Statistic::Rms { eps })
}

/// [`sfpu_rms`] of any statistic of a row's sum of squares (`crate::sfpu::norm::Statistic`): an
/// L2 clip's factor as well as RMSNorm's statistic, `[rows, 1]`.
pub fn sfpu_row_statistic(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    stat: crate::sfpu::norm::Statistic,
) -> Result<Work> {
    use crate::sfpu::{norm, reduce};
    a.expect("a row statistic", Elem::F32)?;
    if !norm::fits(a.cols) {
        return Err(TensorError::Shape(format!(
            "a row of {} columns does not fit one row statistic job",
            a.cols
        )));
    }
    let [rt, per] = a.grid();
    let layout = reduce::plan_layout(1, per).map_err(|e| TensorError::Shape(e.to_string()))?;
    let (whole, last) = row_statistic_roles(a, stat, &layout);
    let out = DramTensor::alloc_elem(alloc, a.rows, 1, Elem::F32)?;
    let (ra, ro) = (a.tensor_ref(), out.tensor_ref());
    let jobs = (0..rt)
        .map(|k| {
            // As a reduction over columns gathers and scatters a run of one output. Whole
            // tiles even for a decode row: reading only its rows (`1024 + 64 r` bytes a tile)
            // measured slower, 21.0 us a 2048-wide row against 19.2 (`docs/learnings/performance-log.md`).
            let gather = [
                [
                    record::READ_RUN,
                    (k * per) as u32,
                    per as u32,
                    layout.in_at as u32,
                    0,
                    per as u32,
                    0,
                    0,
                ],
                ra.encode()[0],
                ra.encode()[1],
            ];
            let scatter = [
                [
                    record::WRITE_RUN,
                    k as u32,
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
            vec![
                Step::List {
                    what: "rms gather",
                    entries: gather.to_vec(),
                },
                Step::Kernel {
                    roles: match &whole {
                        Some(w) if k + 1 < rt => w.0.clone(),
                        _ => last.0.clone(),
                    },
                    init: layout.init.clone(),
                    mop: Box::new([None; 3]),
                    loops: match &whole {
                        Some(w) if k + 1 < rt => w.1.clone(),
                        _ => last.1.clone(),
                    },
                    half: None,
                },
                Step::List {
                    what: "rms scatter",
                    entries: scatter.to_vec(),
                },
            ]
        })
        .collect();
    let desc = crate::graph::OpDesc::new("rms", [a], [&out]);
    Ok(Work { out, jobs, desc })
}

/// The first op of a split row statistic (`sfpu::norm::splits`): the squares of each
/// `sfpu::norm::PART_TILES` tiles of a tile row summed by a job of its own, `[rows, 32 parts]`, a
/// part's 32 column sums a tile. [`row_statistic_of_parts`] is the second.
pub fn row_statistic_parts(alloc: &mut DramAlloc, a: &DramTensor) -> Result<Work> {
    use crate::sfpu::norm;
    a.expect("a split row statistic", Elem::F32)?;
    if !norm::splits(a.cols) {
        return Err(TensorError::Shape(format!(
            "a row of {} columns does not split into parts of {} tiles",
            a.cols,
            norm::PART_TILES
        )));
    }
    let [rt, per] = a.grid();
    let parts = per.div_ceil(norm::PART_TILES);
    let out = DramTensor::alloc_elem(alloc, a.rows, 32 * parts, Elem::F32)?;
    let runs: Vec<[usize; 3]> = (0..rt * parts)
        .map(|j| {
            let (row, first) = (j / parts, j % parts * norm::PART_TILES);
            [row, row * per + first, norm::PART_TILES.min(per - first)]
        })
        .collect();
    let jobs = statistic_jobs(a, &out, &runs, |tiles, rows| {
        (norm::math_part(tiles, rows), Vec::new())
    })?;
    let desc = crate::graph::OpDesc::new("rms_parts", [a], [&out]);
    Ok(Work { out, jobs, desc })
}

/// The second op of a split row statistic: each row's statistic, `[rows, 1]`, over `cols` columns
/// from [`row_statistic_parts`]' sums of them.
pub fn row_statistic_of_parts(
    alloc: &mut DramAlloc,
    parts: &DramTensor,
    cols: usize,
    stat: crate::sfpu::norm::Statistic,
) -> Result<Work> {
    use crate::sfpu::norm;
    parts.expect("a split row statistic's parts", Elem::F32)?;
    let [rt, per] = parts.grid();
    if !norm::splits(cols) || per != (cols / 32).div_ceil(norm::PART_TILES) {
        return Err(TensorError::Shape(format!(
            "{per} parts of a row of {cols} columns"
        )));
    }
    let out = DramTensor::alloc_elem(alloc, parts.rows, 1, Elem::F32)?;
    let runs: Vec<[usize; 3]> = (0..rt).map(|row| [row, row * per, per]).collect();
    let jobs = statistic_jobs(parts, &out, &runs, |tiles, rows| {
        norm::math_of_parts(tiles, cols, stat, rows)
    })?;
    let desc = crate::graph::OpDesc::new("rms", [parts], [&out]);
    Ok(Work { out, jobs, desc })
}

/// A job for each of `runs` (`[tile row, first tile, tiles]` of `a`), in the order of `out`'s
/// tiles: the run read, `math(tiles, rows)`'s programs (one an input tile, then the finishing one)
/// run over it, and one tile written. The tile rows but the last hold 32 rows.
#[allow(clippy::type_complexity)]
pub(crate) fn statistic_jobs(
    a: &DramTensor,
    out: &DramTensor,
    runs: &[[usize; 3]],
    math: impl Fn(usize, u32) -> (Vec<Vec<Instruction>>, Vec<Instruction>),
) -> Result<Vec<Vec<Step>>> {
    use crate::sfpu::reduce;
    let [rt, per] = a.grid();
    let (ra, ro) = (a.tensor_ref().encode(), out.tensor_ref().encode());
    // A program a run length and rows held: four at most.
    let mut made: std::collections::BTreeMap<(usize, usize), (StatRoles, reduce::Layout)> =
        Default::default();
    let mut jobs = Vec::with_capacity(runs.len());
    for (k, &[row, first, tiles]) in runs.iter().enumerate() {
        let rows = if row + 1 < rt {
            32
        } else {
            a.rows - 32 * (rt - 1)
        };
        if let std::collections::btree_map::Entry::Vacant(e) = made.entry((tiles, rows)) {
            let layout =
                reduce::plan_layout(1, tiles).map_err(|e| TensorError::Shape(e.to_string()))?;
            let roles_for = |rows: usize| -> StatRoles {
                let (sums, fin) = math(tiles, rows as u32);
                let (roles, loops) = reduce::roles_code(&layout, &sums, &fin);
                (Arc::new(roles), Arc::new(loops))
            };
            let fits = |r: &StatRoles| {
                let max = tt_isa::mailbox::PROGRAM_MAX as usize;
                r.0.iter().all(|p| p.len() <= max)
            };
            // Unrolled over a few rows' groups the programs can outgrow a slot: the whole tile
            // row's then, which compute each row the same way ([`row_statistic_roles`]).
            let limited = roles_for(rows);
            let roles = if fits(&limited) {
                limited
            } else {
                roles_for(32)
            };
            e.insert((roles, layout));
        }
        let ((roles, loops), layout) = &made[&(tiles, rows)];
        let run = |op: u32, first: usize, tiles: usize, at: u64, ct: usize| {
            [
                op,
                first as u32,
                tiles as u32,
                at as u32,
                0,
                ct as u32,
                0,
                0,
            ]
        };
        jobs.push(vec![
            Step::List {
                what: "rms part gather",
                entries: vec![
                    run(record::READ_RUN, first, tiles, layout.in_at, per),
                    ra[0],
                    ra[1],
                ],
            },
            Step::Kernel {
                roles: roles.clone(),
                init: layout.init.clone(),
                mop: Box::new([None; 3]),
                loops: loops.clone(),
                half: None,
            },
            Step::List {
                what: "rms part scatter",
                entries: vec![run(record::WRITE_RUN, k, 1, layout.out_at, 0), ro[0], ro[1]],
            },
        ]);
    }
    Ok(jobs)
}

/// A row statistic's role programs, as a kernel step holds them, and their block repeats
/// (`sfpu::reduce::roles_code`: a program's size does not grow with the row's tiles).
pub(super) type StatRoles = (Arc<[Vec<Instruction>; 3]>, Arc<[Vec<crate::code::Loop>; 3]>);

/// The role programs of a row statistic of `a` over `layout` (`sfpu::norm::math_of`): a whole tile
/// row's (`None` under 32 rows), and the last tile row's. A tile row's programs run over the row
/// groups its rows occupy: a ragged last tile row (a decode step's one row) has its own. Unrolled
/// over those row groups, its programs can outgrow a program slot (2048 columns at 18 to 31 rows;
/// the mover refuses the kernel with `PROGRAM`): there the whole tile row's, which compute each row
/// the same way.
fn row_statistic_roles(
    a: &DramTensor,
    stat: crate::sfpu::norm::Statistic,
    layout: &crate::sfpu::reduce::Layout,
) -> (Option<StatRoles>, StatRoles) {
    let valid = match a.cols % 32 {
        0 => 32,
        v => v as u32,
    };
    statistic_roles(a.rows, a.grid()[1], valid, stat, layout)
}

/// [`row_statistic_roles`] of a statistic over `per` tiles, the last one's first `valid`
/// columns, for a tensor of `rows` rows: a group's tiles of a grouped statistic.
pub(super) fn statistic_roles(
    rows: usize,
    per: usize,
    valid: u32,
    stat: crate::sfpu::norm::Statistic,
    layout: &crate::sfpu::reduce::Layout,
) -> (Option<StatRoles>, StatRoles) {
    use crate::sfpu::{norm, reduce};
    let roles_for = |rows: usize| -> StatRoles {
        let (squares, fin) = norm::math_of(per, valid, stat, rows as u32);
        let (roles, loops) = reduce::roles_code(layout, &squares, &fin);
        (Arc::new(roles), Arc::new(loops))
    };
    let whole = (rows >= 32).then(|| roles_for(32));
    let fits = |(roles, _): &StatRoles| {
        roles
            .iter()
            .all(|p| p.len() <= tt_isa::mailbox::PROGRAM_MAX as usize)
    };
    let last = match rows % 32 {
        0 => whole.clone().expect("a whole tile row"),
        r => {
            let limited = roles_for(r);
            if fits(&limited) {
                limited
            } else {
                whole.clone().unwrap_or_else(|| roles_for(32))
            }
        }
    };
    (whole, last)
}

/// [`sfpu_rms`] of one row of `cols` columns (whole tiles) from its packed layout (`packed`,
/// `[cols / 32, 32]`, [`pack_row`]): one job, `cols / 1024` tiles read where the row is
/// `cols / 32` entries. The same sums in the same order (`sfpu::norm::math_packed`), so bit for
/// bit [`sfpu_rms`]'s `[1, 1]`.
pub fn sfpu_rms_packed(
    alloc: &mut DramAlloc,
    packed: &DramTensor,
    cols: usize,
    eps: f32,
) -> Result<Work> {
    use crate::sfpu::{norm, reduce};
    packed.expect("a packed RMS statistic", Elem::F32)?;
    if cols % 32 != 0 || (packed.rows, packed.cols) != (cols / 32, 32) {
        return Err(TensorError::Shape(format!(
            "[{}, {}] is not a packed row of {cols} columns",
            packed.rows, packed.cols
        )));
    }
    let [pt, _] = packed.grid();
    let layout = reduce::plan_layout(1, pt).map_err(|e| TensorError::Shape(e.to_string()))?;
    let (squares, fin) = norm::math_packed(cols, eps);
    let roles = Arc::new(reduce::roles(&layout, &squares, &fin));
    let out = DramTensor::alloc_elem(alloc, 1, 1, Elem::F32)?;
    let (rp, ro) = (packed.tensor_ref(), out.tensor_ref());
    let gather = [
        [
            record::READ_RUN,
            0,
            pt as u32,
            layout.in_at as u32,
            0,
            1,
            0,
            0,
        ],
        rp.encode()[0],
        rp.encode()[1],
    ];
    let scatter = [
        [record::WRITE_RUN, 0, 1, layout.out_at as u32, 0, 0, 0, 0],
        ro.encode()[0],
        ro.encode()[1],
    ];
    let jobs = vec![vec![
        Step::List {
            what: "rms gather",
            entries: gather.to_vec(),
        },
        Step::Kernel {
            roles,
            init: layout.init.clone(),
            mop: Box::new([None; 3]),
            loops: Default::default(),
            half: None,
        },
        Step::List {
            what: "rms scatter",
            entries: scatter.to_vec(),
        },
    ]];
    let desc = crate::graph::OpDesc::new("rms_packed", [packed], [&out]);
    Ok(Work { out, jobs, desc })
}
