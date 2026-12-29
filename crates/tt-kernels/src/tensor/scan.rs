//! Inclusive scans down a matrix's rows.

use std::sync::Arc;

use tt_isa::dm::record;

use super::alloc::DramAlloc;
use super::error::{Result, TensorError};
use super::work::{Step, Work};
use super::DramTensor;

/// Inclusive scan down matrix rows. Each column tile is a job, so its
/// continuations stay on one unit. A WAIT protects every prior-output reload.
pub fn sfpu_scan(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    op: crate::sfpu::scan::ScanOp,
) -> Result<Work> {
    use crate::sfpu::{kernel, scan};
    use kernel::Operands;
    a.expect("a scan", op.elem())?;
    let [rt, ct] = a.grid();
    let first_layout =
        kernel::plan_layout(1, Operands::Unary).map_err(|e| TensorError::Shape(e.to_string()))?;
    let next_layout =
        kernel::plan_layout(1, Operands::Binary).map_err(|e| TensorError::Shape(e.to_string()))?;
    let first_roles = Arc::new(kernel::roles(
        &first_layout,
        Operands::Unary,
        &scan::program(op, true),
    ));
    let next_roles = Arc::new(kernel::roles(
        &next_layout,
        Operands::Binary,
        &scan::program(op, false),
    ));
    let out = DramTensor::alloc_elem(alloc, a.rows, a.cols, op.elem())?;
    let read = |tensor: &DramTensor, tile: usize, at: u64| {
        vec![
            [record::READ_RUN, tile as u32, 1, at as u32, 0, 0, 0, 0],
            tensor.tensor_ref().encode()[0],
            tensor.tensor_ref().encode()[1],
        ]
    };
    let mut jobs = Vec::new();
    for c in 0..ct {
        let mut steps = Vec::new();
        for r in 0..rt {
            let tile = r * ct + c;
            let layout = if r == 0 { &first_layout } else { &next_layout };
            let mut gather = read(a, tile, layout.a_at);
            if r > 0 {
                gather.insert(0, [tt_isa::dm::op::WAIT, 0, 0, 0, 0, 0, 0, 0]);
                gather.extend(read(&out, tile - ct, layout.b_at.expect("continuation B")));
            }
            steps.push(Step::List {
                what: "scan gather",
                entries: gather,
            });
            steps.push(Step::Kernel {
                roles: if r == 0 {
                    first_roles.clone()
                } else {
                    next_roles.clone()
                },
                init: layout.init.clone(),
                mop: Box::new([None; 3]),
                loops: Default::default(),
                half: None,
            });
            steps.push(Step::List {
                what: "scan scatter",
                entries: vec![
                    [
                        record::WRITE_RUN,
                        tile as u32,
                        1,
                        layout.out_at as u32,
                        0,
                        0,
                        0,
                        0,
                    ],
                    out.tensor_ref().encode()[0],
                    out.tensor_ref().encode()[1],
                ],
            });
        }
        jobs.push(steps);
    }
    let mut desc = crate::graph::OpDesc::new("scan", [a], [&out]);
    if rt > 1 {
        // Each tile row after the first reloads the row before it.
        desc = desc.reading(&out);
    }
    Ok(Work { out, jobs, desc })
}
