//! Element-wise SFPU ops: operands, broadcasts, formats and jobs.

use std::sync::Arc;

use tt_isa::dm::record::TensorRef;
use tt_isa::dm::{record, TILE_DATA};

use super::alloc::DramAlloc;
use super::error::{Result, TensorError};
use super::matmul_dram::batched::block_ref;
use super::padding::Pad;
use super::work::{Step, Work};
use super::{DramTensor, Elem};
use crate::tile_op::distribute::Overlap;

/// What an element-wise op ([`sfpu_eltwise`]) computes: a `crate::kind` or
/// `sfpu::ops::kind_sfpu` op, and its scalar where it takes one.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Eltwise {
    pub kind: u32,
    pub scalar: f32,
    /// A second immediate, for the kinds that take two (`CLAMP`'s bounds,
    /// `HARD_SIGMOID`'s slope and offset); `0.0` for the rest.
    pub scalar2: f32,
}

/// What an element-wise op is once its operands' shapes are read: its kind
/// (`ADD_ROW` is `ADD` with a row broadcast) and how `b` meets `a` -- the same
/// shape, one row (`[1, cols]`), one column (`[rows, 1]`) or a block of whole
/// tile rows repeated down `a`'s (`[R, cols]`, `R` a multiple of 32 dividing
/// `a`'s rows), the last three only for the kinds that take one
/// (`sfpu::ops::broadcasts`). Refuses anything else.
pub fn broadcast_of(
    op: Eltwise,
    a: &DramTensor,
    b: Option<&DramTensor>,
) -> Result<(u32, crate::sfpu::ops::Broadcast)> {
    use crate::kind;
    use crate::sfpu::kernel::Operands;
    use crate::sfpu::ops::{broadcasts, Broadcast};
    eltwise_formats(
        op.kind,
        &[Some(a), b].into_iter().flatten().collect::<Vec<_>>(),
    )?;
    let binary = match crate::sfpu::ops::operands(op.kind) {
        Some(o) => o != Operands::Unary,
        None => {
            return Err(TensorError::Shape(format!(
                "no element-wise op {:#x}",
                op.kind
            )))
        }
    };
    let shape = |t: &DramTensor| (t.rows, t.cols);
    if let Some(r) = crate::sfpu::chain::get(op.kind).and_then(|c| c.reduces()) {
        reduction_rows(&r, &[Some(a), b].into_iter().flatten().collect::<Vec<_>>())?;
        return Ok((op.kind, Broadcast::None));
    }
    match (binary, b) {
        (false, _) => Ok((op.kind, Broadcast::None)),
        (true, None) => Err(TensorError::Shape("a binary op needs two operands".into())),
        (true, Some(b)) if op.kind == kind::ADD_ROW => {
            if shape(b) == (1, a.cols) {
                Ok((kind::ADD, Broadcast::Row))
            } else {
                Err(TensorError::Shape(format!(
                    "[{}, {}] + row [{}, {}]",
                    a.rows, a.cols, b.rows, b.cols
                )))
            }
        }
        (true, Some(b)) if shape(b) == shape(a) => Ok((op.kind, Broadcast::None)),
        (true, Some(b)) if broadcasts(op.kind) && shape(b) == (1, a.cols) => {
            Ok((op.kind, Broadcast::Row))
        }
        (true, Some(b)) if broadcasts(op.kind) && shape(b) == (a.rows, 1) => {
            Ok((op.kind, Broadcast::Col))
        }
        (true, Some(b)) if broadcasts(op.kind) && block_repeats(a, b).is_some() => {
            Ok((op.kind, Broadcast::Block))
        }
        (true, Some(b)) => Err(TensorError::Shape(format!(
            "[{}, {}] and [{}, {}]: neither the same shape nor a row, a column or a block of whole \
             tile rows to broadcast",
            a.rows, a.cols, b.rows, b.cols
        ))),
    }
}

/// Checks the operands of a chain with a row sum (`sfpu::chain::Chain::reduces`), in order: as
/// wide as each other, those read before the sum `r.rows` rows, those read after it one row. Its
/// result is then one row (`[1, cols]`), the tile row's.
pub fn reduction_rows(r: &crate::sfpu::chain::Reduction, operands: &[&DramTensor]) -> Result<()> {
    let cols = operands[0].cols;
    for (k, t) in operands.iter().enumerate() {
        let want = if r.before[k] { r.rows as usize } else { 1 };
        if t.cols != cols || t.rows != want {
            return Err(TensorError::Shape(format!(
                "a row sum over {} rows: operand {k} is [{}, {}], not [{want}, {cols}]",
                r.rows, t.rows, t.cols
            )));
        }
    }
    Ok(())
}

/// How many times `b`'s rows repeat down `a`'s, if `b` is a [`Broadcast::Block`] of `a`: as
/// wide, at least two repeats, and its rows whole tiles (so a repeat never splits one).
///
/// [`Broadcast::Block`]: crate::sfpu::ops::Broadcast::Block
pub fn block_repeats(a: &DramTensor, b: &DramTensor) -> Option<usize> {
    (b.cols == a.cols && b.rows % 32 == 0 && b.rows > 0 && b.rows < a.rows && a.rows % b.rows == 0)
        .then(|| a.rows / b.rows)
}

/// The element type `kind`'s output has.
pub(crate) fn output_elem(kind: u32) -> Elem {
    crate::sfpu::ops::elems(kind).out
}

/// How an element-wise op of `kind` holds its operands and its result, given them (roadmap W1,
/// native BF16 arithmetic; `sfpu::kernel::Formats`): FP32 when each operand is the type `kind`
/// takes; BF16 when every operand is BF16 and `kind` takes F32 alone, its result then BF16 where
/// `kind`'s is F32. A BF16 op computes the F32 op on its operands widened (`bf16::expand`) and
/// rounds its result once as `bf16::compress` does: bit for bit that composition. Refuses a BF16
/// operand beside another type, and one for a kind that takes another type.
pub(crate) fn eltwise_formats(
    kind: u32,
    operands: &[&DramTensor],
) -> Result<crate::sfpu::kernel::Formats> {
    use crate::sfpu::kernel::{Formats, Out};
    let name = || format!("element-wise op {kind:#x}");
    let sig = crate::sfpu::ops::elems(kind);
    if !operands.iter().any(|t| t.elem == Elem::BF16) {
        for (t, &want) in operands.iter().zip(sig.inputs) {
            t.expect(&name(), want)?;
        }
        return Ok(Formats::FP32);
    }
    if let Some(&other) = sig.inputs.iter().find(|&&e| e != Elem::F32) {
        return Err(TensorError::Elem {
            op: format!("{} (BF16 operands; it takes {:?})", name(), sig.inputs),
            got: Elem::BF16,
            wants: other,
        });
    }
    for t in operands {
        t.expect(&format!("{} on BF16 operands", name()), Elem::BF16)?;
    }
    let out = match sig.out {
        Elem::F32 => bf16_result(),
        _ => Out::Fp32,
    };
    Ok(Formats {
        input: crate::sfpu::kernel::Input::Bf16,
        out,
    })
}

/// [`eltwise_formats`] with the result's element type asked for: `None` or the type the op makes
/// on `operands` take [`eltwise_formats`]' formats; BF16 for an op whose result is F32 on F32
/// operands rounds that result once, ties-even, in `Dst` before a BF16 pack (`bf16_result`): bit
/// for bit the F32 op and then `bf16::compress`'s narrowing, with no F32 result written between
/// (a norm's or an activation's output that a product reads as its BF16 `A`). Refuses any other.
pub(crate) fn eltwise_formats_as(
    kind: u32,
    operands: &[&DramTensor],
    out: Option<Elem>,
) -> Result<crate::sfpu::kernel::Formats> {
    use crate::sfpu::kernel::Formats;
    let formats = eltwise_formats(kind, operands)?;
    let natural = result_elem(kind, formats);
    match out {
        None => Ok(formats),
        Some(e) if e == natural => Ok(formats),
        Some(Elem::BF16) if natural == Elem::F32 && !formats.input.packed() => Ok(Formats {
            input: crate::sfpu::kernel::Input::Fp32,
            out: bf16_result(),
        }),
        Some(e) => Err(TensorError::Elem {
            op: format!("element-wise op {kind:#x} asked for a {e:?} result"),
            got: e,
            wants: natural,
        }),
    }
}

/// How a result asked for as BF16 is made: [`Out::Bf16`](crate::sfpu::kernel::Out::Bf16), or
/// what [`probe_bf16_result`] names for a gate.
pub(crate) fn bf16_result() -> crate::sfpu::kernel::Out {
    use crate::sfpu::kernel::Out;
    match PROBE_BF16_RESULT.load(std::sync::atomic::Ordering::Relaxed) {
        1 => Out::Bf16AsFp32,
        2 => Out::Fp32,
        3 => Out::Bf16Unrounded,
        _ => Out::Bf16,
    }
}

/// The element type of `kind`'s result held as `formats` says.
pub(crate) fn result_elem(kind: u32, formats: crate::sfpu::kernel::Formats) -> Elem {
    use crate::sfpu::kernel::Out;
    match formats.out {
        Out::Bf16 | Out::Bf16Unrounded => Elem::BF16,
        Out::Bfp8 => Elem::BFP8,
        Out::Fp32 | Out::Bf16AsFp32 => output_elem(kind),
    }
}

static PROBE_BF16_RESULT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

static PROBE_TILE_CASTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The F32 <-> BF16 conversions a job a tile (`bf16::expand`, `bf16::compress`) instead of the
/// SFPU kernel's runs (`tile_op::cast`): the oracle `step270_native_bf16` holds the runs to.
/// Gates only.
#[doc(hidden)]
pub fn probe_tile_casts(on: bool) {
    PROBE_TILE_CASTS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn probing_tile_casts() -> bool {
    PROBE_TILE_CASTS.load(std::sync::atomic::Ordering::Relaxed)
}

/// What an element-wise op on BF16 operands makes of an F32 kind's result, and a product asked
/// for a BF16 result (`Session::matmul_dram_as`), for gates only (`step270_native_bf16`): `Bf16` (the default, and the only form outside a gate);
/// `Bf16AsFp32`, rounded and packed as FP32, the simulator's form since ttsim refuses the BF16
/// pack (`PACR` mode 0x105); and the negative controls `Fp32` (not rounded) and `Bf16Unrounded`
/// (packed as BF16 without the quantize, which the packer truncates).
#[doc(hidden)]
pub fn probe_bf16_result(out: crate::sfpu::kernel::Out) {
    use crate::sfpu::kernel::Out;
    let v = match out {
        Out::Bf16 => 0,
        Out::Bf16AsFp32 => 1,
        Out::Fp32 => 2,
        Out::Bf16Unrounded => 3,
        Out::Bfp8 => panic!("BFP8 is no way to make a BF16 result"),
    };
    PROBE_BF16_RESULT.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// Element-wise `a (op) b` -- or `a (op) scalar`, or a ternary op's `c` --
/// with everything in GDDR, on the SFPU: each run of tiles a job of three steps -- the
/// mover gathers the run's operands into L1 (`record::READ_RUN`), the
/// resident roles run the SFPU kernel over them (`crate::sfpu::kernel`), the
/// mover scatters the outputs (`record::WRITE_RUN`). `None` when the op has no
/// SFPU program.
///
/// The roles' programs are memoised by op, scalar and run length, so a
/// model's repeated ops reuse them, and so does the program cache.
#[allow(clippy::too_many_arguments)]
pub fn sfpu_eltwise(
    alloc: &mut DramAlloc,
    op: Eltwise,
    a: &DramTensor,
    b: Option<&DramTensor>,
    c: Option<&DramTensor>,
    units: usize,
    overlap: Overlap,
    twin: Option<&DramTensor>,
) -> Result<Option<Work>> {
    sfpu_eltwise_as(alloc, op, a, b, c, units, overlap, twin, None)
}

/// [`sfpu_eltwise`] with its result's element type asked for ([`eltwise_formats_as`]).
#[allow(clippy::too_many_arguments)]
pub fn sfpu_eltwise_as(
    alloc: &mut DramAlloc,
    op: Eltwise,
    a: &DramTensor,
    b: Option<&DramTensor>,
    c: Option<&DramTensor>,
    units: usize,
    overlap: Overlap,
    twin: Option<&DramTensor>,
    out: Option<Elem>,
) -> Result<Option<Work>> {
    let (kind, bcast) = broadcast_of(op, a, b)?;
    if crate::sfpu::integer::divides(kind) {
        if out.is_some_and(|e| e != output_elem(kind)) {
            return Err(TensorError::Shape(
                "integer division makes its own type alone".into(),
            ));
        }
        return sfpu_divide(alloc, Eltwise { kind, ..op }, a, b, bcast).map(Some);
    }
    match crate::tile_op::eltwise_as(
        op,
        BlockOperand::whole(a),
        b.map(BlockOperand::whole),
        c.map(BlockOperand::whole),
        twin,
        out,
    )? {
        Some(mut tile_op) => tile_op.build(alloc, units, overlap).map(Some),
        None => Ok(None),
    }
}

/// One operand of [`sfpu_eltwise_blocks`]: the `dims` block of `tensor` whose
/// top-left element is `at`, read where it lies ([`block_fits`]: on tile
/// boundaries, ragged only at the tensor's own edge) -- a gate's columns of a
/// fused projection, a head's columns of `q`.
#[derive(Copy, Clone, Debug)]
pub struct BlockOperand<'a> {
    pub tensor: &'a DramTensor,
    pub at: [usize; 2],
    pub dims: [usize; 2],
}

impl<'a> BlockOperand<'a> {
    /// All of `t`.
    pub fn whole(t: &'a DramTensor) -> Self {
        BlockOperand {
            tensor: t,
            at: [0, 0],
            dims: [t.rows, t.cols],
        }
    }

    /// The block as a tensor of its own for what reads only its shape, type
    /// and padding (`broadcast_of`, `OpPadding::produces`): never for its
    /// slots, whose row stride is the parent's. Its padding is the parent's
    /// where the block is ragged (only ever at the parent's edge), and none
    /// where it is whole tiles.
    pub fn shape_only(&self) -> DramTensor {
        let t = DramTensor {
            rows: self.dims[0],
            cols: self.dims[1],
            elem: self.tensor.elem,
            placement: self.tensor.placement.view(),
            pad: std::cell::Cell::new(self.tensor.pad()),
        };
        t.set_pad(self.tensor.pad());
        t
    }

    pub(crate) fn tensor_ref(&self, what: &str) -> Result<TensorRef> {
        block_ref(self.tensor, self.at, self.dims, what)
    }
}

/// The rows of each tile an element-wise op on a tensor of `rows` rows computes
/// ([`crate::sfpu::ops::code_for_rows`]): a single tile row's own rows (a decode step's `[1, W]`
/// activation is one of 32) where [`crate::sfpu::ops::row_limited_at`], else 32. Below 32 the
/// output's padding rows are whatever `Dst` held: `Pad::Undefined`.
pub fn eltwise_rows(kind: u32, rows: usize) -> u32 {
    if rows < 32 && crate::sfpu::ops::row_limited_at(kind, rows as u32) {
        rows as u32
    } else {
        32
    }
}

/// Checked full-width integer division. The packer publishes canonical
/// domain flags; NC validates them before scattering, without host reads.
fn sfpu_divide(
    alloc: &mut DramAlloc,
    op: Eltwise,
    a: &DramTensor,
    b: Option<&DramTensor>,
    bcast: crate::sfpu::ops::Broadcast,
) -> Result<Work> {
    use crate::sfpu::{
        kernel,
        ops::{self, Broadcast},
    };
    use tt_isa::dm::op as mover;
    if bcast == Broadcast::Block {
        return Err(TensorError::Shape(format!(
            "integer division {:#x} by a block of rows repeated: not implemented",
            op.kind
        )));
    }
    // Reserve C as an independent status buffer through Requirements. The
    // actual unary/binary role signature never gathers or unpacks a C input.
    let layout = kernel::plan_layout(1, kernel::Operands::Ternary)
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (operands, code) = ops::code2(op.kind, [op.scalar, op.scalar2]).expect("integer division");
    let (roles, loops) =
        kernel::roles_code_validated(&layout, operands, &code, true, kernel::Formats::FP32);
    let roles = Arc::new(roles);
    let loops = Arc::new(loops);
    let out = DramTensor::alloc_elem(alloc, a.rows, a.cols, Elem::I32)?;
    let [rt, ct] = a.grid();
    let ra = a.tensor_ref().encode();
    let rb = b.map(|t| t.tensor_ref().encode());
    let ro = out.tensor_ref().encode();
    let b_at = layout.b_at.expect("divisor operand");
    let flags_at = layout.c_at.expect("declared domain status slots");
    let mut jobs = Vec::new();
    for tile in 0..rt * ct {
        let read = |at: u64, flags: u32, reference: [[u32; 8]; 2]| {
            vec![
                [
                    record::READ_RUN,
                    tile as u32,
                    1,
                    at as u32,
                    flags,
                    ct as u32,
                    0,
                    0,
                ],
                reference[0],
                reference[1],
            ]
        };
        let mut gather = read(layout.a_at, 0, ra);
        if let Some(rb) = rb {
            let flags = match bcast {
                Broadcast::None | Broadcast::Block => 0,
                Broadcast::Row => 1,
                Broadcast::Col => 2,
            };
            gather.extend(read(b_at, flags, rb));
            if bcast == Broadcast::Row {
                // Materialize this one row within its local tile so the
                // long divide body can use the runner's compact row loop.
                for row in 1..32 {
                    for col in [0, 16] {
                        gather.push([
                            mover::COPY_WORDS,
                            (b_at + TILE_DATA + tt_isa::dm::face_index(0, col) as u64 * 4) as u32,
                            (b_at + TILE_DATA + tt_isa::dm::face_index(row, col) as u64 * 4) as u32,
                            16,
                            4,
                            4,
                            0,
                            0,
                        ]);
                    }
                }
            }
        }
        jobs.push(vec![
            Step::List {
                what: "integer division gather",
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
                what: "checked integer division scatter",
                entries: vec![
                    [
                        mover::CHECK_FLAGS,
                        flags_at as u32,
                        (a.rows - tile / ct * 32).min(32) as u32,
                        (a.cols - tile % ct * 32).min(32) as u32,
                        0,
                        0,
                        0,
                        0,
                    ],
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
                    ro[0],
                    ro[1],
                ],
            },
        ]);
    }
    out.set_pad(Pad::Undefined);
    let desc = crate::graph::OpDesc::new("integer divide", [a].into_iter().chain(b), [&out]);
    Ok(Work { out, jobs, desc })
}
