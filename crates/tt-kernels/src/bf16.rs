//! Physical BF16 tiles. This type cannot enter a 32-bit tensor transfer by
//! accident. Conversions run on Tensix; B/NC only copy the packed payload.
//! Conversion rounds ties-even, quiets NaNs and flushes BF16 subnormals to
//! signed zero, matching Blackhole late pack narrowing.
use std::sync::Arc;

use tt_isa::{
    backend::{self, Before, ConfigWords},
    cfg::generated::{global, thcon},
    dm::{op, TILE_DATA},
    dram::DramRange,
    isa::Instruction,
    sync::{self, Unit},
};

use crate::{
    datapath,
    sfpu::{kernel, Cond, Format, LReg, Program},
    tensor::{DramAlloc, DramTensor, Elem, Job, Pad, Placement, Result, Step, TensorError, Work},
};

/// 1024 two-byte datums, a 16-byte header and 64-byte slot alignment.
pub const TILE_SLOT: u64 = tt_isa::dm::BF16_TILE_SLOT;

/// A resident BF16 matrix, with an explicit physical allocation. It is
/// intentionally distinct from `DramTensor`'s 32-bit datum contract.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bf16Tensor {
    pub rows: usize,
    pub cols: usize,
    pub(crate) placement: Placement,
}

impl Bf16Tensor {
    /// As `DramTensor::write_to`.
    #[doc(hidden)]
    pub fn write_to(&self, w: &mut crate::codec::Writer) {
        w.len(self.rows);
        w.len(self.cols);
        self.placement.write_to(w);
    }

    /// As `DramTensor::read_from`.
    #[doc(hidden)]
    pub fn read_from(
        r: &mut crate::codec::Reader,
        of: &crate::lease::Restored,
    ) -> Option<Bf16Tensor> {
        Some(Bf16Tensor {
            rows: r.size()?,
            cols: r.size()?,
            placement: of.placement(r)?,
        })
    }

    pub fn rows_view(&self, first_row: usize, rows: usize) -> Result<Self> {
        let end = first_row
            .checked_add(rows)
            .ok_or_else(|| TensorError::Shape("BF16 row view overflow".into()))?;
        if rows == 0
            || first_row % 32 != 0
            || end > self.rows
            || (end % 32 != 0 && end != self.rows)
        {
            return Err(TensorError::Shape(
                "BF16 row view requires whole tile rows".into(),
            ));
        }
        let ct = self.cols.div_ceil(32);
        Ok(Self {
            rows,
            cols: self.cols,
            placement: self
                .placement
                .borrowed_tiles(first_row / 32 * ct, rows.div_ceil(32) * ct),
        })
    }
    pub fn tile_count(&self) -> usize {
        self.placement.tiles()
    }

    /// Physical slot range, useful for inspecting actual format bytes.
    pub fn slot(&self, tile: usize) -> DramRange {
        self.placement.slot(tile)
    }

    pub fn placement(&self) -> &Placement {
        &self.placement
    }
}

pub(crate) fn transfer(range: DramRange, read: bool, l1: u64, bytes: u32) -> [u32; 8] {
    [
        if read { op::READ } else { op::WRITE },
        range.channel().index() as u32,
        0,
        (range.offset() + if read { 0 } else { TILE_DATA }) as u32,
        (l1 + if read { 0 } else { TILE_DATA }) as u32,
        bytes,
        0,
        0,
    ]
}

/// Exact ties-even BF16 conversion on raw FP32 bits. Quiet NaNs retain their
/// sign/high payload and cannot become infinity when the payload is discarded.
fn quantize() -> Vec<Instruction> {
    quantize_code(0).expand()
}

/// [`quantize`] of the tile in `Dst` rows `row..row + 64`, in place, as a role's slot holds it:
/// the rounding every BF16 result takes once, before its pack (`sfpu::kernel::Out::Bf16`; roadmap
/// W1, native BF16 arithmetic). Built for the rows [`crate::sfpu::with_rows`] names, as the op's
/// own program before it is.
pub(crate) fn quantize_code(row: u32) -> crate::code::Code {
    let mut p = Program::new();
    p.for_each_row_group(64, |p, o| {
        let row = row + o;
        p.load(LReg::L0, Format::Int32, row);
        p.loadi_bits(LReg::L3, 0x7fffffff);
        p.and(LReg::L0, LReg::L3, LReg::L1);
        p.loadi_bits(LReg::L3, 0x7f800000);
        p.if_else(
            Cond::Less(LReg::L3, LReg::L1),
            |p| {
                p.loadi_bits(LReg::L3, 0x00400000);
                p.or(LReg::L0, LReg::L3, LReg::L0);
            },
            |p| {
                p.loadi_bits(LReg::L3, 0x10000);
                p.and(LReg::L0, LReg::L3, LReg::L1);
                p.loadi_bits(LReg::L3, (-16i32) as u32);
                p.shr_by(LReg::L3, LReg::L1);
                p.loadi_bits(LReg::L2, 0x7fff);
                p.iadd(LReg::L2, LReg::L1);
                p.iadd(LReg::L1, LReg::L0);
            },
        );
        p.loadi_bits(LReg::L3, 0xffff0000);
        p.and(LReg::L0, LReg::L3, LReg::L0);
        p.loadi_bits(LReg::L3, 0x7fffffff);
        p.and(LReg::L0, LReg::L3, LReg::L1);
        p.loadi_bits(LReg::L3, 0x00800000);
        p.if_(Cond::Less(LReg::L1, LReg::L3), |p| {
            p.loadi_bits(LReg::L3, 0x80000000);
            p.and(LReg::L0, LReg::L3, LReg::L0);
        });
        p.store(LReg::L0, Format::Int32, row);
    });
    p.finish_code()
}

/// [`quantize_code`] of `Dst` rows `row..row + 64`, its first `rows` tensor rows
/// (`sfpu::with_rows`), as loop items for a role program the loop planner lowers
/// (`loops::items_of`): a product's math role, which quantizes each BF16 output once its `K`
/// chain is done (roadmap W1). From `Dst` row counter zero, as its row loops step it.
pub(crate) fn quantize_items(row: u32, rows: u32) -> Vec<crate::loops::Item> {
    let code = if rows >= 32 {
        quantize_code(row)
    } else {
        crate::sfpu::with_rows(rows, || quantize_code(row))
    };
    let mut items = vec![crate::loops::Item::I(
        tt_isa::isa::generated::encode::Setrwc::ZERO
            .dst(1)
            .encode()
            .unwrap(),
    )];
    items.extend(crate::loops::items_of(&code));
    items
}

fn roles(layout: &kernel::Layout, compress: bool) -> [Vec<Instruction>; 3] {
    let s = layout.sems;
    let mut unpack = datapath::thread_config();
    unpack.extend(datapath::clear_unpacker0_adcs());
    let mut math = crate::matmul::conversion_math(compress);
    if compress {
        unpack.extend(sync::take(s.free, Before::UNPACKER));
        let mut words = ConfigWords::new();
        datapath::tile_unpack_config(&mut words, layout.a_at);
        unpack.extend(datapath::config_program(&words));
        unpack.extend(datapath::unpack_tile_to_dst(layout.a_at, 0));
        unpack.extend(sync::post_after(Unit::Unpacker0, s.unpacked));
        math.extend(sync::take(s.unpacked, Before::SFPU));
        math.extend(quantize());
        math.extend(sync::post_after(Unit::Sfpu, s.computed));
    } else {
        // The Src route supports BF16 in both ttsim and silicon. Convert
        // eight 128-datum chunks by MOVA2D instead of UnpackToDst, which
        // cannot widen this format. Each bank is released exactly once.
        unpack = datapath::src_thread_config();
        // Every counter from zero: a product's face selects (`SETADCZW`) leave unpacker 0's `Z`
        // where its last face was, which would offset every datum read here
        // (`step233`'s widening after a product).
        unpack.extend(datapath::clear_unpacker0_adcs());
        let mut empty = tt_isa::matrix::Banks::after_reset();
        for chunk in 0..8 {
            unpack.extend(sync::take(s.free, Before::UNPACKER));
            let mut words = ConfigWords::new();
            datapath::unpack_src_config(
                &mut words,
                datapath::Unpacker::SrcA,
                datapath::flat_descriptor(128).with_in_data_format_raw(5),
                layout.a_at + chunk * 256,
                5,
            );
            words
                .set(tt_isa::cfg::generated::alu::ALU_ACC_CTRL_Fp32_enabled, 1)
                .unwrap();
            words
                .set(
                    tt_isa::cfg::generated::alu::ALU_ACC_CTRL_Zero_Flag_disabled_src,
                    1,
                )
                .unwrap();
            unpack.extend(datapath::config_program(&words));
            unpack.push(datapath::set_adc_x(datapath::Unpacker::SrcA, 0, 127));
            let (i, banks) = empty
                .unpack_a(tt_isa::isa::generated::encode::UnpacrRegular::ZERO.multi_context_mode(1))
                .unwrap();
            unpack.push(i);
            unpack.extend(sync::post_after(Unit::Unpacker0, s.unpacked));
            math.extend(sync::take(s.unpacked, Before::MATRIX));
            let (i, banks) = banks
                .mova2d(
                    tt_isa::isa::generated::encode::Mova2D::ZERO
                        .move8_rows(1)
                        .dst_row(chunk as u32 * 8),
                )
                .unwrap();
            math.push(i);
            math.push(backend::wait_for_matrix(Before::EVERYTHING).unwrap());
            let (i, next) = banks.release_a().unwrap();
            empty = next;
            math.push(i);
            math.extend(sync::post_after(
                Unit::Matrix,
                if chunk == 7 { s.computed } else { s.free },
            ));
        }
    }
    let mut pack = vec![datapath::state_id()];
    pack.extend(sync::take(s.computed, Before::PACKER));
    pack.push(backend::wait_for_packer(Before::CONFIG).unwrap());
    let mut words = ConfigWords::new();
    datapath::pack_config(&mut words, layout.out_at + TILE_DATA);
    if compress {
        words
            .set(thcon::THCON_SEC0_REG1_Out_data_format, 5)
            .unwrap();
    }
    words
        .set(global::DEST_TARGET_REG_CFG_PACK_SEC0_Offset, 0)
        .unwrap();
    pack.extend(datapath::config_program(&words));
    pack.extend(datapath::pack_rows(64));
    pack.extend(sync::post_after(Unit::Packer, s.free));
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());
    [unpack, math, pack]
}

fn jobs(input: &Placement, output: &Placement, compress: bool) -> Result<Vec<Job>> {
    let layout = kernel::plan_layout(1, kernel::Operands::Unary)
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let roles = Arc::new(roles(&layout, compress));
    Ok((0..input.tiles())
        .map(|t| {
            vec![
                Step::List {
                    what: "BF16 gather",
                    entries: vec![transfer(
                        input.slot(t),
                        true,
                        layout.a_at,
                        if compress {
                            tt_isa::dm::TILE_SLOT as u32
                        } else {
                            TILE_SLOT as u32
                        },
                    )],
                },
                Step::Kernel {
                    roles: roles.clone(),
                    init: layout.init.clone(),
                    mop: Box::new([None; 3]),
                    loops: Default::default(),
                    half: None,
                },
                Step::List {
                    what: "BF16 scatter",
                    entries: vec![transfer(
                        output.slot(t),
                        false,
                        layout.out_at,
                        if compress { 2048 } else { 4096 },
                    )],
                },
            ]
        })
        .collect())
}

/// `input` narrowed to BF16 into a new tensor laid as `layout` says (each tile to its slot, so
/// either layout is written alike).
pub(crate) fn compress(
    alloc: &mut DramAlloc,
    input: &DramTensor,
    layout: crate::tensor::Layout,
) -> Result<(Bf16Tensor, Vec<Job>)> {
    input.expect("BF16 conversion", Elem::F32)?;
    let output = Bf16Tensor {
        rows: input.rows,
        cols: input.cols,
        placement: alloc.alloc_laid(input.grid(), TILE_SLOT, layout)?,
    };
    let jobs = jobs(&input.placement, &output.placement, true)?;
    Ok((output, jobs))
}

pub(crate) fn expand(alloc: &mut DramAlloc, input: &Bf16Tensor) -> Result<Work> {
    let out = DramTensor::alloc(alloc, input.rows, input.cols)?;
    let jobs = jobs(&input.placement, &out.placement, false)?;
    out.set_pad(Pad::Undefined);
    let desc = crate::graph::OpDesc::placed("bf16 expand", [&input.placement], [&out.placement]);
    Ok(Work { out, jobs, desc })
}

/// Bit-preserving BF16 repack. The host builds coordinates; B copies halfwords
/// in L1 and NC writes the result. No floating-point instruction is involved.
pub(crate) fn repack(
    alloc: &mut DramAlloc,
    input: &Bf16Tensor,
    sources: &[[usize; 2]],
    [rows, cols]: [usize; 2],
) -> Result<(Bf16Tensor, Vec<Job>, crate::graph::OpDesc)> {
    let sources: Vec<_> = sources.iter().copied().map(Some).collect();
    repack_padded(alloc, input, &sources, [rows, cols], 0)
}

pub(crate) fn repack_padded(
    alloc: &mut DramAlloc,
    input: &Bf16Tensor,
    sources: &[Option<[usize; 2]>],
    [rows, cols]: [usize; 2],
    padding: u16,
) -> Result<(Bf16Tensor, Vec<Job>, crate::graph::OpDesc)> {
    if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(sources.len()) {
        return Err(TensorError::Shape("invalid BF16 repack mapping".into()));
    }
    let output = Bf16Tensor {
        rows,
        cols,
        placement: alloc.alloc_slots(rows.div_ceil(32) * cols.div_ceil(32), TILE_SLOT)?,
    };
    let (jobs, desc) = repack_padded_into(input, sources, &output, padding)?;
    Ok((output, jobs, desc))
}

/// Reuse a bounded staging allocation. Every output tile is initialized before
/// copying; ordered submission preserves producer/consumer and trace lifetimes.
/// Returns the jobs and what they touch ([`repack_tiles`]).
pub(crate) fn repack_padded_into(
    input: &Bf16Tensor,
    sources: &[Option<[usize; 2]>],
    output: &Bf16Tensor,
    padding: u16,
) -> Result<(Vec<Job>, crate::graph::OpDesc)> {
    let mapping: Vec<_> = sources.iter().map(|x| x.map(|at| (0, at))).collect();
    repack_many_into(&[input], &mapping, output, padding)
}

pub(crate) fn repack_many(
    alloc: &mut DramAlloc,
    inputs: &[&Bf16Tensor],
    sources: &[(usize, [usize; 2])],
    [rows, cols]: [usize; 2],
) -> Result<(Bf16Tensor, Vec<Job>, crate::graph::OpDesc)> {
    if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(sources.len()) {
        return Err(TensorError::Shape("invalid BF16 repack mapping".into()));
    }
    let output = Bf16Tensor {
        rows,
        cols,
        placement: alloc.alloc_slots(rows.div_ceil(32) * cols.div_ceil(32), TILE_SLOT)?,
    };
    let mapping: Vec<_> = sources.iter().copied().map(Some).collect();
    let (jobs, desc) = repack_many_into(inputs, &mapping, &output, 0)?;
    Ok((output, jobs, desc))
}

pub(crate) fn zeros(
    alloc: &mut DramAlloc,
    [rows, cols]: [usize; 2],
) -> Result<(Bf16Tensor, Vec<Job>, crate::graph::OpDesc)> {
    let count = rows
        .checked_mul(cols)
        .filter(|&n| n > 0)
        .ok_or_else(|| TensorError::Shape("invalid BF16 zero shape".into()))?;
    let output = Bf16Tensor {
        rows,
        cols,
        placement: alloc.alloc_slots(rows.div_ceil(32) * cols.div_ceil(32), TILE_SLOT)?,
    };
    let (jobs, desc) = repack_many_into(&[], &vec![None; count], &output, 0)?;
    Ok((output, jobs, desc))
}

/// `src`'s bits copied into `dst`, an existing allocation of the same shape (whose identity a
/// trace may hold). A whole tile is one read and one write of its payload; a ragged edge tile is
/// the repack's halfword copy, its padding zero. Either way every output tile is what
/// [`repack_padded_into`] with every element's own coordinates writes, at a tile's two transfers
/// instead of a list a halfword (a 1.7B batch's KV cache is 8,192 tiles a tensor).
/// Returns the jobs and what they touch.
pub(crate) fn copy_into(
    src: &Bf16Tensor,
    dst: &Bf16Tensor,
) -> Result<(Vec<Job>, crate::graph::OpDesc)> {
    use crate::tensor::TransferBatch;
    let (rows, cols) = (dst.rows, dst.cols);
    if [src.rows, src.cols] != [rows, cols] || rows == 0 || cols == 0 {
        return Err(TensorError::Shape("BF16 copy_into shapes differ".into()));
    }
    let mut req = crate::l1::Requirements::new(1);
    let buf = req.scratch("BF16 tile copy", TILE_SLOT, 64, 0..1);
    let buf = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?
        .addr(buf);
    let ct = cols.div_ceil(32);
    let whole = |tile: usize| (tile / ct + 1) * 32 <= rows && (tile % ct + 1) * 32 <= cols;
    let edges: Vec<usize> = (0..dst.tile_count()).filter(|&t| !whole(t)).collect();
    let (edge_jobs, edge_desc) =
        repack_tiles(&[src], &|i| Some((0, [i / cols, i % cols])), dst, 0, &edges)?;
    let mut edge_jobs = edge_jobs.into_iter();
    let mut desc =
        crate::graph::OpDesc::placed("bf16 copy_into", [&src.placement], [&dst.placement]);
    // An edge tile of more than one batch reads back what the batch before wrote.
    if edge_desc.reads_id(crate::graph::TensorId::of(&dst.placement)) {
        desc.reads.push(crate::graph::Declared::of(&dst.placement));
    }
    let jobs = (0..dst.tile_count())
        .map(|tile| {
            if !whole(tile) {
                return edge_jobs.next().expect("a job an edge tile");
            }
            vec![Step::Transfer {
                what: "BF16 tile copy",
                depth: 1,
                batches: vec![TransferBatch {
                    read: vec![transfer(src.slot(tile), true, buf, TILE_SLOT as u32)],
                    write: vec![transfer(dst.slot(tile), false, buf, 2048)],
                }],
            }]
        })
        .collect();
    Ok((jobs, desc))
}

fn repack_many_into(
    inputs: &[&Bf16Tensor],
    sources: &[Option<(usize, [usize; 2])>],
    output: &Bf16Tensor,
    padding: u16,
) -> Result<(Vec<Job>, crate::graph::OpDesc)> {
    let (rows, cols) = (output.rows, output.cols);
    if rows == 0
        || cols == 0
        || rows.checked_mul(cols) != Some(sources.len())
        || sources
            .iter()
            .flatten()
            .any(|&(i, [r, c])| inputs.get(i).is_none_or(|x| r >= x.rows || c >= x.cols))
    {
        return Err(TensorError::Shape("invalid BF16 repack mapping".into()));
    }
    let tiles: Vec<usize> = (0..output.tile_count()).collect();
    repack_tiles(inputs, &|i| sources[i], output, padding, &tiles)
}

/// The halfword repack of `output`'s `tiles` (a job each, in that order): element `i` (row-major
/// over `output`) from `source(i)`, padding where `None`. The mapping is already checked. An output
/// tile that is one source tile ([`crate::tensor::whole_source_tile`]) is read and written, no
/// halfword copied.
/// Returns the jobs and what they touch: the inputs a source names, and `output`, which a tile
/// of more than one batch reads back too.
fn repack_tiles(
    inputs: &[&Bf16Tensor],
    source: &dyn Fn(usize) -> Option<(usize, [usize; 2])>,
    output: &Bf16Tensor,
    padding: u16,
    tiles: &[usize],
) -> Result<(Vec<Job>, crate::graph::OpDesc)> {
    let mut used = std::collections::BTreeSet::new();
    let mut rereads = false;
    let (rows, cols) = (output.rows, output.cols);
    use crate::tensor::TransferBatch;
    use tt_isa::dm::face_index;
    let mut req = crate::l1::Requirements::new(1);
    let src = req.scratch("BF16 repack source", TILE_SLOT, 64, 0..1);
    let dst = req.scratch("BF16 repack output", TILE_SLOT, 64, 0..1);
    let constant = req.scratch("BF16 repack padding", TILE_SLOT, 64, 0..1);
    let layout = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (src, dst) = (layout.addr(src), layout.addr(dst));
    let constant = layout.addr(constant);
    let ct = cols.div_ceil(32);
    let mut jobs = Vec::new();
    for &tile in tiles {
        let at = [tile / ct, tile % ct];
        if let Some((i, [r, c])) = crate::tensor::whole_source_tile(source, [rows, cols], at) {
            let from = inputs[i].slot(r * inputs[i].cols.div_ceil(32) + c);
            used.insert(i);
            jobs.push(vec![Step::Transfer {
                what: "BF16 bit repack",
                depth: 1,
                batches: vec![TransferBatch {
                    read: vec![transfer(from, true, dst, TILE_SLOT as u32)],
                    write: vec![transfer(output.slot(tile), false, dst, 2048)],
                }],
            }]);
            continue;
        }
        let mut by_tile = std::collections::BTreeMap::<(usize, usize), Vec<(usize, usize)>>::new();
        for r in 0..32.min(rows - tile / ct * 32) {
            for c in 0..32.min(cols - tile % ct * 32) {
                let Some((source, [sr, sc])) =
                    source((tile / ct * 32 + r) * cols + tile % ct * 32 + c)
                else {
                    continue;
                };
                by_tile
                    .entry((source, sr / 32 * inputs[source].cols.div_ceil(32) + sc / 32))
                    .or_default()
                    .push((face_index(sr % 32, sc % 32), face_index(r, c)));
            }
        }
        let out_range = output.slot(tile);
        let mut batches = Vec::new();
        let initialise = || {
            vec![
                [
                    op::FILL_HALFWORDS,
                    padding as u32,
                    1 | (1 << 8),
                    constant as u32,
                    0,
                    0,
                    0,
                    0,
                ],
                [
                    op::COPY_HALFWORDS,
                    (constant + TILE_DATA + 2) as u32,
                    (dst + TILE_DATA) as u32,
                    1024,
                    0,
                    2,
                    0,
                    0,
                ],
            ]
        };
        for ((source, source_tile), pairs) in by_tile {
            let input = inputs[source];
            used.insert(source);
            // Consecutive datums on both sides as one run, and single datums a constant step apart
            // one strided copy (`crate::tensor::fold_copies`), the datums' order kept.
            let mut runs = Vec::<(usize, usize, usize)>::new();
            for &(from, to) in &pairs {
                match runs.last_mut() {
                    Some((f, t, n)) if (*f + *n, *t + *n) == (from, to) => *n += 1,
                    _ => runs.push((from, to, 1)),
                }
            }
            let copies = crate::tensor::fold_copies(&runs, 2);
            for chunk in copies.chunks(200) {
                let mut read = Vec::new();
                if !batches.is_empty() {
                    read.push(transfer(out_range, true, dst, TILE_SLOT as u32));
                    rereads = true;
                } else {
                    read.extend(initialise());
                }
                read.push(transfer(
                    input.slot(source_tile),
                    true,
                    src,
                    TILE_SLOT as u32,
                ));
                read.extend(
                    chunk
                        .iter()
                        .map(|c| c.entry((src + TILE_DATA) as u32, (dst + TILE_DATA) as u32)),
                );
                batches.push(TransferBatch {
                    read,
                    write: vec![transfer(out_range, false, dst, 2048)],
                });
            }
        }
        if batches.is_empty() {
            batches.push(TransferBatch {
                read: initialise(),
                write: vec![transfer(out_range, false, dst, 2048)],
            });
        }
        jobs.push(vec![Step::Transfer {
            what: "BF16 bit repack",
            depth: 1,
            batches,
        }]);
    }
    let reads = used
        .into_iter()
        .map(|i| &inputs[i].placement)
        .chain(rereads.then_some(&output.placement));
    let desc = crate::graph::OpDesc::placed("bf16 repack", reads, [&output.placement]);
    Ok((jobs, desc))
}

#[cfg(test)]
mod tests {
    /// The unpacker writes `Dst` with nothing ordering it after the math role's start
    /// (`step94_bfp_storage`'s late math thread): that role must not clear it.
    #[test]
    fn a_math_role_whose_tile_is_unpacked_to_dst_does_not_clear_it() {
        let layout = crate::sfpu::kernel::plan_layout(1, crate::sfpu::kernel::Operands::Unary);
        let layout = layout.unwrap();
        let clear = tt_isa::isa::generated::encode::zeroacc(3, 0, 0, 0).unwrap();
        assert!(!super::roles(&layout, true)[1].contains(&clear));
    }

    #[test]
    fn quantization_preserves_zero_and_rounds_ties_even() {
        let values: Vec<_> = (0..1024)
            .map(|i| [0, 0x80000000, 0x3f808000, 0x3f818000, 0x7f800001][i % 5])
            .collect();
        let mut model = crate::sfpu::interp::Vector::new();
        model.put_tile(0, &values);
        model.run(&super::quantize()).unwrap();
        for (i, got) in model.tile(0).into_iter().enumerate() {
            assert_eq!(
                got,
                [0, 0x80000000, 0x3f800000, 0x3f820000, 0x7fc00000][i % 5],
                "{i}"
            );
        }
    }

    /// A copy moves a whole tile as one read and one payload write, and only a ragged edge
    /// tile through the halfword repack; the edge jobs are the repack's own for those tiles.
    #[test]
    fn copy_into_moves_whole_tiles_whole() {
        use crate::tensor::{Step, TransferBatch};
        let mut alloc = crate::tensor::DramAlloc::new(&tt_isa::dram::Dram::FULL);
        let (src, ..) = super::zeros(&mut alloc, [65, 70]).unwrap();
        let (dst, ..) = super::zeros(&mut alloc, [65, 70]).unwrap();
        let batches = |job: &crate::tensor::Job| -> Vec<TransferBatch> {
            match &job[..] {
                [Step::Transfer { batches, .. }] => batches.clone(),
                other => panic!("not one transfer step: {other:?}"),
            }
        };
        let (jobs, _) = super::copy_into(&src, &dst).unwrap();
        let sources: Vec<_> = (0..65 * 70).map(|i| Some([i / 70, i % 70])).collect();
        let (repack, _) = super::repack_padded_into(&src, &sources, &dst, 0).unwrap();
        assert_eq!(jobs.len(), 3 * 3);
        for (tile, (job, repacked)) in jobs.iter().zip(&repack).enumerate() {
            let whole = tile / 3 < 2 && tile % 3 < 2;
            if whole {
                let b = batches(job);
                assert_eq!(b.len(), 1, "tile {tile}");
                assert_eq!([b[0].read.len(), b[0].write.len()], [1, 1], "tile {tile}");
                assert_eq!(
                    b[0].read[0][3],
                    src.slot(tile).offset() as u32,
                    "tile {tile}"
                );
                assert_eq!(
                    b[0].write[0][3],
                    (dst.slot(tile).offset() + tt_isa::dm::TILE_DATA) as u32,
                    "tile {tile}"
                );
            } else {
                let pairs = |b: Vec<TransferBatch>| -> Vec<_> {
                    b.into_iter().map(|b| (b.read, b.write)).collect()
                };
                assert_eq!(
                    pairs(batches(job)),
                    pairs(batches(repacked)),
                    "edge tile {tile}"
                );
            }
        }
        let (other, ..) = super::zeros(&mut alloc, [64, 70]).unwrap();
        assert!(super::copy_into(&src, &other).is_err(), "shapes differ");
    }

    /// The quantize as loop items is the quantize: the backend receives the same stream,
    /// recorded or written out, whole tiles or a decode row's (`loops::items_of`).
    #[test]
    fn quantize_items_are_the_quantize() {
        use crate::loops::{frontend_stream, lower_with, Item};
        for rows in [32, 16, 8, 1] {
            let code = if rows == 32 {
                super::quantize_code(128)
            } else {
                crate::sfpu::with_rows(rows, || super::quantize_code(128))
            };
            let want = frontend_stream(&code.expand(), None).unwrap();
            let items = super::quantize_items(128, rows);
            assert_eq!(Item::unrolled(&items[1..]), want, "{rows} rows");
            let lowered = lower_with(&items[1..], false);
            assert_eq!(
                frontend_stream(&lowered.words, None).unwrap(),
                want,
                "{rows} rows"
            );
        }
    }
}
