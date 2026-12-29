//! Batches of small products as one op ([`BatchedLayout`]).

use tt_device::Transport;

use crate::matmul::{Fidelity, SrcRoute};
use crate::session::Session;
use crate::tensor::{self, DramTensor, TensorError};

/// How [`Session::matmul_dram_batched_with`] lays out its left operand and
/// output when a product's `m` is not whole tiles.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BatchedLayout {
    /// `a` holds a block per whole tile rows already (a previous product's
    /// output left unstacked): each left block starts on a tile row and the
    /// rows to the next block are its own, whatever they hold -- they are `M`,
    /// so they only make output rows that are not read. Never gathered.
    pub lhs_padded: bool,
    /// The output is the stacked `[batch m, n]`; otherwise `[batch mt 32, n]`,
    /// product `i` from tile row `i mt`, its tail rows the products of the left
    /// block's tail rows.
    pub stacked: bool,
}

impl BatchedLayout {
    /// The products stacked, every operand gathered as it needs.
    pub const STACKED: BatchedLayout = BatchedLayout {
        lhs_padded: false,
        stacked: true,
    };
}

impl<T: Transport> Session<T> {
    /// `op(A_i) @ op(B_i)` for each pair of blocks in `items`, every product
    /// `[m, k] @ [k, n]`, into one `[items.len() m, n]` tensor in GDDR
    /// ([`tensor::matmul_dram_batched`]): a batched matmul whose operands are
    /// resident tensors or blocks of them, each product [`Session::matmul_dram`]'s
    /// bit for bit.
    ///
    /// A block is read where it lies when it starts on a tile and ends on one
    /// or at its tensor's edge ([`tensor::block_fits`]). An operand with a block
    /// that does not, but whose blocks are each whole rows of it (attention's
    /// heads stacked in a `[heads s, d]` buffer, `s` not whole tiles), is first
    /// gathered by rows into a block per whole tile rows with zero tail rows --
    /// one row gather, not a copy a block. When `m` is not whole tiles each
    /// product's output starts on a tile row of its own, and one row gather
    /// stacks the products' rows.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_dram_batched(
        &mut self,
        a: &DramTensor,
        b: &DramTensor,
        items: &[(tensor::Block, tensor::Block)],
        mkn: [usize; 3],
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<DramTensor, TensorError> {
        self.matmul_dram_batched_with(
            a,
            b,
            items,
            mkn,
            route,
            fidelity,
            budget,
            BatchedLayout::STACKED,
        )
    }

    /// [`Session::matmul_dram_batched`] with the left operand, the output, or
    /// both laid out a product per whole tile rows ([`BatchedLayout`]): a
    /// composition that keeps its products' rows apart between two batched
    /// products (attention's scores, from `Q K^T` to `P V`) skips the stacking
    /// gather after the first and the operand gather before the second.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_dram_batched_with(
        &mut self,
        a: &DramTensor,
        b: &DramTensor,
        items: &[(tensor::Block, tensor::Block)],
        mkn: [usize; 3],
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        layout: BatchedLayout,
    ) -> Result<DramTensor, TensorError> {
        use tensor::OpPadding;
        use tt_isa::format::TileFormat;
        self.note_flops(
            2 * items.len() as u64 * mkn[0] as u64 * mkn[1] as u64 * mkn[2] as u64,
            Some(fidelity),
        );
        // Each operand read in its own edge format, as [`Session::matmul_dram_as`] reads them: a
        // BF16 `B` (a BF16 KV cache's keys and values) unpacked as BF16, the product of the values
        // it widens to, bit for bit the widened `B`'s (`SrcRoute::Edges`, gate `step270`).
        let packed = a.format() != TileFormat::FP32 || b.format() != TileFormat::FP32;
        let route = match route {
            SrcRoute::Tf32FromFp32 | SrcRoute::Edges { .. } if packed => {
                SrcRoute::edges(a.format(), b.format()).ok_or_else(|| {
                    TensorError::Shape(format!(
                        "a batched product of {:?} and {:?} operands: no gather reads them",
                        a.format(),
                        b.format()
                    ))
                })?
            }
            _ if packed => {
                return Err(TensorError::Shape(format!(
                    "packed operands ({:?}, {:?}) multiply through TF32 only, not {route:?}",
                    a.format(),
                    b.format()
                )))
            }
            _ => route,
        };
        // Only `B` may be packed here, and a transposed one only where the unpacker transposes it.
        if a.format() != TileFormat::FP32 {
            a.expect("a batched matmul's left operand", tensor::Elem::F32)?;
        }
        if route.packed_b().is_some()
            && items.iter().any(|(_, bb)| bb.transposed)
            && !(self.unpack_transposed_b && route.unpacks_transposed_b())
        {
            return Err(TensorError::Shape(
                "a batched product's packed `B` is read transposed only where the unpacker \
                 transposes it (BF16)"
                    .into(),
            ));
        }
        // A block that reaches its tensor's ragged edge reads the tensor's padding: as `K`'s
        // when the edge is along `K`, which must then be zero, the fill `matmul_dram` asks
        // for. Along `M` or `N` it reaches only the output's padding (or rows a stacked output
        // leaves out), so an operand whose stored `K` dimension is whole tiles is used as it is
        // (`tensor::matmul_padding_off_k`), and the output's padding is then undefined.
        let need = tensor::MatmulPadding;
        let k_ragged = |t: &DramTensor, side: usize| {
            items.iter().any(|(ba, bb)| {
                let transposed = if side == 0 {
                    ba.transposed
                } else {
                    bb.transposed
                };
                // `K` is `op(A)`'s columns and `op(B)`'s rows.
                let k_is_cols = (side == 0) != transposed;
                (if k_is_cols { t.cols } else { t.rows }) % 32 != 0
            })
        };
        let needs = |t: &DramTensor, side: usize| match k_ragged(t, side) {
            true => need.requires(side),
            false => tensor::PadNeed::Any,
        };
        let dirty = (!k_ragged(a, 0) && a.pad() != tensor::Pad::Zero)
            || (!k_ragged(b, 1) && b.pad() != tensor::Pad::Zero);
        let mut temporary = Vec::new();
        let result = (|| {
            let ca = self.meet(a, needs(a, 0))?;
            let a = match ca {
                Some(c) => {
                    temporary.push(c);
                    temporary.last().unwrap().clone()
                }
                None => a.clone(),
            };
            let cb = self.meet(b, needs(b, 1))?;
            let b = match cb {
                Some(c) => {
                    temporary.push(c);
                    temporary.last().unwrap().clone()
                }
                None => b.clone(),
            };
            let [m, k, n] = mkn;
            let extent_a = |t: bool| if t { [k, m] } else { [m, k] };
            let extent_b = |t: bool| if t { [n, k] } else { [k, n] };
            let mut items = items.to_vec();
            let mut padded = [false; 2];
            let mut operands = [a, b];
            if layout.lhs_padded {
                // Each block starts on a tile row of `a` and owns the rows to the next
                // block: its tail rows only make output rows nobody reads.
                padded[0] = true;
            }
            for side in usize::from(layout.lhs_padded)..2 {
                let t = &operands[side];
                let extent = |block: &tensor::Block| {
                    if side == 0 {
                        extent_a(block.transposed)
                    } else {
                        extent_b(block.transposed)
                    }
                };
                let pick = |item: &(tensor::Block, tensor::Block)| {
                    if side == 0 {
                        item.0
                    } else {
                        item.1
                    }
                };
                if items
                    .iter()
                    .all(|i| tensor::block_fits(t, pick(i).at, extent(&pick(i))))
                {
                    continue;
                }
                // An untransposed left block's tail rows are `M` rows: they make only output rows
                // past each product's `m`, which a stacked output leaves out. Anything else
                // (a `K` row, an output kept padded) is read: zero.
                let zero_tails =
                    !(side == 0 && layout.stacked && items.iter().all(|i| !i.0.transposed));
                // Row gathers move FP32 rows: a packed operand's blocks are read where they lie.
                if operands[side].format() != TileFormat::FP32 {
                    continue;
                }
                let Some((p, blocks)) = self.rows_padded(
                    t,
                    &items.iter().map(pick).collect::<Vec<_>>(),
                    extent,
                    zero_tails,
                )?
                else {
                    // Not whole rows: the product refuses the block by name.
                    continue;
                };
                for (item, block) in items.iter_mut().zip(blocks) {
                    *(if side == 0 { &mut item.0 } else { &mut item.1 }) = block;
                }
                temporary.push(p.clone());
                operands[side] = p;
                padded[side] = true;
            }
            let [a, b] = operands;
            let units =
                self.spread_for(items.len() * m.div_ceil(32) * n.div_ceil(32) * k.div_ceil(32));
            let pipeline = self.pipeline;
            let max_k_tiles = self.matmul_k_block_limit;
            let unpack_b = self.unpack_transposed_b;
            let block_stream = self.block_stream;
            let out = self
                .dram_state()
                .and_then(|d| {
                    tensor::matmul_dram_batched_limited(
                        &mut d.alloc,
                        &a,
                        &b,
                        &items,
                        mkn,
                        route,
                        fidelity,
                        units,
                        false,
                        pipeline,
                        max_k_tiles,
                        padded,
                        unpack_b,
                        block_stream,
                    )
                })
                .and_then(|work| self.execute_on(work, units, budget))?;
            out.set_pad(match dirty {
                true => tensor::Pad::Undefined,
                false => need.produces(&[&a, &b]),
            });
            if !layout.stacked || items.len() == 1 || m % 32 == 0 {
                return Ok(out);
            }
            // Each product's rows from its own tile row: stack them.
            let stride = m.div_ceil(32) * 32;
            let rows: Vec<_> = (0..items.len())
                .flat_map(|i| (0..m).map(move |r| (0, i * stride + r)))
                .collect();
            let stacked = self.gather_rows(&[&out], &rows, n);
            temporary.push(out);
            stacked
        })();
        for t in temporary {
            self.free(t)?;
        }
        result
    }
}
