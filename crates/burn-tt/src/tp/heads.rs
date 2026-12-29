//! Attention by head: the cache's writes and the products over a cache placed by heads.

use tt_device::Transport;
use tt_kernels::index::Repeats;
use tt_kernels::matmul::Fidelity;
use tt_kernels::session::{BatchedLayout, Session};
use tt_kernels::tensor::{Block, BlockOperand, DramTensor, Elem};

use super::layout::{covers, meet, merged, rebased};
use super::{Part, Parts, Pending, Placed, Rows, TpEngine};
use crate::error::TtError;
use crate::server::{BlockArg, BufferId, Engine};

impl<T: Transport> TpEngine<T>
where
    Session<T>: Send,
{
    /// Card `c`'s block of the values a write of a state placed by heads reads: its part's
    /// columns of `values`. A split `values` whose cards do not hold their parts' columns is
    /// gathered first; a weight's parts or a chunk's rows are refused by name.
    fn write_values(
        &mut self,
        values: BlockArg,
        parts: &[Part; 2],
        cols: usize,
    ) -> Result<[(DramTensor, BlockArg); 2], TtError> {
        if values.dims[1] != cols {
            return Err(TtError::Device(format!(
                "tensor parallelism: [{}, {}] values for a state of {cols} columns",
                values.dims[0], values.dims[1]
            )));
        }
        if let Some(Placed::Pending(p)) = self.placed.get(&values.id) {
            let held = (0..2).all(|c| {
                let lo = values.at[1];
                let rel: Vec<(usize, usize)> = p.cols[c]
                    .iter()
                    .filter(|&&(c0, w)| c0 + w > lo)
                    .map(|&(c0, w)| {
                        let s = c0.max(lo);
                        (s - lo, c0 + w - s)
                    })
                    .collect();
                covers(&rel, parts[c].col0, parts[c].cols)
            });
            if !held {
                self.gather(values.id)?;
            }
        }
        let ids = match self.placed.get(&values.id) {
            Some(Placed::Rep(ids)) | Some(Placed::Pending(Pending { ids, .. })) => *ids,
            _ => self.rep_ids_mapped(values.id, "a write of a state placed by heads")?,
        };
        let mut out = Vec::new();
        for c in 0..2 {
            let t = self.bufs[c].operand(ids[c])?;
            out.push((
                t,
                BlockArg {
                    id: ids[c],
                    at: [values.at[0], values.at[1] + parts[c].col0],
                    dims: [values.dims[0], parts[c].cols],
                },
            ));
        }
        Ok(out.try_into().map_err(|_| unreachable!()).unwrap())
    }

    /// A row write of a state placed by heads (a KV cache's), each card its part's columns of
    /// `values`: in place (`into`), or into a copy of each part, a new state placed alike.
    pub(super) fn write_heads(
        &mut self,
        table: BufferId,
        parts: [Part; 2],
        indices: BufferId,
        values: BlockArg,
        column: bool,
        into: Option<Repeats>,
    ) -> Result<Option<(BufferId, [usize; 2])>, TtError> {
        let Some(Placed::Parts(p)) = self.placed.get(&table).cloned() else {
            unreachable!("a state placed by heads")
        };
        let idx = self.rep_ids_mapped(indices, "a write of a state placed by heads")?;
        let blocks = self.write_values(values, &parts, p.cols)?;
        let mut made: [Vec<Part>; 2] = Default::default();
        let result = (|| -> Result<(), TtError> {
            for c in 0..2 {
                let (tv, b) = &blocks[c];
                let ti = self.bufs[c].get(idx[c])?.clone();
                let part = self.bufs[c].operand(parts[c].id)?;
                let block = BlockOperand {
                    tensor: tv,
                    at: b.at,
                    dims: b.dims,
                };
                let s = self.mesh.card(c);
                if let Some(repeats) = into {
                    s.scatter_rows_with(&part, &ti, block, column, repeats)
                        .map_err(TtError::from)?;
                } else {
                    let copy = s.copy(&part).map_err(TtError::from)?;
                    if let Err(e) = s.scatter_rows_into_block(&copy, &ti, block, column) {
                        let _ = s.free(copy);
                        return Err(e.into());
                    }
                    let (id, _) = self.bufs[c].insert_any(copy);
                    made[c].push(Part { id, ..parts[c] });
                }
            }
            Ok(())
        })();
        if let Err(e) = result {
            for c in 0..2 {
                for part in &made[c] {
                    self.bufs[c].free(self.mesh.card(c), part.id);
                }
            }
            return Err(e);
        }
        if into.is_some() {
            return Ok(None);
        }
        let dims = [p.rows, p.cols];
        let id = self.name(Placed::Parts(Parts {
            rows: p.rows,
            cols: p.cols,
            cards: made,
        }));
        Ok(Some((id, dims)))
    }

    /// Decode attention over keys and values placed by heads: each card runs the items
    /// whose keys and values lie in its parts (their columns rebased to the parts), its query rows
    /// from its own columns of a split query (else the query gathered first) or a replicated one,
    /// into its columns of one destination of `place.out` (at most 32 rows): the context held
    /// split, gathered when read whole (the `o` product's `A`). An item whose keys and values are
    /// on different cards, or whose block straddles them, two cards' output columns meeting, a
    /// result of more than 32 rows and sinks are refused by name.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attention_heads(
        &mut self,
        [q, _, _, mask]: [BufferId; 4],
        kp: [Part; 2],
        vp: [Part; 2],
        items: &[tt_kernels::attention::Item],
        place: tt_kernels::attention::Placement,
        dims: [usize; 4],
        scale: f32,
        sinks: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        use tt_kernels::attention::Item;
        let refuse = |why: String| {
            Err(TtError::unsupported(format!(
                "tensor parallelism: attention over keys and values placed by heads: {why}"
            )))
        };
        if sinks {
            return refuse("with a bias and sinks (not built)".into());
        }
        let [m, d, _, dv] = dims;
        let [out_rows, out_cols] = place.out;
        if out_rows > 32 {
            return refuse(format!(
                "a result of {out_rows} rows (at most 32: a column split is one tile row)"
            ));
        }
        let inside = |p: &Part, c0: usize, w: usize| c0 >= p.col0 && c0 + w <= p.col0 + p.cols;
        let mut mine: [Vec<Item>; 2] = Default::default();
        let mut outs: [Vec<(usize, usize)>; 2] = Default::default();
        let row =
            |at: [usize; 2], step: [usize; 2], r: usize| [at[0] + r * step[0], at[1] + r * step[1]];
        for it in items {
            let Some(c) = (0..2).find(|&c| inside(&kp[c], it.k[1], d)) else {
                return refuse(format!(
                    "a head's keys at column {} straddle the cards",
                    it.k[1]
                ));
            };
            if !inside(&vp[c], it.v[1], dv) {
                return refuse(format!(
                    "a head's keys (column {}) and values (column {}) on different cards",
                    it.k[1], it.v[1]
                ));
            }
            mine[c].push(Item {
                k: [it.k[0], rebased(it.k[1], kp[c].col0)],
                v: [it.v[0], rebased(it.v[1], vp[c].col0)],
                ..*it
            });
            for r in 0..m {
                outs[c].push((row(it.o, place.o_step, r)[1], dv));
            }
        }
        let outs = outs.map(merged);
        if meet(&outs[0], &outs[1]) {
            return refuse("the two cards' heads write the same output columns".into());
        }
        // The query: replicated, or split with each card's items' rows in its own columns.
        if let Some(Placed::Pending(p)) = self.placed.get(&q) {
            let held = (0..2).all(|c| {
                mine[c]
                    .iter()
                    .all(|it| (0..m).all(|r| covers(&p.cols[c], row(it.q, place.q_step, r)[1], d)))
            });
            if !held {
                self.gather(q)?;
            }
        }
        let qs = match self.placed.get(&q) {
            Some(Placed::Rep(ids)) | Some(Placed::Pending(Pending { ids, .. })) => *ids,
            _ => self.rep_ids_mapped(q, "attention's queries")?,
        };
        let masks = self.rep_ids_mapped(mask, "attention's mask")?;
        let (route, fidelity, budget) = (self.route, self.fidelity, self.budget);
        let (id, whole) = self.destination(out_rows, out_cols, Elem::F32)?;
        let result = (|| -> Result<(), TtError> {
            for c in 0..2 {
                if mine[c].is_empty() {
                    continue;
                }
                let b = &self.bufs[c];
                let (tq, tm) = (b.get(qs[c])?.clone(), b.get(masks[c])?.clone());
                let (tk, tv) = (b.operand(kp[c].id)?, b.operand(vp[c].id)?);
                self.mesh
                    .card(c)
                    .attention_rows_into(
                        &tq, &tk, &tv, &tm, &mine[c], place, dims, scale, route, fidelity, budget,
                        &whole[c],
                    )
                    .map_err(TtError::from)?;
            }
            let ids = self.rep_ids(id)?;
            self.placed.insert(
                id,
                Placed::Pending(Pending {
                    ids,
                    cols: outs,
                    made: "attention by head",
                }),
            );
            Ok(())
        })();
        if let Err(e) = result {
            self.free(id);
            return Err(e);
        }
        Ok((id, place.out))
    }

    /// A batched product whose `B` is placed by heads (a prompt chunk's `Q K^T` or `P V` over a
    /// KV cache): every item on both cards, so every output keeps its rows, an item whose
    /// `B` block is the other card's pointed at the same rows of this card's part (its output
    /// rows garbage here); each card's own items' rows valid. `A` replicated, held split with
    /// each item's block in its card's columns (else gathered first), or valid rows a card with
    /// each item's block in its card's rows. The result is never gathered ([`Rows`]).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn batched_heads(
        &mut self,
        a: BufferId,
        bp: [Part; 2],
        items: &[(Block, Block)],
        mkn: [usize; 3],
        fidelity: Fidelity,
        layout: BatchedLayout,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let refuse = |why: String| {
            Err(TtError::unsupported(format!(
                "tensor parallelism: a batched product over a tensor placed by heads: {why}"
            )))
        };
        let [m, k, n] = mkn;
        let inside = |p: &Part, c0: usize, w: usize| c0 >= p.col0 && c0 + w <= p.col0 + p.cols;
        let a_extent = |x: &Block| if x.transposed { [k, m] } else { [m, k] };
        let mut card_of = Vec::with_capacity(items.len());
        for (_, bb) in items {
            let w = if bb.transposed { k } else { n };
            let Some(c) = (0..2).find(|&c| inside(&bp[c], bb.at[1], w)) else {
                return refuse(format!(
                    "a block at column {} straddles the cards",
                    bb.at[1]
                ));
            };
            if (0..2).any(|o| bp[o].cols < w) {
                return refuse(format!(
                    "a block of {w} columns is wider than a card's part"
                ));
            }
            card_of.push(c);
        }
        // `A`'s blocks where their items run.
        if let Some(Placed::Pending(p)) = self.placed.get(&a) {
            let held = items.iter().zip(&card_of).all(|((ba, _), &c)| {
                let [_, w] = a_extent(ba);
                covers(&p.cols[c], ba.at[1], w)
            });
            if !held {
                self.gather(a)?;
            }
        }
        let a_ids = match self.placed.get(&a) {
            Some(Placed::Rep(ids)) | Some(Placed::Pending(Pending { ids, .. })) => *ids,
            Some(Placed::Rows(r)) => {
                for ((ba, _), &c) in items.iter().zip(&card_of) {
                    let [h, _] = a_extent(ba);
                    if !covers(&r.rows[c], ba.at[0], h) {
                        return refuse(format!(
                            "a left block at row {} is not among its card's rows",
                            ba.at[0]
                        ));
                    }
                }
                r.ids
            }
            _ => self.rep_ids_mapped(a, "a batched product over a cache placed by heads")?,
        };
        let mt = m.div_ceil(32);
        let rows_of = |i: usize| match layout.stacked {
            true => (i * m, m),
            false => (i * mt * 32, mt * 32),
        };
        let (route, budget) = (self.route, self.budget);
        let mut made: [Option<(BufferId, [usize; 2])>; 2] = [None, None];
        let result = (|| -> Result<(), TtError> {
            for c in 0..2 {
                let mine: Vec<(Block, Block)> = items
                    .iter()
                    .zip(&card_of)
                    .map(|(&(ba, bb), &o)| {
                        let at = match o == c {
                            true => [bb.at[0], rebased(bb.at[1], bp[c].col0)],
                            false => [bb.at[0], 0],
                        };
                        (ba, Block { at, ..bb })
                    })
                    .collect();
                made[c] = Some(self.bufs[c].matmul_batched(
                    self.mesh.card(c),
                    a_ids[c],
                    bp[c].id,
                    &mine,
                    mkn,
                    route,
                    fidelity,
                    budget,
                    layout,
                )?);
            }
            Ok(())
        })();
        if let Err(e) = result {
            for c in 0..2 {
                if let Some((id, _)) = made[c] {
                    self.bufs[c].free(self.mesh.card(c), id);
                }
            }
            return Err(e);
        }
        let [(i0, d0), (i1, d1)] = made.map(|x| x.expect("made above"));
        if d0 != d1 {
            self.bufs[0].free(self.mesh.card(0), i0);
            self.bufs[1].free(self.mesh.card(1), i1);
            return Err(TtError::Device(format!(
                "tensor parallelism: the cards made {d0:?} and {d1:?} of one batched product"
            )));
        }
        let mut rows: [Vec<(usize, usize)>; 2] = Default::default();
        for (i, &c) in card_of.iter().enumerate() {
            rows[c].push(rows_of(i));
        }
        let id = self.name(Placed::Rows(Rows {
            ids: [i0, i1],
            rows: rows.map(merged),
        }));
        Ok((id, d0))
    }

    /// The scale, mask and softmax of each row of a chunk's rows a card ([`Rows`]): each card
    /// runs the whole tensor (row by row, so its rows are its own), the result valid in the same
    /// rows.
    pub(super) fn softmax_heads(
        &mut self,
        x: BufferId,
        mask: BufferId,
        scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let Some(Placed::Rows(r)) = self.placed.get(&x).cloned() else {
            unreachable!("rows a card")
        };
        let masks = self.rep_ids_mapped(mask, "softmax's mask")?;
        let mut made = Vec::new();
        for c in 0..2 {
            match self.bufs[c].softmax_rows(self.mesh.card(c), r.ids[c], masks[c], scale) {
                Ok(m) => made.push(m),
                Err(e) => {
                    for (c, (id, _)) in made.into_iter().enumerate() {
                        self.bufs[c].free(self.mesh.card(c), id);
                    }
                    return Err(e);
                }
            }
        }
        let dims = made[0].1;
        let id = self.name(Placed::Rows(Rows {
            ids: [made[0].0, made[1].0],
            rows: r.rows,
        }));
        Ok((id, dims))
    }
}
