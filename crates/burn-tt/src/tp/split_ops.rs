//! Ops that run on each card's columns of split operands and keep their results split, and the adds
//! that take a row-parallel product's halves.
//!
//! A comment here that names the module docs means [`super`]'s.

use tt_device::Transport;
use tt_kernels::session::Session;
use tt_kernels::tensor::{BlockMove, BlockOperand, DramTensor, Elem};

use super::layout::{meet, merged};
use super::probes::{FUSED_ADDS, PICK_LOCAL, SUM_ONE_BLOCK};
use super::{intern, reduces, CardCols, Part, Pending, Placed, TpEngine, PICK};
use crate::error::TtError;
use crate::server::{BlockArg, BufferId, DramBuffers, Engine};

impl<T: Transport> TpEngine<T>
where
    Session<T>: Send,
{
    /// An element-wise op on blocks of split results held alike (each card's columns at the same
    /// places in each block, the blocks of one shape): run on each card's columns into a new split
    /// result, no exchange (`silu(gate) * up` on a split `gate|up`). `None` where the operands
    /// are not split alike: the op then runs whole (each gathers first). Up to three operands: an
    /// element-wise chain (`tt_kernels::sfpu::chain`, burn-fusion's graphs) is one op of them; a
    /// chain with a row sum ([`reduces`]) is not column-local in its rows' shape and runs whole.
    pub(super) fn split_eltwise(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BlockArg,
        b: Option<BlockArg>,
        c: Option<BlockArg>,
        bf16: bool,
    ) -> Result<Option<(BufferId, [usize; 2])>, TtError> {
        if reduces(op.kind) || (b.is_none() && c.is_some()) {
            return Ok(None);
        }
        let pending = |id: BufferId| match self.placed.get(&id) {
            Some(Placed::Pending(p)) => Some(p.clone()),
            _ => None,
        };
        let Some(pa) = pending(a.id) else {
            return Ok(None);
        };
        let mut others: Vec<(BlockArg, Pending)> = Vec::new();
        for x in [b, c].into_iter().flatten() {
            match pending(x.id) {
                Some(p) if x.dims == a.dims && x.at[0] == a.at[0] => others.push((x, p)),
                _ => return Ok(None),
            }
        }
        // Each card's columns inside a block, relative to its first column; `None` unless every
        // one lies wholly inside it.
        let inside = |p: &Pending, x: BlockArg, c: usize| -> Option<Vec<(usize, usize)>> {
            let (lo, hi) = (x.at[1], x.at[1] + x.dims[1]);
            let mut out = Vec::new();
            for &(c0, w) in &p.cols[c] {
                if c0 + w <= lo || c0 >= hi {
                    continue;
                }
                if c0 < lo || c0 + w > hi {
                    return None;
                }
                out.push((c0 - lo, w));
            }
            Some(out)
        };
        let mut cols: [Vec<(usize, usize)>; 2] = Default::default();
        for c in 0..2 {
            let Some(ca) = inside(&pa, a, c) else {
                return Ok(None);
            };
            if others
                .iter()
                .any(|(x, p)| inside(p, *x, c).as_ref() != Some(&ca))
            {
                return Ok(None);
            }
            cols[c] = ca;
        }
        let covered: usize = cols.iter().flatten().map(|&(_, w)| w).sum();
        if covered != a.dims[1] {
            return Ok(None);
        }
        let elem_of = |id: BufferId| self.bufs[0].operand(id).map(|t| t.elem);
        let mut f32_in = elem_of(pa.ids[0])? == Elem::F32;
        for (_, p) in &others {
            f32_in &= elem_of(p.ids[0])? == Elem::F32;
        }
        let out = match (bf16, f32_in) {
            (true, _) => Elem::BF16,
            (false, true) => Elem::F32,
            (false, false) => return Ok(None),
        };
        let [rows, width] = a.dims;
        let (id, whole) = self.destination(rows, width, out)?;
        let result = (|| -> Result<(), TtError> {
            use tt_kernels::tensor::BlockOperand;
            for c in 0..2 {
                let ta = self.bufs[c].operand(pa.ids[c])?;
                let ts = others
                    .iter()
                    .map(|(_, p)| self.bufs[c].operand(p.ids[c]))
                    .collect::<Result<Vec<_>, _>>()?;
                for &(o, w) in &cols[c] {
                    let view = whole[c].cols_view(o, w).map_err(TtError::from)?;
                    fn block(
                        t: &DramTensor,
                        x: BlockArg,
                        o: usize,
                        dims: [usize; 2],
                    ) -> BlockOperand<'_> {
                        BlockOperand {
                            tensor: t,
                            at: [x.at[0], x.at[1] + o],
                            dims,
                        }
                    }
                    let block = |t, x| block(t, x, o, [rows, w]);
                    let operand = |k: usize| ts.get(k).map(|t| block(t, others[k].0));
                    self.mesh
                        .card(c)
                        .eltwise_blocks_into(op, block(&ta, a), operand(0), operand(1), &view)
                        .map_err(TtError::from)?;
                }
            }
            let ids = self.rep_ids(id)?;
            self.placed.insert(
                id,
                Placed::Pending(Pending {
                    ids,
                    cols,
                    made: intern(format!("element-wise of {}", pa.made)),
                }),
            );
            Ok(())
        })();
        if let Err(e) = result {
            self.free(id);
            return Err(e);
        }
        Ok(Some((id, [rows, width])))
    }

    /// [`TpEngine::split_eltwise`] of whole buffers: each operand split (`Pending`), read whole
    /// as a block. `None` where one is not, or they are not split alike.
    pub(super) fn split_whole(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
        bf16: bool,
    ) -> Result<Option<(BufferId, [usize; 2])>, TtError> {
        let whole = |id: BufferId| -> Result<Option<BlockArg>, TtError> {
            match self.placed.get(&id) {
                Some(Placed::Pending(p)) => {
                    let t = self.bufs[0].operand(p.ids[0])?;
                    Ok(Some(BlockArg {
                        id,
                        at: [0, 0],
                        dims: [t.rows, t.cols],
                    }))
                }
                _ => Ok(None),
            }
        };
        let Some(ba) = whole(a)? else {
            return Ok(None);
        };
        let mut rest = [None; 2];
        for (k, x) in [b, c].into_iter().enumerate() {
            if let Some(x) = x {
                match whole(x)? {
                    Some(bx) => rest[k] = Some(bx),
                    None => return Ok(None),
                }
            }
        }
        self.split_eltwise(op, ba, rest[0], rest[1], bf16)
    }

    /// Refuses an element-wise chain with a row sum ([`reduces`]) over a [`Rows`] operand by
    /// name: each card holds different rows of attention by head, so a sum down them is not
    /// row-local ([`TpEngine::row_op`]).
    pub(super) fn rows_sum_refused(
        &self,
        kind: u32,
        ids: &[Option<BufferId>],
    ) -> Result<(), TtError> {
        let rows = |id: &BufferId| matches!(self.placed.get(id), Some(Placed::Rows(_)));
        if reduces(kind) && ids.iter().flatten().any(rows) {
            return Err(TtError::unsupported(
                "tensor parallelism: an element-wise chain with a row sum over attention by \
                 head's rows (each card holds different rows: the sum is not row-local)",
            ));
        }
        Ok(())
    }

    /// The one part a card of a tensor placed by columns in one segment (a KV cache placed by
    /// heads, `place_heads`): `None` for anything else.
    pub(super) fn one_part(&self, id: BufferId) -> Option<[Part; 2]> {
        match self.placed.get(&id) {
            Some(Placed::Parts(p)) if p.cards.iter().all(|c| c.len() == 1) => {
                Some([p.cards[0][0], p.cards[1][0]])
            }
            _ => None,
        }
    }

    /// Each card's columns of a split result inside block `x` of it, relative to the block's
    /// first column, each starting on a whole `unit` of the block and a whole number of them (or
    /// ending at the block's edge), the two cards' together the whole block. `None` otherwise.
    fn block_cols(&self, x: BlockArg, unit: usize) -> Option<(Pending, CardCols)> {
        let Some(Placed::Pending(p)) = self.placed.get(&x.id) else {
            return None;
        };
        let (lo, hi) = (x.at[1], x.at[1] + x.dims[1]);
        if x.at[1] % 32 != 0 {
            return None;
        }
        let mut cols: [Vec<(usize, usize)>; 2] = Default::default();
        for c in 0..2 {
            for &(c0, w) in &p.cols[c] {
                if c0 + w <= lo || c0 >= hi {
                    continue;
                }
                if c0 < lo || c0 + w > hi {
                    return None;
                }
                let o = c0 - lo;
                if o % unit != 0 || !(w % unit == 0 || o + w == x.dims[1]) {
                    return None;
                }
                cols[c].push((o, w));
            }
        }
        let covered: usize = cols.iter().flatten().map(|&(_, w)| w).sum();
        (covered == x.dims[1]).then(|| (p.clone(), cols))
    }

    /// A split result made from block `x` of a split result, each card's columns into its
    /// columns of a new destination of `out` (`f` writes one card's columns `(o, w)` of the block
    /// into the view it is given), with no exchange: the result is held split. `None` where `x` is
    /// not split by whole `unit`s ([`TpEngine::block_cols`]): the op then runs whole.
    fn split_block(
        &mut self,
        x: BlockArg,
        unit: usize,
        out: Elem,
        mut f: impl FnMut(
            &mut Session<T>,
            &DramBuffers,
            usize,
            &DramTensor,
            (usize, usize),
            &DramTensor,
        ) -> Result<(), TtError>,
    ) -> Result<Option<(BufferId, [usize; 2])>, TtError> {
        let Some((px, cols)) = self.block_cols(x, unit) else {
            return Ok(None);
        };
        let [rows, width] = x.dims;
        let (id, whole) = self.destination(rows, width, out)?;
        let result = (|| -> Result<(), TtError> {
            for c in 0..2 {
                let tx = self.bufs[c].operand(px.ids[c])?;
                for &(o, w) in &cols[c] {
                    let view = whole[c].cols_view(o, w).map_err(TtError::from)?;
                    f(self.mesh.card(c), &self.bufs[c], c, &tx, (o, w), &view)?;
                }
            }
            let ids = self.rep_ids(id)?;
            self.placed.insert(
                id,
                Placed::Pending(Pending {
                    ids,
                    cols,
                    made: intern(format!("a block op of {}", px.made)),
                }),
            );
            Ok(())
        })();
        if let Err(e) = result {
            self.free(id);
            return Err(e);
        }
        Ok(Some((id, [rows, width])))
    }

    /// RoPE on a block of a split result whose cards' columns are whole heads: each card's heads
    /// into its columns of a new split result (`Session::rope_into`), no exchange.
    pub(super) fn split_rope(
        &mut self,
        x: BlockArg,
        cos: BlockArg,
        sin: BlockArg,
        head: usize,
        bf16: bool,
    ) -> Result<Option<(BufferId, [usize; 2])>, TtError> {
        let tables = match (self.placed.get(&cos.id), self.placed.get(&sin.id)) {
            (Some(Placed::Rep(a)), Some(Placed::Rep(b))) => [*a, *b],
            _ => return Ok(None),
        };
        let out = if bf16 { Elem::BF16 } else { Elem::F32 };
        let rows = x.dims[0];
        self.split_block(x, head, out, |s, bufs, c, tx, (o, w), view| {
            let (tc, ts) = (bufs.operand(tables[0][c])?, bufs.operand(tables[1][c])?);
            let blk = |t, b: BlockArg| BlockOperand {
                tensor: t,
                at: [b.at[0], b.at[1] + o],
                dims: [rows, w],
            };
            s.rope_into(blk(tx, x), blk(&tc, cos), blk(&ts, sin), head, view)
                .map_err(TtError::from)
        })
    }

    /// A block of a split result cast (a value head's columns to a BF16 cache's type): each
    /// card's columns into its columns of a new split result (`Session::cast_block_into`).
    pub(super) fn split_cast(
        &mut self,
        a: BlockArg,
        bf16: bool,
    ) -> Result<Option<(BufferId, [usize; 2])>, TtError> {
        let out = if bf16 { Elem::BF16 } else { Elem::F32 };
        let rows = a.dims[0];
        self.split_block(a, 32, out, |s, _, _, ta, (o, w), view| {
            let block = BlockOperand {
                tensor: ta,
                at: [a.at[0], a.at[1] + o],
                dims: [rows, w],
            };
            s.cast_block_into(block, view).map_err(TtError::from)
        })
    }

    /// A block copy of a tensor whose cards hold different parts of it into a tensor of at most
    /// 32 rows, each card the moves whose source it holds, into its columns of one destination,
    /// held split (`Session::copy_blocks_partial`), no exchange: the context's copy out of a
    /// prompt chunk's rows a card ([`Rows`]), which makes it a column split again, and a block
    /// of a split result (a value head's columns, a decode step's cache write). `None` where a
    /// split result's move is not wholly one card's columns, the result is more than 32 rows, or
    /// the two cards would write the same columns: it is then gathered first. For rows a card,
    /// which are never gathered, those are refused by name.
    pub(super) fn split_copy(
        &mut self,
        a: BufferId,
        moves: &[BlockMove],
        dims: [usize; 2],
    ) -> Result<Option<(BufferId, [usize; 2])>, TtError> {
        // Each card's valid ranges of the source, along its rows (rows a card) or its columns
        // (a split result).
        let (ids, held, axis, made) = match self.placed.get(&a).cloned() {
            Some(Placed::Rows(r)) => (r.ids, r.rows, 0, "attention's rows by head"),
            Some(Placed::Pending(p)) => (p.ids, p.cols, 1, p.made),
            _ => return Ok(None),
        };
        let rows_a_card = axis == 0;
        let refuse = |why: String| -> Result<Option<(BufferId, [usize; 2])>, TtError> {
            match rows_a_card {
                true => Err(TtError::unsupported(format!(
                    "tensor parallelism: a block copy of attention's rows by head: {why}"
                ))),
                false => Ok(None),
            }
        };
        if dims[0] > 32 {
            return refuse(format!(
                "a result of {} rows (at most 32: a column split is one tile row)",
                dims[0]
            ));
        }
        let mut mine: [Vec<BlockMove>; 2] = Default::default();
        let mut cols: [Vec<(usize, usize)>; 2] = Default::default();
        for mv in moves {
            // A move's source span along the axis, cut where the cards' ranges meet: each piece
            // whole tiles of one card's (a block of a split result over both cards' columns).
            let src_extent = if mv.transposed {
                [mv.extent[1], mv.extent[0]]
            } else {
                mv.extent
            };
            let (start, end) = (mv.from[axis], mv.from[axis] + src_extent[axis]);
            let mut at = start;
            while at < end {
                let Some((c, stop)) = (0..2).find_map(|c| {
                    held[c]
                        .iter()
                        .find(|&&(s0, n)| s0 <= at && at < s0 + n)
                        .map(|&(s0, n)| (c, (s0 + n).min(end)))
                }) else {
                    return refuse(format!(
                        "a block from [{}, {}] reaches what neither card holds",
                        mv.from[0], mv.from[1]
                    ));
                };
                let whole_move = at == start && stop == end;
                if !whole_move
                    && (mv.transposed || at % 32 != 0 || !((stop - at) % 32 == 0 || stop == end))
                {
                    return refuse(format!(
                        "a block from [{}, {}] is not whole tiles of one card's",
                        mv.from[0], mv.from[1]
                    ));
                }
                let mut piece = *mv;
                if !whole_move {
                    piece.from[axis] = at;
                    piece.to[axis] += at - start;
                    piece.extent[axis] = stop - at;
                }
                mine[c].push(piece);
                cols[c].push((piece.to[1], piece.extent[1]));
                at = stop;
            }
        }
        let cols = cols.map(merged);
        if meet(&cols[0], &cols[1]) {
            return refuse("the two cards' blocks write the same columns".into());
        }
        let elem = self.bufs[0].operand(ids[0])?.elem;
        let (id, whole) = self.destination(dims[0], dims[1], elem)?;
        let result = (|| -> Result<(), TtError> {
            for c in 0..2 {
                if mine[c].is_empty() {
                    continue;
                }
                let t = self.bufs[c].operand(ids[c])?;
                self.mesh
                    .card(c)
                    .copy_blocks_partial(&t, &mine[c], dims, Some(&whole[c]))
                    .map_err(TtError::from)?;
            }
            let ids = self.rep_ids(id)?;
            self.placed.insert(
                id,
                Placed::Pending(Pending {
                    ids,
                    cols,
                    made: intern(format!("a block copy of {made}")),
                }),
            );
            Ok(())
        })();
        if let Err(e) = result {
            self.free(id);
            return Err(e);
        }
        Ok(Some((id, dims)))
    }

    /// `a + b` where one of them is a row-parallel product's sum not yet made ([`HalvesSum`]) and
    /// the other a replicated F32 tensor of its shape (the residual): one SFPU pass a card,
    /// `kind_sfpu::ADD_ADD` (`x + (p0 + p1)`, the partials' blocks read where they lie), bit for
    /// bit the sum then the add (two F32 roundings; IEEE addition commutes, so `x + s` and `s + x`
    /// are one value), its result rounded at the pack to BF16 where asked, as the add's would be.
    /// The sum stays held for any other reader. `None` for anything else.
    pub(super) fn halves_add(
        &mut self,
        a: BufferId,
        b: BufferId,
        bf16: bool,
    ) -> Result<Option<(BufferId, [usize; 2])>, TtError> {
        let (h, x) = match (self.placed.get(&a), self.placed.get(&b)) {
            (Some(Placed::Halves(h)), Some(Placed::Rep(x))) => (h.clone(), *x),
            (Some(Placed::Rep(x)), Some(Placed::Halves(h))) => (h.clone(), *x),
            _ => return Ok(None),
        };
        let t = self.bufs[0].operand(x[0])?;
        if [t.rows, t.cols] != [h.m, h.n] || t.elem != Elem::F32 {
            return Ok(None);
        }
        let dims = [h.m, h.n];
        let add = tt_kernels::tensor::Eltwise {
            kind: tt_kernels::sfpu::ops::kind_sfpu::ADD_ADD,
            scalar: 0.0,
            scalar2: 0.0,
        };
        let mut out = Vec::new();
        for c in 0..2 {
            let block = |at: usize| BlockArg {
                id: h.ids[c],
                at: [0, at],
                dims,
            };
            let made = self.bufs[c].eltwise_blocks_as(
                self.mesh.card(c),
                add,
                block(h.at[0]),
                Some(block(
                    match SUM_ONE_BLOCK.load(std::sync::atomic::Ordering::Relaxed) {
                        true => h.at[0],
                        false => h.at[1],
                    },
                )),
                Some(BlockArg {
                    id: x[c],
                    at: [0, 0],
                    dims,
                }),
                bf16.then_some(Elem::BF16),
            );
            match made {
                Ok(r) => out.push(r),
                Err(e) => {
                    for (i, (id, _)) in out.into_iter().enumerate() {
                        self.bufs[i].free(self.mesh.card(i), id);
                    }
                    return Err(e);
                }
            }
        }
        FUSED_ADDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.rep([out[0], out[1]]).map(Some)
    }

    /// [`TpEngine::halves_add`] for blocks: each the whole of its tensor.
    pub(super) fn halves_add_blocks(
        &mut self,
        a: BlockArg,
        b: BlockArg,
        bf16: bool,
    ) -> Result<Option<(BufferId, [usize; 2])>, TtError> {
        let whole = |e: &Self, x: BlockArg| -> bool {
            x.at == [0, 0]
                && match e.placed.get(&x.id) {
                    Some(Placed::Halves(h)) => x.dims == [h.m, h.n],
                    Some(Placed::Rep(ids)) => e.bufs[0]
                        .operand(ids[0])
                        .is_ok_and(|t| x.dims == [t.rows, t.cols]),
                    _ => false,
                }
        };
        if !(whole(self, a) && whole(self, b)) {
            return Ok(None);
        }
        self.halves_add(a.id, b.id, bf16)
    }

    /// The greedy pick on a row held split (a tied head's logits): each card's
    /// argmax over its own columns as one partial of `tt_kernels::sfpu::select` (its best key
    /// and that key's index, counted as the row's own column), in its tile of a reserve
    /// destination; one exchange of those tiles; then on both cards the argmax's own choice over
    /// every part's partial. The order is total (the key, then the smaller index), so the id is
    /// the single card's `argmax_row` bit for bit (the first maximum, the first NaN, `-0` and
    /// `+0` equal) and the same on both cards: replicated, I32 `[rows, 1]`. `None` for a row not
    /// held split, not F32, of more than 32 rows or with a card holding none of it: it then runs
    /// whole, gathered first.
    pub(super) fn split_argmax(
        &mut self,
        a: BufferId,
    ) -> Result<Option<(BufferId, [usize; 2])>, TtError> {
        let Some(Placed::Pending(p)) = self.placed.get(&a).cloned() else {
            return Ok(None);
        };
        let whole = [
            self.bufs[0].operand(p.ids[0])?,
            self.bufs[1].operand(p.ids[1])?,
        ];
        let rows = whole[0].rows;
        if whole[0].elem != Elem::F32
            || !(1..=32).contains(&rows)
            || p.cols.iter().any(|c| c.is_empty())
        {
            return Ok(None);
        }
        // A tile a part: card 0's parts' partials first, then card 1's.
        let n = [p.cols[0].len(), p.cols[1].len()];
        let (id, into) = self.destination(rows, 32 * (n[0] + n[1]), Elem::F32)?;
        let local = PICK_LOCAL.load(std::sync::atomic::Ordering::Relaxed);
        let result = (|| -> Result<(BufferId, [usize; 2]), TtError> {
            for c in 0..2 {
                let at0 = if c == 0 { 0 } else { n[0] };
                for (k, &(col0, w)) in p.cols[c].iter().enumerate() {
                    let view = whole[c].cols_view(col0, w).map_err(TtError::from)?;
                    let first = if local { 0 } else { col0 };
                    self.mesh
                        .card(c)
                        .argmax_partial_into(&view, first, &into[c], at0 + k)
                        .map_err(TtError::from)?;
                }
            }
            let ids = self.rep_ids(id)?;
            let cols = [vec![(0, 32 * n[0])], vec![(32 * n[0], 32 * n[1])]];
            self.placed.insert(
                id,
                Placed::Pending(Pending {
                    ids,
                    cols,
                    made: PICK,
                }),
            );
            self.gather_for(id, "the pick's choice")?;
            let r = self.each("argmax", |bf, s, m| bf.argmax_of_partials(s, m.id(id)?))?;
            self.rep(r)
        })();
        // Its readers are issued; free again two exchanges on (module docs).
        self.free(id);
        result.map(Some)
    }
}
