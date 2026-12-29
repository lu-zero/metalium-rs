//! Running one op on both cards: what each card's arguments are ([`Map`]), and what its results are
//! held as.

use std::collections::HashMap;

use tt_device::Transport;
use tt_kernels::session::Session;

use super::probes::NO_ROW_OPS;
use super::{intern, Experts, Local, Part, Parts, Placed, RowParts, Rows, TpEngine};
use crate::error::TtError;
use crate::server::{BlockArg, BufferId, DramBuffers, PowArg};

/// A row-parallel weight read by anything but a product with it as `B`: refused by name.
pub(super) fn row_parts_refused(p: &RowParts, op: &str) -> TtError {
    TtError::unsupported(format!(
        "tensor parallelism: a weight split over the cards by its rows ([{}, {}], the Megatron \
         layout's `o` or `down`: `place_split` along `K`, card 0 rows {}..{}) is read only as a \
         product's `B`, untransposed, by at most 32 rows of `A`, not by {op}",
        p.rows,
        p.cols,
        p.k[0].0,
        p.k[0].0 + p.k[0].1
    ))
}

pub(super) fn experts_refused(x: &Experts, op: &str) -> TtError {
    TtError::unsupported(format!(
        "tensor parallelism: an expert matrix dealt by expert ([{}, {}], {} experts a card along \
         dimension {}: `place_experts`, read only by a routed product over its experts), not by {op}",
        x.rows, x.cols, x.held, x.dim
    ))
}

pub(super) fn local_refused(l: &Local, op: &str) -> TtError {
    TtError::unsupported(format!(
        "tensor parallelism: a result whose values differ per card ({}: each card's own experts; \
         read only by element-wise ops, repacks and a routed `down` over experts dealt alike), \
         not by {op}",
        l.made
    ))
}

/// Each buffer id of one card, for an op's arguments.
pub(super) struct Map<'a> {
    placed: &'a HashMap<BufferId, Placed>,
    pub(super) card: usize,
    op: &'static str,
    /// Split results the op asked for whole: gathered, and the op run again ([`TpEngine::each`]).
    missing: &'a std::cell::RefCell<Vec<BufferId>>,
    /// A row-local op ([`TpEngine::row_op`]): [`Rows`] operands are read as each card's own
    /// buffer, and noted here; else they are refused.
    rows: Option<&'a std::cell::RefCell<Vec<Rows>>>,
    /// An op run on each card's own values ([`TpEngine::local_op`]): a [`Local`] operand is read
    /// as the card's own buffer; else it is refused.
    local: bool,
}

impl Map<'_> {
    pub(super) fn id(&self, id: BufferId) -> Result<BufferId, TtError> {
        match self.placed.get(&id) {
            Some(Placed::Rep(ids)) => Ok(ids[self.card]),
            Some(Placed::Pending(_)) => {
                self.missing.borrow_mut().push(id);
                Err(TtError::Device(format!(
                    "tensor parallelism: buffer {id} is split (gathered before {})",
                    self.op
                )))
            }
            Some(Placed::Parts(p)) => Err(TtError::unsupported(format!(
                "{}: a tensor split over the cards by columns ([{}, {}]: a weight by \
                 `place_split`, read only by a product of a replicated row of at most 32 rows; \
                 a KV cache by `place_heads`, read only by its writes, attention and a prompt \
                 chunk's batched products), not by {}",
                "tensor parallelism", p.rows, p.cols, self.op
            ))),
            Some(Placed::RowParts(p)) => Err(row_parts_refused(p, self.op)),
            Some(Placed::Experts(x)) => Err(experts_refused(x, self.op)),
            Some(Placed::Local(l)) => match self.local {
                true => Ok(l.ids[self.card]),
                false => Err(local_refused(l, self.op)),
            },
            Some(Placed::Halves(_)) => {
                self.missing.borrow_mut().push(id);
                Err(TtError::Device(format!(
                    "tensor parallelism: buffer {id} is a sum not yet made (made before {})",
                    self.op
                )))
            }
            Some(Placed::Rows(r)) => match self.rows {
                Some(seen) => {
                    seen.borrow_mut().push(r.clone());
                    Ok(r.ids[self.card])
                }
                None => Err(TtError::unsupported(format!(
                    "tensor parallelism: buffer {id} holds each card's rows of attention by head \
                     over a KV cache placed by heads (read only by row-local ops: element-wise \
                     ops on whole rows, reductions along a row, `softmax_rows`; a batched \
                     product over the cache and the context's block copy), not by {}",
                    self.op
                ))),
            },
            None => Err(TtError::Device(format!("no device buffer {id}"))),
        }
    }
    pub(super) fn opt(&self, id: Option<BufferId>) -> Result<Option<BufferId>, TtError> {
        id.map(|i| self.id(i)).transpose()
    }
    pub(super) fn blk(&self, a: BlockArg) -> Result<BlockArg, TtError> {
        Ok(BlockArg {
            id: self.id(a.id)?,
            ..a
        })
    }
    pub(super) fn oblk(&self, a: Option<BlockArg>) -> Result<Option<BlockArg>, TtError> {
        a.map(|b| self.blk(b)).transpose()
    }
    pub(super) fn ids(&self, ids: &[BufferId]) -> Result<Vec<BufferId>, TtError> {
        ids.iter().map(|&i| self.id(i)).collect()
    }
    pub(super) fn pow(&self, p: PowArg) -> Result<PowArg, TtError> {
        Ok(match p {
            PowArg::Tensor(i) => PowArg::Tensor(self.id(i)?),
            PowArg::Int(i) => PowArg::Int(self.id(i)?),
            PowArg::Scalar(s) => PowArg::Scalar(s),
        })
    }
}

impl<T: Transport> TpEngine<T>
where
    Session<T>: Send,
{
    /// `f` on both cards, each with its own ids (refusing a split buffer by `op`'s name).
    pub(super) fn each<R>(
        &mut self,
        op: &'static str,
        f: impl FnMut(&mut DramBuffers, &mut Session<T>, &Map<'_>) -> Result<R, TtError>,
    ) -> Result<[R; 2], TtError> {
        self.each_with(op, None, false, f)
    }

    /// [`TpEngine::each`], with [`Rows`] operands read as each card's own buffer where `rows` is
    /// given (noted there).
    pub(super) fn each_with<R>(
        &mut self,
        op: &'static str,
        rows: Option<&std::cell::RefCell<Vec<Rows>>>,
        local: bool,
        mut f: impl FnMut(&mut DramBuffers, &mut Session<T>, &Map<'_>) -> Result<R, TtError>,
    ) -> Result<[R; 2], TtError> {
        // A split result read whole is gathered first, and the op run again: ids are mapped as
        // arguments, before an op does any work. An op one card refuses is neither's: what either
        // made of it is freed.
        loop {
            let newest = [0, 1].map(|c| self.bufs[c].newest());
            let missing = std::cell::RefCell::new(Vec::new());
            let Self {
                placed, bufs, mesh, ..
            } = self;
            let m0 = Map {
                placed,
                card: 0,
                op,
                missing: &missing,
                rows,
                local,
            };
            let r0 = f(&mut bufs[0], mesh.card(0), &m0);
            let missing = missing.into_inner();
            if !missing.is_empty() {
                for id in missing {
                    self.gather_for(id, op)?;
                }
                continue;
            }
            let r0 = match r0 {
                Ok(r) => r,
                Err(e) => {
                    self.free_since(newest);
                    return Err(e);
                }
            };
            let Self {
                placed, bufs, mesh, ..
            } = self;
            let none = std::cell::RefCell::new(Vec::new());
            let m1 = Map {
                placed,
                card: 1,
                op,
                missing: &none,
                rows,
                local,
            };
            return match f(&mut bufs[1], mesh.card(1), &m1) {
                Ok(r1) => Ok([r0, r1]),
                Err(e) => {
                    self.free_since(newest);
                    Err(e)
                }
            };
        }
    }

    /// Free what each card made after its newest buffer was `newest`'s.
    fn free_since(&mut self, newest: [BufferId; 2]) {
        for (c, newest) in newest.into_iter().enumerate() {
            self.bufs[c].free_since(self.mesh.card(c), newest);
        }
    }

    /// [`TpEngine::rep_ids`], a split result gathered first.
    pub(super) fn whole_ids(&mut self, id: BufferId) -> Result<[BufferId; 2], TtError> {
        self.gather_for(id, "a read back")?;
        self.rep_ids(id)
    }

    /// Both cards' results of one op, one replicated buffer.
    pub(super) fn rep(
        &mut self,
        r: [(BufferId, [usize; 2]); 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if r[0].1 != r[1].1 {
            for (c, (i, _)) in r.into_iter().enumerate() {
                self.bufs[c].free(self.mesh.card(c), i);
            }
            return Err(TtError::Device(format!(
                "tensor parallelism: the cards made [{}, {}] and [{}, {}] of one op",
                r[0].1[0], r[0].1[1], r[1].1[0], r[1].1[1]
            )));
        }
        let id = self.name(Placed::Rep([r[0].0, r[1].0]));
        Ok((id, r[0].1))
    }

    /// An op replicated on both cards.
    pub(super) fn rep_op(
        &mut self,
        op: &'static str,
        f: impl FnMut(
            &mut DramBuffers,
            &mut Session<T>,
            &Map<'_>,
        ) -> Result<(BufferId, [usize; 2]), TtError>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let r = self.each(op, f)?;
        self.rep(r)
    }

    /// An op each of whose output rows reads only the same row of each operand (an element-wise
    /// op on whole rows, a reduction along a row) on both cards. Where an operand holds each
    /// card's rows of attention by head ([`Rows`], a prompt chunk's scores: the composed softmax's
    /// scale and mask, maximum, `SUB_EXP`, sum and `DIV` when `softmax_rows` does not take them),
    /// each card runs it on its own buffer and the result holds the same rows: every such operand
    /// must hold the same rows and be as tall as the result (no row of one broadcast down the
    /// others). Else a replicated op ([`TpEngine::rep_op`]).
    pub(super) fn row_op(
        &mut self,
        op: &'static str,
        f: impl FnMut(
            &mut DramBuffers,
            &mut Session<T>,
            &Map<'_>,
        ) -> Result<(BufferId, [usize; 2]), TtError>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if NO_ROW_OPS.load(std::sync::atomic::Ordering::Relaxed) {
            return self.rep_op(op, f);
        }
        let seen = std::cell::RefCell::new(Vec::new());
        let r = self.each_with(op, Some(&seen), false, f)?;
        let seen = seen.into_inner();
        let Some(first) = seen.first().cloned() else {
            return self.rep(r);
        };
        let tall = |e: &Self, x: &Rows| -> bool {
            (0..2).all(|c| {
                e.bufs[c]
                    .operand(x.ids[c])
                    .is_ok_and(|t| t.rows == r[c].1[0])
            })
        };
        if r[0].1 != r[1].1 || !seen.iter().all(|x| x.rows == first.rows && tall(self, x)) {
            for c in 0..2 {
                self.bufs[c].free(self.mesh.card(c), r[c].0);
            }
            return Err(TtError::unsupported(format!(
                "tensor parallelism: {op} of attention by head's rows a card whose operands hold \
                 different rows, or broadcast one row down the others"
            )));
        }
        let id = self.name(Placed::Rows(Rows {
            ids: [r[0].0, r[1].0],
            rows: first.rows,
        }));
        Ok((id, r[0].1))
    }

    /// Whether every block of a [`Rows`] buffer among `blocks` covers its rows whole from row 0
    /// (so the op is row-local on it): else such a block is refused by name.
    pub(super) fn rows_whole(&self, blocks: &[Option<BlockArg>]) -> bool {
        blocks
            .iter()
            .flatten()
            .all(|x| match self.placed.get(&x.id) {
                Some(Placed::Rows(r)) => {
                    x.at[0] == 0
                        && self.bufs[0]
                            .operand(r.ids[0])
                            .is_ok_and(|t| t.rows == x.dims[0])
                }
                _ => true,
            })
    }

    pub(super) fn rep_ids(&self, id: BufferId) -> Result<[BufferId; 2], TtError> {
        match self.placed.get(&id) {
            Some(Placed::Rep(ids)) => Ok(*ids),
            Some(Placed::Pending(_)) => Err(TtError::Device(format!(
                "tensor parallelism: buffer {id} is split (gather it first)"
            ))),
            Some(Placed::Parts(_)) => Err(TtError::unsupported(
                "tensor parallelism: a tensor split over the cards by columns (a weight by \
                 `place_split`, a KV cache by `place_heads`) cannot be read back whole",
            )),
            Some(Placed::RowParts(p)) => Err(row_parts_refused(p, "a read back")),
            Some(Placed::Experts(x)) => Err(experts_refused(x, "a read back")),
            Some(Placed::Local(l)) => Err(local_refused(l, "a read back")),
            Some(Placed::Halves(_)) => Err(TtError::Device(format!(
                "tensor parallelism: buffer {id} is a sum not yet made (gather it first)"
            ))),
            Some(Placed::Rows(_)) => Err(TtError::unsupported(format!(
                "tensor parallelism: buffer {id} holds each card's rows of attention by head \
                 (never gathered) and cannot be read back whole"
            ))),
            None => Err(TtError::Device(format!("no device buffer {id}"))),
        }
    }

    /// A unary op on a buffer that may be split: each part on its card (a split weight cast to
    /// its stored format), else replicated.
    pub(super) fn per_part(
        &mut self,
        op: &'static str,
        id: BufferId,
        mut f: impl FnMut(
            &mut DramBuffers,
            &mut Session<T>,
            BufferId,
        ) -> Result<(BufferId, [usize; 2]), TtError>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Some(Placed::Experts(x)) = self.placed.get(&id).cloned() {
            // Each card's experts (a cast to their stored format), the op once on them.
            let mut ids = [BufferId::MAX; 2];
            for c in 0..2 {
                let (pid, dims) = f(&mut self.bufs[c], self.mesh.card(c), x.ids[c])?;
                ids[c] = pid;
                let own = self.bufs[c].operand(x.ids[c]).map(|t| [t.rows, t.cols]);
                if own.as_ref().ok() != Some(&dims) {
                    for (i, &b) in ids.iter().enumerate().take(c + 1) {
                        self.bufs[i].free(self.mesh.card(i), b);
                    }
                    return Err(TtError::Device(format!(
                        "tensor parallelism: {op} of a card's experts made [{}, {}]",
                        dims[0], dims[1]
                    )));
                }
            }
            let dims = [x.rows, x.cols];
            return Ok((self.name(Placed::Experts(Experts { ids, ..x })), dims));
        }
        if self.any_local(&[Some(id)]) {
            return self.local_op(op, |b, s, m| f(b, s, m.id(id)?));
        }
        if let Some(Placed::RowParts(r)) = self.placed.get(&id).cloned() {
            // Each card's rows, the op once on them.
            let mut ids = [0; 2];
            for c in 0..2 {
                let (pid, dims) = f(&mut self.bufs[c], self.mesh.card(c), r.ids[c])?;
                ids[c] = pid;
                if dims != [r.k[c].1, r.cols] {
                    for i in 0..=c {
                        self.bufs[i].free(self.mesh.card(i), ids[i]);
                    }
                    return Err(TtError::Device(format!(
                        "tensor parallelism: {op} of a card's [{}, {}] rows made [{}, {}]",
                        r.k[c].1, r.cols, dims[0], dims[1]
                    )));
                }
            }
            let dims = [r.rows, r.cols];
            return Ok((self.name(Placed::RowParts(RowParts { ids, ..r })), dims));
        }
        let Some(Placed::Parts(p)) = self.placed.get(&id).cloned() else {
            return self.rep_op(op, |b, s, m| f(b, s, m.id(id)?));
        };
        let mut cards: [Vec<Part>; 2] = Default::default();
        for c in 0..2 {
            // A card's parts are one tensor: the op once on it.
            let Some(first) = p.cards[c].first() else {
                continue;
            };
            let width: usize = p.cards[c].iter().map(|part| part.cols).sum();
            let (pid, dims) = f(&mut self.bufs[c], self.mesh.card(c), first.id)?;
            if dims != [p.rows, width] {
                return Err(TtError::Device(format!(
                    "tensor parallelism: {op} of a card's [{}, {width}] parts made [{}, {}]",
                    p.rows, dims[0], dims[1]
                )));
            }
            cards[c] = p.cards[c]
                .iter()
                .map(|part| Part { id: pid, ..*part })
                .collect();
        }
        let dims = [p.rows, p.cols];
        let id = self.name(Placed::Parts(Parts {
            rows: p.rows,
            cols: p.cols,
            cards,
        }));
        Ok((id, dims))
    }

    /// Whether any of `ids` holds each card's own values ([`Local`]).
    pub(super) fn any_local(&self, ids: &[Option<BufferId>]) -> bool {
        ids.iter()
            .flatten()
            .any(|id| matches!(self.placed.get(id), Some(Placed::Local(_))))
    }

    /// An op on each card's own values ([`Local`]; replicated operands read as they are, split
    /// ones gathered first): run on each card, its result each card's own again.
    pub(super) fn local_op(
        &mut self,
        op: &'static str,
        f: impl FnMut(
            &mut DramBuffers,
            &mut Session<T>,
            &Map<'_>,
        ) -> Result<(BufferId, [usize; 2]), TtError>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let r = self.each_with(op, None, true, f)?;
        if r[0].1 != r[1].1 {
            for (c, (i, _)) in r.into_iter().enumerate() {
                self.bufs[c].free(self.mesh.card(c), i);
            }
            return Err(TtError::Device(format!(
                "tensor parallelism: the cards made [{}, {}] and [{}, {}] of one op",
                r[0].1[0], r[0].1[1], r[1].1[0], r[1].1[1]
            )));
        }
        let id = self.name(Placed::Local(Local {
            ids: [r[0].0, r[1].0],
            made: intern(format!("{op} of each card's experts")),
        }));
        Ok((id, r[0].1))
    }

    /// `id` replicated on both cards (a split result gathered first), else refused by `op`'s name.
    pub(super) fn rep_ids_mapped(
        &mut self,
        id: BufferId,
        op: &'static str,
    ) -> Result<[BufferId; 2], TtError> {
        self.gather_for(id, op)?;
        let m = std::cell::RefCell::new(Vec::new());
        let map = |c| Map {
            placed: &self.placed,
            card: c,
            op,
            missing: &m,
            rows: None,
            local: false,
        };
        Ok([map(0).id(id)?, map(1).id(id)?])
    }
}
