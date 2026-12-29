//! Products with a split weight: by its columns, and by its rows (the Megatron layout).
//!
//! A comment here that names the module docs means [`super`]'s.

use tt_device::Transport;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::Session;
use tt_kernels::tensor::{DramTensor, Elem, Layout};

use super::layout::{deal, merged};
use super::probes::{HALVES_SWAPPED, K_HALF_OFF, ONE_TILE_OFF, WHOLE};
use super::run::{experts_refused, local_refused, row_parts_refused};
use super::{intern, HalvesSum, Pending, Placed, Ranges, RowParts, TpEngine, TRANSPOSED_SPLIT_MIN};
use crate::error::TtError;
use crate::server::{BufferId, Engine};

impl<T: Transport> TpEngine<T>
where
    Session<T>: Send,
{
    /// `A @ B` over a row-parallel `B` (the Megatron layout): each card its `K` half,
    /// `A`'s columns `k[c]` times its rows of `B`, into its block of an F32 partials destination
    /// (`Session::matmul_dram_half_into`: `[m, 2 np]`, card 0's at column 0, card 1's at `np`);
    /// one exchange of the partials (each card's block into the same block on the other); then on
    /// both cards the halves added, card 0's first, rounded once at the pack to `out`
    /// (`Session::halves_sum_as`): replicated, the same bits on both cards, and one card's
    /// `TT_ROW_PARALLEL=halves` product bit for bit. `A` held split by those same `K` halves (the
    /// context by head, `silu * up`) is read where it lies, no gather; any other `A` is gathered
    /// first and each card reads its columns of the whole: the same halves either way.
    #[allow(clippy::too_many_arguments)]
    fn row_product(
        &mut self,
        a: BufferId,
        ta: bool,
        r: RowParts,
        tb: bool,
        fidelity: Fidelity,
        out: Elem,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if ta || tb {
            return Err(row_parts_refused(&r, "a transposed product"));
        }
        let (route, budget) = (self.route, self.budget);
        let local = match self.placed.get(&a) {
            Some(Placed::Pending(p))
                if (0..2).all(|c| merged(p.cols[c].clone()) == vec![r.k[c]]) =>
            {
                Some(p.ids)
            }
            _ => None,
        };
        let a_ids =
            match local {
                Some(ids) => ids,
                None => {
                    self.gather_for(a, "a row-parallel product's A")?;
                    match self.placed.get(&a) {
                        Some(Placed::Rep(ids)) => *ids,
                        _ => return Err(TtError::unsupported(
                            "tensor parallelism: a row-parallel product's `A` neither replicated \
                             nor split by its `K` halves",
                        )),
                    }
                }
            };
        let ta0 = self.bufs[0].operand(a_ids[0])?;
        let (m, k, n) = (ta0.rows, ta0.cols, r.cols);
        if k != r.rows {
            return Err(TtError::Device(format!(
                "tensor parallelism: a product of [{m}, {k}] by [{}, {n}]",
                r.rows
            )));
        }
        if !(1..=32).contains(&m) {
            return Err(row_parts_refused(&r, &format!("a product of {m} rows")));
        }
        let np = n.div_ceil(32) * 32;
        let off = K_HALF_OFF.load(std::sync::atomic::Ordering::Relaxed);
        let at = match HALVES_SWAPPED.load(std::sync::atomic::Ordering::Relaxed) {
            true => [np, 0],
            false => [0, np],
        };
        // Card `c`'s `K` half into its block of `into` (`[m, 2 np]`, row form).
        let partial = |e: &mut Self, c: usize, into: &DramTensor| -> Result<(), TtError> {
            let a_c = e.bufs[c].operand(a_ids[c])?;
            let half = e.bufs[c].operand(r.ids[c])?;
            // The negative control: card 1's half of `A` one tile column early.
            let k0 = r.k[c].0 - if off && c == 1 { 32 } else { 0 };
            let into = into.run_view(c * np, m, n).map_err(TtError::from)?;
            e.mesh
                .card(c)
                .matmul_dram_half_into(&a_c, k0, &half, route, fidelity, budget, &into)
                .map_err(TtError::from)
        };
        let Some(t) = tt_kernels::tensor::dense_slots(m, n) else {
            // More than 16 rows (a prompt chunk's): the partials crossed as whole tiles, the
            // destination their row form.
            let made = intern(format!("row-parallel product {m}x{k}x{n}'s partials"));
            let (id, whole) = self.destination(m, 2 * np, Elem::F32)?;
            let result = (|| -> Result<(BufferId, [usize; 2]), TtError> {
                for c in 0..2 {
                    partial(self, c, &whole[c])?;
                }
                let ids = self.rep_ids(id)?;
                self.placed.insert(
                    id,
                    Placed::Pending(Pending {
                        ids,
                        cols: [vec![(0, np)], vec![(np, np)]],
                        made,
                    }),
                );
                self.gather_for(id, "the halves' sum")?;
                let sums = self.each("the halves' sum", |bf, s, mp| {
                    let t = bf.operand(mp.id(id)?)?;
                    let sum = s.halves_sum_as(&t, at, n, out).map_err(TtError::from)?;
                    Ok(bf.insert_any(sum))
                })?;
                self.rep(sums)
            })();
            // Its readers are issued; free again two exchanges on (module docs).
            self.free(id);
            return result;
        };
        // At most 16 rows (a decode row's): each card's partials in a row-form temporary of its
        // own (nothing crosses into it), its own half sent dense (`Session::rows_to_dense`: a
        // `[1, 2048]` FP32 partial's 8 KiB in 2 slots, not 256 KiB of whole tiles) from its block
        // of a reserve destination (`[1, 64 t]`: card 0's at slot 0, card 1's at `t`), the other
        // card's received there and put back in its rows (`Session::rows_from_dense`) before the
        // same sum: the same values, so the same bits as one card's oracle.
        let made = intern(format!("row-parallel product {m}x{k}x{n}'s dense partials"));
        let mut parts = Vec::new();
        for c in 0..2 {
            match self.mesh.card(c).empty(m, 2 * np, Elem::F32) {
                Ok(p) => parts.push(p),
                Err(e) => {
                    for p in parts {
                        let _ = self.mesh.card(0).free(p);
                    }
                    return Err(e.into());
                }
            }
        }
        let fused = out == Elem::F32 && n % 32 == 0;
        let dest = self.destination(1, 2 * 32 * t, Elem::F32);
        let result = (|| -> Result<(), TtError> {
            let (id, whole) = dest.as_ref().map_err(Clone::clone)?;
            let block = |w: &DramTensor, c: usize| w.cols_view(c * 32 * t, 32 * t);
            for c in 0..2 {
                // The product, then its rows packed by the units that wrote them
                // (in a trace no barrier between, so the product in effect writes them dense).
                let a_c = self.bufs[c].operand(a_ids[c])?;
                let half = self.bufs[c].operand(r.ids[c])?;
                let k0 = r.k[c].0 - if off && c == 1 { 32 } else { 0 };
                let own = parts[c].run_view(c * np, m, n).map_err(TtError::from)?;
                let sent = block(&whole[c], c).map_err(TtError::from)?;
                self.mesh
                    .card(c)
                    .matmul_dram_half_dense(&a_c, k0, &half, route, fidelity, budget, &own, &sent)
                    .map_err(TtError::from)?;
            }
            let ids = self.rep_ids(*id)?;
            self.placed.insert(
                *id,
                Placed::Pending(Pending {
                    ids,
                    cols: [vec![(0, 32 * t)], vec![(32 * t, 32 * t)]],
                    made,
                }),
            );
            self.gather_for(*id, "the halves' sum")?;
            for c in 0..2 {
                let o = 1 - c;
                let got = block(&whole[c], o).map_err(TtError::from)?;
                let into = parts[c].run_view(o * np, m, n).map_err(TtError::from)?;
                self.mesh
                    .card(c)
                    .rows_from_dense(&got, &into)
                    .map_err(TtError::from)?;
            }
            Ok(())
        })();
        // Its readers are issued; free again two exchanges on (module docs).
        if let Ok((id, _)) = dest {
            self.free(id);
        }
        if let Err(e) = result {
            for (c, p) in parts.into_iter().enumerate() {
                let _ = self.mesh.card(c).free(p);
            }
            return Err(e);
        }
        // The sum held, not made: the next add takes the partials as they lie
        // (`ADD_ADD`); any other reader makes it first ([`TpEngine::gather_for`]). Where the sum is
        // not F32 or `n` not whole tiles (no whole-tile blocks to add), made now.
        let mut held = [BufferId::MAX; 2];
        for (c, p) in parts.into_iter().enumerate() {
            held[c] = self.bufs[c].insert(p).0;
        }
        let id = self.name(Placed::Halves(HalvesSum {
            ids: held,
            m,
            n,
            at,
            out,
        }));
        if !fused {
            if let Err(e) = self.gather_for(id, "") {
                self.free(id);
                return Err(e);
            }
        }
        Ok((id, [m, n]))
    }

    /// `op(A) @ op(B)` with a result of `out`: split over the cards where `B` is (module docs),
    /// else on both cards whole.
    pub(super) fn product(
        &mut self,
        a: BufferId,
        ta: bool,
        b: BufferId,
        tb: bool,
        fidelity: Fidelity,
        out: Elem,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Some(Placed::RowParts(r)) = self.placed.get(&b).cloned() {
            return self.row_product(a, ta, r, tb, fidelity, out);
        }
        if let Some(Placed::RowParts(r)) = self.placed.get(&a) {
            return Err(row_parts_refused(r, "a product's `A`"));
        }
        match self.placed.get(&a) {
            Some(Placed::Local(l)) => return Err(local_refused(l, "a product's `A`")),
            Some(Placed::Experts(x)) => return Err(experts_refused(x, "a product's `A`")),
            _ => {}
        }
        let (route, budget) = (self.route, self.budget);
        let a_ids = self
            .gather_for(a, "a product's A")
            .and_then(|()| self.rep_ids(a))
            .map_err(|_| {
                TtError::unsupported(
                    "tensor parallelism: a product's `A` split over the cards (only `B` is dealt)",
                )
            })?;
        let ta0 = self.bufs[0].operand(a_ids[0])?;
        let m = if ta { ta0.cols } else { ta0.rows };
        // Each card's `B` (one tensor of its parts side by side) and the whole's columns its
        // product's columns go to, in order: one product a card.
        let mut dealt: [Option<(DramTensor, Ranges)>; 2] = Default::default();
        let n;
        self.gather_for(b, "a product's B")?;
        match self.placed.get(&b).cloned() {
            Some(Placed::Parts(p)) => {
                if tb {
                    return Err(TtError::unsupported(
                        "tensor parallelism: a split weight read transposed",
                    ));
                }
                if m > 32 {
                    return Err(TtError::unsupported(format!(
                        "tensor parallelism: a split weight's product of {m} rows (at most 32: a \
                         decode row or a chunk's)"
                    )));
                }
                n = p.cols;
                for c in 0..2 {
                    if let Some(first) = p.cards[c].first() {
                        let runs = match ONE_TILE_OFF.load(std::sync::atomic::Ordering::Relaxed) {
                            // The negative control: a card's second part one tile column on.
                            true => p.cards[c]
                                .iter()
                                .enumerate()
                                .map(|(i, x)| (x.col0 + 32 * usize::from(i == 1), x.cols))
                                .collect(),
                            false => p.cards[c].iter().map(|x| (x.col0, x.cols)).collect(),
                        };
                        dealt[c] = Some((self.bufs[c].operand(first.id)?, runs));
                    }
                }
            }
            Some(Placed::Rep(b_ids)) => {
                let tb0 = self.bufs[0].operand(b_ids[0])?;
                let (rows_b, cols_b) = (tb0.rows, tb0.cols);
                let wide = tb
                    && rows_b >= TRANSPOSED_SPLIT_MIN
                    && !WHOLE.load(std::sync::atomic::Ordering::Relaxed);
                if !(wide && m <= 32 && tb0.placement.layout() == Layout::Interleaved) {
                    let r = self.each("float_matmul", |bf, s, mp| {
                        bf.matmul_as(
                            s,
                            mp.id(a)?,
                            ta,
                            mp.id(b)?,
                            tb,
                            route,
                            fidelity,
                            budget,
                            out,
                        )
                    })?;
                    return self.rep(r);
                }
                // The transposed table's rows are the product's columns: each card's rows as a
                // view, no weight moved.
                n = rows_b;
                let _ = cols_b;
                for c in 0..2 {
                    let whole = self.bufs[c].operand(b_ids[c])?;
                    if let Some(&(r0, w)) = deal(&[rows_b], c).first() {
                        let view = whole.rows_view(r0, w).map_err(TtError::from)?;
                        dealt[c] = Some((view, vec![(r0, w)]));
                    }
                }
            }
            Some(Placed::Pending(_)) => unreachable!("gathered above"),
            Some(Placed::RowParts(_)) => unreachable!("a row-parallel product above"),
            Some(Placed::Halves(_)) => unreachable!("summed above"),
            Some(Placed::Experts(x)) => return Err(experts_refused(&x, "a product")),
            Some(Placed::Local(l)) => return Err(local_refused(&l, "a product's B")),
            Some(Placed::Rows(_)) => {
                return Err(TtError::unsupported(format!(
                    "tensor parallelism: buffer {b} holds each card's rows of attention by head, \
                     not a product's `B`"
                )))
            }
            None => return Err(TtError::Device(format!("no device buffer {b}"))),
        }
        let k = if ta { ta0.rows } else { ta0.cols };
        let made = intern(format!("product {m}x{k}x{n}"));
        let (id, whole) = self.destination(m, n, out)?;
        let result = (|| -> Result<(), TtError> {
            for c in 0..2 {
                let a_c = self.bufs[c].operand(a_ids[c])?;
                let Some((bt, runs)) = &dealt[c] else {
                    continue;
                };
                let route = match (a_c.elem, bt.elem) {
                    (Elem::Packed(_), _) | (_, Elem::Packed(_)) => SrcRoute::Tf32FromFp32,
                    _ => route,
                };
                self.mesh
                    .card(c)
                    .matmul_dram_into_runs(
                        &a_c, ta, bt, tb, route, fidelity, budget, &whole[c], runs,
                    )
                    .map_err(TtError::from)?;
            }
            // Held split: gathered when an op reads it whole.
            let ids = self.rep_ids(id)?;
            let cols = [0, 1].map(|c| dealt[c].as_ref().map_or(Vec::new(), |d| d.1.clone()));
            self.placed
                .insert(id, Placed::Pending(Pending { ids, cols, made }));
            Ok(())
        })();
        if let Err(e) = result {
            self.free(id);
            return Err(e);
        }
        Ok((id, [m, n]))
    }
}
