//! Expert matrices dealt by expert, and the routed products that read them.
//!
//! A comment here that names the module docs means [`super`]'s.

use tt_device::Transport;
use tt_kernels::matmul::Fidelity;
use tt_kernels::session::Session;
use tt_kernels::tensor::{DramTensor, Elem, Layout};

use super::place::expert_extent;
use super::probes::{EXPERT_IDS_OFF, HALVES_SWAPPED};
use super::{intern, Experts, HalvesSum, Local, Pending, Placed, TpEngine};
use crate::error::TtError;
use crate::server::{BufferId, Engine};

impl<T: Transport> TpEngine<T>
where
    Session<T>: Send,
{
    /// [`Engine::place_experts`]: the matrix dealt as two halves of `held + 1`
    /// blocks, each card its own (its experts, then its zero block), by [`TpEngine::place_parts`]
    /// (`gate`/`up`, dimension 1) or [`TpEngine::place_rows`] (`down`, dimension 0).
    pub(super) fn place_by_expert(
        &mut self,
        id: BufferId,
        dim: usize,
        experts: usize,
    ) -> Result<(), TtError> {
        let _span = crate::startup::span(crate::startup::Stage::Deal);
        // Dealt already, alike (a model's experts dealt as they are stored, then by the model).
        if let Some(Placed::Experts(x)) = self.placed.get(&id) {
            if x.dim == dim && x.held * 2 == experts {
                return Ok(());
            }
        }
        self.gather(id)?;
        let [rows, cols] = match self.placed.get(&id) {
            Some(Placed::Rep(ids)) => {
                let t = self.bufs[0].operand(ids[0])?;
                if t.placement.layout() == Layout::ByColumn {
                    return Err(TtError::unsupported(
                        "tensor parallelism: an expert matrix already stored for the products \
                         (laid by column) cannot be dealt by expert: deal it before its stored \
                         format, each card's half then stored on its own",
                    ));
                }
                [t.rows, t.cols]
            }
            Some(_) => {
                return Err(TtError::Device(format!(
                    "tensor parallelism: buffer {id} is split already"
                )))
            }
            None => return Err(TtError::Device(format!("no device buffer {id}"))),
        };
        let extent = expert_extent([rows, cols], dim, experts)?;
        let half = extent / 2;
        match dim {
            0 => self.place_rows(id, &[(extent, half)], false)?,
            _ => self.place_parts(id, &[(extent, half)], false)?,
        }
        let ids = match self.placed.get(&id) {
            Some(Placed::RowParts(r)) => r.ids,
            Some(Placed::Parts(p)) => [p.cards[0][0].id, p.cards[1][0].id],
            _ => unreachable!("placed by halves above"),
        };
        self.placed.insert(
            id,
            Placed::Experts(Experts {
                dim,
                rows,
                cols,
                held: experts / 2,
                ids,
            }),
        );
        Ok(())
    }

    /// Each card's local expert ids for a routed product over experts dealt by expert:
    /// card 0 `fill(id, id >= held, held)`, card 1 `fill(id - held, id < held, held)` (an id
    /// the card does not hold names its zero block, `held`), on the card, made once for an ids
    /// buffer (its `gate`, `up` and `down` share them) and freed with it.
    pub(super) fn local_ids(
        &mut self,
        ids: BufferId,
        held: usize,
    ) -> Result<[BufferId; 2], TtError> {
        if let Some(l) = self.local_ids.get(&(ids, held)) {
            return Ok(*l);
        }
        use tt_kernels::sfpu::ops::kind_sfpu;
        let src = self.rep_ids_mapped(ids, "a routed product's ids")?;
        let int = |v: usize| f32::from_bits(v as i32 as u32);
        let off = usize::from(EXPERT_IDS_OFF.load(std::sync::atomic::Ordering::Relaxed));
        let mut out = [BufferId::MAX; 2];
        for c in 0..2 {
            let made = (|| -> Result<BufferId, TtError> {
                let s = self.mesh.card(c);
                let bf = &mut self.bufs[c];
                let test = match c {
                    0 => kind_sfpu::INT_GE_S,
                    _ => kind_sfpu::INT_LT_S,
                };
                let (oob, _) = bf.eltwise(s, test, int(held), src[c], None)?;
                let shifted = match c {
                    0 => Ok(src[c]),
                    _ => bf
                        .eltwise(s, kind_sfpu::INT_SUB_S, int(held - off), src[c], None)
                        .map(|r| r.0),
                };
                let local = shifted.as_ref().map_err(Clone::clone).and_then(|&x| {
                    bf.eltwise(s, kind_sfpu::INT_MASK_FILL, int(held), x, Some(oob))
                });
                if let Ok(x) = shifted {
                    if x != src[c] {
                        bf.free(s, x);
                    }
                }
                bf.free(s, oob);
                Ok(local?.0)
            })();
            match made {
                Ok(l) => out[c] = l,
                Err(e) => {
                    if c == 1 {
                        self.bufs[0].free(self.mesh.card(0), out[0]);
                    }
                    return Err(e);
                }
            }
        }
        self.local_ids.insert((ids, held), out);
        Ok(out)
    }

    /// A routed product whose `B` is dealt by expert: each card's product over its
    /// own experts (its local ids, [`TpEngine::local_ids`]). `gate`/`up` (`Columns`) give each
    /// card's own values ([`Local`]); `down` (`Rows`) gives each card's `K` half over its experts,
    /// held as the halves of their sum (card 0's first), as a row-parallel product's. Several rows
    /// at once (`A` of `t` rows, ids rows `row..row + t`): each card's product of the `t` rows is one
    /// op, and `down`'s `[t, N]` halves cross as one exchange (at most 16 rows,
    /// [`TpEngine::partials_as_halves`]), not one a row.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn routed_by_expert(
        &mut self,
        a: BufferId,
        x: Experts,
        ids: BufferId,
        row_k: [usize; 2],
        block: usize,
        mode: tt_kernels::tensor::Routed,
        fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        use tt_kernels::tensor::Routed;
        let dim = match mode {
            Routed::Columns => 1,
            Routed::Rows => 0,
        };
        let extent = if x.dim == 1 { x.cols } else { x.rows };
        if x.dim != dim || extent != 2 * (x.held + 1) * block * 32 {
            return Err(TtError::unsupported(format!(
                "tensor parallelism: a routed product ({mode:?}, blocks of {block} tiles) over \
                 experts dealt by expert along dimension {} ({} a card and a zero block, {extent} \
                 in all)",
                x.dim, x.held
            )));
        }
        let local = self.local_ids(ids, x.held)?;
        let a_ids = match self.placed.get(&a) {
            Some(Placed::Local(l)) => l.ids,
            _ => self.rep_ids_mapped(a, "a routed product's A")?,
        };
        let mut r = [(BufferId::MAX, [0usize; 2]); 2];
        for c in 0..2 {
            let s = self.mesh.card(c);
            match self.bufs[c].matmul_routed(
                s, a_ids[c], x.ids[c], local[c], row_k, block, mode, fidelity,
            ) {
                Ok(p) => r[c] = p,
                Err(e) => {
                    if c == 1 {
                        self.bufs[0].free(self.mesh.card(0), r[0].0);
                    }
                    return Err(e);
                }
            }
        }
        if r[0].1 != r[1].1 {
            for (c, (i, _)) in r.into_iter().enumerate() {
                self.bufs[c].free(self.mesh.card(c), i);
            }
            return Err(TtError::Device(format!(
                "tensor parallelism: the cards' routed products made {:?} and {:?}",
                r[0].1, r[1].1
            )));
        }
        let dims = r[0].1;
        match mode {
            Routed::Columns => {
                let made = intern(format!(
                    "routed product of {} experts, [{}, {}]",
                    row_k[1], dims[0], dims[1]
                ));
                let id = self.name(Placed::Local(Local {
                    ids: [r[0].0, r[1].0],
                    made,
                }));
                Ok((id, dims))
            }
            Routed::Rows => {
                let made = intern(format!(
                    "routed product {}x{}x{}'s dense partials by expert",
                    dims[0],
                    row_k[1] * block * 32,
                    dims[1]
                ));
                self.partials_as_halves([r[0].0, r[1].0], dims, made)
            }
        }
    }

    /// [`TpEngine::routed_by_expert`] of several matrices dealt alike (a layer's `gate` and
    /// `up`) as one joined op on each card (`Session::matmul_routed_many`): the card-local ids
    /// once, each product's result each card's own, as each alone would make it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn routed_by_expert_many(
        &mut self,
        a: BufferId,
        xs: &[Experts],
        ids: BufferId,
        row_k: [usize; 2],
        block: usize,
        mode: tt_kernels::tensor::Routed,
        fidelity: Fidelity,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        use tt_kernels::tensor::Routed;
        let dim = match mode {
            Routed::Columns => 1,
            Routed::Rows => 0,
        };
        let held = xs.first().map_or(0, |x| x.held);
        for x in xs {
            let extent = if x.dim == 1 { x.cols } else { x.rows };
            if x.dim != dim || x.held != held || extent != 2 * (x.held + 1) * block * 32 {
                return Err(TtError::unsupported(format!(
                    "tensor parallelism: routed products ({mode:?}, blocks of {block} tiles) as one \
                     op over experts dealt by expert along dimension {} ({} a card and a zero \
                     block, {extent} in all)",
                    x.dim, x.held
                )));
            }
        }
        let local = self.local_ids(ids, held)?;
        let a_ids = match self.placed.get(&a) {
            Some(Placed::Local(l)) => l.ids,
            _ => self.rep_ids_mapped(a, "a routed product's A")?,
        };
        let mut r: [Vec<(BufferId, [usize; 2])>; 2] = [Vec::new(), Vec::new()];
        for c in 0..2 {
            let s = self.mesh.card(c);
            let bs: Vec<BufferId> = xs.iter().map(|x| x.ids[c]).collect();
            match self.bufs[c]
                .matmul_routed_many(s, a_ids[c], &bs, local[c], row_k, block, mode, fidelity)
            {
                Ok(p) => r[c] = p,
                Err(e) => {
                    if c == 1 {
                        for &(i, _) in &r[0] {
                            self.bufs[0].free(self.mesh.card(0), i);
                        }
                    }
                    return Err(e);
                }
            }
        }
        let shapes = |v: &[(BufferId, [usize; 2])]| v.iter().map(|p| p.1).collect::<Vec<_>>();
        if shapes(&r[0]) != shapes(&r[1]) || r[0].len() != xs.len() {
            for (c, made) in r.iter().enumerate() {
                for &(i, _) in made {
                    self.bufs[c].free(self.mesh.card(c), i);
                }
            }
            return Err(TtError::Device(format!(
                "tensor parallelism: the cards' joined routed products made {:?} and {:?}",
                shapes(&r[0]),
                shapes(&r[1])
            )));
        }
        let [r0, r1] = r;
        let mut out = Vec::with_capacity(xs.len());
        let mut pairs = r0.into_iter().zip(r1);
        while let Some(((i0, dims), (i1, _))) = pairs.next() {
            let made = match mode {
                Routed::Columns => {
                    let made = intern(format!(
                        "routed product of {} experts, [{}, {}]",
                        row_k[1], dims[0], dims[1]
                    ));
                    let id = self.name(Placed::Local(Local {
                        ids: [i0, i1],
                        made,
                    }));
                    Ok((id, dims))
                }
                Routed::Rows => {
                    let made = intern(format!(
                        "routed product {}x{}x{}'s dense partials by expert",
                        dims[0],
                        row_k[1] * block * 32,
                        dims[1]
                    ));
                    self.partials_as_halves([i0, i1], dims, made)
                }
            };
            match made {
                Ok(m) => out.push(m),
                Err(e) => {
                    for (i, _) in out {
                        self.free(i);
                    }
                    for ((i0, _), (i1, _)) in pairs {
                        self.bufs[0].free(self.mesh.card(0), i0);
                        self.bufs[1].free(self.mesh.card(1), i1);
                    }
                    return Err(e);
                }
            }
        }
        Ok(out)
    }

    /// Each card's `[m, n]` F32 partial (`p`, freed here) held as the halves of their sum, card
    /// 0's first ([`Placed::Halves`]), as [`TpEngine::row_product`]'s dense form holds a
    /// row-parallel product's: each card's own in its block of a row-form tensor, sent dense,
    /// the other card's received and put back in its rows. At most 16 rows (a decode row's).
    fn partials_as_halves(
        &mut self,
        p: [BufferId; 2],
        [m, n]: [usize; 2],
        made: &'static str,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let free_p = |e: &mut Self| {
            for (c, i) in p.into_iter().enumerate() {
                e.bufs[c].free(e.mesh.card(c), i);
            }
        };
        let np = n.div_ceil(32) * 32;
        let Some(t) = tt_kernels::tensor::dense_slots(m, n) else {
            free_p(self);
            return Err(TtError::unsupported(format!(
                "tensor parallelism: {made} of {m} rows (at most 16: a decode row's)"
            )));
        };
        let at = match HALVES_SWAPPED.load(std::sync::atomic::Ordering::Relaxed) {
            true => [np, 0],
            false => [0, np],
        };
        let mut parts = Vec::new();
        for c in 0..2 {
            match self.mesh.card(c).empty(m, 2 * np, Elem::F32) {
                Ok(x) => parts.push(x),
                Err(e) => {
                    for x in parts {
                        let _ = self.mesh.card(0).free(x);
                    }
                    free_p(self);
                    return Err(e.into());
                }
            }
        }
        let dest = self.destination(1, 2 * 32 * t, Elem::F32);
        let result = (|| -> Result<(), TtError> {
            let (id, whole) = dest.as_ref().map_err(Clone::clone)?;
            let block = |w: &DramTensor, c: usize| w.cols_view(c * 32 * t, 32 * t);
            for c in 0..2 {
                let own = parts[c].run_view(c * np, m, n).map_err(TtError::from)?;
                let sent = block(&whole[c], c).map_err(TtError::from)?;
                let src = self.bufs[c].operand(p[c])?;
                let s = self.mesh.card(c);
                s.copy_into(&src, &own).map_err(TtError::from)?;
                s.rows_to_dense(&own, &sent).map_err(TtError::from)?;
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
        free_p(self);
        if let Err(e) = result {
            for (c, x) in parts.into_iter().enumerate() {
                let _ = self.mesh.card(c).free(x);
            }
            return Err(e);
        }
        let mut held = [BufferId::MAX; 2];
        for (c, x) in parts.into_iter().enumerate() {
            held[c] = self.bufs[c].insert(x).0;
        }
        let id = self.name(Placed::Halves(HalvesSum {
            ids: held,
            m,
            n,
            at,
            out: Elem::F32,
        }));
        if n % 32 != 0 {
            if let Err(e) = self.gather_for(id, "") {
                self.free(id);
                return Err(e);
            }
        }
        Ok((id, [m, n]))
    }
}
