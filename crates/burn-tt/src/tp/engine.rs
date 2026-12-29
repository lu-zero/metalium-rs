//! [`Engine`] for the two cards: each op sent to the split form that takes its operands, or run whole
//! on both cards.
//!
//! A comment here that names the module docs means [`super`]'s.

use tt_device::Transport;
use tt_kernels::index::Repeats;
use tt_kernels::matmul::Fidelity;
use tt_kernels::mesh::Begin;
use tt_kernels::session::{BatchedLayout, Session};
use tt_kernels::tensor::{Block, BlockMove, BlockOperand, Elem};

use super::layout::{check_units, deal_units};
use super::place::expert_extent;
use super::probes::{TraceMeter, PERTURB, REUSE_AT_ONCE};
use super::reserve::Owner;
use super::run::Map;
use super::{intern, Experts, Local, Pending, Placed, Rows, TpEngine, BOTH};
use crate::error::TtError;
use crate::server::{
    BlockArg, BufferId, DramBuffers, Engine, GenericTraceRun, GroupedFilter, InputPayload,
    OutputKind, OutputPayload, PowArg, SortedBuffers, TraceRun,
};
use crate::{ElementwiseMode, MatmulMode};

impl<T: Transport> Engine for TpEngine<T>
where
    Session<T>: Send,
{
    /// Both cards' exchange state when an op first fails ([`Mesh::diagnose`]).
    fn failure_context(&mut self) -> Option<String> {
        Some(self.mesh.diagnose())
    }

    fn usable(&mut self) -> Result<(), TtError> {
        for c in 0..2 {
            if let Some(why) = self.mesh.card(c).broken() {
                return Err(TtError::Device(format!("card {c}: {why}")));
            }
        }
        Ok(self.mesh.usable()?)
    }

    fn matmul_mode(&self) -> MatmulMode {
        MatmulMode::Fast
    }
    fn elementwise_mode(&self) -> ElementwiseMode {
        ElementwiseMode::Sfpu
    }
    fn supports_dram(&self) -> bool {
        true
    }
    fn cards(&self) -> usize {
        2
    }
    fn supports_batched_layout(&self) -> bool {
        true
    }
    fn math_mode(&self) -> tt_kernels::sfpu::approx::MathMode {
        self.mode
    }
    fn set_math_mode(&mut self, mode: tt_kernels::sfpu::approx::MathMode) -> Result<(), TtError> {
        self.mode = mode;
        for c in 0..2 {
            self.mesh.card(c).set_math_mode(mode);
        }
        Ok(())
    }
    fn matmul(&mut self, a: &[f32], b: &[f32], mkn: [usize; 3]) -> Result<Vec<f32>, TtError> {
        let (route, fidelity, budget) = (self.route, self.fidelity, self.budget);
        Ok(self
            .mesh
            .card(0)
            .matmul(a, b, mkn, route, fidelity, budget)?)
    }

    fn place_split(
        &mut self,
        id: BufferId,
        dim: usize,
        segments: &[(usize, usize)],
    ) -> Result<(), TtError> {
        let perturb = PERTURB.swap(false, std::sync::atomic::Ordering::Relaxed);
        match dim {
            // A row-parallel projection (`o`, `down`): dealt by its `K` rows (the Megatron
            // layout).
            0 => self.place_rows(id, segments, perturb),
            1 => {
                check_units(segments)?;
                self.place_parts(id, segments, perturb)
            }
            _ => Err(TtError::unsupported(format!(
                "tensor parallelism: a weight split along dimension {dim} (its rows, 0, or its \
                 columns, 1)"
            ))),
        }
    }

    fn place_experts(&mut self, id: BufferId, dim: usize, experts: usize) -> Result<(), TtError> {
        self.place_by_expert(id, dim, experts)
    }
    fn place_heads(&mut self, id: BufferId, unit: usize) -> Result<(), TtError> {
        let cols = match self.placed.get(&id) {
            Some(Placed::Rep(ids)) => self.bufs[0].operand(ids[0])?.cols,
            Some(_) => {
                return Err(TtError::Device(format!(
                    "tensor parallelism: buffer {id} is split already"
                )))
            }
            None => return Err(TtError::Device(format!("no device buffer {id}"))),
        };
        let segment = [(cols, unit)];
        check_units(&segment)?;
        // One head: nothing to share, the state stays on both cards whole.
        if (0..2).any(|c| deal_units(&segment, c).is_empty()) {
            return Ok(());
        }
        self.place_parts(id, &segment, false)
    }

    fn upload(&mut self, v: &[f32], rows: usize, cols: usize) -> Result<BufferId, TtError> {
        let r = self.each("upload", |b, s, _| {
            b.upload(s, v, rows, cols).map(|i| (i, [rows, cols]))
        })?;
        Ok(self.rep(r)?.0)
    }
    fn store_experts(
        &mut self,
        v: &[f32],
        [rows, cols]: [usize; 2],
        dim: usize,
        experts: usize,
        format: Option<tt_kernels::bfp::BfpFormat>,
    ) -> Result<BufferId, TtError> {
        let _span = crate::startup::span(crate::startup::Stage::Deal);
        let extent = expert_extent([rows, cols], dim, experts)?;
        let half = extent / 2;
        let mut ids = [BufferId::MAX; 2];
        for c in 0..2 {
            // Card `c`'s half: rows `c half..` (dimension 0) or columns `c half..` of each row,
            // packed where it lies; only an F32 column half is copied out first.
            let s = self.mesh.card(c);
            let made = match (dim, format) {
                (0, Some(f)) => {
                    self.bufs[c].upload_bfp(s, &v[c * half * cols..][..half * cols], half, cols, f)
                }
                (0, None) => {
                    self.bufs[c].upload(s, &v[c * half * cols..][..half * cols], half, cols)
                }
                (_, Some(f)) => self.bufs[c].upload_bfp_part(s, v, [cols, c * half], rows, half, f),
                (_, None) => {
                    let part: Vec<f32> = {
                        let _copy = crate::startup::span(crate::startup::Stage::HostCopy);
                        (0..rows)
                            .flat_map(|r| v[r * cols + c * half..][..half].iter().copied())
                            .collect()
                    };
                    self.bufs[c].upload(s, &part, rows, half)
                }
            };
            match made {
                Ok(id) => ids[c] = id,
                Err(e) => {
                    if c == 1 {
                        self.bufs[0].free(self.mesh.card(0), ids[0]);
                    }
                    return Err(e);
                }
            }
        }
        Ok(self.name(Placed::Experts(Experts {
            dim,
            rows,
            cols,
            held: experts / 2,
            ids,
        })))
    }
    fn upload_bfp(
        &mut self,
        v: &[f32],
        rows: usize,
        cols: usize,
        format: tt_kernels::bfp::BfpFormat,
    ) -> Result<BufferId, TtError> {
        let r = self.each("upload", |b, s, _| {
            b.upload_bfp(s, v, rows, cols, format)
                .map(|i| (i, [rows, cols]))
        })?;
        Ok(self.rep(r)?.0)
    }
    fn metadata(
        &mut self,
        bits: &[u32],
        dims: [usize; 2],
        elem: Elem,
    ) -> Result<BufferId, TtError> {
        let r = self.each("upload", |b, s, _| {
            b.metadata(s, bits, dims, elem).map(|i| (i, dims))
        })?;
        Ok(self.rep(r)?.0)
    }
    fn upload_bf16(&mut self, bits: &[u16], rows: usize, cols: usize) -> Result<BufferId, TtError> {
        let r = self.each("upload", |b, s, _| {
            b.upload_bf16(s, bits, rows, cols)
                .map(|i| (i, [rows, cols]))
        })?;
        Ok(self.rep(r)?.0)
    }
    fn upload_bits(
        &mut self,
        v: &[u32],
        rows: usize,
        cols: usize,
        elem: Elem,
    ) -> Result<BufferId, TtError> {
        let r = self.each("upload", |b, s, _| {
            b.upload_bits(s, v, rows, cols, elem)
                .map(|i| (i, [rows, cols]))
        })?;
        Ok(self.rep(r)?.0)
    }
    fn download(&mut self, id: BufferId) -> Result<Vec<f32>, TtError> {
        let ids = self.whole_ids(id)?;
        self.bufs[0].download(self.mesh.card(0), ids[0])
    }
    fn download_bits(&mut self, id: BufferId) -> Result<Vec<u32>, TtError> {
        let ids = self.whole_ids(id)?;
        self.bufs[0].download_bits(self.mesh.card(0), ids[0])
    }
    fn download_bf16(&mut self, id: BufferId) -> Result<Vec<u16>, TtError> {
        let ids = self.whole_ids(id)?;
        self.bufs[0].download_bf16(self.mesh.card(0), ids[0])
    }
    fn free(&mut self, id: BufferId) {
        let Some(p) = self.placed.remove(&id) else {
            return;
        };
        let card_ids: Vec<(usize, BufferId)> = match &p {
            Placed::Rep(ids)
            | Placed::Pending(Pending { ids, .. })
            | Placed::Rows(Rows { ids, .. }) => {
                vec![(0, ids[0]), (1, ids[1])]
            }
            // A card's parts share its one tensor.
            Placed::Parts(parts) => (0..2)
                .filter_map(|c| parts.cards[c].first().map(|part| (c, part.id)))
                .collect(),
            Placed::RowParts(r) => vec![(0, r.ids[0]), (1, r.ids[1])],
            Placed::Halves(h) => vec![(0, h.ids[0]), (1, h.ids[1])],
            Placed::Experts(x) => vec![(0, x.ids[0]), (1, x.ids[1])],
            Placed::Local(l) => vec![(0, l.ids[0]), (1, l.ids[1])],
        };
        for (c, i) in card_ids {
            self.bufs[c].free(self.mesh.card(c), i);
        }
        // The ids' local forms go with them.
        let keys: Vec<_> = self
            .local_ids
            .keys()
            .filter(|k| k.0 == id)
            .copied()
            .collect();
        for k in keys {
            if let Some(local) = self.local_ids.remove(&k) {
                for (c, i) in local.into_iter().enumerate() {
                    self.bufs[c].free(self.mesh.card(c), i);
                }
            }
        }
        if let Some(g) = self.gathers.remove(&id) {
            // Free for exchange `exchanges + 2` on (module docs); a kept trace's stays its own.
            let owner = match g.trace {
                Some(k) if self.traces.contains_key(&k) || self.capturing == Some(k) => {
                    Owner::Trace(k)
                }
                _ => Owner::Eager,
            };
            let ready = match REUSE_AT_ONCE.load(std::sync::atomic::Ordering::Relaxed) {
                true => self.exchanges,
                false => self.exchanges + 1,
            };
            self.reserves[g.reserve].give(g.t0, g.n, ready, owner);
        }
    }

    fn pool_bf16(
        &mut self,
        a: BufferId,
        windows: &[Vec<[usize; 2]>],
        divisors: &[usize],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("pool", |b, s, m| {
            b.pool_bf16(s, m.id(a)?, windows, divisors, dims)
        })
    }
    fn cast_float(&mut self, id: BufferId, bf16: bool) -> Result<(BufferId, [usize; 2]), TtError> {
        self.per_part("cast", id, |b, s, i| b.cast_float(s, i, bf16))
    }
    fn cast_block(&mut self, a: BlockArg, bf16: bool) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a.id)]) {
            return self.local_op("cast", |b, s, m| b.cast_block(s, m.blk(a)?, bf16));
        }
        if let Some(r) = self.split_cast(a, bf16)? {
            return Ok(r);
        }
        self.rep_op("cast", |b, s, m| b.cast_block(s, m.blk(a)?, bf16))
    }
    fn cast_bfp(
        &mut self,
        id: BufferId,
        format: Option<tt_kernels::bfp::BfpFormat>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.per_part("cast", id, |b, s, i| b.cast_bfp(s, i, format))
    }
    fn cast_bf16_storage(
        &mut self,
        id: BufferId,
        store: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.per_part("cast", id, |b, s, i| b.cast_bf16_storage(s, i, store))
    }
    fn cast_f16(&mut self, id: BufferId, to_f16: bool) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("cast", |b, s, m| b.cast_f16(s, m.id(id)?, to_f16))
    }

    fn matmul_dram(
        &mut self,
        a: BufferId,
        ta: bool,
        b: BufferId,
        tb: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.product(a, ta, b, tb, self.fidelity, Elem::F32)
    }
    fn matmul_dram_as(
        &mut self,
        a: BufferId,
        ta: bool,
        b: BufferId,
        tb: bool,
        out: Elem,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if out != Elem::BFP8 {
            return self.product(a, ta, b, tb, self.fidelity, out);
        }
        // A split weight's parts gather in F32 or BF16: stored once whole.
        let (c, _) = self.product(a, ta, b, tb, self.fidelity, Elem::F32)?;
        let stored = self.cast_bfp(c, Some(tt_kernels::bfp::BfpFormat::Bfp8));
        self.free(c);
        stored
    }
    fn matmul_dram_at(
        &mut self,
        a: BufferId,
        ta: bool,
        b: BufferId,
        tb: bool,
        fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.product(a, ta, b, tb, fidelity, Elem::F32)
    }
    fn matmul_dram_batched_at(
        &mut self,
        a: BufferId,
        b: BufferId,
        items: &[(Block, Block)],
        mkn: [usize; 3],
        fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Some(bp) = self.one_part(b) {
            return self.batched_heads(a, bp, items, mkn, fidelity, BatchedLayout::STACKED);
        }
        let (route, budget) = (self.route, self.budget);
        self.rep_op("float_matmul", |bf, s, m| {
            bf.matmul_batched(
                s,
                m.id(a)?,
                m.id(b)?,
                items,
                mkn,
                route,
                fidelity,
                budget,
                BatchedLayout::STACKED,
            )
        })
    }
    fn matmul_dram_batched(
        &mut self,
        a: BufferId,
        b: BufferId,
        items: &[(Block, Block)],
        mkn: [usize; 3],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let fidelity = self.fidelity;
        self.matmul_dram_batched_at(a, b, items, mkn, fidelity)
    }
    fn matmul_dram_batched_layout(
        &mut self,
        a: BufferId,
        b: BufferId,
        items: &[(Block, Block)],
        mkn: [usize; 3],
        layout: BatchedLayout,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (route, fidelity, budget) = (self.route, self.fidelity, self.budget);
        if let Some(bp) = self.one_part(b) {
            return self.batched_heads(a, bp, items, mkn, fidelity, layout);
        }
        self.rep_op("float_matmul", |bf, s, m| {
            bf.matmul_batched(
                s,
                m.id(a)?,
                m.id(b)?,
                items,
                mkn,
                route,
                fidelity,
                budget,
                layout,
            )
        })
    }
    fn matmul_routed(
        &mut self,
        a: BufferId,
        b: BufferId,
        ids: BufferId,
        row_k: [usize; 2],
        block: usize,
        mode: tt_kernels::tensor::Routed,
        fidelity: Option<Fidelity>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let f = fidelity.unwrap_or(self.fidelity);
        if let Some(Placed::Experts(x)) = self.placed.get(&b).cloned() {
            return self.routed_by_expert(a, x, ids, row_k, block, mode, f);
        }
        self.rep_op("matmul_routed", |bf, s, m| {
            bf.matmul_routed(s, m.id(a)?, m.id(b)?, m.id(ids)?, row_k, block, mode, f)
        })
    }
    fn matmul_routed_many(
        &mut self,
        a: BufferId,
        bs: &[BufferId],
        ids: BufferId,
        row_k: [usize; 2],
        block: usize,
        mode: tt_kernels::tensor::Routed,
        fidelity: Option<Fidelity>,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let f = fidelity.unwrap_or(self.fidelity);
        let experts: Vec<Experts> = bs
            .iter()
            .filter_map(|b| match self.placed.get(b) {
                Some(Placed::Experts(x)) => Some(x.clone()),
                _ => None,
            })
            .collect();
        if experts.len() == bs.len() {
            return self.routed_by_expert_many(a, &experts, ids, row_k, block, mode, f);
        }
        // Weights not dealt by expert: each product its own op, as one alone.
        let mut out = Vec::with_capacity(bs.len());
        for &b in bs {
            match self.matmul_routed(a, b, ids, row_k, block, mode, Some(f)) {
                Ok(r) => out.push(r),
                Err(e) => {
                    for (i, _) in out {
                        self.free(i);
                    }
                    return Err(e);
                }
            }
        }
        Ok(out)
    }
    fn route_pages(
        &mut self,
        ids: BufferId,
        experts: usize,
        zeros: crate::Zeros,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        if zeros != crate::Zeros::Halves || experts % 2 != 0 {
            return Err(TtError::unsupported(format!(
                "tensor parallelism: a route table over {experts} experts not dealt by expert \
                 (their halves layout)"
            )));
        }
        // Each card's table of its own experts: ids local to its half (`E` = `held` a pick on
        // the other card), unused pages naming its zero block.
        let held = experts / 2;
        let local = self.local_ids(ids, held)?;
        let mut r: [Vec<(BufferId, [usize; 2])>; 2] = [Vec::new(), Vec::new()];
        for c in 0..2 {
            let s = self.mesh.card(c);
            match self.bufs[c].route_pages(
                s,
                local[c],
                held,
                tt_kernels::route::Unused::ZeroBlock,
                None,
            ) {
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
        let made = intern(format!("the route table of each card's {held} experts"));
        let mut out = Vec::with_capacity(4);
        for (a, b) in r[0].iter().zip(&r[1]) {
            let id = self.name(Placed::Local(Local {
                ids: [a.0, b.0],
                made,
            }));
            out.push((id, a.1));
        }
        Ok(out)
    }
    fn sum_cards(&mut self, a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        let Some(Placed::Local(l)) = self.placed.get(&a).cloned() else {
            return Err(TtError::unsupported(
                "tensor parallelism: the cards' sum of a tensor that is not each card's own",
            ));
        };
        let t0 = self.bufs[0].operand(l.ids[0])?;
        let (m, n) = (t0.rows, t0.cols);
        if t0.elem != Elem::F32 {
            return Err(TtError::unsupported(format!(
                "tensor parallelism: the cards' sum of {:?} partials (F32 only)",
                t0.elem
            )));
        }
        // Each card's partial crosses as one run of its tiles: viewed as `[32, w]`
        // (`DramTensor::tiles_view`), copied into its block of a one-row destination the exchange
        // completes, then each card adds the two blocks, card 0's first
        // (`Session::halves_sum_as`: F32 on the SFPU, correctly rounded, so element by element
        // wherever a tile sits), the sum seen again as `[m, n]`. One exchange whatever `m`, its
        // descriptors the run's bytes'.
        let w = m.div_ceil(32) * n.div_ceil(32) * 32;
        let made = intern(format!("the cards' {m}x{n} partials"));
        let (id, whole) = self.destination(32, 2 * w, Elem::F32)?;
        let result = (|| -> Result<(BufferId, [usize; 2]), TtError> {
            for c in 0..2 {
                let src = self.bufs[c]
                    .operand(l.ids[c])?
                    .tiles_view(32, w)
                    .map_err(TtError::from)?;
                let into = whole[c].run_view(c * w, 32, w).map_err(TtError::from)?;
                self.mesh
                    .card(c)
                    .copy_into(&src, &into)
                    .map_err(TtError::from)?;
            }
            let ids = self.rep_ids(id)?;
            self.placed.insert(
                id,
                Placed::Pending(Pending {
                    ids,
                    cols: [vec![(0, w)], vec![(w, w)]],
                    made,
                }),
            );
            self.gather_for(id, "the cards' sum")?;
            let sums = self.each("the cards' sum", |bf, s, mp| {
                let t = bf.operand(mp.id(id)?)?;
                let sum = s
                    .halves_sum_as(&t, [0, w], w, Elem::F32)
                    .and_then(|sum| sum.into_tiles(m, n))
                    .map_err(TtError::from)?;
                Ok(bf.insert_any(sum))
            })?;
            self.rep(sums)
        })();
        // Its readers are issued; free again two exchanges on (module docs).
        self.free(id);
        result
    }
    fn matmul_grouped(
        &mut self,
        a: BufferId,
        b: BufferId,
        pid: BufferId,
        block: usize,
        mode: tt_kernels::tensor::Routed,
        fidelity: Option<Fidelity>,
        skip: Option<usize>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let f = fidelity.unwrap_or(self.fidelity);
        // Experts dealt by expert: each card's pages (and their ids, local to its
        // experts and its zero block) against its own half, a result local to each card; the
        // combine after the products sums the cards' halves.
        if let Some(Placed::Experts(x)) = self.placed.get(&b).cloned() {
            let dim = match mode {
                tt_kernels::tensor::Routed::Columns => 1,
                tt_kernels::tensor::Routed::Rows => 0,
            };
            let extent = if x.dim == 1 { x.cols } else { x.rows };
            if x.dim != dim || extent != 2 * (x.held + 1) * block * 32 {
                return Err(TtError::unsupported(format!(
                    "tensor parallelism: a grouped product ({mode:?}, blocks of {block} tiles) \
                     over experts dealt by expert along dimension {} ({} a card and a zero \
                     block, {extent} in all)",
                    x.dim, x.held
                )));
            }
            return self.local_op("matmul_grouped", |bf, s, m| {
                bf.matmul_grouped(s, m.id(a)?, x.ids[m.card], m.id(pid)?, block, mode, f, skip)
            });
        }
        if self.any_local(&[Some(a), Some(pid)]) {
            return self.local_op("matmul_grouped", |bf, s, m| {
                bf.matmul_grouped(s, m.id(a)?, m.id(b)?, m.id(pid)?, block, mode, f, skip)
            });
        }
        self.rep_op("matmul_grouped", |bf, s, m| {
            bf.matmul_grouped(s, m.id(a)?, m.id(b)?, m.id(pid)?, block, mode, f, skip)
        })
    }
    fn matmul_grouped_dense(
        &mut self,
        a: BufferId,
        b: BufferId,
        pid: BufferId,
        block: usize,
        mode: tt_kernels::tensor::Routed,
        fidelity: Option<Fidelity>,
        skip: Option<usize>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let f = fidelity.unwrap_or(self.fidelity);
        // Experts dealt by expert combine over the cards from tiles (`Engine::sum_cards`).
        if let Some(Placed::Experts(_)) = self.placed.get(&b) {
            return Err(TtError::unsupported(
                "tensor parallelism: a grouped product written as dense rows over experts dealt \
                 by expert (their combine sums the cards' tiles)"
                    .to_string(),
            ));
        }
        if self.any_local(&[Some(a), Some(pid)]) {
            return self.local_op("matmul_grouped_dense", |bf, s, m| {
                bf.matmul_grouped_dense(s, m.id(a)?, m.id(b)?, m.id(pid)?, block, mode, f, skip)
            });
        }
        self.rep_op("matmul_grouped_dense", |bf, s, m| {
            bf.matmul_grouped_dense(s, m.id(a)?, m.id(b)?, m.id(pid)?, block, mode, f, skip)
        })
    }
    fn moe_grouped_fused(
        &mut self,
        x: BufferId,
        page_rows: BufferId,
        wp: BufferId,
        gate: BufferId,
        up: BufferId,
        down: BufferId,
        pid: BufferId,
        block: usize,
        fidelity: Option<Fidelity>,
        h_bf16: bool,
        skip: Option<usize>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let f = fidelity.unwrap_or(self.fidelity);
        if matches!(self.placed.get(&gate), Some(Placed::Experts(_)))
            || matches!(self.placed.get(&up), Some(Placed::Experts(_)))
            || matches!(self.placed.get(&down), Some(Placed::Experts(_)))
        {
            return Err(TtError::unsupported(
                "tensor parallelism: fused grouped MoE over experts dealt by expert".to_string(),
            ));
        }
        if self.any_local(&[Some(x), Some(page_rows), Some(wp), Some(pid)]) {
            return self.local_op("moe_grouped_fused", |bf, s, m| {
                bf.moe_grouped_fused(
                    s,
                    m.id(x)?,
                    m.id(page_rows)?,
                    m.id(wp)?,
                    m.id(gate)?,
                    m.id(up)?,
                    m.id(down)?,
                    m.id(pid)?,
                    block,
                    f,
                    h_bf16,
                    skip,
                )
            });
        }
        self.rep_op("moe_grouped_fused", |bf, s, m| {
            bf.moe_grouped_fused(
                s,
                m.id(x)?,
                m.id(page_rows)?,
                m.id(wp)?,
                m.id(gate)?,
                m.id(up)?,
                m.id(down)?,
                m.id(pid)?,
                block,
                f,
                h_bf16,
                skip,
            )
        })
    }
    fn sum_norm_add(
        &mut self,
        ids: &[BufferId],
        eps: [f32; 2],
        then: Option<Elem>,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let local = self.any_local(&ids.iter().map(|&i| Some(i)).collect::<Vec<_>>());
        let r = self.each_with("sum_norm_add", None, local, |bf, s, m| {
            let ids: Vec<_> = ids.iter().map(|&i| m.id(i)).collect::<Result<_, _>>()?;
            bf.sum_norm_add(s, &ids, eps, then)
        })?;
        if r[0].len() != r[1].len() || r[0].iter().zip(&r[1]).any(|(a, b)| a.1 != b.1) {
            for (c, list) in r.into_iter().enumerate() {
                for (i, _) in list {
                    self.bufs[c].free(self.mesh.card(c), i);
                }
            }
            return Err(TtError::Device(
                "tensor parallelism: the cards made mismatched sum_norm_add outputs".into(),
            ));
        }
        let mut out = Vec::with_capacity(r[0].len());
        for (a, b) in r[0].iter().zip(&r[1]) {
            let id = if local {
                self.name(Placed::Local(Local {
                    ids: [a.0, b.0],
                    made: intern("sum_norm_add of each card's own".to_string()),
                }))
            } else {
                self.rep([*a, *b])?.0
            };
            out.push((id, a.1));
        }
        Ok(out)
    }
    fn hyper_write_norm(
        &mut self,
        x: BufferId,
        y: BufferId,
        w: BufferId,
        scale: BufferId,
        streams: usize,
        eps: f32,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let local = self.any_local(&[Some(x), Some(y), Some(w), Some(scale)]);
        let r = self.each_with("hyper_write_norm", None, local, |bf, s, m| {
            bf.hyper_write_norm(s, m.id(x)?, m.id(y)?, m.id(w)?, m.id(scale)?, streams, eps)
        })?;
        if r[0].len() != r[1].len() || r[0].iter().zip(&r[1]).any(|(a, b)| a.1 != b.1) {
            for (c, list) in r.into_iter().enumerate() {
                for (i, _) in list {
                    self.bufs[c].free(self.mesh.card(c), i);
                }
            }
            return Err(TtError::Device(
                "tensor parallelism: the cards made mismatched hyper_write_norm outputs".into(),
            ));
        }
        let mut out = Vec::with_capacity(r[0].len());
        for (a, b) in r[0].iter().zip(&r[1]) {
            let id = if local {
                self.name(Placed::Local(Local {
                    ids: [a.0, b.0],
                    made: intern("hyper_write_norm of each card's experts".to_string()),
                }))
            } else {
                self.rep([*a, *b])?.0
            };
            out.push((id, a.1));
        }
        Ok(out)
    }
    fn grouped_filter(
        &mut self,
        ids: &[BufferId],
        shape: GroupedFilter,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let local = self.any_local(&ids.iter().map(|&i| Some(i)).collect::<Vec<_>>());
        if local {
            return self.local_op("grouped_filter", |bf, s, m| {
                let ids: Vec<_> = ids.iter().map(|&i| m.id(i)).collect::<Result<_, _>>()?;
                bf.grouped_filter(s, &ids, shape)
            });
        }
        self.rep_op("grouped_filter", |bf, s, m| {
            let ids: Vec<_> = ids.iter().map(|&i| m.id(i)).collect::<Result<_, _>>()?;
            bf.grouped_filter(s, &ids, shape)
        })
    }
    fn hyper_read_mix(
        &mut self,
        m_low: BufferId,
        w_up: BufferId,
        xn: BufferId,
        streams: usize,
        fidelity: Option<Fidelity>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let f = fidelity.unwrap_or(self.fidelity);
        if self.any_local(&[Some(m_low), Some(w_up), Some(xn)]) {
            return self.local_op("hyper_read_mix", |bf, s, m| {
                bf.hyper_read_mix(s, m.id(m_low)?, m.id(w_up)?, m.id(xn)?, streams, f)
            });
        }
        self.rep_op("hyper_read_mix", |bf, s, m| {
            bf.hyper_read_mix(s, m.id(m_low)?, m.id(w_up)?, m.id(xn)?, streams, f)
        })
    }
    fn select_dense(
        &mut self,
        slots: BufferId,
        table: [usize; 2],
        indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(slots), Some(indices)]) {
            return self.local_op("select_dense", |bf, s, m| {
                bf.select_dense(s, m.id(slots)?, table, m.id(indices)?)
            });
        }
        self.rep_op("select_dense", |bf, s, m| {
            bf.select_dense(s, m.id(slots)?, table, m.id(indices)?)
        })
    }
    fn combine_dense(
        &mut self,
        slots: BufferId,
        table: [usize; 2],
        picks: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(slots), Some(picks)]) {
            return self.local_op("combine_dense", |bf, s, m| {
                bf.combine_dense(s, m.id(slots)?, table, m.id(picks)?)
            });
        }
        self.rep_op("combine_dense", |bf, s, m| {
            bf.combine_dense(s, m.id(slots)?, table, m.id(picks)?)
        })
    }

    fn eltwise(
        &mut self,
        kind: u32,
        scalar: f32,
        a: BufferId,
        b: Option<BufferId>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a), b]) {
            return self.local_op("eltwise", |bf, s, m| {
                bf.eltwise(s, kind, scalar, m.id(a)?, m.opt(b)?)
            });
        }
        if let (tt_kernels::kind::ADD, Some(b)) = (kind, b) {
            if let Some(r) = self.halves_add(a, b, false)? {
                return Ok(r);
            }
        }
        self.row_op("eltwise", |bf, s, m| {
            bf.eltwise(s, kind, scalar, m.id(a)?, m.opt(b)?)
        })
    }
    fn eltwise_op(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a), b, c]) {
            return self.local_op("eltwise", |bf, s, m| {
                bf.eltwise_op(s, op, m.id(a)?, m.opt(b)?, m.opt(c)?)
            });
        }
        if let (tt_kernels::kind::ADD, Some(b), None) = (op.kind, b, c) {
            if let Some(r) = self.halves_add(a, b, false)? {
                return Ok(r);
            }
        }
        if let Some(r) = self.split_whole(op, a, b, c, false)? {
            return Ok(r);
        }
        self.rows_sum_refused(op.kind, &[Some(a), b, c])?;
        self.row_op("eltwise", |bf, s, m| {
            bf.eltwise_op(s, op, m.id(a)?, m.opt(b)?, m.opt(c)?)
        })
    }
    fn eltwise_blocks(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BlockArg,
        b: Option<BlockArg>,
        c: Option<BlockArg>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a.id), b.map(|x| x.id), c.map(|x| x.id)]) {
            return self.local_op("eltwise", |bf, s, m| {
                bf.eltwise_blocks(s, op, m.blk(a)?, m.oblk(b)?, m.oblk(c)?)
            });
        }
        if let (tt_kernels::kind::ADD, Some(b), None) = (op.kind, b, c) {
            if let Some(r) = self.halves_add_blocks(a, b, false)? {
                return Ok(r);
            }
        }
        // F32 operands split alike stay split (the reference route's `silu * up`, `down`'s `K`
        // halves in the Megatron layout), as `eltwise_blocks_as`'s do.
        if let Some(r) = self.split_eltwise(op, a, b, c, false)? {
            return Ok(r);
        }
        self.rows_sum_refused(op.kind, &[Some(a.id), b.map(|x| x.id), c.map(|x| x.id)])?;
        let whole_rows = self.rows_whole(&[Some(a), b, c]);
        let run = |bf: &mut DramBuffers, s: &mut Session<T>, m: &Map<'_>| {
            bf.eltwise_blocks(s, op, m.blk(a)?, m.oblk(b)?, m.oblk(c)?)
        };
        match whole_rows {
            true => self.row_op("eltwise", run),
            false => self.rep_op("eltwise", run),
        }
    }
    fn eltwise_op_as(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a), b, c]) {
            return self.local_op("eltwise", |bf, s, m| {
                bf.eltwise_op_as(
                    s,
                    op,
                    m.id(a)?,
                    m.opt(b)?,
                    m.opt(c)?,
                    bf16.then_some(Elem::BF16),
                )
            });
        }
        if let (tt_kernels::kind::ADD, Some(b), None) = (op.kind, b, c) {
            if let Some(r) = self.halves_add(a, b, bf16)? {
                return Ok(r);
            }
        }
        if let Some(r) = self.split_whole(op, a, b, c, bf16)? {
            return Ok(r);
        }
        self.rows_sum_refused(op.kind, &[Some(a), b, c])?;
        self.row_op("eltwise", |bf, s, m| {
            bf.eltwise_op_as(
                s,
                op,
                m.id(a)?,
                m.opt(b)?,
                m.opt(c)?,
                bf16.then_some(Elem::BF16),
            )
        })
    }
    fn eltwise_blocks_as(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BlockArg,
        b: Option<BlockArg>,
        c: Option<BlockArg>,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a.id), b.map(|x| x.id), c.map(|x| x.id)]) {
            return self.local_op("eltwise", |bf, s, m| {
                bf.eltwise_blocks_as(
                    s,
                    op,
                    m.blk(a)?,
                    m.oblk(b)?,
                    m.oblk(c)?,
                    bf16.then_some(Elem::BF16),
                )
            });
        }
        if let (tt_kernels::kind::ADD, Some(b), None) = (op.kind, b, c) {
            if let Some(r) = self.halves_add_blocks(a, b, bf16)? {
                return Ok(r);
            }
        }
        if let Some(r) = self.split_eltwise(op, a, b, c, bf16)? {
            return Ok(r);
        }
        self.rows_sum_refused(op.kind, &[Some(a.id), b.map(|x| x.id), c.map(|x| x.id)])?;
        let whole_rows = self.rows_whole(&[Some(a), b, c]);
        let run = |bf: &mut DramBuffers, s: &mut Session<T>, m: &Map<'_>| {
            bf.eltwise_blocks_as(
                s,
                op,
                m.blk(a)?,
                m.oblk(b)?,
                m.oblk(c)?,
                bf16.then_some(Elem::BF16),
            )
        };
        match whole_rows {
            true => self.row_op("eltwise", run),
            false => self.rep_op("eltwise", run),
        }
    }
    fn rope_blocks(
        &mut self,
        x: BlockArg,
        cos: BlockArg,
        sin: BlockArg,
        head: usize,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Some(r) = self.split_rope(x, cos, sin, head, bf16)? {
            return Ok(r);
        }
        self.rep_op("rope", |bf, s, m| {
            bf.rope_blocks(s, m.blk(x)?, m.blk(cos)?, m.blk(sin)?, head, bf16)
        })
    }
    fn pow(&mut self, x: BufferId, y: PowArg) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("pow", |bf, s, m| bf.pow(s, m.id(x)?, m.pow(y)?))
    }
    fn sum_rows(&mut self, a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("sum", |bf, s, m| bf.sum_rows(s, m.id(a)?))
    }
    fn reduce(
        &mut self,
        a: BufferId,
        op: tt_kernels::sfpu::reduce::ReduceOp,
        axis: tt_kernels::sfpu::reduce::Axis,
        then: tt_kernels::tensor::ReduceThen,
        reorder: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let run = |bf: &mut DramBuffers, s: &mut Session<T>, m: &Map<'_>| {
            bf.reduce(s, m.id(a)?, op, axis, then, reorder)
        };
        // Along a row only: a reduction over rows would mix the cards' rows.
        match axis {
            tt_kernels::sfpu::reduce::Axis::Cols => self.row_op("reduce", run),
            tt_kernels::sfpu::reduce::Axis::Rows => self.rep_op("reduce", run),
        }
    }
    fn rms(&mut self, a: BufferId, eps: f32) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("rms", |bf, s, m| bf.rms(s, m.id(a)?, eps))
    }
    fn l2_clip(
        &mut self,
        a: BufferId,
        eps: f32,
        scale: f32,
        cap: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("l2_clip", |bf, s, m| {
            bf.l2_clip(s, m.id(a)?, eps, scale, cap)
        })
    }
    fn causal_conv(
        &mut self,
        x: BufferId,
        x_cols: Option<tt_kernels::causal_conv::Cols>,
        state: BufferId,
        taps: BufferId,
        dilation: usize,
        epilogue: tt_kernels::causal_conv::Epilogue,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("causal_conv", |bf, s, m| {
            bf.causal_conv(
                s,
                m.id(x)?,
                x_cols,
                m.id(state)?,
                m.id(taps)?,
                dilation,
                epilogue,
            )
        })
    }
    fn conv_carry(
        &mut self,
        x: BufferId,
        x_cols: Option<tt_kernels::causal_conv::Cols>,
        state: BufferId,
        index: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("conv_carry", |bf, s, m| {
            bf.conv_carry(s, m.id(x)?, x_cols, m.id(state)?, m.id(index)?)
        })
    }
    fn softmax_rows(
        &mut self,
        x: BufferId,
        mask: BufferId,
        scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if matches!(self.placed.get(&x), Some(Placed::Rows(_))) {
            return self.softmax_heads(x, mask, scale);
        }
        self.rep_op("softmax", |bf, s, m| {
            bf.softmax_rows(s, m.id(x)?, m.id(mask)?, scale)
        })
    }
    fn softmax_short(
        &mut self,
        x: BufferId,
        scale: Option<f32>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // Row by row, as the reductions over columns it is made of: each card its rows, or the
        // whole tensor on every card.
        self.row_op("softmax_short", |bf, s, m| {
            bf.softmax_short(s, m.id(x)?, scale)
        })
    }
    fn pick_normalize(
        &mut self,
        x: BufferId,
        ids: BufferId,
        eps: Option<f32>,
        scale: Option<f32>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // Replicated, as the pick it begins with.
        self.rep_op("pick_normalize", |bf, s, m| {
            bf.pick_normalize(s, m.id(x)?, m.id(ids)?, eps, scale)
        })
    }
    fn top_k_pick_normalize(
        &mut self,
        select: BufferId,
        source: BufferId,
        k: usize,
        eps: Option<f32>,
        scale: Option<f32>,
    ) -> Result<[(BufferId, [usize; 2]); 2], TtError> {
        // Replicated, as the top-k and the pick it joins.
        let [a, b] = self.each("top_k_pick_normalize", |bf, s, m| {
            bf.top_k_pick_normalize(s, m.id(select)?, m.id(source)?, k, eps, scale)
        })?;
        Ok([self.rep([a[0], b[0]])?, self.rep([a[1], b[1]])?])
    }
    fn sum_products(
        &mut self,
        w: BufferId,
        x: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // Replicated, as a router's matrix and its token are.
        self.rep_op("sum_products", |bf, s, m| {
            bf.sum_products(s, m.id(w)?, m.id(x)?)
        })
    }
    fn rms_norm(
        &mut self,
        a: BufferId,
        gamma: Option<BufferId>,
        eps: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("rms_norm", |bf, s, m| {
            bf.rms_norm(s, m.id(a)?, m.opt(gamma)?, eps)
        })
    }
    fn rms_norm_as(
        &mut self,
        a: BufferId,
        gamma: Option<BufferId>,
        eps: f32,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let out = if bf16 { Elem::BF16 } else { Elem::F32 };
        self.rep_op("rms_norm", |bf, s, m| {
            bf.rms_norm_as(s, m.id(a)?, m.opt(gamma)?, eps, out)
        })
    }
    fn rms_norm_grouped(
        &mut self,
        a: BufferId,
        gamma: Option<BufferId>,
        group: usize,
        eps: f32,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let out = if bf16 { Elem::BF16 } else { Elem::F32 };
        self.rep_op("rms_norm_grouped", |bf, s, m| {
            bf.rms_norm_grouped(s, m.id(a)?, m.opt(gamma)?, group, eps, out)
        })
    }
    fn rms_norm_blocks(
        &mut self,
        src: BufferId,
        rows: usize,
        width: usize,
        at: Vec<[usize; 2]>,
        gamma: Option<BufferId>,
        eps: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("rms_norm_blocks", |bf, s, m| {
            bf.rms_norm_blocks(s, m.id(src)?, rows, width, &at, m.opt(gamma)?, eps)
        })
    }
    fn argmax_row(&mut self, a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Some(r) = self.split_argmax(a)? {
            return Ok(r);
        }
        self.rep_op("argmax", |bf, s, m| bf.argmax_row(s, m.id(a)?))
    }
    fn top_k_ids(&mut self, a: BufferId, k: usize) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("top_k", |bf, s, m| bf.top_k_ids(s, m.id(a)?, k))
    }
    fn top_k_pairs(
        &mut self,
        a: BufferId,
        of_pairs: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("top_k", |bf, s, m| bf.top_k_pairs(s, m.id(a)?, of_pairs))
    }
    fn top_k_candidates(&mut self, a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("top_k", |bf, s, m| bf.top_k_candidates(s, m.id(a)?))
    }
    fn leave_out(
        &mut self,
        a: BufferId,
        limits: BufferId,
        k: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("leave_out", |bf, s, m| {
            bf.leave_out(s, m.id(a)?, m.id(limits)?, k)
        })
    }
    fn wide_top_k_ids(
        &mut self,
        a: BufferId,
        limits: BufferId,
        k: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("wide_top_k_ids", |bf, s, m| {
            bf.wide_top_k_ids(s, m.id(a)?, m.id(limits)?, k)
        })
    }
    fn scan(
        &mut self,
        a: BufferId,
        op: tt_kernels::sfpu::scan::ScanOp,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("scan", |bf, s, m| bf.scan(s, m.id(a)?, op))
    }
    fn slice_rows(
        &mut self,
        a: BufferId,
        first: usize,
        rows: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("slice", |bf, _, m| bf.slice_rows(m.id(a)?, first, rows))
    }
    fn delta_blocks(
        &mut self,
        operands: [BufferId; 8],
        in_place: bool,
        items: &[tt_kernels::delta_blocks::Item],
        out: [usize; 2],
        dims: [usize; 2],
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        // Replicated, as the delta rule's token op: each card its own copy of every head.
        if in_place && !matches!(self.placed.get(&operands[0]), Some(Placed::Rep(_))) {
            return Err(TtError::unsupported(
                "tensor parallelism: a delta rule's state written in place that is not replicated",
            ));
        }
        let (route, fidelity, budget) = (self.route, self.fidelity, self.budget);
        let [a, b] = self.each("delta_blocks", |bf, s, m| {
            let ops = [
                m.id(operands[0])?,
                m.id(operands[1])?,
                m.id(operands[2])?,
                m.id(operands[3])?,
                m.id(operands[4])?,
                m.id(operands[5])?,
                m.id(operands[6])?,
                m.id(operands[7])?,
            ];
            bf.delta_blocks(s, ops, in_place, items, out, dims, route, fidelity, budget)
        })?;
        let mut made = vec![self.rep([a[0], b[0]])?];
        if !in_place {
            made.push(self.rep([a[1], b[1]])?);
        }
        Ok(made)
    }
    fn delta_blocks_raw(
        &mut self,
        operands: [BufferId; 6],
        in_place: bool,
        dims: [usize; 4],
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        if in_place && !matches!(self.placed.get(&operands[0]), Some(Placed::Rep(_))) {
            return Err(TtError::unsupported(
                "tensor parallelism: a raw delta rule's state written in place that is not replicated",
            ));
        }
        let (route, fidelity, budget) = (self.route, self.fidelity, self.budget);
        let [a, b] = self.each("delta_blocks_raw", |bf, s, m| {
            let ops = [
                m.id(operands[0])?,
                m.id(operands[1])?,
                m.id(operands[2])?,
                m.id(operands[3])?,
                m.id(operands[4])?,
                m.id(operands[5])?,
            ];
            bf.delta_blocks_raw(s, ops, in_place, dims, route, fidelity, budget)
        })?;
        let mut made = vec![self.rep([a[0], b[0]])?];
        if !in_place {
            made.push(self.rep([a[1], b[1]])?);
        }
        Ok(made)
    }
    fn delta_rule(
        &mut self,
        operands: [BufferId; 6],
        in_place: bool,
        items: &[tt_kernels::delta_rule::Item],
        out: [usize; 2],
        dims: [usize; 2],
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        // Replicated, as the recurrent layers are: each card its own copy of every head. A state
        // written in place must be replicated too; one placed in parts is refused.
        if in_place && !matches!(self.placed.get(&operands[0]), Some(Placed::Rep(_))) {
            return Err(TtError::unsupported(
                "tensor parallelism: a delta rule's state written in place that is not replicated",
            ));
        }
        let (route, fidelity, budget) = (self.route, self.fidelity, self.budget);
        let [a, b] = self.each("delta_rule", |bf, s, m| {
            let ops = [
                m.id(operands[0])?,
                m.id(operands[1])?,
                m.id(operands[2])?,
                m.id(operands[3])?,
                m.id(operands[4])?,
                m.id(operands[5])?,
            ];
            bf.delta_rule(s, ops, in_place, items, out, dims, route, fidelity, budget)
        })?;
        let mut made = vec![self.rep([a[0], b[0]])?];
        if !in_place {
            made.push(self.rep([a[1], b[1]])?);
        }
        Ok(made)
    }
    fn attention_rows(
        &mut self,
        buffers: [BufferId; 4],
        items: &[tt_kernels::attention::Item],
        place: tt_kernels::attention::Placement,
        dims: [usize; 4],
        scale: f32,
        sinks: Option<[BufferId; 2]>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (route, fidelity, budget) = (self.route, self.fidelity, self.budget);
        if let (Some(kp), Some(vp)) = (self.one_part(buffers[1]), self.one_part(buffers[2])) {
            return self.attention_heads(
                buffers,
                kp,
                vp,
                items,
                place,
                dims,
                scale,
                sinks.is_some(),
            );
        }
        self.rep_op("attention", |bf, s, m| {
            let b = [
                m.id(buffers[0])?,
                m.id(buffers[1])?,
                m.id(buffers[2])?,
                m.id(buffers[3])?,
            ];
            let k = match sinks {
                Some([x, y]) => Some([m.id(x)?, m.id(y)?]),
                None => None,
            };
            bf.attention_rows(s, b, items, place, dims, scale, route, fidelity, budget, k)
        })
    }
    fn attention_chosen(
        &mut self,
        buffers: [BufferId; 5],
        shape: tt_kernels::chosen_attention::Shape,
        t: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // Replicated, as the online attention is.
        let (fidelity, budget) = (self.fidelity, self.budget);
        self.rep_op("chosen attention", |bf, s, m| {
            let mut b = buffers;
            for x in &mut b {
                *x = m.id(*x)?;
            }
            bf.attention_chosen(s, b, shape, t, fidelity, budget)
        })
    }
    fn write_blocks(
        &mut self,
        buffers: [BufferId; 3],
        heads: &[[usize; 2]],
        d: usize,
        into: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let mut write = |bf: &mut DramBuffers, s: &mut Session<T>, m: &Map<'_>| {
            let mut b = buffers;
            for x in &mut b {
                *x = m.id(*x)?;
            }
            bf.write_blocks(s, b, heads, d, into)
        };
        if into {
            let [(_, dims), _] = self.each("a cache's write", &mut write)?;
            return Ok((buffers[0], dims));
        }
        self.rep_op("a cache's write", write)
    }
    fn take_blocks(
        &mut self,
        cache: BufferId,
        ids: BufferId,
        d: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("a cache's blocks", |bf, s, m| {
            bf.take_blocks(s, m.id(cache)?, m.id(ids)?, d)
        })
    }
    fn attention_bounded(
        &mut self,
        q: BufferId,
        segments: &[crate::server::BoundedSegment],
        chains: &[tt_kernels::attention_bounded::Chain],
        dims: [usize; 3],
        out: [usize; 2],
        scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // Replicated, as the attention it is (each card holds the whole cache).
        let (fidelity, budget) = (self.fidelity, self.budget);
        self.rep_op("bounded attention", |bf, s, m| {
            let q = m.id(q)?;
            let segments = segments
                .iter()
                .map(|&(k, v, bias)| {
                    let bias = bias
                        .map(|(b, by)| Ok::<_, TtError>((m.id(b)?, by)))
                        .transpose()?;
                    Ok((m.id(k)?, m.id(v)?, bias))
                })
                .collect::<Result<Vec<_>, TtError>>()?;
            bf.attention_bounded(s, q, &segments, chains, dims, out, scale, fidelity, budget)
        })
    }
    fn attention_online(
        &mut self,
        buffers: [BufferId; 4],
        chains: &[tt_kernels::attention::OnlineChain],
        dims: [usize; 3],
        rows: usize,
        scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // Replicated, as the attention it is (each card holds the whole cache).
        let (fidelity, budget) = (self.fidelity, self.budget);
        self.rep_op("online attention", |bf, s, m| {
            let mut b = [buffers[0]; 4];
            for (x, &id) in b.iter_mut().zip(&buffers) {
                *x = m.id(id)?;
            }
            bf.attention_online(s, b, chains, dims, rows, scale, fidelity, budget)
        })
    }
    fn attention_partials(
        &mut self,
        buffers: [BufferId; 5],
        items: &[tt_kernels::attention::BlockItem],
        index: Option<(BufferId, usize)>,
        dims: [usize; 4],
        layout: [usize; 2],
        rows: usize,
        scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // Replicated, as the attention it is part of (each card holds the whole cache).
        let (fidelity, budget) = (self.fidelity, self.budget);
        self.rep_op("attention partials", |bf, s, m| {
            let mut b = [buffers[0]; 5];
            for (x, &id) in b.iter_mut().zip(&buffers) {
                *x = m.id(id)?;
            }
            let ix = match index {
                Some((id, bound)) => Some((m.id(id)?, bound)),
                None => None,
            };
            bf.attention_partials(s, b, items, ix, dims, layout, rows, scale, fidelity, budget)
        })
    }
    fn copy_blocks(
        &mut self,
        a: BufferId,
        moves: &[BlockMove],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a)]) {
            return self.local_op("copy", |bf, s, m| bf.copy_blocks(s, m.id(a)?, moves, dims));
        }
        if let Some(r) = self.split_copy(a, moves, dims)? {
            return Ok(r);
        }
        self.rep_op("copy", |bf, s, m| bf.copy_blocks(s, m.id(a)?, moves, dims))
    }
    fn repack(
        &mut self,
        a: BufferId,
        sources: &[[usize; 2]],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a)]) {
            return self.local_op("repack", |bf, s, m| bf.repack(s, m.id(a)?, sources, dims));
        }
        self.rep_op("repack", |bf, s, m| bf.repack(s, m.id(a)?, sources, dims))
    }
    fn zeros_dram(
        &mut self,
        dims: [usize; 2],
        elem: Elem,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("zeros", |bf, s, _| bf.zeros(s, dims, elem, bf16))
    }
    fn gather_indexed(
        &mut self,
        input: BufferId,
        indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("gather", |bf, s, m| {
            bf.gather_indexed(s, m.id(input)?, m.id(indices)?)
        })
    }
    fn select_rows(
        &mut self,
        table: BufferId,
        indices: BufferId,
        block: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // Indices local to each card (grouped pages, each card's own experts' tokens): each
        // card's rows of the table, a result local to each card.
        if self.any_local(&[Some(table), Some(indices)]) {
            return self.local_op("select", |bf, s, m| {
                bf.select_rows(s, m.id(table)?, m.id(indices)?, block)
            });
        }
        self.rep_op("select", |bf, s, m| {
            bf.select_rows(s, m.id(table)?, m.id(indices)?, block)
        })
    }
    fn select_taps(
        &mut self,
        table: BufferId,
        indices: BufferId,
        zero_row: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("select", |bf, s, m| {
            bf.select_taps(s, m.id(table)?, m.id(indices)?, zero_row)
        })
    }
    fn repack_many(
        &mut self,
        inputs: &[BufferId],
        sources: &[(usize, [usize; 2])],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&inputs.iter().copied().map(Some).collect::<Vec<_>>()) {
            return self.local_op("repack", |bf, s, m| {
                bf.repack_many(s, &m.ids(inputs)?, sources, dims)
            });
        }
        self.rep_op("repack", |bf, s, m| {
            bf.repack_many(s, &m.ids(inputs)?, sources, dims)
        })
    }
    fn fold_row(
        &mut self,
        a: BufferId,
        dims: [usize; 2],
        fill: u32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a)]) {
            return self.local_op("fold_row", |bf, s, m| bf.fold_row(s, m.id(a)?, dims, fill));
        }
        self.rep_op("fold_row", |bf, s, m| bf.fold_row(s, m.id(a)?, dims, fill))
    }
    fn spread_cols(&mut self, a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a)]) {
            return self.local_op("spread_cols", |bf, s, m| bf.spread_cols(s, m.id(a)?));
        }
        self.rep_op("spread_cols", |bf, s, m| bf.spread_cols(s, m.id(a)?))
    }
    fn eltwise_spread(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
        spread: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let run = move |bf: &mut DramBuffers, s: &mut Session<T>, m: &Map<'_>| {
            bf.eltwise_spread(s, op, m.id(a)?, m.opt(b)?, m.opt(c)?, spread)
        };
        match self.any_local(&[Some(a), b, c]) {
            true => self.local_op("eltwise", run),
            false => self.rep_op("eltwise", run),
        }
    }
    fn split_row(
        &mut self,
        a: BufferId,
        split: tt_kernels::tensor::RowSplit,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a)]) {
            return self.local_op("split_row", |bf, s, m| bf.split_row(s, m.id(a)?, split));
        }
        self.rep_op("split_row", |bf, s, m| bf.split_row(s, m.id(a)?, split))
    }
    fn read_view(
        &mut self,
        a: BufferId,
        first_col: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a)]) {
            return self.local_op("read_view", |bf, _, m| {
                bf.read_view(m.id(a)?, first_col, rows, cols)
            });
        }
        self.rep_op("read_view", |bf, _, m| {
            bf.read_view(m.id(a)?, first_col, rows, cols)
        })
    }
    fn gather_rows(
        &mut self,
        sources: &[BufferId],
        rows: &[(usize, usize)],
        cols: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("gather", |bf, s, m| {
            bf.gather_rows(s, &m.ids(sources)?, rows, cols)
        })
    }
    fn rows_add(
        &mut self,
        t: BufferId,
        indices: &[usize],
        value: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("rows_add", |bf, s, m| {
            bf.rows_add(s, m.id(t)?, indices, m.id(value)?)
        })
    }
    fn select_add_rows(
        &mut self,
        t: BufferId,
        indices: BufferId,
        value: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("select_add", |bf, s, m| {
            bf.select_add_rows(s, m.id(t)?, m.id(indices)?, m.id(value)?)
        })
    }
    fn pick_columns(
        &mut self,
        input: BufferId,
        indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("pick", |bf, s, m| {
            bf.pick_columns(s, m.id(input)?, m.id(indices)?)
        })
    }
    fn assign_rows(
        &mut self,
        t: BufferId,
        value: BufferId,
        rows: &[(usize, usize)],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("assign", |bf, s, m| {
            bf.assign_rows(s, m.id(t)?, m.id(value)?, rows)
        })
    }
    fn scatter_rows(
        &mut self,
        table: BufferId,
        indices: BufferId,
        values: BufferId,
        column: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Some(parts) = self.one_part(table) {
            let whole = match self.placed.get(&values) {
                Some(Placed::Rep(ids)) | Some(Placed::Pending(Pending { ids, .. })) => {
                    let t = self.bufs[0].operand(ids[0])?;
                    [t.rows, t.cols]
                }
                _ => {
                    let ids = self.rep_ids_mapped(values, "scatter")?;
                    let t = self.bufs[0].operand(ids[0])?;
                    [t.rows, t.cols]
                }
            };
            let block = BlockArg {
                id: values,
                at: [0, 0],
                dims: whole,
            };
            let made = self.write_heads(table, parts, indices, block, column, None)?;
            return Ok(made.expect("a copy"));
        }
        self.rep_op("scatter", |bf, s, m| {
            bf.scatter_rows(s, m.id(table)?, m.id(indices)?, m.id(values)?, column)
        })
    }
    fn capture_failed(&mut self) -> bool {
        (0..2).any(|c| self.mesh.card(c).capture_failed())
    }
    fn scatter_rows_into(
        &mut self,
        table: BufferId,
        indices: BufferId,
        values: BlockArg,
        column: bool,
        repeats: Repeats,
    ) -> Result<(), TtError> {
        if let Some(parts) = self.one_part(table) {
            self.write_heads(table, parts, indices, values, column, Some(repeats))?;
            return Ok(());
        }
        self.each("scatter", |bf, s, m| {
            let values = m.blk(values)?;
            bf.scatter_rows_into(s, m.id(table)?, m.id(indices)?, values, column, repeats)
        })?;
        Ok(())
    }
    fn scatter_row_segments_into(
        &mut self,
        table: BufferId,
        indices: BufferId,
        values: BlockArg,
    ) -> Result<(), TtError> {
        // A state placed by heads: each card its part's segments (whole ones), from values held
        // whole on both cards.
        if let Some(parts) = self.one_part(table) {
            let what = "a segment write of a state placed by heads";
            let [g, width] = values.dims;
            let idx = self.rep_ids_mapped(indices, what)?;
            let ids = self.rep_ids_mapped(values.id, what)?;
            for (c, p) in parts.iter().enumerate() {
                if width == 0
                    || p.col0 % width != 0
                    || p.cols % width != 0
                    || p.col0 + p.cols > g * width
                {
                    return Err(TtError::unsupported(format!(
                        "tensor parallelism: a part of columns {}..{} is not whole segments of {width}",
                        p.col0,
                        p.col0 + p.cols
                    )));
                }
                if p.cols == 0 {
                    continue;
                }
                let tv = self.bufs[c].operand(ids[c])?;
                let ti = self.bufs[c].get(idx[c])?.clone();
                let part = self.bufs[c].operand(p.id)?;
                let block = BlockOperand {
                    tensor: &tv,
                    at: [values.at[0] + p.col0 / width, values.at[1]],
                    dims: [p.cols / width, width],
                };
                self.mesh
                    .card(c)
                    .scatter_row_segments_into(&part, &ti, block)
                    .map_err(TtError::from)?;
            }
            return Ok(());
        }
        self.each("scatter", |bf, s, m| {
            bf.scatter_row_segments_into(s, m.id(table)?, m.id(indices)?, m.blk(values)?)
        })?;
        Ok(())
    }
    fn write_row_runs(
        &mut self,
        table: BufferId,
        src: BufferId,
        runs: &[(usize, usize, usize)],
    ) -> Result<(), TtError> {
        // A replicated state only (a short convolution's): each card writes its own copy. One
        // placed in parts is refused before anything runs, and its caller composes.
        if !matches!(self.placed.get(&table), Some(Placed::Rep(_))) {
            return Err(TtError::unsupported(
                "tensor parallelism: row runs written into a state that is not replicated",
            ));
        }
        self.each("row runs", |bf, s, m| {
            bf.write_row_runs(s, m.id(table)?, m.id(src)?, runs)
        })?;
        Ok(())
    }
    fn copy_into(&mut self, src: BufferId, dst: BufferId) -> Result<(), TtError> {
        // A state placed by heads written back over one placed alike: each card its part.
        if let (Some(sp), Some(dp)) = (self.one_part(src), self.one_part(dst)) {
            if (0..2).any(|c| (sp[c].col0, sp[c].cols) != (dp[c].col0, dp[c].cols)) {
                return Err(TtError::unsupported(
                    "tensor parallelism: a copy between tensors placed by heads differently",
                ));
            }
            for c in 0..2 {
                self.bufs[c].copy_into(self.mesh.card(c), sp[c].id, dp[c].id)?;
            }
            return Ok(());
        }
        self.each("copy", |bf, s, m| bf.copy_into(s, m.id(src)?, m.id(dst)?))?;
        Ok(())
    }
    fn sort_planes(
        &mut self,
        a: BufferId,
        spec: tt_kernels::sfpu::sort::Spec,
    ) -> Result<SortedBuffers, TtError> {
        let [r0, r1] = self.each("sort", |bf, s, m| bf.sort_planes(s, m.id(a)?, spec))?;
        let keys = self.rep([r0.keys, r1.keys])?;
        let indices = match (r0.indices, r1.indices) {
            (Some(x), Some(y)) => Some(self.rep([x, y])?),
            _ => None,
        };
        Ok(SortedBuffers { keys, indices })
    }
    fn random_dram(
        &mut self,
        dims: [usize; 2],
        draw: crate::random::Draw,
        base: u64,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("random", |bf, s, _| bf.random(s, dims, draw, base))
    }

    fn device_traffic(&mut self) -> Option<tt_device::Traffic> {
        Some(self.mesh.card(0).device().traffic())
    }
    fn set_op_label(&mut self, label: &'static str) {
        for c in 0..2 {
            self.mesh.card(c).set_op_label(label);
        }
    }
    fn set_op_section(&mut self, section: &'static str) {
        for c in 0..2 {
            self.mesh.card(c).set_op_section(section);
        }
    }
    fn gddr_free_bytes(&mut self) -> Result<(u64, u64), TtError> {
        self.mesh.card(0).sync().map_err(TtError::from)?;
        self.mesh
            .card(0)
            .dram_free_bytes_by_channel()
            .ok_or_else(|| TtError::Device("no GDDR attached".into()))
    }
    fn set_capture_reuse(&mut self, on: bool) -> Result<bool, TtError> {
        let was = self.mesh.card(0).capture_reuse();
        for c in 0..2 {
            self.mesh.card(c).set_capture_reuse(on);
        }
        Ok(was)
    }

    fn set_count_trace_bytes(&mut self, on: bool) -> Result<(), TtError> {
        for c in 0..2 {
            self.mesh.card(c).set_count_trace_bytes(on);
        }
        Ok(())
    }
    /// Each card plans its own captures (`tt_kernels::mesh::Begin::Planning`): a plan per card, the
    /// tensors the exchanges move kept in GDDR.
    fn set_residency(&mut self, bytes: u64) -> Result<(), TtError> {
        for c in 0..2 {
            self.mesh.card(c).set_residency(bytes);
        }
        Ok(())
    }
    fn set_l1_region(&mut self, bytes: u64) -> Result<(), TtError> {
        for c in 0..2 {
            self.mesh.card(c).set_l1_region(bytes);
        }
        Ok(())
    }
    fn clear_unprotected_programs(&mut self) -> Result<(), TtError> {
        for c in 0..2 {
            self.mesh.card(c).clear_unprotected_programs()?;
        }
        Ok(())
    }
    fn clear_scattered_programs(&mut self) -> Result<bool, TtError> {
        let mut any = false;
        for c in 0..2 {
            any |= self.mesh.card(c).clear_scattered_programs()?;
        }
        Ok(any)
    }
    fn set_scratch_sharing(&mut self, on: bool) {
        for c in 0..2 {
            self.mesh.card(c).set_scratch_sharing(on);
        }
    }
    fn keep_past_capture(&mut self, on: bool) {
        for c in 0..2 {
            self.mesh.card(c).keep_past_capture(on);
        }
    }
    fn set_spread_capture(&mut self, on: bool) -> Result<(), TtError> {
        for c in 0..2 {
            self.mesh.card(c).set_spread_capture(on);
        }
        Ok(())
    }
    fn probe_captures(&mut self) -> Result<u64, TtError> {
        Ok(self.mesh.card(0).probe_captures())
    }
    fn probe_nc_waits(&mut self) -> Result<Vec<[u32; 8]>, TtError> {
        Ok(self.mesh.card(0).probe_nc_waits()?)
    }
    fn probe_restored_bytes(&mut self) -> Result<(u64, u64), TtError> {
        let s = self.mesh.card(0);
        Ok((s.restored_bytes(), s.mover_restored_bytes()))
    }
    fn host_stage_times(&mut self) -> Result<Vec<(String, f64, u64, u64)>, TtError> {
        Ok(self
            .mesh
            .card(0)
            .host_times()
            .stages
            .iter()
            .map(|(stage, t)| {
                (
                    format!("{stage:?}"),
                    t.time.as_secs_f64() * 1e3,
                    t.count,
                    t.traffic.write_calls,
                )
            })
            .collect())
    }
    fn trace_footprint(
        &mut self,
        trace: u64,
    ) -> Result<Vec<Option<tt_kernels::trace::UnitFootprint>>, TtError> {
        let t = self
            .traces
            .get(&trace)
            .ok_or_else(|| TtError::Device(format!("no trace {trace}")))?;
        let id = t.traces()[0];
        self.mesh.card(0).trace_footprint(id).map_err(TtError::from)
    }

    fn begin_trace(&mut self) -> Result<(), TtError> {
        self.begin_mesh_trace(Begin::Plain).map(|_| ())
    }
    fn begin_trace_planning(&mut self) -> Result<(), TtError> {
        self.begin_mesh_trace(Begin::Planning).map(|_| ())
    }
    fn begin_trace_planned(&mut self, key: u64) -> Result<bool, TtError> {
        if !self.mesh.has_pending_plan(&BOTH) {
            return Ok(false);
        }
        self.begin_mesh_trace(Begin::Planned(key))
    }
    fn keep_plan_as(&mut self, key: u64, name: &str) -> Result<(), TtError> {
        self.mesh.keep_plan_as(&BOTH, key, name);
        Ok(())
    }
    fn begin_trace_cached(&mut self, key: u64) -> Result<bool, TtError> {
        if !self.mesh.has_plan(&BOTH, key) {
            return Ok(false);
        }
        self.begin_mesh_trace(Begin::Cached(key))
    }
    fn has_pending_plan(&mut self) -> Result<bool, TtError> {
        Ok(self.mesh.has_pending_plan(&BOTH))
    }
    fn end_trace(&mut self) -> Result<u64, TtError> {
        let k = self
            .capturing
            .ok_or_else(|| TtError::Device("tensor parallelism: no capture is open".into()))?;
        // A row-parallel sum still held is made inside the capture: a replay
        // rewrites its partials, so only a sum the trace makes is this replay's.
        let mut held: Vec<BufferId> = self
            .placed
            .iter()
            .filter(|(_, p)| matches!(p, Placed::Halves(_)))
            .map(|(&id, _)| id)
            .collect();
        held.sort_unstable();
        for id in held {
            self.gather_for(id, "")?;
        }
        // A result left split stays split (a decode step's logits, which its greedy pick reads
        // split): each replay rewrites each card's columns of it, so it is split again after
        // each (`run_generic_trace`) and gathered only when an op reads it whole.
        // Another trace's split result this capture did not read is that trace's, not this one's.
        let left = std::mem::take(&mut self.left_split);
        let split: Vec<(BufferId, Pending)> = self
            .placed
            .iter()
            .filter_map(|(&id, p)| match p {
                Placed::Pending(p) if !left.iter().any(|(l, _)| *l == id) => Some((id, p.clone())),
                _ => None,
            })
            .collect();
        // Those it read, it joined: whole after each of its replays.
        let joins: Vec<(BufferId, [BufferId; 2])> = left
            .iter()
            .filter(
                |(id, p)| matches!(self.placed.get(id), Some(Placed::Rep(ids)) if *ids == p.ids),
            )
            .map(|(id, p)| (*id, p.ids))
            .collect();
        let t = self.mesh.end_trace();
        self.capturing = None;
        let t = t?;
        self.traces.insert(k, t);
        self.split_outputs.insert(k, split);
        self.joins.insert(k, joins);
        Ok(k)
    }
    fn run_trace(
        &mut self,
        trace: u64,
        input: BufferId,
        values: &[f32],
        output: BufferId,
    ) -> Result<TraceRun, TtError> {
        let run = self.run_generic_trace(
            trace,
            &[(input, InputPayload::F32(values.to_vec()))],
            &[(output, OutputKind::F32)],
        )?;
        let output = match run.outputs.into_iter().next() {
            Some(OutputPayload::F32(v)) => v,
            _ => {
                return Err(TtError::Device(
                    "tensor parallelism: no trace output".into(),
                ))
            }
        };
        Ok(TraceRun {
            output,
            write: run.write,
            replay: run.replay,
            read: run.read,
        })
    }
    fn run_generic_trace(
        &mut self,
        trace: u64,
        inputs: &[(BufferId, InputPayload)],
        outputs: &[(BufferId, OutputKind)],
    ) -> Result<GenericTraceRun, TtError> {
        use std::time::Instant;
        if !self.traces.contains_key(&trace) {
            return Err(TtError::Device(format!("no trace {trace}")));
        }
        // A replay starts and ends with both cards idle (module docs).
        self.idle()?;
        let t0 = Instant::now();
        for c in 0..2 {
            let mapped: Vec<(BufferId, InputPayload)> = inputs
                .iter()
                .map(|(i, p)| Ok((self.rep_ids(*i)?[c], p.clone())))
                .collect::<Result<_, TtError>>()?;
            self.bufs[c].write_trace_inputs(self.mesh.card(c), &mapped)?;
        }
        let t1 = Instant::now();
        let t = self.traces.get(&trace).expect("checked above");
        let ids = t.traces().to_vec();
        match self.metered.as_mut() {
            Some(m) => {
                let r = self.mesh.replay_metered(t)?;
                let name = self
                    .trace_names
                    .get(&trace)
                    .cloned()
                    .unwrap_or_else(|| format!("#{trace}"));
                let e = m.entry(name).or_insert((0, r.clone()));
                *e = (e.0 + 1, r);
            }
            None => self.mesh.replay(t)?,
        }
        self.idle()?;
        // The trace's split results hold this replay's columns a card: split again.
        for (id, p) in self.split_outputs.get(&trace).cloned().unwrap_or_default() {
            match self.placed.get(&id) {
                Some(Placed::Rep(ids)) | Some(Placed::Pending(Pending { ids, .. }))
                    if *ids == p.ids =>
                {
                    self.placed.insert(id, Placed::Pending(p));
                }
                _ => {}
            }
        }
        // Other traces' results it joined are whole on both cards.
        for (id, ids) in self.joins.get(&trace).cloned().unwrap_or_default() {
            if matches!(self.placed.get(&id), Some(Placed::Pending(p)) if p.ids == ids) {
                self.placed.insert(id, Placed::Rep(ids));
            }
        }
        let t2 = Instant::now();
        let mapped: Vec<(BufferId, OutputKind)> = outputs
            .iter()
            .map(|(i, k)| Ok((self.whole_ids(*i)?[0], *k)))
            .collect::<Result<_, TtError>>()?;
        let outputs = self.bufs[0].read_trace_outputs(self.mesh.card(0), &mapped)?;
        let (write, replay, read) = (t1 - t0, t2 - t1, t2.elapsed());
        if let Some(times) = self.replay_times.as_mut() {
            let host = crate::profile::take_host_inputs();
            for c in 0..2 {
                times[c]
                    .entry(ids[c].raw())
                    .or_default()
                    .push([host, write, replay, read]);
            }
        }
        Ok(GenericTraceRun {
            outputs,
            write,
            replay,
            read,
        })
    }
    fn set_trace_name(&mut self, trace: u64, name: String) {
        if let Some(t) = self.traces.get(&trace) {
            for c in 0..2 {
                self.card_names[c].insert(t.traces()[c].raw(), name.clone());
            }
        }
        self.trace_names.insert(trace, name);
    }
    /// Card 0's profile: [`Engine::profile_mode_cards`] returns both.
    fn profile_mode(
        &mut self,
        options: Option<tt_kernels::profile_mode::ProfileOptions>,
    ) -> Result<Option<crate::profile::Profile>, TtError> {
        Ok(self.profile_mode_cards(options)?.into_iter().next())
    }
    fn profile_report(&mut self) -> Result<Option<crate::profile::Profile>, TtError> {
        Ok(self.profile_reports()?.into_iter().next())
    }
    /// Both cards' sessions into (or out of) the profile mode, both idle first. Each card's
    /// eager ops are then synced and timed alone, and its replays stamp their next window of
    /// ops; a mesh's exchanges and replays issue both cards before either syncs
    /// (`Session::defer_sync`), so neither waits out a deadline for the other's half.
    fn profile_mode_cards(
        &mut self,
        options: Option<tt_kernels::profile_mode::ProfileOptions>,
    ) -> Result<Vec<crate::profile::Profile>, TtError> {
        self.mesh.sync()?;
        let mut reports = Vec::new();
        for c in 0..2 {
            match self.mesh.card(c).profile_mode(options) {
                Ok(r) => reports.push(r),
                Err(e) => {
                    // Neither card left in it alone.
                    if options.is_some() && c == 1 {
                        let _ = self.mesh.card(0).profile_mode(None);
                    }
                    return Err(TtError::from(e));
                }
            }
        }
        let mut out = Vec::new();
        for (c, r) in reports.into_iter().enumerate() {
            if let Some(device) = r {
                out.push(self.card_profile(c, device));
            }
        }
        self.replay_times = options.is_some().then(Default::default);
        Ok(out)
    }
    fn profile_reports(&mut self) -> Result<Vec<crate::profile::Profile>, TtError> {
        let mut out = Vec::new();
        for c in 0..2 {
            if let Some(device) = self.mesh.card(c).profile_report().map_err(TtError::from)? {
                out.push(self.card_profile(c, device));
            }
        }
        Ok(out)
    }
    fn probe_exchange_meter(&mut self, on: bool) -> Result<Vec<TraceMeter>, TtError> {
        let was = match on {
            true => self.metered.replace(Default::default()),
            false => self.metered.take(),
        };
        Ok(was
            .unwrap_or_default()
            .into_iter()
            .map(|(trace, (replays, last))| TraceMeter {
                trace,
                replays,
                last,
            })
            .collect())
    }
    fn release_trace(&mut self, trace: u64) {
        self.split_outputs.remove(&trace);
        self.joins.remove(&trace);
        if let Some(t) = self.traces.remove(&trace) {
            let _ = self.idle();
            let _ = self.mesh.release(t);
        }
        for r in &mut self.reserves {
            for run in &mut r.free {
                if run.owner == Owner::Trace(trace) {
                    run.owner = Owner::Eager;
                }
            }
            r.merge();
        }
        for g in self.gathers.values_mut() {
            if g.trace == Some(trace) {
                g.trace = None;
            }
        }
    }
    fn trace_ops(&mut self, trace: u64) -> Result<Vec<tt_kernels::trace::OpRecord>, TtError> {
        let t = self
            .traces
            .get(&trace)
            .ok_or_else(|| TtError::Device(format!("no trace {trace}")))?;
        let id = t.traces()[0];
        Ok(self
            .mesh
            .card(0)
            .trace_ops(id)
            .map_err(TtError::from)?
            .to_vec())
    }
    /// Card 0's: the trace's ops are card 0's too (`trace_ops`); card 1's records are its own
    /// thread's in the startup report.
    fn trace_record_id(&mut self, trace: u64) -> Result<u64, TtError> {
        let t = self
            .traces
            .get(&trace)
            .ok_or_else(|| TtError::Device(format!("no trace {trace}")))?;
        Ok(t.traces()[0].raw())
    }
}
