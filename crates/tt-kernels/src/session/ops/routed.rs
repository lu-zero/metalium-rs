//! Routed and grouped products: each row by the expert its route names.

use tt_device::Transport;

use crate::matmul::{Fidelity, SrcRoute};
use crate::session::{Session, RESET_BUDGET};
use crate::tensor::{self, DramTensor, TensorError};

impl<T: Transport> Session<T> {
    /// A routed product: `a` (`[1, K]` or `[1, k block 32]`) against the blocks of `b` (a whole
    /// matrix of `block`-tile column or row blocks, `mode`) that `ids` names on the card, row
    /// `row`, its first `k` (`tensor::matmul_routed`, `tt_isa::dm::record::GATHER_INDEXED`;
    /// `docs/guide/mixture-of-experts.md`): a mixture-of-experts layer's `gate` or `up` (`[1, k block 32]`,
    /// block `r` from `b`'s block `ids[r]`) or its `down` (`[1, N]`, `a`'s block `r` against `b`'s
    /// block `ids[r]`), reading only the chosen blocks' weights. Each output tile's `K` chain is
    /// the plain product's over those blocks, ascending through FP32 partials, so it is the dense
    /// product's where the unchosen blocks add exact zeros. An index at or past `b`'s blocks stops
    /// the mover (`DOMAIN`) before it reads. `a`'s row is packed first (`tensor::pack_row`); each
    /// job reads the indices' tile into a slot kept out of the arena while it is planned.
    ///
    /// **Several rows** (`a` of `t` rows, `2..=tensor::ROUTED_ROWS_MAX`): row `i` of the `[t, N]`
    /// result is row `i` of `a` against the blocks of `ids`' row `row + i`, by the jobs the one-row
    /// product of that row makes, so bit for bit `t` one-row products; one op (and one op packing
    /// the rows, `tensor::pack_rows`) rather than `t` (`tensor::matmul_routed_rows`;
    /// `docs/guide/mixture-of-experts.md`).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_routed(
        &mut self,
        a: &DramTensor,
        b: &DramTensor,
        ids: &DramTensor,
        rk: [usize; 2],
        block: usize,
        mode: tensor::Routed,
        fidelity: Fidelity,
        out_elem: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        let mut outs =
            self.matmul_routed_inner(a, &[b], ids, rk, block, mode, fidelity, out_elem)?;
        Ok(outs.pop().expect("one product's result"))
    }

    /// [`Session::matmul_routed`] of one `a` against several matrices `bs` of one shape and format
    /// (a mixture-of-experts layer's `gate` and `up`), as **one joined op**
    /// (`docs/guide/mixture-of-experts.md`): `a` packed once, each product's jobs its own
    /// (`tensor::matmul_routed_joined`), so each result is bit for bit the product alone; one
    /// result a matrix, in `bs`' order. The products are the op's ordered parts
    /// (`graph::OpDesc::parts`): none touches another's result, so they share one launch and one
    /// barrier, and one read of `a`'s packed row. Several rows as [`Session::matmul_routed`].
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_routed_many(
        &mut self,
        a: &DramTensor,
        bs: &[&DramTensor],
        ids: &DramTensor,
        rk: [usize; 2],
        block: usize,
        mode: tensor::Routed,
        fidelity: Fidelity,
        out_elem: tensor::Elem,
    ) -> Result<Vec<DramTensor>, TensorError> {
        self.matmul_routed_inner(a, bs, ids, rk, block, mode, fidelity, out_elem)
    }

    /// A grouped product (`tensor::matmul_grouped`): `a`'s tile rows are pages of tokens,
    /// page `p` multiplied by the block of `b` that row `p` of `pid` (I32 `[pages, 1]`) names on
    /// the card. `Columns`: a mixture-of-experts layer's `gate` or `up`, `[pages 32, block 32]`;
    /// `Rows`: its `down`, `[pages 32, N]`. Each page streams its expert's block once for its up
    /// to 32 tokens. Under the performance contract (ADR 0008); its padding is undefined.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_grouped(
        &mut self,
        a: &DramTensor,
        b: &DramTensor,
        pid: &DramTensor,
        block: usize,
        mode: tensor::Routed,
        fidelity: Fidelity,
        out_elem: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        self.matmul_grouped_skipping(a, b, pid, block, mode, fidelity, out_elem, None)
    }

    /// [`Session::matmul_grouped`] with the pages that name block `skip` or past it taken to hold
    /// no tokens (`docs/guide/mixture-of-experts.md`): they read nothing and their rows are
    /// undefined, but the last page's (the slot a pick not on the card reads).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_grouped_skipping(
        &mut self,
        a: &DramTensor,
        b: &DramTensor,
        pid: &DramTensor,
        block: usize,
        mode: tensor::Routed,
        fidelity: Fidelity,
        out_elem: tensor::Elem,
        skip: Option<usize>,
    ) -> Result<DramTensor, TensorError> {
        let (tensor::Work { out: c, jobs, desc }, units, _) =
            self.grouped_work(a, b, pid, block, mode, fidelity, out_elem, skip, None)?;
        // Every page as run, padding tokens included: `[32, K] @ [K, N]` a page, `K` `A`'s columns
        // and `N` the result's in both modes.
        self.note_flops(
            2 * a.rows as u64 * a.cols as u64 * c.cols as u64,
            Some(fidelity),
        );
        self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)?;
        c.set_pad(tensor::Pad::Undefined);
        Ok(c)
    }

    /// What [`Session::matmul_grouped_skipping`] would read and write, unit by unit, were the pages'
    /// ids `pid_values` (one a page, as the card finds them): its jobs built and not run, each
    /// indexed gather resolved by its page's id (`tensor::grouped_bytes`). The host's count of
    /// `docs/guide/mixture-of-experts.md`; a capture's own (`profile_mode::OpBytes`) reads
    /// every id as 0.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_grouped_bytes(
        &mut self,
        a: &DramTensor,
        b: &DramTensor,
        pid: &DramTensor,
        block: usize,
        mode: tensor::Routed,
        fidelity: Fidelity,
        skip: Option<usize>,
        pid_values: &[u32],
    ) -> Result<Vec<crate::profile_mode::OpBytes>, TensorError> {
        let (work, units, slot) = self.grouped_work(
            a,
            b,
            pid,
            block,
            mode,
            fidelity,
            tensor::Elem::F32,
            skip,
            None,
        )?;
        let bytes = tensor::grouped_bytes(&work.jobs, units, pid_values, slot);
        Ok(bytes)
    }

    /// [`Session::matmul_grouped_skipping`] of an FP32 result written as its **rows laid dense**
    /// (`tensor::matmul_grouped`'s `dense`; `docs/guide/storage-formats.md`): the slots
    /// [`Session::select_dense`] picks rows from with no copy, each pick one read of its datums
    /// where the tiles' face rows took two 64-byte reads a tile column. The same reads and the same
    /// datums as the tiled product, so a row picked from it is bit for bit the row picked from
    /// that ([`Session::select_rows`]); only the pack and the writes differ, as
    /// [`Session::rows_write`] says (face rows also narrow the runs: the same datums). `K` must
    /// stay whole in `Dst` (refused otherwise).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_grouped_dense(
        &mut self,
        a: &DramTensor,
        b: &DramTensor,
        pid: &DramTensor,
        block: usize,
        mode: tensor::Routed,
        fidelity: Fidelity,
        skip: Option<usize>,
    ) -> Result<crate::index::DenseRows, TensorError> {
        let how = self.rows_write();
        let (tensor::Work { out: c, jobs, desc }, units, _) = self.grouped_work(
            a,
            b,
            pid,
            block,
            mode,
            fidelity,
            tensor::Elem::F32,
            skip,
            Some(how),
        )?;
        let (rows, cols) = match mode {
            tensor::Routed::Columns => (a.rows, block * 32),
            tensor::Routed::Rows => (a.rows, b.cols),
        };
        self.note_flops(
            2 * a.rows as u64 * a.cols as u64 * cols as u64,
            Some(fidelity),
        );
        self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)?;
        c.set_pad(tensor::Pad::Undefined);
        // Whole tile columns: a row has no datums past `cols` for a select's padding to take.
        crate::index::DenseRows::new(c, rows, cols, tensor::Pad::Zero)
    }

    /// A grouped product's work, its units and the indices' slot, not submitted: its result tiles,
    /// or with `dense` its rows laid dense, written as that says.
    #[allow(clippy::too_many_arguments)]
    fn grouped_work(
        &mut self,
        a: &DramTensor,
        b: &DramTensor,
        pid: &DramTensor,
        block: usize,
        mode: tensor::Routed,
        fidelity: Fidelity,
        out_elem: tensor::Elem,
        skip: Option<usize>,
        dense: Option<tensor::RowsWrite>,
    ) -> Result<(tensor::Work, usize, u64), TensorError> {
        let out = match out_elem {
            tensor::Elem::F32 => crate::matmul::Out::Fp32,
            tensor::Elem::BF16 => tensor::bf16_result(),
            other => {
                return Err(TensorError::Elem {
                    op: "a grouped matmul's result".into(),
                    got: other,
                    wants: tensor::Elem::F32,
                })
            }
        };
        let route = SrcRoute::edges(a.format(), b.format()).ok_or_else(|| {
            TensorError::Shape(format!(
                "a grouped product of {:?} and {:?} operands: no gather reads them",
                a.format(),
                b.format()
            ))
        })?;
        let fidelity = match fidelity {
            Fidelity::HiFi4 if self.derived_fidelity => route.full_precision(),
            other => other,
        };
        let units = self.units.len().max(1);
        // The indices' slot, as a routed product's: the arena's last tile slot.
        let end = crate::l1::arena().end;
        let slot = (end - tt_isa::dm::TILE_SLOT) & !(tt_isa::dram::ALIGN - 1);
        let arena_was = crate::l1::set_arena_end(slot);
        let ring_was = (crate::l1::ring_end() > slot).then(|| crate::l1::set_ring_end(Some(slot)));
        let work = self.dram_state().and_then(|d| {
            tensor::matmul_grouped(
                &mut d.alloc,
                a,
                b,
                pid,
                block,
                mode,
                route,
                fidelity,
                units,
                slot,
                out,
                skip,
                dense,
            )
        });
        crate::l1::set_arena_end(arena_was);
        if let Some(was) = ring_was {
            crate::l1::set_ring_end(was);
        }
        let planned = crate::l1::take_planned();
        crate::l1::note_planned(crate::l1::Planned {
            top: planned.top.max(end),
            need: planned.need + tt_isa::dm::TILE_SLOT,
        });
        Ok((work?, units, slot))
    }

    #[allow(clippy::too_many_arguments)]
    fn matmul_routed_inner(
        &mut self,
        a: &DramTensor,
        bs: &[&DramTensor],
        ids: &DramTensor,
        [row, k]: [usize; 2],
        block: usize,
        mode: tensor::Routed,
        fidelity: Fidelity,
        out_elem: tensor::Elem,
    ) -> Result<Vec<DramTensor>, TensorError> {
        let b = *bs
            .first()
            .ok_or_else(|| TensorError::Shape("a routed op of no products".into()))?;
        let out = match out_elem {
            tensor::Elem::F32 => crate::matmul::Out::Fp32,
            tensor::Elem::BF16 => tensor::bf16_result(),
            other => {
                return Err(TensorError::Elem {
                    op: "a routed matmul's result".into(),
                    got: other,
                    wants: tensor::Elem::F32,
                })
            }
        };
        let route = SrcRoute::edges(a.format(), b.format()).ok_or_else(|| {
            TensorError::Shape(format!(
                "a routed product of {:?} and {:?} operands: no gather reads them",
                a.format(),
                b.format()
            ))
        })?;
        let fidelity = match fidelity {
            Fidelity::HiFi4 if self.derived_fidelity => route.full_precision(),
            other => other,
        };
        if !matches!(
            route.packed_a(),
            None | Some(tt_isa::format::TileFormat::BF16)
        ) {
            return Err(TensorError::Shape(format!(
                "a routed product's `A` is packed as a row: FP32 or BF16, not {:?}",
                a.format()
            )));
        }
        let (kt, nt) = match mode {
            tensor::Routed::Columns => (a.cols.div_ceil(32), k * block),
            tensor::Routed::Rows => (k * block, b.cols.div_ceil(32)),
        };
        let units = self
            .spread_for_product(nt * kt)
            .min(if route.packed_b().is_some() {
                self.thin_stream_count_bf16
            } else {
                self.thin_stream_count
            });
        let units = units.max(1);
        // One row packed as it always was -- or its packed twin read, where the element-wise op
        // that made it wrote one ([`Session::set_packed_twins`]; an alias, which frees nothing);
        // several rows each packed in one op.
        let twin = match a.rows == 1 && tensor::column_blocks() {
            true => self
                .packed_twin(a)
                .filter(|t| t.elem == a.elem)
                .map(DramTensor::alias),
            false => None,
        };
        let packed = match twin {
            Some(twin) => twin,
            None => self
                .dram_state()
                .and_then(|d| match a.rows {
                    1 => tensor::pack_row(&mut d.alloc, a, units),
                    _ => tensor::pack_rows(&mut d.alloc, a, units),
                })
                .and_then(|work| self.execute_on(work, units, RESET_BUDGET))?,
        };
        // The indices' slot: the arena's last tile slot, out of every layout the jobs plan.
        let end = crate::l1::arena().end;
        let slot = (end - tt_isa::dm::TILE_SLOT) & !(tt_isa::dram::ALIGN - 1);
        let arena_was = crate::l1::set_arena_end(slot);
        let ring_was = (crate::l1::ring_end() > slot).then(|| crate::l1::set_ring_end(Some(slot)));
        let work = self.dram_state().and_then(|d| match (bs.len(), a.rows) {
            // One product of one row as it always was.
            (1, 1) => tensor::matmul_routed(
                &mut d.alloc,
                a,
                &packed,
                b,
                ids,
                [row, k],
                block,
                mode,
                route,
                fidelity,
                units,
                slot,
                out,
            )
            .map(tensor::JoinedWork::of),
            (1, _) => tensor::matmul_routed_rows(
                &mut d.alloc,
                a,
                &packed,
                b,
                ids,
                [row, k],
                block,
                mode,
                route,
                fidelity,
                units,
                slot,
                out,
            )
            .map(tensor::JoinedWork::of),
            _ => tensor::matmul_routed_joined(
                &mut d.alloc,
                a,
                &packed,
                bs,
                ids,
                [row, k],
                block,
                mode,
                route,
                fidelity,
                units,
                slot,
                out,
            ),
        });
        crate::l1::set_arena_end(arena_was);
        if let Some(was) = ring_was {
            crate::l1::set_ring_end(was);
        }
        // What the jobs' layouts planned (in the arena less the slot), and the slot above them: it
        // reaches the arena's end, and needs one slot more than the layouts (it is placed from the
        // arena's end, so an arena ending lower moves it with them).
        let planned = crate::l1::take_planned();
        crate::l1::note_planned(crate::l1::Planned {
            top: planned.top.max(end),
            need: planned.need + tt_isa::dm::TILE_SLOT,
        });
        let result = work.and_then(|work| {
            let tensor::JoinedWork { outs, jobs, desc } = work;
            self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)?;
            Ok(outs)
        });
        self.free(packed)?;
        let outs = result?;
        for c in &outs {
            c.set_pad(tensor::Pad::Undefined);
        }
        Ok(outs)
    }
}
