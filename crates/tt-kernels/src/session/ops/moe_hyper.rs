//! The fused mixture-of-experts and hyper-connection ops.

use tt_device::Transport;

use crate::matmul::{Fidelity, SrcRoute};
use crate::session::{Session, RESET_BUDGET};
use crate::tensor::{self, DramTensor, TensorError};

impl<T: Transport> Session<T> {
    /// Fused L1-resident grouped MoE expert-page stage (Slice 1): gathers each page's 32 token
    /// rows from `x` via `dense_rows(x)` + `SELECT_ROWS_DENSE` + `op::TILIZE` directly into L1,
    /// runs `gate`, `up`, `silu(g) * u * wp` (F32 or BF16 `h_page`), and `down` wholly in L1
    /// with zero GDDR round-trips for `xp`, `g`, `u`, `h`, writing dense output rows consumed
    /// unchanged by [`Session::combine_dense`].
    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped_fused(
        &mut self,
        x: &DramTensor,
        page_rows: &DramTensor,
        wp: &DramTensor,
        gate: &DramTensor,
        up: &DramTensor,
        down: &DramTensor,
        pid: &DramTensor,
        block: usize,
        fidelity: Fidelity,
        h_elem: tensor::Elem,
        skip: Option<usize>,
    ) -> Result<crate::index::DenseRows, TensorError> {
        if x.cols % 32 != 0 && x.pad() != tensor::Pad::Zero {
            return Err(TensorError::Shape(format!(
                "moe_grouped_fused: ragged x cols {} require Pad::Zero, got {:?}",
                x.cols,
                x.pad()
            )));
        }
        let dense_x = self.dense_rows(x)?;
        let res = self.moe_grouped_fused_from_dense(
            &dense_x, page_rows, wp, gate, up, down, pid, block, fidelity, h_elem, skip,
        );
        let _ = self.free(dense_x.into_slots());
        res
    }

    /// [`Session::moe_grouped_fused`] reading `x` from an already-built [`crate::index::DenseRows`].
    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped_fused_from_dense(
        &mut self,
        dense_x: &crate::index::DenseRows,
        page_rows: &DramTensor,
        wp: &DramTensor,
        gate: &DramTensor,
        up: &DramTensor,
        down: &DramTensor,
        pid: &DramTensor,
        block: usize,
        fidelity: Fidelity,
        h_elem: tensor::Elem,
        skip: Option<usize>,
    ) -> Result<crate::index::DenseRows, TensorError> {
        let h_out = match h_elem {
            tensor::Elem::F32 => crate::matmul::Out::Fp32,
            tensor::Elem::BF16 => tensor::bf16_result(),
            other => {
                return Err(TensorError::Elem {
                    op: "moe_grouped_fused h_elem".into(),
                    got: other,
                    wants: tensor::Elem::F32,
                })
            }
        };
        let route_gu = SrcRoute::edges(tt_isa::format::TileFormat::FP32, gate.format())
            .ok_or_else(|| {
                TensorError::Shape(format!(
                    "moe_grouped_fused gate format {:?}: no gather reads it",
                    gate.format()
                ))
            })?;
        let down_a_fmt = match h_out {
            crate::matmul::Out::Bf16 | crate::matmul::Out::Bf16Unrounded => {
                tt_isa::format::TileFormat::BF16
            }
            crate::matmul::Out::Bfp8 => tt_isa::format::TileFormat::BFP8,
            crate::matmul::Out::Fp32 | crate::matmul::Out::Bf16AsFp32 => {
                tt_isa::format::TileFormat::FP32
            }
        };
        let route_down = SrcRoute::edges(down_a_fmt, down.format()).ok_or_else(|| {
            TensorError::Shape(format!(
                "moe_grouped_fused down formats ({down_a_fmt:?}, {:?}): no gather reads them",
                down.format()
            ))
        })?;
        let fidelity_gu = match fidelity {
            Fidelity::HiFi4 if self.derived_fidelity => route_gu.full_precision(),
            other => other,
        };
        let fidelity_down = match fidelity {
            Fidelity::HiFi4 if self.derived_fidelity => route_down.full_precision(),
            other => other,
        };
        let units = self.units.len().max(1);
        let how = self.rows_write();
        let tensor::Work { out: c, jobs, desc } = self.dram_state().and_then(|d| {
            crate::moe_fused::moe_grouped_fused(
                &mut d.alloc,
                dense_x.slots(),
                dense_x.rows,
                page_rows,
                wp,
                gate,
                up,
                down,
                pid,
                block,
                route_gu,
                route_down,
                fidelity_gu,
                fidelity_down,
                h_out,
                units,
                skip,
                how,
            )
        })?;
        let pages = page_rows.cols / 32;
        let rows = pages * 32;
        let cols = down.cols;
        self.note_flops(
            2 * rows as u64 * (2 * dense_x.cols as u64 * (block * 32) as u64),
            Some(fidelity_gu),
        );
        self.note_flops(
            2 * rows as u64 * (block * 32) as u64 * cols as u64,
            Some(fidelity_down),
        );
        self.submit_jobs_on(jobs, desc, units.min(pages), RESET_BUDGET)?;
        c.set_pad(tensor::Pad::Undefined);
        crate::index::DenseRows::new(c, rows, cols, tensor::Pad::Zero)
    }

    /// Fused L1-resident hyper-connection write + grouped RMSNorm (`Slice 2`): computes
    /// `x_next = x + w_s * y` and `xn = rms_norm_grouped(x_next, scale, H, eps)` keeping `x_next`
    /// wholly in L1 between the two phases (zero GDDR read-back of `x_next`).
    #[allow(clippy::too_many_arguments)]
    pub fn hyper_write_norm(
        &mut self,
        x: &DramTensor,
        y: &DramTensor,
        w: &DramTensor,
        scale: &DramTensor,
        streams: usize,
        eps: f32,
    ) -> Result<(DramTensor, DramTensor), TensorError> {
        let units = self.units.len().max(1);
        let work = self.dram_state().and_then(|d| {
            crate::hyper_fused::hyper_write_norm(&mut d.alloc, x, y, w, scale, streams, eps, units)
        })?;
        let (x_next, xn) = self.submit_norm(work)?;
        Ok((x_next.expect("a write's streams"), xn))
    }

    /// Queue a streamed norm ([`crate::hyper_fused::NormWork`]) and its tail, if any.
    pub(super) fn submit_norm(
        &mut self,
        work: crate::hyper_fused::NormWork,
    ) -> Result<(Option<DramTensor>, DramTensor), TensorError> {
        let crate::hyper_fused::NormWork {
            x_next,
            xn,
            jobs,
            desc,
            tail,
        } = work;
        let active = jobs.len();
        let mut queued = self.submit_jobs_on(jobs, desc, active, RESET_BUDGET);
        if let Some(tail) = tail {
            if queued.is_ok() {
                let active = tail.jobs.len();
                crate::l1::note_planned(tail.planned);
                queued = self.submit_jobs_on(tail.jobs, tail.desc, active, RESET_BUDGET);
            }
            queued = queued.and(self.free(tail.stats));
        }
        queued?;
        for t in x_next.iter().chain([&xn]) {
            t.set_pad(tensor::Pad::Undefined);
        }
        Ok((x_next, xn))
    }

    /// Fused L1-resident hyper-connection read mix (`Slice 2`): computes
    /// `mean_s(sigmoid(m_low @ w_up_s) * xn_s)` keeping `W_up` for all `S` streams, `m_low`,
    /// `logits`, and the running sum wholly in L1.
    pub fn hyper_read_mix(
        &mut self,
        m_low: &DramTensor,
        w_up: &DramTensor,
        xn: &DramTensor,
        streams: usize,
        fidelity: Fidelity,
    ) -> Result<DramTensor, TensorError> {
        let route =
            SrcRoute::edges(tt_isa::format::TileFormat::FP32, w_up.format()).ok_or_else(|| {
                TensorError::Shape(format!(
                    "hyper_read_mix w_up format {:?}: no gather reads it",
                    w_up.format()
                ))
            })?;
        let fidelity = match fidelity {
            Fidelity::HiFi4 if self.derived_fidelity => route.full_precision(),
            other => other,
        };
        let units = self.units.len().max(1);
        let crate::hyper_fused::ReadMixWork { out, jobs, desc } =
            self.dram_state().and_then(|d| {
                crate::hyper_fused::hyper_read_mix(
                    &mut d.alloc,
                    m_low,
                    w_up,
                    xn,
                    streams,
                    route,
                    fidelity,
                    units,
                )
            })?;
        let active = jobs.len();
        let rows = m_low.rows;
        let h_cols = xn.cols / streams.max(1);
        self.note_flops(
            2 * rows as u64 * m_low.cols as u64 * xn.cols as u64,
            Some(fidelity),
        );
        self.submit_jobs_on(jobs, desc, active, RESET_BUDGET)?;
        let _ = h_cols;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }
}
