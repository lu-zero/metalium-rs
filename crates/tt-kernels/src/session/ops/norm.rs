//! RMSNorm in its forms, clipping by the L2 norm, and a row's statistic applied to it.

use tt_device::Transport;

use crate::session::probes::{NORM_TAILS_FREED, PROBE_NORM_TAIL};
use crate::session::submit::tiles_of;
use crate::session::{
    probing_row_stat, row_stat_apply, row_stat_apply_fits, RowStatProbe, Session, PACKED_A_K_TILES,
    RESET_BUDGET, RMS_DIVIDE_TILES,
};
use crate::tensor::{self, DramTensor, TensorError};

impl<T: Transport> Session<T> {
    /// Each row's L2 clip factor, `min(scale / (sqrt(sum(a a)) + eps), cap)` over its columns,
    /// `[rows, 1]` (`sfpu::norm::Statistic::L2Clip`): one op, bit for bit the eight `Tt` composes
    /// it from (`MUL`, the sum over columns, `SQRT`, `ADD_SCALAR`, `RECIP`, `MUL_SCALAR`, `GT_S`,
    /// `MASK_FILL`). A job a tile row, as [`Session::rms`]'s.
    pub fn l2_clip_factor(
        &mut self,
        a: &DramTensor,
        eps: f32,
        scale: f32,
        cap: f32,
    ) -> Result<DramTensor, TensorError> {
        if cap.is_nan() {
            return Err(TensorError::Shape("an L2 clip's bound is a NaN".into()));
        }
        let stat = crate::sfpu::norm::Statistic::L2Clip { eps, scale, cap };
        let units = self.spread_for(a.grid()[0]);
        let work = tensor::sfpu_row_statistic(&mut self.dram_state()?.alloc, a, stat)?;
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// An L2 clip, `a min(scale / (sqrt(sum(a a)) + eps), cap)` over each row: bit for bit
    /// [`Session::l2_clip_factor`] then `kind::MUL` by its column, the two ops `Tt` ran. Rows that
    /// [`row_stat_apply_fits`] (a decode step's heads) run as one op
    /// ([`tensor::row_statistic_apply`], with [`row_stat_apply`] on): the factor and the product
    /// with no barrier between them; others as the two ops.
    pub fn l2_clip(
        &mut self,
        a: &DramTensor,
        eps: f32,
        scale: f32,
        cap: f32,
    ) -> Result<DramTensor, TensorError> {
        if cap.is_nan() {
            return Err(TensorError::Shape("an L2 clip's bound is a NaN".into()));
        }
        let stat = crate::sfpu::norm::Statistic::L2Clip { eps, scale, cap };
        if self.row_stat_apply_takes(a, None) {
            return self.row_stat_apply(a, stat, None, tensor::Elem::F32);
        }
        let factor = self.l2_clip_factor(a, eps, scale, cap)?;
        let mul = tensor::Eltwise {
            kind: crate::kind::MUL,
            scalar: 0.0,
            scalar2: 0.0,
        };
        let out = self.eltwise3_as(mul, a, Some(&factor), None, None);
        self.free(factor)?;
        out
    }

    /// Whether `a` (and `gamma`) take [`tensor::row_statistic_apply`]: [`row_stat_apply`] on, F32
    /// rows that [`row_stat_apply_fits`], a `gamma` of one row as wide, and the element-wise ops
    /// on the SFPU's precise programs.
    fn row_stat_apply_takes(&self, a: &DramTensor, gamma: Option<&DramTensor>) -> bool {
        let div = tensor::Eltwise {
            kind: crate::sfpu::ops::kind_sfpu::DIV,
            scalar: 0.0,
            scalar2: 0.0,
        };
        row_stat_apply()
            && row_stat_apply_fits(a.rows, a.cols)
            && a.elem == tensor::Elem::F32
            && gamma.is_none_or(|g| (g.rows, g.cols, g.elem) == (1, a.cols, tensor::Elem::F32))
            && div.in_mode(self.math).kind == div.kind
    }

    /// [`tensor::row_statistic_apply`] run: each tile row's runs spread as a decode row's
    /// [`tensor::rms_divide`] spreads its tiles, at least [`RMS_DIVIDE_TILES`] a job (every job
    /// reads its tile row whole).
    fn row_stat_apply(
        &mut self,
        a: &DramTensor,
        stat: crate::sfpu::norm::Statistic,
        gamma: Option<&DramTensor>,
        out: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        let per = a.grid()[1];
        let per_row = self
            .spread_for(tiles_of(a))
            .min(per.div_ceil(RMS_DIVIDE_TILES))
            .max(1);
        let work = tensor::row_statistic_apply(
            &mut self.dram_state()?.alloc,
            a,
            stat,
            gamma,
            per_row,
            out,
        )?;
        let units = self.spread_for(work.jobs.len()).clamp(1, work.jobs.len());
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// `a / sqrt(mean(a a) + eps)` over each row, RMSNorm up to its scale: bit for bit
    /// [`Session::rms`] then `kind_sfpu::DIV` by its column. A decode row with a packed row
    /// ([`Session::set_packed_rms`]) runs as one op ([`tensor::rms_divide`]): every unit computes
    /// the statistic from the packed row and divides its own tiles, so no unit waits on one that
    /// computed the statistic alone ([`Session::set_rms_divide`] turns it off). With `gamma`
    /// (`[1, cols]`), the result is then multiplied by it, a row broadcast down `a`'s rows: bit for
    /// bit the norm then `kind::MUL` by `gamma`, inside the same op on a decode row. Rows that
    /// [`row_stat_apply_fits`] (a decode step's heads, up to 32 rows of up to 256 columns) run as
    /// one op too ([`tensor::row_statistic_apply`], with [`row_stat_apply`] on): the statistic,
    /// the division and the scale with no barrier between them.
    pub fn rms_norm(
        &mut self,
        a: &DramTensor,
        gamma: Option<&DramTensor>,
        eps: f32,
    ) -> Result<DramTensor, TensorError> {
        self.rms_norm_as(a, gamma, eps, tensor::Elem::F32)
    }

    /// A grouped RMSNorm with a scale a column: each row's columns in groups of `group`, each
    /// group divided by `sqrt(mean(g g) + eps)` of its own columns `g`, then the whole row
    /// multiplied by `gamma` (`[1, cols]`) if given. Any model's grouped norm (a group norm over
    /// the features, or several streams' norms side by side as one row). One op
    /// ([`tensor::row_statistic_apply_grouped`]): a job a tile row, a group and a run of its
    /// tiles, the statistic, the division and the scale with no barrier between them; bit for
    /// bit, group by group, [`Session::rms`] of the group's columns, `kind_sfpu::DIV` by it and
    /// `kind::MUL` by `gamma`. `out` as [`Session::rms_norm_as`]'s. One group (`group` the
    /// row's width) is [`Session::rms_norm_as`]. Refused: a group that is not a whole number of
    /// tiles (32 columns) dividing the row, one wider than a statistic job takes
    /// (`sfpu::norm::fits`), a tensor not F32, and a math mode whose division is not
    /// `kind_sfpu::DIV`.
    pub fn rms_norm_grouped_as(
        &mut self,
        a: &DramTensor,
        gamma: Option<&DramTensor>,
        group: usize,
        eps: f32,
        out: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        if group == a.cols {
            return self.rms_norm_as(a, gamma, eps, out);
        }
        let div = tensor::Eltwise {
            kind: crate::sfpu::ops::kind_sfpu::DIV,
            scalar: 0.0,
            scalar2: 0.0,
        };
        if group == 0 || group % 32 != 0 || a.cols % group != 0 {
            return Err(TensorError::Shape(format!(
                "a grouped RMSNorm of {} columns in groups of {group}: a group is a whole number \
                 of tiles (32 columns) that divides the row",
                a.cols
            )));
        }
        if div.in_mode(self.math).kind != div.kind {
            return Err(TensorError::Shape(
                "a grouped RMSNorm divides by its statistic: not in this math mode".into(),
            ));
        }
        let groups = a.cols / group;
        let tpg = group / 32;
        // Each group's runs from the units the tensor's tiles spread over, at least
        // [`RMS_DIVIDE_TILES`] a job: every job of a group reads the group's tiles whole.
        let jobs = a.grid()[0] * groups;
        let per_group = (self.spread_for(tiles_of(a)) / jobs)
            .min(tpg.div_ceil(RMS_DIVIDE_TILES))
            .max(1);
        // Whole wide groups a job: streamed, and where they do not divide evenly over the units,
        // their ends dealt over all.
        if let (Some(g), tensor::Elem::F32, 1, RowStatProbe::Off) =
            (gamma, out, per_group, probing_row_stat())
        {
            let units = self.spread_for(jobs).max(1);
            if g.elem == tensor::Elem::F32
                && [g.rows, g.cols] == [1, a.cols]
                && crate::hyper_fused::grouped_norm_takes(tpg)
            {
                let work = self.dram_state().and_then(|d| {
                    crate::hyper_fused::grouped_norm(&mut d.alloc, a, g, groups, eps, units)
                })?;
                let (_, xn) = self.submit_norm(work)?;
                return Ok(xn);
            }
        }
        let work = tensor::row_statistic_apply_grouped(
            &mut self.dram_state()?.alloc,
            a,
            crate::sfpu::norm::Statistic::Rms { eps },
            gamma,
            groups,
            per_group,
            out,
        )?;
        let units = self.spread_for(work.jobs.len()).clamp(1, work.jobs.len());
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// [`Session::rms_norm_grouped_as`] over each group's `[rows, width]` block of `src`, read
    /// where it lies (`at[g]`, whole tiles; R1-general step 1, `tensor::RowSource::Blocks`): the
    /// rows a view's tile-aligned column blocks make (a joined projection's heads, a head-major
    /// tensor read token-major), with no copy of them made first. The result `[rows, groups
    /// width]`, bit for bit what the norm of the copy gives (the same tiles into the same
    /// slots). `gamma` is `[1, groups width]` or `[1, width]` (every group's own scale).
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_grouped_blocks_as(
        &mut self,
        src: &DramTensor,
        rows: usize,
        width: usize,
        at: &[[usize; 2]],
        gamma: Option<&DramTensor>,
        eps: f32,
        out: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        let div = tensor::Eltwise {
            kind: crate::sfpu::ops::kind_sfpu::DIV,
            scalar: 0.0,
            scalar2: 0.0,
        };
        let groups = at.len();
        if groups == 0 || width == 0 || width % 32 != 0 {
            return Err(TensorError::Shape(format!(
                "a grouped RMSNorm over {groups} blocks of {width} columns: whole tiles a group"
            )));
        }
        if div.in_mode(self.math).kind != div.kind {
            return Err(TensorError::Shape(
                "a grouped RMSNorm divides by its statistic: not in this math mode".into(),
            ));
        }
        let tpg = width / 32;
        let jobs = rows.div_ceil(32) * groups;
        let tiles = rows.div_ceil(32) * tpg * groups;
        let per_group = (self.spread_for(tiles) / jobs)
            .min(tpg.div_ceil(RMS_DIVIDE_TILES))
            .max(1);
        let source = tensor::RowSource::Blocks {
            tensor: src,
            rows,
            width,
            at: at.to_vec(),
        };
        let work = tensor::row_statistic_apply_from(
            &mut self.dram_state()?.alloc,
            &source,
            crate::sfpu::norm::Statistic::Rms { eps },
            gamma,
            groups,
            per_group,
            out,
        )?;
        let units = self.spread_for(work.jobs.len()).clamp(1, work.jobs.len());
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// [`Session::rms_norm`] with its result as `out`: `Elem::BF16` rounds the F32 norm once,
    /// ties-even, in `Dst` before a BF16 pack (the norm's last op, the scale's product or the
    /// division) -- bit for bit the F32 norm then [`Session::bf16_from_f32`], with no F32 result
    /// written: what a product reads as its BF16 `A`. A decode row's packed twin is BF16 too.
    pub fn rms_norm_as(
        &mut self,
        a: &DramTensor,
        gamma: Option<&DramTensor>,
        eps: f32,
        out: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        let div = tensor::Eltwise {
            kind: crate::sfpu::ops::kind_sfpu::DIV,
            scalar: 0.0,
            scalar2: 0.0,
        };
        let kt = a.cols / 32;
        let fused = self.rms_divide
            && self.packed_rms
            && a.rows == 1
            && a.cols % 32 == 0
            && kt >= PACKED_A_K_TILES
            && a.elem == tensor::Elem::F32
            && div.in_mode(self.math).kind == div.kind;
        if !fused {
            // A decode step's heads: the statistic, the division and the scale as one op.
            if !PROBE_NORM_TAIL.load(std::sync::atomic::Ordering::Relaxed)
                && self.row_stat_apply_takes(a, gamma)
            {
                let stat = crate::sfpu::norm::Statistic::Rms { eps };
                return self.row_stat_apply(a, stat, gamma, out);
            }
            let stat = self.rms(a, eps)?;
            if a.rows > 1 && PROBE_NORM_TAIL.load(std::sync::atomic::Ordering::Relaxed) {
                self.free(stat)?;
                let left = self.empty(a.rows, a.cols, out)?;
                left.set_pad(tensor::Pad::Undefined);
                NORM_TAILS_FREED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Ok(left);
            }
            // The division is the last op without a scale: it then makes `out`.
            let quotient = if gamma.is_some() { None } else { Some(out) };
            let normed = self.eltwise3_as(div, a, Some(&stat), None, quotient);
            self.free(stat)?;
            let Some(gamma) = gamma else {
                return normed;
            };
            let normed = normed?;
            let mul = tensor::Eltwise {
                kind: crate::kind::MUL,
                scalar: 0.0,
                scalar2: 0.0,
            };
            let scaled = self.eltwise3_as(mul, &normed, Some(gamma), None, Some(out));
            self.free(normed)?;
            return scaled;
        }
        let (packed, made) = match self.packed_twin(a).cloned() {
            Some(twin) => (twin, false),
            None => {
                let units = self.spread_for(kt);
                let work = tensor::pack_row(&mut self.dram_state()?.alloc, a, units)?;
                (self.execute_on(work, units, RESET_BUDGET)?, true)
            }
        };
        // Every job reads the whole packed row (`K / 1024` tiles, on a channel or two): at a
        // tile of `a` a job, 64 of them reading it at once cost more than they save (card 0,
        // `K` 2048: 17.5 us on 64 units, 14.4 on 32, 16.4 on 16; the two ops 19.8).
        let units = self
            .spread_for(tiles_of(a))
            .min(kt.div_ceil(RMS_DIVIDE_TILES))
            .max(1);
        // The twin holds the result as it is packed (a gate's `Out::Bf16AsFp32` packs FP32).
        let packed_elem = match out {
            tensor::Elem::BF16 => tensor::result_elem(
                crate::sfpu::ops::kind_sfpu::DIV,
                crate::sfpu::kernel::Formats {
                    input: crate::sfpu::kernel::Input::Fp32,
                    out: tensor::bf16_result(),
                },
            ),
            other => other,
        };
        let twin = match self.new_twin(a.rows, a.cols, packed_elem) {
            Ok(twin) => twin,
            Err(e) => {
                if made {
                    let _ = self.free(packed);
                }
                return Err(e);
            }
        };
        let work = self.dram_state().and_then(|d| {
            tensor::rms_divide(
                &mut d.alloc,
                a,
                &packed,
                gamma,
                eps,
                units,
                twin.as_ref(),
                out,
            )
        });
        let out = self.execute_on(work?, units, RESET_BUDGET)?;
        self.keep_twin(&out, twin);
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }
}
