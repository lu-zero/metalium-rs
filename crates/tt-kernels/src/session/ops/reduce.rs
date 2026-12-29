//! Sums, reductions, the RMS and the scans over rows and columns.

use tt_device::Transport;

use crate::session::submit::tiles_of;
use crate::session::{Session, PACKED_A_K_TILES, RESET_BUDGET};
use crate::tensor::{self, DramTensor, TensorError};

impl<T: Transport> Session<T> {
    /// The sum over rows of `a`, `[1, cols]`, in `burn-flex`'s order
    /// ([`tensor::sum_rows`]).
    pub fn sum_rows(&mut self, a: &DramTensor) -> Result<DramTensor, TensorError> {
        use tensor::OpPadding;
        let units = self.spread_for(tiles_of(a));
        let overlap = self.overlap();
        let work = tensor::sum_rows(&mut self.dram_state()?.alloc, a, units, overlap)?;
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(tensor::SumRows.produces(&[a]));
        Ok(out)
    }

    /// The column sums of `w`'s products with the column `x` (`[w.rows, 1]`) broadcast across
    /// it, `[1, w.cols]`, as one op ([`tensor::sum_products_rows`]): bit for bit
    /// [`Session::eltwise`] `MUL` (`x` broadcast by column) then [`Session::sum_rows`], the
    /// product never written. Refused unless [`tensor::sum_products_fits`]. Its padding is zero
    /// where `w` has no padding columns, else undefined (a padding column's products with a
    /// non-finite `x` are not zero).
    pub fn sum_products_rows(
        &mut self,
        w: &DramTensor,
        x: &DramTensor,
    ) -> Result<DramTensor, TensorError> {
        let [_, ct] = w.grid();
        let units = self.spread_for(ct).clamp(1, ct);
        let work = tensor::sum_products_rows(&mut self.dram_state()?.alloc, w, x, units)?;
        let units = units.min(work.jobs.len());
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(if w.cols % 32 == 0 {
            tensor::Pad::Zero
        } else {
            tensor::Pad::Undefined
        });
        Ok(out)
    }

    /// [`Session::sum_products_rows`] for each column of `x` (`[w.rows, n]`) as one op
    /// ([`tensor::sum_products_columns`]): column `j`'s sums, bit for bit
    /// [`Session::sum_products_rows`]' of that column alone, are row `32 j` of the result
    /// (`[32 n, w.cols]`, `[1, w.cols]` for one column; every other row zero, the padding as
    /// [`Session::sum_products_rows`]'). A router's `t` rows of logits (`x` its hidden rows
    /// transposed).
    pub fn sum_products_columns(
        &mut self,
        w: &DramTensor,
        x: &DramTensor,
    ) -> Result<DramTensor, TensorError> {
        let [_, ct] = w.grid();
        let items = x.cols * ct;
        let units = self.spread_for(items).clamp(1, items);
        let work = tensor::sum_products_columns(&mut self.dram_state()?.alloc, w, x, units)?;
        // A product and an add for each of `x`'s columns, `w`'s rows and `w`'s columns (on the SFPU).
        self.note_flops(2 * x.cols as u64 * w.rows as u64 * w.cols as u64, None);
        let units = units.min(work.jobs.len());
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(if w.cols % 32 == 0 {
            tensor::Pad::Zero
        } else {
            tensor::Pad::Undefined
        });
        Ok(out)
    }

    /// `a` reduced over `axis` by `op`: `[rows, 1]` over columns, `[1, cols]`
    /// over rows. On the SFPU ([`tensor::sfpu_reduce`]); a sum over rows in
    /// Flex's order ([`Session::sum_rows`]).
    /// Padding is masked in the kernel, so `a`'s is never read; the output's
    /// padding holds copies of the result (over columns) or is undefined.
    pub fn reduce(
        &mut self,
        a: &DramTensor,
        op: crate::sfpu::reduce::ReduceOp,
        axis: crate::sfpu::reduce::Axis,
    ) -> Result<DramTensor, TensorError> {
        self.reduce_then(a, op, axis, None)
    }

    /// [`Session::reduce`] with `then`'s exact unary kind applied to the result before its pack
    /// ([`tensor::sfpu_reduce_then`]): one op where there were two, bit for bit. Refused for a
    /// sum over rows (Flex's order, its own kernel) and a reduction too long for one tile that is
    /// not split ([`Session::reduce_in`]).
    pub fn reduce_then(
        &mut self,
        a: &DramTensor,
        op: crate::sfpu::reduce::ReduceOp,
        axis: crate::sfpu::reduce::Axis,
        then: tensor::ReduceThen,
    ) -> Result<DramTensor, TensorError> {
        self.reduce_in(a, op, axis, then, false)
    }

    /// [`Session::reduce_then`], a few rows too long for one run ([`tensor::reduce_splits`]) split
    /// over units: every chunk of a row accumulated at once, then the chunks' accumulators
    /// reduced, two ops where one unit a tile row carried its partial from chunk to chunk. Bit for
    /// bit the same for an op any order gives the bits of
    /// ([`ReduceOp::any_order`](crate::sfpu::reduce::ReduceOp::any_order)). A sum or product is
    /// another order's, fixed by the shape (`sfpu::reduce::reference_split`), so only with
    /// `reorder`: the performance contract's (ADR 0008).
    pub fn reduce_in(
        &mut self,
        a: &DramTensor,
        op: crate::sfpu::reduce::ReduceOp,
        axis: crate::sfpu::reduce::Axis,
        then: tensor::ReduceThen,
        reorder: bool,
    ) -> Result<DramTensor, TensorError> {
        use crate::sfpu::reduce::{Axis, ReduceOp};
        if axis == Axis::Cols
            && (reorder || op.any_order())
            && tensor::reduce_splits(op, [a.rows, a.cols], then)
        {
            let alloc = &mut self.dram_state()?.alloc;
            let work = tensor::reduce_split_partials(alloc, a, op)?;
            let units = self.spread_for(tiles_of(a)).clamp(1, work.jobs.len());
            let partials = self.execute_on(work, units, RESET_BUDGET)?;
            partials.set_pad(tensor::Pad::Undefined);
            let out = self.reduce_in(&partials, op, axis, then, reorder);
            self.free(partials)?;
            return out;
        }
        if (op, axis) == (ReduceOp::Sum, Axis::Rows) {
            if then.is_some() {
                return Err(TensorError::Shape(
                    "a sum over rows takes no finishing kind".into(),
                ));
            }
            return self.sum_rows(a);
        }
        let units = self.spread_for(tiles_of(a));
        let overlap = self.overlap();
        let alloc = &mut self.dram_state()?.alloc;
        let work = tensor::sfpu_reduce_then(alloc, a, op, axis, units, overlap, then)?;
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// Each row's `sqrt(mean(a a) + eps)` over its columns, `[rows, 1]`: RMSNorm's statistic,
    /// one job a tile row (`tensor::sfpu_rms`), bit for bit the ops it replaces. Rows wider than
    /// one job takes are split (`sfpu::norm::splits`; a single row is read packed instead, still in
    /// order): their sums are of another order, so not those ops' bits but within the sum's
    /// rounding of them. The caller chooses that by asking for such a row.
    pub fn rms(&mut self, a: &DramTensor, eps: f32) -> Result<DramTensor, TensorError> {
        let kt = a.cols / 32;
        if self.packed_rms
            && a.rows == 1
            && a.cols % 32 == 0
            && kt >= PACKED_A_K_TILES
            && a.elem == tensor::Elem::F32
        {
            // One unit reading the row's `K / 32` tiles is bound by its entries (~0.33 us
            // each): the packing spreads them over the units, the statistic reads `K / 1024`.
            // The op that made the row may have packed it already.
            let (packed, made) = match self.packed_twin(a).cloned() {
                Some(twin) => (twin, false),
                None => {
                    let units = self.spread_for(kt);
                    let work = tensor::pack_row(&mut self.dram_state()?.alloc, a, units)?;
                    (self.execute_on(work, units, RESET_BUDGET)?, true)
                }
            };
            let stat = self
                .dram_state()
                .and_then(|d| tensor::sfpu_rms_packed(&mut d.alloc, &packed, a.cols, eps))
                .and_then(|work| self.execute_on(work, 1, RESET_BUDGET));
            if made {
                self.free(packed)?;
            }
            let out = stat?;
            out.set_pad(tensor::Pad::Undefined);
            return Ok(out);
        }
        if crate::sfpu::norm::splits(a.cols) {
            let work = tensor::row_statistic_parts(&mut self.dram_state()?.alloc, a)?;
            let units = self.spread_for(tiles_of(a)).clamp(1, work.jobs.len());
            let parts = self.execute_on(work, units, RESET_BUDGET)?;
            parts.set_pad(tensor::Pad::Undefined);
            let stat = crate::sfpu::norm::Statistic::Rms { eps };
            let units = self.spread_for(a.grid()[0]);
            let out = self
                .dram_state()
                .and_then(|d| tensor::row_statistic_of_parts(&mut d.alloc, &parts, a.cols, stat))
                .and_then(|work| self.execute_on(work, units, RESET_BUDGET));
            self.free(parts)?;
            let out = out?;
            out.set_pad(tensor::Pad::Undefined);
            return Ok(out);
        }
        let units = self.spread_for(a.grid()[0]);
        let work = tensor::sfpu_rms(&mut self.dram_state()?.alloc, a, eps)?;
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// `y = x + norm(a + b) scale` over rows, and with `then` (a scale, an epsilon and the result's
    /// element, F32 or BF16) `norm(y) scale` for the next product: what lies between two products of
    /// a stream of wide rows, in five passes that write only what a later one reads
    /// (`crate::sandwich`, which states the contract: not bit for bit those ops composed). `a` and
    /// `b` F32 or both BF16, `x` F32; the scales `[32, cols]` F32, every row the same.
    pub fn sum_norm_add(
        &mut self,
        [a, b]: [&DramTensor; 2],
        (scale, eps): (&DramTensor, f32),
        x: &DramTensor,
        then: Option<(&DramTensor, f32, tensor::Elem)>,
    ) -> Result<(DramTensor, Option<DramTensor>), TensorError> {
        use crate::sandwich;
        let (rows, cols) = (x.rows, x.cols);
        if rows == 0 || !sandwich::takes(cols) {
            return Err(TensorError::Shape(format!(
                "a stream of [{rows}, {cols}]: whole tiles of columns, in few enough parts"
            )));
        }
        // The second result's stack, one the packed result is laid for (`tensor::bf16_result`).
        let stacks = |elem| {
            rows > 1
                && elem == tensor::Elem::BF16
                && tensor::bf16_result() != crate::sfpu::kernel::Out::Bf16AsFp32
        };
        let stack = match then {
            Some((.., elem)) if stacks(elem) => self.new_twin(rows, cols, elem)?,
            _ => None,
        };
        let stream = sandwich::Stream {
            parts: [a, b],
            scale: (scale, eps),
            x,
            then,
            stack: stack.as_ref(),
        };
        let (y, normed) = self.sum_norm_add_on(&stream)?;
        for t in std::iter::once(&y).chain(&normed) {
            t.set_pad(tensor::Pad::Undefined);
        }
        if let Some(n) = &normed {
            self.keep_twin(n, stack);
        }
        Ok((y, normed))
    }

    /// [`Session::sum_norm_add`]'s ops: its two results, their padding not yet said.
    fn sum_norm_add_on(
        &mut self,
        stream: &crate::sandwich::Stream,
    ) -> Result<(DramTensor, Option<DramTensor>), TensorError> {
        use crate::sandwich;
        let &sandwich::Stream {
            parts,
            scale: (scale, eps),
            x,
            then,
            stack,
        } = stream;
        let (rows, cols) = (x.rows, x.cols);
        let wide = self.spread_for(tiles_of(x));
        // One op, its units handing each other the rows' sums, where they may read and write each
        // other's L1 and enough of them run it.
        let tiles = self.reuse_tiles(wide);
        if !tiles.is_empty() {
            let made = sandwich::linked(&mut self.dram_state()?.alloc, stream, &tiles)?;
            if let Some(sandwich::Linked {
                work,
                normed,
                units,
            }) = made
            {
                let y = self.writing_arena(|s| s.execute_on(work, units, RESET_BUDGET))?;
                return Ok((y, normed));
            }
        }
        let few = self.spread_for(rows.div_ceil(32));
        let squares_cols = sandwich::squares_cols(rows, cols);
        let squares = |s: &mut Self| -> Result<DramTensor, TensorError> {
            let alloc = &mut s.dram_state()?.alloc;
            let t = DramTensor::alloc_elem(alloc, rows, squares_cols, tensor::Elem::F32)?;
            t.set_pad(tensor::Pad::Undefined);
            Ok(t)
        };
        let inverse = |s: &mut Self, squares: &DramTensor, eps| {
            let work = sandwich::inverse(&mut s.dram_state()?.alloc, squares, cols, eps)?;
            let t = s.execute_on(work, few, RESET_BUDGET)?;
            t.set_pad(tensor::Pad::Undefined);
            Ok::<_, TensorError>(t)
        };
        let first = squares(self)?;
        let second = match then {
            Some(_) => Some(squares(self)?),
            None => None,
        };
        let work = sandwich::sum(&mut self.dram_state()?.alloc, parts, &first)?;
        let sum = self.execute_on(work, wide, RESET_BUDGET)?;
        sum.set_pad(tensor::Pad::Undefined);
        let by = inverse(self, &first, eps)?;
        let work = sandwich::scaled_add(
            &mut self.dram_state()?.alloc,
            &sum,
            &by,
            scale,
            x,
            second.as_ref(),
        )?;
        let y = self.execute_on(work, wide, RESET_BUDGET)?;
        let (Some((scale, eps, elem)), Some(second)) = (then, second) else {
            return Ok((y, None));
        };
        y.set_pad(tensor::Pad::Undefined);
        let by = inverse(self, &second, eps)?;
        let work = sandwich::scaled(&mut self.dram_state()?.alloc, &y, &by, scale, elem, stack)?;
        let normed = self.execute_on(work, wide, RESET_BUDGET)?;
        Ok((y, Some(normed)))
    }

    /// A dynamic causal filter of two taps over blocks of rows, its coefficients one a group of
    /// [`crate::grouped_filter::GROUP`] columns, over the sum of one or two parts, and a stream added
    /// (`crate::grouped_filter`, which states the contract: not bit for bit those ops composed).
    pub fn grouped_filter(
        &mut self,
        filter: crate::grouped_filter::Filter<'_>,
    ) -> Result<DramTensor, TensorError> {
        let Some(x) = filter.parts.first() else {
            return Err(TensorError::Shape("a grouped filter of no rows".into()));
        };
        let (rows, cols) = (x.rows, x.cols);
        let units = self.spread_for(tiles_of(x));
        // The result's stack, one the packed result is laid for (`tensor::bf16_result`).
        let stacks = rows > 1
            && filter.out == tensor::Elem::BF16
            && tensor::bf16_result() != crate::sfpu::kernel::Out::Bf16AsFp32;
        let stack = match stacks {
            true => self.new_twin(rows, cols, filter.out)?,
            false => None,
        };
        let filter = crate::grouped_filter::Filter {
            stack: stack.as_ref(),
            ..filter
        };
        let out = self
            .dram_state()
            .and_then(|d| crate::grouped_filter::work(&mut d.alloc, &filter, units))
            .and_then(|work| self.execute_on(work, units, RESET_BUDGET))?;
        self.keep_twin(&out, stack);
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// Inclusive scan down rows, carrying each prefix between tiles: FP32
    /// sum/product, raw-total-order or Flex-order (NaN-propagating, IEEE)
    /// min/max -- these preserve the selected datum's bits -- or the wrapping
    /// and signed I32 scans, which take and give an I32 tensor
    /// ([`crate::sfpu::scan::ScanOp::elem`]).
    pub fn scan(
        &mut self,
        a: &DramTensor,
        op: crate::sfpu::scan::ScanOp,
    ) -> Result<DramTensor, TensorError> {
        let work = tensor::sfpu_scan(&mut self.dram_state()?.alloc, a, op)?;
        let out = self.execute(work, RESET_BUDGET)?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }
}
