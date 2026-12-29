//! Rows, columns and blocks moved between buffers, and views.

use crate::error::TtError;
use crate::server::{BlockArg, BufferId, DramBuffers};
use tt_kernels::index::Repeats;
use tt_kernels::session::Session;
use tt_kernels::tensor::BlockMove;

impl DramBuffers {
    pub fn gather_rows<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        sources: &[BufferId],
        rows: &[(usize, usize)],
        cols: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let ts = sources
            .iter()
            .map(|&id| self.get(id).cloned())
            .collect::<Result<Vec<_>, _>>()?;
        let refs: Vec<_> = ts.iter().collect();
        let c = s.gather_rows(&refs, rows, cols).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn pick_columns<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        input: BufferId,
        indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (ti, tx) = (self.get(input)?.clone(), self.get(indices)?.clone());
        let c = s.pick_columns(&ti, &tx).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn select_add_rows<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        t: BufferId,
        indices: BufferId,
        value: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (tt, ti, tv) = (
            self.get(t)?.clone(),
            self.get(indices)?.clone(),
            self.get(value)?.clone(),
        );
        let c = s.select_add_rows(&tt, &ti, &tv).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn rows_add<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        t: BufferId,
        indices: &[usize],
        value: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (tt, tv) = (self.get(t)?.clone(), self.get(value)?.clone());
        let c = s.rows_add(&tt, indices, &tv).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn assign_rows<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        t: BufferId,
        value: BufferId,
        rows: &[(usize, usize)],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (tt, tv) = (self.get(t)?.clone(), self.get(value)?.clone());
        let c = s.assign_rows(&tt, &tv, rows).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    /// [`Session::scatter_rows`]: a 32-bit table, or a two-byte one (a BF16 KV cache) whose
    /// rows move whole; a BFP one refused.
    pub fn scatter_rows<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        table: BufferId,
        indices: BufferId,
        values: BufferId,
        column: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.refuse_bfp_scatter([table, values])?;
        let (tt, ti, tv) = (
            self.operand(table)?,
            self.get(indices)?.clone(),
            self.operand(values)?,
        );
        let c = s
            .scatter_rows(&tt, &ti, &tv, column)
            .map_err(TtError::from)?;
        Ok(self.insert_any(c))
    }

    fn refuse_bfp_scatter(&self, buffers: [BufferId; 2]) -> Result<(), TtError> {
        match buffers.iter().any(|&b| self.is_bfp(b)) {
            true => Err(TtError::Device(
                "a row scatter of a BFP table is not implemented".into(),
            )),
            false => Ok(()),
        }
    }

    pub fn scatter_rows_into<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        table: BufferId,
        indices: BufferId,
        values: BlockArg,
        column: bool,
        repeats: Repeats,
    ) -> Result<(), TtError> {
        self.refuse_bfp_scatter([table, values.id])?;
        let (tt, tv) = (self.operand(table)?, self.operand(values.id)?);
        let ti = self.get(indices)?;
        let block = tt_kernels::tensor::BlockOperand {
            tensor: &tv,
            at: values.at,
            dims: values.dims,
        };
        s.scatter_rows_with(&tt, ti, block, column, repeats)
            .map_err(TtError::from)
    }

    /// [`Session::write_row_runs`]: `dst`'s rows written in place from `src`'s, 32-bit buffers
    /// both (a short convolution's state, its window).
    pub fn write_row_runs<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        dst: BufferId,
        src: BufferId,
        runs: &[(usize, usize, usize)],
    ) -> Result<(), TtError> {
        let (td, ts) = (self.get(dst)?.clone(), self.get(src)?.clone());
        s.write_row_runs(&td, &ts, runs).map_err(TtError::from)
    }

    /// [`Session::scatter_row_segments_into`]: a 32-bit table, or a BF16 one (a BF16 KV cache);
    /// a BFP one refused.
    pub fn scatter_row_segments_into<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        table: BufferId,
        indices: BufferId,
        values: BlockArg,
    ) -> Result<(), TtError> {
        self.refuse_bfp_scatter([table, values.id])?;
        let (tt, tv) = (self.operand(table)?, self.operand(values.id)?);
        let ti = self.get(indices)?;
        let block = tt_kernels::tensor::BlockOperand {
            tensor: &tv,
            at: values.at,
            dims: values.dims,
        };
        s.scatter_row_segments_into(&tt, ti, block)
            .map_err(TtError::from)
    }

    pub fn repack<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        sources: &[[usize; 2]],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Some(t) = self.bf16.get(&a) {
            let c = s.repack_bf16(t, sources, dims).map_err(TtError::from)?;
            return Ok(self.insert_bf16(c));
        }
        let ta = self.get(a)?.clone();
        let c = s.repack(&ta, sources, dims).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn gather_indexed<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        input: BufferId,
        indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let indices = self.get(indices)?.clone();
        if let Some(t) = self.bf16.get(&input) {
            let out = s.gather_indexed_bf16(t, &indices).map_err(TtError::from)?;
            Ok(self.insert_bf16(out))
        } else {
            let out = s
                .gather_indexed(self.get(input)?, &indices)
                .map_err(TtError::from)?;
            Ok(self.insert(out))
        }
    }

    /// `table`'s rows chosen by the resident `[1, n]` index tensor `indices`
    /// ([`Session::select_rows`]), or with `block` past 1 its blocks of that many rows
    /// ([`Session::select_row_blocks`]): a 32-bit or BF16 table, a packed one refused.
    pub fn select_rows<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        table: BufferId,
        indices: BufferId,
        block: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // A BF16 table's rows through `SELECT_ROWS_BF16` (roadmap W1, the BF16 lookup); a BFP
        // one's rows are not whole face-rows of their own.
        if self.is_bfp(table) {
            return Err(TtError::Device(
                "a row select of a BFP table is not implemented".into(),
            ));
        }
        let indices = self.get(indices)?.clone();
        let table = self.operand(table)?;
        let out = match block {
            1 => s.select_rows(&table, &indices),
            _ => s.select_row_blocks(&table, &indices, block),
        }
        .map_err(TtError::from)?;
        Ok(self.insert_any(out))
    }

    /// `table`'s rows for each tap of the resident `[taps, n]` index tensor
    /// ([`Session::select_taps`]): a 32-bit table only, a packed one refused.
    pub fn select_taps<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        table: BufferId,
        indices: BufferId,
        zero_row: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.bf16.contains_key(&table) || self.is_bfp(table) {
            return Err(TtError::Device(
                "a tap select of a packed (BF16, F16 or BFP) table is not implemented".into(),
            ));
        }
        let indices = self.get(indices)?.clone();
        let out = s
            .select_taps(self.get(table)?, &indices, zero_row)
            .map_err(TtError::from)?;
        Ok(self.insert(out))
    }

    pub fn repack_many<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        inputs: &[BufferId],
        sources: &[(usize, [usize; 2])],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if inputs.first().is_some_and(|a| self.bf16.contains_key(a)) {
            let ts = inputs
                .iter()
                .map(|a| {
                    self.bf16
                        .get(a)
                        .ok_or_else(|| TtError::Device("mixed repack storage".into()))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let out = s
                .repack_many_bf16(&ts, sources, dims)
                .map_err(TtError::from)?;
            return Ok(self.insert_bf16(out));
        }
        let ts = inputs
            .iter()
            .map(|&a| self.get(a))
            .collect::<Result<Vec<_>, _>>()?;
        let out = s.repack_many(&ts, sources, dims).map_err(TtError::from)?;
        Ok(self.insert(out))
    }

    pub fn fold_row<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        dims: [usize; 2],
        fill: u32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.bf16.contains_key(&a) {
            return Err(TtError::Device(
                "a row fold of BF16 storage: 32-bit rows only".into(),
            ));
        }
        let out = s
            .fold_row(self.get(a)?, dims, fill)
            .map_err(TtError::from)?;
        Ok(self.insert(out))
    }

    pub fn spread_cols<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.bf16.contains_key(&a) {
            return Err(TtError::Device(
                "a column spread of BF16 storage: 32-bit datums only".into(),
            ));
        }
        let out = s.spread_cols(self.get(a)?).map_err(TtError::from)?;
        Ok(self.insert(out))
    }

    /// One row's runs of `a` as the rows of a new buffer (`Session::split_row`): any 32-bit
    /// buffer or BF16, bit for bit.
    pub fn split_row<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        split: tt_kernels::tensor::RowSplit,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let t = self.operand(a)?;
        let out = s.split_row(&t, split).map_err(TtError::from)?;
        Ok(self.insert_any(out))
    }

    /// `[rows, cols]` of the one-tile-row buffer `a` from column `first_col`, a view to be read
    /// (`DramTensor::read_view`): freeing it frees nothing, and `a`'s padding claim stays.
    pub fn read_view(
        &mut self,
        a: BufferId,
        first_col: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.is_bfp(a) {
            return Err(TtError::Device(
                "a read view of a BFP buffer: its padding is zero by construction".into(),
            ));
        }
        let v = self
            .operand(a)?
            .read_view(first_col, rows, cols)
            .map_err(TtError::from)?;
        Ok(self.insert_any(v))
    }

    pub fn copy_blocks<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        moves: &[BlockMove],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Some(t) = self.bf16.get(&a) {
            // Untransposed blocks on tile boundaries: whole tiles in their own slots
            // (`Session::copy_blocks`, `READ_RUN`/`WRITE_RUN` step by a BF16 slot), as an F32
            // tensor's move; anything else is the bit repack below.
            if moves.iter().all(|m| !m.transposed) {
                let source = tt_kernels::tensor::DramTensor::from_bf16(
                    t.clone(),
                    tt_kernels::tensor::Pad::Undefined,
                );
                if let Ok(c) = s.copy_blocks(&source, moves, dims) {
                    return Ok(self.insert_any(c));
                }
            }
            let t = self.bf16.get(&a).expect("checked above");
            let [rows, cols] = dims;
            let count = rows
                .checked_mul(cols)
                .ok_or_else(|| TtError::Device("BF16 copy shape overflow".into()))?;
            let mut sources = vec![[usize::MAX; 2]; count];
            for m in moves {
                for r in 0..m.extent[0] {
                    for c in 0..m.extent[1] {
                        let [tr, tc] = [m.to[0].checked_add(r), m.to[1].checked_add(c)]
                            .map(|v| v.unwrap_or(usize::MAX));
                        if tr >= rows || tc >= cols || sources[tr * cols + tc] != [usize::MAX; 2] {
                            return Err(TtError::Device(
                                "invalid or overlapping BF16 block copy".into(),
                            ));
                        }
                        let [sr, sc] = if m.transposed { [c, r] } else { [r, c] };
                        sources[tr * cols + tc] =
                            [m.from[0].checked_add(sr), m.from[1].checked_add(sc)]
                                .map(|v| v.unwrap_or(usize::MAX));
                    }
                }
            }
            let c = s.repack_bf16(t, &sources, dims).map_err(TtError::from)?;
            return Ok(self.insert_bf16(c));
        }
        let ta = self.get(a)?.clone();
        let c = s.copy_blocks(&ta, moves, dims).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    /// A view: freeing it frees nothing (`DramTensor::rows_view`).
    pub fn slice_rows(
        &mut self,
        a: BufferId,
        first: usize,
        rows: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Ok(t) = self.bfp(a) {
            let v = t.rows_view(first, rows).map_err(TtError::from)?;
            return Ok(self.insert(tt_kernels::tensor::DramTensor::from_bfp(v)));
        }
        if let Some(t) = self.bf16.get(&a) {
            let v = t.rows_view(first, rows).map_err(TtError::from)?;
            return Ok(self.insert_bf16(v));
        }
        let v = self.get(a)?.rows_view(first, rows).map_err(TtError::from)?;
        Ok(self.insert(v))
    }
}
