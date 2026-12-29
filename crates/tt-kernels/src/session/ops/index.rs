//! Gathers, selections, scatters and row additions by index.

use tt_device::Transport;

use crate::session::submit::tiles_of;
use crate::session::{Session, RESET_BUDGET};
use crate::tensor::{self, DramTensor, TensorError};

impl<T: Transport> Session<T> {
    /// `input[r, indices[r, j]]` for every row `r` of `input` (`[rows, cols]`, 32-bit datums;
    /// `indices` `[rows, k]` I32, `k` 1 to `index::PICK_MANY_MAX`), `[rows, k]`, as one op: each
    /// tile row's picks by the mover (`op::INDEX_PICK`) from the resident indices, raw datums, no
    /// host index. An index outside `0..cols` stops the mover with `DOMAIN`. A gather of `k`
    /// indices a row along the last dimension (cross-entropy's pick of each row's target, `k` 1;
    /// a mixture-of-experts router's scores of its chosen experts). Past one index a row
    /// (`index::pick_many_jobs`), rows whose picks fit one transfer batch (`index::picks_fit`).
    pub fn pick_columns(
        &mut self,
        input: &DramTensor,
        indices: &DramTensor,
    ) -> Result<DramTensor, TensorError> {
        indices.expect("resident column picks", tensor::Elem::I32)?;
        let k = indices.cols;
        if indices.rows != input.rows
            || !crate::index::picks_fit(input.rows, input.cols, k)
            || input.rows == 0
            || input.cols == 0
        {
            return Err(TensorError::Shape(format!(
                "column picks of [{}, {}] by [{}, {}] indices",
                input.rows, input.cols, indices.rows, indices.cols
            )));
        }
        let out = DramTensor::alloc_elem(&mut self.dram_state()?.alloc, input.rows, k, input.elem)?;
        let mut jobs = Vec::new();
        let made = (0..input.rows).step_by(32).try_for_each(|first| {
            let rows = 32.min(input.rows - first);
            let (iv, xv, ov) = (
                input.rows_view(first, rows)?,
                indices.rows_view(first, rows)?,
                out.rows_view(first, rows)?,
            );
            jobs.extend(if k == 1 {
                crate::index::jobs(&iv.placement, &xv, &ov.placement, [rows, input.cols], 4)?
            } else {
                crate::index::pick_many_jobs(&iv.placement, &xv, &ov.placement, [rows, input.cols])?
            });
            Ok::<_, TensorError>(())
        });
        let units = self.spread_for(jobs.len());
        let mut desc = crate::graph::OpDesc::new("pick_columns", [input, indices], [&out]);
        if k == 1 && input.cols > 32 {
            // One index a row: a tile column after a row's first reloads the output tile the one
            // before wrote. Several (`index::pick_many_jobs`) write each output tile once.
            desc = desc.reading(&out);
        }
        made.and_then(|()| self.submit_jobs_on(jobs, desc, units, RESET_BUDGET))?;
        out.set_pad(tensor::Pad::Zero);
        Ok(out)
    }

    /// Raw resident selection from a matrix with at most 32 logical rows.
    pub fn gather_indexed(
        &mut self,
        input: &DramTensor,
        indices: &DramTensor,
    ) -> Result<DramTensor, TensorError> {
        let out = DramTensor::alloc_elem(&mut self.dram_state()?.alloc, input.rows, 1, input.elem)?;
        let mut desc = crate::graph::OpDesc::new("gather_indexed", [input, indices], [&out]);
        if input.cols > 32 {
            // A tile column after the first reloads the output tile the one before wrote.
            desc = desc.reading(&out);
        }
        let result = crate::index::jobs(
            &input.placement,
            indices,
            &out.placement,
            [input.rows, input.cols],
            4,
        )
        .and_then(|jobs| self.submit_jobs(jobs, desc, RESET_BUDGET));
        result?;
        out.set_pad(tensor::Pad::Zero);
        Ok(out)
    }

    /// Rows of `table` chosen by `indices`, a resident `[1, n]` I32 tensor:
    /// `out[i] = table[indices[i]]`, bit for bit, with no host address
    /// ([`crate::index::select_rows_jobs`]). An index outside `0..table.rows`
    /// is `DOMAIN` from the mover, queued as any list's error. The padding is
    /// zero where the table's is: the rows past `n` are filled with zero.
    ///
    /// Where an F32 table's rows are picked many times over ([`crate::index::dense_pays`]: a
    /// mixture of experts' dispatch), through a dense copy of it
    /// ([`Session::select_rows_dense`]), the same bits.
    pub fn select_rows(
        &mut self,
        table: &DramTensor,
        indices: &DramTensor,
    ) -> Result<DramTensor, TensorError> {
        if table.elem == tensor::Elem::F32 && crate::index::dense_pays(indices.cols, table.rows) {
            return self.select_rows_dense(table, indices);
        }
        self.select_face_rows(table, indices)
    }

    /// [`Session::select_rows`] through a copy of `table` with its rows laid dense: two ops, the
    /// copy ([`Session::dense_rows`]) and a gather that reads each pick's datums in pieces of up
    /// to 2 KB, not two face rows a tile column ([`Session::select_dense`]). An F32 table.
    pub fn select_rows_dense(
        &mut self,
        table: &DramTensor,
        indices: &DramTensor,
    ) -> Result<DramTensor, TensorError> {
        let dense = self.dense_rows(table)?;
        let out = self.select_dense(&dense, indices);
        self.free_dense(dense)?;
        out
    }

    /// A copy of the F32 `table` with its rows laid dense ([`crate::index::dense_rows_jobs`]):
    /// what [`Session::select_dense`] picks rows from. Each source tile read once, laid out as
    /// rows on the unit as [`Session::dense_build`] says, and each row's piece of a slot written
    /// in one write.
    pub fn dense_rows(
        &mut self,
        table: &DramTensor,
    ) -> Result<crate::index::DenseRows, TensorError> {
        table.expect("a dense row select's table", tensor::Elem::F32)?;
        let ct = table.grid()[1];
        let dense = DramTensor::alloc_elem(
            &mut self.dram_state()?.alloc,
            table.rows * 32,
            ct.div_ceil(32) * 32,
            table.elem,
        )?;
        dense.set_pad(tensor::Pad::Undefined);
        let units = self.spread_for(table.rows * ct);
        let desc = crate::graph::OpDesc::new("dense_rows", [table], [&dense]);
        let how = self.dense_build();
        let copied = crate::index::dense_rows_jobs(table, &dense, units, how)
            .and_then(|jobs| self.submit_jobs_on(jobs, desc, units, RESET_BUDGET));
        if let Err(e) = copied {
            self.free(dense)?;
            return Err(e);
        }
        // The copy takes whole tile columns: a row's datums past `cols` are the table's padding.
        crate::index::DenseRows::new(dense, table.rows, table.cols, table.pad())
    }

    /// Rows of a table laid dense ([`crate::index::DenseRows`]: a [`Session::dense_rows`] copy, or a
    /// product written so, [`Session::matmul_grouped_dense`]) chosen by `indices`, a resident
    /// `[1, n]` I32 tensor: `out[i] = table[indices[i]]`, bit for bit, each pick's datums read in
    /// pieces of up to 2 KB and laid out as tiles by B ([`crate::index::select_dense_jobs`]). An
    /// index outside `0..table.rows` is `DOMAIN` from the mover. The rows past `n` are zero, the
    /// columns past `table.cols` what the table's padding claim says.
    pub fn select_dense(
        &mut self,
        table: &crate::index::DenseRows,
        indices: &DramTensor,
    ) -> Result<DramTensor, TensorError> {
        let slots = table.slots();
        let out = DramTensor::alloc_elem(
            &mut self.dram_state()?.alloc,
            indices.cols,
            table.cols,
            slots.elem,
        )?;
        let units = self.spread_for(out.grid()[0] * out.grid()[1]);
        let desc = crate::graph::OpDesc::new("select_dense", [slots, indices], [&out]);
        let jobs = crate::index::select_dense_jobs(slots, table.rows, indices, &out, units);
        self.submit_jobs_on(jobs?, desc, units, RESET_BUDGET)?;
        out.set_pad(match table.pad {
            tensor::Pad::Zero => tensor::Pad::Zero,
            _ => tensor::Pad::Undefined,
        });
        Ok(out)
    }

    /// The MoE combine as one op (`docs/guide/mixture-of-experts.md`): `out[i]` the sum,
    /// in pick order from the first, of the rows `picks[i][0..k]` of a table laid dense
    /// (`picks` a resident `[t, k]` I32 tensor, `k` at most `tensor::COMBINE_PICKS_MAX`). Bit for
    /// bit [`Session::select_dense`] of each pick column, added in order from the first
    /// (`kind::ADD` on F32, the running sum the first operand), with no pick written out: each
    /// pick's rows read in one piece a row, tileized into `Dst` by the unpacker, summed on the
    /// SFPU and packed in face order (`tensor::combine_dense_jobs`). An index outside
    /// `0..table.rows` is `DOMAIN` from the mover. The rows past `t` are zero, the columns past
    /// `table.cols` what the table's padding claim says (as a select's, and their sum's).
    pub fn combine_dense(
        &mut self,
        table: &crate::index::DenseRows,
        picks: &DramTensor,
    ) -> Result<DramTensor, TensorError> {
        picks.expect("a dense combine's picks", tensor::Elem::I32)?;
        let slots = table.slots();
        // A ragged last tile row's padding rows read a kept zero row's tile, made outside a
        // capture (as a row gather's), so no replay writes it again.
        let zero = match picks.rows % 32 {
            0 => None,
            _ => Some(self.zero_row_uncaptured(32, tensor::Elem::F32)?),
        };
        let out = DramTensor::alloc_elem(
            &mut self.dram_state()?.alloc,
            picks.rows,
            table.cols,
            tensor::Elem::F32,
        )?;
        let units = self.spread_for(out.grid()[0] * out.grid()[1]);
        let desc = crate::graph::OpDesc::new(
            "combine_dense",
            [slots, picks].into_iter().chain(zero.as_ref()),
            [&out],
        );
        let jobs = tensor::combine_dense_jobs(slots, table.rows, picks, zero.as_ref(), &out, units);
        self.submit_jobs_on(jobs?, desc, units, RESET_BUDGET)?;
        out.set_pad(match table.pad {
            tensor::Pad::Zero => tensor::Pad::Zero,
            _ => tensor::Pad::Undefined,
        });
        Ok(out)
    }

    /// Free a table's dense rows ([`Session::free`] of its slots).
    pub fn free_dense(&mut self, table: crate::index::DenseRows) -> Result<(), TensorError> {
        self.free(table.into_slots())
    }

    /// [`Session::select_rows`] by face rows, two 64-byte reads a tile column of each pick.
    pub fn select_face_rows(
        &mut self,
        table: &DramTensor,
        indices: &DramTensor,
    ) -> Result<DramTensor, TensorError> {
        self.select_row_blocks(table, indices, 1)
    }

    /// Blocks of `block` rows (1, 2, 4, 8 or 16) of `table` chosen by `indices`, a resident `[1, n]`
    /// I32 tensor: rows `i block ..` of the `[n block, table.cols]` result are `table`'s from
    /// `indices[i] block` on, bit for bit ([`crate::index::select_rows_jobs`]), a block a read of
    /// each face. An index outside the table's whole blocks is `DOMAIN` from the mover. The padding is
    /// [`Session::select_rows`]'.
    pub fn select_row_blocks(
        &mut self,
        table: &DramTensor,
        indices: &DramTensor,
        block: usize,
    ) -> Result<DramTensor, TensorError> {
        let rows = indices.cols * block;
        let units = self.spread_for(rows.div_ceil(32) * table.cols.div_ceil(32));
        let out =
            DramTensor::alloc_elem(&mut self.dram_state()?.alloc, rows, table.cols, table.elem)?;
        let desc = crate::graph::OpDesc::new("select_rows", [table, indices], [&out]);
        let result = crate::index::select_rows_jobs(table, indices, block, &out, units)
            .and_then(|jobs| self.submit_jobs_on(jobs, desc, units, RESET_BUDGET));
        result?;
        out.set_pad(if table.pad() == tensor::Pad::Zero {
            tensor::Pad::Zero
        } else {
            tensor::Pad::Undefined
        });
        Ok(out)
    }

    /// Rows of `table` for several taps side by side: `indices` a resident
    /// `[taps, n]` I32 tensor, the result `[n, select_taps_cols(table.cols,
    /// taps)]` with row `i` holding row `indices[t][i]` of `table` for each
    /// tap `t` from tile column `t x ceil(table.cols / 32)`
    /// ([`crate::index::select_taps_jobs`]) -- an im2col with no host
    /// address when `table` is an NHWC activation.
    ///
    /// With `zero_row`, an index may also be `table.rows`, which reads a row
    /// of zeros: what a convolution's padding taps read. It is the table's
    /// first padding row, made zero; a table with no padding row (whole tile
    /// rows) is first copied, by whole tiles, into a zeroed one a row longer.
    /// Every tap but the last takes the table's padding columns into its own,
    /// so they are made zero too whenever `taps > 1` (a matmul's `K` runs over
    /// them). Bit for bit; an index past the bound is `DOMAIN` from the mover.
    pub fn select_taps(
        &mut self,
        table: &DramTensor,
        indices: &DramTensor,
        zero_row: bool,
    ) -> Result<DramTensor, TensorError> {
        let longer = if zero_row && table.rows % 32 == 0 {
            let out = DramTensor::alloc_elem(
                &mut self.dram_state()?.alloc,
                table.rows + 1,
                table.cols,
                table.elem,
            )?;
            let copied = out
                .rows_view(0, table.rows)
                .and_then(|rows| self.copy_into(table, &rows))
                .and_then(|()| crate::index::zero_tile_row_jobs(&out, table.rows / 32))
                .and_then(|jobs| {
                    let desc = crate::graph::OpDesc::new("zero tile row", [], [&out]);
                    self.submit_jobs(jobs, desc, RESET_BUDGET)
                });
            if let Err(e) = copied {
                let _ = self.free(out);
                return Err(e);
            }
            // The copy brought the table's padding columns.
            out.set_pad(table.pad());
            Some(out)
        } else {
            None
        };
        let source = longer.as_ref().unwrap_or(table);
        let need = if zero_row || indices.rows > 1 {
            tensor::PadNeed::Zero
        } else {
            tensor::PadNeed::Any
        };
        let result = (|| {
            let repaired = self.meet(source, need)?;
            let used = repaired.as_ref().unwrap_or(source);
            let cols = crate::index::select_taps_cols(used.cols, indices.rows.max(1));
            let units = self.spread_for(indices.cols.div_ceil(32) * cols.div_ceil(32));
            let made = (|| {
                let out = DramTensor::alloc_elem(
                    &mut self.dram_state()?.alloc,
                    indices.cols,
                    cols,
                    used.elem,
                )?;
                let bound = table.rows + usize::from(zero_row);
                let desc = crate::graph::OpDesc::new("select_taps", [used, indices], [&out]);
                let result = crate::index::select_taps_jobs(used, indices, bound, 1, &out, units)
                    .and_then(|jobs| self.submit_jobs_on(jobs, desc, units, RESET_BUDGET));
                result?;
                out.set_pad(if used.pad() == tensor::Pad::Zero {
                    tensor::Pad::Zero
                } else {
                    tensor::Pad::Undefined
                });
                Ok(out)
            })();
            if let Some(copy) = repaired {
                let _ = self.free(copy);
            }
            made
        })();
        if let Some(copy) = longer {
            let _ = self.free(copy);
        }
        result
    }

    pub fn gather_indexed_bf16(
        &mut self,
        input: &crate::bf16::Bf16Tensor,
        indices: &DramTensor,
    ) -> Result<crate::bf16::Bf16Tensor, TensorError> {
        let out = crate::bf16::Bf16Tensor {
            rows: input.rows,
            cols: 1,
            placement: self
                .dram_state()?
                .alloc
                .alloc_slots(input.rows.div_ceil(32), tt_isa::dm::BF16_TILE_SLOT)?,
        };
        let mut desc = crate::graph::OpDesc::placed(
            "gather_indexed bf16",
            [&input.placement, &indices.placement],
            [&out.placement],
        );
        if input.cols > 32 {
            // A tile column after the first reloads the output tile the one before wrote.
            desc.reads.push(crate::graph::Declared::of(&out.placement));
        }
        let result = crate::index::jobs(
            &input.placement,
            indices,
            &out.placement,
            [input.rows, input.cols],
            2,
        )
        .and_then(|jobs| self.submit_jobs(jobs, desc, RESET_BUDGET));
        result?;
        Ok(out)
    }

    /// Rows of `sources` gathered into a new tensor ([`tensor::gather_rows`]):
    /// an embedding's lookup on the card. With [`tensor::gather_pad_zero`], a ragged gather with
    /// no hole reads its padding rows from the kept zero row ([`Session::zero_row`]) whatever its
    /// sources' padding claims, so it is laid out by its shape alone. Its padding is claimed zero
    /// where no row is a hole, its padding rows are (none, or zeroed) and its columns' padding,
    /// moved with each row, is (every source's is, or the columns fill whole tiles), so a product
    /// whose `K` is the gathered rows refills nothing (`docs/learnings/performance-log.md`).
    pub fn gather_rows(
        &mut self,
        sources: &[&DramTensor],
        rows: &[(usize, usize)],
        cols: usize,
    ) -> Result<DramTensor, TensorError> {
        // Fewer output tiles than rows to deal: rows dealt, at least `GATHER_DEAL_ROWS` a unit.
        let tiles = rows.len().div_ceil(32) * cols.div_ceil(32);
        let dealt = rows
            .iter()
            .filter(|&&(k, _)| k != tensor::GATHER_HOLE)
            .count()
            * cols.div_ceil(32)
            / tensor::GATHER_DEAL_ROWS;
        let units = self.spread_for(tiles.max(dealt));
        let holes = rows.iter().any(|&(k, _)| k == tensor::GATHER_HOLE);
        let cols_zero = cols % 32 == 0
            || rows
                .iter()
                .all(|&(k, _)| k == tensor::GATHER_HOLE || sources[k].pad() == tensor::Pad::Zero);
        // The padding rows zeroed by the shape alone, whatever the sources' claims: the gather is
        // laid out alike in every run of a step, as a planned capture needs of its second run (a
        // step's state, a source here, may be claimed zero when its plan pass begins and not
        // after the pass wrote it: `step318_short_conv`, a ragged width). The output is claimed
        // zero only where its columns' padding is too (below).
        let zero_row = match sources.first() {
            Some(t)
                if tensor::gather_pad_zero()
                    && rows.len() % 32 != 0
                    && !holes
                    && !matches!(t.elem, tensor::Elem::Packed(_)) =>
            {
                Some(self.zero_row_uncaptured(cols, t.elem)?)
            }
            _ => None,
        };
        let work = tensor::gather_rows(
            &mut self.dram_state()?.alloc,
            sources,
            rows,
            cols,
            units,
            zero_row.as_ref(),
        )?;
        let out = self.execute_on(work, units, RESET_BUDGET)?;
        let zero = (rows.len() % 32 == 0 || zero_row.is_some()) && !holes && cols_zero;
        out.set_pad(if zero {
            tensor::Pad::Zero
        } else {
            tensor::Pad::Undefined
        });
        Ok(out)
    }

    /// Rows of `src` over rows of `dst`, in place ([`tensor::write_rows`]).
    pub fn write_rows(
        &mut self,
        dst: &DramTensor,
        src: &DramTensor,
        rows: &[(usize, usize)],
    ) -> Result<(), TensorError> {
        self.drop_twin(dst)?;
        let units = self.spread_for(tiles_of(src));
        let jobs = tensor::write_rows(dst, src, rows, units)?;
        // In place, but `dst`'s rows are only written: the rest of it is not moved.
        let desc = crate::graph::OpDesc::new("write_rows", [src], [dst]);
        self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)?;
        if src.pad() != tensor::Pad::Zero {
            dst.set_pad(tensor::Pad::Undefined);
        }
        Ok(())
    }

    /// Runs of rows of `src` over rows of `dst`, in place ([`tensor::write_row_runs`]): `(d, s,
    /// n)` makes `dst` rows `d..d + n` `src` rows `s..s + n`. A short convolution's state
    /// advanced by a step, its window's last rows over the state's own, a face band's rows one
    /// read and one write a face column. Nothing queued for what it refuses.
    pub fn write_row_runs(
        &mut self,
        dst: &DramTensor,
        src: &DramTensor,
        runs: &[(usize, usize, usize)],
    ) -> Result<(), TensorError> {
        use tensor::OpPadding;
        let mut tile_rows: Vec<usize> = runs
            .iter()
            .flat_map(|&(_, s, n)| s / 32..(s + n.max(1) - 1) / 32 + 1)
            .collect();
        tile_rows.sort_unstable();
        tile_rows.dedup();
        let units = self.spread_for(tile_rows.len() * dst.grid()[1]);
        let jobs = tensor::write_row_runs(dst, src, runs, units)?;
        self.drop_twin(dst)?;
        // In place, but `dst`'s rows are only written: the rest of it is not moved.
        let desc = crate::graph::OpDesc::new("write_row_runs", [src], [dst]);
        self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)?;
        dst.set_pad(tensor::RowRunWrite.produces(&[dst, src]));
        Ok(())
    }

    /// A copy of `t` with rows of `value` written over some of its rows: `(d, s)`
    /// puts `value`'s row `s` at row `d` ([`tensor::write_rows`] over a tile copy,
    /// [`Session::copy`]). Burn's `slice_assign` of whole rows, a cache write:
    /// the host builds a few run records for the copy and entries for the
    /// written rows only, and `t` is not written.
    pub fn assign_rows(
        &mut self,
        t: &DramTensor,
        value: &DramTensor,
        rows: &[(usize, usize)],
    ) -> Result<DramTensor, TensorError> {
        let out = self.copy(t)?;
        if let Err(e) = self.write_rows(&out, value, rows) {
            self.free(out)?;
            return Err(e);
        }
        Ok(out)
    }

    /// `values`' row `i` written over `dst`'s row `indices[i]`, in place, the
    /// indices a resident I32 tensor, `[1, n]` or (`column`) `[n, 1]`
    /// ([`crate::index::scatter_rows_jobs`]): no host address, so a trace
    /// replays it with the indices it finds. A repeated index's last row is
    /// written; one outside `0..dst.rows` is `DOMAIN` from the mover, queued as
    /// any list's error.
    pub fn scatter_rows_into(
        &mut self,
        dst: &DramTensor,
        indices: &DramTensor,
        values: &DramTensor,
        column: bool,
    ) -> Result<(), TensorError> {
        self.scatter_rows_into_block(dst, indices, tensor::BlockOperand::whole(values), column)
    }

    /// [`Session::scatter_rows_into`] with the values a block of a resident tensor, read where it
    /// lies (a value head's columns of a projection's row): no copy of them first.
    pub fn scatter_rows_into_block(
        &mut self,
        dst: &DramTensor,
        indices: &DramTensor,
        values: tensor::BlockOperand<'_>,
        column: bool,
    ) -> Result<(), TensorError> {
        self.scatter_rows_with(
            dst,
            indices,
            values,
            column,
            crate::index::Repeats::LastWins,
        )
    }

    /// [`Session::scatter_rows_into`] with a choice of what a repeated index means
    /// ([`crate::index::Repeats`]): `Unordered` runs more than 32 indices on many units, and the
    /// caller answers for any row two of them name.
    pub fn scatter_rows_with(
        &mut self,
        dst: &DramTensor,
        indices: &DramTensor,
        values: tensor::BlockOperand<'_>,
        column: bool,
        repeats: crate::index::Repeats,
    ) -> Result<(), TensorError> {
        let n = if column { indices.rows } else { indices.cols };
        // Batches one after another, each an op of its own over many units, keep the order one op
        // keeps on a unit a tile column (`index::scatter_batches`).
        if column && repeats == crate::index::Repeats::LastWins && indices.cols == 1 {
            let units = self.spread_for(n);
            if crate::index::scatter_batches(n, dst.grid()[1], units) {
                for first in (0..n).step_by(32) {
                    let rows = 32.min(n - first);
                    let at = indices.rows_view(first, rows)?;
                    let block = tensor::BlockOperand {
                        at: [values.at[0] + first, values.at[1]],
                        dims: [rows, values.dims[1]],
                        ..values
                    };
                    self.scatter_rows_with(dst, &at, block, column, repeats)?;
                }
                return Ok(());
            }
        }
        self.drop_twin(dst)?;
        let tiles = values.dims[0].div_ceil(32) * values.dims[1].div_ceil(32);
        let units = self.spread_for(crate::index::scatter_rows_work(dst, n, tiles));
        let jobs = crate::index::scatter_rows_jobs(dst, indices, values, column, repeats, units)?;
        // In place, but `dst`'s rows are only written (`record::SCATTER_ROWS`), never read.
        let desc = crate::graph::OpDesc::new("scatter_rows", [indices, values.tensor], [dst]);
        self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)?;
        if values.tensor.pad() != tensor::Pad::Zero {
            dst.set_pad(tensor::Pad::Undefined);
        }
        Ok(())
    }

    /// One row of `dst` written in place, `dst` row `indices[0]` becoming the `[1, g S]` row that
    /// `values`' `[g, S]` block makes with its rows side by side
    /// ([`crate::index::scatter_row_segments_jobs`]): a decode step's keys or values as a per-head
    /// norm or RoPE leaves them, a head a row, written into a position-major cache's row with no
    /// repack of them first. The same bytes in the same addresses as
    /// [`Session::scatter_rows_into_block`] of that row; no host address, so a trace replays it
    /// with the index it finds. Shapes it does not take are refused by name, nothing queued.
    pub fn scatter_row_segments_into(
        &mut self,
        dst: &DramTensor,
        indices: &DramTensor,
        values: tensor::BlockOperand<'_>,
    ) -> Result<(), TensorError> {
        self.drop_twin(dst)?;
        let units = self.spread_for(crate::index::scatter_row_segments_work(values));
        let jobs = crate::index::scatter_row_segments_jobs(dst, indices, values, units)?;
        // In place, but `dst`'s row is only written (`record::SCATTER_ROWS`), never read. Whole
        // tiles of columns at a row below `dst.rows`: none of `dst`'s padding is written.
        let desc = crate::graph::OpDesc::new("scatter_rows", [indices, values.tensor], [dst]);
        self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)
    }

    /// A copy of `table` with `values`' row `i` at its row `indices[i]`
    /// ([`Session::scatter_rows_into`] over a tile copy, [`Session::copy`]):
    /// Burn's `scatter_nd` with `Assign` over whole rows, a cache write at a
    /// position the card holds. `table` is not written.
    pub fn scatter_rows(
        &mut self,
        table: &DramTensor,
        indices: &DramTensor,
        values: &DramTensor,
        column: bool,
    ) -> Result<DramTensor, TensorError> {
        let out = self.copy(table)?;
        if let Err(e) = self.scatter_rows_into(&out, indices, values, column) {
            self.free(out)?;
            return Err(e);
        }
        Ok(out)
    }

    /// `t` with `value`'s row `i` added to its row `indices[i]`, for every `i` in order, the
    /// indices resident (`[1, n]` I32): Burn's `select_add` along rows, an embedding's gradient,
    /// with no index read by the host. One op ([`tensor::select_add_rows_jobs`]) over a copy of
    /// `t`: each unit takes a group of its tile columns and, index by index, selects the row,
    /// adds the value's row and writes the sum back, each read after the last write, so a row
    /// named twice takes its additions in index order (Flex's loop, bit for bit). The indices
    /// are first laid out as a column (a repack). An index outside `t`'s rows is the row
    /// select's `DOMAIN` error.
    pub fn select_add_rows(
        &mut self,
        t: &DramTensor,
        indices: &DramTensor,
        value: &DramTensor,
    ) -> Result<DramTensor, TensorError> {
        indices.expect("resident select-add indices", tensor::Elem::I32)?;
        let n = indices.cols;
        if indices.rows != 1 || value.rows != n || value.cols != t.cols || value.elem != t.elem {
            return Err(TensorError::Shape(format!(
                "[{}, {n}] indices and a [{}, {}] value for a [{}, {}] tensor",
                indices.rows, value.rows, value.cols, t.rows, t.cols
            )));
        }
        let out = self.copy(t)?;
        if n == 0 {
            return Ok(out);
        }
        let at: Vec<[usize; 2]> = (0..n).map(|j| [0, j]).collect();
        let column = self.repack(indices, &at, [n, 1])?;
        let bits: Vec<u32> = (0..n as u32).collect();
        let positions = self.metadata(&bits, [n, 1], tensor::Elem::I32)?;
        let units = self.spread_for(t.grid()[1]);
        // `out` in place: each row selected, added to and written back.
        let desc = crate::graph::OpDesc::new(
            "select_add_rows",
            [&out, &column, &positions, value],
            [&out],
        );
        let done = tensor::select_add_rows_jobs(&out, &column, &positions, value, units)
            .and_then(|jobs| self.submit_jobs_on(jobs, desc, units, RESET_BUDGET));
        self.free(column)?;
        self.free(positions)?;
        if let Err(e) = done {
            self.free(out)?;
            return Err(e);
        }
        // Rows written whole: the copy's padding as it was.
        Ok(out)
    }

    /// `t` with `value`'s row `i` added to its row `indices[i]`, for every `i`
    /// in order -- Burn's `select_add` along rows, an embedding's gradient --
    /// on the card, in a new tensor. Only the rows the indices touch are
    /// computed: they are gathered ([`tensor::gather_rows`]); round `r` adds
    /// each one's `r`-th occurrence in `value` (or a `-0` row, which adds
    /// nothing, where it has fewer), so each row's additions are made in
    /// `indices` order, as Flex makes them; and the rows are written over a
    /// tile copy of `t` ([`tensor::write_rows`]). The work grows with the
    /// indices and the most any row repeats, not with `t`'s rows beyond one
    /// copy.
    pub fn rows_add(
        &mut self,
        t: &DramTensor,
        indices: &[usize],
        value: &DramTensor,
    ) -> Result<DramTensor, TensorError> {
        let cols = t.cols;
        if value.rows != indices.len() || value.cols != cols {
            return Err(TensorError::Shape(format!(
                "{} indices and a [{}, {}] value for a [{}, {cols}] tensor",
                indices.len(),
                value.rows,
                value.cols,
                t.rows
            )));
        }
        if let Some(&i) = indices.iter().find(|&&i| i >= t.rows) {
            return Err(TensorError::Shape(format!(
                "index {i} into a tensor of {} rows",
                t.rows
            )));
        }
        // The touched rows, in order of first use, and each one's occurrences.
        let mut slot_of = std::collections::HashMap::new();
        let mut occurrences: Vec<Vec<usize>> = Vec::new();
        let mut touched = Vec::new();
        for (i, &r) in indices.iter().enumerate() {
            let k = *slot_of.entry(r).or_insert_with(|| {
                touched.push(r);
                occurrences.push(Vec::new());
                touched.len() - 1
            });
            occurrences[k].push(i);
        }
        let rounds = occurrences.iter().map(Vec::len).max().unwrap_or(0);
        let zero = self.upload(&vec![-0.0; cols], 1, cols)?;
        let rows: Vec<(usize, usize)> = touched.iter().map(|&r| (0, r)).collect();
        let mut acc = self.gather_rows(&[t], &rows, cols)?;
        let add = tensor::Eltwise {
            kind: crate::kind::ADD,
            scalar: 0.0,
            scalar2: 0.0,
        };
        for round in 0..rounds {
            let rows: Vec<(usize, usize)> = occurrences
                .iter()
                .map(|o| o.get(round).map_or((1, 0), |&i| (0, i)))
                .collect();
            let addend = self.gather_rows(&[value, &zero], &rows, cols)?;
            let next = self.eltwise(add, &acc, Some(&addend))?;
            self.free(addend)?;
            self.free(std::mem::replace(&mut acc, next))?;
        }
        self.free(zero)?;
        let out = self.copy(t)?;
        let rows: Vec<(usize, usize)> = touched.iter().enumerate().map(|(k, &r)| (r, k)).collect();
        let written = self.write_rows(&out, &acc, &rows);
        self.free(acc)?;
        written?;
        Ok(out)
    }
}
