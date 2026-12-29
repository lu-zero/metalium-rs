//! Zeroing the padding an op needs clean, and making its operands meet a consumer's needs.

use tt_device::Transport;

use super::movement::fill_pad_desc;
use crate::session::probes::REPAIR_VIEWS_IN_PLACE;
use crate::session::submit::tiles_of;
use crate::session::{Session, RESET_BUDGET};
use crate::tensor::{self, DramTensor, TensorError};

impl<T: Transport> Session<T> {
    /// Make `t`'s padding what an op needs (`tensor::PadNeed`): nothing when
    /// it already is, or when `t` has no ragged edge; otherwise its edge tiles
    /// refilled ([`tensor::fill_pad`]). In place when `t` owns its slots; a
    /// view shares its parent's, so it is copied first, and the copy --
    /// returned, for the caller to use instead and free -- is filled.
    ///
    /// In-place fills write zeros only, so no view of `t` that claims zero
    /// padding is ever made wrong by one.
    pub(in crate::session) fn meet(
        &mut self,
        t: &DramTensor,
        need: tensor::PadNeed,
    ) -> Result<Option<DramTensor>, TensorError> {
        use tensor::{Pad, PadNeed};
        if need == PadNeed::Any || t.pad() == Pad::Zero {
            return Ok(None);
        }
        if let tensor::Elem::Packed(format) = t.elem {
            return self.zero_packed_padding(t, format).map(Some);
        }
        let units = self.spread_for(tiles_of(t));
        if t.placement.owned() || REPAIR_VIEWS_IN_PLACE.load(std::sync::atomic::Ordering::Relaxed) {
            // A write in place like any other: a packed twin is dropped.
            self.drop_twin(t)?;
            let jobs = tensor::fill_pad(t, 0.0, units)?;
            let desc = fill_pad_desc(t);
            self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)?;
            t.set_pad(Pad::Zero);
            return Ok(None);
        }
        let copy = self.copy(t)?;
        let filled = tensor::fill_pad(&copy, 0.0, units)
            .and_then(|jobs| self.submit_jobs_on(jobs, fill_pad_desc(&copy), units, RESET_BUDGET));
        if let Err(e) = filled {
            let _ = self.free(copy);
            return Err(e);
        }
        copy.set_pad(Pad::Zero);
        Ok(Some(copy))
    }

    /// A copy of the packed tensor `t` (of `format`) whose padding is zero, for an op that reads
    /// it: a BF16 tensor's datums copied bit for bit with zero around them
    /// (`crate::bf16::repack_padded`). A BFP tensor's padding is zero by construction
    /// ([`DramTensor::from_bfp`]); any other packed tensor whose padding is not known zero is
    /// refused.
    fn zero_packed_padding(
        &mut self,
        t: &DramTensor,
        format: tt_isa::format::TileFormat,
    ) -> Result<DramTensor, TensorError> {
        let Some(bf16) = t.as_bf16() else {
            return Err(TensorError::Shape(format!(
                "a packed {format:?} operand whose padding is not known to be zero"
            )));
        };
        let (rows, cols) = (t.rows, t.cols);
        let sources: Vec<Option<[usize; 2]>> = (0..rows)
            .flat_map(|r| (0..cols).map(move |c| Some([r, c])))
            .collect();
        let zeroed = self.repack_bf16_padded(&bf16, &sources, [rows, cols], 0)?;
        Ok(DramTensor::from_bf16(zeroed, tensor::Pad::Zero))
    }

    /// The blocks of `t` gathered by rows into a new tensor, a block per whole
    /// tile rows with zero tail rows, and the blocks' places in it -- if each
    /// block (of `extent(block)` elements, read transposed or not) is whole rows
    /// of `t`. Blocks at the same place share theirs. `None` otherwise.
    pub(super) fn rows_padded(
        &mut self,
        t: &DramTensor,
        blocks: &[tensor::Block],
        extent: impl Fn(&tensor::Block) -> [usize; 2],
        zero_tails: bool,
    ) -> Result<Option<(DramTensor, Vec<tensor::Block>)>, TensorError> {
        let whole_rows = blocks.iter().all(|b| {
            let [r, c] = extent(b);
            b.at[1] == 0 && c == t.cols && b.at[0] + r <= t.rows
        });
        if !whole_rows || blocks.is_empty() {
            return Ok(None);
        }
        // `(first row, rows, place)` of each distinct block.
        let mut places: Vec<(usize, usize, usize)> = Vec::new();
        let mut at = Vec::with_capacity(blocks.len());
        let mut rows = Vec::new();
        for b in blocks {
            let r = extent(b)[0];
            let first = match places.iter().find(|p| (p.0, p.1) == (b.at[0], r)) {
                Some(p) => p.2,
                None => {
                    let first = rows.len();
                    places.push((b.at[0], r, first));
                    let padded = r.div_ceil(32) * 32;
                    let tail = if zero_tails {
                        (1, 0)
                    } else {
                        (tensor::GATHER_HOLE, 0)
                    };
                    rows.extend((0..padded).map(|i| if i < r { (0, b.at[0] + i) } else { tail }));
                    first
                }
            };
            at.push(tensor::Block {
                at: [first, 0],
                transposed: b.transposed,
            });
        }
        let gathered = if zero_tails {
            let zero = self.zero_row(t.cols, t.elem)?;
            self.gather_rows(&[t, &zero], &rows, t.cols)?
        } else {
            self.gather_rows(&[t], &rows, t.cols)?
        };
        Ok(Some((gathered, at)))
    }

    /// A `[1, cols]` row of zero `elem` datums, with zero padding (`metadata` fills each
    /// tile before writing it), for a row gather's tail rows to read; works on ttsim,
    /// unlike the XMOV zero fill. Made once per width and datum kind and kept as long as
    /// GDDR is: nothing writes it, and each one made per use was a `metadata` write an op
    /// (34 us of every replayed SmolLM2 layer's attention,
    /// twice). The caller must not free it.
    fn zero_row(&mut self, cols: usize, elem: tensor::Elem) -> Result<DramTensor, TensorError> {
        let serial = self.capture.as_ref().map(|c| c.serial);
        let dram = self.dram_state()?;
        // A capture's own constants serve it alone: those of a capture no longer in progress go.
        dram.capture_zero_rows.retain(|r| Some(r.0) == serial);
        let kept = dram.zero_rows.iter().map(|(c, e, z)| (*c, *e, z));
        let mine = dram
            .capture_zero_rows
            .iter()
            .map(|(_, c, e, z)| (*c, *e, z));
        if let Some((_, _, z)) = kept.chain(mine).find(|&(c, e, _)| (c, e) == (cols, elem)) {
            return Ok(z.clone());
        }
        let z = self.metadata(&vec![0; cols], [1, cols], elem)?;
        let dram = self.dram_state()?;
        match serial {
            Some(serial) => dram.capture_zero_rows.push((serial, cols, elem, z.clone())),
            None => dram.zero_rows.push((cols, elem, z.clone())),
        }
        Ok(z)
    }

    /// [`Session::zero_row`], made outside a capture in progress ([`Session::paused_as`], data
    /// movement alone) when it is not kept yet, so no replay writes it again: a row gather's
    /// zeroed padding ([`Session::gather_rows`]) adds no entry to a trace.
    pub(super) fn zero_row_uncaptured(
        &mut self,
        cols: usize,
        elem: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        let kept = self
            .dram_state()?
            .zero_rows
            .iter()
            .any(|(c, e, _)| (*c, *e) == (cols, elem));
        match &self.capture {
            Some(_) if !kept => self.paused_as(true, |s| s.zero_row(cols, elem))?,
            _ => self.zero_row(cols, elem),
        }
    }
}
