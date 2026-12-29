//! Packed copies of one-row operands, kept beside them for the products that read them (`tensor::row_twins`).

use tt_device::Transport;

use super::{Session, PACKED_A_K_TILES, RESET_BUDGET};
use crate::matmul::{Fidelity, SrcRoute};
use crate::tensor::{self, DramTensor, TensorError};
use crate::trace;

impl<T: Transport> Session<T> {
    /// Whether a product of a few rows, measured fastest in one-tile-row blocks, reads its `A` from
    /// a stack of those rows ([`tensor::stack_rows`]) made first.
    pub(super) fn stack_for(
        &self,
        a: &DramTensor,
        a_transposed: bool,
        mkn: [usize; 3],
        b_transposed: bool,
        (route, fidelity): (SrcRoute, Fidelity),
        units: usize,
    ) -> bool {
        let q = tensor::ThinQuestion::of(mkn, [a_transposed, b_transposed], route, fidelity, units);
        let Some(q) = q.filter(|_| self.stacked_a) else {
            return false;
        };
        let block = match (self.block_stream, self.reuse) {
            (tensor::BlockStream::Fixed(b), tensor::Reuse::Off | tensor::Reuse::Auto)
                if b[0] == 1 =>
            {
                Some(b)
            }
            (tensor::BlockStream::Measured, _) => {
                match tensor::thin_measured_choice(&q).flatten() {
                    Some(tensor::ThinChoice::Block(b)) => Some(b),
                    _ => None,
                }
            }
            _ => None,
        };
        !a_transposed
            && a.elem == tensor::Elem::BF16
            && a.cols % 32 == 0
            && tensor::stack_height(a.rows).is_some()
            && block.is_some_and(|block| {
                // As the product then plans it ([`tensor::matmul_dram_prefetching_into`]): the block
                // may not fit, or be all of `K`.
                let mode = tensor::BlockStream::Fixed(block);
                tensor::block_stream_choice(mode, q.tiles, units, f64::INFINITY, route, fidelity)
                    .is_some_and(|c| tensor::stacks(c.tiles[1]))
            })
    }

    /// `t`'s packed twin, if it has one and twins are on ([`Session::set_packed_twins`]).
    pub fn packed_twin(&self, t: &DramTensor) -> Option<&DramTensor> {
        if !self.packed_twins_on {
            return None;
        }
        self.twins
            .iter()
            .find(|(p, _)| *p == *t.placement && t.rows == 1)
            .map(|(_, twin)| twin)
    }

    /// `t`'s stack ([`tensor::stack_rows`]), if the op that made it wrote one.
    pub(super) fn stacked_twin(&self, t: &DramTensor) -> Option<&DramTensor> {
        let on = self.packed_twins_on && self.stacked_a && t.rows > 1;
        let own = |(p, twin): &&(tensor::Slots, DramTensor)| {
            on && *p == *t.placement && tensor::twin_stacks(twin)
        };
        self.twins.iter().find(own).map(|(_, twin)| twin)
    }

    /// A twin for a `[rows, cols]` element-wise result of `elem`, when one is made.
    pub(super) fn new_twin(
        &mut self,
        rows: usize,
        cols: usize,
        elem: tensor::Elem,
    ) -> Result<Option<DramTensor>, TensorError> {
        // A few rows' stack, for a BF16 result a product may read ([`tensor::stack_rows`]).
        if let Some(height) = tensor::stack_height(rows).filter(|_| {
            self.packed_twins_on
                && self.stacked_a
                && elem == tensor::Elem::BF16
                && cols % 32 == 0
                && cols / 32 >= PACKED_A_K_TILES
        }) {
            let alloc = &mut self.dram_state()?.alloc;
            return tensor::stack_tensor(alloc, cols / 32, height).map(Some);
        }
        if !(self.packed_twins_on
            && rows == 1
            && cols % 32 == 0
            && cols / 32 >= PACKED_A_K_TILES
            && matches!(elem, tensor::Elem::F32 | tensor::Elem::BF16))
        {
            return Ok(None);
        }
        // A BF16 row's twin as `tensor::pack_row` lays one: BF16 face rows in FP32-sized slots,
        // which a product's packed `A` reads (roadmap W1).
        let twin = tensor::packed_row_tensor(&mut self.dram_state()?.alloc, cols / 32, elem)?;
        Ok(Some(twin))
    }

    /// Keep `twin`, if one was made, as `out`'s.
    pub(super) fn keep_twin(&mut self, out: &DramTensor, twin: Option<DramTensor>) {
        self.twins
            .extend(twin.map(|twin| ((*out.placement).clone(), twin)));
    }

    /// In a capture, `a`'s packed row (a product's one-row `A`, F32 or BF16,
    /// whole tiles, an allocation of its own) made once outside the capture and kept as `a`'s
    /// twin ([`Session::paused`]: no replay packs it), where the capture neither made `a` nor wrote
    /// it so far: a constant (a weight-like row, the Inkling residual mix's query), or an input
    /// the host writes between replays (its twin is then packed again before the next replay,
    /// [`Session::refresh_twins`]). A later in-place write of `a` in the same capture fails the
    /// capture ([`Session::drop_twin`]). `None` where the knob, twins or the capture say no.
    pub(super) fn constant_twin(
        &mut self,
        a: &DramTensor,
        units: usize,
        budget: u64,
    ) -> Result<Option<DramTensor>, TensorError> {
        let Some(c) = self.capture.as_ref() else {
            return Ok(None);
        };
        let made_or_written = c
            .written
            .iter()
            .chain(self.dram.as_ref().map_or(&[][..], |d| d.alloc.logged()))
            .any(|p| p.same_allocation(&a.placement));
        if !(tensor::row_twins()
            && self.packed_twins_on
            && !made_or_written
            && a.placement.owned()
            && a.rows == 1
            && a.cols % 32 == 0
            && a.cols / 32 >= PACKED_A_K_TILES
            && matches!(a.elem, tensor::Elem::F32 | tensor::Elem::BF16))
        {
            return Ok(None);
        }
        // Data movement alone (`tensor::pack_row`): no tile state to set again after it.
        let packed = self.paused_as(true, |s| {
            let work = tensor::pack_row(&mut s.dram_state()?.alloc, a, units)?;
            s.execute_on(work, units, budget)
        })??;
        self.twins.push(((*a.placement).clone(), packed.clone()));
        self.constant_twins.push((a.downgrade(), packed.clone()));
        Ok(Some(packed))
    }

    /// Each constant's twin left stale by an in-place write ([`Session::drop_twin`]) packed again
    /// from its operand's new row, into the same tensor a trace reads, and kept as its twin once
    /// more: queued before a replay or a capture, after the write.
    pub(super) fn refresh_twins(&mut self) -> Result<(), TensorError> {
        // Those a capture writes: each replay may have written the operand.
        let mut volatile = std::mem::take(&mut self.volatile_twins);
        volatile.retain(|(_, twin)| self.traces.values().any(|tr| tr.holds(&twin.placement)));
        for (src, twin) in &volatile {
            // Its operand dropped, and not given back yet: nothing reads the twin.
            let Some(src) = src.upgrade() else { continue };
            let src = &src;
            let units = self.spread_for(src.cols / 32).max(1);
            let work = tensor::pack_row_into(src, twin, units)?;
            let refreshed = self.submit_jobs_on(work.jobs, work.desc, units, RESET_BUDGET);
            if let Err(e) = refreshed {
                self.volatile_twins.append(&mut volatile);
                return Err(e);
            }
        }
        self.volatile_twins.append(&mut volatile);
        while let Some((weak, twin)) = self.stale_twins.pop() {
            let Some(src) = weak.upgrade() else { continue };
            let units = self.spread_for(src.cols / 32).max(1);
            let work = tensor::pack_row_into(&src, &twin, units)?;
            let refreshed = self.submit_jobs_on(work.jobs, work.desc, units, RESET_BUDGET);
            if let Err(e) = refreshed {
                self.stale_twins.push((weak, twin));
                return Err(e);
            }
            self.twins.push(((*src.placement).clone(), twin.clone()));
            self.constant_twins.push((weak, twin));
        }
        Ok(())
    }

    /// `t` is about to be written in place: its twin no longer holds its row, and a capture
    /// reads it ahead of no product ([`trace::Capture::written`]). A constant's twin
    /// ([`Session::constant_twin`]) that a trace holds is kept, stale, until
    /// [`Session::refresh_twins`] packs the new row into it; one a capture writes is packed again
    /// before every replay, unless that capture read it itself, which fails it (its replays would
    /// read the row as it was before the write).
    ///
    /// [`trace::Capture::written`]: crate::trace::Capture::written
    pub(crate) fn drop_twin(&mut self, t: &DramTensor) -> Result<(), TensorError> {
        self.note_written(t);
        // A write through a view ([`DramTensor::cols_view`]) changes its parent's row too.
        while let Some(i) = self.twins.iter().position(|(p, _)| {
            *p == *t.placement || (p.same_allocation(&t.placement) && p.same_serial(&t.placement))
        }) {
            let (_, twin) = self.twins.swap_remove(i);
            if let Some(k) = self
                .constant_twins
                .iter()
                .position(|(_, c)| c.placement == twin.placement)
            {
                let (src, twin) = self.constant_twins.swap_remove(k);
                let read_here = self.capture_twins.contains(&*twin.placement);
                if self.capture.is_some() && !read_here {
                    // An earlier trace's constant that this capture writes: each replay may write
                    // it, so the twin is packed again before every replay.
                    self.volatile_twins.push((src, twin));
                    continue;
                }
                if let Some(c) = self.capture.as_mut() {
                    c.failed.get_or_insert_with(|| {
                        trace::CaptureFailure::Other(format!(
                            "a [{}, {}] operand whose packed twin was made once as a constant's \
                             is written in place in the capture (the old path packs it at \
                             each product)",
                            t.rows, t.cols
                        ))
                    });
                } else if self.traces.values().any(|tr| tr.holds(&twin.placement)) {
                    self.stale_twins.push((src, twin));
                    continue;
                }
                self.free(twin)?;
                continue;
            }
            self.free(twin)?;
        }
        Ok(())
    }

    /// In a capture, `t` is written in place ([`trace::Capture::written`]).
    ///
    /// [`trace::Capture::written`]: crate::trace::Capture::written
    fn note_written(&mut self, t: &DramTensor) {
        if let Some(c) = self.capture.as_mut() {
            if !c.written.iter().any(|p| p.same_allocation(&t.placement)) {
                c.written.push((*t.placement).clone());
            }
        }
    }

    /// The tiles of a product's first `units` units, where it shares its reads
    /// ([`Session::set_operand_reuse`]) and the movers may copy from each other's arena; empty
    /// otherwise.
    pub(super) fn reuse_tiles(&self, units: usize) -> Vec<(u8, u8)> {
        if self.reuse == tensor::Reuse::Off || self.l1_writes.reads.is_empty() {
            return Vec::new();
        }
        self.units[..units.min(self.units.len())]
            .iter()
            .map(|u| (u.tile.x(), u.tile.y()))
            .collect()
    }
}
