//! Reductions, norms, softmax, top-k, pooling and sorts.

use crate::error::TtError;
#[cfg(doc)]
use crate::server::Engine;
use crate::server::{BufferId, DramBuffers, SortedBuffers};
use tt_kernels::session::Session;
use tt_kernels::tensor::Elem;

impl DramBuffers {
    pub fn pool_bf16<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        windows: &[Vec<[usize; 2]>],
        divisors: &[usize],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let input = self
            .bf16
            .get(&a)
            .ok_or_else(|| TtError::Device(format!("no BF16 buffer {a}")))?;
        let out = s
            .bf16_pool_windows(input, windows, divisors, dims)
            .map_err(TtError::from)?;
        Ok(self.insert(out))
    }

    pub fn sum_rows<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let ta = self.get(a)?.clone();
        let c = s.sum_rows(&ta).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn reduce<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        op: tt_kernels::sfpu::reduce::ReduceOp,
        axis: tt_kernels::sfpu::reduce::Axis,
        then: tt_kernels::tensor::ReduceThen,
        reorder: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let ta = self.get(a)?.clone();
        let c = s
            .reduce_in(&ta, op, axis, then, reorder)
            .map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn rms<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        eps: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let ta = self.get(a)?.clone();
        let c = s.rms(&ta, eps).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn l2_clip<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        eps: f32,
        scale: f32,
        cap: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let ta = self.get(a)?.clone();
        let c = s.l2_clip(&ta, eps, scale, cap).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn softmax_rows<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        x: BufferId,
        mask: BufferId,
        scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (tx, tm) = (self.get(x)?.clone(), self.get(mask)?.clone());
        let c = s.softmax_rows(&tx, &tm, scale).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn softmax_short<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        x: BufferId,
        scale: Option<f32>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let tx = self.get(x)?.clone();
        let c = s.softmax_short(&tx, scale).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn pick_normalize<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        x: BufferId,
        ids: BufferId,
        eps: Option<f32>,
        scale: Option<f32>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (tx, ti) = (self.get(x)?.clone(), self.get(ids)?.clone());
        let c = s
            .pick_normalize(&tx, &ti, eps, scale)
            .map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn top_k_pick_normalize<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        select: BufferId,
        source: BufferId,
        k: usize,
        eps: Option<f32>,
        scale: Option<f32>,
    ) -> Result<[(BufferId, [usize; 2]); 2], TtError> {
        let (ts, tx) = (self.get(select)?.clone(), self.get(source)?.clone());
        let (ids, w) = s
            .top_k_pick_normalize(&ts, &tx, k, eps, scale)
            .map_err(TtError::from)?;
        Ok([self.insert(ids), self.insert(w)])
    }

    pub fn sum_products<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        w: BufferId,
        x: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (tw, tx) = (self.get(w)?.clone(), self.get(x)?.clone());
        let c = s.sum_products_columns(&tw, &tx).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn rms_norm<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        gamma: Option<BufferId>,
        eps: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rms_norm_as(s, a, gamma, eps, Elem::F32)
    }

    /// [`DramBuffers::rms_norm`] with its result as `out` (`Session::rms_norm_as`): BF16 rounds
    /// the F32 norm once before its pack.
    pub fn rms_norm_as<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        gamma: Option<BufferId>,
        eps: f32,
        out: Elem,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let ta = self.get(a)?.clone();
        let tg = match gamma {
            Some(g) => Some(self.get(g)?.clone()),
            None => None,
        };
        let c = s
            .rms_norm_as(&ta, tg.as_ref(), eps, out)
            .map_err(TtError::from)?;
        Ok(self.insert_any(c))
    }

    /// A grouped RMSNorm (`Session::rms_norm_grouped_as`).
    pub fn rms_norm_grouped<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        gamma: Option<BufferId>,
        group: usize,
        eps: f32,
        out: Elem,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let ta = self.get(a)?.clone();
        let tg = match gamma {
            Some(g) => Some(self.get(g)?.clone()),
            None => None,
        };
        let c = s
            .rms_norm_grouped_as(&ta, tg.as_ref(), group, eps, out)
            .map_err(TtError::from)?;
        Ok(self.insert_any(c))
    }

    /// A grouped RMSNorm over each group's block of `src` (`Session::rms_norm_grouped_blocks_as`).
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_blocks<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        src: BufferId,
        rows: usize,
        width: usize,
        at: &[[usize; 2]],
        gamma: Option<BufferId>,
        eps: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let ta = self.get(src)?.clone();
        let tg = match gamma {
            Some(g) => Some(self.get(g)?.clone()),
            None => None,
        };
        let c = s
            .rms_norm_grouped_blocks_as(&ta, rows, width, at, tg.as_ref(), eps, Elem::F32)
            .map_err(TtError::from)?;
        Ok(self.insert_any(c))
    }

    pub fn argmax_row<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let ta = self.get(a)?.clone();
        let c = s.argmax_row(&ta).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    /// The choice among a row's argmax partials side by side
    /// (`tt_kernels::session::Session::argmax_of_partials`): tensor parallelism's greedy pick
    /// over each card's part of a row.
    pub fn argmax_of_partials<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        partials: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let tp = self.get(partials)?.clone();
        let c = s.argmax_of_partials(&tp).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn top_k_ids<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        k: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let ta = self.get(a)?.clone();
        let c = s.top_k_ids(&ta, k).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn top_k_pairs<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        of_pairs: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let ta = self.get(a)?.clone();
        let c = s.top_k_pairs(&ta, of_pairs).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn top_k_candidates<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let ta = self.get(a)?.clone();
        let c = s.top_k_candidates(&ta).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn leave_out<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        limits: BufferId,
        k: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (ta, tl) = (self.get(a)?.clone(), self.get(limits)?.clone());
        let c = s.leave_out(&ta, &tl, k).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn wide_top_k_ids<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        limits: BufferId,
        k: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (ta, tl) = (self.get(a)?.clone(), self.get(limits)?.clone());
        let c = s.wide_top_k_ids(&ta, &tl, k, 0).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    pub fn scan<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        op: tt_kernels::sfpu::scan::ScanOp,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let ta = self.get(a)?.clone();
        let c = s.scan(&ta, op).map_err(TtError::from)?;
        Ok(self.insert(c))
    }

    /// [`Engine::sort_planes`], for engines that serve these buffers.
    pub fn sort_planes<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BufferId,
        spec: tt_kernels::sfpu::sort::Spec,
    ) -> Result<SortedBuffers, TtError> {
        let planes = self.get(a)?.clone();
        let sorted = s.sort_planes(&planes, spec).map_err(TtError::from)?;
        Ok(SortedBuffers {
            keys: self.insert(sorted.keys),
            indices: sorted.indices.map(|t| self.insert(t)),
        })
    }
}
