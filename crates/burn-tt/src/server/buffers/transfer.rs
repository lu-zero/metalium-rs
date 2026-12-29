//! Uploads, downloads and casts.

use crate::error::TtError;
#[cfg(doc)]
use crate::server::Engine;
use crate::server::{BlockArg, BufferId, DramBuffers};
use tt_kernels::session::Session;
use tt_kernels::tensor::Elem;

impl DramBuffers {
    pub fn upload_bf16<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        bits: &[u16],
        rows: usize,
        cols: usize,
    ) -> Result<BufferId, TtError> {
        let t = s.upload_bf16(bits, rows, cols).map_err(TtError::from)?;
        Ok(self.insert_bf16(t).0)
    }

    pub fn download_bf16<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        id: BufferId,
    ) -> Result<Vec<u16>, TtError> {
        let t = self
            .bf16
            .get(&id)
            .ok_or_else(|| TtError::Device(format!("no BF16 buffer {id}")))?;
        s.download_bf16(t).map_err(TtError::from)
    }

    /// [`DramBuffers::cast_float`] of a block of `a`'s buffer (`Session::cast_block`).
    pub fn cast_block<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        a: BlockArg,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let t = self.operand(a.id)?;
        let to = if bf16 { Elem::BF16 } else { Elem::F32 };
        let block = tt_kernels::tensor::BlockOperand {
            tensor: &t,
            at: a.at,
            dims: a.dims,
        };
        let made = s.cast_block(block, to).map_err(TtError::from)?;
        Ok(self.insert_any(made))
    }

    pub fn cast_float<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        id: BufferId,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Some(r) = self.per_half(s, id, |b, s, i| b.cast_float(s, i, bf16)) {
            return r;
        }
        if bf16 {
            let t = s.bf16_from_f32(self.get(id)?).map_err(TtError::from)?;
            Ok(self.insert_bf16(t))
        } else {
            let t = self
                .bf16
                .get(&id)
                .ok_or_else(|| TtError::Device(format!("no BF16 buffer {id}")))?;
            let t = s.bf16_to_f32(t).map_err(TtError::from)?;
            Ok(self.insert(t))
        }
    }

    pub fn cast_bfp<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        id: BufferId,
        format: Option<tt_kernels::bfp::BfpFormat>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Some(r) = self.per_half(s, id, |b, s, i| b.cast_bfp(s, i, format)) {
            return r;
        }
        let error = |e: tt_kernels::tensor::TensorError| TtError::from(e);
        if let Some(format) = format {
            let t = s.store_bfp(self.get(id)?, format).map_err(error)?;
            Ok(self.insert(t))
        } else {
            let t = self.bfp(id)?;
            let t = s.bfp_to_f32(&t).map_err(error)?;
            Ok(self.insert(t))
        }
    }

    pub fn cast_bf16_storage<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        id: BufferId,
        store: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Some(r) = self.per_half(s, id, |b, s, i| b.cast_bf16_storage(s, i, store)) {
            return r;
        }
        let t = self.get(id)?;
        let out = if store {
            s.store_bf16(t)
        } else {
            s.widen_bf16(t)
        }
        .map_err(TtError::from)?;
        Ok(self.insert(out))
    }

    pub fn upload<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        values: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<BufferId, TtError> {
        let t = s.upload(values, rows, cols).map_err(TtError::from)?;
        self.next += 1;
        self.live.insert(self.next, t);
        Ok(self.next)
    }

    /// [`DramBuffers::upload_bfp`] of the `[rows, cols]` block at column `col0` of a wider
    /// row-major matrix whose rows are `stride` values apart (`Session::upload_bfp_part`).
    #[allow(clippy::too_many_arguments)]
    pub fn upload_bfp_part<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        values: &[f32],
        stride_col0: [usize; 2],
        rows: usize,
        cols: usize,
        format: tt_kernels::bfp::BfpFormat,
    ) -> Result<BufferId, TtError> {
        let t = s
            .upload_bfp_part(values, stride_col0, rows, cols, format)
            .map_err(TtError::from)?;
        Ok(self.insert(t).0)
    }

    pub fn upload_bfp_source<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        source: &dyn tt_kernels::source::RowSource,
        format: tt_kernels::bfp::BfpFormat,
    ) -> Result<BufferId, TtError> {
        let t = s.upload_bfp_source(source, format).map_err(TtError::from)?;
        Ok(self.insert(t).0)
    }

    pub fn upload_bfp<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        values: &[f32],
        rows: usize,
        cols: usize,
        format: tt_kernels::bfp::BfpFormat,
    ) -> Result<BufferId, TtError> {
        let t = s
            .upload_bfp(values, rows, cols, format)
            .map_err(TtError::from)?;
        Ok(self.insert(t).0)
    }

    pub fn metadata<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        bits: &[u32],
        dims: [usize; 2],
        elem: Elem,
    ) -> Result<BufferId, TtError> {
        let t = s.metadata(bits, dims, elem).map_err(TtError::from)?;
        Ok(self.insert(t).0)
    }

    pub fn download<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        id: BufferId,
    ) -> Result<Vec<f32>, TtError> {
        // A BF16 buffer (a trace's BF16 output among them) widened exactly: each value one it was.
        if let Some(t) = self.bf16.get(&id) {
            let bits = s.download_bf16(t).map_err(TtError::from)?;
            return Ok(bits
                .into_iter()
                .map(|b| f32::from_bits(u32::from(b) << 16))
                .collect());
        }
        if let Ok(t) = self.bfp(id) {
            return s.download_bfp(&t).map_err(TtError::from);
        }
        let t = self.get(id)?;
        s.download(t).map_err(TtError::from)
    }

    pub fn upload_bits<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        bits: &[u32],
        rows: usize,
        cols: usize,
        elem: Elem,
    ) -> Result<BufferId, TtError> {
        let t = s
            .upload_bits(bits, rows, cols, elem)
            .map_err(TtError::from)?;
        self.next += 1;
        self.live.insert(self.next, t);
        Ok(self.next)
    }

    pub fn download_bits<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        id: BufferId,
    ) -> Result<Vec<u32>, TtError> {
        let t = self.get(id)?;
        s.download_bits(t).map_err(TtError::from)
    }

    pub fn zeros<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        dims: [usize; 2],
        elem: Elem,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if bf16 {
            let out = s.zeros_bf16(dims).map_err(TtError::from)?;
            Ok(self.insert_bf16(out))
        } else {
            let count = dims[0]
                .checked_mul(dims[1])
                .ok_or_else(|| TtError::Device("zero shape overflow".into()))?;
            let out = s
                .metadata(&vec![0; count], dims, elem)
                .map_err(TtError::from)?;
            Ok(self.insert(out))
        }
    }

    /// [`Engine::random_dram`], for engines that serve these buffers.
    pub fn random<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        dims: [usize; 2],
        draw: crate::random::Draw,
        base: u64,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        use crate::random::Draw;
        use tt_kernels::prng::{role, Output};
        let drawn = match draw {
            Draw::Unit => s.random_tiles(dims, Output::Unit, base, role::UNIT),
            Draw::Uniform(lo, hi) => s.random_uniform(dims, base, lo, hi),
            Draw::Bernoulli { p, int } => s.random_bernoulli(dims, base, p, int),
            Draw::Normal {
                mean,
                std,
                int: false,
            } => s.random_normal(dims, base, mean, std),
            Draw::Normal {
                mean,
                std,
                int: true,
            } => s.random_normal_int(dims, base, mean, std),
            Draw::IntRange(lo, hi) => s.random_int_range(dims, base, lo, hi),
            Draw::IntWords => s.random_int_words(dims, base),
        }
        .map_err(TtError::from)?;
        Ok(self.insert(drawn))
    }

    /// FP16 storage shares the raw two-byte `bf16` map, since movement and views
    /// never look at the element format; only these conversions do.
    pub fn cast_f16<T: tt_device::Transport>(
        &mut self,
        s: &mut Session<T>,
        id: BufferId,
        to_f16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let error = |e: tt_kernels::tensor::TensorError| TtError::from(e);
        if to_f16 {
            let t = s.fp16_from_f32(self.get(id)?).map_err(error)?;
            Ok(self.insert_bf16(t.as_raw()))
        } else {
            let raw = self
                .bf16
                .get(&id)
                .ok_or_else(|| TtError::Device(format!("no FP16 buffer {id}")))?;
            let t = tt_kernels::fp16::Fp16Tensor::from_raw(raw.clone());
            let wide = s.fp16_to_f32(&t).map_err(error)?;
            Ok(self.insert(wide))
        }
    }
}
