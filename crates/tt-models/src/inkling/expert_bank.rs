//! The experts as the checkpoint packs them, memory-mapped and dequantised when they are needed.

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::{Arc, Mutex};

use burn_tt::storage::RowSource;
use rayon::prelude::*;

use super::config::InklingConfig;
#[cfg(doc)]
use super::moe::DenseChunk;
use crate::fp8::e4m3;
use crate::load::LoadError;
use crate::quant::{bfp_round_trip, Format};

// ---------------------------------------------------------------------------------------------
// The experts.

/// One expert's dequantised weights, each `[in, out]` row-major (a product's `B`): `gate` and `up`
/// `[hidden, expert_ff]`, `down` `[expert_ff, hidden]`.
pub use crate::moe::ExpertWeights as Expert;

/// Where a packed expert tensor lies in the file: `[experts, rows, ...]`.
#[derive(Clone, Debug)]
pub(super) enum Packed {
    /// NVFP4: two E2M1 codes a byte (the even element in the low nibble), an E4M3 scale a 16
    /// values, and a factor an expert, `amax / denominator`.
    Nvfp4 {
        codes: usize,
        scales: usize,
        factor: Vec<f32>,
    },
    /// MXFP8: E4M3 values, an E8M0 scale (`2^(s - 127)`) a 32.
    Mxfp8 { values: usize, scales: usize },
}

#[derive(Clone, Debug)]
pub(super) struct PackedLayer {
    /// `[experts, 2 expert_ff, hidden]`, the gate and up rows interleaved (`g0, u0, g1, ...`).
    pub(super) w13: Packed,
    /// `[experts, hidden, expert_ff]`.
    pub(super) w2: Packed,
}

/// The E2M1 values of the 16 codes.
const E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// An E8M0 byte's power of two, `2^(s - 127)`, for the exponents a checkpoint's scales use: the
/// subnormal `2^-127` and the NaN 255 are refused rather than guessed.
pub(super) fn e8m0(s: u8) -> f32 {
    assert!(
        (1..255).contains(&s),
        "an MXFP8 scale of {s}: not a normal power of two"
    );
    f32::from_bits((s as u32) << 23)
}

/// The experts of every layer, packed as the checkpoint stores them in the memory-mapped file,
/// each dequantised when asked for (`transformers`' `Inkling2LoopDequantizeExperts`, value for
/// value), the most recently used kept. With [`ExpertBank::rounded`], each expert is also put through
/// a block floating-point format as the card would hold it ([`bfp_round_trip`]): the host
/// reference of a performance-contract model.
pub struct ExpertBank {
    pub(super) path: std::path::PathBuf,
    pub(super) file: memmap2::Mmap,
    pub(super) layers: Vec<PackedLayer>,
    pub(super) hidden: usize,
    pub(super) ff: usize,
    pub(super) experts: usize,
    pub(super) format: Option<Format>,
    pub(super) cache: Mutex<ExpertCache>,
    pub(super) capacity: usize,
}

impl std::fmt::Debug for ExpertBank {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExpertBank")
            .field("layers", &self.layers.len())
            .field("experts", &self.experts)
            .field("format", &self.format)
            .finish()
    }
}

/// Finds the packed experts' tensors in the file, recording what does not match.
struct Lookup<'a> {
    tensors: &'a safetensors::SafeTensors<'a>,
    base: usize,
    problems: Vec<String>,
}

impl Lookup<'_> {
    /// The offset of `name` in the file, if it is a `dtype` tensor of `shape`.
    fn at(&mut self, name: &str, dtype: safetensors::Dtype, shape: &[usize]) -> Option<usize> {
        match self.tensors.tensor(name) {
            Ok(t) if t.dtype() == dtype && t.shape() == shape => {
                Some(t.data().as_ptr() as usize - self.base)
            }
            Ok(t) => {
                self.problems.push(format!(
                    "'{name}' is {:?} {:?}, not {dtype:?} {shape:?}",
                    t.dtype(),
                    t.shape()
                ));
                None
            }
            Err(err) => {
                self.problems.push(format!("'{name}': {err}"));
                None
            }
        }
    }

    /// The F32 values of `name`, a `[len]` tensor.
    fn floats(&mut self, name: &str, len: usize) -> Option<Vec<f32>> {
        self.at(name, safetensors::Dtype::F32, &[len])?;
        let t = self.tensors.tensor(name).ok()?;
        Some(
            t.data()
                .chunks(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
        )
    }

    /// Expert tensor `w` of the layer whose names start `prefix`, `[experts, rows, cols]` as values:
    /// NVFP4 (`nv`) or MXFP8.
    fn packed(
        &mut self,
        prefix: &str,
        w: &str,
        nv: bool,
        [e, rows, cols]: [usize; 3],
    ) -> Option<Packed> {
        let name = format!("{prefix}{w}");
        if nv {
            let codes = self.at(&name, safetensors::Dtype::U8, &[e, rows, cols / 2]);
            let scales = self.at(
                &format!("{name}_scale"),
                safetensors::Dtype::F8_E4M3,
                &[e, rows, cols / 16],
            );
            let amax = self.floats(&format!("{name}_amax"), e);
            let denom = self.floats(&format!("{name}_outer_scale_denominator"), 1);
            let denom = denom?[0];
            Some(Packed::Nvfp4 {
                codes: codes?,
                scales: scales?,
                // `amax.float() / denominator.float()`, as the reference divides.
                factor: amax?.iter().map(|a| a / denom).collect(),
            })
        } else {
            let values = self.at(&name, safetensors::Dtype::F8_E4M3, &[e, rows, cols]);
            let scales = self.at(
                &format!("{name}_scale"),
                safetensors::Dtype::U8,
                &[e, rows, cols / 32],
            );
            Some(Packed::Mxfp8 {
                values: values?,
                scales: scales?,
            })
        }
    }
}

/// The bank's dequantised experts and the order they were made in (the oldest evicted first).
type ExpertCache = (
    HashMap<(usize, usize), Arc<Expert>>,
    VecDeque<(usize, usize)>,
);

impl ExpertBank {
    /// The experts of `cfg.layers` layers in the checkpoint at `path`, every shape checked.
    pub fn open(path: &Path, cfg: &InklingConfig) -> Result<Self, LoadError> {
        if !path.exists() {
            return Err(LoadError::NotFetched(path.to_path_buf()));
        }
        let f = std::fs::File::open(path).map_err(|e| LoadError::Store(e.to_string()))?;
        // SAFETY: the pinned checkpoint is read-only and verified; nothing writes it while mapped.
        let file =
            unsafe { memmap2::Mmap::map(&f) }.map_err(|e| LoadError::Store(e.to_string()))?;
        let tensors = safetensors::SafeTensors::deserialize(&file)
            .map_err(|e| LoadError::Store(e.to_string()))?;
        let (e, h, ff) = (cfg.experts, cfg.hidden, cfg.expert_ff);
        let mut find = Lookup {
            tensors: &tensors,
            base: file.as_ptr() as usize,
            problems: Vec::new(),
        };
        let mut layers = Vec::new();
        for layer in 0..cfg.layers {
            let p = format!("model.llm.layers.{layer}.mlp.experts.");
            let nv = tensors.tensor(&format!("{p}w13_weight_amax")).is_ok();
            let w13 = find.packed(&p, "w13_weight", nv, [e, 2 * ff, h]);
            let w2 = find.packed(&p, "w2_weight", nv, [e, h, ff]);
            match (w13, w2) {
                (Some(w13), Some(w2)) => layers.push(PackedLayer { w13, w2 }),
                _ => find
                    .problems
                    .push(format!("layer {layer}'s experts are incomplete")),
            }
        }
        let problems = find.problems;
        if !problems.is_empty() {
            return Err(LoadError::Mismatch(problems));
        }
        Ok(Self {
            path: path.to_path_buf(),
            file,
            layers,
            hidden: h,
            ff,
            experts: e,
            format: None,
            cache: Mutex::new((HashMap::new(), VecDeque::new())),
            // 128 experts of 32 MB (F32): 4 GB, a token's top 8 at sixteen layers.
            capacity: 128,
        })
    }

    /// The same experts put through `format` (a block floating-point format) as they are read, as
    /// the card holds them: the host reference of a model whose experts the card stores so.
    pub fn rounded(&self, format: Format) -> Self {
        // A second mapping of the same file: each bank owns its map.
        let f = std::fs::File::open(&self.path).expect("the checkpoint");
        // SAFETY: as in `open`.
        let file = unsafe { memmap2::Mmap::map(&f) }.expect("mapping the checkpoint");
        Self {
            path: self.path.clone(),
            file,
            layers: self.layers.clone(),
            hidden: self.hidden,
            ff: self.ff,
            experts: self.experts,
            format: Some(format),
            cache: Mutex::new((HashMap::new(), VecDeque::new())),
            capacity: self.capacity,
        }
    }

    pub fn format(&self) -> Option<Format> {
        self.format
    }

    /// The dequantised rows of `w` (`rows x cols` of expert `expert`), PyTorch's `[out, in]`.
    fn rows(&self, w: &Packed, expert: usize, rows: usize, cols: usize) -> Vec<f32> {
        let bytes = &self.file[..];
        let mut out = vec![0f32; rows * cols];
        match w {
            Packed::Nvfp4 {
                codes,
                scales,
                factor,
            } => {
                let codes = &bytes[codes + expert * rows * cols / 2..][..rows * cols / 2];
                let scales = &bytes[scales + expert * rows * cols / 16..][..rows * cols / 16];
                let factor = factor[expert];
                for (i, (dst, pair)) in out.chunks_mut(2).zip(codes).enumerate() {
                    let scale = e4m3(scales[i * 2 / 16]);
                    dst[0] = (E2M1[(pair & 0xf) as usize] * scale) * factor;
                    dst[1] = (E2M1[(pair >> 4) as usize] * scale) * factor;
                }
            }
            Packed::Mxfp8 { values, scales } => {
                let values = &bytes[values + expert * rows * cols..][..rows * cols];
                let scales = &bytes[scales + expert * rows * cols / 32..][..rows * cols / 32];
                for (i, (dst, &v)) in out.iter_mut().zip(values).enumerate() {
                    *dst = e4m3(v) * e8m0(scales[i / 32]);
                }
            }
        }
        out
    }

    /// Expert `expert` of layer `layer`, dequantised (and rounded, [`Self::rounded`]).
    fn dequantise(&self, layer: usize, expert: usize) -> Expert {
        let (h, ff) = (self.hidden, self.ff);
        let packed = &self.layers[layer];
        // w13: `[2 ff, h]`, gate row `f` at `2 f`, up row `f` at `2 f + 1` (`Interleave(dim=1)`).
        let w13 = self.rows(&packed.w13, expert, 2 * ff, h);
        let w2 = self.rows(&packed.w2, expert, h, ff);
        let mut gate = vec![0f32; h * ff];
        let mut up = vec![0f32; h * ff];
        for f in 0..ff {
            for c in 0..h {
                gate[c * ff + f] = w13[2 * f * h + c];
                up[c * ff + f] = w13[(2 * f + 1) * h + c];
            }
        }
        let mut down = vec![0f32; ff * h];
        for r in 0..h {
            for c in 0..ff {
                down[c * h + r] = w2[r * ff + c];
            }
        }
        if let Some(format) = self.format {
            gate = bfp_round_trip(&gate, ff, format);
            up = bfp_round_trip(&up, ff, format);
            down = bfp_round_trip(&down, h, format);
        }
        Expert { gate, up, down }
    }

    /// Expert `expert` of layer `layer`, from the cache or dequantised.
    pub fn expert(&self, layer: usize, expert: usize) -> Arc<Expert> {
        let key = (layer, expert);
        if let Some(e) = self.cache.lock().unwrap().0.get(&key) {
            return e.clone();
        }
        let made = Arc::new(self.dequantise(layer, expert));
        let mut cache = self.cache.lock().unwrap();
        let (map, order) = &mut *cache;
        if map.insert(key, made.clone()).is_none() {
            order.push_back(key);
        }
        while order.len() > self.capacity {
            if let Some(old) = order.pop_front() {
                map.remove(&old);
            }
        }
        made
    }

    /// Layer `layer`'s experts `range` as the three dense matrices of a [`DenseChunk`]: `gate` and
    /// `up` `[hidden, n ff]` and `down` `[n ff, hidden]`, row-major, `n` the range's length.
    pub fn dense(&self, layer: usize, range: std::ops::Range<usize>) -> [Vec<f32>; 3] {
        if self.format.is_some() {
            return self.dense_by_expert(layer, range);
        }
        // Each value dequantised straight into its place, in parallel over disjoint rows of each
        // result: `rows`' values, bit for bit, with no expert's own copy.
        [0, 1, 2].map(|which| {
            crate::fp8::whole(&Projection {
                bank: self,
                layer,
                range: range.clone(),
                which,
            })
        })
    }

    /// Value `i` (row-major) of `w`'s `rows x cols` matrix of expert `expert`, as [`Self::rows`]
    /// dequantises it.
    fn reader<'a>(
        &'a self,
        w: &'a Packed,
        expert: usize,
        rows: usize,
        cols: usize,
    ) -> impl Fn(usize) -> f32 + 'a {
        let bytes = &self.file[..];
        let e4m3 = crate::fp8::e4m3_looked_up;
        let (a, b, factor, nvfp4) = match w {
            Packed::Nvfp4 {
                codes,
                scales,
                factor,
            } => (
                &bytes[codes + expert * rows * cols / 2..][..rows * cols / 2],
                &bytes[scales + expert * rows * cols / 16..][..rows * cols / 16],
                factor[expert],
                true,
            ),
            Packed::Mxfp8 { values, scales } => (
                &bytes[values + expert * rows * cols..][..rows * cols],
                &bytes[scales + expert * rows * cols / 32..][..rows * cols / 32],
                1.0,
                false,
            ),
        };
        move |i| {
            if nvfp4 {
                let pair = a[i / 2];
                let code = if i % 2 == 0 { pair & 0xf } else { pair >> 4 };
                (E2M1[code as usize] * e4m3(b[i / 16])) * factor
            } else {
                e4m3(a[i]) * e8m0(b[i / 32])
            }
        }
    }

    /// [`Self::dense`] an expert at a time ([`Self::dequantise`], rounded where the bank rounds),
    /// then copied into place: what a rounded bank gives, and the fused one's oracle.
    pub(super) fn dense_by_expert(
        &self,
        layer: usize,
        range: std::ops::Range<usize>,
    ) -> [Vec<f32>; 3] {
        let (h, ff, e) = (self.hidden, self.ff, range.len());
        let experts: Vec<Expert> = range
            .into_par_iter()
            .map(|x| self.dequantise(layer, x))
            .collect();
        let mut gate = vec![0f32; h * e * ff];
        let mut up = vec![0f32; h * e * ff];
        gate.par_chunks_mut(e * ff)
            .zip(up.par_chunks_mut(e * ff))
            .enumerate()
            .for_each(|(c, (g, u))| {
                for (x, ex) in experts.iter().enumerate() {
                    g[x * ff..][..ff].copy_from_slice(&ex.gate[c * ff..][..ff]);
                    u[x * ff..][..ff].copy_from_slice(&ex.up[c * ff..][..ff]);
                }
            });
        let mut down = Vec::with_capacity(e * ff * h);
        for ex in &experts {
            down.extend_from_slice(&ex.down);
        }
        [gate, up, down]
    }
}

/// One of [`ExpertBank::dense`]'s three matrices of a layer (0 `gate`, 1 `up`, 2 `down`), dequantised by the block from
/// the mapped file. Not of a bank that rounds.
pub struct Projection<B> {
    pub bank: B,
    pub layer: usize,
    pub range: std::ops::Range<usize>,
    pub which: usize,
}

impl<B: std::ops::Deref<Target = ExpertBank> + Send + Sync> RowSource for Projection<B> {
    fn shape(&self) -> [usize; 2] {
        let wide = self.range.len() * self.bank.ff;
        match self.which {
            2 => [wide, self.bank.hidden],
            _ => [self.bank.hidden, wide],
        }
    }

    fn fill(
        &self,
        rows: std::ops::Range<usize>,
        cols: std::ops::Range<usize>,
        out: &mut [f32],
        stride: usize,
    ) {
        let bank = &*self.bank;
        assert!(bank.format.is_none(), "a bank that rounds gives no source");
        let (h, ff) = (bank.hidden, bank.ff);
        let packed = &bank.layers[self.layer];
        // The experts lie along `gate` and `up`'s columns and `down`'s rows, `ff` each.
        let down = self.which == 2;
        let along = if down { rows.clone() } else { cols.clone() };
        let mut at = along.start;
        while at < along.end {
            let x = at / ff;
            let until = ((x + 1) * ff).min(along.end);
            let expert = self.range.start + x;
            if down {
                // w2 is `[h, ff]`: its columns are the block's rows.
                let w2 = bank.reader(&packed.w2, expert, h, ff);
                for (k, r) in cols.clone().enumerate() {
                    for row in at..until {
                        out[(row - rows.start) * stride + k] = w2(r * ff + row - x * ff);
                    }
                }
            } else {
                // w13 is `[2 ff, h]`, gate's row `f` at `2 f` and up's at `2 f + 1`.
                let w13 = bank.reader(&packed.w13, expert, 2 * ff, h);
                for col in at..until {
                    let row = (2 * (col - x * ff) + self.which) * h;
                    for (k, c) in rows.clone().enumerate() {
                        out[k * stride + col - cols.start] = w13(row + c);
                    }
                }
            }
            at = until;
        }
    }
}
