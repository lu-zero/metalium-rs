//! Mixed precision: a different number format for each matrix of a model.
//!
//! Six formats meet in one network: F32, BF16 and F16 (logical dtypes, the matrix is computed in
//! that dtype) and BFP8, BFP4 and BFP2 (block floating point, physical storage of a logical F32
//! tensor that the device decodes as it computes, `burn_tt::storage`). A seventh, [`Format::Bf16Stored`],
//! is BF16 storage of a logical F32 matrix: computed in F32 on the same values, at half the bytes
//! ([`Plan::bf16_weights`], `docs/guide/storage-formats.md`). A [`Plan`] names the format
//! of each matrix by a substring of its parameter path (`layers.3.mlp.down_proj.weight`), and
//! [`apply`] rewrites a model's matrices accordingly.
//!
//! Two quantisers apply a plan. [`Native`] is for burn-tt: BFP becomes resident BFP storage and the
//! half types become logical casts. [`Emulated`] is the reference for any backend, burn-flex in
//! particular: BFP is rounded on the host by [`bfp_round_trip`] (an independent model of the packer
//! and the unpacker) and the result kept as ordinary F32, which is what the device computes with
//! after decoding. Both run the same model code, so a comparison between them measures the device's
//! arithmetic on identical quantised values.

use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Tensor, TensorData};
use burn_tt::storage::{StorageBackend, StorageFormat, TensorStorageExt};
use serde::{Deserialize, Serialize};

/// A number format a matrix or an activation can be held in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Format {
    F32,
    Bf16,
    F16,
    Bfp8,
    Bfp4,
    Bfp2,
    /// BF16 storage of a logical F32 matrix: rounded to BF16 (ties-even, which changes nothing in
    /// a BF16 checkpoint's weights) and computed in F32. burn-tt reads it as a product's `B`
    /// directly, bit for bit the product of the same values held in F32.
    Bf16Stored,
}

impl Format {
    /// Bits of a block-floating-point datum, `None` for the ordinary floats.
    fn bfp_width(self) -> Option<u32> {
        match self {
            Format::Bfp8 => Some(8),
            Format::Bfp4 => Some(4),
            Format::Bfp2 => Some(2),
            _ => None,
        }
    }

    fn half(self) -> Option<DType> {
        match self {
            Format::Bf16 => Some(DType::BF16),
            Format::F16 => Some(DType::F16),
            _ => None,
        }
    }

    /// The storage a matrix in this format is held in (F32 for the half dtypes and F32).
    pub fn storage(self) -> StorageFormat {
        match self {
            Format::Bfp8 => StorageFormat::Bfp8,
            Format::Bfp4 => StorageFormat::Bfp4,
            Format::Bfp2 => StorageFormat::Bfp2,
            Format::Bf16Stored => StorageFormat::Bf16,
            _ => StorageFormat::F32,
        }
    }
}

/// The named options of a contract's weight formats ([`Plan::for_numerics`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct WeightOptions {
    /// Under the performance contract, the MLP's `gate` and `up` in BFP4 (ADR 0006's named
    /// option); `down` and the rest stay BFP8. Recorded, not gated: on SmolLM2-1.7B it misses
    /// tt-metal's acceptance floors (teacher-forced top-1 86.6%, logit PCC 0.93, against 90% and
    /// 0.95; `step269_performance_contract`), to be judged again on the 8B-class model (W5).
    pub mlp_bfp4: bool,
    /// Under the performance contract, F32 activations into the products: the measurement's
    /// baseline. By default (since 2026-11-11, roadmap W1) the contract's products read BF16
    /// activations: each norm's output and the MLP's `silu(gate) * up` rounded once to BF16 where
    /// it is made and read as it lies by the products after it, which give F32; the residual
    /// stream, the attention block and every op's arithmetic stay F32 (`Llama::for_inference`).
    /// Not a weight format: the plan is the contract's either way.
    pub f32_activations: bool,
    /// A tied model's output head kept as a projection of its own (`Llama::untied`), stored in the
    /// contract's weight format beside the BF16 table its lookup reads: two copies of the table.
    /// Opt-in (roadmap, "a default holds a weight's bytes once"; owner, 2026-11-12): by default a
    /// tied model stores its table once, BF16, which its lookup and its head (`last @ table^T`,
    /// `burn_tt::matmul_wide`) both read. Its cost on SmolLM2-1.7B: the BFP8 head's 113 MB of GDDR
    /// more, for the BF16 head's extra bytes a decode step (`performance-log.md`).
    pub untied_head: bool,
    /// Under the performance contract, an F32 KV cache: the measurement's baseline. By default
    /// (since 2026-11-12, roadmap W1) the contract's cache is BF16, each step's keys and values
    /// rounded once as they are written (after RoPE) and attention reading them as they lie
    /// (`Llama::for_inference`, `burn_tt::attention_wide`): half the bytes a step attends over and
    /// half the cache's GDDR. The reference contract's cache is F32 either way.
    pub f32_kv_cache: bool,
}

/// The format of each named tensor: the first rule whose pattern is a substring of the name wins,
/// and a name no rule matches stays F32.
#[derive(Clone, Debug, Default)]
pub struct Plan {
    rules: Vec<(String, Format)>,
}

impl Plan {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn rule(mut self, pattern: &str, format: Format) -> Self {
        self.rules.push((pattern.to_string(), format));
        self
    }

    /// Every matrix stored BF16 ([`Format::Bf16Stored`]) but the embedding table, whose rows a
    /// lookup reads (an output head tied to it is stored on its own, [`crate::llama::Llama::untied`]).
    pub fn bf16_weights() -> Self {
        Self::stored_weights(Format::Bf16Stored)
    }

    /// Every matrix stored in `format` ([`Format::Bf16Stored`], [`Format::Bfp8`], [`Format::Bfp4`]
    /// or [`Format::Bfp2`]: a logical F32 matrix whose storage the products read where it lies)
    /// but the embedding table, as [`Plan::bf16_weights`].
    ///
    /// # Panics
    /// For a format that is not stored (F32 or a half dtype).
    pub fn stored_weights(format: Format) -> Self {
        assert!(
            format.storage() != StorageFormat::F32,
            "{format:?} is not a stored weight format"
        );
        Self::new()
            .rule("embed_tokens", Format::F32)
            .rule("", format)
    }

    /// The weight formats of the numeric contract `numerics` (ADR 0006), for a model whose
    /// weights are BF16 values (every checkpoint `tt-models` loads), fused or not:
    ///
    /// - [`Numerics::Reference`]: every matrix stored BF16 ([`Format::Bf16Stored`]), which holds
    ///   such weights exactly, so the model computes the F32 model's logits bit for bit.
    /// - [`Numerics::Performance`]: every matrix BFP8, and with [`WeightOptions::mlp_bfp4`] the
    ///   MLP's `gate` and `up` (`gate_up` fused) BFP4. Its specification model is the F32 model
    ///   holding the rounded values ([`Emulated`]).
    ///
    /// Under both, the embedding table is a BF16 tensor ([`Format::Bf16`], exact for these
    /// weights): its lookup reads its rows as they lie (roadmap W1, the BF16 lookup), and a tied
    /// head reads the same table (roadmap W1, one tied table; [`WeightOptions::untied_head`] opts
    /// out).
    ///
    /// [`Numerics::Reference`]: burn_tt::Numerics::Reference
    /// [`Numerics::Performance`]: burn_tt::Numerics::Performance
    pub fn for_numerics(numerics: burn_tt::Numerics, options: WeightOptions) -> Self {
        match numerics {
            burn_tt::Numerics::Reference => {
                assert!(
                    !options.mlp_bfp4,
                    "BFP4 weights are a performance-contract option"
                );
                Self::new()
                    .rule("embed_tokens", Format::Bf16)
                    .rule("", Format::Bf16Stored)
            }
            burn_tt::Numerics::Performance => {
                let mut plan = Self::new().rule("embed_tokens", Format::Bf16);
                if options.mlp_bfp4 {
                    for part in ["gate_up", "gate_proj", "up_proj"] {
                        plan = plan.rule(part, Format::Bfp4);
                    }
                }
                plan.rule("", Format::Bfp8)
            }
        }
    }

    pub fn format(&self, name: &str) -> Format {
        self.rules
            .iter()
            .find(|(pattern, _)| name.contains(pattern.as_str()))
            .map_or(Format::F32, |(_, f)| *f)
    }
}

/// The formats a quantized checkpoint was made for (`tt-quant`), kept beside its weights as
/// [`QuantManifest::FILE`]. The weights are an ordinary checkpoint of BF16 values, each matrix's
/// already on its format's grid, so storing it in that format is exact, whoever packs it; stored in
/// another it is rounded again, so the two files belong together.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuantManifest {
    /// [`QuantManifest::VERSION`] when written.
    pub format_version: u32,
    /// The checkpoint the weights were quantized from.
    pub base_model: String,
    /// SHA-256 of the calibration set.
    pub calibration: String,
    /// The format of every matrix, by its parameter path in the model as inference holds it (its
    /// projections fused: `layers.3.mlp.gate_up.weight`).
    pub formats: std::collections::BTreeMap<String, Format>,
    /// The accuracy its formats were chosen for, in words, and what was measured of them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub goal: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kept: Option<Kept>,
}

/// What a quantized model keeps of the original on text it was not calibrated on: means over
/// `positions` next-token predictions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Kept {
    pub positions: usize,
    /// The correlation of a position's logits with the original's.
    pub pcc: f64,
    /// The share whose likeliest token is the original's.
    pub top1: f64,
    /// The Kullback-Leibler divergence from the original's distribution, in nats.
    pub kl: f64,
}

impl QuantManifest {
    pub const FILE: &str = "quant_manifest.json";
    pub const VERSION: u32 = 1;

    /// The manifest of the checkpoint in `dir`.
    pub fn read(dir: &std::path::Path) -> Result<Self, String> {
        let path = dir.join(Self::FILE);
        let at = |e: String| format!("{}: {e}", path.display());
        let text = std::fs::read(&path).map_err(|e| at(e.to_string()))?;
        let manifest: Self = serde_json::from_slice(&text).map_err(|e| at(e.to_string()))?;
        if manifest.format_version != Self::VERSION {
            return Err(at(format!(
                "version {}, not {}",
                manifest.format_version,
                Self::VERSION
            )));
        }
        Ok(manifest)
    }

    pub fn write(&self, dir: &std::path::Path) -> Result<(), String> {
        let path = dir.join(Self::FILE);
        let text = serde_json::to_vec_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// The plan that stores each matrix in its format.
    pub fn plan(&self) -> Plan {
        self.formats
            .iter()
            .fold(Plan::new(), |plan, (name, format)| plan.rule(name, *format))
    }
}

/// What `values` become when held in a block-floating-point `format` and read back: rows of
/// `cols` values in blocks of 16 consecutive columns that share the largest biased exponent.
///
/// The rule is the packer's, written independently of the kernels: truncate to BF16, scale by the
/// block's quantum `2^(exponent - 127 - 6)`, round to nearest, clamp to 127, drop the low bits the
/// format has no room for (7, 3 or 1 magnitude bits), and decode with `tt_isa`'s model of the
/// unpacker. It is the oracle of `step92_bfp_formats`, as a function. Finite values only.
pub fn bfp_round_trip(values: &[f32], cols: usize, format: Format) -> Vec<f32> {
    let width = format.bfp_width().expect("a block floating point format");
    assert!(cols > 0 && values.len() % cols == 0);
    let mut out = vec![0f32; values.len()];
    for (row, dst) in values.chunks(cols).zip(out.chunks_mut(cols)) {
        for (block, dst) in row.chunks(16).zip(dst.chunks_mut(16)) {
            assert!(
                block.iter().all(|v| v.is_finite()),
                "a non-finite value cannot be held in {format:?}"
            );
            let exponent = block
                .iter()
                .map(|v| (v.to_bits() >> 23) as u8)
                .max()
                .expect("a block has values");
            let quantum = 2.0f64.powi(exponent as i32 - 127 - 6);
            for (value, dst) in block.iter().zip(dst) {
                let bits = value.to_bits() & 0xffff_0000;
                let scaled = if bits & 0x7f80_0000 == 0 {
                    0.0
                } else {
                    f32::from_bits(bits).abs() as f64 / quantum
                };
                let magnitude = (scaled.round().min(127.0) as u8) >> (8 - width);
                let datum = if magnitude == 0 {
                    0
                } else {
                    magnitude | (((bits >> 31) as u8) << (width - 1))
                };
                let decoded = match format {
                    Format::Bfp8 => tt_isa::tile::bfp8_to_bf16(datum, exponent),
                    Format::Bfp4 => tt_isa::tile::bfp4_to_bf16(datum, exponent),
                    _ => tt_isa::tile::bfp2_to_bf16(datum, exponent),
                };
                *dst = if decoded & 0x7f80 == 0 {
                    0.0
                } else {
                    f32::from_bits((decoded as u32) << 16)
                };
            }
        }
    }
    out
}

/// Puts tensors into a [`Format`], keeping them logical F32 for the block formats.
pub trait Quantizer<B: Backend> {
    /// A matrix held in `format`: a half format changes its logical dtype (so it is computed in it),
    /// a block format keeps it F32 and changes how it is stored.
    fn matrix(&self, format: Format, t: Tensor<B, 2>) -> Tensor<B, 2>;

    /// An activation passed through `format` and left in its own dtype: it has lost what the format
    /// cannot hold.
    fn activation<const D: usize>(&self, format: Format, t: Tensor<B, D>) -> Tensor<B, D>;
}

/// burn-tt's own storage: resident block floating point and logical half types.
pub struct Native;

impl<B: StorageBackend> Quantizer<B> for Native {
    fn matrix(&self, format: Format, t: Tensor<B, 2>) -> Tensor<B, 2> {
        if let Some(dtype) = format.half() {
            t.cast(dtype)
        } else if format.storage() != StorageFormat::F32 {
            // Stored formats take a logical F32 tensor (`StorageBackend`).
            t.cast(DType::F32).with_storage(format.storage())
        } else {
            t
        }
    }

    fn activation<const D: usize>(&self, format: Format, t: Tensor<B, D>) -> Tensor<B, D> {
        let own = t.dtype();
        if let Some(dtype) = format.half() {
            t.cast(dtype).cast(own)
        } else if format.storage() != StorageFormat::F32 {
            t.cast(DType::F32).with_storage(format.storage())
        } else {
            t
        }
    }
}

/// The host reference: block formats rounded by [`bfp_round_trip`], held as plain F32.
pub struct Emulated;

impl Emulated {
    fn round<B: Backend, const D: usize>(format: Format, t: Tensor<B, D>) -> Tensor<B, D> {
        let device = t.device();
        let dims = t.dims();
        let values = t
            .into_data()
            .convert::<f32>()
            .to_vec::<f32>()
            .expect("F32 values");
        let rounded = bfp_round_trip(&values, dims[D - 1], format);
        Tensor::from_data(TensorData::new(rounded, dims), &device)
    }
}

impl<B: Backend> Quantizer<B> for Emulated {
    fn matrix(&self, format: Format, t: Tensor<B, 2>) -> Tensor<B, 2> {
        if let Some(dtype) = format.half() {
            t.cast(dtype)
        } else if format.bfp_width().is_some() {
            Self::round(format, t.cast(DType::F32))
        } else if format == Format::Bf16Stored {
            t.cast(DType::BF16).cast(DType::F32)
        } else {
            t
        }
    }

    fn activation<const D: usize>(&self, format: Format, t: Tensor<B, D>) -> Tensor<B, D> {
        let own = t.dtype();
        if let Some(dtype) = format.half() {
            t.cast(dtype).cast(own)
        } else if format.bfp_width().is_some() {
            Self::round(format, t.cast(DType::F32))
        } else if format == Format::Bf16Stored {
            t.cast(DType::BF16).cast(own)
        } else {
            t
        }
    }
}

struct Apply<'a, Q> {
    path: Vec<String>,
    plan: &'a Plan,
    quantizer: &'a Q,
}

impl<B: Backend, Q: Quantizer<B>> ModuleMapper<B> for Apply<'_, Q> {
    fn enter_module(&mut self, name: &str, _container: &str) {
        self.path.push(name.to_string());
    }

    fn exit_module(&mut self, _name: &str, _container: &str) {
        self.path.pop();
    }

    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        // Matrices only: vectors (norm scales, biases) and the position tables stay as they are.
        if D != 2 {
            return param;
        }
        let format = self.plan.format(&self.path.join("."));
        if format == Format::F32 {
            return param;
        }
        param.map(|t| {
            let dims = t.dims();
            let matrix = t.reshape([dims[0], dims[1]]);
            self.quantizer.matrix(format, matrix).reshape(dims)
        })
    }
}

/// `model` with every matrix put into the format `plan` names for it.
pub fn apply<B: Backend, M: Module<B>>(model: M, plan: &Plan, quantizer: &impl Quantizer<B>) -> M {
    // Part of a model's load wherever it is called (a nested span where the load has its own).
    let _load = burn_tt::startup::span(burn_tt::startup::Stage::Load);
    model.map(&mut Apply {
        path: Vec::new(),
        plan,
        quantizer,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_contract_names_its_weight_formats() {
        use burn_tt::Numerics;
        let names = [
            "embed_tokens.weight",
            "layers.0.self_attn.qkv.weight",
            "layers.0.self_attn.o_proj.weight",
            "layers.0.mlp.gate_up.weight",
            "layers.0.mlp.gate_proj.weight",
            "layers.0.mlp.up_proj.weight",
            "layers.0.mlp.down_proj.weight",
            "lm_head.weight",
        ];
        let formats = |numerics, mlp_bfp4| {
            let plan = Plan::for_numerics(
                numerics,
                WeightOptions {
                    mlp_bfp4,
                    ..Default::default()
                },
            );
            names.map(|n| plan.format(n))
        };
        use Format::*;
        assert_eq!(
            formats(Numerics::Reference, false),
            [
                Bf16, Bf16Stored, Bf16Stored, Bf16Stored, Bf16Stored, Bf16Stored, Bf16Stored,
                Bf16Stored
            ]
        );
        assert_eq!(
            formats(Numerics::Performance, false),
            [Bf16, Bfp8, Bfp8, Bfp8, Bfp8, Bfp8, Bfp8, Bfp8]
        );
        assert_eq!(
            formats(Numerics::Performance, true),
            [Bf16, Bfp8, Bfp8, Bfp4, Bfp4, Bfp4, Bfp8, Bfp8]
        );
    }

    #[test]
    fn a_manifest_read_back_plans_the_same_formats() {
        let name = |l: usize| format!("layers.{l}.mlp.gate_up.weight");
        let formats = [Format::Bfp4, Format::Bfp2, Format::Bf16Stored];
        // Layers 1, 11 and 21, whose names must not match each other's.
        let manifest = QuantManifest {
            format_version: QuantManifest::VERSION,
            base_model: "m".into(),
            calibration: "c".into(),
            formats: (0..3).map(|i| (name(10 * i + 1), formats[i])).collect(),
            goal: Some("PCC >= 0.99".into()),
            kept: Some(Kept {
                positions: 7,
                pcc: 0.991,
                top1: 0.95,
                kl: 0.02,
            }),
        };
        // One written before there were goals.
        let plain =
            r#"{"format_version": 1, "base_model": "m", "calibration": "c", "formats": {}}"#;
        assert_eq!(
            serde_json::from_str::<QuantManifest>(plain).unwrap().kept,
            None
        );
        let dir = std::env::temp_dir().join(format!("quant-manifest-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        manifest.write(&dir).unwrap();
        let read = QuantManifest::read(&dir);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(read, Ok(manifest.clone()));
        let plan = manifest.plan();
        for (i, format) in formats.into_iter().enumerate() {
            assert_eq!(plan.format(&name(10 * i + 1)), format);
        }
        assert_eq!(plan.format(&name(2)), Format::F32);
    }

    /// What lets a card hold a matrix of any format in BFP8 while mixes are measured
    /// (`crate::glimmer::traced::TracedTexts`).
    #[test]
    fn bfp8_has_every_value_of_the_narrower_formats() {
        for format in [Format::Bfp4, Format::Bfp2] {
            let held = bfp_round_trip(&data(), 32, format);
            assert_ne!(held, data());
            assert_eq!(bfp_round_trip(&held, 32, Format::Bfp8), held, "{format:?}");
            // An exponent above any value's own, as a rounding may choose: 1, 0 and -1 of it.
            let step = [0.25f32, 0.0, -0.25, 0.0].repeat(8);
            assert_eq!(bfp_round_trip(&step, 32, Format::Bfp8), step);
        }
        assert_ne!(bfp_round_trip(&data(), 32, Format::Bfp8), data());
    }

    fn data() -> Vec<f32> {
        // Two rows of 32: a spread of magnitudes inside each block, both signs, zeros.
        (0..64)
            .map(|i| {
                let v = ((i * 37 % 29) as f32 - 14.0)
                    * (1.0 + 0.0137 * (i % 7) as f32)
                    * 2.0f32.powi(i / 16 - 2);
                if i % 11 == 0 {
                    0.0
                } else {
                    v
                }
            })
            .collect()
    }

    #[test]
    fn a_round_trip_is_idempotent_and_within_the_compression_bound() {
        for format in [Format::Bfp8, Format::Bfp4, Format::Bfp2] {
            let v = data();
            let once = bfp_round_trip(&v, 32, format);
            assert_eq!(bfp_round_trip(&once, 32, format), once, "{format:?}");
            let width = format.bfp_width().unwrap() as i32;
            for (block, (src, dst)) in v.chunks(16).zip(once.chunks(16)).enumerate() {
                let exp = src.iter().map(|x| (x.to_bits() >> 23) as u8).max().unwrap();
                let quantum = 2.0f64.powi(exp as i32 - 127 - (width - 2));
                for (a, b) in src.iter().zip(dst) {
                    // step92's finite-input bound, the same one the packer is held to.
                    let bound = (*a as f64).abs() / 128.0 + quantum + 2.0f64.powi(-126);
                    assert!(
                        (*a as f64 - *b as f64).abs() <= bound,
                        "{format:?} block {block}: {a} became {b}, bound {bound}"
                    );
                }
            }
        }
    }

    #[test]
    fn fewer_bits_lose_more() {
        let v = data();
        let err = |f| -> f64 {
            let r = bfp_round_trip(&v, 32, f);
            v.iter()
                .zip(&r)
                .map(|(a, b)| ((a - b) as f64).powi(2))
                .sum()
        };
        let (e8, e4, e2) = (err(Format::Bfp8), err(Format::Bfp4), err(Format::Bfp2));
        assert!(e8 < e4 && e4 < e2, "{e8} {e4} {e2}");
        assert!(
            e8 > 0.0,
            "control: BFP8 is lossy on this data, or the test proves nothing"
        );
    }

    #[test]
    fn a_plan_matches_by_substring_and_first_rule_wins() {
        let plan = Plan::new()
            .rule("layers.0.", Format::Bfp2)
            .rule("mlp.", Format::Bfp4)
            .rule("self_attn", Format::Bf16);
        assert_eq!(plan.format("layers.0.mlp.up_proj.weight"), Format::Bfp2);
        assert_eq!(plan.format("layers.1.mlp.up_proj.weight"), Format::Bfp4);
        assert_eq!(
            plan.format("layers.1.self_attn.q_proj.weight"),
            Format::Bf16
        );
        assert_eq!(plan.format("embed_tokens.weight"), Format::F32);
    }
}
