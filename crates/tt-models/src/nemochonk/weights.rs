//! Reading the NemoChonk sharded checkpoint: memory-mapped shards, validated
//! by the L0 gate, dequantized to f32 where the release packs the weights.
//!
//! Two packings live in the release (see the burn-vllm reference,
//! `../burn-vllm` `src/nemochonk/fp8.rs` and `mxfp4.rs`):
//!
//! - **FP8 block** (`*.weight` BF16 with a `*.qscale_weight` F32 sibling): the
//!   stored BF16 value is already fake-quantized to E4M3, so the effective weight
//!   is `bf16(w) * qscale`, one UE8M0 scale per row per 32-input block.
//! - **MXFP4** (`experts.<N>.w1/w2` U8 with a `*.weight_scale` U8 sibling): E2M1
//!   values packed two per byte (low nibble first) times an E8M0 scale per 32
//!   inputs.
//!
//! Everything else (embeddings, norms, logits, head, router) is BF16 or F32 and
//! reads as-is.

use std::path::{Path, PathBuf};

use burn::tensor::{Shape, TensorData};

use super::inventory::{validate_nemochonk, TensorIndex, ValidationMode};
use super::{CheckpointError, NemoChonkConfig};

/// Inputs per FP8/MXFP4 scale block (`block_size_in`).
pub const BLOCK: usize = 32;

/// E2M1 code -> value: three magnitude bits `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`, bit 3
/// the sign (code 8 is `-0`).
const E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// E8M0 scale byte -> `2^(e - 127)`. `e == 0` is the subnormal `2^-127`; `e == 255` is NaN.
pub const fn e8m0_to_f32(e: u8) -> f32 {
    match e {
        0 => f32::from_bits(0x0040_0000),
        0xFF => f32::NAN,
        _ => f32::from_bits((e as u32) << 23),
    }
}

/// BF16 bits -> f32 (exact: BF16 is the upper half of an f32).
pub const fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Whether `s` is a legal UE8M0 block scale: positive and an exact power of two.
pub fn is_ue8m0_scale(s: f32) -> bool {
    if s.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) || !s.is_finite() {
        return false;
    }
    let bits = s.to_bits();
    let exp = (bits >> 23) & 0xff;
    let man = bits & 0x7f_ffff;
    if exp == 0 {
        man == 0x40_0000
    } else {
        man == 0
    }
}

/// A checkpoint directory, mapped and validated.
pub struct Checkpoint {
    dir: PathBuf,
    index: TensorIndex,
    // The maps keep the shard bytes alive; the parsed headers borrow them.
    _maps: Vec<memmap2::Mmap>,
    shard_names: Vec<String>,
    shards: Vec<safetensors::SafeTensors<'static>>,
}

impl Checkpoint {
    /// Open and L0-validate a checkpoint directory; returns the layer plan.
    pub fn open(dir: &Path) -> Result<(Self, super::LayerPlan), CheckpointError> {
        let params = NemoChonkConfig::from_path(&dir.join("params.json"))?;
        let index = TensorIndex::open(dir)?;
        let plan = validate_nemochonk(&index, &params, ValidationMode::TextOnly)?;
        let shard_names: Vec<String> = {
            let mut set = std::collections::BTreeSet::new();
            for shard in index.weight_map.values() {
                set.insert(shard.clone());
            }
            set.into_iter().collect()
        };
        let mut maps = Vec::new();
        let mut shards = Vec::new();
        for name in &shard_names {
            let path = dir.join(name);
            let f = std::fs::File::open(&path).map_err(|e| CheckpointError::Io(path.clone(), e))?;
            // SAFETY: the pinned checkpoint is read-only; nothing writes it while mapped.
            let map = unsafe { memmap2::Mmap::map(&f) }
                .map_err(|e| CheckpointError::Io(path.clone(), e))?;
            let parsed = safetensors::SafeTensors::deserialize(&map)
                .map_err(|e| CheckpointError::Json(Some(path.clone()), e.to_string()))?;
            // SAFETY: `maps` is stored in the same struct and never dropped before `shards`,
            // so the 'static header borrow outlives the map it reads.
            let parsed = unsafe {
                std::mem::transmute::<safetensors::SafeTensors<'_>, safetensors::SafeTensors<'static>>(
                    parsed,
                )
            };
            maps.push(map);
            shards.push(parsed);
        }
        Ok((
            Self {
                dir: dir.to_path_buf(),
                index,
                _maps: maps,
                shard_names,
                shards,
            },
            plan,
        ))
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn index(&self) -> &TensorIndex {
        &self.index
    }

    /// The view of tensor `name` in its shard.
    fn view(&self, name: &str) -> Result<safetensors::tensor::TensorView<'_>, CheckpointError> {
        let shard = self
            .index
            .shard_of(name)
            .ok_or_else(|| CheckpointError::MissingTensor {
                name: name.to_owned(),
            })?;
        let pos = self
            .shard_names
            .iter()
            .position(|n| n == shard)
            .expect("shard of a listed tensor");
        self.shards[pos]
            .tensor(name)
            .map_err(|_| CheckpointError::MissingTensor {
                name: name.to_owned(),
            })
    }

    /// A raw tensor as f32 `TensorData` (BF16 or F32 in the file), no dequantization.
    pub fn tensor_f32(&self, name: &str) -> Result<TensorData, CheckpointError> {
        let view = self.view(name)?;
        let shape: Shape = view.shape().into();
        let bytes = view.data();
        let data = match view.dtype() {
            safetensors::Dtype::F32 => {
                let v: Vec<f32> = bytes
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect();
                TensorData::new(v, shape)
            }
            safetensors::Dtype::BF16 => {
                let v: Vec<f32> = bytes
                    .chunks_exact(2)
                    .map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]])))
                    .collect();
                TensorData::new(v, shape)
            }
            other => {
                return Err(CheckpointError::Metadata {
                    field: name.to_owned(),
                    expected: format!(
                        "a BF16 or F32 tensor here ({other:?}); packed weights go through fp8_dequant or mxfp4_dequant"
                    ),
                });
            }
        };
        Ok(data)
    }

    /// Dequantize an FP8-block projection: `weight` BF16 `[out, in]` with `qscale` F32
    /// `[out, in/32]`; the effective weight is `bf16(w) * qscale` per row per block.
    pub fn fp8_dequant(&self, weight: &str, qscale: &str) -> Result<TensorData, CheckpointError> {
        let w = self.view(weight)?;
        let q = self.view(qscale)?;
        if w.dtype() != safetensors::Dtype::BF16 || q.dtype() != safetensors::Dtype::F32 {
            return Err(CheckpointError::Metadata {
                field: weight.to_owned(),
                expected: "a BF16 weight with an F32 qscale_weight".to_owned(),
            });
        }
        let [out, inp] = w.shape() else {
            return Err(CheckpointError::Metadata {
                field: weight.to_owned(),
                expected: "a rank-2 weight".to_owned(),
            });
        };
        let (out, inp) = (*out, *inp);
        if inp % BLOCK != 0 || q.shape() != [out, inp / BLOCK] {
            return Err(CheckpointError::Metadata {
                field: qscale.to_owned(),
                expected: "[out, in/32] scales for the weight".to_owned(),
            });
        }
        let wb = w.data();
        let qb = q.data();
        let mut scales = Vec::with_capacity(out * inp / BLOCK);
        for b in qb.chunks_exact(4) {
            let s = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            if !is_ue8m0_scale(s) {
                return Err(CheckpointError::Metadata {
                    field: format!("{qscale}[{}]", scales.len()),
                    expected: "a positive power-of-two UE8M0 scale".to_owned(),
                });
            }
            scales.push(s);
        }
        let mut data = Vec::with_capacity(out * inp);
        for r in 0..out {
            let wrow = &wb[r * inp * 2..][..inp * 2];
            let qrow = &scales[r * inp / BLOCK..][..inp / BLOCK];
            for j in 0..inp {
                let bits = u16::from_le_bytes([wrow[2 * j], wrow[2 * j + 1]]);
                data.push(bf16_to_f32(bits) * qrow[j / BLOCK]);
            }
        }
        Ok(TensorData::new(data, [out, inp]))
    }

    /// Dequantize an MXFP4 expert weight: `weight` U8 `[rows, cols/2]`, `scale` U8
    /// `[rows, cols/32]`; element `j` is the low nibble of byte `j/2` when `j` is
    /// even, the high nibble otherwise, times the E8M0 scale of block `j/32`.
    pub fn mxfp4_dequant(
        &self,
        weight: &str,
        scale: &str,
        rows: usize,
        cols: usize,
    ) -> Result<TensorData, CheckpointError> {
        if cols % BLOCK != 0 {
            return Err(CheckpointError::Metadata {
                field: weight.to_owned(),
                expected: "a column count that is a multiple of 32".to_owned(),
            });
        }
        let w = self.view(weight)?;
        let s = self.view(scale)?;
        if w.dtype() != safetensors::Dtype::U8
            || s.dtype() != safetensors::Dtype::U8
            || w.shape() != [rows, cols / 2]
            || s.shape() != [rows, cols / BLOCK]
        {
            return Err(CheckpointError::Metadata {
                field: weight.to_owned(),
                expected: format!("U8 [{rows}, {cols}/2] with U8 [{rows}, {cols}/32] scales"),
            });
        }
        let wb = w.data();
        let sb = s.data();
        let mut data = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            let wrow = &wb[r * cols / 2..][..cols / 2];
            let srow = &sb[r * cols / BLOCK..][..cols / BLOCK];
            for j in 0..cols {
                let byte = wrow[j >> 1];
                let code = if j & 1 == 0 { byte & 0xF } else { byte >> 4 };
                data.push(E2M1[code as usize] * e8m0_to_f32(srow[j / BLOCK]));
            }
        }
        Ok(TensorData::new(data, [rows, cols]))
    }
}

#[cfg(test)]
mod tests {
    use super::super::config::NemoChonkConfig;
    use super::super::inventory::{LayerPlan, TensorIndex, ValidationMode};
    use super::*;

    #[test]
    fn e8m0_and_e2m1_tables() {
        assert_eq!(e8m0_to_f32(0), f32::from_bits(0x0040_0000));
        assert_eq!(e8m0_to_f32(127), 1.0);
        assert_eq!(e8m0_to_f32(128), 2.0);
        assert!(e8m0_to_f32(0xFF).is_nan());
        assert_eq!(E2M1[0], 0.0);
        assert_eq!(E2M1[1], 0.5);
        assert_eq!(E2M1[7], 6.0);
        assert_eq!(E2M1[9], -0.5);
        assert_eq!(E2M1[15], -6.0);
    }

    #[test]
    fn bf16_roundtrip_is_exact() {
        assert_eq!(bf16_to_f32(0x3F80), 1.0);
        assert_eq!(bf16_to_f32(0xC000), -2.0);
        assert_eq!(bf16_to_f32(0x0000), 0.0);
    }

    #[test]
    fn ue8m0_scale_check() {
        assert!(is_ue8m0_scale(1.0));
        assert!(is_ue8m0_scale(0.5));
        assert!(is_ue8m0_scale(f32::from_bits(0x0040_0000)));
        assert!(!is_ue8m0_scale(0.0));
        assert!(!is_ue8m0_scale(-1.0));
        assert!(!is_ue8m0_scale(3.0));
        assert!(!is_ue8m0_scale(f32::NAN));
    }

    /// Write one safetensors shard holding `tensors`.
    fn write_shard(
        dir: &Path,
        name: &str,
        tensors: &[(&str, safetensors::Dtype, Vec<usize>, Vec<u8>)],
    ) {
        let mut header = String::from("{");
        let mut offset = 0u64;
        for (i, (tname, dtype, shape, bytes)) in tensors.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            let n = bytes.len() as u64;
            header.push_str(&format!(
                "\"{tname}\":{{\"dtype\":\"{dtype:?}\",\"shape\":{shape:?},\"data_offsets\":[{offset},{}]}}",
                offset + n
            ));
            offset += n;
        }
        header.push('}');
        let mut file = Vec::new();
        file.extend_from_slice(&(header.len() as u64).to_le_bytes());
        file.extend_from_slice(header.as_bytes());
        for (_, _, _, bytes) in tensors {
            file.extend_from_slice(bytes);
        }
        std::fs::write(dir.join(name), file).unwrap();
    }

    /// A complete valid fixture: params + index + shard, where `real` are the
    /// tensors with meaningful content and every other name the plan expects is
    /// a dummy (validation is by name).
    fn fixture(
        dir: &Path,
        real: Vec<(&str, safetensors::Dtype, Vec<usize>, Vec<u8>)>,
        pattern: &str,
        n_layers: usize,
    ) {
        std::fs::create_dir_all(dir).unwrap();
        let sharing = pattern
            .chars()
            .map(|c| if c == '*' { "full" } else { "off" })
            .collect::<Vec<_>>()
            .join(",");
        let params = format!(
            r#"{{"dim":64,"n_layers":{n_layers},"head_dim":64,"hidden_dim":128,"n_heads":1,"n_kv_heads":1,"vocab_size":8,"tied_embeddings":false,"hybrid_layer_pattern":"{pattern}","dsa":{{"sharing":"{sharing}"}},"moe":{{"num_experts":2,"num_shared_experts":0}},"vision_encoder":{{"num_hidden_layers":1}},"mtp":{{"n_layers":0}}}}"#
        );
        std::fs::write(dir.join("params.json"), &params).unwrap();
        let cfg = NemoChonkConfig::from_json_str(&params).unwrap();
        let seed_map = real
            .iter()
            .map(|(t, ..)| format!("\"{t}\":\"s\""))
            .collect::<Vec<_>>()
            .join(",");
        let seed = TensorIndex::from_json_str(&format!(
            r#"{{"metadata":{{"total_size":0}},"weight_map":{{{seed_map}}}}}"#
        ))
        .unwrap();
        let plan = LayerPlan::from_index(&seed, n_layers).unwrap();
        let expected =
            super::super::inventory::expected_for_test(&cfg, &plan, ValidationMode::TextOnly);
        let mut tensors = real;
        let mut names: Vec<(String, String)> = Vec::new();
        for name in expected {
            if tensors.iter().any(|(t, ..)| *t == name) {
                continue;
            }
            let leaked: &'static str = Box::leak(name.clone().into_boxed_str());
            tensors.push((
                leaked,
                safetensors::Dtype::F32,
                vec![1],
                0.0f32.to_le_bytes().to_vec(),
            ));
            names.push((name, "shard-00001-of-00001.safetensors".to_string()));
        }
        for (t, ..) in &tensors {
            names.push((
                t.to_string(),
                "shard-00001-of-00001.safetensors".to_string(),
            ));
        }
        write_shard(dir, "shard-00001-of-00001.safetensors", &tensors);
        let map = names
            .iter()
            .map(|(t, s)| format!("\"{t}\":\"{s}\""))
            .collect::<Vec<_>>()
            .join(",");
        std::fs::write(
            dir.join("consolidated.safetensors.index.json"),
            format!(r#"{{"metadata":{{"total_size":0}},"weight_map":{{{map}}}}}"#),
        )
        .unwrap();
    }

    #[test]
    fn fp8_dequant_applies_the_block_scale() {
        let dir = std::env::temp_dir().join(format!("nemochonk-w-{}", std::process::id()));
        // weight [1, 64] BF16, all 1.0 (0x3F80); qscale [1, 2] F32: 2.0 then 0.5.
        let mut w = Vec::new();
        for _ in 0..64 {
            w.extend_from_slice(&0x3F80u16.to_le_bytes());
        }
        let mut q = Vec::new();
        q.extend_from_slice(&2.0f32.to_le_bytes());
        q.extend_from_slice(&0.5f32.to_le_bytes());
        let ix = 0x3F80u16.to_le_bytes().to_vec(); // indexer marker so slot 0 is DSA
        fixture(
            &dir,
            vec![
                (
                    "layers.0.attention.wq.weight",
                    safetensors::Dtype::BF16,
                    vec![1, 64],
                    w,
                ),
                (
                    "layers.0.attention.wq.qscale_weight",
                    safetensors::Dtype::F32,
                    vec![1, 2],
                    q,
                ),
                (
                    "layers.0.attention.indexer.wk.weight",
                    safetensors::Dtype::BF16,
                    vec![1, 1],
                    ix,
                ),
            ],
            "*",
            1,
        );
        let (ckpt, plan) = Checkpoint::open(&dir).unwrap();
        assert_eq!(plan.len(), 1);
        let d = ckpt
            .fp8_dequant(
                "layers.0.attention.wq.weight",
                "layers.0.attention.wq.qscale_weight",
            )
            .unwrap();
        let v: Vec<f32> = d.to_vec::<f32>().unwrap();
        assert_eq!(v.len(), 64);
        assert_eq!(&v[..32], &[2.0; 32]);
        assert_eq!(&v[32..], &[0.5; 32]);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn mxfp4_dequant_reads_low_nibble_first() {
        let dir = std::env::temp_dir().join(format!("nemochonk-m-{}", std::process::id()));
        // One row, 32 cols: byte i holds cols 2i (low) and 2i+1 (high); all codes 1
        // (0.5), scale 127 -> 1.0, so every element is 0.5.
        fixture(
            &dir,
            vec![
                (
                    "layers.0.experts.0.w1.weight",
                    safetensors::Dtype::U8,
                    vec![1, 16],
                    vec![0x11; 16],
                ),
                (
                    "layers.0.experts.0.w1.weight_scale",
                    safetensors::Dtype::U8,
                    vec![1, 1],
                    vec![127],
                ),
                (
                    "layers.0.attention.q_conv1d.weight",
                    safetensors::Dtype::BF16,
                    vec![1, 1],
                    0x3F80u16.to_le_bytes().to_vec(),
                ),
            ],
            "ME",
            2,
        );
        let (ckpt, _) = Checkpoint::open(&dir).unwrap();
        let d = ckpt
            .mxfp4_dequant(
                "layers.0.experts.0.w1.weight",
                "layers.0.experts.0.w1.weight_scale",
                1,
                32,
            )
            .unwrap();
        assert_eq!(d.to_vec::<f32>().unwrap(), vec![0.5; 32]);
        std::fs::remove_dir_all(&dir).ok();

        // Code 9 in byte 0's high nibble is -0.5: col 0 = 0.5 (low nibble 1), col 1 = -0.5.
        let dir = std::env::temp_dir().join(format!("nemochonk-m2-{}", std::process::id()));
        fixture(
            &dir,
            vec![
                (
                    "layers.0.experts.0.w1.weight",
                    safetensors::Dtype::U8,
                    vec![1, 16],
                    vec![0x91; 16],
                ),
                (
                    "layers.0.experts.0.w1.weight_scale",
                    safetensors::Dtype::U8,
                    vec![1, 1],
                    vec![127],
                ),
                (
                    "layers.0.attention.q_conv1d.weight",
                    safetensors::Dtype::BF16,
                    vec![1, 1],
                    0x3F80u16.to_le_bytes().to_vec(),
                ),
            ],
            "ME",
            2,
        );
        let (ckpt, _) = Checkpoint::open(&dir).unwrap();
        let d = ckpt
            .mxfp4_dequant(
                "layers.0.experts.0.w1.weight",
                "layers.0.experts.0.w1.weight_scale",
                1,
                32,
            )
            .unwrap();
        let v = d.to_vec::<f32>().unwrap();
        assert_eq!(v[0], 0.5);
        assert_eq!(v[1], -0.5);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The real release: open, L0-validate, and dequantize a sample from each family.
    #[test]
    #[ignore = "needs the local checkpoint: NEMOCHONK_CHECKPOINT=/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview"]
    fn the_real_checkpoint_dequantizes() {
        let Ok(dir) = std::env::var("NEMOCHONK_CHECKPOINT") else {
            return;
        };
        let (ckpt, plan) = Checkpoint::open(Path::new(&dir)).unwrap();
        assert_eq!(plan.len(), 72);
        // An FP8 projection, an MXFP4 expert, and a raw BF16 embedding.
        let wq = ckpt
            .fp8_dequant(
                "layers.5.attention.wq.weight",
                "layers.5.attention.wq.qscale_weight",
            )
            .unwrap();
        assert_eq!(wq.shape.to_vec(), [4096, 3072]);
        let w1 = ckpt
            .mxfp4_dequant(
                "layers.5.experts.0.w1.weight",
                "layers.5.experts.0.w1.weight_scale",
                4096,
                768,
            )
            .unwrap();
        assert_eq!(w1.shape.to_vec(), [4096, 768]);
        let emb = ckpt.tensor_f32("tok_embeddings.weight").unwrap();
        assert_eq!(emb.shape.to_vec(), [262144, 3072]);
        for family in [&wq, &w1, &emb] {
            let v: Vec<f32> = family.to_vec::<f32>().unwrap();
            assert!(
                v.iter().step_by(v.len() / 4096 + 1).all(|x| x.is_finite()),
                "NaN/Inf in a dequantized tensor"
            );
        }
    }
}
