//! Loading the checkpoint onto the module, whole or a prelude of its layers.

use std::path::Path;
use std::sync::Arc;

use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Tensor, TensorData};

use super::config::InklingConfig;
use super::expert_bank::ExpertBank;
use super::Inkling;
use crate::load::{weights_files, LoadError, Loaded};

/// The checkpoint: its directory under `vendor/weights/` and its file.
pub(super) const INKLING_FILES: (&str, &str) =
    ("inkling-2-mini", "model-00001-of-00001.safetensors");

// ---------------------------------------------------------------------------------------------
// Construction and loading.

/// Widens every float parameter to F32 that is not F32 already, but for the tables when
/// `keep_tables` (the BF16 embedding table and head of [`Inkling::pretrained_for_inference`]).
struct ToF32 {
    keep_tables: bool,
    path: Vec<String>,
}

impl<B: Backend> ModuleMapper<B> for ToF32 {
    fn enter_module(&mut self, name: &str, _container: &str) {
        self.path.push(name.to_string());
    }

    fn exit_module(&mut self, _name: &str, _container: &str) {
        self.path.pop();
    }

    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        let table = matches!(
            self.path.first().map(String::as_str),
            Some("embed" | "unembed")
        );
        if self.keep_tables && table {
            return param;
        }
        param.map(|t| {
            if t.dtype() == DType::F32 {
                t
            } else {
                t.cast(DType::F32)
            }
        })
    }
}

impl<B: Backend> Inkling<B> {
    /// The pretrained checkpoint (`cargo xtask fetch-weights --model inkling-2-mini`) with the shape
    /// `config` gives (the whole model, or a [`InklingConfig::prelude`]), in F32, its experts in an
    /// [`ExpertBank`]. Every tensor of the file is consumed but the vision tower's and the experts'
    /// (the bank reads those), and those of layers a prelude drops.
    pub fn pretrained(
        config: &InklingConfig,
        device: &B::Device,
    ) -> Result<(Self, Loaded), LoadError> {
        let path = weights_files(INKLING_FILES.0, &[INKLING_FILES.1]);
        let bank = ExpertBank::open(&path[0], config)?;
        Self::load(config, device, path, bank, false)
    }

    pub(super) fn load(
        config: &InklingConfig,
        device: &B::Device,
        path: Vec<std::path::PathBuf>,
        bank: ExpertBank,
        bf16_tables: bool,
    ) -> Result<(Self, Loaded), LoadError> {
        Self::load_in(config, device, path, bank, bf16_tables, 1)
    }

    /// [`Self::load`] with the tables in `parts` pieces of the vocabulary (1: whole).
    pub(super) fn load_in(
        config: &InklingConfig,
        device: &B::Device,
        path: Vec<std::path::PathBuf>,
        bank: ExpertBank,
        bf16_tables: bool,
        parts: usize,
    ) -> Result<(Self, Loaded), LoadError> {
        let model = Self::skeleton(config, device);
        let (model, loaded, stashed) =
            load_checkpoint(model, &path[0], config, bf16_tables, parts > 1)?;
        let mut model = model
            .map(&mut ToF32 {
                keep_tables: bf16_tables,
                path: Vec::new(),
            })
            .prepared();
        model.files = burn_tt::snapshot::files(&path).unwrap_or_default();
        // The pieces, each `width` rows of the vocabulary (whole tiles), the last the rest.
        let width = config.vocab.div_ceil(parts).div_ceil(32) * 32;
        for (name, bits, shape) in stashed {
            let bf16 = |v: Vec<u32>, shape: [usize; 2]| {
                let v: Vec<burn::tensor::bf16> = v
                    .into_iter()
                    .map(|b| burn::tensor::bf16::from_bits(b as u16))
                    .collect();
                // BF16 named: `from_data` with a bare device converts to the default float dtype.
                Param::from_tensor(Tensor::<B, 2>::from_data(
                    TensorData::new(v, shape),
                    (device, DType::BF16),
                ))
            };
            let (r, c) = (shape[0], shape[1]);
            if name.ends_with(".unembed.weight") {
                // `[hidden, vocab]`: pieces of columns.
                model.unembed_parts = (0..c)
                    .step_by(width)
                    .map(|j0| {
                        let w = width.min(c - j0);
                        let mut v = Vec::with_capacity(r * w);
                        for i in 0..r {
                            v.extend_from_slice(&bits[i * c + j0..i * c + j0 + w]);
                        }
                        bf16(v, [r, w])
                    })
                    .collect();
            } else {
                // `[vocab, hidden]`: pieces of rows.
                model.embed_parts = (0..r)
                    .step_by(width)
                    .map(|i0| {
                        let n = width.min(r - i0);
                        bf16(bits[i0 * c..(i0 + n) * c].to_vec(), [n, c])
                    })
                    .collect();
            }
        }
        model.bank = Some(Arc::new(bank));
        if bf16_tables {
            model.tables_are_bf16()?;
        }
        Ok((model, loaded))
    }

    /// Refuses, by name, a table that reached the device as anything but the BF16 asked for: a
    /// widened table costs its bytes twice in GDDR on every card and in every head read.
    pub(super) fn tables_are_bf16(&self) -> Result<(), LoadError> {
        // Only the tables in use: a whole table beside its pieces is a skeleton parameter never
        // made, and its `val` would make it.
        let mut tables = Vec::new();
        if self.embed_parts.is_empty() {
            tables.push(("embed", self.embed.weight.val().dtype()));
        }
        if self.unembed_parts.is_empty() {
            tables.push(("unembed", self.unembed.weight.val().dtype()));
        }
        tables.extend(
            self.embed_parts
                .iter()
                .map(|p| ("an embed piece", p.val().dtype())),
        );
        tables.extend(
            self.unembed_parts
                .iter()
                .map(|p| ("an unembed piece", p.val().dtype())),
        );
        let wrong: Vec<String> = tables
            .into_iter()
            .filter(|&(_, d)| d != DType::BF16)
            .map(|(name, d)| format!("{name} is {d:?} on the device, not the BF16 table asked for"))
            .collect();
        if wrong.is_empty() {
            Ok(())
        } else {
            Err(LoadError::Mismatch(wrong))
        }
    }
}

/// The checkpoint's name of a parameter at `path` (the module's), and whether the file holds it
/// transposed (a PyTorch `Linear`'s `[out, in]`).
fn checkpoint_name(path: &[String], containers: &[String]) -> (String, bool) {
    let joined = path.join(".");
    let linear = containers.last().is_some_and(|c| c.ends_with("Linear"));
    let field = |i: usize| path.get(i).map(String::as_str);
    let name = match (field(0), field(2)) {
        (Some("layers"), Some("attn_query" | "attn_queries")) => {
            let layer: usize = path[1].parse().expect("a layer index");
            format!("attn_res.attn_queries.{}", layer - 1)
        }
        (Some("layers"), Some("mlp_query")) => format!("attn_res.mlp_queries.{}", path[1]),
        (Some("layers"), Some("mlp")) if field(3) == Some("gate_bias") => {
            format!("layers.{}.mlp.gate.bias", path[1])
        }
        (Some("layers"), Some("controllers")) => {
            // `controllers.attn.down.weight` is the file's `controllers.attn.down_weight`.
            format!(
                "layers.{}.controllers.{}.{}_weight",
                path[1], path[3], path[4]
            )
        }
        (Some("layers"), Some("attn"))
            if field(4) == Some("weight_proj") && field(5) == Some("weight") =>
        {
            format!("layers.{}.attn.{}.weight_proj", path[1], path[3])
        }
        (Some("output_query"), _) => "attn_res.output_query".into(),
        (Some("message_queries"), _) => "middle_cycle_cross_pass_queries".into(),
        (Some("message_kv_queries"), _) => "middle_cycle_cross_pass_kv_queries".into(),
        _ => joined,
    };
    (format!("model.llm.{name}"), linear)
}

/// Fills a module's float parameters from the mapped checkpoint by [`checkpoint_name`], each in the
/// file's values (BF16 or F32, read as F32), refusing a missing tensor or a shape mismatch.
struct FromCheckpoint<'a> {
    tensors: &'a safetensors::SafeTensors<'a>,
    /// The embedding table and the head kept in the file's BF16 (logical BF16 tensors).
    bf16_tables: bool,
    /// The tables' values set aside (BF16 bits, the head transposed) rather than made whole on the
    /// device: [`Inkling::pretrained_for_inference_in_parts`] makes them pieces.
    stash_tables: bool,
    stashed: Vec<(String, Vec<u32>, Vec<usize>)>,
    path: Vec<String>,
    containers: Vec<String>,
    consumed: Vec<String>,
    problems: Vec<String>,
}

impl<B: Backend> ModuleMapper<B> for FromCheckpoint<'_> {
    fn enter_module(&mut self, name: &str, container: &str) {
        self.path.push(name.to_string());
        self.containers.push(container.to_string());
    }

    fn exit_module(&mut self, _name: &str, _container: &str) {
        self.path.pop();
        self.containers.pop();
    }

    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        if self.path.first().is_some_and(|f| f.starts_with("ones_")) {
            return param; // the unit norms' constants, not the checkpoint's
        }
        // The container a field is entered with is the struct that holds it: a `Linear`'s
        // `weight` is entered with `Struct:Linear`.
        let (name, transposed) = checkpoint_name(&self.path, &self.containers);
        let view = match self.tensors.tensor(&name) {
            Ok(v) => v,
            Err(_) => {
                self.problems.push(format!(
                    "'{}' ({name}) is not in the file",
                    self.path.join(".")
                ));
                return param;
            }
        };
        // The shape without initialising the parameter: a lazy one is never made on the device,
        // so nothing but the checkpoint's values takes room there.
        let want = param.lazy_shape().to_vec();
        let device = param.lazy_device();
        let table = matches!(
            name.as_str(),
            "model.llm.embed.weight" | "model.llm.unembed.weight"
        );
        let bf16 = view.dtype() == safetensors::Dtype::BF16;
        let mut shape = view.shape().to_vec();
        let transpose = |bits: Vec<u32>, shape: &mut Vec<usize>| -> Vec<u32> {
            if !(transposed && shape.len() == 2) {
                return bits;
            }
            let (r, c) = (shape[0], shape[1]);
            let mut t = vec![0u32; r * c];
            for i in 0..r {
                for j in 0..c {
                    t[j * r + i] = bits[i * c + j];
                }
            }
            *shape = vec![c, r];
            t
        };
        let bits: Vec<u32> = match view.dtype() {
            safetensors::Dtype::BF16 => view
                .data()
                .chunks(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]) as u32)
                .collect(),
            safetensors::Dtype::F32 => view
                .data()
                .chunks(4)
                .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
            other => {
                self.problems.push(format!("'{name}' is {other:?}"));
                return param;
            }
        };
        let bits = transpose(bits, &mut shape);
        if shape != want {
            self.problems
                .push(format!("'{name}' is {shape:?}, the module's {want:?}"));
            return param;
        }
        if table && self.stash_tables {
            assert!(bf16, "the checkpoint's tables are BF16");
            self.stashed.push((name.clone(), bits, want));
            self.consumed.push(name);
            return param; // never made on the device
        }
        let data = if bf16 && table && self.bf16_tables {
            let v: Vec<burn::tensor::bf16> = bits
                .iter()
                .map(|&b| burn::tensor::bf16::from_bits(b as u16))
                .collect();
            TensorData::new(v, want)
        } else if bf16 {
            let v: Vec<f32> = bits.iter().map(|&b| f32::from_bits(b << 16)).collect();
            TensorData::new(v, want)
        } else {
            let v: Vec<f32> = bits.iter().map(|&b| f32::from_bits(b)).collect();
            TensorData::new(v, want)
        };
        self.consumed.push(name);
        // The data's own dtype (a kept table BF16): `from_data` with a bare device would convert
        // to the default float dtype, holding (and reading) the table at twice its bytes.
        let dtype = data.dtype;
        Param::from_tensor(Tensor::from_data(data, (&device, dtype)))
    }
}

/// `model` with every float parameter read from the checkpoint at `path` (F32 values), strictly: a
/// parameter the file lacks, a shape that differs, or a tensor of the file nothing reads is an
/// error, but for the experts (an [`ExpertBank`] reads them), the vision tower and the layers a
/// prelude drops.
#[allow(clippy::type_complexity)]
fn load_checkpoint<B: Backend>(
    model: Inkling<B>,
    path: &Path,
    cfg: &InklingConfig,
    bf16_tables: bool,
    stash_tables: bool,
) -> Result<(Inkling<B>, Loaded, Vec<(String, Vec<u32>, Vec<usize>)>), LoadError> {
    let f = std::fs::File::open(path).map_err(|e| LoadError::Store(e.to_string()))?;
    // SAFETY: the pinned checkpoint is read-only and verified; nothing writes it while mapped.
    let file = unsafe { memmap2::Mmap::map(&f) }.map_err(|e| LoadError::Store(e.to_string()))?;
    let tensors = safetensors::SafeTensors::deserialize(&file)
        .map_err(|e| LoadError::Store(e.to_string()))?;
    let mut mapper = FromCheckpoint {
        tensors: &tensors,
        bf16_tables,
        stash_tables,
        stashed: Vec::new(),
        path: Vec::new(),
        containers: Vec::new(),
        consumed: Vec::new(),
        problems: Vec::new(),
    };
    let model = model.map(&mut mapper);
    let consumed: std::collections::HashSet<&str> =
        mapper.consumed.iter().map(String::as_str).collect();
    let mut problems = mapper.problems.clone();
    let layer_of = |name: &str, prefix: &str| {
        name.strip_prefix(prefix)
            .and_then(|rest| rest.split('.').next())
            .and_then(|i| i.parse::<usize>().ok())
    };
    let looped = cfg.loop_len() > 0;
    let dropped = |name: &str| {
        layer_of(name, "model.llm.layers.").is_some_and(|i| i >= cfg.layers)
            || layer_of(name, "model.llm.attn_res.attn_queries.")
                .is_some_and(|i| i + 1 >= cfg.layers)
            || layer_of(name, "model.llm.attn_res.mlp_queries.").is_some_and(|i| i >= cfg.layers)
            || (!looped && name.starts_with("model.llm.middle_cycle_cross_pass_"))
    };
    let mut ignored = Vec::new();
    for name in tensors.names() {
        if consumed.contains(name) {
            continue;
        }
        if name.starts_with("model.visual.") || name.contains(".mlp.experts.") || dropped(name) {
            ignored.push(name.to_string());
        } else {
            problems.push(format!(
                "'{name}' is in the file and the model has no such parameter"
            ));
        }
    }
    if problems.is_empty() {
        let stashed = std::mem::take(&mut mapper.stashed);
        Ok((
            model,
            Loaded {
                applied: consumed.len(),
                ignored,
            },
            stashed,
        ))
    } else {
        Err(LoadError::Mismatch(problems))
    }
}
