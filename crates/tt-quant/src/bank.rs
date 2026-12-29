//! Every matrix of a model in every block-float format, on disk.
//!
//! One safetensors file a layer, its tensors named `<matrix>/<format>` and held in BF16, which
//! holds every BFP8, BFP4 and BFP2 value exactly. A mix of formats is then a choice, made without
//! quantizing again: the benchmark's and the solver's.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use burn::tensor::{Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use rayon::prelude::*;
use safetensors::tensor::{Dtype, TensorView};
use serde::{Deserialize, Serialize};
use tt_layout::bfp::BfpFormat;
use tt_models::quant::{bfp_round_trip, Format};

use crate::calibrate::Moment;
use crate::gptq::Factor;
use crate::grid::nearest_matrix;
use crate::stages::{Matrix, Stages};

pub const FORMATS: [BfpFormat; 3] = [BfpFormat::Bfp8, BfpFormat::Bfp4, BfpFormat::Bfp2];

pub fn format_name(format: BfpFormat) -> &'static str {
    match format {
        BfpFormat::Bfp8 => "bfp8",
        BfpFormat::Bfp4 => "bfp4",
        BfpFormat::Bfp2 => "bfp2",
    }
}

pub fn plan_format(format: BfpFormat) -> Format {
    match format {
        BfpFormat::Bfp8 => Format::Bfp8,
        BfpFormat::Bfp4 => Format::Bfp4,
        BfpFormat::Bfp2 => Format::Bfp2,
    }
}

/// How a matrix's values are put on a format's grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Method {
    /// The card's packer on the checkpoint's values: what storing a weight does by itself.
    Packer,
    /// [`crate::grid`]: rounded to nearest under the best exponent, no calibration.
    Nearest,
    /// [`crate::gptq`].
    Gptq,
}

pub const METHODS: [Method; 3] = [Method::Packer, Method::Nearest, Method::Gptq];

impl Method {
    pub fn name(self) -> &'static str {
        match self {
            Method::Packer => "packer",
            Method::Nearest => "nearest",
            Method::Gptq => "gptq",
        }
    }
}

/// `w` `[_, n]` rounded without calibration.
pub fn rounded(w: &[f32], n: usize, format: BfpFormat, method: Method) -> Vec<f32> {
    match method {
        Method::Packer => bfp_round_trip(w, n, plan_format(format)),
        Method::Nearest => nearest_matrix(w, n, format),
        Method::Gptq => panic!("GPTQ rounds against a second moment"),
    }
}

/// What one matrix loses: the squared error of its product over the calibration inputs as a share
/// of the product's own square, by format and method.
pub type Losses = BTreeMap<String, f64>;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Index {
    pub model: String,
    /// SHA-256 of the calibration set's file.
    pub calibration: String,
    pub calibration_tokens: usize,
    /// The model was [`Whole::equalized`](crate::stages::Whole::equalized) first.
    #[serde(default)]
    pub equalized: bool,
    /// By matrix, then `<format>/<method>`.
    pub losses: BTreeMap<String, Losses>,
}

pub struct Bank {
    dir: PathBuf,
    pub index: Index,
}

/// One matrix of a bank in one format, read from its file as it is asked for.
pub struct Held {
    map: memmap2::Mmap,
    at: usize,
    /// `[inputs, outputs]`, and the other way around.
    pub dims: [usize; 2],
    pub turned: [usize; 2],
}

impl Held {
    /// Input `row`'s values from output `from` on.
    pub fn read(&self, row: usize, from: usize, out: &mut [f32]) {
        let [k, n] = self.dims;
        assert!(
            row < k && from + out.len() <= n,
            "past a matrix of {k} by {n}"
        );
        let at = self.at + 2 * (row * n + from);
        let words = self.map[at..at + 2 * out.len()].chunks_exact(2);
        for (o, w) in out.iter_mut().zip(words) {
            *o = f32::from_bits((u16::from_le_bytes([w[0], w[1]]) as u32) << 16);
        }
    }
}

fn values(t: Tensor<Flex, 2>) -> Vec<f32> {
    t.into_data().to_vec::<f32>().expect("an F32 matrix")
}

fn layer_file(dir: &Path, layer: usize) -> PathBuf {
    dir.join(format!("layer-{layer:03}.safetensors"))
}

impl Bank {
    pub fn open(dir: &Path) -> Result<Self, String> {
        let path = dir.join("index.json");
        let text = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let index =
            serde_json::from_slice(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Self {
            dir: dir.to_path_buf(),
            index,
        })
    }

    /// Quantizes every matrix of `model`'s first `depth` layers (`equalized` or not) into `dir`, in
    /// each of `formats`, each layer against its `moments` over a calibration set, given by its
    /// digest and tokens. A bank of the same set that stopped part way goes on from its first layer
    /// that lacks a format: `moments` is asked for those alone, in order.
    #[allow(clippy::too_many_arguments)]
    pub fn build<M: Stages>(
        dir: &Path,
        name: &str,
        model: &M,
        depth: usize,
        formats: &[BfpFormat],
        calibration: (&str, usize),
        equalized: bool,
        mut moments: impl FnMut(usize) -> Result<BTreeMap<String, Moment>, String>,
    ) -> Result<Self, String> {
        let (calibration, calibration_tokens) = calibration;
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let mut bank = match Self::open(dir) {
            Ok(b)
                if (&*b.index.calibration, &*b.index.model, b.index.equalized)
                    == (calibration, name, equalized) =>
            {
                b
            }
            Ok(b) => {
                return Err(format!(
                    "{} holds {} calibrated on {}, equalized: {}: name another directory",
                    dir.display(),
                    b.index.model,
                    b.index.calibration,
                    b.index.equalized
                ))
            }
            Err(_) => Self {
                dir: dir.to_path_buf(),
                index: Index {
                    model: name.to_string(),
                    calibration: calibration.to_string(),
                    calibration_tokens,
                    equalized,
                    losses: BTreeMap::new(),
                },
            },
        };
        let matrices = model.matrices();
        let from = (0..depth)
            .take_while(|&l| {
                layer_file(dir, l).exists()
                    && matrices
                        .iter()
                        .filter(|m| m.layer == l)
                        .all(|m| bank.has(m, formats))
            })
            .count();
        for layer in from..depth {
            let mut moments = moments(layer)?;
            let started = std::time::Instant::now();
            let mut tensors: Vec<(String, [usize; 2], Vec<u8>)> = Vec::new();
            let here: Vec<&Matrix> = matrices.iter().filter(|m| m.layer == layer).collect();
            let sites: std::collections::BTreeSet<&str> = here.iter().map(|m| m.site).collect();
            for site in sites {
                let moment = moments
                    .remove(site)
                    .unwrap_or_else(|| panic!("layer {layer} has no site '{site}'"));
                let factor = Factor::new(&moment.sum, moment.width);
                drop(moment);
                for m in here.iter().filter(|m| m.site == site) {
                    let w = model.weight(&m.name);
                    let [k, n] = w.dims();
                    let w = values(w);
                    let whole = factor.squared(&w, n);
                    // The layer's file is written anew: what it no longer holds has no loss either.
                    let losses = bank.index.losses.entry(m.name.clone()).or_default();
                    losses.clear();
                    for &format in formats {
                        for method in METHODS {
                            let q = match method {
                                Method::Gptq => factor.round(&w, n, format).values,
                                _ => rounded(&w, n, format, method),
                            };
                            let e: Vec<f32> = q.iter().zip(&w).map(|(q, w)| q - w).collect();
                            losses.insert(
                                format!("{}/{}", format_name(format), method.name()),
                                factor.squared(&e, n) / whole,
                            );
                            if method == Method::Gptq {
                                let name = format!("{}/{}", m.name, format_name(format));
                                tensors.push((name, [k, n], bf16(&q)));
                            }
                        }
                    }
                }
            }
            bank.write(layer, &tensors)?;
            eprintln!("layer {layer}: quantized in {:.1?}", started.elapsed());
        }
        Ok(bank)
    }

    /// Whether matrix `m` was quantized in each of `formats`.
    pub fn has(&self, m: &Matrix, formats: &[BfpFormat]) -> bool {
        let key = |f: &BfpFormat| format!("{}/{}", format_name(*f), Method::Gptq.name());
        (self.index.losses.get(&m.name))
            .is_some_and(|l| formats.iter().all(|f| l.contains_key(&key(f))))
    }

    fn write(&self, layer: usize, tensors: &[(String, [usize; 2], Vec<u8>)]) -> Result<(), String> {
        let views = tensors
            .iter()
            .map(|(name, dims, bytes)| {
                TensorView::new(Dtype::BF16, dims.to_vec(), bytes)
                    .map(|v| (name.as_str(), v))
                    .map_err(|e| e.to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        // Written whole under another name first, so a file that exists is complete.
        let path = layer_file(&self.dir, layer);
        let part = path.with_extension("part");
        safetensors::serialize_to_file(views, None, &part).map_err(|e| e.to_string())?;
        std::fs::rename(&part, &path).map_err(|e| e.to_string())?;
        let index = serde_json::to_vec_pretty(&self.index).map_err(|e| e.to_string())?;
        std::fs::write(self.dir.join("index.json"), index).map_err(|e| e.to_string())
    }

    fn map(&self, layer: usize) -> Result<memmap2::Mmap, String> {
        let path = layer_file(&self.dir, layer);
        let at = |e: std::io::Error| format!("{}: {e}", path.display());
        let file = std::fs::File::open(&path).map_err(at)?;
        // SAFETY: a bank's files are written whole and renamed into place, never changed.
        unsafe { memmap2::Mmap::map(&file) }.map_err(at)
    }

    /// Matrix `m` as GPTQ left it in `format`.
    pub fn held(&self, m: &Matrix, format: BfpFormat) -> Result<Held, String> {
        let map = self.map(m.layer)?;
        let name = format!("{}/{}", m.name, format_name(format));
        let (at, dims) = {
            let tensors = safetensors::SafeTensors::deserialize(&map).map_err(|e| e.to_string())?;
            let t = tensors.tensor(&name).map_err(|e| format!("{name}: {e}"))?;
            let at = t.data().as_ptr() as usize - map.as_ptr() as usize;
            (at, [t.shape()[0], t.shape()[1]])
        };
        let turned = [dims[1], dims[0]];
        Ok(Held {
            map,
            at,
            dims,
            turned,
        })
    }

    /// `[inputs, outputs]` of matrix `m`, held in any format.
    pub fn dims(&self, m: &Matrix) -> Result<[usize; 2], String> {
        let format = FORMATS.into_iter().find(|f| self.has(m, &[*f]));
        let format = format.ok_or(format!("the bank has no {}", m.name))?;
        Ok(self.held(m, format)?.dims)
    }

    /// The GPTQ matrices `wanted` names, each in its format, as F32 tensors.
    pub fn load(
        &self,
        wanted: &[(&Matrix, BfpFormat)],
    ) -> Result<HashMap<String, Tensor<Flex, 2>>, String> {
        let mut by_layer: BTreeMap<usize, Vec<(&Matrix, BfpFormat)>> = BTreeMap::new();
        for &(m, f) in wanted {
            by_layer.entry(m.layer).or_default().push((m, f));
        }
        let mut out = HashMap::new();
        for (layer, wanted) in by_layer {
            let path = layer_file(&self.dir, layer);
            let at = |e: String| format!("{}: {e}", path.display());
            let map = self.map(layer)?;
            let tensors =
                safetensors::SafeTensors::deserialize(&map).map_err(|e| at(e.to_string()))?;
            for (m, format) in wanted {
                let t = tensors
                    .tensor(&format!("{}/{}", m.name, format_name(format)))
                    .map_err(|e| at(e.to_string()))?;
                let dims = [t.shape()[0], t.shape()[1]];
                out.insert(m.name.clone(), tensor(widen(t.data()), dims));
            }
        }
        Ok(out)
    }
}

pub fn tensor(values: Vec<f32>, dims: [usize; 2]) -> Tensor<Flex, 2> {
    Tensor::from_data(TensorData::new(values, dims), &FlexDevice)
}

/// BF16's bytes for values it holds exactly.
pub fn bf16(values: &[f32]) -> Vec<u8> {
    let mut out = vec![0u8; 2 * values.len()];
    out.par_chunks_mut(8192)
        .zip(values.par_chunks(4096))
        .for_each(|(o, v)| {
            for (o, v) in o.chunks_exact_mut(2).zip(v) {
                let bits = v.to_bits();
                assert_eq!(bits & 0xffff, 0, "{v} is not a BF16 value");
                o.copy_from_slice(&((bits >> 16) as u16).to_le_bytes());
            }
        });
    out
}

fn widen(bytes: &[u8]) -> Vec<f32> {
    bytes
        .par_chunks_exact(2)
        .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
        .collect()
}
