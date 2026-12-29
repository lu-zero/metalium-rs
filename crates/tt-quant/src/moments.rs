//! A model's calibration moments on disk, a file a layer: what a card computes in minutes, kept so that
//! the rounding, which takes the host hours, needs no card and can be done again.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use burn::tensor::{Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use rayon::prelude::*;
use safetensors::tensor::{Dtype, TensorView};
use serde::{Deserialize, Serialize};

use crate::calibrate::{Activations, Moment, Sequence};
use crate::stages::Stages;

type Hidden = Tensor<Flex, 3>;
/// A tensor of a file: name, shape, values.
type Named = (String, Vec<usize>, Vec<f32>);

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Index {
    pub model: String,
    /// SHA-256 of the calibration set's file.
    pub calibration: String,
}

pub struct Moments {
    dir: PathBuf,
    pub index: Index,
}

impl Moments {
    /// The moments in `dir`, made there if there are none; another model's or set's are refused.
    pub fn open(dir: &Path, index: Index) -> Result<Self, String> {
        let path = dir.join("index.json");
        let at = |e: String| format!("{}: {e}", path.display());
        match std::fs::read(&path) {
            Ok(text) => {
                let held: Index = serde_json::from_slice(&text).map_err(|e| at(e.to_string()))?;
                if held != index {
                    return Err(at(format!("holds {held:?}, not {index:?}")));
                }
            }
            Err(_) => {
                std::fs::create_dir_all(dir).map_err(|e| at(e.to_string()))?;
                let text = serde_json::to_vec_pretty(&index).map_err(|e| e.to_string())?;
                std::fs::write(&path, text).map_err(|e| at(e.to_string()))?;
            }
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            index,
        })
    }

    fn layer_file(&self, layer: usize) -> PathBuf {
        self.dir.join(format!("layer-{layer:03}.safetensors"))
    }

    fn entering_file(&self, layer: usize) -> PathBuf {
        self.dir.join(format!("entering-{layer:03}.safetensors"))
    }

    pub fn has(&self, layer: usize) -> bool {
        self.layer_file(layer).exists()
    }

    /// Runs layers up to `to` of `model` over `sequences` by `on`, from the first one not here. What
    /// enters the next is kept, so another call goes on from there.
    pub fn fill<M: Stages>(
        &self,
        model: &M,
        sequences: &[Sequence],
        to: usize,
        on: &mut impl Activations,
    ) -> Result<(), String> {
        let from = (0..to).take_while(|&l| self.has(l)).count();
        if from == to {
            return Ok(());
        }
        let mut hidden: Vec<Hidden> = match from {
            0 => sequences.iter().map(|s| model.embed(&s.tokens)).collect(),
            _ => read(&self.entering_file(from))?
                .into_iter()
                .map(|(_, dims, v)| Hidden::from_data(TensorData::new(v, dims), &FlexDevice))
                .collect(),
        };
        for layer in from..to {
            let started = std::time::Instant::now();
            let moments = on.layer(layer, &mut hidden)?;
            let ran = started.elapsed();
            self.write(layer, &moments)?;
            let entering: Vec<_> = hidden
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    let v = x.to_data().to_vec::<f32>().expect("F32 activations");
                    (format!("{i:06}"), x.dims().to_vec(), v)
                })
                .collect();
            write(&self.entering_file(layer + 1), &entering)?;
            let _ = std::fs::remove_file(self.entering_file(layer));
            eprintln!(
                "layer {layer}: moments in {ran:.1?}, kept in {:.1?}",
                started.elapsed() - ran
            );
        }
        Ok(())
    }

    /// Each moment's lower triangle, row after row.
    fn write(&self, layer: usize, moments: &BTreeMap<String, Moment>) -> Result<(), String> {
        let packed: Vec<_> = moments
            .iter()
            .map(|(site, m)| {
                let rows = m.sum.chunks(m.width).enumerate();
                let lower: Vec<f32> = rows.flat_map(|(i, r)| &r[..=i]).copied().collect();
                let name = format!("{site}/{}/{}", m.width, m.tokens);
                (name, vec![lower.len()], lower)
            })
            .collect();
        write(&self.layer_file(layer), &packed)
    }

    pub fn read(&self, layer: usize) -> Result<BTreeMap<String, Moment>, String> {
        let path = self.layer_file(layer);
        let whole = |(name, _, lower): Named| {
            let mut parts = name.split('/');
            let site = parts.next()?.to_string();
            let mut number = || parts.next()?.parse::<usize>().ok();
            let (width, tokens) = (number()?, number()?);
            let mut sum = vec![0f32; width * width];
            for (i, row) in sum.chunks_mut(width).enumerate() {
                row[..=i].copy_from_slice(&lower[i * (i + 1) / 2..][..=i]);
            }
            Some((site, Moment { width, tokens, sum }))
        };
        let read = read(&path)?.into_iter().map(whole);
        read.collect::<Option<_>>()
            .ok_or(format!("{}: not a file of moments", path.display()))
    }
}

fn write(path: &Path, tensors: &[Named]) -> Result<(), String> {
    let at = |e: String| format!("{}: {e}", path.display());
    let bytes: Vec<Vec<u8>> = tensors
        .iter()
        .map(|(_, _, v)| v.par_iter().flat_map_iter(|v| v.to_le_bytes()).collect())
        .collect();
    let views = tensors
        .iter()
        .zip(&bytes)
        .map(|((name, dims, _), b)| {
            TensorView::new(Dtype::F32, dims.clone(), b)
                .map(|v| (name.as_str(), v))
                .map_err(|e| at(e.to_string()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    // Whole under another name first, so a file that exists is complete.
    let part = path.with_extension("part");
    safetensors::serialize_to_file(views, None, &part).map_err(|e| at(e.to_string()))?;
    std::fs::rename(&part, path).map_err(|e| at(e.to_string()))
}

/// A file's tensors in the order of their names.
fn read(path: &Path) -> Result<Vec<Named>, String> {
    let at = |e: String| format!("{}: {e}", path.display());
    let bytes = std::fs::read(path).map_err(|e| at(e.to_string()))?;
    let held = safetensors::SafeTensors::deserialize(&bytes).map_err(|e| at(e.to_string()))?;
    let mut out: Vec<_> = held
        .tensors()
        .into_iter()
        .map(|(name, t)| {
            let four = |b: &[u8]| f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            let v = t.data().par_chunks_exact(4).map(four).collect();
            (name, t.shape().to_vec(), v)
        })
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}
