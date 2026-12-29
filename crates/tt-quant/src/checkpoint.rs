//! A quantized model written as a checkpoint: the base model's file with this one's parameters in
//! place of its own, and the manifest that names each matrix's format.
//!
//! The matrices' values are on their formats' grids and BF16 holds them, so the file loads as the
//! base model does and stores without loss.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::Path;

use safetensors::tensor::{Dtype, TensorView, View};
use tt_layout::bfp::BfpFormat;
use tt_models::quant::{Format, Kept, QuantManifest};

use crate::bank::{bf16, plan_format, Bank, Held};
use crate::stages::{Matrix, Whole};

/// A tensor of the file that is not the base's: its type, shape and bytes.
type Replaced = (Dtype, Vec<usize>, Vec<u8>);

/// The goal a mix was chosen for and what it kept, where it was.
pub type Chosen = Option<(String, Kept)>;

/// What the model was made from.
pub struct Origin<'a> {
    /// The base model's file.
    pub source: &'a Path,
    /// Its name, and the SHA-256 of the calibration set.
    pub model: String,
    pub calibration: String,
}

/// Writes `model`, its matrices held as `formats` says (by stored matrix), into the directory
/// `out`, which is then one like the base's. `file_name` is a parameter path's name in the file,
/// and whether the file has it the other way around: `[outputs, inputs]`.
pub fn write<M: Whole>(
    out: &Path,
    origin: Origin,
    file_name: impl Fn(&str) -> (String, bool),
    model: &M,
    formats: &BTreeMap<String, BfpFormat>,
    chosen: Chosen,
) -> Result<(), String> {
    let at = |p: &Path, e: String| format!("{}: {e}", p.display());
    let replaced: BTreeMap<String, Replaced> = model
        .parameters()
        .iter()
        .map(|name| {
            let (dims, v) = model.values(name);
            let (file, turned) = file_name(name);
            let (dims, v) = match (turned, &dims[..]) {
                (true, &[k, n]) => {
                    let turned = (0..n).flat_map(|c| (0..k).map(move |r| (r, c)));
                    (vec![n, k], turned.map(|(r, c)| v[r * n + c]).collect())
                }
                _ => (dims, v),
            };
            // A tuned gain is the one kind of value BF16 may not hold.
            if v.iter().all(|v| v.to_bits() & 0xffff == 0) {
                (file, (Dtype::BF16, dims, bf16(&v)))
            } else {
                let bytes = v.iter().flat_map(|v| v.to_le_bytes()).collect();
                (file, (Dtype::F32, dims, bytes))
            }
        })
        .collect();
    std::fs::create_dir_all(out).map_err(|e| at(out, e.to_string()))?;
    splice(origin.source, &out.join("model.safetensors"), &replaced)?;
    manifest(origin.model, origin.calibration, formats, chosen).write(out)
}

fn manifest(
    base_model: String,
    calibration: String,
    formats: &BTreeMap<String, BfpFormat>,
    chosen: Chosen,
) -> QuantManifest {
    let mut named: BTreeMap<String, Format> = formats
        .iter()
        .map(|(name, f)| (name.clone(), plan_format(*f)))
        .collect();
    // The contract's table: BF16, read by its lookup and a tied head.
    named.insert("embed_tokens.weight".into(), Format::Bf16);
    QuantManifest {
        format_version: QuantManifest::VERSION,
        base_model,
        calibration,
        formats: named,
        goal: chosen.as_ref().map(|c| c.0.clone()),
        kept: chosen.map(|c| c.1),
    }
}

/// A bank's matrix as a checkpoint's file has a projection, `[outputs, inputs]`, turned as it is
/// written.
struct Turned(Held);

impl View for Turned {
    fn dtype(&self) -> Dtype {
        Dtype::BF16
    }

    fn shape(&self) -> &[usize] {
        &self.0.turned
    }

    fn data(&self) -> Cow<'_, [u8]> {
        let [n, k] = self.0.turned;
        let mut out = vec![0f32; n * k];
        let mut row = vec![0f32; n];
        for i in 0..k {
            self.0.read(i, 0, &mut row);
            for (o, v) in row.iter().enumerate() {
                out[o * k + i] = *v;
            }
        }
        Cow::Owned(bf16(&out))
    }

    fn data_len(&self) -> usize {
        2 * self.0.turned.iter().product::<usize>()
    }
}

/// Writes into the directory `out` the matrices of `bank` that `formats` (by stored matrix) holds in
/// BFP4 or BFP2, and the manifest of them all: beside the base model's files a quantized checkpoint,
/// without a copy of what a card's packer makes of those by itself
/// (`tt_models::glimmer::checkpoint::Checkpoint::open_quantized`). `file_name` is a matrix's name in
/// the base's files.
pub fn write_changed(
    out: &Path,
    bank: &Bank,
    matrices: &[Matrix],
    file_name: impl Fn(&str) -> String,
    formats: &BTreeMap<String, BfpFormat>,
    chosen: Chosen,
) -> Result<(), String> {
    let at = |p: &Path, e: String| format!("{}: {e}", p.display());
    let coarse = matrices.iter().filter_map(|m| {
        let format = *formats.get(&m.stored)?;
        (format != BfpFormat::Bfp8).then(|| Ok((file_name(&m.name), Turned(bank.held(m, format)?))))
    });
    let coarse = coarse.collect::<Result<Vec<_>, String>>()?;
    std::fs::create_dir_all(out).map_err(|e| at(out, e.to_string()))?;
    let path = out.join("model.safetensors");
    safetensors::serialize_to_file(coarse, None, &path).map_err(|e| at(&path, e.to_string()))?;
    let index = &bank.index;
    let (name, calibration) = (index.model.clone(), index.calibration.clone());
    manifest(name, calibration, formats, chosen).write(out)
}

/// `source` copied to `path` with the tensors `replaced` names held as these instead.
///
/// The matrices may have been F32, FP16, BF16 or FP8 there: what is written does not depend on it.
/// An FP8 matrix's scales (`<name>_scale`, `<name>_scale_inv`) are left out with its codes, since a
/// reader would apply them to the new values. Every other tensor keeps its own type and bytes.
fn splice(source: &Path, path: &Path, replaced: &BTreeMap<String, Replaced>) -> Result<(), String> {
    let at = |p: &Path, e: String| format!("{}: {e}", p.display());
    let file = std::fs::File::open(source).map_err(|e| at(source, e.to_string()))?;
    // SAFETY: the pinned checkpoint is read-only and verified; nothing writes it while mapped.
    let map = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| at(source, e.to_string()))?;
    let base =
        safetensors::SafeTensors::deserialize(&map).map_err(|e| at(source, e.to_string()))?;
    for (name, (_, dims, _)) in replaced {
        let t = base.tensor(name).map_err(|e| at(source, e.to_string()))?;
        if t.shape() != dims {
            return Err(at(
                source,
                format!("'{name}' is {:?}, not {dims:?}", t.shape()),
            ));
        }
    }
    let scales = |name: &str| {
        ["_scale", "_scale_inv"].iter().any(|s| {
            name.strip_suffix(s)
                .is_some_and(|n| replaced.contains_key(n))
        })
    };
    let views =
        base.tensors()
            .into_iter()
            .filter(|(name, _)| !scales(name))
            .map(|(name, t)| {
                let view = match replaced.get(&name) {
                    Some((dtype, dims, bytes)) => TensorView::new(*dtype, dims.clone(), bytes)
                        .expect("the bytes of its shape"),
                    None => t,
                };
                (name, view)
            });
    safetensors::serialize_to_file(views, None, path).map_err(|e| at(path, e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_matrix_of_any_source_type_is_replaced_and_the_rest_kept() {
        let dir = std::env::temp_dir().join(format!("tt-quant-splice-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (from, to) = (dir.join("from.safetensors"), dir.join("to.safetensors"));
        let new = bf16(&[1.0, -0.5, 0.0, 1.75, 0.25, -1.0]);
        let replaced = BTreeMap::from([(
            "m.weight".to_string(),
            (Dtype::BF16, vec![2, 3], new.clone()),
        )]);
        for (dtype, size) in [
            (Dtype::F32, 4),
            (Dtype::F16, 2),
            (Dtype::BF16, 2),
            (Dtype::F8_E4M3, 1),
        ] {
            let old = vec![7u8; 6 * size];
            let (scale, norm) = ([1u8; 4], [3u8; 8]);
            let view = |d, shape: &[usize], b| TensorView::new(d, shape.to_vec(), b).unwrap();
            let mut tensors = vec![
                ("m.weight", view(dtype, &[2, 3], &old[..])),
                ("norm.weight", view(Dtype::F32, &[2], &norm[..])),
                // Another matrix's scale stays with it.
                ("n.weight_scale_inv", view(Dtype::F32, &[1], &scale[..])),
            ];
            if dtype == Dtype::F8_E4M3 {
                tensors.push(("m.weight_scale_inv", view(Dtype::F32, &[1], &scale[..])));
            }
            safetensors::serialize_to_file(tensors, None, &from).unwrap();
            splice(&from, &to, &replaced).unwrap();
            let bytes = std::fs::read(&to).unwrap();
            let got = safetensors::SafeTensors::deserialize(&bytes).unwrap();
            let mut names = got.names();
            names.sort();
            assert_eq!(names, ["m.weight", "n.weight_scale_inv", "norm.weight"]);
            let m = got.tensor("m.weight").unwrap();
            assert_eq!((m.dtype(), m.data()), (Dtype::BF16, &new[..]), "{dtype:?}");
            let kept = got.tensor("norm.weight").unwrap();
            assert_eq!((kept.dtype(), kept.data()), (Dtype::F32, &norm[..]));
        }
        let wrong = BTreeMap::from([("m.weight".to_string(), (Dtype::BF16, vec![3, 2], new))]);
        assert!(
            splice(&from, &to, &wrong).is_err(),
            "control: another shape"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
