//! Muse Glimmer's weights read a shard at a time from the memory-mapped checkpoint
//! ([`Checkpoint`]), so a host that cannot hold the model in F32 can load a card's part of it.

use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use burn_tt::storage::RowSource;

use super::dflash::{DFlashConfig, MUSE_GLIMMER_1_5_DFLASH};
use super::sharded::Weights;
use super::{GlimmerConfig, MUSE_GLIMMER_1_5, MUSE_GLIMMER_1_5_FILES};
use crate::load::{weights_files, weights_path, LoadError};
use crate::quant::{Format, QuantManifest};

#[derive(Clone)]
struct Entry {
    file: usize,
    offset: usize,
    shape: Vec<usize>,
}

impl Entry {
    /// Its BF16 words, little-endian.
    fn words<'a>(&self, maps: &'a [memmap2::Mmap]) -> &'a [u8] {
        let bytes = 2 * self.shape.iter().product::<usize>();
        &maps[self.file][self.offset..self.offset + bytes]
    }
}

/// The text model's tensors of a checkpoint, by name without `model.language_model.` and `.weight`.
pub struct Checkpoint {
    maps: Arc<Vec<memmap2::Mmap>>,
    entries: HashMap<String, Entry>,
    /// [`Weights::files`].
    files: String,
    /// [`Weights::format`], by a held matrix's name.
    formats: HashMap<String, Format>,
}

impl Checkpoint {
    /// [`Self::open`] with the matrices `dir` holds in place of theirs: what `tt-quant export` wrote,
    /// the matrices it rounded for a coarser format than the cards' own packer makes, and the format
    /// of every one ([`QuantManifest`]).
    pub fn open_quantized<P: AsRef<Path>>(
        files: &[P],
        dir: &Path,
        config: &GlimmerConfig,
        depth: usize,
    ) -> Result<Self, LoadError> {
        let manifest = QuantManifest::read(dir).map_err(LoadError::Store)?;
        // A later file's tensor takes the place of an earlier one's.
        let mut files: Vec<PathBuf> = files.iter().map(|p| p.as_ref().to_path_buf()).collect();
        files.push(dir.join("model.safetensors"));
        let mut opened = Self::open(&files, config, depth)?;
        // Its formats are part of what a snapshot is of.
        files.push(dir.join(QuantManifest::FILE));
        opened.files = burn_tt::snapshot::files(&files).unwrap_or_default();
        opened.formats = (manifest.formats.into_iter())
            .map(|(name, f)| (name.trim_end_matches(".weight").to_string(), f))
            .collect();
        Ok(opened)
    }

    /// Muse Glimmer 1.5's as `tt-quant export` left it in `dir`, over the fetched files.
    pub fn muse_glimmer_1_5_quantized(dir: &Path, depth: usize) -> Result<Self, LoadError> {
        let files = weights_files("muse-glimmer-1.5", &MUSE_GLIMMER_1_5_FILES);
        Self::open_quantized(&files, dir, &MUSE_GLIMMER_1_5, depth)
    }

    /// Every tensor of `files` the first `depth` layers of `config` need, each BF16 and of the shape
    /// `config` gives it.
    pub fn open<P: AsRef<Path>>(
        files: &[P],
        config: &GlimmerConfig,
        depth: usize,
    ) -> Result<Self, LoadError> {
        let (h, d) = (config.hidden, config.head_dim);
        let (q, kv) = (config.heads * d, config.kv_heads * d);
        let mut wanted = vec![
            ("embed_tokens".to_string(), vec![config.vocab, h]),
            ("norm".to_string(), vec![h]),
            ("lm_head".to_string(), vec![config.vocab, h]),
        ];
        for l in 0..depth {
            for (name, shape) in [
                ("input_layernorm", vec![h]),
                ("post_attention_layernorm", vec![h]),
                ("pre_feedforward_layernorm", vec![h]),
                ("post_feedforward_layernorm", vec![h]),
                ("self_attn.q_proj", vec![q, h]),
                ("self_attn.k_proj", vec![kv, h]),
                ("self_attn.v_proj", vec![kv, h]),
                ("self_attn.gate_proj", vec![q, h]),
                ("self_attn.o_proj", vec![h, q]),
                ("mlp.gate_proj", vec![config.ff, h]),
                ("mlp.up_proj", vec![config.ff, h]),
                ("mlp.down_proj", vec![h, config.ff]),
            ] {
                wanted.push((format!("layers.{l}.{name}"), shape));
            }
        }
        Self::holding(files, wanted)
    }

    /// Every tensor of `file` that `config`'s draft needs, likewise.
    pub fn open_draft(file: &Path, config: &DFlashConfig) -> Result<Self, LoadError> {
        let (h, d) = (config.hidden, config.head_dim);
        let (q, kv) = (config.heads * d, config.kv_heads * d);
        let filters = 2 * config.conv_taps * (h / config.conv_group);
        let book = vec![config.vocab, config.rank];
        let selector = |name: &str| format!("candidate_selector.{name}");
        let mut wanted = vec![
            ("fc".to_string(), vec![h, config.taps.len() * h]),
            ("hidden_norm".to_string(), vec![h]),
            ("norm".to_string(), vec![h]),
            (selector("hidden_projection"), vec![config.rank, h]),
            (selector("predecessor_codebook"), book.clone()),
            (selector("successor_codebook"), book),
        ];
        for l in 0..config.layers {
            for (name, shape) in [
                ("input_layernorm", vec![h]),
                ("post_attention_layernorm", vec![h]),
                ("self_attn.q_norm", vec![d]),
                ("self_attn.k_norm", vec![d]),
                ("self_attn.q_proj", vec![q, h]),
                ("self_attn.k_proj", vec![kv, h]),
                ("self_attn.v_proj", vec![kv, h]),
                ("self_attn.o_proj", vec![h, q]),
                ("attention_conv.base_kernel", vec![2, config.conv_taps, h]),
                ("attention_conv.kernel_projection", vec![filters, h]),
                ("mlp_conv.base_kernel", vec![2, config.conv_taps, h]),
                ("mlp_conv.kernel_projection", vec![filters, h]),
                ("mlp.gate_proj", vec![config.ff, h]),
                ("mlp.up_proj", vec![config.ff, h]),
                ("mlp.down_proj", vec![h, config.ff]),
            ] {
                wanted.push((format!("layers.{l}.{name}"), shape));
            }
        }
        Self::holding(&[file], wanted)
    }

    /// The tensors of `files`, `wanted` among them, each BF16 and of its shape.
    fn holding<P: AsRef<Path>>(
        files: &[P],
        wanted: Vec<(String, Vec<usize>)>,
    ) -> Result<Self, LoadError> {
        let mut maps = Vec::with_capacity(files.len());
        let mut entries = HashMap::new();
        let mut problems = Vec::new();
        for (file, path) in files.iter().enumerate() {
            let path = path.as_ref();
            if !path.exists() {
                return Err(LoadError::NotFetched(path.to_path_buf()));
            }
            let store = |e: String| LoadError::Store(format!("{}: {e}", path.display()));
            let f = std::fs::File::open(path).map_err(|e| store(e.to_string()))?;
            // SAFETY: the pinned checkpoint is read-only and verified; nothing writes it while mapped.
            let map = unsafe { memmap2::Mmap::map(&f) }.map_err(|e| store(e.to_string()))?;
            let tensors =
                safetensors::SafeTensors::deserialize(&map).map_err(|e| store(e.to_string()))?;
            let base = map.as_ptr() as usize;
            for (name, t) in tensors.tensors() {
                let short = name.strip_prefix("model.language_model.").unwrap_or(&name);
                let short = short.strip_suffix(".weight").unwrap_or(short);
                if t.dtype() != safetensors::Dtype::BF16 {
                    if !name.starts_with("model.vision_") {
                        problems.push(format!("'{name}' is {:?}, not BF16", t.dtype()));
                    }
                    continue;
                }
                let entry = Entry {
                    file,
                    offset: t.data().as_ptr() as usize - base,
                    shape: t.shape().to_vec(),
                };
                entries.insert(short.to_string(), entry);
            }
            maps.push(map);
        }
        for (name, shape) in wanted {
            match entries.get(&name) {
                Some(e) if e.shape == shape => {}
                other => problems.push(format!(
                    "'{name}': {:?}, not {shape:?}",
                    other.map(|e| &e.shape)
                )),
            }
        }
        if problems.is_empty() {
            let paths: Vec<_> = files.iter().map(|p| p.as_ref().to_path_buf()).collect();
            Ok(Self {
                maps: Arc::new(maps),
                entries,
                files: burn_tt::snapshot::files(&paths).unwrap_or_default(),
                formats: HashMap::new(),
            })
        } else {
            Err(LoadError::Mismatch(problems))
        }
    }

    /// Muse Glimmer 1.5's (`cargo xtask fetch-weights --model muse-glimmer-1.5`).
    pub fn muse_glimmer_1_5(depth: usize) -> Result<Self, LoadError> {
        let files = weights_files("muse-glimmer-1.5", &MUSE_GLIMMER_1_5_FILES);
        Self::open(&files, &MUSE_GLIMMER_1_5, depth)
    }

    /// Muse Glimmer 1.5's draft (`cargo xtask fetch-weights --model muse-glimmer-1.5-assistant`).
    pub fn muse_glimmer_1_5_draft() -> Result<Self, LoadError> {
        let file = weights_path("muse-glimmer-1.5-assistant");
        Self::open_draft(&file, &MUSE_GLIMMER_1_5_DFLASH)
    }
}

fn widen(words: &[u8], i: usize) -> f32 {
    f32::from_bits((u16::from_le_bytes([words[2 * i], words[2 * i + 1]]) as u32) << 16)
}

/// A part of [`Joined`]: the `outputs` of one tensor of the file.
struct Part {
    entry: Entry,
    /// The file has `[inputs, outputs]` and not a projection's `[outputs, inputs]`.
    as_is: bool,
    outputs: Range<usize>,
}

/// Matrices of the file side by side, `[inputs, outputs]` each, widened by the block.
struct Joined {
    maps: Arc<Vec<memmap2::Mmap>>,
    parts: Vec<Part>,
    inputs: Range<usize>,
}

impl RowSource for Joined {
    fn shape(&self) -> [usize; 2] {
        let outputs = self.parts.iter().map(|p| p.outputs.len());
        [self.inputs.len(), outputs.sum()]
    }

    fn fill(&self, rows: Range<usize>, cols: Range<usize>, out: &mut [f32], stride: usize) {
        let first = self.inputs.start + rows.start;
        // Where the part's columns begin in the matrix.
        let mut base = 0;
        for part in &self.parts {
            let end = base + part.outputs.len();
            let own = cols.start.max(base)..cols.end.min(end);
            let words = part.entry.words(&self.maps);
            let width = part.entry.shape[1];
            // A run of the file's columns read once for all the rows.
            for col in own {
                let o = part.outputs.start + col - base;
                for r in 0..rows.len() {
                    let i = first + r;
                    let from = if part.as_is {
                        i * width + o
                    } else {
                        o * width + i
                    };
                    out[r * stride + col - cols.start] = widen(words, from);
                }
            }
            base = end;
        }
    }
}

impl Weights for Checkpoint {
    fn files(&self) -> String {
        self.files.clone()
    }

    fn format(&self, name: &str) -> Option<Format> {
        self.formats.get(name).copied()
    }

    fn joined(&self, parts: &[(&str, Range<usize>)], inputs: Range<usize>) -> Arc<dyn RowSource> {
        let part = |(name, outputs): &(&str, Range<usize>)| Part {
            entry: self.entries[*name].clone(),
            // A projection is `[outputs, inputs]` in the file; a table by token lies as Burn wants it.
            as_is: *name == "embed_tokens" || name.ends_with("_codebook"),
            outputs: outputs.clone(),
        };
        Arc::new(Joined {
            maps: self.maps.clone(),
            parts: parts.iter().map(part).collect(),
            inputs,
        })
    }

    fn vector(&self, name: &str) -> Vec<f32> {
        let entry = &self.entries[name];
        let words = entry.words(&self.maps);
        (0..entry.shape.iter().product())
            .map(|i| widen(words, i))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Matrices of a file side by side, a projection's transposed and the table's not, are what the file's words say,
    /// whole and by a block that begins in one part and ends in another.
    #[test]
    fn matrices_joined_from_the_file_are_its_words() {
        // `[3, 8]` and `[4, 8]` projections, `[8, 6]` as the table lies; each word names its place.
        let shapes = [("a", [3, 8]), ("b", [4, 8]), ("embed_tokens", [8, 6])];
        let word = |t: usize, i: usize| (0x3f80 + 64 * t + i) as u16;
        let bytes: Vec<u8> = (shapes.iter().enumerate())
            .flat_map(|(t, (_, [r, c]))| (0..r * c).flat_map(move |i| word(t, i).to_le_bytes()))
            .collect();
        let name = format!("glimmer-joined-{}", std::process::id());
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, &bytes).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        // SAFETY: this test's own file, which nothing writes while it is mapped.
        let map = unsafe { memmap2::Mmap::map(&file) }.unwrap();
        std::fs::remove_file(&path).unwrap();
        let mut offset = 0;
        let entries = shapes.map(|(name, shape)| {
            let entry = Entry {
                file: 0,
                offset,
                shape: shape.to_vec(),
            };
            offset += 2 * shape[0] * shape[1];
            (name.to_string(), entry)
        });
        let checkpoint = Checkpoint {
            maps: Arc::new(vec![map]),
            files: String::new(),
            formats: HashMap::new(),
            entries: entries.into_iter().collect(),
        };
        let value = |t: usize, i: usize| f32::from_bits((word(t, i) as u32) << 16);
        let joined = checkpoint.joined(&[("a", 1..3), ("b", 0..4), ("embed_tokens", 2..5)], 2..7);
        // `[inputs, outputs]`: input `i` of output `o` is a projection's word `o * 8 + i`.
        let want = |r: usize, c: usize| {
            let i = r + 2;
            match c {
                0..2 => value(0, (c + 1) * 8 + i),
                2..6 => value(1, (c - 2) * 8 + i),
                _ => value(2, i * 6 + c - 6 + 2),
            }
        };
        assert_eq!(joined.shape(), [5, 9]);
        for (rows, cols) in [(0..5, 0..9), (1..4, 1..8), (3..5, 5..7)] {
            let stride = cols.len() + 1;
            let mut out = vec![f32::NAN; rows.len() * stride];
            joined.fill(rows.clone(), cols.clone(), &mut out, stride);
            for (r, line) in rows.zip(out.chunks(stride)) {
                for (c, x) in cols.clone().zip(line) {
                    assert_eq!(*x, want(r, c), "row {r}, column {c}");
                }
                assert!(line[cols.len()].is_nan(), "past the block");
            }
        }
    }
}
