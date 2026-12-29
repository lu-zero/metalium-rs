//! Muse Glimmer as the quantizer sees it: one layer in memory at a time, read from its checkpoint,
//! since the model does not fit a host in F32; and, on the two cards that hold it whole, what each of
//! its matrices costs in fewer bits.

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex};

use burn::tensor::backend::Backend;
use burn::tensor::{DType, Int, Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use burn_tt::storage::RowSource;
use burn_tt::{TtBackend, TtDevice};
use tt_layout::bfp::BfpFormat;
use tt_models::generate::GenerateError;
use tt_models::glimmer::sharded::{Likeness, Reads, Weights};
use tt_models::glimmer::{Glimmer, GlimmerConfig, Layer};
use tt_models::llama::Precision;
use tt_models::load::LoadError;
use tt_models::prompt_sets::Case;
use tt_models::quant::{Format, Kept};

use crate::bank::{plan_format, Bank, Held};
use crate::card::Calibrator;
use crate::solve::{bytes, stored, Mix, Unit, ORDER};
use crate::stages::{find, Matrix, Sites, Stages, Values};

/// Reads a layer.
type Read = dyn Fn(usize) -> Result<Layer<Flex>, String> + Send + Sync;

/// A Glimmer whose layers are read as they are asked for; the last one read is kept.
pub struct Streamed {
    /// The embedding, and no layer.
    model: Glimmer<Flex>,
    depth: usize,
    read: Box<Read>,
    held: Mutex<Option<(usize, Arc<Layer<Flex>>)>>,
}

impl Streamed {
    pub fn new(
        model: Glimmer<Flex>,
        depth: usize,
        read: impl Fn(usize) -> Result<Layer<Flex>, String> + Send + Sync + 'static,
    ) -> Self {
        Self {
            model,
            depth,
            read: Box::new(read),
            held: Mutex::new(None),
        }
    }

    /// The first `depth` layers of Muse Glimmer 1.5.
    pub fn muse_glimmer_1_5(depth: usize) -> Result<Self, String> {
        let (model, _) = Glimmer::<Flex>::muse_glimmer_1_5(0, Precision::Bf16, &FlexDevice)
            .map_err(|e| e.to_string())?;
        Ok(Self::new(model, depth, |index| {
            Glimmer::<Flex>::muse_glimmer_1_5_layer(index, Precision::F32, &FlexDevice)
                .map(|(layer, _)| layer)
                .map_err(|e| e.to_string())
        }))
    }

    /// Layer `index`'s parameter `name`, a path within the layer.
    fn values(&self, index: usize, name: &str) -> Values {
        find(&*self.held(index), name)
    }

    fn held(&self, index: usize) -> Arc<Layer<Flex>> {
        let mut held = self.held.lock().unwrap();
        match &*held {
            Some((i, layer)) if *i == index => layer.clone(),
            _ => {
                // The old layer goes before the new one comes: one is 4.6 GB in F32.
                *held = None;
                let layer = (self.read)(index).unwrap_or_else(|e| panic!("layer {index}: {e}"));
                let layer = Arc::new(layer);
                *held = Some((index, layer.clone()));
                layer
            }
        }
    }
}

/// The layers of a Glimmer of shape `cfg` on a card, `batch` sequences at a time and `side` inputs a
/// side of a moment's blocks ([`Calibrator::new`]).
pub fn calibrator<'a>(
    model: &'a Streamed,
    device: TtDevice,
    batch: usize,
    side: usize,
) -> Result<Calibrator<'a, Layer<TtBackend>>, String> {
    let cfg: GlimmerConfig = *model.model.config();
    Calibrator::new(
        Layer::new(&cfg, &device),
        device,
        batch,
        side,
        Box::new(move |index, name| model.values(index, name)),
        // Rotated layers run one graph, the others another.
        Box::new(move |index| usize::from(cfg.rope_theta_of(index).is_some())),
        Box::new(move |layer, index, x, see| layer.whole(&cfg, index, x, see)),
    )
}

/// `base`'s weights with some matrices as a bank rounded them, each stored matrix whole.
pub struct Mixed<'a> {
    base: &'a dyn Weights,
    bank: &'a Bank,
    /// By stored matrix, and by the checkpoint's names of its parts, both without `.weight`.
    formats: BTreeMap<String, BfpFormat>,
    parts: HashMap<String, (Matrix, BfpFormat)>,
}

impl<'a> Mixed<'a> {
    /// `formats` by stored matrix as [`crate::solve`] names them. BFP8 is what the cards' own packer
    /// makes of `base`: only the others are read from the bank.
    pub fn new(
        base: &'a dyn Weights,
        bank: &'a Bank,
        matrices: &[Matrix],
        formats: &BTreeMap<String, BfpFormat>,
    ) -> Self {
        let short = |name: &str| name.trim_end_matches(".weight").to_string();
        let coarse = |stored: &str| {
            let format = formats.get(stored).copied();
            format.filter(|f| *f != BfpFormat::Bfp8)
        };
        Self {
            base,
            bank,
            formats: formats
                .keys()
                .filter_map(|name| Some((short(name), coarse(name)?)))
                .collect(),
            parts: matrices
                .iter()
                .filter_map(|m| Some((short(&m.name), (m.clone(), coarse(&m.stored)?))))
                .collect(),
        }
    }
}

/// Parts of a bank's matrices side by side: rows `inputs`, and of each its outputs.
struct Joined {
    parts: Vec<(Held, Range<usize>)>,
    inputs: Range<usize>,
}

impl RowSource for Joined {
    fn shape(&self) -> [usize; 2] {
        let outputs = self.parts.iter().map(|p| p.1.len()).sum();
        [self.inputs.len(), outputs]
    }

    fn fill(&self, rows: Range<usize>, cols: Range<usize>, out: &mut [f32], stride: usize) {
        for (r, line) in rows.zip(out.chunks_mut(stride)) {
            let mut base = 0;
            for (held, outputs) in &self.parts {
                let end = base + outputs.len();
                let own = cols.start.max(base)..cols.end.min(end);
                if !own.is_empty() {
                    let from = outputs.start + own.start - base;
                    let to = &mut line[own.start - cols.start..own.end - cols.start];
                    held.read(self.inputs.start + r, from, to);
                }
                base = end;
            }
        }
    }
}

impl Weights for Mixed<'_> {
    fn joined(&self, parts: &[(&str, Range<usize>)], inputs: Range<usize>) -> Arc<dyn RowSource> {
        if !self.parts.contains_key(parts[0].0) {
            return self.base.joined(parts, inputs);
        }
        let parts = parts.iter().map(|(name, outputs)| {
            let (matrix, format) = &self.parts[*name];
            let held = self.bank.held(matrix, *format);
            (held.unwrap_or_else(|e| panic!("{e}")), outputs.clone())
        });
        Arc::new(Joined {
            parts: parts.collect(),
            inputs,
        })
    }

    fn vector(&self, name: &str) -> Vec<f32> {
        self.base.vector(name)
    }

    fn format(&self, name: &str) -> Option<Format> {
        match self.formats.get(name) {
            Some(f) => Some(plan_format(*f)),
            None => self.base.format(name),
        }
    }

    // `files` stays empty: no trace of a mix under trial is kept.
}

/// The layer of a stored matrix and its name there.
fn place(stored: &str) -> (usize, &str) {
    let path = stored.trim_start_matches("layers.");
    let (l, kind) = path.split_once('.').expect("a layer's matrix");
    let l = l.parse().expect("a layer's number");
    (l, kind.trim_end_matches(".weight"))
}

/// Mixes measured whole on a sharded model, against the original's logits.
pub struct Scorer<'a, B: Backend> {
    /// Holds the last mix measured; at first all BFP8 of `base`.
    reads: &'a mut dyn Reads<B>,
    base: &'a dyn Weights,
    bank: &'a Bank,
    matrices: &'a [Matrix],
    asked: &'a Asked,
    like: Vec<Likeness<B>>,
    held: BTreeMap<String, BfpFormat>,
}

impl<'a, B: Backend> Scorer<'a, B> {
    pub fn new(
        reads: &'a mut dyn Reads<B>,
        base: &'a dyn Weights,
        bank: &'a Bank,
        matrices: &'a [Matrix],
        original: &'a Original,
    ) -> Self {
        let like = original.logits.iter();
        let like = like.map(|z| reads.model().likeness(z)).collect();
        Self {
            reads,
            base,
            bank,
            matrices,
            asked: &original.asked,
            like,
            held: BTreeMap::new(),
        }
    }

    pub fn score(&mut self, mix: &Mix) -> Result<Kept, String> {
        let mixed = Mixed::new(self.base, self.bank, self.matrices, &mix.formats);
        for (name, format) in &mix.formats {
            if *self.held.get(name).unwrap_or(&BfpFormat::Bfp8) != *format {
                let (l, kind) = place(name);
                let held = self.reads.hold(l, kind, &mixed);
                held.map_err(|e| e.to_string())?;
                self.held.insert(name.clone(), *format);
            }
        }
        let mut sum = Kept::default();
        let asked = self.asked.text.iter().zip(&self.asked.scored);
        for ((text, scored), like) in asked.zip(&self.like) {
            let got = self.reads.read(text).map_err(|e| e.to_string())?;
            for row in &like.compare(&got)[scored.clone()] {
                sum.positions += 1;
                sum.pcc += row.pcc;
                sum.kl += row.kl;
                sum.top1 += f64::from(u8::from(row.top1));
            }
        }
        let n = sum.positions as f64;
        Ok(Kept {
            positions: sum.positions,
            pcc: sum.pcc / n,
            top1: sum.top1 / n,
            kl: sum.kl / n,
        })
    }
}

/// Texts of one length to compare models on, and the positions they are compared at.
#[derive(Clone, Debug, PartialEq)]
pub struct Asked {
    pub text: Vec<Vec<i32>>,
    /// The positions whose logits are read, the same in every text.
    pub rows: Vec<usize>,
    /// Those of `rows` that count, a text.
    pub scored: Vec<Range<usize>>,
}

/// A position in four, past a text's first ones.
pub fn every_fourth(tokens: usize) -> Vec<usize> {
    (3..tokens).step_by(4).collect()
}

impl Asked {
    /// Every fourth position of texts of one length.
    pub fn spread(text: Vec<Vec<i32>>) -> Self {
        let rows = every_fourth(text[0].len());
        let scored = vec![0..rows.len(); text.len()];
        Self { text, rows, scored }
    }

    /// The positions a prompt set is scored at (`tt_models::prompt_sets::agreement`): the one before
    /// each token of a continuation. What fills a text up to the length of all comes after them,
    /// where no position scored attends to it.
    pub fn cases(cases: &[Case]) -> Self {
        let fed = |c: &Case| c.prompt.len() + c.continuation.len() - 1;
        let first = cases.iter().map(|c| c.prompt.len() - 1).min();
        let first = first.expect("a case");
        let end = cases.iter().map(fed).max().expect("a case");
        let text = cases.iter().map(|c| {
            let mut text = [c.prompt, c.continuation].concat();
            text.resize(fed(c), 0);
            text.resize(end.next_multiple_of(CHUNK), 0);
            text
        });
        let scored = cases
            .iter()
            .map(|c| c.prompt.len() - 1 - first..fed(c) - first);
        Self {
            text: text.collect(),
            rows: (first..end).collect(),
            scored: scored.collect(),
        }
    }

    fn digest(&self, depth: usize) -> String {
        let numbers = self.text.iter().flatten().copied();
        let numbers = numbers.chain(self.rows.iter().map(|&r| r as i32));
        let bytes: Vec<u8> = numbers.flat_map(i32::to_le_bytes).collect();
        let digest = crate::calibrate::digest(&bytes);
        format!("{digest} {} {} {depth}", self.text.len(), self.rows.len())
    }
}

/// Tokens a prompt set's texts are filled up to a multiple of.
const CHUNK: usize = 128;

/// The original model's logits at the positions `asked` reads: worked out once on the host, in F32, a
/// layer in memory at a time.
pub struct Original {
    pub asked: Asked,
    /// `[rows, vocab]` a text.
    pub logits: Vec<Vec<f32>>,
}

impl Original {
    /// What `file` keeps for `asked`, or, if it is of other texts or not there, `None`.
    pub fn open(file: &Path, asked: &Asked, depth: usize) -> Option<Self> {
        let map = std::fs::File::open(file).ok()?;
        // SAFETY: written whole and renamed into place, never changed.
        let map = unsafe { memmap2::Mmap::map(&map) }.ok()?;
        let (_, header) = safetensors::SafeTensors::read_metadata(&map).ok()?;
        let of = header.metadata().as_ref()?.get("of")?.clone();
        if of != asked.digest(depth) {
            return None;
        }
        let held = safetensors::SafeTensors::deserialize(&map).ok()?;
        let logits = (0..asked.text.len()).map(|i| {
            let t = held.tensor(&format!("{i:06}")).ok()?;
            let words = t.data().chunks_exact(4);
            Some(
                words
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .collect(),
            )
        });
        Some(Self {
            asked: asked.clone(),
            logits: logits.collect::<Option<_>>()?,
        })
    }

    /// Works them out from the first `depth` layers of `model` and keeps them in `file`.
    pub fn write(
        file: &Path,
        asked: &Asked,
        model: &Glimmer<Flex>,
        depth: usize,
        layer: impl FnMut(usize) -> Result<Layer<Flex>, LoadError>,
    ) -> Result<(), String> {
        let (rows, vocab) = (&asked.rows, model.config().vocab);
        let ids: Vec<&[i32]> = asked.text.iter().map(Vec::as_slice).collect();
        let runs = model.streamed_logits_of(&ids, depth, DType::F32, &FlexDevice, layer);
        let kept = runs.map_err(|e| e.to_string())?.into_iter().map(|y| {
            let y = y.into_data().to_vec::<f32>().expect("F32 logits");
            let picked = rows.iter().flat_map(|r| &y[r * vocab..][..vocab]);
            picked.flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()
        });
        let kept: Vec<Vec<u8>> = kept.collect();
        let views = kept.iter().enumerate().map(|(i, b)| {
            let dims = vec![rows.len(), vocab];
            let view = safetensors::tensor::TensorView::new(safetensors::Dtype::F32, dims, b);
            (format!("{i:06}"), view.expect("the bytes of its shape"))
        });
        let of = HashMap::from([("of".to_string(), asked.digest(depth))]);
        let part = file.with_extension("part");
        let at = |e: String| format!("{}: {e}", file.display());
        safetensors::serialize_to_file(views, Some(of), &part).map_err(|e| at(e.to_string()))?;
        std::fs::rename(&part, file).map_err(|e| at(e.to_string()))
    }
}

/// What each stored matrix of the model `reads` holds (all BFP8, of `base`) costs in BFP4 and BFP2: the
/// mean KL divergence from the BFP8 model's next tokens over the rows read of `text`. One matrix is
/// changed at a time. `kept` is what an earlier call measured, and `keep` is given all so far after
/// each matrix.
pub fn costs<B: Backend>(
    reads: &mut dyn Reads<B>,
    base: &dyn Weights,
    bank: &Bank,
    matrices: &[Matrix],
    text: &[Vec<i32>],
    kept: Vec<Unit>,
    mut keep: impl FnMut(&[Unit]) -> Result<(), String>,
) -> Result<Vec<Unit>, String> {
    let failed = |e: GenerateError| e.to_string();
    let mut units = kept;
    let like = text.iter().map(|t| Ok(Likeness::new(reads.read(t)?)));
    let like: Vec<Likeness<B>> = like.collect::<Result<_, _>>().map_err(failed)?;
    for (name, parts) in stored(matrices) {
        if units.iter().any(|u| u.name == name) {
            continue;
        }
        let started = std::time::Instant::now();
        let mut unit = Unit {
            name: name.clone(),
            bytes: [0; 3],
            cost: [0.0; 3],
        };
        let (l, kind) = place(&name);
        for (i, format) in ORDER.into_iter().enumerate() {
            let sizes = parts.iter().map(|m| Ok(bytes(bank.dims(m)?, format)));
            unit.bytes[i] = sizes.sum::<Result<u64, String>>()?;
            if i == 0 {
                continue;
            }
            let one = BTreeMap::from([(name.clone(), format)]);
            let mixed = Mixed::new(base, bank, matrices, &one);
            reads.hold(l, kind, &mixed).map_err(failed)?;
            let mut apart = Vec::new();
            for (text, like) in text.iter().zip(&like) {
                apart.extend(like.divergence(&reads.read(text).map_err(failed)?));
            }
            unit.cost[i] = apart.iter().sum::<f64>() / apart.len() as f64;
        }
        reads.hold(l, kind, base).map_err(failed)?;
        let [_, four, two] = unit.cost;
        eprintln!("{name}: {four:.6} {two:.6} in {:.1?}", started.elapsed());
        units.push(unit);
        keep(&units)?;
    }
    Ok(units)
}

impl Stages for Streamed {
    fn depth(&self) -> usize {
        self.depth
    }

    /// The matrices a card fuses share a `stored` name (`tt_models::glimmer::sharded`).
    fn matrices(&self) -> Vec<Matrix> {
        (0..self.depth)
            .flat_map(|layer| {
                [
                    ("self_attn.q_proj", "self_attn.qkvg", "attn_in"),
                    ("self_attn.k_proj", "self_attn.qkvg", "attn_in"),
                    ("self_attn.v_proj", "self_attn.qkvg", "attn_in"),
                    ("self_attn.gate_proj", "self_attn.qkvg", "attn_in"),
                    ("self_attn.o_proj", "self_attn.o_proj", "attn_ctx"),
                    ("mlp.gate_proj", "mlp.gate_up", "mlp_in"),
                    ("mlp.up_proj", "mlp.gate_up", "mlp_in"),
                    ("mlp.down_proj", "mlp.down_proj", "mlp_hidden"),
                ]
                .map(|(kind, stored, site)| Matrix {
                    name: format!("layers.{layer}.{kind}.weight"),
                    kind,
                    layer,
                    stored: format!("layers.{layer}.{stored}.weight"),
                    site,
                })
            })
            .collect()
    }

    fn embed(&self, tokens: &[i32]) -> Tensor<Flex, 3> {
        let ids = TensorData::new(tokens.to_vec(), [1, tokens.len()]);
        let ids = Tensor::<Flex, 2, Int>::from_data(ids, &FlexDevice);
        self.model.embed(ids, DType::F32)
    }

    fn layer(&self, index: usize, x: Tensor<Flex, 3>) -> (Tensor<Flex, 3>, Sites) {
        let layer = self.held(index);
        let mut seen = Sites::new();
        let y = layer.whole(self.model.config(), index, x, &mut |site, t| {
            seen.insert(site.to_string(), t.clone());
        });
        (y, seen)
    }

    fn weight(&self, name: &str) -> Tensor<Flex, 2> {
        let (index, path) = name
            .strip_prefix("layers.")
            .and_then(|rest| rest.split_once('.'))
            .and_then(|(i, path)| Some((i.parse().ok()?, path)))
            .unwrap_or_else(|| panic!("no matrix '{name}'"));
        let (dims, values) = self.values(index, path);
        Tensor::from_data(TensorData::new(values, dims), &FlexDevice)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::divergence;
    use crate::calibrate::{Host, Sequence};
    use crate::moments::{self, Moments};
    use crate::stages::replace;
    use burn::module::Module;
    use std::collections::HashMap;
    use tt_models::glimmer::checkpoint::Checkpoint;
    use tt_models::glimmer::sharded::{Eager, ShardedGlimmer, Storage};

    const CFG: GlimmerConfig = GlimmerConfig {
        hidden: 32,
        heads: 4,
        kv_heads: 2,
        head_dim: 8,
        global_every: 2,
        sliding_window: 3,
        rope_theta: 10_000.0,
        global_rope_theta: None,
        ff: 48,
        vocab: 64,
        layers: 2,
        eps: 1e-5,
        post_norm_eps: 1e-8,
        qk_scale: 3.87,
        output_multiplier: 0.5,
        logit_cap: 20.0,
    };

    fn flat(t: Tensor<Flex, 3>) -> Vec<f32> {
        t.into_data().to_vec().unwrap()
    }

    /// A direction no row of `x` `[t, k]` has a part in, `t < k` (Gram and Schmidt).
    fn unseen(x: &[f32], k: usize) -> Vec<f32> {
        let mut basis: Vec<Vec<f64>> = Vec::new();
        let clear = |v: &mut Vec<f64>, basis: &[Vec<f64>]| {
            for _ in 0..2 {
                for b in basis {
                    let along: f64 = v.iter().zip(b).map(|(v, b)| v * b).sum();
                    v.iter_mut().zip(b).for_each(|(v, b)| *v -= along * b);
                }
            }
            let size = v.iter().map(|v| v * v).sum::<f64>().sqrt();
            v.iter_mut().for_each(|v| *v /= size);
        };
        for row in x.chunks(k) {
            let mut v = row.iter().map(|&v| v as f64).collect();
            clear(&mut v, &basis);
            basis.push(v);
        }
        let mut v = (0..k).map(|i| 1.0 + i as f64).collect();
        clear(&mut v, &basis);
        v.iter().map(|&v| v as f32).collect()
    }

    /// A matrix reads its site and nothing else: moved along an input the site never holds it
    /// leaves the layer's output alone, moved along one the site does hold it does not.
    #[test]
    fn every_matrix_reads_its_site() {
        // Moved to its device a parameter is drawn; a clone of an undrawn one draws its own.
        let model = Glimmer::<Flex>::new(&CFG, 0, &FlexDevice).to_device(&FlexDevice);
        let held: Vec<Layer<Flex>> = (0..2)
            .map(|_| Layer::new(&CFG, &FlexDevice).to_device(&FlexDevice))
            .collect();
        let whole = Streamed::new(model.clone(), 2, {
            let held = held.clone();
            move |i| Ok(held[i].clone())
        });
        let tokens = [3, 17, 42, 5, 9];
        let mut x = whole.embed(&tokens);
        let mut before = Vec::new();
        for _ in 0..2 {
            before.push(x.clone());
            x = whole.layer(before.len() - 1, x).0;
        }
        for m in whole.matrices() {
            let x = before[m.layer].clone();
            let (y, sites) = whole.layer(m.layer, x.clone());
            let (y, seen) = (flat(y), flat(sites[m.site].clone()));
            let w = whole.weight(&m.name);
            let [k, n] = w.dims();
            assert_eq!(seen.len(), tokens.len() * k, "{}", m.name);
            let moved = |direction: &[f32]| {
                let mut w = w.clone().into_data().to_vec::<f32>().unwrap();
                for (row, d) in w.chunks_mut(n).zip(direction) {
                    row.iter_mut().for_each(|v| *v += d);
                }
                let path = m.name.splitn(3, '.').nth(2).unwrap().to_string();
                let layer = replace(
                    held[m.layer].clone(),
                    HashMap::from([(path, (vec![k, n], w))]),
                );
                let other = Streamed::new(model.clone(), 2, move |_| Ok(layer.clone()));
                let far = flat(other.layer(m.layer, x.clone()).0);
                far.iter()
                    .zip(&y)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max)
            };
            let (still, control) = (moved(&unseen(&seen, k)), moved(&seen[4 * k..]));
            eprintln!("{}: {still:e} against {control:e}", m.name);
            assert!(still < 1e-3 * control, "{}", m.name);
        }
    }

    /// A model in memory as a source of weights.
    struct InMemory<'a>(&'a Glimmer<Flex>);

    impl Weights for InMemory<'_> {
        fn joined(
            &self,
            parts: &[(&str, Range<usize>)],
            inputs: Range<usize>,
        ) -> Arc<dyn RowSource> {
            let parts = parts.iter().map(|(name, outputs)| {
                let (dims, w) = find(self.0, &format!("{name}.weight"));
                Tensor::<Flex, 2>::from_data(TensorData::new(w, dims), &FlexDevice)
                    .slice([inputs.clone(), outputs.clone()])
            });
            let joined = Tensor::cat(parts.collect(), 1);
            let dims = joined.dims();
            let w: Vec<f32> = joined.into_data().to_vec().unwrap();
            Arc::new(burn_tt::storage::Rows::new(w, dims))
        }

        fn vector(&self, name: &str) -> Vec<f32> {
            let all = find(self.0, &format!("{name}.weight")).1;
            assert!(!all.is_empty(), "{name}");
            all
        }
    }

    /// A shard's part of a source, whole.
    fn whole(s: Arc<dyn RowSource>, d: &FlexDevice) -> Tensor<Flex, 2> {
        let [rows, cols] = s.shape();
        let mut out = vec![f32::NAN; rows * cols];
        // By blocks that begin and end inside a part.
        for r in (0..rows).step_by(5) {
            for c in (0..cols).step_by(7) {
                let (to_r, to_c) = ((r + 5).min(rows), (c + 7).min(cols));
                s.fill(r..to_r, c..to_c, &mut out[r * cols + c..], cols);
            }
        }
        assert!(out.iter().all(|x| x.is_finite()), "a value not filled");
        Tensor::from_data(TensorData::new(out, [rows, cols]), d)
    }

    /// A mix exported beside a file of `base`, and read over it: each held matrix's values and format
    /// are the mix's, and what it leaves in BFP8 and the norms are the file's.
    fn written_over_its_files_a_mix_is_itself(
        dir: &std::path::Path,
        base: &InMemory,
        bank: &Bank,
        matrices: &[Matrix],
    ) {
        let bytes = |v: &[f32]| {
            v.iter()
                .flat_map(|v| v.to_le_bytes()[2..].to_vec())
                .collect()
        };
        let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let names = matrices.iter().map(|m| m.name.clone());
        for name in names.chain(["embed_tokens.weight", "lm_head.weight"].map(String::from)) {
            let (dims, w) = find(base.0, &name);
            let t = Tensor::<Flex, 2>::from_data(TensorData::new(w, dims), &FlexDevice);
            let t = if name.starts_with("embed") {
                t
            } else {
                t.transpose()
            };
            let dims = t.dims().to_vec();
            tensors.push((name, dims, bytes(&t.into_data().to_vec::<f32>().unwrap())));
        }
        let mut norms = vec!["norm".to_string()];
        for l in 0..2 {
            for kind in [
                "input",
                "post_attention",
                "pre_feedforward",
                "post_feedforward",
            ] {
                norms.push(format!("layers.{l}.{kind}_layernorm"));
            }
        }
        for n in &norms {
            let v = base.vector(n);
            tensors.push((format!("{n}.weight"), vec![v.len()], bytes(&v)));
        }
        let file = |name: &str| format!("model.language_model.{name}");
        let views = tensors.iter().map(|(name, dims, b)| {
            let view =
                safetensors::tensor::TensorView::new(safetensors::Dtype::BF16, dims.clone(), b);
            (file(name), view.unwrap())
        });
        let path = dir.join("base.safetensors");
        safetensors::serialize_to_file(views, None, &path).unwrap();
        let mut mix: BTreeMap<String, BfpFormat> = BTreeMap::new();
        let formats = [BfpFormat::Bfp8, BfpFormat::Bfp4, BfpFormat::Bfp2];
        for (i, (name, _)) in stored(matrices).into_iter().enumerate() {
            mix.insert(name, formats[i % 3]);
        }
        let out = dir.join("mix");
        crate::checkpoint::write_changed(&out, bank, matrices, file, &mix, None).unwrap();
        let plain = Checkpoint::open(&[&path], &CFG, 2).unwrap();
        let read = Checkpoint::open_quantized(&[&path], &out, &CFG, 2).unwrap();
        assert_ne!(read.files(), plain.files(), "one snapshot for two models");
        let want = Mixed::new(&plain, bank, matrices, &mix);
        for (name, parts) in stored(matrices) {
            let short = name.trim_end_matches(".weight");
            let format = plan_format(mix[&name]);
            assert_eq!(read.format(short), Some(format));
            assert_eq!(plain.format(short), None);
            let names: Vec<String> = (parts.iter())
                .map(|m| m.name.trim_end_matches(".weight").to_string())
                .collect();
            let outputs = |m: &Matrix| 1..find(base.0, &m.name).0[1] - 1;
            let cut: Vec<(&str, Range<usize>)> = (names.iter().zip(&parts))
                .map(|(n, m)| (n.as_str(), outputs(m)))
                .collect();
            let values = |w: &dyn Weights| -> Vec<f32> {
                let t = whole(w.joined(&cut, 2..9), &FlexDevice);
                t.into_data().to_vec().unwrap()
            };
            assert_eq!(values(&read), values(&want), "{name}");
            let same = values(&read) == values(&plain);
            assert_eq!(same, format == Format::Bfp8, "{name}");
        }
        assert_eq!(read.vector(&norms[1]), plain.vector(&norms[1]));
    }

    /// On one shard and two, against the model with the bank's matrices put in it and run whole, the
    /// divergence worked out in F64: what each matrix costs in each format, and what a mix of them
    /// does. A measurement stopped part way goes on to the same costs.
    #[test]
    fn a_matrix_costs_what_the_model_that_holds_it_does() {
        let model = Glimmer::<Flex>::new(&CFG, 2, &FlexDevice).to_device(&FlexDevice);
        let layers: Vec<Layer<Flex>> = (0..2)
            .map(|l| {
                let layer = Layer::new(&CFG, &FlexDevice).to_device(&FlexDevice);
                let mut names = vec![];
                for kind in ["q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"] {
                    names.push(format!("self_attn.{kind}.weight"));
                }
                for kind in ["gate_proj", "up_proj", "down_proj"] {
                    names.push(format!("mlp.{kind}.weight"));
                }
                for norm in [
                    "input_layernorm",
                    "post_attention_layernorm",
                    "pre_feedforward_layernorm",
                    "post_feedforward_layernorm",
                ] {
                    names.push(format!("{norm}.weight"));
                }
                let of = |n: &String| (n.clone(), find(&model, &format!("layers.{l}.{n}")));
                replace(layer, names.iter().map(of).collect())
            })
            .collect();
        let streamed = Streamed::new(
            replace(
                Glimmer::<Flex>::new(&CFG, 0, &FlexDevice).to_device(&FlexDevice),
                ["embed_tokens.weight", "norm.weight", "lm_head.weight"]
                    .map(|n| (n.to_string(), find(&model, n)))
                    .into(),
            ),
            2,
            move |i| Ok(layers[i].clone()),
        );
        let text =
            |seed: i32| -> Vec<i32> { (0..16).map(|i| (i * i * seed + 3 * i) % 61).collect() };
        let texts = vec![text(5), text(11)];
        let set: Vec<Sequence> = (1..9)
            .map(|s| Sequence {
                source: "prose".into(),
                tokens: text(s),
            })
            .collect();
        let dir = std::env::temp_dir().join(format!("tt-quant-costs-{}", std::process::id()));
        let index = moments::Index {
            model: "toy".into(),
            calibration: "set".into(),
        };
        let kept = Moments::open(&dir.join("moments"), index).unwrap();
        let formats = [BfpFormat::Bfp4, BfpFormat::Bfp2];
        let bank = Bank::build(
            &dir,
            "toy",
            &streamed,
            2,
            &formats,
            ("set", 128),
            false,
            |l| {
                kept.fill(&streamed, &set, l + 1, &mut Host(&streamed))?;
                kept.read(l)
            },
        )
        .unwrap();
        let matrices = streamed.matrices();
        let rows = [3, 7, 11, 15];
        let logits = |m: &Glimmer<Flex>, t: &[i32]| -> Vec<Vec<f32>> {
            let ids = TensorData::new(t.to_vec(), [1, t.len()]);
            let ids = Tensor::<Flex, 2, Int>::from_data(ids, &FlexDevice);
            let mut cache = m.cache(t.len(), DType::F32, &FlexDevice);
            let x = m.hidden(ids, &mut cache, DType::F32);
            let [_, t, h] = x.dims();
            let y: Vec<f32> = m.logits(x.reshape([t, h])).into_data().to_vec().unwrap();
            rows.map(|r| y[r * CFG.vocab..][..CFG.vocab].to_vec())
                .into()
        };
        // Each row's divergence, a text after another.
        let each = |formats: &BTreeMap<String, BfpFormat>| -> Vec<Vec<f64>> {
            let held = matrices.iter().filter_map(|m| {
                let f = *formats.get(&m.stored).filter(|f| **f != BfpFormat::Bfp8)?;
                let held = bank.held(m, f).unwrap();
                let mut w = vec![0f32; held.dims[0] * held.dims[1]];
                for (r, line) in w.chunks_mut(held.dims[1]).enumerate() {
                    held.read(r, 0, line);
                }
                Some((m.name.clone(), (held.dims.to_vec(), w)))
            });
            let changed = replace(model.clone(), held.collect());
            let each = texts.iter().map(|t| {
                let (p, q) = (logits(&model, t), logits(&changed, t));
                let rows = p.iter().zip(&q);
                rows.map(|(p, q)| divergence(p, q, 0).0).collect::<Vec<_>>()
            });
            each.collect()
        };
        let exact = |formats: &BTreeMap<String, BfpFormat>| -> f64 {
            each(formats).concat().iter().sum::<f64>() / 8.0
        };
        let storage = Storage {
            matrix: &|s, _, d| whole(s, d),
            table: &|s, d| whole(s, d),
            operand: DType::F32,
            parts: None,
            kv: DType::F32,
        };
        let base = InMemory(&model);
        let file = dir.join("original.safetensors");
        let layer = |l: usize| Ok((*streamed.held(l)).clone());
        let mut asked = Asked::spread(texts.to_vec());
        assert_eq!(asked.rows, rows);
        Original::write(&file, &asked, &streamed.model, 2, layer).unwrap();
        let original = Original::open(&file, &asked, 2).unwrap();
        for (t, got) in texts.iter().zip(&original.logits) {
            let far = got.iter().zip(logits(&model, t).concat());
            let far = far.map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(far < 1e-4, "{far}");
        }
        assert!(Original::open(&file, &Asked::spread(texts[..1].to_vec()), 2).is_none());
        assert!(Original::open(&file, &asked, 1).is_none());
        let other = Asked {
            rows: rows.iter().map(|r| r - 1).collect(),
            ..asked.clone()
        };
        assert!(Original::open(&file, &other, 2).is_none(), "other rows");
        asked.scored = vec![1..3, 0..1];
        let part = Original::open(&file, &asked, 2).unwrap();
        written_over_its_files_a_mix_is_itself(&dir, &base, &bank, &matrices);
        for shards in [1, 2] {
            let devices = vec![FlexDevice; shards];
            let load = || {
                let link = Arc::new(tt_models::parallel::SameDevice);
                ShardedGlimmer::<Flex>::new(&CFG, 2, &base, &storage, &devices, link)
            };
            let run = |kept: Vec<Unit>, stop: usize| {
                let mut last = kept.clone();
                let mut loaded = load();
                let done = costs(
                    &mut Eager::new(&mut loaded, &storage, &rows),
                    &base,
                    &bank,
                    &matrices,
                    &texts,
                    kept,
                    |u| {
                        last = u.to_vec();
                        if u.len() == stop {
                            Err("stopped".into())
                        } else {
                            Ok(())
                        }
                    },
                );
                (done, last)
            };
            let units = run(Vec::new(), 0).0.unwrap();
            assert_eq!(units.len(), 8);
            for u in &units {
                for (f, cost) in formats.iter().zip(&u.cost[1..]) {
                    let want = exact(&BTreeMap::from([(u.name.clone(), *f)]));
                    let far = (cost - want).abs();
                    assert!(far < 1e-6 + 1e-2 * want, "{} {f:?}: {cost}, {want}", u.name);
                }
                assert!(u.cost[2] > 1e-5, "{}: BFP2 costs nothing", u.name);
            }
            let (stopped, held) = run(Vec::new(), 5);
            assert_eq!((stopped.unwrap_err().as_str(), held.len()), ("stopped", 5));
            let again = run(held, 0).0.unwrap();
            let of = |u: &[Unit]| {
                u.iter()
                    .map(|u| (u.name.clone(), u.cost))
                    .collect::<Vec<_>>()
            };
            assert_eq!(of(&again), of(&units));
            let mixes = crate::solve::frontier(&units);
            let some = [&mixes[0], &mixes[mixes.len() / 2], &mixes[mixes.len() - 1]];
            let mut loaded = load();
            let mut reads = Eager::new(&mut loaded, &storage, &rows);
            let mut scorer = Scorer::new(&mut reads, &base, &bank, &matrices, &original);
            // Back to the first at the end: a mix is what it is whatever was held before.
            for mix in some.into_iter().chain([some[1], some[0]]) {
                let got = scorer.score(mix).unwrap();
                let want = exact(&mix.formats);
                assert_eq!(got.positions, 8);
                assert!(
                    (got.kl - want).abs() < 1e-6 + 1e-2 * want,
                    "{got:?}, {want}"
                );
                let same = mix.formats.values().all(|f| *f == BfpFormat::Bfp8);
                assert_eq!(got.pcc > 1.0 - 1e-6, same, "{got:?}");
                assert!(!same || got.top1 == 1.0);
            }
            // Of each text only the rows that count.
            let mut scorer = Scorer::new(&mut reads, &base, &bank, &matrices, &part);
            let got = scorer.score(some[2]).unwrap();
            let want = each(&some[2].formats);
            let want = (want[0][1] + want[0][2] + want[1][0]) / 3.0;
            assert_eq!(got.positions, 3);
            assert!((got.kl - want).abs() < 1e-2 * want, "{got:?}, {want}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Scored where `agreement` scores a case: the row before each token of its continuation, from the
    /// texts as they were, whatever fills them up.
    #[test]
    fn a_prompt_set_is_asked_where_its_continuations_are_predicted() {
        let case = |prompt, continuation| Case {
            chat: "",
            prompt,
            continuation,
            top5: &[],
            logits: &[],
        };
        let cases = [case(&[1, 2, 3], &[4, 5]), case(&[6, 7], &[8, 9, 10, 11])];
        let asked = Asked::cases(&cases);
        assert!(asked.text.iter().all(|t| t.len() == CHUNK));
        assert_eq!(asked.rows, [1, 2, 3, 4]);
        for ((case, text), scored) in cases.iter().zip(&asked.text).zip(&asked.scored) {
            let fed = [case.prompt, case.continuation].concat();
            let rows = &asked.rows[scored.clone()];
            assert_eq!(rows.len(), case.continuation.len());
            for (row, next) in rows.iter().zip(case.continuation) {
                assert_eq!((&text[..=*row], *next), (&fed[..=*row], fed[row + 1]));
            }
        }
    }
}
