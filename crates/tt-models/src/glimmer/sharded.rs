//! Muse Glimmer in shards that run in lockstep, with steps of one shape at every position: the form
//! a card runs ([`ShardedGlimmer`]).
//!
//! **Shards.** Shard `c` of `n` holds, of every layer, key/value heads `c kv/n ..` with the query
//! heads that read them, and `1/n` of the MLP's inner width; of the ends, `1/n` of the token table's
//! columns and of the head's vocabulary. The norms are whole on each. Every shard runs the same
//! operations on the same stream; the attention's and the MLP's last products give each shard a part
//! of the sum over the split width, and the parts cross ([`Link`]) and are summed in shard order on
//! every shard, so the streams stay equal bit for bit. One shard is the whole model and exchanges
//! nothing.
//!
//! **Caches.** Keys and values are position-major: a row a position, every head's side by side. A global layer keeps every
//! position. A sliding layer keeps a ring of [`GlimmerConfig::ring`] rows: position `p` is written
//! at row `p mod R`, so with `last` the latest position written, row `r` holds position
//! `last - ((last - r) mod R)`, and a query at `q` sees it when that is in `q - window < p <= q` and
//! not negative. With `R >= window - 1 + c` a chunk of `c` rows never overwrites a position one of
//! its rows still sees, a padded chunk's rows past its prompt included.
//!
//! **Sequences.** A chunk is `c` positions of one sequence. A step is `r` consecutive tokens of each of
//! `n` sequences, each from its own position on: one, or a drafted token's and those before it, which
//! a step checks. What it writes past the tokens a sequence keeps is overwritten or masked before
//! anything reads it: a row holds a position later than every query, or one a ring has not reached.

mod cache;
mod draft;
mod layer;
mod masks;
mod norm;
mod product;
mod reading;
mod weights;

use std::sync::Arc;

use burn::tensor::backend::Backend;
use burn::tensor::{DType, Int, Tensor};
use burn_tt::storage::BfpFormat;

use super::GlimmerConfig;
use crate::parallel::{Echo, Link, ShardSpec};
use cache::Pass;
use draft::ShardedDraft;
use layer::{Heads, Shard, Stream};
use norm::ScaledNorm;
use product::{cast, product, Part};

pub use cache::ShardedCache;
pub use draft::Round;
pub use reading::{Eager, Like, Likeness, Reads};
pub(in crate::glimmer) use weights::f32s;
pub use weights::{Projected, Storage, Stored, Weights};

/// The fewest rows a head whose attention runs as the card's op for many positions
/// (`burn_tt::attention_bounded`, the performance contract); fewer compose. Its bound holds by the
/// model's shape: unit-normed queries and keys of `d` give `|q k| <= qk_scale sqrt(d)`, 43.8.
const BOUNDED_ROWS: usize = 128;

/// The tokens of a sequence a step may take: those a tile's rows are whole multiples of.
pub const STEP_ROWS: [usize; 5] = [1, 4, 8, 16, 32];

/// The model's first `depth` layers in shards. See the module's documentation.
pub struct ShardedGlimmer<B: Backend> {
    config: GlimmerConfig,
    shards: Vec<Shard<B>>,
    /// The shards the model is dealt over: `shards.len()`, or more for [`Self::lone`].
    of: usize,
    link: Arc<dyn Link<B>>,
    operand: DType,
    parts: Option<BfpFormat>,
    kv: DType,
    /// Whether passes attend by `burn_tt::attention_bounded`: `None`, where a card has it.
    bounded: Option<bool>,
    /// Its draft for speculative decoding ([`Self::with_draft`]).
    draft: Option<ShardedDraft<B>>,
    /// [`Weights::files`], its draft's too: empty, and no trace snapshot is kept, where either has none.
    files: String,
}

impl<B: Backend> ShardedGlimmer<B> {
    /// The first `depth` layers of the model `weights` holds, shard `c` of `devices.len()` on
    /// `devices[c]`.
    pub fn new(
        config: &GlimmerConfig,
        depth: usize,
        weights: &dyn Weights,
        storage: &Storage<'_, B>,
        devices: &[B::Device],
        link: Arc<dyn Link<B>>,
    ) -> Self {
        let of = devices.len();
        Self::dealt(config, depth, weights, storage, devices, of, link)
    }

    /// Shard 0 of `of` alone on `device` ([`Echo`]): what a card of a pair computes, without the
    /// other card. **Its results are not the model's.**
    pub fn lone(
        config: &GlimmerConfig,
        depth: usize,
        weights: &dyn Weights,
        storage: &Storage<'_, B>,
        device: &B::Device,
        of: usize,
    ) -> Self {
        let devices = std::slice::from_ref(device);
        Self::dealt(
            config,
            depth,
            weights,
            storage,
            devices,
            of,
            Arc::new(Echo(of)),
        )
    }

    fn dealt(
        config: &GlimmerConfig,
        depth: usize,
        weights: &dyn Weights,
        storage: &Storage<'_, B>,
        devices: &[B::Device],
        of: usize,
        link: Arc<dyn Link<B>>,
    ) -> Self {
        config.check();
        assert!(
            depth <= config.layers,
            "{depth} of {} layers",
            config.layers
        );
        assert!(
            of >= 1 && config.kv_heads % of == 0,
            "{} key/value heads over {of} shards",
            config.kv_heads
        );
        if let Some(theta) = config.global_rope_theta {
            assert_eq!(theta, config.rope_theta, "one rotary base");
        }
        let shards = devices
            .iter()
            .enumerate()
            .map(|(rank, device)| {
                let shard = ShardSpec { rank, world: of };
                Shard::new(config, depth, shard, weights, storage, device)
            })
            .collect();
        Self {
            config: *config,
            shards,
            of,
            link,
            operand: storage.operand,
            parts: storage.parts,
            kv: storage.kv,
            bounded: None,
            draft: None,
            files: weights.files(),
        }
    }

    pub fn config(&self) -> &GlimmerConfig {
        &self.config
    }

    /// What its traces' snapshots are of (`FixedShapeDecoder::snapshot_identity`).
    pub fn snapshot_identity(&self) -> Option<burn_tt::snapshot::Identity> {
        (!self.files.is_empty()).then(|| burn_tt::snapshot::Identity {
            model: format!(
                "Glimmer {:?} {} {} {} {:?} {:?} {:?} {:?} {:?}",
                self.config,
                self.depth(),
                self.shards.len(),
                self.of,
                self.operand,
                self.parts,
                self.kv,
                self.bounded,
                self.draft_config()
            ),
            files: self.files.clone(),
        })
    }

    pub fn depth(&self) -> usize {
        self.shards[0].layers.len()
    }

    /// The shards the model is dealt over.
    pub fn shards(&self) -> usize {
        self.of
    }

    /// Each shard's device.
    pub fn devices(&self) -> Vec<B::Device> {
        self.shards.iter().map(|s| s.device.clone()).collect()
    }

    /// The most positions before a row that a ring keeps for it: the sliding layers' window, or the
    /// draft's.
    fn window(&self) -> usize {
        let draft = self.draft.as_ref().map_or(0, |d| d.config.window);
        self.config.sliding_window.max(draft)
    }

    fn heads(&self) -> Heads {
        Heads {
            q: self.config.heads / self.of,
            kv: self.config.kv_heads / self.of,
            d: self.config.head_dim,
        }
    }

    /// Whether shard `s` attends by `burn_tt::attention_bounded`, which takes a pass's rows if
    /// `whole`.
    fn bounded(&self, s: usize, whole: bool) -> bool {
        self.bounded
            .unwrap_or_else(|| whole && burn_tt::attention_bounded_on::<B>(&self.shards[s].device))
    }

    /// How a pass of `rows` rows makes the parts it sums. One shard's cross to none.
    fn part(&self, rows: usize) -> Part {
        let crosses = self.of > 1 && burn_tt::packs_bfp8(rows);
        Part {
            operand: self.operand,
            stored: self.parts.filter(|_| crosses),
        }
    }

    /// Each shard's stream with the norm of the shards' `parts` added, and, where the card makes it
    /// with that, the stream normed by `next` for its next product. The parts cross as `part` made
    /// them, each shard adding the same rounded parts, its own included, in F32 in shard order.
    fn settle<'a>(
        &'a self,
        part: Part,
        parts: Vec<Tensor<B, 3>>,
        streams: &mut [Stream<B>],
        norm: impl Fn(&'a Shard<B>) -> &'a ScaledNorm<B>,
        next: impl Fn(&'a Shard<B>) -> Option<&'a ScaledNorm<B>>,
    ) {
        let all = match self.of {
            1 => parts.into_iter().map(|p| vec![p]).collect(),
            _ => self.link.all(parts),
        };
        for ((parts, stream), shard) in all.into_iter().zip(streams).zip(&self.shards) {
            let norm = norm(shard);
            let next = next(shard).map(|n| (n, self.operand));
            *stream = match norm.settle(&parts, &stream.x, next) {
                Some((x, normed)) => Stream { x, normed },
                None => {
                    let sum = part.sum(parts);
                    Stream {
                        x: stream.x.clone() + norm.forward(sum, DType::F32),
                        normed: None,
                    }
                }
            };
        }
    }

    /// Shards' columns of one value, side by side on every shard.
    fn gather(&self, parts: Vec<Tensor<B, 3>>) -> Vec<Tensor<B, 3>> {
        if self.of == 1 {
            return parts;
        }
        let all = self.link.all(parts).into_iter();
        all.map(|p| Tensor::cat(p, 2)).collect()
    }

    /// The token table's rows of `tokens[c]` (the same ids `[n, t]` on each shard), whole on each.
    fn embedded(&self, tokens: &[Tensor<B, 2, Int>]) -> Vec<Tensor<B, 3>> {
        let rows = self.shards.iter().zip(tokens).map(|(s, t)| {
            let [n, c] = t.dims();
            let width = s.table.dims()[1];
            let rows = s.table.clone().select(0, t.clone().reshape([n * c]));
            rows.reshape([n, c, width])
        });
        self.gather(rows.collect())
    }

    /// `tokens[c]` (the same ids `[n, t]` on each shard) through every layer, reading `cache` by
    /// each shard's pass: the streams `[n, t, hidden]` and the new state.
    fn layers(
        &self,
        tokens: &[Tensor<B, 2, Int>],
        passes: &[Pass<B>],
        cache: &ShardedCache<B>,
    ) -> (Vec<Tensor<B, 3>>, Vec<Vec<Tensor<B, 4>>>) {
        let cfg = &self.config;
        let heads = self.heads();
        let part = self.part(tokens[0].dims().iter().product());
        let mut xs: Vec<Stream<B>> = self
            .embedded(tokens)
            .into_iter()
            .zip(&self.shards)
            .map(|(x, s)| Stream {
                x: s.embed_norm.forward(cast(x, DType::F32), DType::F32),
                normed: None,
            })
            .collect();
        let mut state: Vec<Vec<Tensor<B, 4>>> = vec![Vec::new(); self.shards.len()];
        let taps = self.draft.as_ref().map_or(&[][..], |d| d.config.taps);
        let mut tapped: Vec<Vec<Tensor<B, 3>>> = vec![Vec::new(); self.shards.len()];
        for l in 0..self.depth() {
            let mut parts = Vec::with_capacity(self.shards.len());
            for (s, shard) in self.shards.iter().enumerate() {
                let pass = &passes[s];
                let access = if cfg.is_global(l) {
                    &pass.global
                } else {
                    &pass.sliding
                };
                let kv = [2 * l, 2 * l + 1].map(|i| cache.state[s][i].clone());
                let layer = &shard.layers[l];
                let h = xs[s].normed(&layer.input_norm, self.operand);
                let (made, new) = layer.attention_part(
                    shard,
                    heads,
                    cfg.rope_theta_of(l).map(|_| &pass.rope),
                    access,
                    kv,
                    h,
                    part,
                );
                parts.push(made);
                state[s].extend(new);
            }
            self.settle(
                part,
                parts,
                &mut xs,
                |s| &s.layers[l].attention_norm,
                |s| Some(&s.layers[l].mlp_norm),
            );
            let parts = self.shards.iter().zip(&mut xs).map(|(s, x)| {
                let h = x.normed(&s.layers[l].mlp_norm, self.operand);
                s.layers[l].mlp_part(h, part)
            });
            let parts = parts.collect();
            self.settle(
                part,
                parts,
                &mut xs,
                |s| &s.layers[l].output_norm,
                |s| s.layers.get(l + 1).map(|next| &next.input_norm),
            );
            for _ in taps.iter().filter(|&&tap| tap == l) {
                for (tapped, stream) in tapped.iter_mut().zip(&xs) {
                    tapped.push(stream.x.clone());
                }
            }
        }
        for (new, old) in state.iter_mut().zip(&cache.state) {
            new.extend_from_slice(&old[2 * self.depth()..]);
        }
        let state = self.committed(tapped, passes, cache, state);
        (xs.into_iter().map(|s| s.x).collect(), state)
    }

    /// Each shard's part of the logits of the streams `[1, n, hidden]`: `[n, vocab / of]`, shard
    /// `s`'s from token `s vocab / of` on. Nothing crosses: a choice over them all takes each
    /// shard's best.
    fn logits(&self, xs: Vec<Tensor<B, 3>>) -> Vec<Tensor<B, 2>> {
        let cfg = &self.config;
        self.shards
            .iter()
            .zip(xs)
            .map(|(s, x)| {
                let y = product(s.norm.forward(x, self.operand), &s.head);
                let [_, n, vocab] = y.dims();
                y.reshape([n, vocab])
                    .mul_scalar(cfg.output_multiplier / cfg.logit_cap)
                    .tanh()
                    .mul_scalar(cfg.logit_cap)
            })
            .collect()
    }

    fn check(&self, tokens: &[Tensor<B, 2, Int>], cache: &ShardedCache<B>, dims: [usize; 2]) {
        assert_eq!(tokens.len(), self.shards.len(), "the tokens on each shard");
        assert!(
            tokens.iter().all(|t| t.dims() == dims),
            "tokens of {dims:?}"
        );
        assert_eq!(cache.state.len(), self.shards.len(), "a cache a shard");
    }

    /// `c` consecutive tokens of the cache's one sequence from position `start` on, the last of them
    /// at chunk row `last`, attending in the global layers to the first `len` positions
    /// (`start + c <= len`): each shard's logits after row `last` ([`Self::logits`]), `[1, vocab /
    /// of]`, and the new state. Each
    /// argument is the same value on each shard (`[1, c]`, `[1]`, `[1]`). Rows past `last` are
    /// padding: what they write is overwritten or masked before anything reads it. `last` may name
    /// `n` rows, whose logits are then `[n, vocab / of]`.
    pub fn chunk(
        &self,
        tokens: &[Tensor<B, 2, Int>],
        start: &[Tensor<B, 1, Int>],
        last: &[Tensor<B, 1, Int>],
        len: usize,
        cache: &ShardedCache<B>,
    ) -> (Vec<Tensor<B, 2>>, Vec<Vec<Tensor<B, 4>>>) {
        let c = tokens[0].dims()[1];
        self.check(tokens, cache, [1, c]);
        assert_eq!(cache.batch, 1, "a chunk is one sequence's");
        assert!(
            c <= len && self.window() - 1 + c <= cache.ring,
            "a chunk of {c} rows over {len} positions and a ring of {}",
            cache.ring
        );
        let passes: Vec<Pass<B>> = (0..self.shards.len())
            .map(|s| {
                let rows = cache.index[s].positions.clone().narrow(0, 0, c);
                let own = start[s].clone().expand([c]) + rows;
                let whole = c >= BOUNDED_ROWS && c % 32 == 0;
                cache.pass(s, own, len, self.bounded(s, whole), false)
            })
            .collect();
        let (xs, state) = self.layers(tokens, &passes, cache);
        let hidden = self.config.hidden;
        let rows = xs
            .into_iter()
            .zip(last)
            .map(|(x, last)| {
                x.reshape([c, hidden])
                    .select(0, last.clone())
                    .reshape([1, last.dims()[0], hidden])
            })
            .collect();
        (self.logits(rows), state)
    }

    /// `r` consecutive tokens of each sequence (`[n, r]`, `r` of [`STEP_ROWS`]) from its own position on
    /// (`[n]`), attending in the global layers to the first `len` positions (every position below
    /// `len`): each shard's logits after each token ([`Self::logits`]), `[n r, vocab / of]`, a
    /// sequence's together, and the new state.
    pub fn step(
        &self,
        tokens: &[Tensor<B, 2, Int>],
        positions: &[Tensor<B, 1, Int>],
        len: usize,
        cache: &ShardedCache<B>,
    ) -> (Vec<Tensor<B, 2>>, Vec<Vec<Tensor<B, 4>>>) {
        let n = cache.batch;
        let r = tokens[0].dims()[1];
        self.check(tokens, cache, [n, r]);
        assert!(
            STEP_ROWS.contains(&r) && self.window() - 1 + r <= cache.ring,
            "a step of {r} rows a sequence over a ring of {}",
            cache.ring
        );
        let (_, passes) = self.step_passes(positions, r, len, cache);
        self.stepped(tokens, &passes, cache)
    }

    /// Each shard's positions of a step's rows, `[n r]`, and its pass of them.
    #[allow(clippy::type_complexity)]
    fn step_passes(
        &self,
        positions: &[Tensor<B, 1, Int>],
        r: usize,
        len: usize,
        cache: &ShardedCache<B>,
    ) -> (Vec<Tensor<B, 1, Int>>, Vec<Pass<B>>) {
        let n = cache.batch;
        (0..self.shards.len())
            .map(|s| {
                let own = match r {
                    1 => positions[s].clone(),
                    _ => {
                        let rows = cache.index[s].positions.clone().narrow(0, 0, r);
                        let first = positions[s].clone().reshape([n, 1]).expand([n, r]);
                        (first + rows.reshape([1, r]).expand([n, r])).reshape([n * r])
                    }
                };
                let pass = cache.pass(s, own.clone(), len, self.bounded(s, true), true);
                (own, pass)
            })
            .unzip()
    }

    /// [`Self::step`] by its passes.
    fn stepped(
        &self,
        tokens: &[Tensor<B, 2, Int>],
        passes: &[Pass<B>],
        cache: &ShardedCache<B>,
    ) -> (Vec<Tensor<B, 2>>, Vec<Vec<Tensor<B, 4>>>) {
        let [n, r] = tokens[0].dims();
        let (xs, state) = self.layers(tokens, passes, cache);
        let hidden = self.config.hidden;
        let rows = xs
            .into_iter()
            .map(|x| x.reshape([1, n * r, hidden]))
            .collect();
        (self.logits(rows), state)
    }
}

#[cfg(test)]
pub(crate) mod tests;
