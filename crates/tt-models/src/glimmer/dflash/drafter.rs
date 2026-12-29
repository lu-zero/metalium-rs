//! The draft at work beside its target: its context, the lattice of a block ([`Lattice`]), and the two halves
//! speculative decoding takes ([`DFlashDrafter`], [`GlimmerVerifier`]).

use burn::module::Param;
use burn::tensor::backend::Backend;
use burn::tensor::{Bool, DType, Int, Tensor, TensorData};

use super::super::{Cache, Glimmer};
use super::{DFlash, DFlashConfig};
use crate::acceptance::{Law, Sampling};
use crate::generate::argmax;
use crate::llama::project;
use crate::rope::Rope;
use crate::speculative::{Drafter, Extended, Verifier};

/// The committed tokens' keys and values, each layer's `[1, kv_heads, window, head_dim]`: position
/// `p` in row `p % window`, over the one a window earlier, which no query can see any more (a query
/// is after every committed position, so it sees `window - 1` of them at most).
pub struct Context<B: Backend> {
    layers: Vec<(Tensor<B, 4>, Tensor<B, 4>)>,
    len: usize,
}

impl<B: Backend> Context<B> {
    fn new(cfg: &DFlashConfig, device: &B::Device) -> Self {
        let empty = || {
            Tensor::zeros(
                [1, cfg.kv_heads, cfg.window, cfg.head_dim],
                (device, DType::F32),
            )
        };
        Self {
            layers: (0..cfg.layers).map(|_| (empty(), empty())).collect(),
            len: 0,
        }
    }

    /// Which of the ring's rows, then of the block's, a block row does not see, `rows (window +
    /// rows)`, row by row. The ring's row `r` holds the last committed position that is `r` modulo
    /// the window, if there is one yet.
    fn hidden(&self, window: usize, rows: usize) -> Vec<bool> {
        let (len, w) = (self.len as i64, window as i64);
        let held = |r: i64| (len - 1) - (len - 1 - r).rem_euclid(w);
        (0..rows as i64)
            .flat_map(|j| {
                let ring = (0..w).map(move |r| held(r) < 0 || len + j - held(r) >= w);
                ring.chain((0..rows).map(|_| false))
            })
            .collect()
    }
}

/// What the selector chooses from: for each row to be drafted, its candidates, and the score of each
/// after each candidate of the row before.
pub struct Lattice<B: Backend> {
    /// The likeliest tokens by the head alone, likeliest first, `[drafts, candidates]`.
    pub candidates: Tensor<B, 2, Int>,
    /// Their logits (scaled and capped as the configuration says).
    pub unary: Tensor<B, 2>,
    /// `[drafts, candidates (before), candidates (after)]`. The first row's candidates all follow the
    /// anchor, so its rows are equal.
    pub scores: Tensor<B, 3>,
}

/// A [`Lattice`] read to the host.
#[derive(Clone, Debug)]
pub struct Read {
    pub width: usize,
    pub candidates: Vec<i32>,
    pub unary: Vec<f32>,
    pub scores: Vec<f32>,
}

pub(super) fn floats<B: Backend, const D: usize>(t: Tensor<B, D>) -> Vec<f32> {
    t.into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .expect("f32 values")
}

fn ints<B: Backend, const D: usize>(t: Tensor<B, D, Int>) -> Vec<i32> {
    t.into_data()
        .convert::<i32>()
        .to_vec::<i32>()
        .expect("i32 values")
}

impl<B: Backend> Lattice<B> {
    /// The greedy draft: the best token after the anchor, the best after that, and so on. The device
    /// finds the best successor of every candidate, so the host follows one index a row.
    pub fn drafts(&self) -> Vec<i32> {
        let [drafts, width] = self.candidates.dims();
        let best = ints(self.scores.clone().argmax(2).reshape([drafts, width]));
        let tokens = ints(self.candidates.clone());
        let mut at = 0;
        (0..drafts)
            .map(|s| {
                at = best[s * width + at] as usize;
                tokens[s * width + at]
            })
            .collect()
    }

    pub fn read(&self) -> Read {
        Read {
            width: self.candidates.dims()[1],
            candidates: ints(self.candidates.clone()),
            unary: floats(self.unary.clone()),
            scores: floats(self.scores.clone()),
        }
    }
}

impl Read {
    /// Row `row`'s candidates.
    pub fn row(&self, row: usize) -> &[i32] {
        &self.candidates[row * self.width..(row + 1) * self.width]
    }

    /// Row `row`'s scores after its predecessor candidate `before` (any, for the first row).
    pub fn after(&self, row: usize, before: usize) -> &[f32] {
        let at = (row * self.width + before) * self.width;
        &self.scores[at..at + self.width]
    }

    /// The draft's law of row `row` after the token `before` (the anchor, for the first row, needs no
    /// name), as sampled drafting draws it; `None` when `before` is no candidate of the row before.
    pub fn law(&self, row: usize, before: Option<i32>, sampling: &Sampling) -> Option<Law> {
        let before = match before {
            Some(token) => self.row(row - 1).iter().position(|&c| c == token)?,
            None => 0,
        };
        Some(sampling.draft(self.row(row), self.after(row, before)))
    }
}

/// DFlash-2 beside its target: a [`Drafter`] over the target's taps.
pub struct DFlashDrafter<'a, B: Backend> {
    pub draft: &'a DFlash<B>,
    pub target: &'a Glimmer<B>,
    context: Context<B>,
    device: B::Device,
}

impl<'a, B: Backend> DFlashDrafter<'a, B> {
    pub fn new(draft: &'a DFlash<B>, target: &'a Glimmer<B>, device: &B::Device) -> Self {
        let (cfg, of) = (&draft.config, target.config());
        assert_eq!(
            (cfg.hidden, cfg.vocab),
            (of.hidden, of.vocab),
            "the draft's width and vocabulary are the target's"
        );
        Self {
            draft,
            target,
            context: Context::new(cfg, device),
            device: device.clone(),
        }
    }

    /// Committed tokens, the prompt's included.
    pub fn len(&self) -> usize {
        self.context.len
    }

    pub fn is_empty(&self) -> bool {
        self.context.len == 0
    }

    /// Append the context of the next committed tokens, given the target's `taps` of them (`[n, taps,
    /// hidden]`).
    pub fn inject(&mut self, taps: Tensor<B, 3>) {
        let cfg = &self.draft.config;
        let [n, count, h] = taps.dims();
        let w = cfg.window;
        // Of more tokens than the ring holds only the last can be read.
        let skip = n.saturating_sub(w);
        let (start, n) = (self.context.len + skip, n - skip);
        let x = self
            .draft
            .features(taps.slice([skip..skip + n, 0..count, 0..h]));
        let rope = Rope::<B>::new(
            start,
            n,
            cfg.head_dim,
            cfg.rope_theta,
            DType::F32,
            &self.device,
        );
        // Rows `row..`, then from the ring's front those that pass its end.
        let row = start % w;
        let first = n.min(w - row);
        let put = |ring: Tensor<B, 4>, new: Tensor<B, 4>| {
            let [a, b, _, d] = ring.dims();
            let part = |from, to| new.clone().slice([0..a, 0..b, from..to, 0..d]);
            let ring = ring.slice_assign([0..a, 0..b, row..row + first, 0..d], part(0, first));
            match n - first {
                0 => ring,
                rest => ring.slice_assign([0..a, 0..b, 0..rest, 0..d], part(first, n)),
            }
        };
        for (layer, (k, v)) in self.draft.layers.iter().zip(&mut self.context.layers) {
            let (new_k, new_v) = layer.keys_values(cfg, x.clone(), &rope);
            *k = put(k.clone(), new_k);
            *v = put(v.clone(), new_v);
        }
        self.context.len = start + n;
    }

    /// The final normed rows (`[rows, hidden]`) of the block of `anchor`, at the committed length,
    /// and `rows - 1` masks.
    pub fn block(&self, anchor: i32, rows: usize) -> Tensor<B, 2> {
        let cfg = &self.draft.config;
        assert!(rows >= 2 && rows <= cfg.block, "a block of {rows}");
        assert!(
            !self.is_empty(),
            "the draft holds the prompt's context first"
        );
        let mut ids = vec![cfg.mask_token; rows];
        ids[0] = anchor;
        let ids = Tensor::<B, 2, Int>::from_data(TensorData::new(ids, [1, rows]), &self.device);
        let mut x = self.target.table_rows(ids, DType::F32);
        let rope = Rope::<B>::new(
            self.context.len,
            rows,
            cfg.head_dim,
            cfg.rope_theta,
            DType::F32,
            &self.device,
        );
        let hidden = Tensor::<B, 4, Bool>::from_data(
            TensorData::new(
                self.context.hidden(cfg.window, rows),
                [1, 1, rows, cfg.window + rows],
            ),
            &self.device,
        );
        for (layer, context) in self.draft.layers.iter().zip(&self.context.layers) {
            x = layer.forward(cfg, x, &rope, context.clone(), hidden.clone());
        }
        self.draft.norm.forward(x).reshape([rows, cfg.hidden])
    }

    /// The candidates and their scores for `drafts` tokens after `anchor`.
    pub fn lattice(&self, anchor: i32, drafts: usize) -> Lattice<B> {
        let cfg = &self.draft.config;
        let (h, r, c) = (cfg.hidden, cfg.rank, cfg.candidates);
        let selector = &self.draft.candidate_selector;
        let rows = self.block(anchor, drafts + 1).slice([1..drafts + 1, 0..h]);
        let logits = self.target.head(rows.clone()).mul_scalar(cfg.logit_scale);
        let logits = match cfg.logit_cap {
            Some(cap) => logits.div_scalar(cap).tanh().mul_scalar(cap),
            None => logits,
        };
        let (unary, candidates) = logits.topk_with_indices(c, 1);
        // The candidates of the row before: for the first row, the anchor in every place.
        let anchors =
            Tensor::<B, 2, Int>::from_data(TensorData::new(vec![anchor; c], [1, c]), &self.device);
        let before = if drafts == 1 {
            anchors
        } else {
            let earlier = candidates.clone().slice([0..drafts - 1, 0..c]);
            Tensor::cat(vec![anchors, earlier], 0)
        };
        let code = |book: &Param<Tensor<B, 2>>, of: Tensor<B, 2, Int>| {
            book.val()
                .select(0, of.reshape([drafts * c]))
                .cast(DType::F32)
                .reshape([drafts, c, r])
        };
        let hidden = project(rows.reshape([1, drafts, h]), &selector.hidden_projection)
            .reshape([drafts, 1, r]);
        let pairs = (code(&selector.predecessor_codebook, before) * hidden)
            .matmul(code(&selector.successor_codebook, candidates.clone()).swap_dims(1, 2));
        let scores = pairs + unary.clone().reshape([drafts, 1, c]);
        Lattice {
            candidates,
            unary,
            scores,
        }
    }
}

impl<B: Backend> Drafter<Tensor<B, 3>> for DFlashDrafter<'_, B> {
    fn commit(&mut self, taps: &Tensor<B, 3>, rows: usize) {
        self.inject(taps.clone().narrow(0, 0, rows));
    }

    fn propose(&mut self, anchor: i32, position: usize, k: usize) -> Vec<i32> {
        assert_eq!(
            position,
            self.len(),
            "the draft holds every committed token"
        );
        self.lattice(anchor, k).drafts()
    }
}

/// Glimmer as a [`Verifier`], eagerly: its greedy choices and its taps. Its state is its caches
/// alone, whose rows past the length are never read and are written over by the next pass, so rolling
/// back is setting the length.
pub struct GlimmerVerifier<'a, B: Backend> {
    model: &'a Glimmer<B>,
    cache: Cache<B>,
    taps: &'static [usize],
    device: B::Device,
}

impl<'a, B: Backend> GlimmerVerifier<'a, B> {
    pub fn new(
        model: &'a Glimmer<B>,
        taps: &'static [usize],
        max_len: usize,
        device: &B::Device,
    ) -> Self {
        Self {
            model,
            cache: model.cache(max_len, DType::F32, device),
            taps,
            device: device.clone(),
        }
    }
}

impl<B: Backend> Verifier for GlimmerVerifier<'_, B> {
    type Features = Tensor<B, 3>;

    fn len(&self) -> usize {
        self.cache.len
    }

    fn extend(&mut self, tokens: &[i32]) -> Extended<Tensor<B, 3>> {
        let t = tokens.len();
        let ids = Tensor::from_data(TensorData::new(tokens.to_vec(), [1, t]), &self.device);
        let (x, features) =
            self.model
                .hidden_with_taps(ids, &mut self.cache, self.taps, DType::F32);
        let logits = self
            .model
            .logits(x.reshape([t, self.model.config().hidden]));
        let vocab = logits.dims()[1];
        Extended {
            next: floats(logits)
                .chunks(vocab)
                .map(|row| argmax(row) as i32)
                .collect(),
            features,
        }
    }

    fn rollback(&mut self, len: usize) {
        assert!(len <= self.cache.len, "a rollback goes back");
        self.cache.len = len;
    }
}
