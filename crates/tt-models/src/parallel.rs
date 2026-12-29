//! A model dealt over cards, whichever model it is: its layers in stages, each stage in shards
//! (`docs/guide/multi-card.md`, "Shards and stages").
//!
//! - **Shards** hold a part of every layer they share and run it in lockstep. What each made crosses
//!   to the others by a [`Link`]: [`RingLink`] over the cards' Ethernet, [`SameDevice`] in a host test.
//! - **Stages** hold runs of layers ([`StageSpec`]), cut so that none holds up the others
//!   ([`partition_layers`]).
//! - A shard's or a stage's traces are of its own cards ([`StateTraces`]).
//!
//! `burn_tt::LayoutSpec` says which card is which shard of which stage.

use std::ops::Range;

use burn::tensor::backend::Backend;
use burn::tensor::{Tensor, TensorPrimitive};
use burn_tt::mesh_group::{all_gather, GroupStateTraces, GroupStep};
use burn_tt::snapshot::{Restored, Trace};
use burn_tt::{InputPayload, OutputPayload, SharedStateTraces, TtDevice, TtError, TtTensor};

use crate::generate::{float, with_chunk_reuse, GenerateError, TracedBackend};

/// How the shards' tensors reach each other.
pub trait Link<B: Backend>: Send + Sync {
    /// Shard `c`'s `parts[c]` on every shard: `out[c][i]` is shard `i`'s part on shard `c`'s
    /// device, bit for bit.
    fn all(&self, parts: Vec<Tensor<B, 3>>) -> Vec<Vec<Tensor<B, 3>>>;
}

/// Shards that share one device: a host test's, or a model of one shard.
#[derive(Clone, Copy, Debug)]
pub struct SameDevice;

impl<B: Backend> Link<B> for SameDevice {
    fn all(&self, parts: Vec<Tensor<B, 3>>) -> Vec<Vec<Tensor<B, 3>>> {
        parts.iter().map(|_| parts.clone()).collect()
    }
}

/// One shard run alone as shard 0 of `n`: every other shard's part is taken to be its own, so the
/// arithmetic, its shapes and its cost on a card are a shard's and **the result is not the
/// model's**. For timing a shard's part of a model on one card.
#[derive(Clone, Copy, Debug)]
pub struct Echo(pub usize);

impl<B: Backend> Link<B> for Echo {
    fn all(&self, parts: Vec<Tensor<B, 3>>) -> Vec<Vec<Tensor<B, 3>>> {
        parts.into_iter().map(|p| vec![p; self.0]).collect()
    }
}

/// Shards a card each, every one a neighbour of the one before in their mesh
/// (`burn_tt::mesh_group::all_gather`): the parts cross over Ethernet, two cards' in one exchange.
#[derive(Clone, Copy, Debug)]
pub struct RingLink;

impl<B: TracedBackend> Link<B> for RingLink {
    fn all(&self, parts: Vec<Tensor<B, 3>>) -> Vec<Vec<Tensor<B, 3>>> {
        let native: Vec<[TtTensor; 1]> = parts.iter().map(|t| [float(t.clone())]).collect();
        let native: Vec<&[TtTensor]> = native.iter().map(|t| &t[..]).collect();
        let got = all_gather(&native).unwrap_or_else(|e| panic!("the shards' exchange: {e}"));
        let wrap = |t: TtTensor| Tensor::new(TensorPrimitive::Float(B::from_native(t)));
        let on_shard = |(c, of): (usize, Vec<Vec<TtTensor>>)| {
            let each = of.into_iter().enumerate();
            let each = each.map(|(i, mut t)| match i == c {
                true => parts[c].clone(),
                false => wrap(t.remove(0)),
            });
            each.collect()
        };
        got.into_iter().enumerate().map(on_shard).collect()
    }
}

/// Which shard of how many.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShardSpec {
    pub rank: usize,
    pub world: usize,
}

impl ShardSpec {
    /// This shard's of `world` equal parts of `0..total`.
    pub fn share(self, total: usize) -> Range<usize> {
        let Self { rank, world } = self;
        assert!(rank < world, "shard {rank} of {world}");
        assert_eq!(total % world, 0, "{total} in {world} equal parts");
        total / world * rank..total / world * (rank + 1)
    }
}

/// Which stage of how many, and the model's layers it runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageSpec {
    pub stage: usize,
    pub stages: usize,
    pub layers: Range<usize>,
}

impl StageSpec {
    /// The stages whose layers are `cut` ([`partition_layers`]).
    pub fn all(cut: Vec<Range<usize>>) -> Vec<Self> {
        let stages = cut.len();
        let of = |(stage, layers)| Self {
            stage,
            stages,
            layers,
        };
        cut.into_iter().enumerate().map(of).collect()
    }

    /// Whether the model's embedding and its head are here (`StagedDecoder::ends`).
    pub fn ends(&self) -> [bool; 2] {
        [self.stage == 0, self.stage + 1 == self.stages]
    }
}

/// The layers of each of `stages` consecutive stages, at least one each, such that the slowest stage
/// is as fast as can be: `layers[i]` is what layer `i` takes, `ends` what comes with the first stage
/// (the embedding) and with the last (the head, a draft), all in one unit. Of equal cuts, the one
/// that leaves the first stages the least.
pub fn partition_layers(layers: &[f64], ends: [f64; 2], stages: usize) -> Vec<Range<usize>> {
    let n = layers.len();
    assert!(
        (1..=n).contains(&stages),
        "{n} layers in {stages} stages, at least one each"
    );
    let of = |stage: usize, span: Range<usize>| {
        let first = if stage == 0 { ends[0] } else { 0.0 };
        let last = if stage + 1 == stages { ends[1] } else { 0.0 };
        layers[span].iter().sum::<f64>() + first + last
    };
    // `best[i]`: the slowest of the stages from this one on, over the layers from `i` on, and where
    // this one ends.
    let mut best: Vec<Option<(f64, usize)>> = vec![None; n + 1];
    let mut cuts = Vec::new();
    for stage in (0..stages).rev() {
        let next = best;
        let from = |i: usize| {
            let ends = match stage + 1 == stages {
                true => n..n + 1,
                false => i + 1..n,
            };
            let ends = ends.filter(|&end| end > i);
            let slowest = ends.filter_map(|end| {
                let rest = match stage + 1 == stages {
                    true => 0.0,
                    false => next[end]?.0,
                };
                Some((of(stage, i..end).max(rest), end))
            });
            slowest.min_by(|a, b| a.0.total_cmp(&b.0))
        };
        best = (0..=n).map(from).collect();
        cuts.push(best.clone());
    }
    let mut at = 0;
    let cut = cuts.iter().rev().map(|best| {
        let end = best[at].expect("a cut of enough layers").1;
        std::mem::replace(&mut at, end)..end
    });
    cut.collect()
}

/// Traces over one state, on one card or on each of a group's: what a stage of one shard or of
/// several captures its passes into.
pub enum StateTraces<K: Ord + Copy + std::fmt::Debug> {
    One(SharedStateTraces<K>),
    Group(Box<GroupStateTraces<K>>),
}

impl<K: Ord + Copy + std::fmt::Debug> StateTraces<K> {
    /// Traces over `state`, `state[c]` the tensors of `devices[c]`.
    pub fn new(devices: &[TtDevice], mut state: Vec<Vec<TtTensor>>) -> Result<Self, TtError> {
        Ok(match devices {
            [_] if state.len() == 1 => Self::One(SharedStateTraces::new(state.remove(0))?),
            _ => Self::Group(Box::new(GroupStateTraces::new(devices, state)?)),
        })
    }

    /// Every trace and its key, in the keys' order.
    pub fn traces(&self) -> Vec<(K, Trace<'_>)> {
        match self {
            Self::One(set) => set.traces().map(|(&k, t)| (k, t.into())).collect(),
            Self::Group(set) => set.traces().map(|(&k, t)| (k, t.into())).collect(),
        }
    }

    /// The traces of `named`, by the names a snapshot has them under, taken from `kept`.
    pub fn with_traces(
        self,
        named: impl IntoIterator<Item = (K, String)>,
        kept: &mut Restored,
    ) -> Result<Self, TtError> {
        let named = named.into_iter();
        Ok(match self {
            Self::One(set) => {
                let take = |(k, name): (K, String)| Some((k, kept.traces.remove(&name)?));
                Self::One(set.with_traces(named.filter_map(take))?)
            }
            Self::Group(set) => {
                let take = |(k, name): (K, String)| Some((k, kept.groups.remove(&name)?));
                Self::Group(Box::new(set.with_traces(named.filter_map(take))?))
            }
        })
    }

    /// Card `c`'s state as a set of that card alone: to copy parts of it.
    pub fn card(&self, c: usize) -> &SharedStateTraces<K> {
        match self {
            Self::One(set) => {
                assert_eq!(c, 0, "a set of one card");
                set
            }
            Self::Group(set) => set.card(c),
        }
    }

    /// Share its passes' residency plans with the sets of the same `scope` in this process
    /// (`SharedStateTraces::set_plan_scope`); a group's are its own.
    pub fn set_plan_scope(&mut self, scope: u64) {
        if let Self::One(set) = self {
            set.set_plan_scope(scope);
        }
    }

    /// Keep its passes' residency plans for later processes (`SharedStateTraces::set_plan_name`).
    pub fn set_plan_name(&mut self, name: String) {
        match self {
            Self::One(set) => set.set_plan_name(name),
            Self::Group(set) => set.set_plan_name(name),
        }
    }

    /// Capture the pass `key`: `inputs[c]` and what `f` gives are card `c`'s.
    pub fn capture(
        &mut self,
        key: K,
        inputs: &[Vec<TtTensor>],
        mut f: impl FnMut() -> GroupStep,
    ) -> Result<(), TtError> {
        match self {
            Self::One(set) => {
                let inputs: Vec<&TtTensor> = inputs[0].iter().collect();
                set.capture(key, &inputs, || {
                    let (mut outs, mut new) = f();
                    (outs.remove(0), new.remove(0))
                })?;
            }
            Self::Group(set) => {
                set.capture(key, inputs, f)?;
            }
        }
        Ok(())
    }

    pub(crate) fn missing(key: K) -> TtError {
        TtError::Device(format!("no trace of {key:?}"))
    }

    /// Replay `key` with the same `inputs` on every card, reading back `wanted` of each card's
    /// outputs.
    pub fn replay(
        &self,
        key: K,
        inputs: Vec<InputPayload>,
        wanted: &[usize],
    ) -> Result<Vec<Vec<OutputPayload>>, TtError> {
        let missing = || Self::missing(key);
        Ok(match self {
            Self::One(set) => {
                let trace = set.get(key).ok_or_else(missing)?;
                vec![trace.run_outputs(inputs, wanted)?.outputs]
            }
            Self::Group(set) => {
                let trace = set.get(key).ok_or_else(missing)?;
                let cards = set.state().len();
                let run = trace.run_outputs(vec![inputs; cards], vec![wanted; cards])?;
                run.runs.into_iter().map(|r| r.outputs).collect()
            }
        })
    }

    /// Output `i` of `key` on each card, as its last replay left it: read-only.
    pub fn output_tensors(&self, key: K, i: usize) -> Result<Vec<TtTensor>, TtError> {
        let missing = || Self::missing(key);
        match self {
            Self::One(set) => Ok(vec![set.get(key).ok_or_else(missing)?.output_tensor(i)?]),
            Self::Group(set) => {
                let trace = set.get(key).ok_or_else(missing)?;
                let cards = 0..set.state().len();
                cards.map(|c| trace.output_tensor(c, i)).collect()
            }
        }
    }

    /// The first card's output `i` of `key` as its last replay left it, and what tells the trace from
    /// every other while it lives.
    pub(crate) fn left(&self, key: K, i: usize) -> Result<(usize, TtTensor), TtError> {
        let missing = || Self::missing(key);
        Ok(match self {
            Self::One(set) => {
                let trace = set.get(key).ok_or_else(missing)?;
                (std::ptr::from_ref(trace) as usize, trace.output_tensor(i)?)
            }
            Self::Group(set) => {
                let trace = set.get(key).ok_or_else(missing)?;
                let id = std::ptr::from_ref(trace) as usize;
                (id, trace.output_tensor(0, i)?)
            }
        })
    }

    /// Each card's state.
    pub fn state(&self) -> Vec<&[TtTensor]> {
        match self {
            Self::One(set) => vec![set.state()],
            Self::Group(set) => set.state().iter().map(Vec::as_slice).collect(),
        }
    }
}

/// `capture` run with each device's traces reusing their own intermediates' GDDR
/// ([`with_chunk_reuse`]).
pub(crate) fn with_reuse_on<T>(
    devices: &[TtDevice],
    capture: &mut dyn FnMut() -> Result<T, GenerateError>,
) -> Result<T, GenerateError> {
    match devices {
        [] => capture(),
        [d, rest @ ..] => with_chunk_reuse(d, || with_reuse_on(rest, capture)),
    }
}

#[cfg(test)]
// A cut in one stage is one range.
#[allow(clippy::single_range_in_vec_init)]
mod tests {
    use super::*;

    /// The slowest stage of `cut`.
    fn slowest(layers: &[f64], ends: [f64; 2], cut: &[Range<usize>]) -> f64 {
        let of = |(s, span): (usize, &Range<usize>)| {
            let mut sum: f64 = layers[span.clone()].iter().sum();
            if s == 0 {
                sum += ends[0];
            }
            if s + 1 == cut.len() {
                sum += ends[1];
            }
            sum
        };
        cut.iter().enumerate().map(of).fold(0.0, f64::max)
    }

    /// Every cut of `n` layers in `stages`.
    fn every(n: usize, stages: usize) -> Vec<Vec<Range<usize>>> {
        fn from(at: usize, n: usize, stages: usize) -> Vec<Vec<Range<usize>>> {
            if stages == 1 {
                return vec![vec![at..n]];
            }
            let ends = at + 1..n - stages + 2;
            let rest = ends.flat_map(|end| {
                let rest = from(end, n, stages - 1).into_iter();
                rest.map(move |r| [vec![at..end], r].concat())
            });
            rest.collect()
        }
        from(0, n, stages)
    }

    #[test]
    fn no_cut_has_a_faster_slowest_stage() {
        let mut s = 7u64;
        let mut cost = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            (s >> 60) as f64 + 1.0
        };
        for n in 1..9 {
            for stages in 1..=n.min(4) {
                let layers: Vec<f64> = (0..n).map(|_| cost()).collect();
                for ends in [[0.0, 0.0], [cost(), 3.0 * cost()]] {
                    let cut = partition_layers(&layers, ends, stages);
                    assert_eq!(cut.len(), stages);
                    let joined: Vec<usize> = cut.iter().cloned().flatten().collect();
                    assert_eq!(joined, (0..n).collect::<Vec<_>>(), "{cut:?}");
                    assert!(cut.iter().all(|c| !c.is_empty()), "{cut:?}");
                    let least = every(n, stages);
                    let least = least.iter().map(|c| slowest(&layers, ends, c));
                    let least = least.fold(f64::MAX, f64::min);
                    assert_eq!(slowest(&layers, ends, &cut), least, "{layers:?} {ends:?}");
                }
            }
        }
    }

    #[test]
    fn like_layers_are_cut_in_halves_until_an_end_weighs() {
        let layers = [1.0; 40];
        assert_eq!(partition_layers(&layers, [0.0; 2], 2), [0..20, 20..40]);
        // A head as long as four layers takes two from the last stage.
        assert_eq!(partition_layers(&layers, [0.0, 4.0], 2), [0..22, 22..40]);
        assert_eq!(partition_layers(&layers, [0.0; 2], 1), [0..40]);
    }

    #[test]
    fn a_shard_s_share_and_a_stage_s_ends() {
        let of = |rank| ShardSpec { rank, world: 4 }.share(32);
        assert_eq!([0, 1, 2, 3].map(of), [0..8, 8..16, 16..24, 24..32]);
        let stages = StageSpec::all(vec![0..3, 3..5, 5..9]);
        let ends: Vec<_> = stages.iter().map(StageSpec::ends).collect();
        assert_eq!(ends, [[true, false], [false; 2], [false, true]]);
        assert_eq!(StageSpec::all(vec![0..9])[0].ends(), [true; 2]);
    }
}
