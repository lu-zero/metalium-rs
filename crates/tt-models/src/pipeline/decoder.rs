//! What a decoder in stages implements: [`StagedDecoder`], and [`ShardedDecoder`] for stages in
//! shards.

use burn::tensor::backend::Backend;
use burn::tensor::{Int, Tensor};

use crate::generate::{host_rows, FixedShapeCache, FixedShapeDecoder};

/// What a stage's pass starts from.
#[derive(Clone, Debug)]
pub enum Enter<B: Backend> {
    /// The tokens' ids `[1, t]`: the first stage.
    Tokens(Tensor<B, 2, Int>),
    /// What the stage before left, `[t, width]` F32 ([`StagedDecoder::width`]).
    Streams(Tensor<B, 2>),
}

/// A run of a decoder's layers, with the cache of those layers alone. Its passes are
/// [`FixedShapeDecoder`]'s, from [`Enter`] to the logits `[1, vocab]`, or before the last stage to
/// the streams `[t, width]` the next one enters with.
pub trait StagedDecoder<B: Backend>: FixedShapeDecoder<B> {
    /// Whether the model's first layers and its last are here.
    fn ends(&self) -> [bool; 2];

    /// The values a token carries from one stage to the next.
    fn width(&self) -> usize;

    /// [`FixedShapeDecoder::chunk_with`] of these layers.
    fn chunk_from(
        &self,
        enter: Enter<B>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Self::Cache,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>);

    /// [`FixedShapeDecoder::step_with`] of these layers.
    fn step_from(
        &self,
        enter: Enter<B>,
        position: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Self::Cache,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>);

    /// How many tokens the last stage guesses ([`Self::guess`]) for a round of
    /// [`FixedShapeDecoder::held_rows`], one fewer; 0: it guesses none.
    fn guesses(&self) -> usize {
        0
    }

    /// [`Self::chunk_from`] of the last stage where it guesses, with the token after each row (`next`,
    /// `[1, t]`) and its start and last row together.
    fn chunk_before(
        &self,
        enter: Enter<B>,
        [start, last]: [Tensor<B, 1, Int>; 2],
        next: Tensor<B, 2, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Self::Cache,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let _ = (enter, start, last, next, rows, len, cache);
        unreachable!("{} guesses nothing", std::any::type_name::<Self>())
    }

    /// [`FixedShapeDecoder::round_with`] of these layers.
    fn round_from(
        &self,
        enter: Enter<B>,
        start: Tensor<B, 1, Int>,
        kept: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Self::Cache,
    ) -> (Tensor<B, 2>, Vec<Tensor<B, 4>>) {
        let _ = (enter, start, kept, rows, len, cache);
        unreachable!("{} has no pass of guesses", std::any::type_name::<Self>())
    }

    /// [`Self::guesses`] tokens (`[1, 1]` each) after `chosen[last]`, and the new state. `chosen`
    /// (`[1, held_rows]`) are the tokens after each row of the last pass (a round's rows; a chunk's
    /// last token or a step's first), whose first row was at position `start`; those past `last` are
    /// anything.
    fn guess(
        &self,
        chosen: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        len: usize,
        cache: &Self::Cache,
    ) -> (Vec<Tensor<B, 2, Int>>, Vec<Tensor<B, 4>>) {
        let _ = (chosen, start, last, len, cache);
        unreachable!("{} guesses nothing", std::any::type_name::<Self>())
    }
}

/// What a pass takes on one shard of a stage.
#[derive(Clone, Debug)]
pub struct Fed<B: Backend> {
    pub enter: Enter<B>,
    /// The first row's position, `[1]`.
    pub start: Tensor<B, 1, Int>,
    /// `[1]`: a chunk's last row, or the tokens kept of the round before a round; no step's.
    pub last: Tensor<B, 1, Int>,
    /// `[1, t]`: the token after each row of a chunk, where the last stage guesses.
    pub next: Option<Tensor<B, 2, Int>>,
    /// The host's rows of the tokens ([`FixedShapeDecoder::host_rows`]).
    pub rows: Option<Tensor<B, 3>>,
}

/// What a pass leaves on one shard: the logits or the streams, and the shard's new state.
pub type Left<B> = (Tensor<B, 2>, Vec<Tensor<B, 4>>);

/// What [`ShardedDecoder::guess_on`] takes on one shard: [`StagedDecoder::guess`]'s `chosen`, and its
/// `start` and `last`.
pub type Chosen<B> = (Tensor<B, 2, Int>, [Tensor<B, 1, Int>; 2]);

/// What [`ShardedDecoder::guess_on`] leaves on one shard: the guesses, and the shard's new state.
pub type Guessed<B> = (Vec<Tensor<B, 2, Int>>, Vec<Tensor<B, 4>>);

/// A stage in shards that run in lockstep, a card each: [`StagedDecoder`]'s passes, with what they take
/// and leave by shard, and a cache a shard (`caches[r]` shard `r`'s, holding its part of the state).
/// The shards reach each other inside a pass, by a [`crate::parallel::Link`].
///
/// Every shard leaves the whole streams, equal bit for bit, for shard `r` hands them to shard `r` of the
/// next stage; and every shard of the last stage the whole logits, of which the first shard's are read.
///
/// A [`StagedDecoder`] is a stage of one shard. The methods with a default are for a stage whose model
/// has the pass, as [`FixedShapeDecoder`]'s and [`StagedDecoder`]'s of the same name.
pub trait ShardedDecoder<B: Backend>: Sync {
    /// One shard's cache.
    type Cache: FixedShapeCache<B>;

    /// The shards of this stage.
    fn shards(&self) -> usize;
    /// Whether the model's first layers and its last are here.
    fn ends(&self) -> [bool; 2];
    /// The values a token carries from one stage to the next.
    fn width(&self) -> usize;
    /// An empty cache of `max_len` positions for shard `rank`, on its device.
    fn new_cache(&self, rank: usize, max_len: usize, device: &B::Device) -> Self::Cache;
    /// [`FixedShapeDecoder::snapshot_identity`].
    fn snapshot_identity(&self) -> Option<burn_tt::snapshot::Identity>;

    /// [`StagedDecoder::chunk_from`], and `chunk_before` where the shards are fed the token after each
    /// row ([`Fed::next`]).
    fn chunk_on(&self, fed: Vec<Fed<B>>, len: usize, caches: &[Self::Cache]) -> Vec<Left<B>>;
    /// [`StagedDecoder::step_from`].
    fn step_on(&self, fed: Vec<Fed<B>>, len: usize, caches: &[Self::Cache]) -> Vec<Left<B>>;

    fn numerics(&self) -> Option<burn_tt::Numerics> {
        None
    }
    fn length_block(&self, len: usize) -> usize {
        let _ = len;
        1
    }
    fn has_fresh_state(&self) -> bool {
        false
    }
    fn host_rows(&self) -> usize {
        0
    }
    fn prefetch_host_rows(&self, tokens: &[i32]) {
        let _ = tokens;
    }
    /// The host's rows of `tokens`, which follow `history`, padded to `c` rows; `None` where the stage
    /// takes none.
    fn host_input(&self, history: &[i32], tokens: &[i32], c: usize) -> Option<Vec<f32>> {
        let _ = (history, tokens, c);
        None
    }
    fn catch_up_past(&self, max_len: usize) -> Option<usize> {
        let _ = max_len;
        None
    }
    /// [`FixedShapeDecoder::caught_up`]: each shard's state.
    fn caught_up_on(&self, caches: &[Self::Cache]) -> Vec<Vec<Tensor<B, 4>>> {
        let _ = caches;
        unreachable!(
            "{} leaves nothing to catch up",
            std::any::type_name::<Self>()
        )
    }
    fn held_rows(&self) -> usize {
        0
    }
    fn guesses(&self) -> usize {
        0
    }
    /// [`StagedDecoder::round_from`].
    fn round_on(&self, fed: Vec<Fed<B>>, len: usize, caches: &[Self::Cache]) -> Vec<Left<B>> {
        let _ = (fed, len, caches);
        unreachable!("{} has no pass of guesses", std::any::type_name::<Self>())
    }
    /// [`FixedShapeDecoder::settled`]: each shard's state.
    fn settled_on(
        &self,
        kept: Vec<Tensor<B, 1, Int>>,
        caches: &[Self::Cache],
    ) -> Vec<Vec<Tensor<B, 4>>> {
        let _ = (kept, caches);
        unreachable!("{} has no pass of guesses", std::any::type_name::<Self>())
    }
    /// [`StagedDecoder::guess`]: `chosen[r]` on shard `r`.
    fn guess_on(
        &self,
        chosen: Vec<Chosen<B>>,
        len: usize,
        caches: &[Self::Cache],
    ) -> Vec<Guessed<B>> {
        let _ = (chosen, len, caches);
        unreachable!("{} guesses nothing", std::any::type_name::<Self>())
    }
}

/// The only one of a stage of one shard.
fn only<T>(mut of: Vec<T>) -> T {
    assert_eq!(of.len(), 1, "a stage of one shard");
    of.remove(0)
}

impl<B: Backend, M: StagedDecoder<B>> ShardedDecoder<B> for M {
    type Cache = <M as FixedShapeDecoder<B>>::Cache;

    fn shards(&self) -> usize {
        1
    }
    fn ends(&self) -> [bool; 2] {
        StagedDecoder::ends(self)
    }
    fn width(&self) -> usize {
        StagedDecoder::width(self)
    }
    fn new_cache(&self, _: usize, max_len: usize, device: &B::Device) -> Self::Cache {
        FixedShapeDecoder::new_cache(self, max_len, device)
    }
    fn snapshot_identity(&self) -> Option<burn_tt::snapshot::Identity> {
        FixedShapeDecoder::snapshot_identity(self)
    }
    fn chunk_on(&self, fed: Vec<Fed<B>>, len: usize, caches: &[Self::Cache]) -> Vec<Left<B>> {
        let (fed, cache) = (only(fed), &caches[0]);
        vec![match fed.next {
            Some(next) => {
                self.chunk_before(fed.enter, [fed.start, fed.last], next, fed.rows, len, cache)
            }
            None => self.chunk_from(fed.enter, fed.start, fed.last, fed.rows, len, cache),
        }]
    }
    fn step_on(&self, fed: Vec<Fed<B>>, len: usize, caches: &[Self::Cache]) -> Vec<Left<B>> {
        let fed = only(fed);
        vec![self.step_from(fed.enter, fed.start, fed.rows, len, &caches[0])]
    }
    fn numerics(&self) -> Option<burn_tt::Numerics> {
        FixedShapeDecoder::numerics(self)
    }
    fn length_block(&self, len: usize) -> usize {
        FixedShapeDecoder::length_block(self, len)
    }
    fn has_fresh_state(&self) -> bool {
        FixedShapeDecoder::has_fresh_state(self)
    }
    fn host_rows(&self) -> usize {
        FixedShapeDecoder::host_rows(self)
    }
    fn prefetch_host_rows(&self, tokens: &[i32]) {
        FixedShapeDecoder::prefetch_host_rows(self, tokens);
    }
    fn host_input(&self, history: &[i32], tokens: &[i32], c: usize) -> Option<Vec<f32>> {
        host_rows(self, history, tokens, c)
    }
    fn catch_up_past(&self, max_len: usize) -> Option<usize> {
        FixedShapeDecoder::catch_up_past(self, max_len)
    }
    fn caught_up_on(&self, caches: &[Self::Cache]) -> Vec<Vec<Tensor<B, 4>>> {
        vec![self.caught_up(&caches[0])]
    }
    fn held_rows(&self) -> usize {
        FixedShapeDecoder::held_rows(self)
    }
    fn guesses(&self) -> usize {
        StagedDecoder::guesses(self)
    }
    fn round_on(&self, fed: Vec<Fed<B>>, len: usize, caches: &[Self::Cache]) -> Vec<Left<B>> {
        let fed = only(fed);
        vec![self.round_from(fed.enter, fed.start, fed.last, fed.rows, len, &caches[0])]
    }
    fn settled_on(
        &self,
        kept: Vec<Tensor<B, 1, Int>>,
        caches: &[Self::Cache],
    ) -> Vec<Vec<Tensor<B, 4>>> {
        vec![self.settled(only(kept), &caches[0])]
    }
    fn guess_on(
        &self,
        chosen: Vec<Chosen<B>>,
        len: usize,
        caches: &[Self::Cache],
    ) -> Vec<Guessed<B>> {
        let (chosen, [start, last]) = only(chosen);
        vec![self.guess(chosen, start, last, len, &caches[0])]
    }
}
