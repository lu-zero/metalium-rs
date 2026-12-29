//! [`Plan`]: the shapes a [`Traced`] model's passes come in.

use super::super::sharded::STEP_ROWS;
use crate::generate::GenerateError;

/// The shortest length [`Plan::for_context`] attends to is at least this.
const SHORTEST_LEN: usize = 4096;

/// The longest length whose next shorter one is a quarter of it; a longer one's is half. A pass's global
/// layers read every key of its length, so what a sequence pays for keys it has not got grows with the
/// length, and past this one it is worth another trace.
const LONGEST_QUARTERED: usize = 96 * 1024;

/// The longest length a chunk smaller than the plan's largest attends to. Such a chunk makes a short
/// prompt's first token sooner; past this many positions the chunks before it took seconds, and its
/// trace, whose GDDR grows with the length, buys nothing.
const SMALL_CHUNK_LEN: usize = 32_768;

/// The shapes a [`Traced`] model's passes come in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    /// Positions a sequence may take.
    pub max_len: usize,
    /// Sequences a step decodes.
    pub slots: usize,
    /// Rows a chunk of a prompt may have.
    pub chunks: Vec<usize>,
    /// The lengths the global layers attend to: a pass takes the shortest that holds its
    /// positions, the longest being `max_len`.
    pub lens: Vec<usize>,
    /// The tokens a slot of the passes that check drafted ones ([`Traced::check`]), of
    /// [`STEP_ROWS`]; none where nothing drafts.
    pub checks: Vec<usize>,
    /// The tokens a slot of the rounds a model with a draft takes ([`Traced::round`]), of
    /// [`STEP_ROWS`]. With any, the plan has no steps: a round does what a step does and drafts.
    pub rounds: Vec<usize>,
}

impl Plan {
    /// A plan for `slots` sequences of at least `positions` each, prompts in chunks of `chunks`: a
    /// cache of whole largest chunks, attended to by halves of it down to [`LONGEST_QUARTERED`] and by
    /// quarters from there to about 8,192 positions, so that a short sequence does not pay for a long
    /// one's cache.
    pub fn for_context(positions: usize, slots: usize, chunks: &[usize]) -> Self {
        let largest = chunks.iter().copied().max().unwrap_or(32).max(32);
        let max_len = positions.next_multiple_of(largest);
        let mut lens = vec![max_len];
        while let Some(&l) = lens.last().filter(|&&l| l / 4 >= SHORTEST_LEN) {
            let part = if l > LONGEST_QUARTERED { 2 } else { 4 };
            let shorter = (l / part).next_multiple_of(largest);
            // A chunk near that part of the cache rounds back up to it.
            if shorter >= l {
                break;
            }
            lens.push(shorter);
        }
        Self {
            max_len,
            slots,
            chunks: chunks.to_vec(),
            lens,
            checks: Vec::new(),
            rounds: Vec::new(),
        }
    }

    /// The chunks the plan has traces of, each size at the lengths it attends to: the largest at
    /// every one, a smaller one at those up to [`SMALL_CHUNK_LEN`].
    pub(super) fn chunk_keys(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let largest = self.chunks.iter().copied().max().unwrap_or(0);
        self.chunks.iter().flat_map(move |&c| {
            let lens = self.lens.iter().copied();
            lens.filter(move |&len| len >= c && (c == largest || len <= SMALL_CHUNK_LEN))
                .map(move |len| (c, len))
        })
    }

    /// The smallest chunk for `rows` tokens from position `start` on, and the shortest length that
    /// holds it.
    pub(super) fn chunk_for(
        &self,
        rows: usize,
        start: usize,
    ) -> Result<(usize, usize), GenerateError> {
        let holds = |&(c, len): &(usize, usize)| c >= rows && start + c <= len;
        let key = self.chunk_keys().filter(holds).min();
        key.filter(|_| rows > 0).ok_or_else(|| {
            GenerateError::Refused(format!("a chunk of {rows} tokens from position {start}"))
        })
    }

    /// Where a prompt may start whose first `common` tokens are those of a staged prompt of `held`:
    /// the last boundary of largest chunks they share, or 0 where a sliding layer's ring of `config`'s
    /// has lost a row of the window before it. A ring's rows are written on by the staged prompt's
    /// chunks past the boundary, padding too; the global layers keep every position. So too for a
    /// slot's sequence, whose rows past its prompt steps wrote.
    pub fn resumes(
        &self,
        config: &crate::glimmer::GlimmerConfig,
        held: usize,
        common: usize,
    ) -> usize {
        let largest = self.chunks.iter().copied().max().unwrap_or(1);
        let at = common / largest * largest;
        let written = held.next_multiple_of(largest);
        let spare = config.ring(largest) - (config.sliding_window - 1);
        if written.saturating_sub(at) <= spare {
            at
        } else {
            0
        }
    }

    /// The shortest length that holds `positions` of them.
    pub fn len_for(&self, positions: usize) -> Result<usize, GenerateError> {
        let holds = self.lens.iter().copied().filter(|&l| l >= positions);
        holds.min().ok_or(GenerateError::Capacity {
            needed: positions,
            max_len: self.max_len,
        })
    }

    pub(super) fn check(&self) -> Result<(), GenerateError> {
        let whole = |x: usize| x >= 32 && x % 32 == 0;
        let ok = self.slots >= 1
            && !self.chunks.is_empty()
            && self.chunks.iter().all(|&c| whole(c) && c <= self.max_len)
            && self.lens.iter().all(|&l| whole(l) && l <= self.max_len)
            && self.lens.contains(&self.max_len)
            && self
                .checks
                .iter()
                .chain(&self.rounds)
                .all(|r| *r > 1 && STEP_ROWS.contains(r));
        ok.then_some(())
            .ok_or_else(|| GenerateError::Refused(format!("{self:?}")))
    }
}
