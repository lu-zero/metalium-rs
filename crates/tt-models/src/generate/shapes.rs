//! Which chunks and steps are captured ([`Shapes`]), and how a prompt is cut into chunks
//! ([`schedule`]).

#[cfg(doc)]
use super::decoder::FixedShapeDecoder;
#[cfg(doc)]
use super::traced::TracedGenerator;
use super::GenerateError;

/// One chunk of a prompt: `n` real tokens from `start`, fed as a chunk of `c >= n`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chunk {
    pub start: usize,
    pub n: usize,
    pub c: usize,
}

/// The smallest chunk whose capture [`TracedGenerator`]'s build refuses ([`probe_refuse_chunks_from`]).
pub(super) static PROBE_REFUSE_CHUNKS_FROM: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);

/// A probe: refuse the capture of every chunk of `rows` rows or more, as the device refuses one
/// that does not fit (`None`: none), for gates of a build that drops refused chunk sizes.
/// Process-wide.
#[doc(hidden)]
pub fn probe_refuse_chunks_from(rows: Option<usize>) {
    PROBE_REFUSE_CHUNKS_FROM.store(
        rows.unwrap_or(usize::MAX),
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// How a prompt of `len` tokens is fed with chunks of the sizes `buckets` (ascending): the
/// smallest that covers it; past the largest, chunks of the largest, then the smallest that
/// covers the rest.
///
/// A chunk of whole tiles (32 rows or more, a multiple of 32) starts at a multiple of 32: a model
/// may rely on it (Inkling's position bias as a band, `inkling::attention::band_bias`). Every chunk but the
/// last is the largest, so this holds wherever the largest is a multiple of 32 or one tile row
/// covers every chunk; other buckets are refused here.
pub fn schedule(len: usize, buckets: &[usize]) -> Vec<Chunk> {
    let largest = *buckets.last().expect("a bucket");
    assert!(
        largest % 32 == 0 || largest < 32 || buckets.iter().all(|&b| b < 32 || b % 32 != 0),
        "chunk sizes {buckets:?}: a chunk of whole tiles would start inside a tile"
    );
    let mut out = Vec::new();
    let mut start = 0;
    while start < len {
        let rest = len - start;
        let c = if rest >= largest {
            largest
        } else {
            *buckets
                .iter()
                .find(|&&b| b >= rest)
                .expect("the largest covers it")
        };
        let n = rest.min(c);
        out.push(Chunk { start, n, c });
        start += n;
    }
    out
}

/// The largest chunk [`Shapes::for_cache`] feeds a prompt in, where the cache and its scores
/// allow ([`score_cap`]), from [`LONG_CACHE`] positions. Measured on the 1.7B (2026-11-19, card
/// 0, the performance contract): buckets to 1,024 against `64,128,256` at 2,048 positions took
/// 9.0 / 11.5 / 14.1% off 512 / 1,024 / 2,000-token prompts and left 128 and 256 within noise
/// (ABBA); 2,048 rows were not measured.
pub const LARGEST_DEFAULT_CHUNK: usize = 1024;

/// The shortest cache whose default chunks go past 256 rows. Below it a longer chunk's trace cost
/// a 256-token prompt more than 0.5% (the 1.7B, ABBA by process: +0.9% with a 512 bucket at 512
/// positions, +1.1% at 1,024, from the programs the extra trace makes the others restore) for
/// 11-13% off 496-1,000-token prompts; a caller with long prompts passes its chunks.
pub const LONG_CACHE: usize = 2048;

/// The largest chunk a cache of `max_len` positions should take for its attention scores: a
/// chunk's attention holds its scores, `[rows, max_len]`, several times over (the composition's
/// softmax), so the largest chunk shrinks as the cache grows to keep that GDDR the same: 512 rows
/// at 8,192 positions, 128 at 32,768, never under 64. `step224` builds the 1.7B at 32,768
/// positions so.
pub fn score_cap(max_len: usize) -> usize {
    (512 * 8192 / max_len.max(1)).max(64)
}

/// The shapes a generation's steps come in: the cache's length, the chunk sizes a prompt is fed
/// in ([`schedule`]), the lengths a decode step attends to (a step at `position` attends to the
/// smallest length above it), and the lengths a chunk attends to (a chunk attends to the smallest
/// length that includes its rows: [`Shapes::chunk_len`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shapes {
    pub max_len: usize,
    pub chunks: Vec<usize>,
    pub steps: Vec<usize>,
    pub prefixes: Vec<usize>,
}

impl Shapes {
    /// The largest chunk: every chunk of a prompt but its last is one.
    pub fn largest_chunk(&self) -> usize {
        *self.chunks.last().expect("a chunk size")
    }

    /// Chunks of `chunks` over a cache of `max_len` positions, decode steps and chunks attending
    /// to 64, 128, 256, ... positions below `max_len`, then all of them.
    pub fn new(max_len: usize, chunks: &[usize]) -> Self {
        let steps: Vec<usize> = std::iter::successors(Some(64usize), |l| l.checked_mul(2))
            .take_while(|&l| l < max_len)
            .chain([max_len])
            .collect();
        Self {
            max_len,
            chunks: chunks.to_vec(),
            prefixes: steps.clone(),
            steps,
        }
    }

    /// [`Self::new`] with the default chunks for a cache of `max_len` positions: powers of two
    /// from 64 up to the largest that divides the cache (as [`schedule`] needs) and is no more
    /// than 256 rows (from [`LONG_CACHE`] positions, [`LARGEST_DEFAULT_CHUNK`]), [`score_cap`] and
    /// half the cache. A cache under 128 positions is one chunk; one that 64 does not divide is
    /// refused by name when a generator is built.
    ///
    /// Half the cache, measured on the 1.7B (2026-11-19, card 0, ABBA by process): a chunk the
    /// cache's length beside the others cost 128- and 1,000-token prompts 1.7% and 2.0% at 1,024
    /// positions, where half the cache did not. The defaults are for decoders whose chunk is a few
    /// products whatever its rows; a decoder with a recurrence stepped a row at a time (Qwen3.5's
    /// DeltaNets) traces ops in proportion to a chunk's rows, and chooses its own.
    pub fn for_cache(max_len: usize) -> Self {
        let largest = if max_len < LONG_CACHE {
            256
        } else {
            LARGEST_DEFAULT_CHUNK
        };
        let cap = largest.min(score_cap(max_len)).min((max_len / 2).max(64));
        let sizes: Vec<usize> = std::iter::successors(Some(64usize), |c| c.checked_mul(2))
            .take_while(|&c| c <= cap)
            .collect();
        let chunks = match sizes.iter().rev().find(|&&c| max_len % c == 0) {
            Some(&largest) => sizes.into_iter().take_while(|&c| c <= largest).collect(),
            None if max_len < 64 => vec![max_len],
            None => vec![64],
        };
        Self::new(max_len, &chunks)
    }

    /// The same, with decode steps attending to `steps` positions (the cache's length is added).
    pub fn with_steps(mut self, steps: &[usize]) -> Self {
        self.steps = steps.to_vec();
        self.steps.push(self.max_len);
        self
    }

    /// The same, with chunks attending to `prefixes` positions (the cache's length is added):
    /// `&[]` has every chunk attend to the whole cache. Each length below the cache's adds a
    /// trace for each chunk size it can hold.
    pub fn with_prefixes(mut self, prefixes: &[usize]) -> Self {
        self.prefixes = prefixes.to_vec();
        self.prefixes.push(self.max_len);
        self
    }

    /// The same with each length rounded up to a multiple of `block(length)` (a decoder's
    /// [`FixedShapeDecoder::length_block`]): the cache to one of that block and of the largest
    /// chunk alike ([`Self::checked`] needs the latter), each step's and chunk's length to one of
    /// its own block, at most the cache's. Unchanged where every block is 1.
    pub fn rounded(&self, block: impl Fn(usize) -> usize) -> Shapes {
        fn gcd(a: usize, b: usize) -> usize {
            if b == 0 {
                a
            } else {
                gcd(b, a % b)
            }
        }
        let b = block(self.max_len).max(1);
        let max_len = if b == 1 {
            self.max_len
        } else {
            let largest = self.chunks.iter().copied().max().unwrap_or(1).max(1);
            self.max_len.next_multiple_of(b / gcd(b, largest) * largest)
        };
        let up = |lens: &[usize]| -> Vec<usize> {
            lens.iter()
                .map(|&l| {
                    if l == self.max_len {
                        max_len
                    } else {
                        l.next_multiple_of(block(l).max(1)).min(max_len)
                    }
                })
                .collect()
        };
        Shapes {
            max_len,
            chunks: self.chunks.clone(),
            steps: up(&self.steps),
            prefixes: up(&self.prefixes),
        }
    }

    /// Sorted and checked: every chunk and step length a shape the cache can take.
    pub(crate) fn checked(&self) -> Result<Shapes, GenerateError> {
        let sorted = |v: &[usize]| {
            let mut v = v.to_vec();
            v.sort_unstable();
            v.dedup();
            v
        };
        let (chunks, steps, prefixes) = (
            sorted(&self.chunks),
            sorted(&self.steps),
            sorted(&self.prefixes),
        );
        let max_len = self.max_len;
        if chunks.is_empty() {
            return Err(GenerateError::Refused("no chunk sizes".into()));
        }
        let fits = |v: &[usize]| v[0] > 0 && *v.last().unwrap() <= max_len;
        if !fits(&chunks) {
            return Err(GenerateError::Refused(format!(
                "chunk sizes {chunks:?} for a cache of {max_len} positions"
            )));
        }
        // A chunk writes its rows only (`FixedCache::chunk_write`), so none may fall past the
        // cache: [`schedule`] starts every chunk but the last on a multiple of the largest, and
        // the last at most the largest long, so a cache a multiple of the largest holds them all.
        let largest = *chunks.last().unwrap();
        if max_len % largest != 0 {
            return Err(GenerateError::Refused(format!(
                "a cache of {max_len} positions for chunks of up to {largest}: it must be a \
                 multiple of the largest chunk"
            )));
        }
        if steps.last() != Some(&max_len) || !fits(&steps) {
            return Err(GenerateError::Refused(format!(
                "decode steps attending to {steps:?} positions of {max_len}: the last must be the \
                 cache's length"
            )));
        }
        if prefixes.last() != Some(&max_len) || !fits(&prefixes) {
            return Err(GenerateError::Refused(format!(
                "chunks attending to {prefixes:?} positions of {max_len}: the last must be the \
                 cache's length"
            )));
        }
        Ok(Shapes {
            max_len,
            chunks,
            steps,
            prefixes,
        })
    }

    /// The length `chunk` attends to: the smallest of [`Self::prefixes`] that includes every row
    /// it writes, `start + c` (a padded chunk's padding rows too, so each row sees itself).
    pub fn chunk_len(&self, chunk: Chunk) -> usize {
        self.prefixes
            .iter()
            .copied()
            .filter(|&l| l >= chunk.start + chunk.c)
            .min()
            .unwrap_or(self.max_len)
    }

    /// The `(c, len)` pairs a [`TracedGenerator`] captures: each chunk size with each length that
    /// holds it.
    pub(crate) fn chunk_keys(&self) -> Vec<(usize, usize)> {
        self.chunks
            .iter()
            .flat_map(|&c| {
                self.prefixes
                    .iter()
                    .filter(move |&&len| len >= c)
                    .map(move |&len| (c, len))
            })
            .collect()
    }

    /// The length a decode step at `position` attends to: the smallest above it.
    pub fn step_len(&self, position: usize) -> usize {
        *self
            .steps
            .iter()
            .find(|&&l| l > position)
            .unwrap_or(&self.max_len)
    }
}

/// Positions a generation of `steps` tokens after `prompt` writes: the prompt's, and one for each
/// fed-back token.
pub(crate) fn check_request(
    prompt: &[i32],
    steps: usize,
    max_len: usize,
) -> Result<(), GenerateError> {
    if prompt.is_empty() || steps == 0 {
        return Err(GenerateError::Refused(format!(
            "a prompt of {} tokens and {steps} steps",
            prompt.len()
        )));
    }
    let needed = prompt.len() + steps - 1;
    if needed > max_len {
        return Err(GenerateError::Capacity { needed, max_len });
    }
    Ok(())
}

/// A chunk's tokens, padded with id 0.
pub(crate) fn padded(prompt: &[i32], chunk: Chunk) -> Vec<i32> {
    let mut t = prompt[chunk.start..chunk.start + chunk.n].to_vec();
    t.resize(chunk.c, 0);
    t
}

/// `tokens` from position `start` on as `buckets` cut them ([`schedule`]).
pub(crate) fn schedule_from(start: usize, tokens: usize, buckets: &[usize]) -> Vec<Chunk> {
    let mut chunks = schedule(tokens, buckets);
    chunks.iter_mut().for_each(|c| c.start += start);
    chunks
}
