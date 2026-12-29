//! What a cache's running state is good for: whether it is caught up ([`CatchUp`]), and where a
//! later prompt can go on from it ([`Kept`]).

use burn::tensor::backend::Backend;
use burn::tensor::{DType, Tensor, TensorMetadata, TensorPrimitive};
use burn_tt::{SharedStateTraces, TtDevice, TtTensor};

use super::decoder::FixedShapeCache;
#[cfg(doc)]
use super::decoder::FixedShapeDecoder;
use super::shapes::{check_request, Chunk, Shapes};
use super::trace_io::{float_input, TracedBackend};
use super::traced::Key;
use super::GenerateError;

/// Whether a pass needs [`FixedShapeDecoder::caught_up`] first: the first pass attending past the
/// model's [`FixedShapeDecoder::catch_up_past`] after one attending to no more (or after the
/// start, or after the state was set from elsewhere: [`Self::forget`]).
#[derive(Clone, Copy, Debug)]
pub(crate) enum CatchUp {
    /// The model never catches up ([`FixedShapeDecoder::catch_up_past`] is none).
    Disabled,
    /// The last pass attended to at most `past` positions (or there was none yet, or the state
    /// was set from elsewhere: [`Self::forget`]).
    Short { past: usize },
    /// The last pass attended past `past` positions.
    Long { past: usize },
}

impl CatchUp {
    pub(crate) fn new(past: Option<usize>) -> Self {
        match past {
            None => Self::Disabled,
            Some(past) => Self::Short { past },
        }
    }

    /// Before a pass attending to `len` positions: whether to catch up first. Each call is taken
    /// to be followed by that pass.
    pub(crate) fn before(&mut self, len: usize) -> bool {
        let (past, was_long) = match *self {
            Self::Disabled => return false,
            Self::Short { past } => (past, false),
            Self::Long { past } => (past, true),
        };
        if len > past {
            *self = Self::Long { past };
            !was_long
        } else {
            *self = Self::Short { past };
            false
        }
    }

    /// The state changed other than by passes: the next longer pass catches up.
    pub(crate) fn forget(&mut self) {
        if let Self::Long { past } = *self {
            *self = Self::Short { past };
        }
    }
}

/// How many of a prompt's chunk boundaries a cache can be gone on from ([`Kept`]). Two: a
/// conversation's next prompt often parts from the one before a few tokens before its end (where the
/// reply was to begin), which can be just short of the last boundary.
const KEPT: usize = 2;

/// What lets a cache go on from the middle of the sequence it holds: copies, on the card, of its
/// running state ([`FixedShapeCache::running`]) at the last [`KEPT`] boundaries of the prompt read
/// into it. Every other state tensor holds a row a position, which later tokens leave in place. A
/// boundary is a multiple of the largest chunk, so a sequence read on from one is cut into the chunks
/// the whole of it would be, and gives the same bits.
pub(crate) struct Kept {
    which: Vec<usize>,
    copies: [Vec<TtTensor>; KEPT],
    /// The position each of `copies` is of.
    at: [Option<usize>; KEPT],
    /// The position the running state itself is at, if it is known.
    now: Option<usize>,
}

impl Kept {
    /// The copies' buffers for `cache`, made before its traces are captured.
    pub(crate) fn new<B: TracedBackend, C: FixedShapeCache<B>>(
        cache: &C,
        device: &TtDevice,
    ) -> Self {
        let (which, state) = (cache.running(), cache.state());
        let copies = [(); KEPT].map(|()| {
            let of = which.iter().map(|&i| &state[i]);
            of.map(|t| float_input(&Tensor::<B, 4>::zeros(t.dims(), (device, t.dtype()))))
                .collect()
        });
        Self {
            which,
            copies,
            at: [None; KEPT],
            now: None,
        }
    }

    /// Its copies' buffers, a boundary's after another's.
    pub(crate) fn tensors(&self) -> impl Iterator<Item = &TtTensor> {
        self.copies.iter().flatten()
    }

    /// [`Kept::new`] for `cache` over the buffers `of`, as [`Kept::tensors`] gave them, taken from its
    /// front. `None` where there are too few.
    pub(crate) fn over<B: Backend, C: FixedShapeCache<B>>(
        cache: &C,
        of: &mut impl Iterator<Item = TtTensor>,
    ) -> Option<Self> {
        let which = cache.running();
        let mut copies = [(); KEPT].map(|()| Vec::new());
        for c in &mut copies {
            c.extend(of.by_ref().take(which.len()));
        }
        let whole = copies.iter().all(|c| c.len() == which.len());
        whole.then_some(Self {
            which,
            copies,
            at: [None; KEPT],
            now: None,
        })
    }

    /// The furthest position, at most `common` and a multiple of `chunk`, that the sequence can be
    /// gone on from: the caller's rows below `common` are in the cache.
    pub(crate) fn resumes(&self, common: usize, chunk: usize) -> usize {
        match self.which.is_empty() {
            true => common / chunk * chunk,
            false => self
                .at
                .iter()
                .flatten()
                .copied()
                .filter(|&at| at <= common)
                .max()
                .unwrap_or(0),
        }
    }

    /// Put `set`'s running state where it was at `start`, before tokens are fed from there on. At 0
    /// the first chunk or [`FixedShapeDecoder::fresh_state`] resets it.
    pub(crate) fn go_to(
        &mut self,
        set: &SharedStateTraces<Key>,
        start: usize,
    ) -> Result<(), GenerateError> {
        // What was kept of tokens past `start` is another sequence's from here on.
        for at in &mut self.at {
            at.take_if(|at| *at > start);
        }
        if start == 0 || self.which.is_empty() || self.now == Some(start) {
            return Ok(());
        }
        let Some(i) = self.at.iter().position(|&at| at == Some(start)) else {
            return Err(GenerateError::Refused(format!(
                "tokens from position {start} on: the state there is not kept ({:?} are)",
                self.at
            )));
        };
        self.now = None;
        set.restore_state(&self.which, &self.copies[i])?;
        self.now = Some(start);
        Ok(())
    }

    /// The boundaries kept, but for a model with no running state, which needs none.
    pub(crate) fn boundaries(&self) -> Vec<usize> {
        self.at.iter().flatten().copied().collect()
    }

    /// Copy what is kept at `position` into `to`, tensors as these.
    pub(crate) fn give(&self, position: usize, to: &[TtTensor]) -> Result<(), GenerateError> {
        SharedStateTraces::<Key>::new(to.to_vec())?.write_state(self.kept_at(position)?)?;
        Ok(())
    }

    /// What is kept at `position`.
    pub(crate) fn kept_at(&self, position: usize) -> Result<&[TtTensor], GenerateError> {
        match self.at.iter().position(|&at| at == Some(position)) {
            Some(i) => Ok(&self.copies[i]),
            None => Err(GenerateError::Refused(format!(
                "the state at position {position}, where {:?} are kept",
                self.at
            ))),
        }
    }

    /// The sequence is to be another: what to write its running state into, and [`Self::given`] then says
    /// where that is.
    pub(crate) fn give_way(&mut self) -> &[TtTensor] {
        self.forget();
        &self.copies[0]
    }

    pub(crate) fn given(&mut self, position: usize) {
        self.at[0] = Some(position);
    }

    /// The sequence is another now, `from` its running state at `position`: the one place it can be
    /// gone on from.
    pub(crate) fn take(&mut self, position: usize, from: &[TtTensor]) -> Result<(), GenerateError> {
        SharedStateTraces::<Key>::new(self.give_way().to_vec())?.write_state(from)?;
        self.given(position);
        Ok(())
    }

    /// Nothing says what the cache holds.
    pub(crate) fn forget(&mut self) {
        (self.at, self.now) = ([None; KEPT], None);
    }

    /// The running state is on its way elsewhere: [`Self::arrived`] says where, if it gets there.
    pub(crate) fn leave(&mut self) {
        self.now = None;
    }

    /// The tokens before `position` have been fed; `keep` the state there, in place of the
    /// earliest kept.
    pub(crate) fn arrived(
        &mut self,
        set: &SharedStateTraces<Key>,
        position: usize,
        keep: bool,
    ) -> Result<(), GenerateError> {
        self.now = Some(position);
        if !keep || self.which.is_empty() || self.at.contains(&Some(position)) {
            return Ok(());
        }
        let i = (0..KEPT).min_by_key(|&i| self.at[i]).expect("two places");
        self.at[i] = None;
        set.save_state(&self.which, &self.copies[i])?;
        self.at[i] = Some(position);
        Ok(())
    }
}

/// Whether the state after chunk `i` of `chunks` is one to keep ([`Kept`]): at a boundary, with
/// fewer than [`KEPT`] boundaries after it.
pub(crate) fn keeps(chunks: &[Chunk], i: usize, largest: usize) -> bool {
    let end = |c: &Chunk| c.start + c.n;
    let boundary = |c: &&Chunk| end(c) % largest == 0;
    boundary(&&chunks[i]) && chunks[i + 1..].iter().filter(boundary).count() < KEPT
}

/// The sequence of `history`'s tokens before `start`, then `tokens`; refused where `history` is
/// shorter, or `start` is not a multiple of the largest chunk.
pub(crate) fn sequence(
    history: &[i32],
    tokens: &[i32],
    start: usize,
    shapes: &Shapes,
) -> Result<Vec<i32>, GenerateError> {
    let largest = shapes.largest_chunk();
    if start > history.len() || start % largest != 0 {
        return Err(GenerateError::Refused(format!(
            "a prompt gone on with from position {start}, after {} tokens in chunks of {largest}",
            history.len()
        )));
    }
    let whole = [&history[..start], tokens].concat();
    check_request(&whole, 1, shapes.max_len)?;
    if tokens.is_empty() {
        return Err(GenerateError::Refused("no tokens to read".into()));
    }
    Ok(whole)
}

/// `cache`, a new one, over the state a snapshot gave back instead of its own, that state, and the kept
/// boundaries' copies: taken from the front of `tensors`, the state then [`Kept::tensors`]. `None` where they
/// are not such a cache's.
pub(crate) fn cache_over<B: TracedBackend, C: FixedShapeCache<B>>(
    mut cache: C,
    tensors: &mut impl Iterator<Item = TtTensor>,
) -> Option<(C, Vec<TtTensor>, Kept)> {
    let shape = |t: &Tensor<B, 4>| (t.dims().to_vec(), t.dtype());
    let made: Vec<_> = cache.state().iter().map(shape).collect();
    let state: Vec<TtTensor> = tensors.by_ref().take(made.len()).collect();
    let alike = |(t, made): (&TtTensor, &(Vec<usize>, DType))| {
        t.shape().to_vec() == made.0 && t.dtype() == made.1
    };
    if state.len() != made.len() || !state.iter().zip(&made).all(alike) {
        return None;
    }
    let of = |t: &TtTensor| Tensor::new(TensorPrimitive::Float(B::from_native(t.clone())));
    cache.set_state(state.iter().map(of).collect());
    let kept = Kept::over(&cache, tensors)?;
    Some((cache, state, kept))
}
