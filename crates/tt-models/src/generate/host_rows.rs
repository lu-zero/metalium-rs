//! Rows a decoder computes on the host for each pass, made ahead of the chunk that takes them.

use std::time::Duration;

use burn::tensor::backend::Backend;
use burn::tensor::{Tensor, TensorData};
use burn_tt::InputPayload;

use super::decoder::FixedShapeDecoder;
use super::shapes::{padded, Chunk};
use super::trace_io::chunk_inputs;
use super::GenerateError;

/// The host's rows of `tokens` after `history` for `model`, `c` rows (those past the tokens
/// zero), or nothing for a decoder that takes none.
pub(crate) fn host_rows<B: Backend, M: FixedShapeDecoder<B> + ?Sized>(
    model: &M,
    history: &[i32],
    tokens: &[i32],
    c: usize,
) -> Option<Vec<f32>> {
    let width = model.host_rows();
    (width > 0).then(|| {
        let mut rows = model.host_input(history, tokens);
        assert_eq!(rows.len(), tokens.len() * width, "a row of {width} a token");
        rows.resize(c * width, 0.0);
        rows
    })
}

/// A chunk's inputs: its tokens, first position and last row, and the host's `rows` of its tokens
/// where the model takes them.
pub(super) fn chunk_payloads(
    prompt: &[i32],
    chunk: Chunk,
    rows: Option<Vec<f32>>,
) -> Vec<InputPayload> {
    let tokens = padded(prompt, chunk)
        .into_iter()
        .map(|t| t as u32)
        .collect();
    let mut inputs = chunk_inputs(tokens, chunk);
    inputs.extend(rows.map(InputPayload::F32));
    inputs
}

/// `each(chunk, its host rows)` for a prompt's `chunks` in order, a chunk's rows ([`host_rows`])
/// made while the chunk before it runs: made between two chunks, the cards wait for them (Qwen4's
/// 256 rows, 7.5 ms with a warm page cache, `qwen4_host`, 2026-12-20). What `each` still waits for is
/// the profile mode's `host inputs` column.
pub(super) fn with_rows_ahead<B: Backend, M: FixedShapeDecoder<B> + ?Sized>(
    model: &M,
    prompt: &[i32],
    chunks: &[Chunk],
    mut each: impl FnMut(Chunk, Option<Vec<f32>>) -> Result<(), GenerateError>,
) -> Result<(), GenerateError> {
    if model.host_rows() == 0 {
        note_rows_waited(true, Duration::ZERO);
        return chunks.iter().try_for_each(|&chunk| each(chunk, None));
    }
    let rows = |chunk: Chunk| {
        let fed = &prompt[chunk.start..chunk.start + chunk.n];
        host_rows(model, &prompt[..chunk.start], fed, chunk.c)
    };
    std::thread::scope(|scope| {
        let make = |i: usize| {
            let chunk = *chunks.get(i)?;
            Some(scope.spawn(move || rows(chunk)))
        };
        let mut ahead = make(0);
        for (i, &chunk) in chunks.iter().enumerate() {
            let t0 = std::time::Instant::now();
            let made = ahead.take().expect("every chunk's rows are begun");
            let made = made.join().unwrap_or_else(|e| std::panic::resume_unwind(e));
            let waited = t0.elapsed();
            burn_tt::profile::host_inputs_took(waited);
            note_rows_waited(i == 0, waited);
            ahead = make(i + 1);
            each(chunk, made)?;
        }
        Ok(())
    })
}

/// What the last prompt's chunks waited for their host rows in [`with_rows_ahead`], in ns: the
/// first chunk's wait, and every chunk's together.
static ROWS_WAITED_NS: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

fn note_rows_waited(first: bool, waited: Duration) {
    use std::sync::atomic::Ordering::Relaxed;
    let ns = u64::try_from(waited.as_nanos()).unwrap_or(u64::MAX);
    if first {
        ROWS_WAITED_NS[0].store(ns, Relaxed);
        ROWS_WAITED_NS[1].store(0, Relaxed);
    }
    ROWS_WAITED_NS[1].fetch_add(ns, Relaxed);
}

/// What the last prompt fed in chunks waited for its host rows (Qwen4's n-gram rows): its first
/// chunk's wait, which nothing before it hides, and its chunks' together. A cold page cache shows
/// here. Zero for a model without host rows.
pub fn rows_waited() -> (Duration, Duration) {
    use std::sync::atomic::Ordering::Relaxed;
    let [first, all] = &ROWS_WAITED_NS;
    (
        Duration::from_nanos(first.load(Relaxed)),
        Duration::from_nanos(all.load(Relaxed)),
    )
}

/// [`host_rows`] as a tensor `[1, c, width]` on `device`.
pub(crate) fn host_tensor<B: Backend, M: FixedShapeDecoder<B> + ?Sized>(
    model: &M,
    history: &[i32],
    tokens: &[i32],
    c: usize,
    device: &B::Device,
) -> Option<Tensor<B, 3>> {
    host_rows(model, history, tokens, c)
        .map(|rows| Tensor::from_data(TensorData::new(rows, [1, c, model.host_rows()]), device))
}
