//! A unit's stream as the bytes its mover streams from GDDR, in chunks.

use tt_isa::dm;
use tt_isa::dm::op;

use super::sections::SectionAt;

use super::capture::UnitCapture;

/// Lay a unit's entries out for streaming: a `WAIT` wherever a record would
/// otherwise cross a chunk of [`dm::TRACE_CHUNK_ENTRIES`], since the mover
/// runs a chunk at a time (`dm::op::CALL`).
pub(crate) fn chunked(entries: &[[u32; 8]]) -> Vec<[u32; 8]> {
    let chunk = dm::TRACE_CHUNK_ENTRIES as usize;
    let wait = [op::WAIT, 0, 0, 0, 0, 0, 0, 0];
    let mut out = Vec::with_capacity(entries.len() + entries.len() / chunk + 1);
    let mut i = 0;
    while i < entries.len() {
        let n = dm::entry_span(entries[i]);
        if out.len() % chunk + n > chunk {
            while out.len() % chunk != 0 {
                out.push(wait);
            }
        }
        out.extend_from_slice(&entries[i..i + n]);
        i += n;
    }
    out
}

/// How many entries [`chunked`] lays `entries` out in, without laying them out.
pub(crate) fn chunked_len(entries: &[[u32; 8]]) -> usize {
    let chunk = dm::TRACE_CHUNK_ENTRIES as usize;
    let mut laid = 0;
    let mut i = 0;
    while i < entries.len() {
        let n = dm::entry_span(entries[i]);
        if laid % chunk + n > chunk {
            laid = laid.next_multiple_of(chunk);
        }
        laid += n;
        i += n;
    }
    laid
}

/// Entries as their little-endian bytes into `out`, from its start (whole slices at once, not
/// a word at a time).
pub(super) fn put_entries(out: &mut [u8], entries: &[[u32; 8]]) {
    let words = entries.as_flattened();
    let bytes = 4 * words.len();
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `u32` has no padding or uninitialized bytes and `u8` has alignment 1;
        // on little-endian targets its in-memory bytes are its little-endian representation.
        let src = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), bytes) };
        out[..bytes].copy_from_slice(src);
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (to, w) in out[..bytes].chunks_exact_mut(4).zip(words) {
            to.copy_from_slice(&w.to_le_bytes());
        }
    }
}

/// A unit's stored region, the bytes `Session::store_stream` writes to GDDR: its stream laid out
/// as [`chunked`] lays it, each `PAIR_CALL` given its two sections' channels and addresses (section
/// `k` at `sections[k]`, whose offset in the region `place` maps to a channel and an address: one
/// region's base, or the piece holding it), then each new section at its offset, and zeros
/// everywhere else. `out` is the whole region. The same bytes as laying the stream out, filling the
/// calls in and copying a word at a time into a zeroed buffer, without a copy of the stream or a
/// second layout (the host's encoding was 24.8 s of a two-card Qwen4 build).
pub(crate) fn encode_region(
    uc: &UnitCapture,
    place: &dyn Fn(u64) -> (u32, u64),
    sections: &[SectionAt],
    out: &mut [u8],
) {
    let place = |k: usize| sections[k].placed(place);
    const E: usize = dm::ENTRY_BYTES as usize;
    let chunk = dm::TRACE_CHUNK_ENTRIES as usize;
    let wait = [op::WAIT, 0, 0, 0, 0, 0, 0, 0];
    let stream = &uc.stream;
    // The calls in stream order (moving a block, `Capture::move_block`, may reorder them).
    let mut calls: Vec<(usize, usize)> = uc
        .pair_calls
        .iter()
        .enumerate()
        .map(|(k, &at)| (at, k))
        .collect();
    if !calls.is_sorted() {
        calls.sort_unstable();
    }
    let mut calls = calls.into_iter().peekable();
    // Single pass: `stream[run..i]` is laid from entry `run_at` on, unbroken by padding, and
    // any `PAIR_CALL` inside `[i, i + n)` is patched right after its run is copied into `out`.
    let (mut i, mut laid, mut run, mut run_at) = (0, 0, 0, 0);
    while i < stream.len() {
        let n = dm::entry_span(stream[i]);
        if laid % chunk + n > chunk {
            put_entries(&mut out[run_at * E..], &stream[run..i]);
            while laid % chunk != 0 {
                put_entries(&mut out[laid * E..], &[wait]);
                laid += 1;
            }
            (run, run_at) = (i, laid);
        }
        if calls.peek().is_some_and(|&(at, _)| at < i + n) {
            let end_i = (i + n).min(stream.len());
            put_entries(&mut out[run_at * E..], &stream[run..end_i]);
            while let Some(&(at, k)) = calls.peek().filter(|&&(at, _)| at < i + n) {
                let e = (laid + at - i) * E;
                let (read_ch, read_at) = place(2 * k);
                let (write_ch, write_at) = place(2 * k + 1);
                let fill = [
                    (1, read_ch),
                    (2, read_at as u32),
                    (4, write_ch),
                    (5, write_at as u32),
                ];
                for (w, v) in fill {
                    let word = e + 4 * w;
                    out[word..word + 4].copy_from_slice(&v.to_le_bytes());
                }
                calls.next();
            }
            (run, run_at) = (end_i, laid + (end_i - i));
        }
        laid += n;
        i += n;
    }
    put_entries(&mut out[run_at * E..], &stream[run..]);
    let mut end = laid * E;
    for (section, at) in uc.pending_sections.iter().zip(sections) {
        let &SectionAt::New(at) = at else { continue };
        let at = at as usize;
        out[end..at].fill(0);
        put_entries(&mut out[at..], section);
        end = at + section.len() * E;
    }
    out[end..].fill(0);
}
