//! [`op::LOOP`]: a block of entries run several times over, its header, its deltas and its expansion.

use super::*;

/// Most delta entries a [`op::LOOP`] header may carry (4 `(pos, step)` pairs per entry).
pub const LOOP_DELTA_ENTRIES_MAX: u32 = 8;
/// `(packed_pos, step_i32)` pairs stored in one [`op::LOOP`] delta entry (8 words).
pub const LOOP_DELTAS_PER_ENTRY: usize = 4;

/// Pack `(entry_idx, word_idx)` for a [`op::LOOP`] delta slot (`word_idx` must be in `1..=7`).
pub const fn loop_delta_pos(entry_idx: u32, word_idx: u32) -> u32 {
    (entry_idx << 3) | (word_idx & 7)
}

/// Unpack a [`op::LOOP`] delta position into `(entry_idx, word_idx)`.
pub const fn loop_delta_unpack(pos: u32) -> (usize, usize) {
    ((pos >> 3) as usize, (pos & 7) as usize)
}

/// Build an [`op::LOOP`] header word array.
pub const fn loop_header(count: u32, body_len: u32, delta_entries: u32, gen_step: u32) -> [u32; 8] {
    [op::LOOP, count, body_len, delta_entries, gen_step, 0, 0, 0]
}

/// Total entries consumed by an [`op::LOOP`] block (`1 + delta_entries + body_len`), or `None`
/// if its header is malformed or exceeds [`TRACE_CHUNK_ENTRIES`].
pub const fn loop_span(header: [u32; 8]) -> Option<usize> {
    if header[0] != op::LOOP {
        return None;
    }
    let body_len = header[2];
    let delta_entries = header[3];
    if body_len == 0 || delta_entries > LOOP_DELTA_ENTRIES_MAX {
        return None;
    }
    let total = 1u32 + delta_entries + body_len;
    if total > TRACE_CHUNK_ENTRIES {
        return None;
    }
    Some(total as usize)
}

/// Entries consumed by the entry or compound block starting at `header`: for [`op::LOOP`],
/// its header + deltas + body (when valid); otherwise `record::len(header[0]).max(1)`.
pub const fn entry_span(header: [u32; 8]) -> usize {
    if header[0] == op::LOOP {
        match loop_span(header) {
            Some(n) => n,
            None => 1,
        }
    } else {
        let n = record::len(header[0]);
        if n > 1 {
            n
        } else {
            1
        }
    }
}

/// Whether `op` is forbidden inside an [`op::LOOP`] body (control-flow nesting or global sync).
pub const fn loop_forbidden_in_body(op: u32) -> bool {
    matches!(
        op,
        op::LOOP | op::CALL | op::PAIR_CALL | op::PAIR | op::BARRIER | op::SKIP_IF
    )
}

/// Validate an [`op::LOOP`] block at the front of `entries` (header, deltas, and body alignment /
/// permitted ops). Returns `(reps, delta_entries, body_len, gen_step)`.
pub fn validate_loop(entries: &[[u32; 8]]) -> Result<(u32, usize, usize, u32), u32> {
    let header = *entries.first().ok_or(error::LENGTH)?;
    if header[0] != op::LOOP {
        return Err(error::OP);
    }
    if header[5..].iter().any(|&v| v != 0) {
        return Err(error::OP);
    }
    let reps = header[1];
    let body_len = header[2] as usize;
    let delta_entries = header[3] as usize;
    let gen_step = header[4];
    if !(2..=record::MAX_EXTENT).contains(&reps) {
        return Err(error::RANGE);
    }
    if header[3] > LOOP_DELTA_ENTRIES_MAX || body_len == 0 {
        return Err(error::LENGTH);
    }
    let total = 1 + delta_entries + body_len;
    if total > TRACE_CHUNK_ENTRIES as usize || total > entries.len() {
        return Err(error::LENGTH);
    }
    for d in &entries[1..1 + delta_entries] {
        for pair in d.chunks_exact(2) {
            let (pos, step) = (pair[0], pair[1]);
            if pos == 0 && step == 0 {
                continue;
            }
            let (entry_idx, word_idx) = loop_delta_unpack(pos);
            if word_idx == 0 || entry_idx >= body_len {
                return Err(error::RANGE);
            }
        }
    }
    let body = &entries[1 + delta_entries..total];
    let mut k = 0;
    while k < body_len {
        let head = body[k][0];
        if loop_forbidden_in_body(head) {
            return Err(error::OP);
        }
        if !Mover::B.permits(head) {
            return Err(error::DIRECTION);
        }
        let n = record::len(head).max(1);
        if k + n > body_len {
            return Err(error::LENGTH);
        }
        k += n;
    }
    Ok((reps, delta_entries, body_len, gen_step))
}

/// Expand an [`op::LOOP`] block at the front of `entries` iteration by iteration, calling
/// `emit(entry, gen_offset)` for each body entry across all `reps` iterations. Returns the total
/// entries consumed (`1 + delta_entries + body_len`).
pub fn expand_loop(
    entries: &[[u32; 8]],
    mut emit: impl FnMut([u32; 8], u32) -> Result<(), u32>,
) -> Result<usize, u32> {
    let (reps, delta_entries, body_len, gen_step) = validate_loop(entries)?;
    let total = 1 + delta_entries + body_len;
    let mut body = [[0u32; 8]; TRACE_CHUNK_ENTRIES as usize];
    body[..body_len].copy_from_slice(&entries[1 + delta_entries..total]);
    let deltas = &entries[1..1 + delta_entries];
    for iter in 0..reps {
        if iter > 0 {
            for d in deltas {
                for pair in d.chunks_exact(2) {
                    let (pos, step) = (pair[0], pair[1]);
                    if pos == 0 && step == 0 {
                        continue;
                    }
                    let (entry_idx, word_idx) = loop_delta_unpack(pos);
                    body[entry_idx][word_idx] = body[entry_idx][word_idx].wrapping_add(step);
                }
            }
        }
        let gen_off = iter.wrapping_mul(gen_step);
        for e in &body[..body_len] {
            emit(*e, gen_off)?;
        }
    }
    Ok(total)
}
