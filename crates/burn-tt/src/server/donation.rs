//! Buffers whose contents change after they are made: a capture's state, written in place.

use std::collections::HashMap;
use std::sync::Mutex;

use crate::error::TtError;
use crate::server::attachments::locked;
use crate::server::queue::run;
#[cfg(doc)]
use crate::server::Engine;
use crate::server::{BlockArg, BufferId};
use crate::TtDevice;
use tt_kernels::index::Repeats;

/// Buffers whose contents something other than the op that made them has
/// written ([`copy_into`], a trace's replays of its inputs): a value derived
/// from one and cached ([`derived`](crate::tensor::TtTensor::derived)) could
/// be stale, so none is kept for them.
static WRITTEN: Mutex<Option<std::collections::HashSet<BufferId>>> = Mutex::new(None);

/// Record that `id`'s contents change after it is made.
pub(crate) fn written_in_place(id: BufferId) {
    locked(&WRITTEN)
        .get_or_insert_with(Default::default)
        .insert(id);
}

/// Has `id` been written after it was made ([`written_in_place`])?
pub(crate) fn is_written_in_place(id: BufferId) -> bool {
    locked(&WRITTEN).as_ref().is_some_and(|w| w.contains(&id))
}

/// Buffers an open capture owns as its state and may write in place
/// (`trace::Donation`), each with its [`write_generation`] when donated. Empty outside a
/// capture with state, so [`donated_since`] is then one atomic load.
static DONATED: Mutex<Option<HashMap<BufferId, u64>>> = Mutex::new(None);

static DONATED_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// How many times a capture has written each buffer in place ([`scatter_rows_into`]).
static GENERATIONS: Mutex<Option<HashMap<BufferId, u64>>> = Mutex::new(None);

/// Give `id` to the open capture as state it may write in place. Anything derived from it
/// and kept is dropped ([`written_in_place`]): the capture changes its contents.
pub(crate) fn donate(id: BufferId) {
    written_in_place(id);
    let generation = write_generation(id);
    let mut d = locked(&DONATED);
    if d.get_or_insert_with(Default::default)
        .insert(id, generation)
        .is_none()
    {
        DONATED_COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// End `id`'s donation ([`donate`]).
pub(crate) fn undonate(id: BufferId) {
    let mut d = locked(&DONATED);
    if d.as_mut().is_some_and(|d| d.remove(&id).is_some()) {
        DONATED_COUNT.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// `id`'s generation when the open capture was given it, if it was ([`donate`]).
pub(crate) fn donated_since(id: BufferId) -> Option<u64> {
    if DONATED_COUNT.load(std::sync::atomic::Ordering::SeqCst) == 0 {
        return None;
    }
    locked(&DONATED).as_ref().and_then(|d| d.get(&id).copied())
}

/// How many times a capture has written `id` in place.
pub(crate) fn write_generation(id: BufferId) -> u64 {
    locked(&GENERATIONS)
        .as_ref()
        .and_then(|g| g.get(&id).copied())
        .unwrap_or(0)
}

/// `table` with `values`' row `i` written at its row `indices[i]` (an `[n, 1]` I32 column), in
/// place (`Session::scatter_rows_into`), by the owner of a traced set's state outside any capture
/// (`trace::SharedStateTraces::write_state_block`, a block of rows that is not whole tile rows).
/// The state's handles stay valid, as after [`copy_into`]: no write generation is bumped, and
/// what the host kept from `table` is dropped ([`written_in_place`]).
pub(crate) fn write_state_rows(
    device: TtDevice,
    table: BufferId,
    indices: BufferId,
    values: BlockArg,
) -> Result<(), TtError> {
    written_in_place(table);
    run(device, move |engine, ids| {
        ids.healthy()?;
        let values = BlockArg {
            id: ids.get(values.id)?,
            ..values
        };
        let (table, indices) = (ids.get(table)?, ids.get(indices)?);
        engine.scatter_rows_into(table, indices, values, true, Repeats::LastWins)
    })
}

pub(crate) fn scatter_rows_into(
    device: TtDevice,
    table: BufferId,
    indices: BufferId,
    values: BlockArg,
    column: bool,
    repeats: Repeats,
) -> Result<u64, TtError> {
    // `None` for the column flag: the values' rows are one row's segments.
    write_rows_in_place(device, table, indices, values, Some((column, repeats)))
}

/// [`Engine::scatter_row_segments_into`] into `table`, a state of the open capture, in place, as
/// [`scatter_rows_into`] writes one: the write's generation of `table`.
pub(crate) fn scatter_row_segments_into(
    device: TtDevice,
    table: BufferId,
    indices: BufferId,
    values: BlockArg,
) -> Result<u64, TtError> {
    write_rows_in_place(device, table, indices, values, None)
}

fn write_rows_in_place(
    device: TtDevice,
    table: BufferId,
    indices: BufferId,
    values: BlockArg,
    column: Option<(bool, Repeats)>,
) -> Result<u64, TtError> {
    if donated_since(table).is_none() {
        return Err(TtError::Device(format!(
            "buffer {table} is not state of the open capture: it is not written in place"
        )));
    }
    run(device, move |engine, ids| {
        // An op that failed inside this capture has the capture refused at its end, keeping
        // nothing; a refusal for scattered programs is taken again
        // (`TracedInference::capture_pass_packed`). The write is skipped: failing here failed
        // the step's own op, a panic past that refusal (Inkling's toy, run `1795988740`). So is
        // any failure already recorded (a mesh exchange refused before either card's capture
        // failed: 128-row chunks, run `1797427479`), which every later wait reports, the
        // capture's end among them; failing here panicked burn-fusion's stream.
        if engine.capture_failed() || ids.healthy().is_err() {
            return Ok(());
        }
        let values = BlockArg {
            id: ids.get(values.id)?,
            ..values
        };
        let (table, indices) = (ids.get(table)?, ids.get(indices)?);
        match column {
            Some((column, repeats)) => {
                engine.scatter_rows_into(table, indices, values, column, repeats)
            }
            None => engine.scatter_row_segments_into(table, indices, values),
        }
    })?;
    Ok(next_generation(table))
}

/// [`Engine::write_blocks`] into `[cache, positions, values]`'s cache, a state of the open capture,
/// in place, as [`scatter_rows_into`] writes one: the write's generation of the cache.
pub(crate) fn write_blocks_into(
    device: TtDevice,
    buffers: [BufferId; 3],
    heads: Vec<[usize; 2]>,
    d: usize,
) -> Result<u64, TtError> {
    let cache = buffers[0];
    if donated_since(cache).is_none() {
        return Err(TtError::Device(format!(
            "buffer {cache} is not state of the open capture: it is not written in place"
        )));
    }
    run(device, move |engine, ids| {
        // As `write_rows_in_place`: a failed capture is refused at its end, the write skipped.
        if engine.capture_failed() || ids.healthy().is_err() {
            return Ok(());
        }
        let mut b = buffers;
        for x in &mut b {
            *x = ids.get(*x)?;
        }
        engine.write_blocks(b, &heads, d, true).map(|_| ())
    })?;
    Ok(next_generation(cache))
}

/// `table`'s write generation after one more write in place.
pub(super) fn next_generation(table: BufferId) -> u64 {
    let mut g = locked(&GENERATIONS);
    let n = g
        .get_or_insert_with(Default::default)
        .entry(table)
        .or_insert(0);
    *n += 1;
    *n
}

/// [`Engine::write_row_runs`] into `table`, a state of the open capture ([`donate`]), in place:
/// a short convolution's state advanced by the step, its window's rows over its own. Returns
/// the write's generation of `table`, as [`scatter_rows_into`] does. An engine's refusal (a
/// state placed in parts on two cards) is returned before anything runs.
pub(crate) fn write_row_runs_into(
    device: TtDevice,
    table: BufferId,
    src: BufferId,
    runs: Vec<(usize, usize, usize)>,
) -> Result<u64, TtError> {
    if donated_since(table).is_none() {
        return Err(TtError::Device(format!(
            "buffer {table} is not state of the open capture: it is not written in place"
        )));
    }
    run(device, move |engine, ids| {
        // As `write_rows_in_place`: a failed capture is refused at its end, the write skipped.
        if engine.capture_failed() || ids.healthy().is_err() {
            return Ok(());
        }
        engine.write_row_runs(ids.get(table)?, ids.get(src)?, &runs)
    })?;
    Ok(next_generation(table))
}

pub fn copy_into(device: TtDevice, src: BufferId, dst: BufferId) -> Result<(), TtError> {
    written_in_place(dst);
    run(device, move |engine, ids| {
        ids.healthy()?;
        engine.copy_into(ids.get(src)?, ids.get(dst)?)
    })
}

/// [`copy_into`] of each `(source, destination)` in one op ([`Engine::copy_all_into`]).
pub(crate) fn copy_all_into(
    device: TtDevice,
    pairs: Vec<(BufferId, BufferId)>,
) -> Result<(), TtError> {
    for &(_, dst) in &pairs {
        written_in_place(dst);
    }
    run(device, move |engine, ids| {
        ids.healthy()?;
        let pairs = pairs.iter().map(|&(s, d)| Ok((ids.get(s)?, ids.get(d)?)));
        engine.copy_all_into(&pairs.collect::<Result<Vec<_>, TtError>>()?)
    })
}
