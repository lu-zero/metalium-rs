//! Counts of the program bytes each tile of a capture, and each of its ops, asks its cache for.

use tt_isa::noc::{Noc0, NocCoord};

use crate::trace;

/// The program meter: a capture's program bytes on each unit, by the op that first placed or met
/// each program there in the capture (`Session::op_label`), each program counted once a unit.
/// Reset when a capture begins; a refusal for room names the unit's largest ([`program_meter`]).
/// What fills a unit's cache in one trace: the first unit runs a part of every op, so it holds
/// every distinct program the trace has (`docs/guide/traced-execution.md`).
#[derive(Default)]
pub(super) struct ProgramMeter {
    seen: std::collections::HashSet<(u8, u8, u64)>,
    bytes: std::collections::HashMap<(u8, u8, &'static str), u64>,
}

static PROGRAM_METER: std::sync::Mutex<Option<ProgramMeter>> = std::sync::Mutex::new(None);

/// The program meters of the capture in progress, taken for a capture paused
/// ([`Session::paused`]): what it runs begins captures of its own, which reset them.
///
/// [`Session::paused`]: super::Session::paused
pub(super) fn program_meters_take() -> (Option<ProgramMeter>, Option<OpPrograms>) {
    (
        PROGRAM_METER.lock().unwrap().take(),
        OP_PROGRAMS.lock().unwrap().take(),
    )
}

/// Put back what [`program_meters_take`] took.
pub(super) fn program_meters_put((meter, ops): (Option<ProgramMeter>, Option<OpPrograms>)) {
    *PROGRAM_METER.lock().unwrap() = meter;
    *OP_PROGRAMS.lock().unwrap() = ops;
}

/// Start the program meter afresh (a capture begins).
pub(super) fn program_meter_reset() {
    *PROGRAM_METER.lock().unwrap() = Some(ProgramMeter::default());
    *OP_PROGRAMS.lock().unwrap() = Some(OpPrograms::default());
}

/// The programs each captured op adds to the capture ([`trace::OpCost`]): every program placed
/// (a segment's, a setup's, a held one), counted the first time the capture meets it on a unit
/// and charged to the op being queued. Apart from the program meter, which counts segments' only
/// and by label.
#[derive(Default)]
pub(super) struct OpPrograms {
    seen: std::collections::HashSet<(u8, u8, u64)>,
    /// Since the last op was recorded: per unit, programs and bytes.
    pending: std::collections::HashMap<(u8, u8), (u32, u64)>,
    /// And their hashes, each once.
    hashes: std::collections::BTreeSet<u64>,
}

static OP_PROGRAMS: std::sync::Mutex<Option<OpPrograms>> = std::sync::Mutex::new(None);

/// Charge the program `h` of `bytes` on `tile` to the op being queued, if the capture has not met
/// it there.
pub(super) fn op_programs_charge(tile: NocCoord<Noc0>, h: u64, bytes: u64) {
    if let Some(m) = OP_PROGRAMS.lock().unwrap().as_mut() {
        if m.seen.insert((tile.x(), tile.y(), h)) {
            let e = m.pending.entry((tile.x(), tile.y())).or_default();
            e.0 += 1;
            e.1 += bytes;
            m.hashes.insert(h);
        }
    }
}

/// What [`op_programs_charge`] charged since the last call: an op's cost, and the programs' hashes.
pub(super) fn op_programs_take() -> (trace::OpCost, Vec<u64>) {
    let mut cost = trace::OpCost::default();
    let mut hashes = Vec::new();
    if let Some(m) = OP_PROGRAMS.lock().unwrap().as_mut() {
        for (_, (n, b)) in m.pending.drain() {
            cost.programs += n;
            cost.programs_busiest = cost.programs_busiest.max(n);
            cost.program_bytes += b;
            cost.program_bytes_busiest = cost.program_bytes_busiest.max(b);
        }
        hashes.extend(std::mem::take(&mut m.hashes));
    }
    (cost, hashes)
}

/// Charge `bytes` of the program `h` on `tile` to `label`, the first time the capture meets it there.
pub(super) fn program_meter_charge(tile: NocCoord<Noc0>, h: u64, bytes: u64, label: &'static str) {
    if let Some(m) = PROGRAM_METER.lock().unwrap().as_mut() {
        if m.seen.insert((tile.x(), tile.y(), h)) {
            *m.bytes.entry((tile.x(), tile.y(), label)).or_default() += bytes;
        }
    }
}

/// The program meter's busiest unit since the last capture began: its tile and its programs'
/// bytes (`docs/guide/traced-execution.md`: unit 0 holds them all when every op is dealt from it).
pub fn program_meter_busiest() -> Option<(NocCoord<Noc0>, u64)> {
    let guard = PROGRAM_METER.lock().unwrap();
    let m = guard.as_ref()?;
    let mut per: std::collections::HashMap<(u8, u8), u64> = std::collections::HashMap::new();
    for ((x, y, _), b) in &m.bytes {
        *per.entry((*x, *y)).or_default() += b;
    }
    let ((x, y), b) = per.into_iter().max_by_key(|(_, b)| *b)?;
    Some((NocCoord::new(x, y)?, b))
}

/// The program meter's ten largest ops on `tile`, bytes and op, largest first, and the unit's
/// total: what the capture's programs there are.
pub fn program_meter(tile: NocCoord<Noc0>) -> (Vec<(u64, &'static str)>, u64) {
    let guard = PROGRAM_METER.lock().unwrap();
    let Some(m) = guard.as_ref() else {
        return (Vec::new(), 0);
    };
    let mut ops: Vec<(u64, &'static str)> = m
        .bytes
        .iter()
        .filter(|((x, y, _), _)| (*x, *y) == (tile.x(), tile.y()))
        .map(|((_, _, label), &b)| (b, *label))
        .collect();
    ops.sort_unstable_by(|a, b| b.cmp(a));
    let total = ops.iter().map(|(b, _)| b).sum();
    ops.truncate(10);
    (ops, total)
}
