//! The window of a trace's ops one replay stamps: as many as fit a unit's stamp buffer.

use tt_device::trace::TraceEvent;
use tt_isa::dm::op;

use super::attribute::mover;
use super::reads::PREFETCH_MARKS;
use crate::profile::Event;

/// Events a unit's stamp buffer holds (`tt_isa::mailbox::TRACE_BUFFER_BYTES`), less room for the
/// catch-up list before a replay and the replay's own list.
pub(super) const WINDOW_EVENTS: u32 = (tt_isa::mailbox::TRACE_BUFFER_BYTES / 16) as u32 - 96;

/// What a bare op stamps at most on a unit: its barrier's entry, B's deferred wait for it and the
/// barrier's read marks (`tt_isa::dm::TRACE_WINDOW_LEAD_BARE`).
pub(super) const BARE_STAMPS: u32 = 4 + 2 * PREFETCH_MARKS;

/// Whether an op's `stamps` on a unit outrun a window by themselves, its lead stamped bare: the
/// replay times it whole, by its barriers ([`window_at`]).
pub(crate) fn outruns_a_window(stamps: u32) -> bool {
    BARE_STAMPS + stamps > window_events()
}

/// A gate's window size, events, in place of the buffer's ([`probe_window_events`]); 0 for none.
static PROBE_WINDOW_EVENTS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// A gate's: the replays send no window flags, as firmware that ignored them would stamp
/// ([`probe_window_unflagged`]).
pub(super) static PROBE_WINDOW_UNFLAGGED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Dev-facing: size windows for `events` stamps (at most the buffer's), 0 for the buffer's own, so
/// that a short trace's ops are too big for one. Read when a trace is stored and at each replay.
#[doc(hidden)]
pub fn probe_window_events(events: u32) {
    PROBE_WINDOW_EVENTS.store(events, std::sync::atomic::Ordering::Relaxed);
}

/// Dev-facing: send windows without their flags (`tt_isa::dm::TRACE_WINDOW_BARE`, `_LEAD_BARE`),
/// planned as with them: the negative control of [`TraceSamples::bare_strays`].
#[doc(hidden)]
pub fn probe_window_unflagged(on: bool) {
    PROBE_WINDOW_UNFLAGGED.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The events a window holds.
pub(super) fn window_events() -> u32 {
    match PROBE_WINDOW_EVENTS.load(std::sync::atomic::Ordering::Relaxed) {
        0 => WINDOW_EVENTS,
        n => n.min(WINDOW_EVENTS),
    }
}

/// Entries unit 0 stamped in one replay (its last outermost list) where its window's flags leave
/// barriers alone: in every op (`all`), or in the window's first op, up to its barrier's end.
pub(super) fn bare_strays(events: &[TraceEvent], all: bool) -> u32 {
    let stamps: Vec<(Event, u64)> = events.iter().filter_map(mover).collect();
    let start = stamps
        .iter()
        .rposition(|(e, _)| matches!(e, Event::List { begin: true, .. }))
        .unwrap_or(0);
    let mut strays = 0;
    for &(event, _) in &stamps[start..] {
        if let Event::Entry { begin, op, arg } = event {
            if op == op::BARRIER {
                if !begin && !all {
                    break;
                }
            } else if begin && op | arg << 8 != tt_isa::dm::SPLIT_WAIT {
                strays += 1;
            }
        }
    }
    strays
}

/// A replay's window over a trace's ops ([`window_at`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Window {
    /// The op after the last it times.
    pub(super) end: usize,
    /// The op before the first stamps its barrier alone (`tt_isa::dm::TRACE_WINDOW_LEAD_BARE`).
    pub(super) lead_bare: bool,
    /// Every op stamps its barriers alone (`tt_isa::dm::TRACE_WINDOW_BARE`): the first, too big
    /// for any window, is timed whole.
    pub(super) bare: bool,
}

/// The most ops a window times: B writes a row at each of their barriers and at the one before
/// them (`tt_isa::dm::b_totals`), and more rows than its table holds are lost.
const WINDOW_OPS: usize = tt_isa::dm::b_totals::ROWS as usize - 1;

/// The window that starts timing at op `first` of a trace whose ops stamp `stamps` events on their
/// busiest units: the most ops whose stamps, with the op before the first, fit the buffer, and
/// whose rows fit B's table ([`WINDOW_OPS`]). The op
/// before is stamped bare where it and the first would not fit together, and an op that does not
/// fit even so is timed whole in a window of its own.
pub(super) fn window_at(stamps: &[u32], first: usize) -> Window {
    let room = window_events();
    let lead = if first == 0 { 4 } else { stamps[first - 1] };
    let lead_bare = first > 0 && lead + stamps[first] > room;
    let mut events = if lead_bare { BARE_STAMPS } else { lead };
    if events + stamps[first] > room {
        return Window {
            end: first + 1,
            lead_bare: false,
            bare: true,
        };
    }
    let mut end = first;
    while end < stamps.len() && end - first < WINDOW_OPS && events + stamps[end] <= room {
        events += stamps[end];
        end += 1;
    }
    Window {
        end: end.max(first + 1).min(stamps.len()),
        lead_bare,
        bare: false,
    }
}

/// The replays that stamp every op of such a trace once from op `from` on: its windows.
pub(super) fn windows(stamps: &[u32], from: usize) -> usize {
    let (mut first, mut n) = (from, 0);
    while first < stamps.len() {
        first = window_at(stamps, first).end;
        n += 1;
    }
    n
}
