//! The profile mode's tests: the stamps they build replays from, shared by the modules below.

use super::*;

use tt_device::trace::TraceEvent;
use tt_isa::dm::op;
use tt_isa::mailbox::trace as ev;

mod attribute;
mod barriers;
mod bytes;
mod op_tables;
mod options;
mod pipes;
mod profiler;
mod reads;

pub(super) fn e(event: u32, detail: u32, cycles: u64) -> TraceEvent {
    TraceEvent {
        token: ev::token_with(ev::MOVER, event, detail),
        cycles,
    }
}

pub(super) fn entry(op: u32, t0: u64, t1: u64) -> [TraceEvent; 2] {
    [e(ev::ENTRY_BEGIN, op, t0), e(ev::ENTRY_END, op, t1)]
}

/// Three ops of a replay, each a launch, a kernels' wait and a barrier, after a catch-up list.
fn replay() -> Vec<TraceEvent> {
    let mut v = vec![e(ev::LIST_BEGIN, 1, 0)];
    v.extend(entry(op::BARRIER, 1, 3));
    v.push(e(ev::LIST_END, 1, 4));
    v.push(e(ev::LIST_BEGIN, 1, 100));
    let mut t = 100;
    for _ in 0..3 {
        v.extend(entry(op::LAUNCH, t + 2, t + 4));
        v.extend(entry(op::KERNEL_WAIT, t + 10, t + 40));
        v.extend(entry(op::BARRIER, t + 41, t + 50));
        t += 50;
    }
    v.push(e(ev::LIST_END, 1, t + 1));
    v
}

/// A unit that runs ops 0 and 3 of five: its arrivals at 0 and 3, a wait standing for 1 and 2
/// before 3, and one standing for 4 at the trace's end.
fn sat_out() -> Vec<UnitBarrier> {
    let arrive = |k| UnitBarrier {
        arrival_of: Some(k),
        counts: 1,
    };
    let wait = |n| UnitBarrier {
        arrival_of: None,
        counts: n,
    };
    vec![arrive(0), wait(2), arrive(3), wait(1)]
}
