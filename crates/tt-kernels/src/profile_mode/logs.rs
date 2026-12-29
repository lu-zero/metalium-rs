//! The logs the cores keep in L1, spliced into core B's stamps by time.

use tt_device::trace::TraceEvent;
use tt_isa::mailbox::trace as ev;

use super::windows::WINDOW_EVENTS;
use crate::profile::Event;

#[cfg(doc)]
use super::unit_pipes;

/// How far apart two cores' times may stand against the credit protocol's order and still be
/// taken as in order, in cycles. B stamps a credit's end after publishing it, so the role it
/// frees may act before that stamp: by 6 cycles on card 0 (`1793635382`), and by 65-70 on a
/// pair's first input push once a gather's reads went straight to the NoC (`dm::ReadPlan`, card
/// 0, `1794613736`: T0's wait returned that far before B's push stamped its end); the roles' own
/// times are exact reads of the same counter. 128 cycles (~95 ns) is still a fortieth of such a
/// product's batch (~5,000 cycles), so a join off by a batch is not taken as in order.
pub const CROSS_CORE_SLACK: u64 = 128;

/// The host's half of the batch log (`tt_isa::dm::BATCH_LOG`): unit `u`'s stamps since its last
/// drain, each `BATCH_BASE` replaced by its record from `log` (the log's words after its count)
/// as a `BATCH_TABLE` and its `BATCH_TIME`s. A record's clock reads are the low word of the
/// counter the base was stamped with, so each is placed on the full counter exactly, counting back
/// from the base. A base whose record `log` lacks stays, and is dropped as not in the log. A
/// base naming a record already spliced is a copy the timestamper repeated (each record is
/// named once a drain): it becomes a `BATCH_REPEAT`, which [`unit_pipes`] counts.
pub fn splice_batch_log(events: Vec<TraceEvent>, log: &[u32]) -> Vec<TraceEvent> {
    use tt_isa::mailbox::{trace as ev, BATCH_TIME_WORDS};
    let mut out = Vec::with_capacity(events.len());
    let mut named = std::collections::BTreeSet::new();
    for e in events {
        let record = match Event::decode(e.token) {
            Event::BatchBase {
                record,
                log_full: false,
            } if (e.token >> 8) & 0xF == ev::MOVER => record as usize,
            _ => {
                out.push(e);
                continue;
            }
        };
        if !named.insert(record) {
            out.push(TraceEvent {
                token: ev::token_with(ev::MOVER, ev::BATCH_REPEAT, 0),
                cycles: e.cycles,
            });
            continue;
        }
        let Some(&header) = log.get(record) else {
            out.push(e);
            continue;
        };
        let n = (header & (ev::BATCH_TRUNCATED - 1)) as usize;
        let end = record + 1 + 2 * BATCH_TIME_WORDS as usize * n;
        let Some(times) = log.get(record + 1..end) else {
            out.push(e);
            continue;
        };
        out.push(TraceEvent {
            token: ev::token_with(ev::MOVER, ev::BATCH_TABLE, header),
            cycles: e.cycles,
        });
        let low = e.cycles as u32;
        out.extend(times.iter().map(|&t| TraceEvent {
            token: ev::token_with(ev::MOVER, ev::BATCH_TIME, 0),
            cycles: e.cycles.saturating_sub(u64::from(low.wrapping_sub(t))),
        }));
        // The roles' run totals after the times, at the base's time.
        let totals = 3 * tt_isa::mailbox::ROLE_TOTAL_WORDS as usize;
        if let Some(totals) = log.get(end..end + totals) {
            out.extend(totals.iter().map(|&v| TraceEvent {
                token: ev::token_with(ev::MOVER, ev::BATCH_TOTAL, total_detail(v)),
                cycles: e.cycles,
            }));
        }
    }
    out
}

/// A run total's [`tt_isa::mailbox::trace::BATCH_TOTAL`] detail: in units of
/// `1 << PUSH_UNIT_SHIFT`, rounded, saturated.
fn total_detail(v: u32) -> u32 {
    use tt_isa::mailbox::trace as ev;
    let half = 1u64 << (ev::PUSH_UNIT_SHIFT - 1);
    ((u64::from(v) + half) >> ev::PUSH_UNIT_SHIFT).min(u64::from(ev::DETAIL_MAX)) as u32
}

/// The host's half of RISCV NC's entry log (`tt_isa::dm::nc_log`): unit `u`'s stamps since its
/// last drain with the log's records (`log`, its words after the header) merged in by time, each an
/// `NC_RECORD` on the tile's full counter, and an `NC_LOST` after the last if `lost` records did not
/// fit. An anchor's word is the counter's low word, placed as the full counter nearest before `now`
/// (the counter when the log was read: a record is less than 2^32 cycles, ~3 s, older); each
/// record after it is placed from the one before, its field counting forward (to within the
/// [`tt_isa::dm::nc_log::CLOCK_SHIFT`] bits it drops). Records before the first anchor, and an
/// anchor without its word, are left out.
pub fn splice_nc_log(events: Vec<TraceEvent>, log: &[u32], lost: u32, now: u64) -> Vec<TraceEvent> {
    use tt_isa::dm::nc_log as l;
    let mut records: Vec<TraceEvent> = Vec::new();
    let mut at: Option<u64> = None;
    let mut i = 0;
    while i < log.len() {
        let w = log[i];
        let tag = l::tag_of(w);
        // A counter sample (`tt_isa::dm::nc_counters`): its clock's low word, as an anchor's, then
        // its values, each put in the stream as two halves at the sample's time.
        if let Some(n) = tt_isa::dm::nc_counters::sample(tag) {
            let n = n as usize;
            let Some(words) = log.get(i + 1..i + 2 + n) else {
                break;
            };
            let full = (now & !0xFFFF_FFFF) | u64::from(words[0]);
            let cycles = if full > now {
                full.saturating_sub(1 << 32)
            } else {
                full
            };
            at = Some(cycles);
            records.push(TraceEvent {
                token: ev::token_with(ev::MOVER, ev::NC_RECORD, tag),
                cycles,
            });
            for &v in &words[1..] {
                for (high, bits) in [(0, v & 0xFFFF), (1 << 16, v >> 16)] {
                    records.push(TraceEvent {
                        token: ev::token_with(
                            ev::MOVER,
                            tt_isa::dm::nc_counters::VALUE_EVENT,
                            high | bits,
                        ),
                        cycles,
                    });
                }
            }
            i += 2 + n;
            continue;
        }
        let cycles = if l::kind(tag) == l::ANCHOR {
            let Some(&low) = log.get(i + 1) else {
                break;
            };
            i += 1;
            let full = (now & !0xFFFF_FFFF) | u64::from(low);
            if full > now {
                full.saturating_sub(1 << 32)
            } else {
                full
            }
        } else if let Some(prev) = at {
            let mask = u64::from(l::CLOCK_MASK);
            let was = (prev >> l::CLOCK_SHIFT) & mask;
            prev + ((u64::from(w & l::CLOCK_MASK).wrapping_sub(was) & mask) << l::CLOCK_SHIFT)
        } else {
            i += 1;
            continue;
        };
        at = Some(cycles);
        records.push(TraceEvent {
            token: ev::token_with(ev::MOVER, ev::NC_RECORD, tag),
            cycles,
        });
        i += 1;
    }
    if lost > 0 {
        records.push(TraceEvent {
            token: ev::token_with(ev::MOVER, ev::NC_LOST, lost),
            cycles: at.unwrap_or(0),
        });
    }
    if records.is_empty() {
        return events;
    }
    let mut out = Vec::with_capacity(events.len() + records.len());
    let mut nc = records.into_iter().peekable();
    for e in events {
        while let Some(r) = nc.next_if(|r| r.cycles < e.cycles) {
            out.push(r);
        }
        out.push(e);
    }
    out.extend(nc);
    out
}

/// The counter samples in one unit's NC entry log (its words after the header,
/// [`tt_isa::dm::nc_counters`]): `(kind, clock, values)` in order, the clock the counter's low
/// word and the values the table's reads (the clock first, if the table reads it). The rest of the
/// log is skipped; a sample cut short by the log's end is left out.
pub fn nc_samples(log: &[u32]) -> Vec<(u32, u32, Vec<u32>)> {
    use tt_isa::dm::nc_log as l;
    let mut out = Vec::new();
    let mut i = 0;
    while i < log.len() {
        let tag = l::tag_of(log[i]);
        if let Some(n) = tt_isa::dm::nc_counters::sample(tag) {
            let Some(words) = log.get(i + 1..i + 2 + n as usize) else {
                break;
            };
            out.push((l::kind(tag), words[0], words[1..].to_vec()));
            i += 2 + n as usize;
        } else {
            i += if l::kind(tag) == l::ANCHOR { 2 } else { 1 };
        }
    }
    out
}

/// What a writer section's NC log costs a window, in stamps: its `words` (at most one a writer entry,
/// and three a list), scaled so a window's logs fit NC's log as its stamps fit the buffer
/// (`tt_isa::dm::nc::LOG_WORDS` against [`WINDOW_EVENTS`]).
pub fn nc_log_cost(words: u32) -> u32 {
    let room = tt_isa::dm::nc::LOG_WORDS - tt_isa::dm::nc_log::HEADER_WORDS;
    (u64::from(words) * u64::from(WINDOW_EVENTS)).div_ceil(u64::from(room)) as u32
}

/// What a pair's batch log record costs a window, in stamps: its `words`, scaled so a window's
/// records fit the log as its stamps fit the buffer (`tt_isa::dm::BATCH_LOG_WORDS` against
/// [`WINDOW_EVENTS`]).
pub fn batch_log_cost(words: u32) -> u32 {
    (u64::from(words) * u64::from(WINDOW_EVENTS))
        .div_ceil(u64::from(tt_isa::dm::BATCH_LOG_WORDS - 1)) as u32
}
