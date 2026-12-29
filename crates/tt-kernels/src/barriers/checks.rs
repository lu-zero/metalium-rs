//! What one op's units may not do to each other, and what it must declare.

use std::collections::{BTreeMap, BTreeSet};

use tt_isa::dm::{op, record};

use crate::trace::Capture;

use super::access::{accesses, local, step_accesses, Access, Placed, Space};
use super::footprint::{footprint, range_accesses};
use super::UNCHECKED_PARTS;

/// The first move of `jobs` that lies in no tensor its op declares: whether it writes, and its
/// `(channel, from, to)`. The residency plan and the barrier analysis take an op's declaration as
/// all it touches. A write is held to the tensors the op writes; a read, to all of them, since an op
/// may read back what it wrote. A move no entry names in full ([`Access::Unknown`]) is not looked at, nor an op with a tensor known only by its identity.
pub(crate) fn undeclared_move(
    jobs: &[crate::tensor::Job],
    desc: &crate::graph::OpDesc,
    units: &[(u8, u8)],
) -> Option<(bool, u8, u64, u64)> {
    let tensors = || desc.writes.iter().chain(&desc.reads);
    if tensors().any(|d| d.gddr.is_empty()) {
        return None;
    }
    let holds = |d: &crate::graph::Declared, ch: u8, lo: u64, hi: u64| {
        (d.gddr.iter()).any(|&(c, base, bytes)| c == ch && base <= lo && hi <= base + bytes)
    };
    let mut of = Vec::new();
    for step in jobs.iter().flatten() {
        of.clear();
        step_accesses(step, units, Placed::Each, &mut of);
        for a in &of {
            if let &Access::Range {
                space: Space::Gddr(ch),
                lo,
                hi,
                write,
            } = a
            {
                let held = match write {
                    true => desc.writes.iter().any(|d| holds(d, ch, lo, hi)),
                    false => tensors().any(|d| holds(d, ch, lo, hi)),
                };
                if !held {
                    return Some((write, ch, lo, hi));
                }
            }
        }
    }
    None
}

/// Where a unit of one op reads GDDR that another unit of the same op writes, as `(reader, writer,
/// channel, address)`. `steps` holds each unit's share, in the order it runs it. Nothing orders an
/// op's units before its barrier, so such a read sees the old bytes or the new ones as it falls:
/// ttsim, which runs the units in turn, may never show it. Only moves whose addresses are known are
/// looked at: not one no entry names in full ([`Access::Unknown`]), nor a record placed by an index.
pub(crate) fn read_before_written(
    steps: &[Vec<crate::tensor::Step>],
    units: &[(u8, u8)],
) -> Option<(usize, usize, u8, u64)> {
    // Each channel's written ranges by their start, with the unit that writes them, then every
    // read against them.
    let mut moves = Vec::new();
    for (u, steps) in steps.iter().enumerate() {
        let mut of = Vec::new();
        for step in steps {
            step_accesses(step, units, Placed::Skipped, &mut of);
        }
        moves.extend(of.into_iter().filter_map(|a| match a {
            Access::Range {
                space: Space::Gddr(ch),
                lo,
                hi,
                write,
            } => Some((ch, lo, hi, write, u)),
            _ => None,
        }));
    }
    moves.sort_unstable();
    // In order of their start: two ranges overlap if the later starts before the earlier ends.
    // Kept open: each unit's furthest end so far, reads and writes apart.
    let mut open: BTreeMap<(bool, usize), u64> = BTreeMap::new();
    let mut channel = None;
    for (ch, lo, hi, write, u) in moves {
        if channel.replace(ch) != Some(ch) {
            open.clear();
        }
        open.retain(|_, end| *end > lo);
        let other = open.keys().find(|&&(w, v)| w != write && v != u);
        if let Some(&(_, v)) = other {
            let (reader, writer) = if write { (v, u) } else { (u, v) };
            return Some((reader, writer, ch, lo));
        }
        let end = open.entry((write, u)).or_insert(hi);
        *end = hi.max(*end);
    }
    None
}

/// Where the reads of the entries `entries` (a list read ahead) land in their own unit's L1: from
/// the lowest byte to the highest, or `None` for an entry that does anything else or cannot be
/// expanded.
pub(crate) fn landing(entries: &[[u32; 8]]) -> Option<std::ops::Range<u64>> {
    fn see(w: [u32; 8], lo: &mut u64, hi: &mut u64, ok: &mut bool) {
        match w[0] {
            op::READ | op::READ_TRANSPOSED | op::READ_BROADCAST_COL | op::READ_L1 => {
                *lo = (*lo).min(u64::from(w[4]));
                *hi = (*hi).max(u64::from(w[4]) + u64::from(w[5]));
            }
            h if local(h) => {}
            _ => *ok = false,
        }
    }
    let (mut lo, mut hi) = (u64::MAX, 0u64);
    let mut ok = true;
    let mut i = 0;
    while i < entries.len() {
        let head = entries[i];
        if head[0] == op::LOOP {
            let (reps, delta_entries, body_len, _) =
                tt_isa::dm::validate_loop(&entries[i..]).ok()?;
            let total = 1 + delta_entries + body_len;
            let mut body = [[0u32; 8]; tt_isa::dm::TRACE_CHUNK_ENTRIES as usize];
            body[..body_len].copy_from_slice(&entries[i + 1 + delta_entries..i + total]);
            let deltas = &entries[i + 1..i + 1 + delta_entries];
            for iter in 0..reps {
                if iter > 0 {
                    for d in deltas {
                        for pair in d.chunks_exact(2) {
                            let (pos, step) = (pair[0], pair[1]);
                            if pos == 0 && step == 0 {
                                continue;
                            }
                            let (ei, wi) = tt_isa::dm::loop_delta_unpack(pos);
                            body[ei][wi] = body[ei][wi].wrapping_add(step);
                        }
                    }
                }
                let r = landing(&body[..body_len])?;
                lo = lo.min(r.start);
                hi = hi.max(r.end);
            }
            i += total;
            continue;
        }
        let n = record::len(head[0]).max(1);
        if record::is_record(head[0]) {
            let rec = entries.get(i..i + n)?;
            record::expand(rec, |w| {
                see(w, &mut lo, &mut hi, &mut ok);
                Ok(())
            })
            .ok()?;
        } else {
            see(head, &mut lo, &mut hi, &mut ok);
        }
        i += n;
    }
    (ok && lo < hi).then_some(lo..hi)
}

/// Whether a unit other than `u` touches `u`'s L1 within `ring` in op `k` of capture `c` (whose
/// units are at `coords`), or moves what the host cannot place. Until op `k`'s barrier releases,
/// its other units may still be running it, so a list `u` runs after its own share of `k` and
/// before its arrival may write `ring` of `u`'s L1 only if this is false
/// (`Session::set_read_ahead_early`).
pub(crate) fn others_touch_l1(
    c: &Capture,
    k: usize,
    u: usize,
    ring: std::ops::Range<u64>,
    coords: &[(u8, u8)],
) -> bool {
    let rec = &c.ops[k];
    let mut out = Vec::new();
    for (p, (uc, range)) in c.units.iter().zip(&rec.entries).enumerate() {
        if p != u && !range.is_empty() {
            range_accesses(uc, range.clone(), coords, &mut out);
        }
    }
    for (p, r) in &rec.ahead {
        if *p != u {
            accesses(&c.units[*p].stream[r.clone()], coords, &mut out);
        }
    }
    out.iter().any(|a| match *a {
        Access::Range {
            space: Space::L1(v),
            lo,
            hi,
            ..
        } => usize::from(v) == u && lo < ring.end && ring.start < hi,
        Access::Range { .. } => false,
        Access::Unknown => true,
    })
}

/// A joined op's parts held to its moves (`docs/guide/mixture-of-experts.md`,
/// the ordering inside one op): one message per op of capture `c` made of ordered parts
/// ([`crate::graph::OpDesc::parts`]) in which one unit reads or writes GDDR bytes that another
/// unit of the same op writes. Nothing inside an op orders its units (a barrier ends it; its units
/// run together), so such parts race: they need a barrier between them, as separate ops. Within
/// one unit, a part follows the parts before it in stream order, as an op follows the ops of its
/// run on that unit (the same rule [`analyse`] keeps between ops). An op an agent moves (the mesh's
/// folded exchanges, ordered by its E1's queue) is not checked, nor an op of one part.
///
/// GDDR only: a part's L1 moves to another unit are a planned capture's resident tensors, and a
/// tensor written and read inside one op is never resident (`residency::Reason::ReadAndWritten`),
/// so a dependency between parts always shows in GDDR. A move the analysis cannot place inside a
/// joined op is reported too: it could hide one.
///
/// [`analyse`]: super::analyse
pub(crate) fn check_parts(c: &Capture, coords: &[(u8, u8)]) -> Vec<String> {
    let joined: Vec<usize> = c
        .ops
        .iter()
        .enumerate()
        .filter(|(_, r)| r.desc.parts.len() >= 2 && r.desc.agent.is_none())
        .map(|(k, _)| k)
        .collect();
    if joined.is_empty() || UNCHECKED_PARTS.load(std::sync::atomic::Ordering::Relaxed) {
        return Vec::new();
    }
    let pairs: Vec<crate::trace::CallIndex> =
        c.units.iter().map(crate::trace::CallIndex::of).collect();
    let none = BTreeSet::new();
    let mut out = Vec::new();
    for k in joined {
        let rec = &c.ops[k];
        let (per, _, unknown, _) = footprint(c, rec, &pairs, coords, false, &none);
        let why = match (unknown, cross_unit_conflict(&per)) {
            (0, None) => continue,
            (n, None) => format!("{n} moves the check cannot place"),
            (_, Some((ch, lo, hi, w, other, other_writes))) => {
                // Which parts declare the bytes, for the message.
                let declares = |write: bool| -> Vec<usize> {
                    rec.desc
                        .parts
                        .iter()
                        .enumerate()
                        .filter(|(_, p)| {
                            let list = if write { &p.writes } else { &p.reads };
                            list.iter().any(|d| {
                                d.gddr.iter().any(|&(dc, base, bytes)| {
                                    dc == ch && base < hi && lo < base + bytes
                                })
                            })
                        })
                        .map(|(i, _)| i)
                        .collect()
                };
                format!(
                    "unit {w} writes channel {ch} bytes {lo:#x}..{hi:#x}, which unit {other} \
                     {} in the same op (written by parts {:?}, read by parts {:?})",
                    if other_writes { "also writes" } else { "reads" },
                    declares(true),
                    declares(false),
                )
            }
        };
        out.push(format!(
            "op {k} `{}` ({}, {} parts): {why}; parts with a dependency across units need a \
             barrier between them (separate ops)",
            rec.label,
            rec.desc.name,
            rec.desc.parts.len()
        ));
    }
    out
}

/// The first GDDR range one unit writes and another unit reads or writes, among `per`'s moves:
/// `(channel, lo, hi, the writer, the other unit, whether it writes too)`. A sweep over each
/// channel's moves by address.
fn cross_unit_conflict(per: &BTreeMap<u16, Vec<Access>>) -> Option<(u8, u64, u64, u16, u16, bool)> {
    let mut by_channel: BTreeMap<u8, Vec<(u64, u64, u16, bool)>> = BTreeMap::new();
    for (&u, accs) in per {
        for a in accs {
            if let Access::Range {
                space: Space::Gddr(ch),
                lo,
                hi,
                write,
            } = *a
            {
                if lo < hi {
                    by_channel.entry(ch).or_default().push((lo, hi, u, write));
                }
            }
        }
    }
    for (ch, mut moves) in by_channel {
        moves.sort_unstable();
        // The moves begun so far that reach past the current one's start.
        let mut open: Vec<(u64, u64, u16, bool)> = Vec::new();
        for (lo, hi, u, write) in moves {
            open.retain(|&(_, end, ..)| end > lo);
            for &(olo, ohi, p, pw) in &open {
                if p != u && (pw || write) {
                    let (w, other, other_writes) = if pw { (p, u, write) } else { (u, p, pw) };
                    return Some((ch, lo.max(olo), hi.min(ohi), w, other, other_writes));
                }
            }
            open.push((lo, hi, u, write));
        }
    }
    None
}
