//! What a stream entry touches: byte ranges of GDDR and of L1, routers, or everything.

use std::collections::{BTreeMap, BTreeSet};

use tt_isa::dm::{op, record};

use super::MESH_WORDS_LOCAL;

/// An address space a move touches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) enum Space {
    /// A GDDR channel.
    Gddr(u8),
    /// A unit's L1.
    L1(u16),
    /// NoC #1's routers, a byte each ([`tt_isa::noc::multicast::Tree::routers`]): a multicast
    /// writes those its tree passes, so two units' that share one are ordered, whatever they
    /// carry. In flight at once they can jam the NoC (`noc::multicast`, `PATH_RESERVE`). As a move
    /// is read, before its unit is known, the rectangle ([`tt_isa::dm::mcast_corners`]) in place
    /// of the routers ([`route_multicasts`]).
    Routers,
}

/// One move's footprint.
#[derive(Clone, Copy, Debug)]
pub(super) enum Access {
    Range {
        space: Space,
        lo: u64,
        hi: u64,
        write: bool,
    },
    /// Anything: a dependency on every unit both ways.
    Unknown,
}

/// Entries that touch nothing another unit can see.
pub(super) fn local(head: u32) -> bool {
    matches!(
        head,
        op::PAIR
            | op::CB
            | op::SHARED
            | op::RELEASED
            | op::COPY_WORDS
            | op::COPY_HALFWORDS
            | op::FILL_HALFWORDS
            | op::CHECK_FLAGS
            | op::COMPACT
            | op::INDEX_PICK
            | op::FILL
            | op::KERNEL
            | op::WAIT
            | op::BARRIER
            | op::POKE
            | op::LAUNCH
            | op::KERNEL_WAIT
            | op::TILIZE
            | op::UNTILIZE
            | op::WAIT_CREDIT
    ) || head == record::POKE_RUN
}

/// Who signals and waits on one of the tile's fixed op-level credit words
/// (`tt_isa::dm::credit_word`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CreditWord {
    /// The session's units credit it and wait on it, within an op (operand reuse's and
    /// multicast's counts, `crate::tile_op::reuse`): one unit's L1 word like any other.
    Session,
    /// An agent outside the session's movers rings it or counts in it (the mesh's E1s,
    /// [`crate::mesh::BELL`] and [`crate::mesh::ARRIVED`]): what it orders, the streams do not
    /// show.
    Agent,
}

/// Credit word `i`'s owner. Every word below `tt_isa::dm::CREDIT_WORDS` must be named here: one
/// that is not fails to compile (the assertion below), so a new word is classed before it is used.
pub const fn credit_word_owner(i: u32) -> CreditWord {
    use crate::tile_op::reuse::{FREED, FREED_B, READY, READY_B};
    if i == READY
        || i == FREED[0]
        || i == FREED[1]
        || i == READY_B
        || i == FREED_B[0]
        || i == FREED_B[1]
    {
        CreditWord::Session
    } else if i == crate::mesh::BELL || i == crate::mesh::ARRIVED {
        CreditWord::Agent
    } else {
        panic!("a credit word no owner is named for")
    }
}

const _: () = {
    let mut i = 0;
    while i < tt_isa::dm::CREDIT_WORDS {
        credit_word_owner(i);
        i += 1;
    }
};

/// The owner of the fixed credit word at L1 address `at`, `None` for any other address (a
/// channel's word in an op's own L1, `l1::Kind::Credit`, which is the session's).
pub(super) fn credit_owner_at(at: u32) -> Option<CreditWord> {
    let at = u64::from(at);
    if !(tt_isa::dm::CREDITS..tt_isa::dm::CREDITS_END).contains(&at) {
        return None;
    }
    let i = ((at - tt_isa::dm::CREDITS) / 16) as u32;
    let owner = credit_word_owner(i);
    if owner == CreditWord::Agent && MESH_WORDS_LOCAL.load(std::sync::atomic::Ordering::Relaxed) {
        return Some(CreditWord::Session);
    }
    Some(owner)
}

/// Does `w` signal or wait for an outside agent ([`CreditWord::Agent`])?
pub(super) fn signals_agent(w: [u32; 8]) -> bool {
    let at = match w[0] {
        op::CREDIT => w[3],
        op::WAIT_CREDIT => w[1],
        _ => return false,
    };
    credit_owner_at(at) == Some(CreditWord::Agent)
}

/// The footprint of one plain (or expanded) move `w` by a unit, `units` the session's coordinates.
fn access(w: [u32; 8], units: &[(u8, u8)], out: &mut Vec<Access>) {
    let unit_at = |x: u32, y: u32| {
        units
            .iter()
            .position(|&(ux, uy)| (ux as u32, uy as u32) == (x, y))
            .map(|u| u as u16)
    };
    // The mesh's exchange (`crate::mesh`): a `CREDIT` of its bell lets the card's E1 read the
    // sent tensors, and a `WAIT_CREDIT` (or `CREDIT`) of its arrival word stands for the other
    // card's E1 having written the received ones -- GDDR moves no entry here names. Both order
    // against every unit, both ways: pruned, the bell rang before the other units had written
    // what it sends, and the op after read before the data had come (`silicon_tp_gather`, run
    // `1795981347`; `step291`'s `a_traced_chain_of_gathers_replays_with_a_card_behind`). Any
    // word an outside agent owns is classed so ([`credit_word_owner`]), not the mesh's alone.
    if signals_agent(w) {
        out.push(Access::Unknown);
        return;
    }
    match w[0] {
        op::READ | op::READ_TRANSPOSED | op::READ_BROADCAST_COL | op::WRITE => {
            let (lo, len) = (u64::from(w[3]), u64::from(w[5]));
            out.push(Access::Range {
                space: Space::Gddr(w[1] as u8),
                lo,
                hi: lo + len,
                write: w[0] == op::WRITE,
            });
        }
        op::READ_L1 | op::WRITE_L1 => {
            let Some(u) = unit_at(w[1], w[2]) else {
                out.push(Access::Unknown);
                return;
            };
            let (lo, len) = (u64::from(w[3]), u64::from(w[5]));
            out.push(Access::Range {
                space: Space::L1(u),
                lo,
                hi: lo + len,
                write: w[0] == op::WRITE_L1,
            });
        }
        // A credit writes one word of the peer's L1.
        op::CREDIT => {
            let Some(u) = unit_at(w[1], w[2]) else {
                out.push(Access::Unknown);
                return;
            };
            out.push(Access::Range {
                space: Space::L1(u),
                lo: u64::from(w[3]),
                hi: u64::from(w[3]) + 4,
                write: true,
            });
        }
        op::WRITE_L1_MCAST => {
            let c = w[1];
            let (x0, y0, x1, y1) = (c & 0xff, (c >> 8) & 0xff, (c >> 16) & 0xff, c >> 24);
            let (lo, len) = (u64::from(w[3]), u64::from(w[5]));
            out.push(Access::Range {
                space: Space::Routers,
                lo: u64::from(c),
                hi: u64::from(c) + 1,
                write: true,
            });
            for (u, &(x, y)) in units.iter().enumerate() {
                let (x, y) = (x as u32, y as u32);
                if (x0..=x1).contains(&x) && (y0..=y1).contains(&y) {
                    out.push(Access::Range {
                        space: Space::L1(u as u16),
                        lo,
                        hi: lo + len,
                        write: true,
                    });
                }
            }
        }
        h if local(h) => {}
        _ => out.push(Access::Unknown),
    }
}

/// Unit tile `from`'s multicasts in `accs`, each a rectangle until now, as the routers it passes.
pub(super) fn route_multicasts(accs: &mut Vec<Access>, from: (u8, u8)) {
    use tt_isa::noc::{multicast::Tree, niu::Niu};
    let mut rects = BTreeSet::new();
    accs.retain(|a| match *a {
        Access::Range {
            space: Space::Routers,
            lo,
            ..
        } => {
            rects.insert(lo as u32);
            false
        }
        _ => true,
    });
    for c in rects {
        let [x0, y0, x1, y1] = c.to_le_bytes();
        let tree = Tree::new(from, (x0, y0), (x1, y1), Niu::Noc1);
        accs.extend(tree.routers().map(|r| Access::Range {
            space: Space::Routers,
            lo: u64::from(r),
            hi: u64::from(r) + 1,
            write: true,
        }));
    }
}

/// The footprint of the entries `entries` (a list, a stream range or a section).
pub(super) fn accesses(entries: &[[u32; 8]], units: &[(u8, u8)], out: &mut Vec<Access>) {
    accesses_placed(entries, units, Placed::Span, out);
}

/// How the moves of a record placed by an index ([`indexed`]) are taken.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Placed {
    /// One span a channel, which also covers what lies between the blocks and tensors it moves.
    Span,
    /// Each move of the indices sampled, on its own.
    Each,
    /// Not at all.
    Skipped,
}

/// [`accesses`], the records placed by an index as `placed` says.
fn accesses_placed(
    entries: &[[u32; 8]],
    units: &[(u8, u8)],
    placed: Placed,
    out: &mut Vec<Access>,
) {
    let mut i = 0;
    while i < entries.len() {
        let head = entries[i];
        if head[0] == op::LOOP {
            let Ok((reps, delta_entries, body_len, _)) = tt_isa::dm::validate_loop(&entries[i..])
            else {
                out.push(Access::Unknown);
                return;
            };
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
                accesses_placed(&body[..body_len], units, placed, out);
            }
            i += total;
            continue;
        }
        let n = record::len(head[0]).max(1);
        if record::is_record(head[0]) {
            let Some(rec) = entries.get(i..i + n) else {
                out.push(Access::Unknown);
                return;
            };
            if crate::trace::placed_by_index(head[0]) {
                if placed != Placed::Skipped {
                    indexed(rec, placed, out);
                }
            } else if head[0] != record::POKE_RUN
                && record::expand(rec, |w| {
                    access(w, units, out);
                    Ok(())
                })
                .is_err()
            {
                out.push(Access::Unknown);
            }
        } else {
            access(head, units, out);
        }
        i += n;
    }
}

/// [`accesses_placed`] of one step of a job.
pub(super) fn step_accesses(
    step: &crate::tensor::Step,
    units: &[(u8, u8)],
    placed: Placed,
    out: &mut Vec<Access>,
) {
    use crate::tensor::Step;
    match step {
        Step::List { entries, .. } => accesses_placed(entries, units, placed, out),
        Step::Transfer { batches, .. } => {
            for entries in batches.iter().flat_map(|b| [&b.read, &b.write]) {
                accesses_placed(entries, units, placed, out);
            }
        }
        Step::Kernel { .. } => {}
    }
}

/// The tile rows at each end of a table that bound its channels' extents ([`indexed`]): at least
/// the longest period of the channels a tile row touches (8, a chip's channels).
const EDGE_TILE_ROWS: u32 = 16;

/// A record whose rows come from indices in L1: every row its index could name, as one range a
/// channel (from its lowest byte to its highest). A row's bytes lie between its tile row's first
/// and last rows', so those two a tile row are enough to find each channel's extent. A
/// `GATHER_INDEXED`'s blocks of `B` lie in order along each channel, so its first and last index's
/// reads bound every one's.
///
/// Of a table's tile rows only the first and last [`EDGE_TILE_ROWS`] are taken: a channel's
/// addresses grow with the tile row (these records read interleaved tables only, tile `t` at slot
/// `t / n` of channel `t % n`; one laid by column is refused, `error::LAYOUT`), and which channels
/// a tile row touches repeats every `n / gcd(ct, n)` tile rows, at most 8; so each channel's first
/// touch is among the first tile rows and its last among the last. Every tile row was taken: a
/// chunk's row select from Qwen4's 248,320-row table expanded each record ~15,500 times, 17 s of
/// one capture's analysis (run `1796696684`).
pub(super) fn indexed(rec: &[[u32; 8]], placed: Placed, out: &mut Vec<Access>) {
    // A `GATHER_INDEXED` with skipped blocks (word 5 of its sixth row, `skip`) reads blocks
    // `0..skip` only, and nothing for any index past them: sampled over those.
    let bound = match rec[0][0] {
        record::GATHER_INDEXED => rec
            .get(5)
            .map_or(1, |w| match w[5] {
                0 => w[3],
                skip => skip.min(w[3]),
            })
            .max(1),
        _ => rec[0][3].max(1),
    };
    let mut extent: BTreeMap<u8, (u64, u64, bool)> = BTreeMap::new();
    let mut ok = true;
    // A dense table's tile row holds fewer indices than 32: as many as its slots do rows.
    let a_row = record::indices_a_tile_row(rec[0][0], rec[0][7]);
    let tile_rows = bound.div_ceil(a_row);
    let edge = EDGE_TILE_ROWS;
    let sampled = match rec[0][0] {
        record::GATHER_INDEXED => 0..tile_rows,
        _ if tile_rows <= 2 * edge => 0..tile_rows,
        _ => 0..2 * edge,
    };
    let tile_row = |i: u32| match i < edge || tile_rows <= 2 * edge {
        true => i,
        false => tile_rows - 2 * edge + i,
    };
    let rows = sampled
        .map(tile_row)
        .flat_map(|r| [a_row * r, (a_row * r + a_row - 1).min(bound - 1)]);
    for v in rows {
        let mut emit = |w: [u32; 8]| {
            if matches!(w[0], op::READ | op::WRITE) {
                let (lo, hi) = (u64::from(w[3]), u64::from(w[3]) + u64::from(w[5]));
                let write = w[0] == op::WRITE;
                if placed == Placed::Each {
                    out.push(Access::Range {
                        space: Space::Gddr(w[1] as u8),
                        lo,
                        hi,
                        write,
                    });
                }
                let e = extent.entry(w[1] as u8).or_insert((lo, hi, write));
                e.0 = e.0.min(lo);
                e.1 = e.1.max(hi);
            }
            Ok(())
        };
        let r = if matches!(rec[0][0], record::SELECT_ROWS | record::GATHER_INDEXED) {
            record::expand_reads(rec, |_| v, &mut emit)
        } else {
            record::expand_writes(rec, |_| v, &mut emit)
        };
        if r.is_err() {
            ok = false;
            break;
        }
    }
    if !ok || extent.is_empty() {
        out.push(Access::Unknown);
        return;
    }
    if placed == Placed::Each {
        return;
    }
    for (c, (lo, hi, write)) in extent {
        out.push(Access::Range {
            space: Space::Gddr(c),
            lo,
            hi,
            write,
        });
    }
}
