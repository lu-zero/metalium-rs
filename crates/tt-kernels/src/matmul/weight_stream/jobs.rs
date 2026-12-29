//! A streamed product's jobs: its units' seats, their L1, and the reads, multicasts and hand-offs of
//! each chunk.

use super::roles::{chunk_roles, ChunkCode, Sems};
use super::{even, Feed, Shape, BUILT, HELD, MISROUTE, PARTS, PROBE, ROWS, WIDTH};
use crate::code::Loop;
use crate::l1::{Buf, Plan, Requirements, Sem};
use crate::matmul::items::out_tile;
use crate::matmul::{pair_order, Fidelity, MatmulSemaphores, Out, PairOrder, Slots, SrcRoute};
use crate::tensor::{self, DramAlloc, DramTensor, Elem, Job, Step, TensorError, Work};
use std::sync::Arc;
use tt_isa::dm::{credit_word, op, record, TILE_DATA, TILE_SLOT};
use tt_isa::format::TileFormat;
use tt_isa::isa::Instruction;
use tt_isa::tile::L1Format;

/// The credit words of a partial handed on: how many the second part's unit has been sent, and how
/// many it has taken.
pub(super) const SENT: u32 = 0;
const TAKEN: u32 = 1;
/// How many of its rectangle's chunks have landed in a unit's ring.
const READY: u32 = 2;
/// The first ring slot's word at a sender: how often its readers have freed the slot, one a unit
/// each. The other slots' follow. A word a slot, not one count of them all: a reader may free the
/// next slots before a slower one frees this, and in one count they would stand for it; no reader
/// frees a slot again before the sender has filled it.
pub(super) const FREED: u32 = 3;
/// The most chunks a ring holds: a credit word each.
pub const RING: usize = (tt_isa::dm::CREDIT_WORDS - FREED) as usize;

/// `units` in the order [`jobs`] seats groups of `strips` on them: bands of tile rows, each by
/// columns, so that a group is one rectangle or two.
fn seats(tiles: &[(u8, u8)], strips: usize) -> Vec<usize> {
    let mut ys: Vec<u8> = tiles.iter().map(|t| t.1).collect();
    ys.sort_unstable();
    ys.dedup();
    let row = |y: u8| ys.binary_search(&y).expect("one of them");
    let cost = |band: usize| {
        let mut order: Vec<usize> = (0..tiles.len()).collect();
        order.sort_by_key(|&u| (row(tiles[u].1) / band, tiles[u].0, tiles[u].1));
        let rects: usize = order
            .chunks_exact(strips)
            .map(|g| {
                let at: Vec<(u8, u8)> = g.iter().map(|&u| tiles[u]).collect();
                crate::residency::rectangles(&at).len()
            })
            .sum();
        (rects, order)
    };
    (1..=ys.len())
        .map(cost)
        .min_by_key(|c| c.0)
        .expect("a band")
        .1
}

fn refused<T>(why: impl std::fmt::Display) -> tensor::Result<T> {
    Err(TensorError::Shape(format!(
        "a weight-stream product: {why}"
    )))
}

/// The reads of `B`'s tiles `[k0..k0 + count, j0..j0 + cols]`, laid by column, into `at` a column
/// after another: what a [`record::GATHER`] of them reads, as entries of a list. The mover takes
/// some 0.4 us a read to walk that record by column, 3.3 a chunk of the 5.7 its sender has, and
/// every unit of the group waits for its sender.
fn column_reads(
    b: &DramTensor,
    (j0, cols, k0, count): (usize, usize, usize, usize),
    at: u64,
    slot: u64,
) -> Vec<[u32; 8]> {
    let nt = b.grid()[1];
    let most = tt_isa::noc::niu::MAX_REQUEST_BYTES as usize / slot as usize;
    let mut reads = Vec::new();
    for j in 0..cols {
        for k in (0..count).step_by(most) {
            let from = b.placement.slot((k0 + k) * nt + j0 + j);
            let n = most.min(count - k) as u64;
            reads.push([
                tt_isa::dm::op::READ,
                from.channel().index() as u32,
                (j + k / most) as u32 % 2,
                from.offset() as u32,
                (at + (j * count + k) as u64 * slot) as u32,
                (n * slot) as u32,
                0,
                0,
            ]);
        }
    }
    reads
}

pub(super) struct Place {
    pub(super) plan: Plan,
    pub(super) a: Buf,
    pub(super) ring: Buf,
    pub(super) out: Buf,
    pub(super) partial: Buf,
    pub(super) sems: [Sem; 2],
    pub(super) pack: (Sem, Sem),
}

pub(super) fn place(s: Shape, k_part: usize, slots: Slots) -> tensor::Result<Place> {
    let mut req = Requirements::new(1);
    let a = req.scratch(
        "weight-stream A",
        (s.rows * k_part) as u64 * slots.a,
        64,
        0..1,
    );
    let chunk = (s.kq * WIDTH) as u64 * slots.b;
    let ring = req.scratch("weight-stream B", s.ring as u64 * chunk, 64, 0..1);
    let tiles = (s.rows * WIDTH) as u64 * TILE_SLOT;
    let out = req.scratch("weight-stream out", tiles, 64, 0..1);
    let partial = req.scratch(
        "weight-stream partial",
        if s.parts > 1 { tiles } else { 64 },
        64,
        0..1,
    );
    let pack = MatmulSemaphores::declare(&mut req, 0..1);
    let sems = [
        req.semaphore("weight-stream cleared", 0, 0..1),
        req.semaphore("weight-stream loaded", 0, 0..1),
    ];
    let plan = req
        .plan(crate::l1::arena())
        .or_else(|e| refused(format!("{s:?} over {k_part} K tiles: {e}")))?;
    Ok(Place {
        plan,
        a,
        ring,
        out,
        partial,
        sems,
        pack,
    })
}

/// `a @ b` as `s` cuts it, on the units at `tiles`: the units of a group together, a part of `K`
/// after another, a strip a unit.
#[allow(clippy::too_many_arguments)]
pub(crate) fn jobs(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    b: &DramTensor,
    s: Shape,
    fidelity: Fidelity,
    out: Out,
    feed: Feed,
    tiles: &[(u8, u8)],
    into: Option<&DramTensor>,
) -> tensor::Result<Work> {
    let ([mt, kt], [kb, nt]) = (a.grid(), b.grid());
    if kt != kb || a.cols != b.rows {
        return refused(format!("{}x{} by {}x{}", a.rows, a.cols, b.rows, b.cols));
    }
    let Some(route) = SrcRoute::edges(a.format(), b.format()) else {
        return refused("no route for its formats");
    };
    if pair_order().resolve(route.src_formats()) != PairOrder::Tiles {
        return refused("its formats are not unpacked whole");
    }
    if !(1..=ROWS).contains(&s.rows)
        || s.kq == 0
        || !(1..=PARTS).contains(&s.parts)
        || s.groups == 0
        || s.ring < 2
    {
        return refused(format!("{s:?}"));
    }
    let strips = mt.div_ceil(s.rows);
    let units = strips * s.parts * s.groups;
    if feed == Feed::Stream && !(3..=RING).contains(&s.ring) {
        return refused(format!("{strips} strips over a ring of {} chunks", s.ring));
    }
    if units > tiles.len() {
        return refused(format!("{units} units of {}", tiles.len()));
    }
    let k_part = kt.div_ceil(s.parts);
    let slots = route.slots();
    let place = place(s, k_part, slots)?;
    let sems = Sems {
        pack: MatmulSemaphores {
            ready: place.plan.semaphore(place.pack.0),
            free: place.plan.semaphore(place.pack.1),
        },
        cleared: place.plan.semaphore(place.sems[0]),
        loaded: place.plan.semaphore(place.sems[1]),
    };
    let init = place.plan.semaphore_init();
    let [a_at, ring_at, out_at, partial_at] =
        [place.a, place.ring, place.out, place.partial].map(|b| place.plan.addr(b));
    let elem = match out {
        Out::Bf16 | Out::Bf16Unrounded => Elem::BF16,
        Out::Bfp8 => Elem::BFP8,
        Out::Fp32 | Out::Bf16AsFp32 => Elem::F32,
    };
    let b_by_column = b.placement.layout() == tensor::Layout::ByColumn;
    let c = match into {
        Some(t) if [t.rows, t.cols] == [a.rows, b.cols] && t.elem == elem => t.alias(),
        Some(t) => {
            return refused(format!(
                "its result into a [{}, {}] {:?}",
                t.rows, t.cols, t.elem
            ))
        }
        None => DramTensor::alloc_elem(alloc, a.rows, b.cols, elem)?,
    };
    let probe = *PROBE.lock().unwrap();
    let jobs = {
        let columns_of = |g: usize| g * nt / s.groups..(g + 1) * nt / s.groups;
        let subblocks = columns_of(0).len().div_ceil(WIDTH);
        if !even(nt, s.groups) {
            return refused(format!("{nt} columns in {} groups", s.groups));
        }
        let part_of = |p: usize| (p * k_part).min(kt)..((p + 1) * k_part).min(kt);
        let chunks = part_of(0).len().div_ceil(s.kq);
        if (0..s.parts).any(|p| part_of(p).len().div_ceil(s.kq) != chunks)
            || (s.parts > 1 && chunks < 3)
            // The packer runs two chunks ahead of NC, and a unit has one slot for its results.
            || (subblocks > 1 && chunks < 2)
        {
            return refused(format!(
                "{kt} K tiles in {} parts of {}-tile chunks",
                s.parts, s.kq
            ));
        }
        type Programs = (Arc<[Vec<Instruction>; 3]>, Arc<[Vec<Loop>; 3]>);
        let mut programs: std::collections::HashMap<ChunkCode, Programs> = Default::default();
        let format = |f: Option<TileFormat>| f.map_or(L1Format::Fp32, |f| f.l1());
        let flags = record::gather_a_format(format(route.packed_a())).expect("a route's A")
            | record::gather_b_format(format(route.packed_b())).expect("a route's B");
        let (ra, rb, rc) = (a.tensor_ref(), b.tensor_ref(), c.tensor_ref());
        let seats = seats(tiles, strips);
        let index = |g: usize, p: usize, r: usize| seats[r + strips * (p + s.parts * g)];
        let mut jobs: Vec<Job> = vec![Vec::new(); tiles.len()];
        for g in 0..s.groups {
            for p in 0..s.parts {
                for r in 0..strips {
                    let job = &mut jobs[index(g, p, r)];
                    let i0 = r * s.rows;
                    let rows = s.rows.min(mt - i0);
                    let ks = part_of(p);
                    let (mut seen, mut batches) = (0usize, 0usize);
                    // Chunk `c` of the stream: its first column and columns, `K` tile and `K` tiles.
                    let geometry = |c: usize| {
                        let (n, q) = (c / chunks, c % chunks);
                        let (j0, k0) = (columns_of(g).start + n * WIDTH, ks.start + q * s.kq);
                        let cols = WIDTH.min(columns_of(g).end - j0);
                        (j0, cols, k0, s.kq.min(ks.end - k0))
                    };
                    let streamed = feed == Feed::Stream;
                    let me = tiles[index(g, p, r)];
                    let rects = crate::residency::rectangles(
                        &(0..strips)
                            .map(|r| tiles[index(g, p, r)])
                            .collect::<Vec<_>>(),
                    );
                    // Each rectangle of the group has its own sender, at its last corner. NoC #1
                    // moves data to lower columns and rows, so a multicast from there stays in its
                    // rectangle; from any other tile it goes round the grid through the other
                    // groups' and waits for theirs.
                    let &(corner, sender) = rects
                        .iter()
                        .find(|(a, b)| (a.0..=b.0).contains(&me.0) && (a.1..=b.1).contains(&me.1))
                        .expect("the group's rectangles hold its units");
                    let readers =
                        (sender.0 - corner.0 + 1) as usize * (sender.1 - corner.1 + 1) as usize - 1;
                    let sends = streamed && me == sender;
                    for (n, j0) in columns_of(g).step_by(WIDTH).enumerate() {
                        let cols = WIDTH.min(columns_of(g).end - j0);
                        for q in 0..chunks {
                            let k0 = ks.start + q * s.kq;
                            let count = s.kq.min(ks.end - k0);
                            let chunk_a = a_at + ((k0 - ks.start) * s.rows) as u64 * slots.a;
                            let slot =
                                |c: usize| ring_at + ((c % s.ring) * s.kq * WIDTH) as u64 * slots.b;
                            let chunk_b = slot(seen);
                            let gather = |resident: u32,
                                          (j0, cols, k0, count): (usize, usize, usize, usize),
                                          chunk_b: u64|
                             -> [[u32; 8]; 5] {
                                let (mut ra, mut rb) = (ra, rb);
                                ra.first += k0 as u32;
                                rb.first += (k0 * nt) as u32;
                                let mut enc_b = rb.encode();
                                if b_by_column {
                                    enc_b[0][4] |= record::REF_L1_BY_COLUMN;
                                }
                                let enc_a = ra.encode();
                                [
                                    [
                                        record::GATHER,
                                        flags | resident | (count as u32) << 8,
                                        chunk_a as u32,
                                        chunk_b as u32,
                                        i0 as u32,
                                        rows as u32,
                                        j0 as u32,
                                        cols as u32,
                                    ],
                                    enc_a[0],
                                    enc_a[1],
                                    enc_b[0],
                                    enc_b[1],
                                ]
                            };
                            let mut read = Vec::new();
                            if n == 0 {
                                read.extend(gather(
                                    record::GATHER_B_RESIDENT,
                                    geometry(seen),
                                    chunk_b,
                                ));
                            }
                            if feed == Feed::Own && !probe.skips(probe.no_read, seen) {
                                read.extend(gather(
                                    record::GATHER_A_RESIDENT,
                                    geometry(seen),
                                    chunk_b,
                                ));
                            }
                            // The stream: this chunk's reserve says the kernel is done with the
                            // chunk two back, whose slot is the chunk's `ring` after it. The sender
                            // reads that chunk here, and sends it from the head of this list's
                            // writes, which run a chunk ahead of the kernel's.
                            let mut write = Vec::new();
                            if streamed {
                                let total = subblocks * chunks;
                                let next = seen + s.ring - 2;
                                let to = |xy: (u8, u8), word: u32, n: u32| {
                                    [
                                        op::CREDIT,
                                        xy.0 as u32,
                                        xy.1 as u32,
                                        credit_word(word),
                                        n,
                                        0,
                                        0,
                                        0,
                                    ]
                                };
                                let freed = |c: usize| FREED + (c % s.ring) as u32;
                                // The chunks whose slots this list finds free: at the first, every
                                // slot but one.
                                let from = if seen == 0 { 0 } else { next };
                                if sends {
                                    for c in from..(next + 1).min(total) {
                                        use crate::tile_op::multicast::transfer;
                                        use tt_isa::dataflow::Action;
                                        let of = geometry(c);
                                        read.push(transfer(Action::Reserve));
                                        if !probe.skips(probe.no_read, c) {
                                            let at = slot(c);
                                            read.extend(match b_by_column {
                                                true => column_reads(b, of, at, slots.b),
                                                false => {
                                                    gather(record::GATHER_A_RESIDENT, of, at).into()
                                                }
                                            });
                                        }
                                        read.push(transfer(Action::Push));
                                        write.push(transfer(Action::Wait));
                                        let frees = ((c / s.ring + 1) * readers) as u32;
                                        write.push([
                                            op::WAIT_CREDIT,
                                            credit_word(freed(c)),
                                            frees,
                                            0,
                                            0,
                                            0,
                                            0,
                                            0,
                                        ]);
                                        let corners = tt_isa::dm::mcast_corners(corner, sender);
                                        // Its own tile alone is no multicast.
                                        let send = |to: u32, from: u32, len: u32| {
                                            (readers > 0).then_some([
                                                op::WRITE_L1_MCAST,
                                                corners,
                                                0,
                                                to,
                                                from,
                                                len,
                                                0,
                                                0,
                                            ])
                                        };
                                        let bytes = (of.1 * of.3) as u32 * slots.b as u32;
                                        let from = slot(c) as u32;
                                        let skew = MISROUTE
                                            .load(std::sync::atomic::Ordering::Relaxed)
                                            as u32
                                            * slots.b as u32;
                                        if !probe.skips(probe.no_data, c) {
                                            write.extend(send(from + skew, from, bytes));
                                        }
                                        // The credit settles the multicasts first: the count follows the data.
                                        write.push(to(me, READY, 1));
                                        write.extend(send(
                                            credit_word(READY),
                                            credit_word(READY),
                                            16,
                                        ));
                                        write.push(transfer(Action::Pop));
                                    }
                                } else {
                                    // The first ones too: a unit may come to the op after its
                                    // sender does.
                                    read.extend(
                                        (from..(next + 1).min(total))
                                            .map(|c| to(sender, freed(c), 1)),
                                    );
                                    read.push([
                                        op::WAIT_CREDIT,
                                        credit_word(READY),
                                        seen as u32 + 1,
                                        0,
                                        0,
                                        0,
                                        0,
                                        0,
                                    ]);
                                }
                            }
                            // The partner's slots are free as the op starts, then once the chunk
                            // that loaded from them is consumed: two chunks on, by the input
                            // stream's two batches.
                            if p > 0 && (seen == 0 || (q == 2 && n + 1 < subblocks)) {
                                let (x, y) = tiles[index(g, p - 1, r)];
                                read.push([
                                    op::CREDIT,
                                    x as u32,
                                    y as u32,
                                    credit_word(TAKEN),
                                    1,
                                    0,
                                    0,
                                    0,
                                ]);
                            }
                            if p > 0 && q == 0 {
                                read.push([
                                    op::WAIT_CREDIT,
                                    credit_word(SENT),
                                    n as u32 + 1,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                ]);
                            }
                            let last = q + 1 == chunks;
                            let end = p + 1 == s.parts;
                            if last && end && out == Out::Bfp8 {
                                // Slots no record names (`TensorRef::slot`): a write a tile.
                                write.extend((0..rows * cols).map(|t| {
                                    let to = c.tile(i0 + t / cols, j0 + t % cols);
                                    [
                                        op::WRITE,
                                        to.channel().index() as u32,
                                        0,
                                        (to.offset() + out_tile(out).data_offset()) as u32,
                                        (out_at
                                            + out_tile(out).data_offset()
                                            + t as u64 * TILE_SLOT)
                                            as u32,
                                        out_tile(out).data_bytes() as u32,
                                        0,
                                        0,
                                    ]
                                }));
                            } else if last && end {
                                write.push([
                                    record::SCATTER,
                                    (out_at + TILE_DATA) as u32,
                                    TILE_SLOT as u32,
                                    i0 as u32,
                                    rows as u32,
                                    j0 as u32,
                                    cols as u32,
                                    0,
                                ]);
                                write.extend(rc.encode());
                            } else if last {
                                let (x, y) = tiles[index(g, p + 1, r)];
                                write.push([
                                    op::WAIT_CREDIT,
                                    credit_word(TAKEN),
                                    n as u32 + 1,
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                ]);
                                let bytes = ((rows * cols) as u64 * TILE_SLOT) as u32;
                                let max = tt_isa::noc::niu::MAX_REQUEST_BYTES;
                                for off in (0..bytes).step_by(max as usize) {
                                    write.push([
                                        op::WRITE_L1,
                                        x as u32,
                                        y as u32,
                                        partial_at as u32 + off,
                                        out_at as u32 + off,
                                        (bytes - off).min(max),
                                        0,
                                        0,
                                    ]);
                                }
                                write.push([
                                    op::CREDIT,
                                    x as u32,
                                    y as u32,
                                    credit_word(SENT),
                                    1,
                                    0,
                                    0,
                                    0,
                                ]);
                            }
                            // The credit words back to zero, in the unit's last list.
                            if last && n + 1 == subblocks {
                                for (word, used) in [(SENT, p > 0), (TAKEN, !end)] {
                                    if used {
                                        let (x, y) = (me.0 as u32, me.1 as u32);
                                        let n = (subblocks as u32).wrapping_neg();
                                        write.push([
                                            op::CREDIT,
                                            x,
                                            y,
                                            credit_word(word),
                                            n,
                                            0,
                                            0,
                                            0,
                                        ]);
                                    }
                                }
                            }
                            if streamed && last && n + 1 == subblocks {
                                let total = seen + 1;
                                let mut words = vec![(READY, total)];
                                if sends {
                                    let chunks = |slot: usize| (total + s.ring - 1 - slot) / s.ring;
                                    words.extend(
                                        (0..s.ring)
                                            .map(|k| (FREED + k as u32, chunks(k) * readers)),
                                    );
                                }
                                write.extend(words.into_iter().filter(|w| w.1 > 0).map(
                                    |(word, n)| {
                                        let (x, y) = (me.0 as u32, me.1 as u32);
                                        [
                                            op::CREDIT,
                                            x,
                                            y,
                                            credit_word(word),
                                            (n as u32).wrapping_neg(),
                                            0,
                                            0,
                                            0,
                                        ]
                                    },
                                ));
                            }
                            if write.is_empty() {
                                write.push([op::WAIT, 0, 0, 0, 0, 0, 0, 0]);
                            }
                            if read.is_empty() {
                                read.push([op::WAIT, 0, 0, 0, 0, 0, 0, 0]);
                            }
                            let code = ChunkCode {
                                rows,
                                cols,
                                count,
                                a_at: chunk_a,
                                b_at: chunk_b,
                                laid: count,
                                b_by_column,
                                setup: q == 0 || !probe.no_setup,
                                first: (q == 0).then_some((p > 0).then_some(partial_at)),
                                last: last.then_some((if end { out } else { Out::Fp32 }, out_at)),
                            };
                            let mut batch = |what, read, kernel: Option<ChunkCode>, write| {
                                let (roles, loops) = match kernel {
                                    None => Default::default(),
                                    Some(code) => programs
                                        .entry(code)
                                        .or_insert_with(|| {
                                            let (roles, loops) =
                                                chunk_roles(&code, &sems, route, fidelity);
                                            (Arc::new(roles), Arc::new(loops))
                                        })
                                        .clone(),
                                };
                                job.push(Step::List {
                                    what,
                                    entries: read,
                                });
                                job.push(Step::Kernel {
                                    roles,
                                    init: init.clone(),
                                    mop: Box::new([None; 3]),
                                    loops,
                                    half: Some((batches % 2) as u8),
                                });
                                job.push(Step::List {
                                    what: "weight-stream write",
                                    entries: write,
                                });
                                batches += 1;
                            };
                            let what = if q == 0 { "weight-stream gather" } else { HELD };
                            let nothing = || vec![[op::WAIT, 0, 0, 0, 0, 0, 0, 0]];
                            if probe.cut && count > 1 {
                                let (one, down) = (count / 2, if b_by_column { 1 } else { cols });
                                let head = ChunkCode {
                                    count: one,
                                    last: None,
                                    ..code
                                };
                                let tail = ChunkCode {
                                    count: count - one,
                                    a_at: chunk_a + one as u64 * slots.a,
                                    b_at: chunk_b + (one * down) as u64 * slots.b,
                                    setup: !probe.no_setup,
                                    first: None,
                                    ..code
                                };
                                batch(what, read, Some(head), nothing());
                                batch(HELD, nothing(), Some(tail), write);
                            } else {
                                batch(what, read, Some(code), write);
                            }
                            for _ in 0..probe.empty {
                                batch(HELD, nothing(), None, nothing());
                            }
                            seen += 1;
                        }
                    }
                }
            }
        }
        jobs
    };
    BUILT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let desc = crate::graph::OpDesc::new("weight-stream matmul", [a, b], [&c]);
    Ok(Work { out: c, jobs, desc })
}
