//! The whole boundary as one op, its units linked by credits.

use std::sync::Arc;

use tt_isa::dataflow::Action;
use tt_isa::dm::{self, credit_word, op, record, TILE_SLOT};

use super::programs::{inverse_code, inverse_code_halves, HALF_BYTES, HALF_ROWS};
use super::{error, part_reads, part_tiles, parts_input, takes, Entries, Made, Pass};
use crate::l1::{Placed, Requirements};
use crate::sfpu::kernel::{self as sk, Formats, Input, Out};
use crate::sfpu::reduce;
use crate::tensor::{self, DramAlloc, DramTensor, Elem, Job, Result, Step, Work};
use crate::tile_op::multicast::transfer;

/// Tile rows a unit's parts of a linked op take, at most: one of [`ready_word`]'s credit words each.
pub(super) const ROWS_A_UNIT: usize = 4;

/// The credit word tile row `i` of a unit's counts its inverses in.
pub(super) fn ready_word(i: usize) -> u32 {
    use crate::tile_op::reuse::{FREED, READY, READY_B};
    credit_word([READY, FREED[0], FREED[1], READY_B][i])
}

/// Hubs a norm has where the sums are sent to them: each half of a tile's rows ([`HALF_ROWS`]) its
/// own.
pub(super) const HALVES: usize = 2;

/// The credit word a unit of one row learns in that the first norm's hub of `half` has started the
/// op, and the one it counts that half's inverses in: [`ready_word`]s of rows it has not.
pub(super) fn half_words(half: usize) -> [u32; 2] {
    [ready_word(2 * half + 1), ready_word(2 * half)]
}

/// A rectangle of tiles by its corners ([`crate::residency::rectangles`]).
type Rect = ((u8, u8), (u8, u8));

/// `len` bytes of this unit's L1 at `from` to `to` on every tile of `rects`.
fn multicast(rects: &[Rect], to: u32, from: u32, len: u32, acks: u32) -> Vec<[u32; 8]> {
    let one = |&(s, e): &Rect| {
        let corners = dm::mcast_corners(s, e);
        [op::WRITE_L1_MCAST, corners, 0, to, from, len, acks, 0]
    };
    rects.iter().map(one).collect()
}

/// The credit words a row's hub counts its parts' sums of squares in, the first norm's and the
/// second's.
pub(super) fn squares_word(norm: usize) -> u32 {
    credit_word(crate::tile_op::reuse::FREED_B[norm])
}

/// The tile rows each group of `parts` units takes, where `units` make a group at least: as many
/// groups as they make, their rows even. Unit `g parts + p` runs part `p` of group `g`'s rows.
pub(super) fn deal(rows: usize, parts: usize, units: usize) -> Option<Vec<std::ops::Range<usize>>> {
    let groups = (units / parts.max(1)).min(rows);
    if parts < 2 || groups == 0 {
        return None;
    }
    let (each, over) = (rows / groups, rows % groups);
    let most = rows.div_ceil(groups);
    (most <= ROWS_A_UNIT.min(parts)).then(|| {
        let at = |g: usize| g * each + g.min(over);
        (0..groups).map(|g| at(g)..at(g + 1)).collect()
    })
}

/// The stream's sum and norms as one op ([`linked`]) to run on `units` units: its first result with
/// its jobs, and its second.
pub(crate) struct Linked {
    pub work: Work,
    pub normed: Option<DramTensor>,
    pub units: usize,
}

/// What [`linked`] reads: the parts, the first norm's scale and epsilon, the stream, and the second
/// norm's scale, epsilon and result.
pub(crate) struct Stream<'a> {
    pub parts: [&'a DramTensor; 2],
    pub scale: (&'a DramTensor, f32),
    pub x: &'a DramTensor,
    pub then: Option<(&'a DramTensor, f32, Elem)>,
    /// Where a BF16 second result of a few rows is written again stacked (`tensor::stack_rows`).
    pub stack: Option<&'a DramTensor>,
}

/// `y = x + norm(a + b) g`, and `n = norm(y) h`, as one op whose units hand each other the sums of
/// squares and the inverses: the five passes' programs over the same parts, so their bits, with what
/// stays on a unit left in its L1. `None` where a row's parts outnumber the units of `tiles`, a unit
/// would take more rows than [`ROWS_A_UNIT`], or L1 or a unit's list has no room: the passes, an op
/// each, run then.
///
/// A unit runs part `p` of each tile row `i` of its group: every row's sum, then every row's `y`,
/// then every row's `n`. A row's **hub** for a norm is one of the group's units, another each row
/// and norm:
///
/// - A part's sum of squares is packed past its tiles; RISCV NC credits the hub's
///   [`squares_word`]. The hub, once it has counted every part, copies their sums
///   ([`op::READ_L1`]), and makes the inverse. A part does not finish before that inverse reaches
///   it, so its sum is there until it is read.
/// - The hub's NC multicasts the inverse to the slot before each part's next operand, then raises
///   the row's [`ready_word`] on each: to 1 for the first norm's and 2 for the second's. Every
///   unit it writes to has started the op and is done with that slot, having sent the sum the
///   inverse is of.
///
/// **Where every group has one row** (a step's, up to two tile rows of a wide stream), a norm has two
/// hubs, one for each half of the tile's rows ([`half_words`]). A part sends each its half of the sum
/// of squares, two parts' halves a tile there, once the hub has told that it has started the op; the
/// hub makes half the inverse in a slot of its own and multicasts that. What a hub adds up is then
/// half as many tiles of half as many rows, in the same order, so the same bits.
///
/// A sum waits for nothing, a row's inverse for its sums, and its next pass for that inverse, in the
/// order each unit runs them, so the waits cannot cycle. Each unit leaves its words at zero.
///
/// **In L1**, a run of `n` tiles has two strips of `n + 2` slots. The first is the inverse, `a` and
/// then `s` in its place, and the sum of squares; then `n`. The second the inverse, `x` and then
/// `y`, and its sum of squares.
pub(crate) fn linked(
    alloc: &mut DramAlloc,
    stream: &Stream<'_>,
    tiles: &[(u8, u8)],
) -> Result<Option<Linked>> {
    let Stream {
        parts: [a, b],
        scale: (scale, eps),
        x,
        then,
        stack,
    } = *stream;
    let (rows, cols) = (x.rows, x.cols);
    let shape = |t: &DramTensor| [t.rows, t.cols];
    let scales = [Some(scale), then.map(|t| t.0)];
    let sound = takes(cols)
        && rows > 0
        && [a, b].iter().all(|t| shape(t) == [rows, cols])
        && scales.iter().flatten().all(|g| shape(g) == [32, cols]);
    if !sound {
        return Err(error(format!(
            "[{rows}, {cols}] with parts {:?} and scales {:?}",
            [a, b].map(shape),
            scales.map(|g| g.map(shape))
        )));
    }
    let input = parts_input(a.elem)?;
    b.expect("a stream's part", a.elem)?;
    for t in scales.into_iter().flatten().chain([x]) {
        t.expect("a stream", Elem::F32)?;
    }
    let (rt, ct, widest) = (rows.div_ceil(32), cols / 32, part_tiles(rows, cols));
    let parts = ct.div_ceil(widest);
    let Some(groups) = deal(rt, parts, tiles.len()) else {
        return Ok(None);
    };
    let most = groups.iter().map(|g| g.len()).max().unwrap_or(0);
    let norms = 1 + usize::from(then.is_some());
    // Each row's hubs, by the row's place in its group: one unit twice only where the rows'
    // hubs outnumber the units, their two norms' sums then in slots of their own. A row alone in its
    // group has two hubs as well: with both on one unit, its slots reached into where the product
    // after it reads its weights ahead (Muse Glimmer's step, card 0, `1798053059`: `gate|up` 351 us,
    // its units under this op reading nothing ahead).
    let hub = |norm: usize, i: usize| (norm * most + i) % parts;
    let sent = most == 1 && parts >= HALVES * norms;
    let hub_strips = if norms * most > parts { norms } else { 1 };
    // The slots of a hub's sums: two parts' halves a tile where they are sent.
    let gathered = if sent { parts.div_ceil(2) } else { parts };

    let strip = widest + 2;
    let align = tt_isa::dram::ALIGN;
    let mut req = Requirements::new(1);
    let mut scratch = |name, slots: usize| {
        req.scratch(name, slots as u64 * TILE_SLOT, align, 0..1);
    };
    scratch("stream sums", most * strip);
    scratch("stream results", most * strip);
    scratch("stream scale", strip);
    if then.is_some() {
        scratch("stream next scale", strip);
    }
    // The second part waits where the row's stream comes later. A unit reads its first row's stream
    // once its last but one sum is done (two chunks deep): a unit of one row reads it under that
    // row's sum, so where any unit has one row, the first's second part is apart.
    let apart = groups.iter().any(|g| g.len() == 1);
    if apart {
        scratch("stream second part", strip);
    }
    scratch("stream squares", hub_strips * gathered);
    if sent {
        scratch("stream inverse", 1);
    }
    req.semaphore("stream unpacked", 0, 0..1);
    req.semaphore("stream free", 1, 0..1);
    req.semaphore("stream computed", 0, 0..1);
    req.semaphore("stream packed", 1, 0..1);
    let req = Arc::new(req);
    let Ok(plan) = req.plan(crate::l1::arena()) else {
        return Ok(None);
    };
    let l1 = Placed::new(req, plan, 0);
    let init = l1.semaphore_init();
    let sems = sk::SfpuSemaphores {
        unpacked: l1.semaphore("stream unpacked"),
        computed: l1.semaphore("stream computed"),
        free: l1.semaphore("stream free"),
    };
    let slot = |base: u64, n: usize| base + n as u64 * TILE_SLOT;
    let sums_at = |i: usize| slot(l1.addr("stream sums"), i * strip);
    let results_at = |i: usize| slot(l1.addr("stream results"), i * strip);
    let scale_at = l1.addr("stream scale");
    let second_at = |i: usize| match i {
        0 if apart => l1.addr("stream second part"),
        _ => results_at(i),
    };
    let squares_at = |norm: usize| {
        slot(
            l1.addr("stream squares"),
            if hub_strips > 1 { norm * gathered } else { 0 },
        )
    };

    let out = then.map(|t| t.2);
    let formats = |pass: Pass| -> Result<Formats> {
        Ok(Formats {
            input: match pass {
                Pass::Sum => input,
                _ => Input::Fp32,
            },
            out: match (pass, out) {
                (Pass::Scale { bf16: true }, _) => match tensor::bf16_result() {
                    Out::Bf16 | Out::Bf16Unrounded => Out::Bf16Unrounded,
                    as_fp32 => as_fp32,
                },
                (Pass::Scale { .. }, Some(e)) if e != Elem::F32 => {
                    return Err(error("a result neither F32 nor BF16"))
                }
                _ => Out::Fp32,
            },
        })
    };
    let last = Pass::Scale {
        bf16: out == Some(Elem::BF16),
    };
    let normed_elem = match formats(last)?.out {
        Out::Bf16Unrounded => Elem::BF16,
        _ => Elem::F32,
    };
    let add = Pass::Add {
        squares: then.is_some(),
    };
    // A program a pass, a row of a unit's, a length of run and rows held.
    let mut made: std::collections::BTreeMap<(usize, usize, usize, u32), Made> = Default::default();
    let mut pass = |which: usize, i: usize, n: usize, live: u32| -> Result<Made> {
        if let Some(m) = made.get(&(which, i, n, live)) {
            return Ok(m.clone());
        }
        let (pass, a_at, b_at, c_at, out_at) = match which {
            0 => {
                let at = slot(sums_at(i), 1);
                (Pass::Sum, at, slot(second_at(i), 1), None, at)
            }
            1 => {
                let at = results_at(i);
                (add, sums_at(i), scale_at, Some(at), at)
            }
            _ => {
                let h = l1.addr("stream next scale");
                (last, results_at(i), h, None, sums_at(i))
            }
        };
        let [head, tail] = pass.ends().map(usize::from);
        let layout = sk::Layout {
            tiles: head + n + tail,
            a_at,
            b_at: Some(b_at),
            b_once: false,
            b_per: None,
            c_at,
            out_at,
            sems,
            init: init.clone(),
        };
        let formats = formats(pass)?;
        let (roles, loops) = [live, 32]
            .into_iter()
            .find_map(|r| sk::roles_staged(&layout, pass.operands(), &pass.math(n, r), formats))
            .ok_or_else(|| error(format!("a pass over {n} tiles has no program")))?;
        let m: Made = (Arc::new(roles), Arc::new(loops));
        made.insert((which, i, n, live), m.clone());
        Ok(m)
    };
    let mut inverses: std::collections::BTreeMap<(usize, usize, u32), Made> = Default::default();
    let mut inverse = |norm: usize, i: usize, live: u32| -> Made {
        let eps = [Some(eps), then.map(|t| t.1)][norm].expect("a norm's epsilon");
        let make = || {
            let layout = reduce::Layout {
                outputs: 1,
                per: gathered,
                in_at: squares_at(norm),
                out_at: match sent {
                    true => l1.addr("stream inverse"),
                    false => [sums_at(i), results_at(i)][norm],
                },
                sems: reduce::ReduceSemaphores {
                    unpacked: sems.unpacked,
                    consumed: sems.free,
                    computed: sems.computed,
                    packed: l1.semaphore("stream packed"),
                },
                init: init.clone(),
            };
            let of = |rows: u32| {
                let (sums, fin) = match sent {
                    true => inverse_code_halves(parts, cols, eps, rows),
                    false => inverse_code(parts, cols, eps, rows),
                };
                reduce::roles_code(&layout, &sums, &fin)
            };
            // Written out over a few rows' groups, a program can outgrow its slot
            // ([`tensor::statistic_jobs`]).
            let max = tt_isa::mailbox::PROGRAM_MAX as usize;
            let limited = of(live);
            let (roles, loops) = match limited.0.iter().all(|p| p.len() <= max) {
                true => limited,
                false if sent => of(HALF_ROWS),
                false => of(32),
            };
            (Arc::new(roles), Arc::new(loops))
        };
        let made = inverses.entry((norm, i, live)).or_insert_with(make);
        made.clone()
    };

    let y = DramTensor::alloc_elem(alloc, rows, cols, Elem::F32)?;
    let normed = match then.map(|_| DramTensor::alloc_elem(alloc, rows, cols, normed_elem)) {
        Some(Err(e)) => {
            return Err(e);
        }
        Some(Ok(n)) => Some(n),
        None => None,
    };
    let run = |t: &DramTensor, op: u32, at: usize, n: usize, slot: u64| {
        let r = t.tensor_ref().encode();
        let ct = if op == record::READ_RUN { ct as u32 } else { 0 };
        let head = [op, at as u32, n as u32, slot as u32, 0, ct, 0, 0];
        [head, r[0], r[1]]
    };
    let credit = |to: usize, word: u32, by: u32| {
        let (x, y) = tiles[to];
        [op::CREDIT, x as u32, y as u32, word, by, 0, 0, 0]
    };
    let wait = |word: u32, count: usize| [op::WAIT_CREDIT, word, count as u32, 0, 0, 0, 0, 0];
    let jobs = (|| -> Result<Vec<Job>> {
        let mut jobs = Vec::with_capacity(groups.len() * parts);
        for (g, group) in groups.iter().enumerate() {
            let unit = |p: usize| g * parts + p;
            let live = |i: usize| (rows - 32 * (group.start + i)).min(32) as u32;
            // The rows of each half of a group's one row of tiles, a hub each.
            let halves: Vec<u32> = match sent {
                true => (0..live(0))
                    .step_by(HALF_ROWS as usize)
                    .map(|at| (live(0) - at).min(HALF_ROWS))
                    .collect(),
                false => Vec::new(),
            };
            let half_hub = |norm: usize, half: usize| HALVES * norm + half;
            // Tiles of part `p`.
            let long = |p: usize| widest.min(ct - p * widest);
            for p in 0..parts {
                let (u, n, first) = (unit(p), long(p), p * widest);
                let mut job: Job = Vec::new();
                let mut chunk = |reads, (roles, loops): Made, writes| {
                    let half = Some((job.len() / 3 % 2) as u8);
                    job.extend([
                        Step::List {
                            what: "stream gather",
                            entries: reads,
                        },
                        Step::Kernel {
                            roles,
                            init: init.clone(),
                            mop: Box::new([None; 3]),
                            loops,
                            half,
                        },
                        Step::List {
                            what: "stream scatter",
                            entries: writes,
                        },
                    ]);
                };
                // The group's other units, as rectangles.
                let others = || {
                    let others = (0..parts).filter(|&q| q != p).map(|q| tiles[unit(q)]);
                    crate::residency::rectangles(&others.collect::<Vec<_>>())
                };
                // The inverse of row `i` for a norm, where this unit makes it, and what it reads
                // `ahead` of waiting for it.
                let mut invert =
                    |norm: usize,
                     ahead: &mut Entries,
                     chunk: &mut dyn FnMut(Entries, Made, Entries)| {
                        // Half a tile of the inverse, to its place on every unit of the group.
                        for (half, &rows) in halves.iter().enumerate() {
                            if half_hub(norm, half) != p {
                                continue;
                            }
                            let mut reads = std::mem::take(ahead);
                            reads.push(wait(squares_word(norm), parts));
                            let from = (l1.addr("stream inverse") + dm::TILE_DATA) as u32;
                            let to = [sums_at(0), results_at(0)][norm] + dm::TILE_DATA;
                            let to = (to + half as u64 * HALF_BYTES) as u32;
                            let (others, len) = (others(), HALF_BYTES as u32);
                            let [_, ready] = half_words(half);
                            let mut writes =
                                multicast(&others, to + skew(), from, len, dm::MCAST_RUN_ACKS);
                            let (x, y) = tiles[u];
                            writes.push([op::WRITE_L1, x as u32, y as u32, to, from, len, 0, 0]);
                            writes.push(credit(u, ready, 1));
                            writes.extend(multicast(&others, ready, ready, 16, 0));
                            chunk(reads, inverse(norm, 0, rows), writes);
                        }
                        for i in (0..group.len()).filter(|&i| !sent && hub(norm, i) == p) {
                            let from = [sums_at(i), results_at(i)][norm];
                            let mut reads = std::mem::take(ahead);
                            reads.push(wait(squares_word(norm), parts));
                            reads.extend((0..parts).map(|q| {
                                let (x, y) = tiles[unit(q)];
                                let from = slot(from, 1 + long(q)) as u32;
                                let to = slot(squares_at(norm), q) as u32;
                                let len = TILE_SLOT as u32;
                                [op::READ_L1, x as u32, y as u32, from, to, len, 0, 0]
                            }));
                            let (others, ready) = (others(), ready_word(i));
                            let (at, len) = (from as u32, TILE_SLOT as u32);
                            let mut writes =
                                multicast(&others, at + skew(), at, len, dm::MCAST_RUN_ACKS);
                            writes.push(credit(u, ready, 1));
                            writes.extend(multicast(&others, ready, ready, 16, 0));
                            chunk(reads, inverse(norm, i, live(i)), writes);
                        }
                    };
                let at = |i: usize| (group.start + i) * ct + first;
                // Row `i`'s sum of squares to its hub, before a credit of it.
                let send = |norm: usize, i: usize| -> Entries {
                    if !sent {
                        return vec![credit(unit(hub(norm, i)), squares_word(norm), 1)];
                    }
                    let own = slot([sums_at(i), results_at(i)][norm], 1 + n) + dm::TILE_DATA;
                    let at = slot(squares_at(norm), p / 2) + dm::TILE_DATA;
                    let at = (at + (p % 2) as u64 * HALF_BYTES) as u32;
                    // Every half's write before the credits, each of which waits for them all.
                    let (mut writes, mut credits) = (Vec::new(), Vec::new());
                    for half in 0..halves.len() {
                        let to = unit(half_hub(norm, half));
                        if norm == 0 && u != to {
                            writes.push(wait(half_words(half)[0], 1));
                        }
                        let from = (own + half as u64 * HALF_BYTES) as u32;
                        let ((x, y), len) = (tiles[to], HALF_BYTES as u32);
                        writes.push([op::WRITE_L1, x as u32, y as u32, at, from, len, 0, 0]);
                        credits.push(credit(to, squares_word(norm), 1));
                    }
                    writes.extend(credits);
                    writes
                };
                for i in 0..group.len() {
                    let mut reads = Vec::new();
                    reads.extend(part_reads(a, at(i), n, slot(sums_at(i), 1)));
                    reads.extend(part_reads(b, at(i), n, slot(second_at(i), 1)));
                    let mut writes = send(0, i);
                    if let Some(half) = (0..halves.len()).find(|&h| half_hub(0, h) == p) {
                        // The group told that this unit's slots are the op's, ahead of the
                        // chunk's results (`multicast::writer_list`).
                        reads.splice(0..0, [Action::Reserve, Action::Push].map(transfer));
                        let [word, _] = half_words(half);
                        let mut open = vec![transfer(Action::Wait), credit(u, word, 1)];
                        open.extend(multicast(&others(), word, word, 16, 0));
                        open.push(transfer(Action::Pop));
                        writes.splice(0..0, open);
                    }
                    chunk(reads, pass(0, i, n, live(i))?, writes);
                }
                // Waits for row `i`'s first `count` norms' inverses, whole.
                let inverses_ready = |i: usize, count: usize| -> Entries {
                    match sent {
                        true => (0..halves.len())
                            .map(|half| wait(half_words(half)[1], count))
                            .collect(),
                        false => vec![wait(ready_word(i), count)],
                    }
                };
                // The first row's stream and the scale, read before this unit waits for anything.
                let mut ahead = Vec::new();
                ahead.extend(run(x, record::READ_RUN, at(0), n, slot(results_at(0), 1)));
                ahead.extend(run(scale, record::READ_RUN, first, n, slot(scale_at, 1)));
                invert(0, &mut ahead, &mut chunk);
                for i in 0..group.len() {
                    let mut reads = std::mem::take(&mut ahead);
                    if i > 0 {
                        reads.extend(run(x, record::READ_RUN, at(i), n, slot(results_at(i), 1)));
                    }
                    reads.extend(inverses_ready(i, 1));
                    let mut writes = Vec::new();
                    if then.is_some() {
                        writes = send(1, i);
                    }
                    writes.extend(run(&y, record::WRITE_RUN, at(i), n, slot(results_at(i), 1)));
                    chunk(reads, pass(1, i, n, live(i))?, writes);
                }
                if let (Some((h, ..)), Some(normed)) = (then, normed.as_ref()) {
                    let to = slot(l1.addr("stream next scale"), 1);
                    ahead.extend(run(h, record::READ_RUN, first, n, to));
                    invert(1, &mut ahead, &mut chunk);
                    for i in 0..group.len() {
                        let mut reads = std::mem::take(&mut ahead);
                        reads.extend(inverses_ready(i, 2));
                        let from = slot(sums_at(i), 1);
                        let mut writes = run(normed, record::WRITE_RUN, at(i), n, from).to_vec();
                        if let (Some(stack), Some(height)) = (stack, tensor::stack_height(rows)) {
                            let from = from + tt_isa::dm::TILE_DATA;
                            let tiles = first..first + n;
                            writes.extend(tensor::stack_writes(
                                stack, height, tiles, from, TILE_SLOT,
                            ));
                        }
                        chunk(reads, pass(2, i, n, live(i))?, writes);
                    }
                }
                // Its words back at zero, each after its last wait on it.
                let back = |by: usize| (by as u32).wrapping_neg();
                let mut restore: Vec<[u32; 8]> = Vec::new();
                if sent {
                    for half in 0..halves.len() {
                        let [open, ready] = half_words(half);
                        restore.extend([credit(u, ready, back(norms)), credit(u, open, back(1))]);
                    }
                } else {
                    restore.extend((0..group.len()).map(|i| credit(u, ready_word(i), back(norms))));
                }
                for norm in 0..norms {
                    let hub = match sent {
                        true => (0..halves.len()).any(|half| half_hub(norm, half) == p),
                        false => (0..group.len()).any(|i| hub(norm, i) == p),
                    };
                    if hub {
                        restore.push(credit(u, squares_word(norm), back(parts)));
                    }
                }
                let Some(Step::List { entries, .. }) = job.last_mut() else {
                    unreachable!("a chunk ends with its writes")
                };
                entries.extend(restore);
                jobs.push(job);
            }
        }
        Ok(jobs)
    })();
    let jobs = match jobs {
        Ok(jobs) if jobs.iter().all(one_list) => jobs,
        made => {
            return made.map(|_| None);
        }
    };
    let reads = [a, b, x].into_iter().chain(scales.into_iter().flatten());
    let writes = std::iter::once(&y).chain(&normed).chain(stack);
    let desc = crate::graph::OpDesc::new("stream sum norms", reads, writes);
    let units = jobs.len();
    LINKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(Some(Linked {
        work: Work { out: y, jobs, desc },
        normed,
        units,
    }))
}

/// Whether `job` is one list whatever a planned capture makes of it, as jobs of different chunk
/// counts must be (`session::linked_groups`): a run whose tensor is resident an entry a tile.
fn one_list(job: &Job) -> bool {
    let mut most = crate::session::LINKED_LIST + job.len() / 3 * crate::session::LINKED_CHUNK;
    for step in job {
        let Step::List { entries, .. } = step else {
            continue;
        };
        let mut i = 0;
        while let Some(e) = entries.get(i) {
            let len = record::len(e[0]).max(1);
            let moves = if record::is_record(e[0]) { e[2] } else { 1 };
            most += len.max(moves as usize);
            i += len;
        }
    }
    most <= dm::LIST_MAX as usize && job.len() / 3 <= crate::session::GROUP_MAX
}

/// Ops made by [`linked`] in this process: what a gate reads to know which way a stream went.
static LINKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many streams this process has summed and normed as one op.
pub fn linked_ops() -> u64 {
    LINKED.load(std::sync::atomic::Ordering::Relaxed)
}

/// A gate's negative control: each inverse is sent 16 bytes past where its readers take it.
static MISROUTE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether [`linked`]'s inverses land 16 bytes past their slots on every unit but the one that made
/// them (a gate's negative control: the results must then differ). Read as an op is built.
#[doc(hidden)]
pub fn probe_misroute(on: bool) {
    MISROUTE.store(on, std::sync::atomic::Ordering::Relaxed);
}

fn skew() -> u32 {
    16 * u32::from(MISROUTE.load(std::sync::atomic::Ordering::Relaxed))
}
