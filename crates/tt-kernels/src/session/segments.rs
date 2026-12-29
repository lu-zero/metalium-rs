//! Cutting an op's steps into the segments a unit's command queues take ([`Segment`]).

use std::sync::Arc;

use tt_isa::isa::Instruction;

use super::linking::{admitted, execution_groups, Item};
use crate::runtime;
use crate::tensor::{Step, TensorError};

/// One mover list for one unit: list entries, the `KERNEL` entries among
/// them (whose generation is filled in when the list is started), and the
/// matmul programs those kernels run.
#[derive(Default)]
pub(super) struct Segment {
    pub(super) streaming: bool,
    /// What it is, for [`tensor::stats`]: its first step's.
    ///
    /// [`tensor::stats`]: crate::tensor::stats
    pub(super) what: &'static str,
    pub(super) entries: Vec<[u32; 8]>,
    /// Indices into `entries` of the `KERNEL` (or `LAUNCH`) entries.
    pub(super) kernels: Vec<usize>,
    /// `KERNEL_WAIT` entries: each one's index into `entries`, and the index
    /// into `kernels` of the launch it waits for (in the same list).
    pub(super) waits: Vec<(usize, usize)>,
    /// The programs of each `KERNEL` entry, in order.
    pub(super) kernel_roles: Vec<Arc<[Vec<Instruction>; 3]>>,
    /// Each kernel's block repeats, beside its roles: stored with its
    /// programs (`crate::code::Code::stored`).
    pub(super) kernel_loops: Vec<Arc<[Vec<crate::code::Loop>; 3]>>,
    /// Do its kernels run resident programs (`crate::program_cache`), each
    /// entry naming its own? Otherwise they all run the one program set the
    /// host stages in the fixed slots, `roles`.
    pub(super) resident: bool,
    /// Bytes of the distinct programs its kernels name, resident.
    pub(super) resident_bytes: u64,
    pub(super) roles: Option<Arc<[Vec<Instruction>; 3]>>,
    /// The semaphores those programs use, initialised as their kernel's setup
    /// would (`matmul::MatmulSemaphores::init`).
    pub(super) init: Vec<runtime::SemaphoreInit>,
    /// Its kernels' MOP configurations: one descriptor serves the list, so
    /// every kernel in it has the same (`tensor::Step::Kernel::mop`).
    pub(super) mop: [Option<tt_isa::frontend::mop::MopConfig>; 3],
    /// The block repeats of the programs a list of fixed-slot kernels shares
    /// (resident lists' kernels each carry their own, `kernel_loops`).
    pub(super) loops: Arc<[Vec<crate::code::Loop>; 3]>,
    /// How many of the op's steps it covers, for [`Session::steps_per_tile`].
    ///
    /// [`Session::steps_per_tile`]: super::Session::steps_per_tile
    pub(super) steps: u64,
}

/// Standalone transfers and control kernels, ordered on B's command queue.
pub(super) fn control_segments(steps: Vec<Step>) -> Vec<Segment> {
    let mut out = Vec::new();
    let mut cur = Segment::default();
    let mut after_list = false;
    for step in steps {
        match step {
            Step::List { what, entries } => {
                if !entries.is_empty() {
                    add_list(&mut cur, &mut out, what, &entries, after_list);
                    after_list = true;
                }
            }
            Step::Kernel {
                roles,
                init,
                mop,
                loops,
                ..
            } => {
                add_kernel(
                    &mut cur,
                    &mut out,
                    roles,
                    init,
                    *mop,
                    loops,
                    tt_isa::dm::op::KERNEL,
                );
                after_list = false;
            }
            Step::Transfer { .. } => {
                unreachable!("`streaming_segments` gives transfers packets of their own")
            }
        }
    }
    close_segment(&mut cur, &mut out);
    out
}

/// Consecutive standalone transfers (`Step::Transfer`) as shared packets
/// (`dm::op::PAIR`): B's section reserves a credit, reads a batch in and
/// pushes it; NC's waits for it, writes it out and pops it. No kernel runs, so
/// the packet has no `LAUNCH` and no `KERNEL_WAIT`; B's slot is reported done
/// when NC's last write is acknowledged, which is what orders a later list
/// after these transfers' writes.
///
/// Transfers of one depth share a packet while it has room (a batch is never
/// split). At depth two a drain waits, between transfers, for every batch
/// NC has yet to write out, since the next transfer's slots and reads may meet
/// what an earlier one wrote; at depth one the next reserve waits for that.
pub(super) fn transfer_segments(steps: Vec<Step>) -> Vec<Segment> {
    use tt_isa::dataflow::{Action, Release, Stream};
    use tt_isa::dm::{op, LIST_MAX};
    struct Packet {
        what: &'static str,
        depth: u16,
        reader: Vec<[u32; 8]>,
        writer: Vec<[u32; 8]>,
        sent: u32,
        steps: u64,
    }
    fn close(packet: Option<Packet>, out: &mut Vec<Segment>) {
        use tt_isa::dataflow::Action;
        let Some(mut p) = packet.filter(|p| p.sent > 0) else {
            return;
        };
        // The last batch's `Pop` frees nothing anyone waits for: the counters
        // restart with the next packet, and NC's list ends by waiting for its
        // writes (`run_entries`).
        if p.writer.last().is_some_and(|e| e[2] == Action::Pop.word()) {
            p.writer.pop();
        }
        let mut segment = Segment {
            streaming: true,
            what: p.what,
            steps: p.steps,
            ..Default::default()
        };
        segment.entries.push([
            op::PAIR,
            p.reader.len() as u32,
            p.writer.len() as u32,
            p.depth as u32,
            0,
            0,
            0,
            0,
        ]);
        segment.entries.extend(p.reader);
        segment.entries.extend(p.writer);
        out.push(segment);
    }
    let credit = |action: Action, depth: u16| {
        crate::channel::Channel::local(0, Stream::Transfer, depth).credit(action)
    };
    let mut out = Vec::new();
    let mut packet: Option<Packet> = None;
    for step in steps {
        let Step::Transfer {
            what,
            depth,
            batches,
        } = step
        else {
            unreachable!("only transfers reach here")
        };
        if packet.as_ref().is_some_and(|p| p.depth != depth) {
            close(packet.take(), &mut out);
        }
        let mut counted = false;
        for batch in batches {
            let (reads, writes) = (batch.read.len() + 2, batch.write.len() + 2);
            assert!(
                reads.max(writes) < LIST_MAX as usize / 2,
                "a transfer batch of {what} is too long for a packet"
            );
            // The header, both sides, a drain and a barrier trailer must fit.
            let fits = |p: &Packet| {
                2 + p.reader.len() + 1 + reads + p.writer.len() + writes <= LIST_MAX as usize
            };
            if packet.as_ref().is_some_and(|p| !fits(p)) {
                close(packet.take(), &mut out);
                counted = false;
            }
            let p = packet.get_or_insert_with(|| Packet {
                what,
                depth,
                reader: Vec::new(),
                writer: Vec::new(),
                sent: 0,
                steps: 0,
            });
            if !counted {
                p.steps += 1;
                counted = true;
                if depth > 1 && p.sent > 0 {
                    p.reader.push([
                        op::RELEASED,
                        p.sent,
                        Release::Transferred.word(),
                        0,
                        0,
                        0,
                        0,
                        0,
                    ]);
                }
            }
            // The counters start at zero with the packet, so the first `depth`
            // batches' reserves cannot wait: left out, each is 32 bytes less
            // through uncached PCIe writes on every tile.
            if p.sent >= depth as u32 {
                p.reader.push(credit(Action::Reserve, depth));
            }
            p.reader.extend(batch.read);
            p.reader.push(credit(Action::Push, depth));
            p.writer.push(credit(Action::Wait, depth));
            p.writer.extend(batch.write);
            p.writer.push(credit(Action::Pop, depth));
            p.sent += 1;
        }
    }
    close(packet, &mut out);
    out
}

/// Each `KERNEL` (or `LAUNCH`) entry of `seg` its generation, in order, and
/// each `KERNEL_WAIT` the generation of the launch it waits for.
pub(super) fn fill_generations(
    entries: &mut [[u32; 8]],
    seg: &Segment,
    generations: impl IntoIterator<Item = u32>,
) {
    let gens: Vec<u32> = generations.into_iter().collect();
    for (&at, &g) in seg.kernels.iter().zip(&gens) {
        entries[at][1] = g;
    }
    for &(at, k) in &seg.waits {
        entries[at][1] = gens[k];
    }
}

pub(super) fn capture_commands(
    entries: &[[u32; 8]],
    base: u32,
    mut retain: impl FnMut(u64),
) -> Result<Vec<[u32; 8]>, TensorError> {
    use tt_isa::dm::{op, record};
    let mut relative = Vec::with_capacity(entries.len());
    let mut index = 0;
    while index < entries.len() {
        let mut entry = entries[index];
        if entry[0] == op::LOOP {
            let (reps, delta_entries, body_len, gen_step) =
                tt_isa::dm::validate_loop(&entries[index..])
                    .map_err(|e| TensorError::Shape(format!("invalid LOOP record ({e})")))?;
            let total = 1 + delta_entries + body_len;
            relative.push(entry);
            relative.extend_from_slice(&entries[index + 1..index + 1 + delta_entries]);
            let body = &entries[index + 1 + delta_entries..index + total];
            let mut k = 0;
            while k < body_len {
                let mut be = body[k];
                let bn = record::len(be[0]).max(1);
                if matches!(be[0], op::KERNEL | op::LAUNCH | op::KERNEL_WAIT) {
                    be[1] = be[1].wrapping_sub(base);
                }
                if matches!(be[0], op::KERNEL | op::LAUNCH) {
                    for role in 0..3 {
                        let address = be[2 + 2 * role] as u64;
                        if address != 0 {
                            retain(address);
                        }
                    }
                }
                relative.push(be);
                relative.extend_from_slice(&body[k + 1..k + bn]);
                k += bn;
            }
            let _ = (reps, gen_step);
            index += total;
            continue;
        }
        let count = record::len(entry[0]);
        if index + count > entries.len() {
            return Err(TensorError::Shape(
                "truncated captured command record".into(),
            ));
        }
        if matches!(entry[0], op::KERNEL | op::LAUNCH | op::KERNEL_WAIT) {
            entry[1] = entry[1].wrapping_sub(base);
        }
        if matches!(entry[0], op::KERNEL | op::LAUNCH) {
            for role in 0..3 {
                let address = entry[2 + 2 * role] as u64;
                if address != 0 {
                    retain(address);
                }
            }
        }
        relative.push(entry);
        relative.extend_from_slice(&entries[index + 1..index + count]);
        index += count;
    }
    Ok(relative)
}

fn close_segment(cur: &mut Segment, out: &mut Vec<Segment>) {
    if !cur.entries.is_empty() {
        out.push(std::mem::take(cur));
    }
}

/// The L1 bytes a list touches, sorted and merged: what its reads write
/// (`gather`), or what its writes read -- from record headers, without
/// expanding them, and over-approximated where that is simpler (safe: a wider
/// footprint only waits more). `None` when an entry's footprint is not
/// modelled -- anything but GDDR moves, fills and the move records -- which
/// keeps a region's slot reuse waiting for NC's release.
fn l1_footprint(entries: &[[u32; 8]], gather: bool) -> Option<Vec<std::ops::Range<u64>>> {
    use tt_isa::dm::{op, record, Entry, Transform, TILE_SLOT};
    let slots = |at: u32, n: u64| at as u64..at as u64 + n * TILE_SLOT;
    let mut ranges = Vec::new();
    let mut index = 0;
    while index < entries.len() {
        let head = entries[index];
        if head[0] == op::LOOP {
            return None;
        }
        let count = record::len(head[0]);
        if count > 1 {
            entries.get(index..index + count)?;
            match head[0] {
                record::READ_RUN if gather => ranges.push(slots(head[3], head[2] as u64)),
                record::WRITE_RUN if !gather => ranges.push(slots(head[3], head[2] as u64)),
                record::GATHER if gather => {
                    let kt = record::gather_kt(head[1]) as u64;
                    // A resident `A` is not written: its slots hold what an earlier gather read.
                    // A packed operand's tiles are slots of its format in L1
                    // (`record::gather_a_format`, `record::gather_b_format`).
                    if head[1] & record::GATHER_A_RESIDENT == 0 {
                        let a = record::gather_a_tile_format(head[1])
                            .map_or(TILE_SLOT, |f| f.slot_bytes());
                        let at = head[2] as u64;
                        ranges.push(at..at + head[5] as u64 * kt * a);
                    }
                    // A resident `B` likewise (`record::GATHER_B_RESIDENT`: copied there).
                    if head[1] & record::GATHER_B_RESIDENT == 0 {
                        let b = record::gather_b_tile_format(head[1])
                            .map_or(TILE_SLOT, |f| f.slot_bytes());
                        let at = head[3] as u64;
                        ranges.push(at..at + kt * head[7] as u64 * b);
                    }
                }
                record::SCATTER if !gather => {
                    let outputs = head[4] as u64 * head[6] as u64;
                    let stride = (head[2] as u64).max(TILE_SLOT);
                    ranges.push(head[1] as u64..head[1] as u64 + outputs * stride);
                }
                _ => return None,
            }
        } else {
            match Entry::decode(u32::MAX, head).ok()? {
                Entry::Move {
                    descriptor,
                    transform,
                } if (descriptor.op == op::WRITE) != gather => {
                    let mut len = descriptor.range.len();
                    if transform != Transform::None {
                        len = len.max(TILE_SLOT);
                    }
                    ranges.push(descriptor.l1 as u64..descriptor.l1 as u64 + len);
                }
                Entry::Fill { dst, .. } if gather => ranges.push(slots(dst, 1)),
                // A copy from another tile lands where a read would (`tile_op::reuse`); a credit
                // and its wait touch one word of the credit words or a channel's, no slot.
                Entry::L1Read { to, len, .. } if gather => {
                    ranges.push(to as u64..to as u64 + len as u64)
                }
                Entry::Credit { .. } | Entry::WaitCredit { .. } => {}
                // A stream's credit touches its counters, no slot; a multicast sender's writes
                // read its own slots (`tile_op::multicast`).
                Entry::Buffer { .. } => {}
                Entry::L1Multicast { from, len, .. } if !gather => {
                    ranges.push(from as u64..from as u64 + len as u64)
                }
                _ => return None,
            }
        }
        index += count;
    }
    ranges.sort_by_key(|range| range.start);
    let mut merged: Vec<std::ops::Range<u64>> = Vec::with_capacity(ranges.len());
    for range in ranges {
        match merged.last_mut() {
            Some(last) if range.start <= last.end => last.end = last.end.max(range.end),
            _ => merged.push(range),
        }
    }
    Some(merged)
}

/// Whether two sorted, merged footprints share a byte (unknown ones do).
fn footprints_meet(
    a: &Option<Vec<std::ops::Range<u64>>>,
    b: &Option<Vec<std::ops::Range<u64>>>,
) -> bool {
    let (Some(a), Some(b)) = (a, b) else {
        return true;
    };
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if a[i].start < b[j].end && b[j].start < a[i].end {
            return true;
        }
        if a[i].end <= b[j].end {
            i += 1;
        } else {
            j += 1;
        }
    }
    false
}

pub(super) fn lead_with(seg: &mut Segment, entry: [u32; 8]) -> bool {
    if seg.entries.len() >= tt_isa::dm::LIST_MAX as usize {
        return false;
    }
    let packet = seg
        .entries
        .first()
        .is_some_and(|e| e[0] == tt_isa::dm::op::PAIR);
    let at = usize::from(packet);
    seg.entries.insert(at, entry);
    if packet {
        seg.entries[0][1] += 1;
    }
    for k in &mut seg.kernels {
        if *k >= at {
            *k += 1;
        }
    }
    for (w, _) in &mut seg.waits {
        if *w >= at {
            *w += 1;
        }
    }
    true
}

/// A list's transfer credits of `action` (`tile_op::multicast::transfer`).
fn transfer_credits(entries: &[[u32; 8]], action: tt_isa::dataflow::Action) -> usize {
    let credit = crate::tile_op::multicast::transfer(action);
    entries.iter().filter(|e| **e == credit).count()
}

type Footprint = Option<Vec<std::ops::Range<u64>>>;

/// What a streamed batch's lists touch in L1, for whether its gather may run before an earlier
/// batch's scatter is over.
///
/// A multicast sender's scatter starts with what it sends ahead of its results, up to its last
/// transfer pop, and sends it from the slots a later gather refills. The scatter as a whole is over
/// only once that batch's results are packed and written, long after the sends. But a gather's reads
/// that follow a transfer reserve run only once the transfer that many before it was popped, which
/// NC does with its writes acknowledged: those sends need no other wait.
pub(super) struct BatchTouch {
    /// The gather's reads before its first transfer reserve, all of them where it has none, and
    /// after it.
    gather: [Footprint; 2],
    /// The scatter's sends ahead, and the rest.
    scatter: [Footprint; 2],
    /// The transfers popped before the gather's first transfer reserve passes.
    popped: usize,
    /// The transfers up to this batch's last.
    sent: usize,
}

impl BatchTouch {
    /// Of a batch's lists, `None` where nothing asks what it touches, after `reserved` transfer
    /// reserves and `sent` pops in the batches before it.
    pub(super) fn of(
        gather: Option<&Vec<[u32; 8]>>,
        scatter: Option<&Vec<[u32; 8]>>,
        (reserved, sent): (usize, usize),
    ) -> Self {
        use crate::tile_op::multicast::{is_transfer_pop, transfer};
        let reserve = transfer(tt_isa::dataflow::Action::Reserve);
        let first = gather.and_then(|g| g.iter().position(|e| *e == reserve));
        let ahead = |s: &[[u32; 8]]| s.iter().rposition(is_transfer_pop).map_or(0, |p| p + 1);
        let split = |list: Option<&Vec<[u32; 8]>>, at: usize, gather: bool| {
            list.map_or([None, None], |l| {
                [&l[..at], &l[at..]].map(|part| l1_footprint(part, gather))
            })
        };
        Self {
            gather: split(gather, first.or(gather.map(Vec::len)).unwrap_or(0), true),
            scatter: split(scatter, scatter.map_or(0, |s| ahead(s)), false),
            popped: first.map_or(0, |_| (reserved + 1).saturating_sub(reserve[3] as usize)),
            sent: sent + scatter.map_or(0, |s| transfer_credits(s, tt_isa::dataflow::Action::Pop)),
        }
    }

    /// Whether this batch's gather must wait until NC has finished with `earlier`.
    pub(super) fn waits_for(&self, earlier: &Self) -> bool {
        let [before, after] = &self.gather;
        let [ahead, results] = &earlier.scatter;
        let guarded = earlier.sent <= self.popped;
        footprints_meet(before, results)
            || footprints_meet(after, results)
            || footprints_meet(before, ahead)
            || (!guarded && footprints_meet(after, ahead))
    }
}

/// A unit's steps as ownership regions and control lists, for a program cache
/// of `cache` bytes (`Session::limit_program_cache`).
pub(super) fn streaming_segments(
    steps: Vec<Step>,
    cache: u64,
) -> Result<Vec<Segment>, TensorError> {
    use crate::channel::Channel;
    use tt_isa::dataflow::{Action, Stream};
    use tt_isa::dm::op;
    let mut result = Vec::new();
    // Consecutive standalone transfers share one control list (and one queue
    // commit), as `control_segments` lays them out; consecutive `Transfer`s
    // share a packet (`transfer_segments`).
    let mut control = Vec::new();
    let mut transfers = Vec::new();
    let mut last_what = "";
    for item in execution_groups(steps, cache) {
        let blocks = match item {
            Item::Group(blocks) => blocks,
            Item::Step(Step::Kernel { roles, .. }) => {
                let reason = match roles
                    .iter()
                    .map(Vec::len)
                    .find(|&words| words > 0 && !admitted(words, cache))
                {
                    Some(words) => format!(
                        "a role program of {words} words exceeds half the {cache}-byte \
                         resident program cache"
                    ),
                    None => "it is not between a gather list and a scatter list".into(),
                };
                return Err(TensorError::Shape(format!(
                    "GDDR compute after `{last_what}` cannot form a resident \
                     gather/compute/scatter ownership region: {reason}"
                )));
            }
            Item::Step(step @ Step::Transfer { .. }) => {
                if !control.is_empty() {
                    result.extend(control_segments(std::mem::take(&mut control)));
                }
                if let Step::Transfer { what, .. } = &step {
                    last_what = what;
                }
                transfers.push(step);
                continue;
            }
            Item::Step(step) => {
                if !transfers.is_empty() {
                    result.extend(transfer_segments(std::mem::take(&mut transfers)));
                }
                if let Step::List { what, .. } = &step {
                    last_what = what;
                }
                control.push(step);
                continue;
            }
        };
        if !control.is_empty() {
            result.extend(control_segments(std::mem::take(&mut control)));
        }
        if !transfers.is_empty() {
            result.extend(transfer_segments(std::mem::take(&mut transfers)));
        }
        let capacity: u16 = if blocks[0].half.is_some() { 2 } else { 1 };
        let (input, output) = (
            Channel::local(0, Stream::Input, capacity),
            Channel::local(0, Stream::Output, capacity),
        );
        let mut segment = Segment {
            streaming: true,
            resident: true,
            ..Default::default()
        };
        let mut reader = vec![[op::LAUNCH, 0, 0, 0, 0, 0, 0, 0]];
        let mut sections = Vec::with_capacity(blocks.len());
        let depth = capacity as usize;
        // Only a gather at least `depth` batches in reuses a slot, against a
        // scatter at least `depth` batches before the end: a region of
        // `depth` batches or fewer (one block per unit, often) needs none.
        let batches = blocks.len();
        let mut touched = Vec::with_capacity(batches);
        let (mut reserved, mut sent) = (0, 0);
        for (index, block) in blocks.iter().enumerate() {
            let batch = BatchTouch::of(
                (index >= depth).then_some(&block.gather.1),
                (index + depth < batches).then_some(&block.scatter.1),
                (reserved, sent),
            );
            reserved += transfer_credits(&block.gather.1, Action::Reserve);
            sent += transfer_credits(&block.scatter.1, Action::Pop);
            touched.push(batch);
        }
        for (index, block) in blocks.into_iter().enumerate() {
            if segment.what.is_empty() {
                segment.what = block.gather.0;
            }
            last_what = block.scatter.0;
            segment.init = block.init;
            segment.mop = block.mop;
            segment.loops = block.loops.clone();
            segment.kernel_roles.push(block.roles);
            segment.kernel_loops.push(block.loops);
            // Before this batch's gather reuses its slot, the batch that last
            // used the slot must be packed: whatever L1 T2 wrote, it has
            // stopped. The staging layout keeps a gather off the outputs of
            // the batches since (the other half), but a batch up to that one
            // -- NC may lag `2 * depth - 1` behind, by the output credits --
            // must also be released if this gather lands on what its scatter
            // reads, as an unknown footprint is taken to. Disjoint, the gather
            // overlaps NC's writes. What a multicast sender's batch sends ahead of its
            // results, the transfer stream's reserve may already guard ([`BatchTouch`]).
            let reuse = (index + 1).saturating_sub(depth);
            let released = ((index + 1).saturating_sub(2 * depth)..reuse)
                .rev()
                .find(|&k| touched[index].waits_for(&touched[k]))
                .map_or(0, |k| k + 1);
            if released > 0 {
                reader.push([op::RELEASED, released as u32, 0, 0, 0, 0, 0, 0]);
            }
            if reuse > released {
                reader.push([op::RELEASED, reuse as u32, 1, 0, 0, 0, 0, 0]);
            }
            reader.push(input.credit(Action::Reserve));
            reader.extend(block.gather.1);
            reader.push(input.credit(Action::Push));
            // A planned capture keeps a list whose every write it dropped as a `WAIT`
            // (`Session::apply_plan`); NC's section only writes, and its credits keep the
            // batch's place.
            sections.push(
                block
                    .scatter
                    .1
                    .into_iter()
                    .filter(|e| *e != [op::WAIT, 0, 0, 0, 0, 0, 0, 0])
                    .collect(),
            );
            segment.steps += 3;
        }
        // A multicast sender's entries for a chunk (`tile_op::multicast`), up to its transfer
        // pop, run a chunk ahead of the results: strip `c + 1` goes out before NC waits for chunk
        // `c`'s output.
        let writer = crate::tile_op::multicast::writer_list(
            sections,
            output.credit(Action::Wait),
            output.credit(Action::Pop),
        );
        segment.roles = segment.kernel_roles.first().cloned();
        segment.kernels.push(1);
        segment.waits.push((reader.len() + 1, 0));
        reader.push([op::KERNEL_WAIT, 0, 0, 0, 0, 0, 0, 0]);
        segment.entries.push([
            op::PAIR,
            reader.len() as u32,
            writer.len() as u32,
            capacity as u32,
            0,
            0,
            0,
            0,
        ]);
        segment.entries.extend(reader);
        segment.entries.extend(writer);
        result.push(segment);
    }
    if !control.is_empty() {
        result.extend(control_segments(control));
    }
    if !transfers.is_empty() {
        result.extend(transfer_segments(transfers));
    }
    Ok(result)
}

/// One entry, or one whole op record (`tt_isa::dm::record`), which a list
/// never splits. A full list ends here; the mover waits for all of it before
/// it reports done, so the next list starts from a clean boundary.
fn push_entries(cur: &mut Segment, out: &mut Vec<Segment>, e: &[[u32; 8]]) {
    if cur.entries.len() + e.len() > tt_isa::dm::LIST_MAX as usize {
        close_segment(cur, out);
    }
    cur.entries.extend_from_slice(e);
}

/// A list step's entries into the current list, after a `WAIT` if
/// `wait_before` (the step before was a list too, whose slots these may reuse).
fn add_list(
    cur: &mut Segment,
    out: &mut Vec<Segment>,
    what: &'static str,
    entries: &[[u32; 8]],
    wait_before: bool,
) {
    use tt_isa::dm::op;
    if cur.what.is_empty() {
        cur.what = what;
    }
    if wait_before && !cur.entries.is_empty() {
        push_entries(cur, out, &[[op::WAIT, 0, 0, 0, 0, 0, 0, 0]]);
    }
    let mut i = 0;
    while i < entries.len() {
        let n = tt_isa::dm::record::len(entries[i][0]).min(entries.len() - i);
        push_entries(cur, out, &entries[i..i + n]);
        i += n;
        if cur.what.is_empty() {
            // A list that spilled into a new segment.
            cur.what = what;
        }
    }
    cur.steps += 1;
}

/// A kernel step as a `KERNEL` (or `LAUNCH`) placeholder in the current list,
/// closing it first if the kernel cannot join: one whose semaphores start
/// differently (a list's kernels share one setup), and -- since the fixed
/// slots hold one kernel at a time -- one whose programs differ from the
/// list's, unless every program involved is resident (`crate::program_cache`)
/// and together they fit the cache.
fn add_kernel(
    cur: &mut Segment,
    out: &mut Vec<Segment>,
    roles: Arc<[Vec<Instruction>; 3]>,
    init: Vec<runtime::SemaphoreInit>,
    mop: [Option<tt_isa::frontend::mop::MopConfig>; 3],
    loops: Arc<[Vec<crate::code::Loop>; 3]>,
    op_code: u32,
) {
    use tt_isa::dm::LIST_MAX;
    let resident = roles
        .iter()
        .all(|p| p.is_empty() || crate::program_cache::admitted(p.len()));
    let bytes: u64 = roles.iter().map(|p| p.len() as u64 * 4).sum();
    let seen = cur.kernel_roles.iter().any(|r| Arc::ptr_eq(r, &roles));
    let same_init = cur.init.is_empty() || cur.init == init;
    let fits = if resident {
        (cur.kernels.is_empty() || cur.resident)
            && (seen || cur.resident_bytes + bytes <= tt_isa::l1::PROGRAM_CACHE.len())
    } else {
        (cur.kernels.is_empty() || !cur.resident)
            && cur.roles.as_ref().is_none_or(|r| {
                Arc::ptr_eq(r, &roles)
                    || r.iter().zip(roles.iter()).all(|(a, b)| {
                        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.word() == y.word())
                    })
            })
    };
    let same_mop = cur.kernels.is_empty() || cur.mop == mop;
    // Resident programs carry their loops; fixed-slot kernels share one
    // program, so one table.
    let same_loops = resident || cur.kernels.is_empty() || cur.loops == loops;
    if !same_init || !same_mop || !same_loops || !fits || cur.entries.len() == LIST_MAX as usize {
        close_segment(cur, out);
    }
    cur.mop = mop;
    cur.loops = loops.clone();
    cur.resident = resident;
    if resident && !seen {
        cur.resident_bytes += bytes;
    }
    cur.kernel_roles.push(roles.clone());
    cur.kernel_loops.push(loops);
    if cur.what.is_empty() {
        cur.what = "matmul";
    }
    cur.roles = Some(roles);
    cur.init = init;
    cur.kernels.push(cur.entries.len());
    cur.entries.push([op_code, 0, 0, 0, 0, 0, 0, 0]);
    cur.steps += 1;
}
