//! An op's bytes by where they moved, counted from its entries, and which addresses it touched.

use std::collections::BTreeMap;

use tt_isa::dm::op;

use super::attribute::TIMED;
use super::{entries, mover, replays};

/// What one captured op moves through GDDR, summed over its units: counted from its entries when
/// the trace is stored, with records expanded as the movers expand them. Bytes are requested
/// lengths; host entries are not counted, and L1-to-L1 entries only in [`OpBytes::l1`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OpBytes {
    /// Bytes read from GDDR.
    pub read: u64,
    /// Bytes written to GDDR.
    pub write: u64,
    /// Read entries: the mover's cost is per entry as much as per byte.
    pub reads: u64,
    /// Write entries.
    pub writes: u64,
    /// Of `read`, what `GATHER`s read into their `A` operand's slots (a product's activation).
    pub a: u64,
    /// Of `read`, what `GATHER`s read into their `B` operand's slots (its weights, or a cache).
    pub b: u64,
    /// Of `read`, what lists read ahead of the op, under the ops before it: an idle unit's
    /// `PREFETCH` list, a busy unit's `BUSY_PREFETCH` (`trace::OpRecord::ahead`). Not moved in
    /// the op's own span.
    pub ahead: u64,
    /// Of `read`, the bytes by GDDR channel and the NoC #0 endpoint (port) the read goes to, as
    /// the mover maps its rotation (`DramChannel::port_for`): where an op's reads land
    /// (`docs/guide/matmul.md`). A host-encoded read is not placed.
    pub endpoint: [[u64; PORTS]; CHANNELS],
    /// Of `endpoint`, what lists read ahead of the op (as `ahead` is of `read`).
    pub ahead_endpoint: [[u64; PORTS]; CHANNELS],
    /// Bytes moved L1 to L1, not through GDDR: `WRITE_L1`, `WRITE_L1_MCAST` (once, however many
    /// tiles its rectangle reaches) and `READ_L1` entries' lengths. Not in `read` or `write`.
    pub l1: u64,
    /// Entry slots counted (a record's every slot, a `PAIR` section's entries): what the op adds
    /// to its trace's `entries`.
    pub listed: u64,
    /// Of those, `COPY_WORDS` / `COPY_HALFWORDS` entries: a repack's in-L1 copies, one a piece.
    pub copies: u64,
    /// `reads` by size, each class up to [`READ_SIZES`]' bytes: whether an op's bytes come in few
    /// large requests or many small ones.
    pub sizes: [u64; READ_SIZES.len()],
    /// Of `reads`, those of lists that read ahead of the op (as `ahead` is of `read`).
    pub ahead_reads: u64,
    /// `READ_L1` entries: reads of a tile's L1, not of GDDR, not in `reads`.
    pub l1_reads: u64,
    /// Of `l1_reads`, those of another tile's L1, and their bytes: traffic on the NoC. Counted only
    /// where the reading tile is known ([`OpBytes::count_on`]).
    pub peer_reads: u64,
    pub peer_bytes: u64,
    /// Of `reads` and `read`, copies of programs back into the cache in the middle of a replay
    /// (`trace::PROGRAM_STORE`).
    pub program_reads: u64,
    pub program_bytes: u64,
    /// Its reads by GDDR channel, of those the ones read ahead of the op, and the bytes it writes by
    /// channel (`endpoint` has the bytes read).
    pub channel_reads: [u32; CHANNELS],
    pub ahead_channel_reads: [u32; CHANNELS],
    pub channel_writes: [u64; CHANNELS],
    /// Moves to or from places an index on the card chooses (`trace::placed_by_index`): in `read`,
    /// `write` and their counts, and in no figure by channel, endpoint or address.
    pub hidden: Hidden,
    /// `listed` by the core that steps through it and by kind ([`entries::Kinds`]).
    pub slots: [[u32; entries::Kind::COUNT]; 2],
    /// What each core runs with its records expanded.
    pub steps: [u32; 2],
    /// Kernels started, and the batches streamed through them (an input buffer's reserves: a
    /// streamed kernel takes any number). A kernel that streams none does one piece of work.
    pub launches: u32,
    pub batches: u32,
    /// Tile products: each `GATHER`'s rows by terms by columns, in whole tiles.
    pub products: u64,
    /// The moves core B makes, by what each costs it ([`mover::Move`]).
    pub moves: mover::Moves,
    /// What core B works through value by value in its own code ([`mover::Soft`]): tiles
    /// rearranged, words copied, datums picked, tiles laid out or filled.
    pub soft: mover::Softs,
    /// Of `sizes`, the reads that are entries of their own, not a record's.
    pub plain_sizes: [u64; READ_SIZES.len()],
    /// Core B's entries by the sum it adds their own time to (`tt_isa::dm::b_totals::of_entry`,
    /// from `ENTRIES`), a record once ([`OpBytes::timed`]), and what they expand to: an entry of
    /// its own one, a record its moves.
    pub timed: [u32; TIMED],
    pub timed_steps: [u32; TIMED],
}

/// What [`OpBytes`] knows the size of and not the place ([`OpBytes::hidden`]). An upper bound: an
/// index that repeats writes its row once, and a page marked empty is not read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hidden {
    pub reads: u64,
    pub read: u64,
    pub writes: u64,
    pub write: u64,
}

/// The largest request, in bytes, of each size class of [`OpBytes::sizes`]: a 64-byte read, a tile
/// row or a few, a tile's face, a tile, and the largest request the NoC takes.
pub const READ_SIZES: [u32; 5] = [64, 256, 1024, 4160, 16384];

/// GDDR channels and the endpoints (ports) a channel has.
pub(super) const CHANNELS: usize = tt_isa::dram::CHANNELS as usize;
pub(super) const PORTS: usize = tt_isa::dram::PORTS as usize;

/// The GDDR ranges an op reads and writes, to count each byte of them once.
#[derive(Clone, Debug, Default)]
pub struct Touched {
    pub(super) read: Vec<(u64, u64)>,
    pub(super) write: Vec<(u64, u64)>,
    /// Of `read`, those a product's operands are read by, with the unit that reads.
    pub(super) products: Vec<(usize, u64, u64)>,
    /// Reads of rows an index on the card chooses: where row 0 of the tensor lies, and the bytes.
    pub(super) picked: Vec<(u64, u64)>,
    /// Of `read`, what the reading unit had written itself earlier in the op, in its stream's
    /// order: partial results put back and fetched again, or a value one op of a run hands the
    /// next on the same unit (a run keeps no barrier, so no other unit's). A read of an address
    /// the op writes only later reads another op's value.
    pub(super) self_read: Vec<(u64, u64)>,
    /// Per unit, what it has written so far in the op: ranges that do not overlap, by start.
    pub(super) written_by: std::collections::HashMap<usize, BTreeMap<u64, u64>>,
    /// The unit whose entries are counted now.
    pub(crate) unit: usize,
}

/// How an op goes back to the same memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reuse {
    /// Different GDDR addresses its reads begin at, of those known ([`OpBytes::hidden`]).
    pub addresses: u64,
    /// The address read most: how often, the bytes of its first read and its channel.
    pub hottest: u64,
    pub hottest_bytes: u64,
    pub hottest_channel: u8,
    /// Bytes it reads from where it also writes: partial results put back and fetched again (or a
    /// tensor changed in place).
    pub read_back: u64,
}

impl Touched {
    /// Its ranges by address. Before [`Self::distinct`], which merges them.
    pub fn reuse(&mut self) -> Reuse {
        // One range a place: an address written twice is still read back once.
        let written = replays::merged(self.write.clone());
        self.read.sort_unstable();
        let mut out = Reuse::default();
        for same in self.read.chunk_by(|a, b| a.0 == b.0) {
            let (at, end) = same[0];
            out.addresses += 1;
            if same.len() as u64 > out.hottest {
                out.hottest = same.len() as u64;
                out.hottest_bytes = end - at;
                out.hottest_channel = (at >> 40) as u8;
            }
            for &(at, end) in same {
                let first = written.partition_point(|w| w.1 <= at);
                out.read_back += written[first..]
                    .iter()
                    .take_while(|w| w.0 < end)
                    .map(|w| w.1.min(end) - w.0.max(at))
                    .sum::<u64>();
            }
        }
        out
    }

    /// A read of `e`'s tensor at a row not known (the host expands its index as 0).
    fn pick(&mut self, e: &[u32; 8]) {
        if matches!(
            e[0],
            op::READ | op::READ_TRANSPOSED | op::READ_BROADCAST_COL
        ) {
            let at = u64::from(e[1]) << 40 | u64::from(e[3]);
            self.picked.push((at, u64::from(e[5])));
        }
    }

    pub(super) fn see(&mut self, e: &[u32; 8], product: bool) {
        if crate::trace::is_program_copy(e) {
            return;
        }
        let ranges = match e[0] {
            op::READ | op::READ_TRANSPOSED | op::READ_BROADCAST_COL => &mut self.read,
            op::WRITE => &mut self.write,
            _ => return,
        };
        let at = u64::from(e[1]) << 40 | u64::from(e[3]);
        let end = at + u64::from(e[5]);
        ranges.push((at, end));
        let mine = self.written_by.entry(self.unit).or_default();
        if e[0] == op::WRITE {
            // One range for what overlaps or touches it.
            let (mut a, mut b) = (at, end);
            let joined: Vec<(u64, u64)> = mine
                .range(..=end)
                .rev()
                .take_while(|(_, &e)| e >= at)
                .map(|(&s, &e)| (s, e))
                .collect();
            for (s, e) in joined {
                mine.remove(&s);
                (a, b) = (a.min(s), b.max(e));
            }
            mine.insert(a, b);
        } else {
            for (&s, &e) in mine.range(..end).rev().take_while(|(_, &e)| e > at) {
                self.self_read.push((s.max(at), e.min(end)));
            }
        }
        if product && e[0] != op::WRITE {
            self.products.push((self.unit, at, end));
        }
    }

    /// The bytes read and the bytes written, each byte once.
    pub fn distinct(mut self) -> [u64; 2] {
        [
            replays::covered(&mut self.read),
            replays::covered(&mut self.write),
        ]
    }
}

/// `record::expand` of the whole record `rec`, for what counts its bytes: a
/// `record::SCATTER_ROWS`'s indices, which only the card knows, are taken as all different. Read
/// as zeros they would be one row written once. They are not a run upwards either (a whole tile row
/// in one write: the same bytes).
pub(crate) fn expand_every_row(
    rec: &[[u32; 8]],
    emit: impl FnMut([u32; 8]) -> Result<(), u32>,
) -> Result<(), u32> {
    use tt_isa::dm::record;
    let head = rec[0];
    if head[0] != record::SCATTER_ROWS {
        return record::expand(rec, emit);
    }
    let (bound, mut seen) = (head[3], Vec::new());
    let index = |at: u32| {
        let k = seen.iter().position(|&s| s == at).unwrap_or_else(|| {
            seen.push(at);
            seen.len() - 1
        });
        bound.saturating_sub(1 + k as u32)
    };
    record::expand_writes(rec, index, emit)
}

impl OpBytes {
    pub fn add(&mut self, o: &OpBytes) {
        self.read += o.read;
        self.write += o.write;
        self.reads += o.reads;
        self.writes += o.writes;
        self.a += o.a;
        self.b += o.b;
        self.ahead += o.ahead;
        self.l1 += o.l1;
        self.listed += o.listed;
        self.copies += o.copies;
        for (s, o) in self.sizes.iter_mut().zip(o.sizes) {
            *s += o;
        }
        for (s, o) in self.plain_sizes.iter_mut().zip(o.plain_sizes) {
            *s += o;
        }
        self.ahead_reads += o.ahead_reads;
        self.l1_reads += o.l1_reads;
        self.program_reads += o.program_reads;
        self.launches += o.launches;
        self.batches += o.batches;
        self.products += o.products;
        for (s, o) in self.moves.iter_mut().zip(o.moves) {
            *s += o;
        }
        for (s, o) in self.soft.iter_mut().zip(o.soft) {
            *s += o;
        }
        self.program_bytes += o.program_bytes;
        for (s, o) in self
            .slots
            .iter_mut()
            .flatten()
            .zip(o.slots.iter().flatten())
        {
            *s += o;
        }
        for (s, o) in self.steps.iter_mut().zip(o.steps) {
            *s += o;
        }
        for (s, o) in self.timed.iter_mut().zip(o.timed) {
            *s += o;
        }
        for (s, o) in self.timed_steps.iter_mut().zip(o.timed_steps) {
            *s += o;
        }
        self.peer_reads += o.peer_reads;
        self.peer_bytes += o.peer_bytes;
        self.hidden.reads += o.hidden.reads;
        self.hidden.read += o.hidden.read;
        self.hidden.writes += o.hidden.writes;
        self.hidden.write += o.hidden.write;
        for c in 0..CHANNELS {
            self.channel_reads[c] += o.channel_reads[c];
            self.ahead_channel_reads[c] += o.ahead_channel_reads[c];
            self.channel_writes[c] += o.channel_writes[c];
            for p in 0..PORTS {
                self.endpoint[c][p] += o.endpoint[c][p];
                self.ahead_endpoint[c][p] += o.ahead_endpoint[c][p];
            }
        }
    }

    /// `read` less the programs copied back: what it reads of its tensors.
    pub fn tensor_read(&self) -> u64 {
        self.read - self.program_bytes
    }

    /// Of [`Self::tensor_read`] and `write`, the bytes whose addresses are known: what distinct
    /// bytes are counted of.
    pub fn placed(&self) -> [u64; 2] {
        [
            self.tensor_read() - self.hidden.read,
            self.write - self.hidden.write,
        ]
    }

    /// Of `endpoint`, what was read in the op's own span: less what was read ahead.
    pub fn span_endpoint(&self) -> [[u64; PORTS]; CHANNELS] {
        let mut out = self.endpoint;
        for (o, a) in out.iter_mut().zip(&self.ahead_endpoint) {
            for (o, a) in o.iter_mut().zip(a) {
                *o -= a;
            }
        }
        out
    }

    /// Of [`Self::span_endpoint`], each channel's bytes over its endpoints.
    pub fn span_channels(&self) -> [u64; CHANNELS] {
        self.span_endpoint().map(|ports| ports.iter().sum())
    }

    /// What each channel moves in the op's own span, read and written, and the reads asked of it.
    pub fn channel_loads(&self) -> [(u64, u64); CHANNELS] {
        let read = self.span_channels();
        core::array::from_fn(|c| {
            (
                read[c] + self.channel_writes[c],
                u64::from(self.channel_reads[c] - self.ahead_channel_reads[c]),
            )
        })
    }

    /// Count `entries` (a list, a stream or a section; `PAIR` headers, credits and control entries
    /// move nothing) into `self`. A record that does not expand is counted as nothing: the capture
    /// validated it, so that does not happen.
    pub fn count(&mut self, entries: &[[u32; 8]]) {
        self.count_on(entries, None, entries::Core::B, None);
    }

    /// [`OpBytes::count`] of entries `core` runs on the tile at `on` (NoC #0), so its reads of other
    /// tiles' L1 are told from those of its own, with the GDDR ranges it moves added to `touched`.
    pub fn count_on(
        &mut self,
        entries: &[[u32; 8]],
        on: Option<(u32, u32)>,
        core: entries::Core,
        mut touched: Option<&mut Touched>,
    ) {
        use tt_isa::dm::{record, TILE_SLOT};
        self.listed += entries.len() as u64;
        let mut i = 0;
        while i < entries.len() {
            let head = entries[i];
            if head[0] == op::COPY_WORDS || head[0] == op::COPY_HALFWORDS {
                self.copies += 1;
            }
            use tt_isa::dataflow::{Action, Stream};
            match head[0] {
                op::KERNEL | op::LAUNCH => self.launches += 1,
                op::CB
                    if Stream::decode(head[1]) == Some(Stream::Input)
                        && Action::decode(head[2]) == Some(Action::Reserve) =>
                {
                    self.batches += 1;
                }
                record::GATHER => {
                    let terms = u64::from(record::gather_kt(head[1]));
                    self.products += u64::from(head[5]) * terms * u64::from(head[7]);
                }
                _ => {}
            }
            let n = tt_isa::dm::entry_span(head);
            let slots = n.min(entries.len() - i) as u32;
            self.slots[core as usize][entries::Kind::of(&head) as usize] += slots;
            let timed = tt_isa::dm::b_totals::of_entry(head[0])
                .filter(|_| core == entries::Core::B)
                .map(|w| w as usize - tt_isa::dm::b_totals::ENTRIES);
            let steps_before = self.steps[core as usize];
            if let Some(k) = timed {
                self.timed[k] += 1;
            }
            if record::is_record(head[0]) {
                let Some(rec) = entries.get(i..i + n) else {
                    return;
                };
                // A gather's `A` slots, from its header: `rows x kt` slots from `a_at`. One with
                // `A` resident reads only `B` (a packed `A`'s tiles are a `READ_RUN` of their
                // own, counted as reads, not as `A`).
                let by_index = crate::trace::placed_by_index(head[0]);
                let gathers = matches!(head[0], record::GATHER | record::GATHER_INDEXED);
                let a_slots = gathers.then(|| {
                    let (a_at, rows, kt) = (
                        head[2] as u64,
                        head[5] as u64,
                        record::gather_kt(head[1]) as u64,
                    );
                    if head[1] & record::GATHER_A_RESIDENT != 0 {
                        return 0..0;
                    }
                    let slot =
                        record::gather_a_tile_format(head[1]).map_or(TILE_SLOT, |f| f.slot_bytes());
                    a_at..a_at + rows * kt * slot
                });
                let read = match head[0] {
                    record::SELECT_ROWS => mover::Move::Select,
                    record::GATHER_INDEXED => mover::Move::Indexed,
                    _ => mover::Move::Gather,
                };
                let emit = |e: [u32; 8]| {
                    self.steps[core as usize] += 1;
                    self.moved(&e, core, read);
                    let of_a = a_slots.as_ref().is_some_and(|a| a.contains(&(e[4] as u64)));
                    // An indexed gather's index moves its `B` alone.
                    let placed = !by_index || of_a;
                    let len = self.entry(e, on, placed);
                    if let Some(t) = touched.as_deref_mut() {
                        match placed {
                            true => t.see(&e, gathers),
                            false => t.pick(&e),
                        }
                    }
                    if len > 0 && head[0] == record::GATHER {
                        match of_a {
                            true => self.a += len,
                            false => self.b += len,
                        }
                    }
                    Ok(())
                };
                let _ = expand_every_row(rec, emit);
            } else {
                self.steps[core as usize] += 1;
                self.moved(&head, core, mover::Move::Read);
                let before = self.sizes;
                self.entry(head, on, true);
                for ((p, a), b) in self.plain_sizes.iter_mut().zip(self.sizes).zip(before) {
                    *p += a - b;
                }
                if let Some(t) = touched.as_deref_mut() {
                    t.see(&head, false);
                }
            }
            if let Some(k) = timed {
                self.timed_steps[k] += self.steps[core as usize] - steps_before;
            }
            i += n;
        }
    }

    /// Count `e` among core B's moves; a read is a `read`, unless its tile is rearranged on the way.
    /// And what it gives core B to work through value by value ([`mover::Soft`]).
    fn moved(&mut self, e: &[u32; 8], core: entries::Core, read: mover::Move) {
        use mover::Move;
        if let (entries::Core::B, Some((soft, n))) = (core, mover::Soft::of(e)) {
            self.soft[soft as usize] += n;
        }
        let what = match e[0] {
            op::READ => read,
            op::READ_TRANSPOSED | op::READ_BROADCAST_COL => Move::Rearrange,
            op::COPY_WORDS | op::COPY_HALFWORDS => Move::Copy,
            op::READ_L1 | op::WRITE_L1 | op::WRITE_L1_MCAST => Move::L1,
            _ => return,
        };
        if core == entries::Core::B {
            self.moves[what as usize] += 1;
        }
    }

    /// Count one plain entry: the bytes it reads from GDDR (returned), or writes.
    /// `placed`: whether `e`'s GDDR address is the one the card will use ([`Self::hidden`]).
    fn entry(&mut self, e: [u32; 8], on: Option<(u32, u32)>, placed: bool) -> u64 {
        match e[0] {
            // A transposed or broadcast read is one tile slot, its length in the same word.
            op::READ | op::READ_TRANSPOSED | op::READ_BROADCAST_COL => {
                self.read += e[5] as u64;
                self.reads += 1;
                if crate::trace::is_program_copy(&e) {
                    self.program_reads += 1;
                    self.program_bytes += e[5] as u64;
                }
                let class = READ_SIZES.iter().position(|&s| e[5] <= s);
                self.sizes[class.unwrap_or(READ_SIZES.len() - 1)] += 1;
                if !placed {
                    self.hidden.reads += 1;
                    self.hidden.read += e[5] as u64;
                    return e[5] as u64;
                }
                let all = tt_isa::dram::Dram::from_usable_mask(u8::MAX);
                if let Some(ch) = u8::try_from(e[1]).ok().and_then(|c| all.channel(c)) {
                    let port =
                        ch.port_for(tt_isa::noc::niu::Niu::Noc0, (e[2] % PORTS as u32) as u8);
                    self.endpoint[ch.index() as usize][port as usize] += e[5] as u64;
                    self.channel_reads[ch.index() as usize] += 1;
                }
                e[5] as u64
            }
            op::WRITE => {
                self.write += e[5] as u64;
                self.writes += 1;
                if !placed {
                    self.hidden.writes += 1;
                    self.hidden.write += e[5] as u64;
                } else if let Some(c) = self.channel_writes.get_mut(e[1] as usize) {
                    *c += e[5] as u64;
                }
                0
            }
            op::WRITE_L1 | op::WRITE_L1_MCAST | op::READ_L1 => {
                self.l1 += e[5] as u64;
                if e[0] == op::READ_L1 {
                    self.l1_reads += 1;
                    if on.is_some_and(|on| on != (e[1], e[2])) {
                        self.peer_reads += 1;
                        self.peer_bytes += e[5] as u64;
                    }
                }
                0
            }
            _ => 0,
        }
    }
}
