//! The GDDR allocator ([`DramAlloc`]): free space by channel, snapshots of it, and the pool a
//! trace's ops share.

use std::collections::BTreeMap;
use std::sync::Arc;

use tt_isa::dm::TILE_SLOT;
use tt_isa::dram::{Dram, DramChannel, CHANNEL_BYTES};

use super::error::{Result, TensorError};
use super::layout::{Layout, Slots};
use crate::codec::{Reader, Writer};
use crate::lease::{Placement, Restored, Returned};
use crate::scratch::{Range, Ranges};

#[cfg(test)]
mod tests;

/// Where a [`DramAlloc`]'s free space was at one moment: what a trace was
/// captured against (`crate::trace`).
#[derive(Clone, Debug)]
pub(crate) struct FreeSnapshot {
    channels: Vec<DramChannel>,
    free: Vec<BTreeMap<u64, u64>>,
    /// The serial the allocator's next placement takes.
    serial: u64,
}

impl FreeSnapshot {
    pub(crate) fn write_to(&self, w: &mut Writer) {
        w.all(&self.channels, |w, c| w.u64(c.index().into()));
        w.all(&self.free, |w, f| {
            w.len(f.len());
            for (&at, &len) in f {
                w.u64(at);
                w.u64(len);
            }
        });
        w.u64(self.serial);
    }

    /// What [`FreeSnapshot::write_to`] wrote, for a chip of the channels `of`.
    pub(crate) fn read_from(r: &mut Reader, of: &[DramChannel]) -> Option<FreeSnapshot> {
        let channels = r.all(Reader::u64)?;
        let ours = of.iter().map(|c| u64::from(c.index()));
        let free: Vec<BTreeMap<u64, u64>> =
            r.all(|r| Some(r.all(|r| Some((r.u64()?, r.u64()?)))?.into_iter().collect()))?;
        (channels.into_iter().eq(ours) && free.len() == of.len()).then_some(FreeSnapshot {
            channels: of.to_vec(),
            free,
            serial: r.u64()?,
        })
    }

    /// What was free then, a range a channel's run.
    pub(crate) fn ranges(&self) -> Ranges {
        let every = self.free.iter().enumerate();
        Ranges::of(every.flat_map(|(c, f)| f.iter().map(move |(&at, &len)| (c, at, len))))
    }

    /// Were all of `p`'s slots free then -- so allocated since, and nothing
    /// captured then can name them? A placement allocated after the snapshot was: what then
    /// occupied its slots was freed since, and a trace that named that had its free deferred
    /// until the trace's release, so it was not, or its slots would not have come back. Without
    /// that, a slot in use at a trace's end and freed and reused since would be the trace's for
    /// good, and every eager op beside live traces would leak its buffers into them
    /// (`docs/learnings/performance-log.md`: an eager 32K prefill beside 13 traces filled 31 GB).
    pub(crate) fn was_free(&self, p: &Slots) -> bool {
        if p.serial >= self.serial {
            return true;
        }
        p.channels.iter().zip(&p.base).all(|(c, &at)| {
            let len = p.slots * p.slot_bytes;
            let Some(i) = self.channels.iter().position(|k| k == c) else {
                return false;
            };
            self.free[i]
                .range(..=at)
                .next_back()
                .is_some_and(|(&start, &l)| at + len <= start + l)
        })
    }
}

/// A first-fit allocator of slot regions, one free list per channel.
///
/// Every tensor takes the same number of slots on every usable channel, so the
/// free lists stay in step; each is still kept separately, since nothing
/// guarantees it.
pub struct DramAlloc {
    channels: Vec<DramChannel>,
    /// Per channel: free regions as `offset -> bytes`, coalesced on free.
    free: Vec<BTreeMap<u64, u64>>,
    /// The tensors allocated since [`DramAlloc::start_log`], in order, while one is kept: a
    /// capture's own tensors (`crate::residency`).
    log: Option<Vec<Slots>>,
    /// The next placement's [`Slots::serial`].
    serial: u64,
    /// A capture's own freed slots, while it reuses them ([`DramAlloc::start_pool`]).
    pool: Option<Pool>,
    /// How many callers now make what outlives an open capture ([`DramAlloc::keep_past_capture`]).
    keeping: u32,
    /// The channel the next narrow weight laid by column starts on ([`DramAlloc::alloc_laid`]):
    /// each starts where the last ended, so narrow weights spread over every channel.
    narrow_next: usize,
    /// Where dropped placements leave their slots ([`crate::lease`]): the first list its own, the
    /// others those of the snapshots it took on ([`Restored`]).
    returned: Vec<Arc<Returned>>,
    /// The placements given back, by serial, in a debug build: what an op may name no more
    /// ([`DramAlloc::first_gone`]).
    gone: std::collections::HashSet<u64>,
}

/// A paused capture's log and pool ([`DramAlloc::suspend`]).
#[derive(Debug)]
pub(crate) struct Suspended {
    log: Option<Vec<Slots>>,
    pool: Option<Pool>,
}

/// The slots a capture's own tensors gave back during it (`docs/guide/l1-residency.md`):
/// later allocations of the capture take them first, and the trace keeps what is left of them
/// when it ends ([`DramAlloc::take_pool`]). Kept apart from the free lists, so nothing allocated
/// outside the capture (or after it, while the trace lives) lands in slots a replay writes.
#[derive(Debug)]
struct Pool {
    /// The capture's first placement's serial: only a tensor from it on is the capture's own.
    from: u64,
    /// Per channel, as `DramAlloc::free`.
    free: Vec<BTreeMap<u64, u64>>,
    /// Placements written by the host during the capture (an upload, a constant): a replay does
    /// not write them again, so their slots are never another tensor's.
    uploads: std::collections::HashSet<u64>,
    /// Set while an upload allocates: it never takes the pool's slots, since the host writes it
    /// at once, ahead of the queued ops that may still read them.
    bypass: bool,
    /// Other traces' scratch (`Session::set_scratch_sharing`), what is free of it now a channel, taken
    /// before `free`: their replays write it, so nothing that outlives the capture may lie there.
    shared: Vec<BTreeMap<u64, u64>>,
    /// What the capture took of `shared`: its replays write that too.
    used: Ranges,
    /// The placements that lie in `shared` now: their places in the log, by serial.
    borrowed: std::collections::HashMap<u64, usize>,
    /// The allocations that never take `shared`, by their place in the log.
    apart: std::collections::HashSet<usize>,
    exchanges: Exchanges,
}

impl Pool {
    /// The capture's placement `serial` is given back, `at` its ranges: to the pool it came from.
    fn give(&mut self, serial: u64, at: impl Iterator<Item = Range>) {
        let to = match self.borrowed.remove(&serial) {
            Some(_) => &mut self.shared,
            None => &mut self.free,
        };
        at.for_each(|(i, at, bytes)| release(&mut to[i], at, bytes));
    }
}

/// What a capture's pool held at its end ([`DramAlloc::take_pool`]).
#[derive(Debug, Default)]
pub(crate) struct Pooled {
    /// Free, and the capture's own: allocated during it.
    pub(crate) own: Ranges,
    /// Its own as well, but another card may still read or write it when the trace ends: no other
    /// trace's scratch.
    pub(crate) exchanged: Vec<Range>,
    /// What it used of other traces' scratch.
    pub(crate) used: Ranges,
    /// The placements still in other traces' scratch, which they outlive the capture in: serial, and place
    /// in the log. No serial for one given back already, that the other card may yet read ([`Exchanges`]):
    /// nobody frees it again.
    pub(crate) outlived: Vec<(Option<u64>, usize)>,
}

/// What a capture's pool keeps of its card's exchanges with other cards
/// (`crate::mesh::Mesh::move_into`), each neighbour's counted apart: at most two. The other card's E1 writes a landing tensor from when
/// **that** card rings, and this card's E1 reads a sent one until the other card has it: neither
/// is ordered against this card's ops by its own barriers, only by the exchanges both cards make in
/// one order. Exchange `e` cannot be rung by the other card before it has this card's part of
/// `e - 1`, rung when every op before it here was over; so
///
/// - a landing tensor of `e` takes slots nothing here has touched since before `e - 1`, or fresh
///   ones: only another landing tensor's, freed before the last exchange. Those of a trace's first
///   exchange are no later one's: the next replay's first is written while this card may still
///   read what the last one brought;
/// - a tensor sent at `e` is another's to write once `e + 1` is over: the other card rang that with
///   `e` in hand.
///
/// With two neighbours, `e` is a count of the exchanges with one of them. What one brought and the
/// other was sent on (a gather round a ring) is the first's to write again only once the second has
/// it, and this card has then rung the first again.
#[derive(Debug, Default)]
struct Exchanges {
    /// How many both cards took part in, a neighbour each.
    made: [u64; 2],
    /// Set while a landing tensor is allocated: the neighbour that writes it.
    landing: Option<usize>,
    /// The landing tensors, by serial: whether of the first exchange with their neighbour.
    landings: std::collections::HashMap<u64, bool>,
    landed: Vec<Landed>,
    /// Each sent tensor, by its serial: the counts from which the neighbours have it (0: not sent
    /// to that one).
    sent: std::collections::HashMap<u64, [u64; 2]>,
    /// Sent tensors given back too early to reuse: from which counts, where, how long on a channel,
    /// and the serial.
    held: Vec<([u64; 2], Vec<u64>, u64, u64)>,
}

/// A landing tensor given back.
#[derive(Debug)]
struct Landed {
    /// A neighbour may write it again once more exchanges than this were made with it.
    from: [u64; 2],
    /// The counts from which the neighbours it was sent on to have it: 0 once they do.
    due: [u64; 2],
    base: Vec<u64>,
    /// How long on a channel.
    bytes: u64,
}

impl Landed {
    /// May neighbour `side` write it, `made` exchanges on?
    fn free_for(&self, side: usize, made: [u64; 2]) -> bool {
        // Sent back to `side` itself, it is there by the exchange `from` waits for: that
        // neighbour rings the one after with everything before in hand.
        self.from[side] < made[side] && self.due[1 - side] == 0
    }
}

impl DramAlloc {
    pub fn new(dram: &Dram) -> Self {
        let channels: Vec<DramChannel> = dram.channels().collect();
        // Whole slots only, so every region stays slot-aligned.
        let usable = CHANNEL_BYTES / TILE_SLOT * TILE_SLOT;
        let free = channels
            .iter()
            .map(|_| BTreeMap::from([(0, usable)]))
            .collect();
        DramAlloc {
            channels,
            free,
            log: None,
            serial: 0,
            pool: None,
            keeping: 0,
            narrow_next: 0,
            returned: vec![Arc::default()],
            gone: Default::default(),
        }
    }

    /// Keep the slots of the capture's own tensors freed from now on for its later allocations
    /// ([`DramAlloc::give_to_pool`]), until [`DramAlloc::take_pool`].
    #[cfg(test)]
    pub(crate) fn start_pool(&mut self) {
        self.start_pool_over(&Ranges::default(), Default::default());
    }

    /// [`DramAlloc::start_pool`] with `shared` to take as well, other traces' scratch, for all the
    /// capture's allocations but the `apart`th of its log.
    pub(crate) fn start_pool_over(
        &mut self,
        shared: &Ranges,
        apart: std::collections::HashSet<usize>,
    ) {
        let none = || vec![BTreeMap::new(); self.channels.len()];
        let mut lent = none();
        for (c, at, len) in shared.iter() {
            lent[c].insert(at, len);
        }
        self.pool = Some(Pool {
            from: self.serial,
            free: none(),
            uploads: Default::default(),
            bypass: false,
            shared: lent,
            used: Ranges::default(),
            borrowed: Default::default(),
            apart,
            exchanges: Exchanges::default(),
        });
    }

    /// `f`'s allocations are uploads, written by the host: never from the pool, and never given
    /// back to it.
    pub(crate) fn uploading<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let Some(pool) = self.pool.as_mut() else {
            return f(self);
        };
        pool.bypass = true;
        let first = self.serial;
        let out = f(self);
        let pool = self.pool.as_mut().expect("kept above");
        pool.bypass = false;
        pool.uploads.extend(first..self.serial);
        out
    }

    /// `f`'s allocations are landing tensors: the card's neighbour `side` writes them
    /// ([`Exchanges`]).
    pub(crate) fn landing<T>(&mut self, side: usize, f: impl FnOnce(&mut Self) -> T) -> T {
        if let Some(pool) = self.pool.as_mut() {
            pool.exchanges.landing = Some(side);
        }
        let out = f(self);
        if let Some(pool) = self.pool.as_mut() {
            pool.exchanges.landing = None;
        }
        out
    }

    /// The card's ops so far end in an exchange, one op whatever it carries: `sends` each
    /// neighbour it sends to, what, and whether that one sends something back: only then does the
    /// exchange's end say that the neighbour has reached it.
    pub(crate) fn note_exchange(&mut self, sends: &[(usize, Vec<&Slots>, bool)]) {
        let Some(pool) = self.pool.as_mut() else {
            return;
        };
        let x = &mut pool.exchanges;
        for (side, sent, _) in sends {
            for p in sent {
                x.sent.entry(p.serial).or_default()[*side] = x.made[*side] + 2;
            }
        }
        // Every neighbour counted before anything is freed: the op rings one while it still waits
        // for the other, so what it learns of one is told to the other by the exchange after it.
        for (side, ..) in sends.iter().filter(|s| s.2) {
            x.made[*side] += 1;
        }
        let made = x.made;
        for l in &mut x.landed {
            for side in [0, 1] {
                if l.due[side] != 0 && l.due[side] <= made[side] {
                    l.due[side] = 0;
                    l.from[1 - side] = l.from[1 - side].max(made[1 - side]);
                }
            }
        }
        let (due, held) = std::mem::take(&mut x.held)
            .into_iter()
            .partition::<Vec<_>, _>(|h| h.0[0] <= made[0] && h.0[1] <= made[1]);
        x.held = held;
        for (_, base, bytes, serial) in due {
            let every = base.into_iter().enumerate();
            pool.give(serial, every.map(|(i, at)| (i, at, bytes)));
        }
    }

    /// `f`'s allocations kept out of the capture's log ([`DramAlloc::logged`]): not the capture's
    /// tensors, as if allocated before it began.
    pub(crate) fn unlogged<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let log = self.log.take();
        let out = f(self);
        self.log = log;
        out
    }

    /// The host wrote `p` during the capture: as an upload, its slots are never given to the pool.
    pub(crate) fn note_host_written(&mut self, p: &Slots) {
        if let Some(pool) = self.pool.as_mut() {
            pool.uploads.insert(p.serial);
        }
    }

    /// Give `p`'s slots to the capture's pool if they are its own to reuse: allocated during the
    /// capture, not by an upload. `false` (nothing done) otherwise, or with no pool.
    pub(crate) fn give_to_pool(&mut self, p: &Slots) -> bool {
        let Some(pool) = self.pool.as_mut() else {
            return false;
        };
        if !p.owned || p.serial < pool.from || pool.uploads.contains(&p.serial) {
            return false;
        }
        if cfg!(debug_assertions) {
            self.gone.insert(p.serial);
        }
        let x = &mut pool.exchanges;
        let bytes = p.slots * p.slot_bytes;
        let every = p.channels == self.channels;
        let sent = x.sent.get(&p.serial).copied();
        // Those counts still to come.
        let due = sent.unwrap_or_default();
        let due = [0, 1].map(|n| if due[n] > x.made[n] { due[n] } else { 0 });
        if let Some(&first) = x.landings.get(&p.serial) {
            let from = if first { [u64::MAX; 2] } else { x.made };
            x.landed.push(Landed {
                from,
                due,
                base: p.base.clone(),
                bytes,
            });
            return true;
        }
        if sent.is_some() {
            if !every {
                return false;
            }
            if due != [0, 0] {
                x.held.push((due, p.base.clone(), bytes, p.serial));
                return true;
            }
        }
        let channels = &self.channels;
        let at = p.channels.iter().zip(&p.base).map(|(c, &b)| {
            let i = channels.iter().position(|k| k == c);
            (
                i.expect("a placement's channel is the allocator's"),
                b,
                bytes,
            )
        });
        pool.give(p.serial, at);
        true
    }

    /// Stop pooling: the slots the pool still holds, which the trace keeps until it is released
    /// ([`DramAlloc::free_ranges`]).
    pub(crate) fn take_pool(&mut self) -> Pooled {
        let Some(pool) = self.pool.take() else {
            return Pooled::default();
        };
        let x = pool.exchanges;
        // One held in other traces' scratch is still borrowed: it outlives the capture.
        let freed: std::collections::HashSet<u64> = x.held.iter().map(|h| h.3).collect();
        let outlived = pool.borrowed.iter();
        let outlived = outlived.map(|(s, &at)| ((!freed.contains(s)).then_some(*s), at));
        let outlived = outlived.collect();
        let held = x.held.into_iter();
        let held = held.filter(|h| !pool.borrowed.contains_key(&h.3));
        let kept = x.landed.into_iter().map(|l| (l.base, l.bytes));
        let kept = kept.chain(held.map(|(_, base, bytes, _)| (base, bytes)));
        let exchanged = kept.flat_map(|(base, bytes)| {
            let base = base.into_iter().enumerate();
            base.map(move |(i, at)| (i, at, bytes))
        });
        let free = pool.free.into_iter().enumerate();
        let free = free.flat_map(|(i, f)| f.into_iter().map(move |(at, len)| (i, at, len)));
        Pooled {
            own: Ranges::of(free),
            exchanged: exchanged.collect(),
            used: pool.used,
            outlived,
        }
    }

    /// The chip's channels, in the order [`Range`]s number them.
    pub(crate) fn channels(&self) -> &[DramChannel] {
        &self.channels
    }

    /// Whether nothing of a capture, open or paused, is in it: its state is then its free lists and
    /// where the next narrow grid starts ([`DramAlloc::set_state`]).
    pub(crate) fn at_rest(&self) -> bool {
        self.log.is_none() && self.pool.is_none() && self.keeping == 0
    }

    pub(crate) fn narrow_next(&self) -> usize {
        self.narrow_next
    }

    /// Be the allocator that `free` and `narrow_next` were taken of, of this chip's channels: the
    /// next allocations are what its would have been.
    pub(crate) fn set_state(&mut self, free: FreeSnapshot, narrow_next: usize, of: &Restored) {
        debug_assert!(self.at_rest() && free.channels == self.channels);
        (self.free, self.serial) = (free.free, free.serial);
        self.narrow_next = narrow_next;
        // Its serials are given out again.
        self.gone.clear();
        self.returned.push(of.returned.clone());
    }

    /// The chip's channel indices, by the channel numbers [`DramAlloc::take_pool`] gives.
    pub(crate) fn channel_indices(&self) -> impl Iterator<Item = u8> + '_ {
        self.channels.iter().map(|c| c.index())
    }

    /// Give back ranges [`DramAlloc::take_pool`] returned.
    pub(crate) fn free_ranges(&mut self, ranges: impl IntoIterator<Item = Range>) {
        for (i, at, len) in ranges {
            release(&mut self.free[i], at, len);
        }
    }

    /// Keep every tensor allocated from now on ([`DramAlloc::alloc`]) until
    /// [`DramAlloc::take_log`].
    pub(crate) fn start_log(&mut self) {
        self.log = Some(Vec::new());
    }

    /// Stop keeping the log and the pool for a while, returning them to [`DramAlloc::resume`]:
    /// what a paused capture keeps (`Session::paused`), while what runs meanwhile is none of its.
    pub(crate) fn suspend(&mut self) -> Suspended {
        Suspended {
            log: self.log.take(),
            pool: self.pool.take(),
        }
    }

    /// Keep again what [`DramAlloc::suspend`] returned.
    pub(crate) fn resume(&mut self, s: Suspended) {
        self.log = s.log;
        self.pool = s.pool;
    }

    /// [`Session::keep_past_capture`](crate::session::Session::keep_past_capture).
    pub(crate) fn keep_past_capture(&mut self, on: bool) {
        self.keeping = match on {
            true => self.keeping + 1,
            false => self.keeping.saturating_sub(1),
        };
    }

    /// What was allocated since [`DramAlloc::start_log`], so far.
    pub(crate) fn logged(&self) -> &[Slots] {
        self.log.as_deref().unwrap_or(&[])
    }

    /// What was allocated since [`DramAlloc::start_log`], and stop keeping it.
    pub(crate) fn take_log(&mut self) -> Vec<Slots> {
        self.log.take().unwrap_or_default()
    }

    /// `bytes` contiguous on channel `channel` (an index into the chip's
    /// channels), in whole slots: a trace's stream (`crate::trace`). Not held by a [`Placement`]: the trace that
    /// stores it gives it back itself ([`DramAlloc::free`]).
    pub(crate) fn alloc_on(&mut self, channel: usize, bytes: u64) -> Result<Slots> {
        let n = self.channels.len();
        if channel >= n {
            return Err(TensorError::Shape(format!("channel {channel} of {n}")));
        }
        let slots = bytes.div_ceil(TILE_SLOT).max(1);
        let len = slots * TILE_SLOT;
        let Some((&at, &free)) = self.free[channel].iter().find(|(_, &l)| l >= len) else {
            // Name what is free, so a refusal says whether the channel is full or only cut up:
            // its free map (runs of 1 MiB or more, by offset), and every channel's free bytes and
            // largest run, for whether another channel had room.
            let total: u64 = self.free[channel].values().sum();
            let largest = self.free[channel].values().max().copied().unwrap_or(0);
            let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
            let (big, small): (Vec<_>, Vec<_>) =
                self.free[channel].iter().partition(|(_, &l)| l >= 1 << 20);
            let runs: Vec<String> = big
                .iter()
                .map(|(&at, &l)| format!("{:.1}+{:.1}", mib(at), mib(l)))
                .collect();
            let channels: Vec<String> = self
                .free
                .iter()
                .enumerate()
                .map(|(i, f)| {
                    let free: u64 = f.values().sum();
                    let largest = f.values().max().copied().unwrap_or(0);
                    format!("{i}: {:.1}/{:.1}", mib(free), mib(largest))
                })
                .collect();
            return Err(TensorError::Shape(format!(
                "no {len} contiguous bytes left on channel {channel}: {total} free, largest block {largest}; \
                 its free runs of 1 MiB or more (offset+length MiB): [{}], and {} smaller ({:.1} MiB); \
                 by channel (free/largest MiB): [{}]",
                runs.join(", "),
                small.len(),
                mib(small.iter().map(|(_, &l)| l).sum()),
                channels.join(", ")
            )));
        };
        self.free[channel].remove(&at);
        if free > len {
            self.free[channel].insert(at + len, free - len);
        }
        self.serial += 1;
        Ok(Slots {
            channels: vec![self.channels[channel]],
            base: vec![at],
            slots,
            slot_bytes: TILE_SLOT,
            tiles: 1,
            first: 0,
            by_column: None,
            owned: true,
            serial: self.serial - 1,
        })
    }

    /// Room for a `[rows, cols]`-tile grid in slots of `slot_bytes`, laid as `layout` says. By
    /// column, each channel holds whole columns (`cols.div_ceil(n) * rows` slots): the same
    /// regions as interleaved but for at most one column a channel's rounding. A grid of fewer
    /// columns than channels takes `cols` of them, a column each (`rows` slots), from the channel
    /// after the last narrow grid's on: its bytes once, as interleaved.
    pub(crate) fn alloc_laid(
        &mut self,
        [rows, cols]: [usize; 2],
        slot_bytes: u64,
        layout: Layout,
    ) -> Result<Placement> {
        let tiles = rows
            .checked_mul(cols)
            .ok_or_else(|| TensorError::Shape("tile count overflow".into()))?;
        match layout {
            Layout::Interleaved => self.alloc_slots(tiles, slot_bytes),
            Layout::ByColumn => {
                if tiles == 0 {
                    return Err(TensorError::Shape("an empty grid laid by column".into()));
                }
                let n = self.channels.len();
                if cols < n {
                    let narrow = self.take_narrow([rows, cols], slot_bytes)?;
                    return Ok(self.hold(narrow));
                }
                let mut p = self.take_slots(cols.div_ceil(n) * n * rows, slot_bytes)?;
                debug_assert_eq!(p.slots, (cols.div_ceil(n) * rows) as u64);
                (p.tiles, p.by_column) = (tiles, Some([rows, cols]));
                Ok(self.hold(p))
            }
        }
    }

    /// A narrow grid by column ([`DramAlloc::alloc_laid`]): column `c` on channel
    /// `(narrow_next + c) % n`, `rows` slots there, from the free lists (as [`DramAlloc::alloc_on`]:
    /// a capture's pool is for grids on every channel).
    fn take_narrow(&mut self, [rows, cols]: [usize; 2], slot_bytes: u64) -> Result<Slots> {
        if slot_bytes == 0 || slot_bytes % tt_isa::dram::ALIGN != 0 {
            return Err(TensorError::Shape("unaligned physical tile slot".into()));
        }
        let n = self.channels.len();
        let (slots, start) = (rows as u64, self.narrow_next % n);
        let bytes = slots * slot_bytes;
        let chosen: Vec<usize> = (0..cols).map(|c| (start + c) % n).collect();
        let mut base = Vec::with_capacity(cols);
        for &i in &chosen {
            let Some((&at, &len)) = self.free[i].iter().find(|(_, &len)| len >= bytes) else {
                let free = self.free[i].values().sum();
                let largest = self.free[i].values().copied().max().unwrap_or(0);
                for (&j, &b) in chosen.iter().zip(&base) {
                    release(&mut self.free[j], b, bytes);
                }
                return Err(TensorError::OutOfMemory {
                    slots,
                    free,
                    largest,
                });
            };
            self.free[i].remove(&at);
            if len > bytes {
                self.free[i].insert(at + bytes, len - bytes);
            }
            base.push(at);
        }
        self.narrow_next = (start + cols) % n;
        self.serial += 1;
        Ok(Slots {
            channels: chosen.iter().map(|&i| self.channels[i]).collect(),
            base,
            slots,
            slot_bytes,
            tiles: rows * cols,
            first: 0,
            by_column: Some([rows, cols]),
            owned: true,
            serial: self.serial - 1,
        })
    }

    /// `slots`, just taken, as their one holder's; logged.
    fn hold(&mut self, slots: Slots) -> Placement {
        if let Some(log) = &mut self.log {
            log.push(slots.clone());
        }
        Placement::new(slots, &self.returned[0])
    }

    /// Room for `tiles` tile slots, interleaved.
    pub fn alloc(&mut self, tiles: usize) -> Result<Placement> {
        self.alloc_slots(tiles, TILE_SLOT)
    }

    /// Format-aware tile allocation. The slot includes its header/alignment;
    /// it must preserve the NoC's 64-byte read alignment on every channel.
    pub(crate) fn alloc_slots(&mut self, tiles: usize, slot_bytes: u64) -> Result<Placement> {
        let slots = self.take_slots(tiles, slot_bytes)?;
        Ok(self.hold(slots))
    }

    /// [`DramAlloc::alloc_slots`], not held yet.
    fn take_slots(&mut self, tiles: usize, slot_bytes: u64) -> Result<Slots> {
        if slot_bytes == 0 || slot_bytes % tt_isa::dram::ALIGN != 0 {
            return Err(TensorError::Shape("unaligned physical tile slot".into()));
        }
        let n = self.channels.len();
        let slots = (tiles.max(1)).div_ceil(n) as u64;
        let bytes = slots * slot_bytes;
        // A capture's freed slots first, where every channel has the room (no placement takes
        // some channels from the pool and some from the free lists).
        let landing = self.pool.as_mut().map(|p| &mut p.exchanges);
        if let Some((side, x)) = landing.and_then(|x| Some((x.landing?, x))) {
            let made = x.made;
            x.landings.insert(self.serial, made[side] == 0);
            let whole = (x.landed.iter()).position(|l| l.bytes == bytes && l.free_for(side, made));
            if let Some(i) = whole {
                let base = x.landed.swap_remove(i).base;
                return Ok(self.placed(base, slots, slot_bytes, tiles));
            }
        } else if let Some(pool) = self.pool.as_mut().filter(|p| !p.bypass) {
            // Unlogged, nothing says whether it outlives the capture.
            let place = self
                .log
                .as_ref()
                .map(Vec::len)
                .filter(|_| self.keeping == 0);
            let place = place.filter(|k| !pool.apart.contains(k));
            let lent = place.and_then(|k| Some((k, take_on_each(&mut pool.shared, bytes)?)));
            if let Some((place, base)) = lent {
                let every = base.iter().enumerate();
                every.for_each(|(i, &at)| pool.used.add((i, at, bytes)));
                pool.borrowed.insert(self.serial, place);
                return Ok(self.placed(base, slots, slot_bytes, tiles));
            }
            if let Some(base) = take_on_each(&mut pool.free, bytes) {
                return Ok(self.placed(base, slots, slot_bytes, tiles));
            }
        }
        let mut base = Vec::with_capacity(n);
        for i in 0..n {
            let Some((&at, &len)) = self.free[i].iter().find(|(_, &len)| len >= bytes) else {
                let free = self.free[i].values().sum();
                let largest = self.free[i].values().copied().max().unwrap_or(0);
                // Give back what this call already took.
                for (j, &b) in base.iter().enumerate() {
                    release(&mut self.free[j], b, bytes);
                }
                return Err(TensorError::OutOfMemory {
                    slots,
                    free,
                    largest,
                });
            };
            self.free[i].remove(&at);
            if len > bytes {
                self.free[i].insert(at + bytes, len - bytes);
            }
            base.push(at);
        }
        Ok(self.placed(base, slots, slot_bytes, tiles))
    }

    /// What [`DramAlloc::take_slots`] took at `base`, given its serial.
    fn placed(&mut self, base: Vec<u64>, slots: u64, slot_bytes: u64, tiles: usize) -> Slots {
        self.serial += 1;
        Slots {
            channels: self.channels.clone(),
            base,
            slots,
            slot_bytes,
            tiles,
            first: 0,
            by_column: None,
            owned: true,
            serial: self.serial - 1,
        }
    }

    /// What dropped placements left to give back: the session's to go through, which knows what may
    /// still name them.
    pub(crate) fn take_returned(&self) -> Vec<Slots> {
        self.returned.iter().flat_map(|l| l.take()).collect()
    }

    /// [`DramAlloc::take_returned`], given back at once: for an allocator with no session, whose
    /// slots no card moves.
    pub fn reclaim(&mut self) {
        for p in self.take_returned() {
            self.free(&p);
        }
    }

    /// The serial the next placement takes: every one made so far has a smaller.
    pub(crate) fn next_serial(&self) -> u64 {
        self.serial
    }

    /// Give `p`'s slots back, which nothing names any more: the end of the one path a tensor's take
    /// (`Session::reclaim`), and a trace's own streams'. What an open capture made goes back to its
    /// pool: the slots may be other traces' scratch, or ones that an earlier op of the capture
    /// writes at each replay.
    pub(crate) fn free(&mut self, p: &Slots) {
        debug_assert!(p.owned, "a view gives nothing back");
        if self.give_to_pool(p) {
            return;
        }
        self.note_gone(p);
        // By channel, not position: an `alloc_on` placement has one.
        for (c, &b) in p.channels.iter().zip(&p.base) {
            let i = self
                .channels
                .iter()
                .position(|k| k == c)
                .expect("a placement's channel is the allocator's");
            release(&mut self.free[i], b, p.slots * p.slot_bytes);
        }
    }

    fn note_gone(&mut self, p: &Slots) {
        if cfg!(debug_assertions) {
            self.gone.insert(p.serial);
        }
    }

    /// The first of `serials` whose slots were given back already, which may be another tensor's by
    /// now. Known in a debug build only.
    pub(crate) fn first_gone(&self, mut serials: impl Iterator<Item = u64>) -> Option<u64> {
        serials.find(|s| self.gone.contains(s))
    }

    /// Where the free space is now ([`FreeSnapshot`]).
    pub(crate) fn snapshot(&self) -> FreeSnapshot {
        FreeSnapshot {
            channels: self.channels.clone(),
            free: self.free.clone(),
            serial: self.serial,
        }
    }

    /// The chip's usable channels, in the allocator's order.
    pub(crate) fn channel_count(&self) -> usize {
        self.channels.len()
    }

    /// Free bytes on every channel together.
    pub fn free_bytes_total(&self) -> u64 {
        self.free.iter().flat_map(|f| f.values()).sum()
    }

    /// Free bytes on the fullest channel.
    pub fn free_bytes(&self) -> u64 {
        self.free
            .iter()
            .map(|f| f.values().sum::<u64>())
            .min()
            .unwrap_or(0)
    }
}

/// `bytes` on every channel of `free`, first fit; nothing taken unless each has room.
fn take_on_each(free: &mut [BTreeMap<u64, u64>], bytes: u64) -> Option<Vec<u64>> {
    let fits = |f: &BTreeMap<u64, u64>| f.iter().find(|(_, &len)| len >= bytes).map(|(&at, _)| at);
    let base: Vec<u64> = free.iter().map(fits).collect::<Option<_>>()?;
    for (f, &at) in free.iter_mut().zip(&base) {
        let len = f.remove(&at).expect("found above");
        if len > bytes {
            f.insert(at + bytes, len - bytes);
        }
    }
    Some(base)
}

fn release(free: &mut BTreeMap<u64, u64>, at: u64, len: u64) {
    debug_assert!(
        free.range(..at + len)
            .next_back()
            .is_none_or(|(&p, &n)| p + n <= at),
        "{at:#x}..{:#x} given back twice",
        at + len
    );
    let (mut at, mut len) = (at, len);
    if let Some((&p, &plen)) = free.range(..at).next_back() {
        if p + plen == at {
            free.remove(&p);
            at = p;
            len += plen;
        }
    }
    if let Some(&nlen) = free.get(&(at + len)) {
        free.remove(&(at + len));
        len += nlen;
    }
    free.insert(at, len);
}
