//! Tensors that live in GDDR, and the matmul that reads and writes them there.
//!
//! Phase 9's point: a tensor is uploaded once, stays on the card, and ops read
//! and write it there, so what crosses PCIe per op is descriptors, not data.
//!
//! A [`DramTensor`] is a row-major `[rows, cols]` FP32 matrix stored as 32x32
//! tiles, one `tt_isa::dm::TILE_SLOT` each, interleaved across the chip's
//! usable channels: tile `t` of the row-major tile grid lives on channel
//! `channels[t % n]`, slot `t / n` of the tensor's region there. Spreading tiles
//! over channels is what lets later work read them in parallel; for now it also
//! means the allocator's regions stay small.
//!
//! **Padding.** A ragged tensor's edge tiles hold datums past its last row or
//! column, and the hardware computes whole tiles, so what they hold reaches
//! anything that accumulates over them. It is a property of the tensor, not an
//! assumption: [`DramTensor::pad`] says what the padding holds ([`Pad`]), every
//! op says what it needs of its inputs' and what it leaves in its output's
//! ([`OpPadding`]), and the session refills edge tiles -- only those, so the
//! cost is the perimeter, never the area -- when a need and a pad differ
//! (`docs/learnings/tt-metal-comparison.md`, G1). Upload
//! writes zeros.

use std::collections::BTreeMap;

use std::sync::Arc;

use tt_device::{Device, Transport, TransportError, Window};
use tt_isa::dm::record::{self, TensorRef};
use tt_isa::dm::{TILE_DATA, TILE_SLOT};
use tt_isa::dram::{Dram, DramChannel, DramRange, CHANNEL_BYTES};
use tt_isa::format::TileFormat;
use tt_isa::isa::Instruction;

use crate::codec::{Reader, Writer};
use crate::dm::DmError;
use crate::matmul::{self, Fidelity, SrcRoute, Staging};
use crate::runtime::RunError;
use crate::scratch::{Range, Ranges};

/// Why a DRAM tensor operation failed.
#[derive(Debug)]
pub enum TensorError {
    Transport(TransportError),
    Mover(DmError),
    Run(RunError),
    /// No channel has room for the tensor's share of slots: the channel that refused it had
    /// `free` bytes, the largest run of them `largest` (less than the share's, or it would fit).
    OutOfMemory {
        slots: u64,
        free: u64,
        largest: u64,
    },
    /// Shapes that do not compose, or an op this path does not support.
    Shape(String),
    /// A trace refused (`crate::trace`).
    Trace(crate::trace::TraceError),
    /// An op given a tensor of an element type it does not compute on: a
    /// matmul of booleans, a sum of integers -- refused, never computed on
    /// the bits as if they were FP32.
    Elem {
        op: String,
        got: Elem,
        wants: Elem,
    },
}

impl From<crate::trace::TraceError> for TensorError {
    fn from(e: crate::trace::TraceError) -> Self {
        TensorError::Trace(e)
    }
}

impl From<TransportError> for TensorError {
    fn from(e: TransportError) -> Self {
        TensorError::Transport(e)
    }
}
impl From<DmError> for TensorError {
    fn from(e: DmError) -> Self {
        TensorError::Mover(e)
    }
}
impl From<RunError> for TensorError {
    fn from(e: RunError) -> Self {
        TensorError::Run(e)
    }
}

impl std::fmt::Display for TensorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TensorError::Transport(e) => write!(f, "{e}"),
            TensorError::Mover(e) => write!(f, "{e}"),
            TensorError::Run(e) => write!(f, "{e}"),
            TensorError::OutOfMemory {
                slots,
                free,
                largest,
            } => write!(
                f,
                "no room in GDDR for {slots} tile slots per channel: the channel that refused \
                 them has {free} bytes free, the largest run {largest}"
            ),
            TensorError::Shape(s) => write!(f, "{s}"),
            TensorError::Trace(e) => write!(f, "{e}"),
            TensorError::Elem { op, got, wants } => write!(
                f,
                "{op} takes {wants:?} tensors, not {got:?}: the device does not compute it on \
                 these, and treating their bits as {wants:?} would be wrong"
            ),
        }
    }
}

impl std::error::Error for TensorError {}

pub type Result<T> = std::result::Result<T, TensorError>;

/// How a tensor's tiles are dealt to its channels' regions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Layout {
    /// Tile `t` (row-major) on channel `t % n` at slot `t / n`: every tensor's, by default.
    #[default]
    Interleaved,
    /// A weight laid by column (`docs/guide/storage-formats.md`,
    /// [`tt_isa::dm::record::REF_BY_COLUMN`]): column `c`'s tiles consecutive on channel `c % n`,
    /// from slot `(c / n) * rows` there, `n` the placement's channels: the chip's, or for a
    /// weight of fewer columns than the chip has channels, one channel a column
    /// ([`DramAlloc::alloc_laid`]). A decode product reads each of its columns in large
    /// pieces; a block reads it a tile at a time, as it reads an interleaved one. Only a
    /// [`tt_isa::dm::record::GATHER`] reads it on the card; host paths address it by
    /// [`Placement::slot`].
    ByColumn,
}

/// A weight laid by column may take one part in this many more than interleaved
/// ([`Layout::for_weight`]).
const COLUMN_SLACK: usize = 256;

impl Layout {
    /// How a weight of `[rows, cols]` tiles over `n` channels is laid when `wanted`: by column
    /// only where that takes no more slots a channel than interleaved, or [`COLUMN_SLACK`] more.
    /// Every channel's region is `cols.div_ceil(n)` columns, so a column count that is not a multiple
    /// of `n` leaves up to a column a channel empty (a weight's bytes held once, plus that, which
    /// grows with the model: the 135M's 18-column weights took 38 MB more); such a weight stays
    /// interleaved, but for one of so many columns that the empty ones are nothing beside it (half a
    /// vocabulary of 202,048: 3,157 columns, 0.1% more).
    ///
    /// A weight of fewer columns than channels is laid by column too: on one channel a column
    /// ([`DramAlloc::alloc_laid`]), `rows` slots on each of `cols` channels, its bytes once. A
    /// one-row product then reads each column in large pieces where it read a tile an entry
    /// (Inkling's message gates' `[144, 2]`-tile `D`: 288 entries an op).
    pub fn for_weight(wanted: Layout, [rows, cols]: [usize; 2], n: usize) -> Layout {
        let fits = || {
            let by_column = cols.div_ceil(n).checked_mul(rows)?;
            let tiles = rows.checked_mul(cols)?;
            let flat = tiles.div_ceil(n);
            Some(tiles > 0 && by_column <= flat + flat / COLUMN_SLACK)
        };
        let narrow = rows > 0 && cols > 0 && cols < n;
        match wanted {
            Layout::ByColumn if n > 0 && (narrow || fits() == Some(true)) => Layout::ByColumn,
            _ => Layout::Interleaved,
        }
    }
}

/// Where one tensor's tiles are: a region of `slots` slots at `base[i]` on
/// each of `channels[i]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placement {
    channels: Vec<DramChannel>,
    base: Vec<u64>,
    slots: u64,
    slot_bytes: u64,
    tiles: usize,
    /// A view's first tile within the allocation it borrows from.
    first: usize,
    /// Laid by column ([`Layout::ByColumn`]): the grid's `[rows, columns]` in tiles; `None`
    /// interleaved.
    by_column: Option<[usize; 2]>,
    /// Did this placement allocate its slots? A view ([`DramTensor::rows_view`])
    /// did not, and freeing it gives nothing back.
    owned: bool,
    /// When its slots were allocated, in the allocator's order (a view's are its parent's):
    /// what a [`FreeSnapshot`] tells apart from its own moment.
    serial: u64,
}

impl Placement {
    /// The bytes it takes on each of its channels.
    pub(crate) fn channel_bytes(&self) -> u64 {
        self.slots * self.slot_bytes
    }

    /// How its tiles are dealt ([`Layout`]).
    pub fn layout(&self) -> Layout {
        match self.by_column {
            Some(_) => Layout::ByColumn,
            None => Layout::Interleaved,
        }
    }

    /// Its bytes in a snapshot (`Session::take_snapshot`); [`Placement::read_from`] reads them back.
    pub(crate) fn write_to(&self, w: &mut Writer) {
        w.all(&self.channels, |w, c| w.u64(c.index().into()));
        w.all(&self.base, |w, &b| w.u64(b));
        w.u64(self.slots);
        w.u64(self.slot_bytes);
        w.len(self.tiles);
        w.len(self.first);
        w.flag(self.by_column.is_some());
        self.by_column.iter().flatten().for_each(|&n| w.len(n));
        w.flag(self.owned);
        w.u64(self.serial);
    }

    /// What [`Placement::write_to`] wrote, its channels among `of`, the chip's.
    pub(crate) fn read_from(r: &mut Reader, of: &[DramChannel]) -> Option<Placement> {
        Some(Placement {
            channels: r.all(|r| {
                let c = r.u64()?;
                of.iter().copied().find(|k| u64::from(k.index()) == c)
            })?,
            base: r.all(Reader::u64)?,
            slots: r.u64()?,
            slot_bytes: r.u64()?,
            tiles: r.size()?,
            first: r.size()?,
            by_column: match r.flag()? {
                true => Some([r.size()?, r.size()?]),
                false => None,
            },
            owned: r.flag()?,
            serial: r.u64()?,
        })
        .filter(|p| p.base.len() == p.channels.len())
    }

    pub(crate) fn tensor_ref(&self, ct: usize) -> TensorRef {
        let col_tiles = match self.by_column {
            Some([rows, cols]) => {
                assert_eq!(
                    ct, cols,
                    "a tensor laid by column is named with its own grid"
                );
                rows as u32
            }
            None => 0,
        };
        // An interleaved tensor of BF16 slots names them, so a record that steps by its slots
        // (`READ_RUN`, `WRITE_RUN`, `SCATTER`) steps by 2,112 bytes and every other record refuses
        // it. A packed tensor laid by column, or of BFP slots, names none: only a `GATHER` reads
        // those, by its format flags.
        let slot = if col_tiles == 0
            && self.slot_bytes == tt_isa::dm::BF16_TILE_SLOT
            && PROBE_UNNAMED_SLOT.load(std::sync::atomic::Ordering::Relaxed) != self.serial + 1
        {
            tt_isa::dm::BF16_TILE_SLOT as u32
        } else {
            0
        };
        let mut r = TensorRef {
            n: self.channels.len() as u8,
            first: self.first as u32,
            ct: ct as u32,
            col_tiles,
            slot,
            ..TensorRef::default()
        };
        for (i, (c, b)) in self.channels.iter().zip(&self.base).enumerate() {
            r.channels[i] = c.index();
            r.base[i] = *b as u32;
        }
        // The control: the card reads by the reference's layout, so a rotated one misreads.
        if col_tiles != 0 && PROBE_COLUMN_SHIFT.load(std::sync::atomic::Ordering::Relaxed) {
            let n = self.channels.len();
            r.channels[..n].rotate_left(1);
            r.base[..n].rotate_left(1);
        }
        r
    }
    pub(crate) fn borrowed_tiles(&self, first: usize, tiles: usize) -> Self {
        Self {
            first: self.first + first,
            tiles,
            owned: false,
            ..self.clone()
        }
    }
    /// Did this placement allocate its slots, or is it a view of another's?
    pub fn owned(&self) -> bool {
        self.owned
    }

    /// Tile `t`'s slot.
    pub fn slot(&self, t: usize) -> DramRange {
        assert!(t < self.tiles, "tile {t} of {}", self.tiles);
        let t = t + self.first;
        let n = self.channels.len();
        let (c, i) = match self.by_column {
            Some([rows, cols]) => {
                let (r, col) = (t / cols, t % cols);
                (col % n, ((col / n) * rows + r) as u64)
            }
            None => (t % n, (t / n) as u64),
        };
        self.channels[c]
            .range(self.base[c] + i * self.slot_bytes, self.slot_bytes)
            .expect("the allocator placed every slot inside its channel")
    }

    pub fn tiles(&self) -> usize {
        self.tiles
    }

    /// Each channel's share of the slots, in the order tiles are dealt to them: `(the chip's
    /// channel index, offset, bytes)`. A view's are its allocation's.
    pub(crate) fn extents(&self) -> impl Iterator<Item = (u8, u64, u64)> + '_ {
        let bytes = self.slots * self.slot_bytes;
        self.channels
            .iter()
            .zip(&self.base)
            .map(move |(c, &b)| (c.index(), b, bytes))
    }

    /// Bytes a tile's slot takes.
    pub(crate) fn slot_bytes(&self) -> u64 {
        self.slot_bytes
    }

    /// Do `self` and `other` name slots of one allocation (a view and what it borrows, or the
    /// same tensor twice)?
    pub(crate) fn same_allocation(&self, other: &Placement) -> bool {
        self.channels == other.channels && self.base == other.base
    }

    /// Are `self` and `other` one allocation by when it was made, not where: where a capture
    /// reuses its own tensors' GDDR (`DramAlloc::start_pool`), a later tensor can take an earlier
    /// one's slots, base for base.
    pub(crate) fn same_serial(&self, other: &Placement) -> bool {
        self.serial == other.serial
    }

    /// The allocation's serial, shared by its views ([`crate::graph::TensorId`]).
    pub(crate) fn serial(&self) -> u64 {
        self.serial
    }

    /// A placement known only by its serial, for the graph's unit tests.
    #[cfg(test)]
    pub(crate) fn with_serial(serial: u64) -> Placement {
        Placement {
            channels: Vec::new(),
            base: Vec::new(),
            slots: 0,
            slot_bytes: 0,
            tiles: 0,
            first: 0,
            by_column: None,
            owned: true,
            serial,
        }
    }

    /// The whole of a one-channel placement's slots ([`DramAlloc::alloc_on`]).
    pub(crate) fn region(&self) -> Option<DramRange> {
        match self.channels[..] {
            [c] => c.range(self.base[0], self.slots * self.slot_bytes),
            _ => None,
        }
    }
}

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
    pub(crate) fn was_free(&self, p: &Placement) -> bool {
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
    log: Option<Vec<Placement>>,
    /// The next placement's [`Placement::serial`].
    serial: u64,
    /// A capture's own freed slots, while it reuses them ([`DramAlloc::start_pool`]).
    pool: Option<Pool>,
    /// How many callers now make what outlives an open capture ([`DramAlloc::keep_past_capture`]).
    keeping: u32,
    /// The channel the next narrow weight laid by column starts on ([`DramAlloc::alloc_laid`]):
    /// each starts where the last ended, so narrow weights spread over every channel.
    narrow_next: usize,
}

/// A paused capture's log and pool ([`DramAlloc::suspend`]).
#[derive(Debug)]
pub(crate) struct Suspended {
    log: Option<Vec<Placement>>,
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

/// What a capture's pool keeps of its card's exchanges with another card
/// (`crate::mesh::Mesh::exchange_many`). The other card's E1 writes a landing tensor from when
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
#[derive(Debug, Default)]
struct Exchanges {
    /// How many both cards took part in.
    made: u64,
    /// Set while a landing tensor is allocated.
    landing: bool,
    /// Each landing tensor's exchange, by its serial.
    landings: std::collections::HashMap<u64, u64>,
    /// Landing tensors given back: at which count, where, and how long on a channel.
    landed: Vec<(u64, Vec<u64>, u64)>,
    /// The count when each tensor was last sent, by its serial.
    sent: std::collections::HashMap<u64, u64>,
    /// Sent tensors given back too early to reuse: from which count, as `landed`, and the serial.
    held: Vec<(u64, Vec<u64>, u64, u64)>,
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

    /// `f`'s allocations are landing tensors: the other card writes them ([`Exchanges`]).
    pub(crate) fn landing<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        if let Some(pool) = self.pool.as_mut() {
            pool.exchanges.landing = true;
        }
        let out = f(self);
        if let Some(pool) = self.pool.as_mut() {
            pool.exchanges.landing = false;
        }
        out
    }

    /// The card's ops so far end in an exchange that sends `sent`, `both` where each card sends the
    /// other something: only then does its end say the other card has reached it.
    pub(crate) fn note_exchange<'a>(
        &mut self,
        sent: impl Iterator<Item = &'a Placement>,
        both: bool,
    ) {
        let Some(pool) = self.pool.as_mut() else {
            return;
        };
        let x = &mut pool.exchanges;
        x.sent.extend(sent.map(|p| (p.serial, x.made)));
        if !both {
            return;
        }
        x.made += 1;
        let made = x.made;
        let (due, held) = std::mem::take(&mut x.held)
            .into_iter()
            .partition::<Vec<_>, _>(|h| h.0 <= made);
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
    pub(crate) fn note_host_written(&mut self, p: &Placement) {
        if let Some(pool) = self.pool.as_mut() {
            pool.uploads.insert(p.serial);
        }
    }

    /// Give `p`'s slots to the capture's pool if they are its own to reuse: allocated during the
    /// capture, not by an upload. `false` (nothing done) otherwise, or with no pool.
    pub(crate) fn give_to_pool(&mut self, p: &Placement) -> bool {
        let Some(pool) = self.pool.as_mut() else {
            return false;
        };
        if !p.owned || p.serial < pool.from || pool.uploads.contains(&p.serial) {
            return false;
        }
        let x = &mut pool.exchanges;
        let bytes = p.slots * p.slot_bytes;
        let every = p.channels == self.channels;
        if let Some(&e) = x.landings.get(&p.serial) {
            let from = if e == 0 { u64::MAX } else { x.made };
            x.landed.push((from, p.base.clone(), bytes));
            return true;
        }
        if let Some(&at) = x.sent.get(&p.serial) {
            if !every {
                return false;
            }
            if x.made < at + 2 {
                x.held.push((at + 2, p.base.clone(), bytes, p.serial));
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
        let kept = x.landed.into_iter().map(|(_, base, bytes)| (base, bytes));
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
    pub(crate) fn set_state(&mut self, free: FreeSnapshot, narrow_next: usize) {
        debug_assert!(self.at_rest() && free.channels == self.channels);
        (self.free, self.serial) = (free.free, free.serial);
        self.narrow_next = narrow_next;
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
    pub(crate) fn logged(&self) -> &[Placement] {
        self.log.as_deref().unwrap_or(&[])
    }

    /// What was allocated since [`DramAlloc::start_log`], and stop keeping it.
    pub(crate) fn take_log(&mut self) -> Vec<Placement> {
        self.log.take().unwrap_or_default()
    }

    /// `bytes` contiguous on channel `channel` (an index into the chip's
    /// channels), in whole slots: a trace's stream (`crate::trace`).
    pub fn alloc_on(&mut self, channel: usize, bytes: u64) -> Result<Placement> {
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
        Ok(Placement {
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
                    return self.alloc_narrow([rows, cols], slot_bytes);
                }
                let mut p = self.alloc_slots(cols.div_ceil(n) * n * rows, slot_bytes)?;
                debug_assert_eq!(p.slots, (cols.div_ceil(n) * rows) as u64);
                (p.tiles, p.by_column) = (tiles, Some([rows, cols]));
                if let Some(log) = &mut self.log {
                    if let Some(last) = log.last_mut().filter(|l| l.serial == p.serial) {
                        *last = p.clone();
                    }
                }
                Ok(p)
            }
        }
    }

    /// A narrow grid by column ([`DramAlloc::alloc_laid`]): column `c` on channel
    /// `(narrow_next + c) % n`, `rows` slots there, from the free lists (as [`DramAlloc::alloc_on`]:
    /// a capture's pool is for grids on every channel).
    fn alloc_narrow(&mut self, [rows, cols]: [usize; 2], slot_bytes: u64) -> Result<Placement> {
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
        let p = Placement {
            channels: chosen.iter().map(|&i| self.channels[i]).collect(),
            base,
            slots,
            slot_bytes,
            tiles: rows * cols,
            first: 0,
            by_column: Some([rows, cols]),
            owned: true,
            serial: self.serial - 1,
        };
        if let Some(log) = &mut self.log {
            log.push(p.clone());
        }
        Ok(p)
    }

    /// Room for `tiles` tile slots, interleaved.
    pub fn alloc(&mut self, tiles: usize) -> Result<Placement> {
        self.alloc_slots(tiles, TILE_SLOT)
    }

    /// Format-aware tile allocation. The slot includes its header/alignment;
    /// it must preserve the NoC's 64-byte read alignment on every channel.
    pub(crate) fn alloc_slots(&mut self, tiles: usize, slot_bytes: u64) -> Result<Placement> {
        if slot_bytes == 0 || slot_bytes % tt_isa::dram::ALIGN != 0 {
            return Err(TensorError::Shape("unaligned physical tile slot".into()));
        }
        let n = self.channels.len();
        let slots = (tiles.max(1)).div_ceil(n) as u64;
        let bytes = slots * slot_bytes;
        // A capture's freed slots first, where every channel has the room (no placement takes
        // some channels from the pool and some from the free lists).
        if let Some(pool) = self.pool.as_mut().filter(|p| p.exchanges.landing) {
            let x = &mut pool.exchanges;
            let made = x.made;
            x.landings.insert(self.serial, made);
            let whole = x.landed.iter().position(|l| l.0 < made && l.2 == bytes);
            if let Some(i) = whole {
                let base = x.landed.swap_remove(i).1;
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

    /// The placement [`DramAlloc::alloc_slots`] made at `base`, given its serial and logged.
    fn placed(&mut self, base: Vec<u64>, slots: u64, slot_bytes: u64, tiles: usize) -> Placement {
        self.serial += 1;
        let p = Placement {
            channels: self.channels.clone(),
            base,
            slots,
            slot_bytes,
            tiles,
            first: 0,
            by_column: None,
            owned: true,
            serial: self.serial - 1,
        };
        if let Some(log) = &mut self.log {
            log.push(p.clone());
        }
        p
    }

    /// Give `p`'s slots back; nothing, for a view. What an open capture made goes back to its pool, as an op
    /// refused after its result was placed gives that back: the slots may be other traces' scratch, or ones that an
    /// earlier op of the capture writes at each replay.
    pub fn free(&mut self, p: &Placement) {
        if !p.owned || self.give_to_pool(p) {
            return;
        }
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

/// What a tensor's padding holds: the datums of its edge tiles past its last
/// row or column. A tensor with no ragged edge has none, and is always
/// [`Pad::Zero`] (`DramTensor::set_pad`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Pad {
    /// Zeros, of either sign: the identity of a sum, so a matmul's `K` and a
    /// column sum may run over it.
    Zero,
    /// Whatever an op left there.
    Undefined,
}

/// What an op needs of an input's padding.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PadNeed {
    /// Nothing: the op never lets padding reach a real datum.
    Any,
    /// [`Pad::Zero`].
    Zero,
}

/// An op's padding rules, as data: what it needs of each input's padding and
/// what it leaves in its output's, from the op's algebra (`f(0) == 0` is a
/// fact about `f`). Part of every device op's definition
/// (`docs/guide/adding-an-op.md`, "Padding declared").
pub trait OpPadding {
    fn requires(&self, input: usize) -> PadNeed;
    /// The output's padding, given the inputs' tensors (their pads and shapes).
    fn produces(&self, inputs: &[&DramTensor]) -> Pad;
}

/// What a tensor's 32-bit datums are (`isa-coverage.md` D3). The device
/// moves all three alike -- the FP32-coded unpack to `Dst` and pack back carry
/// every bit pattern unchanged (`step26_sfpu_isa`'s `INT32` pass-through
/// case) -- so the tag says only what an op may compute on.
///
/// - `I32` is two's complement, as the host has it: the unpacker's and
///   packer's `INT32` is sign-magnitude, but nothing converts between formats
///   here, and the SFPU's integer arithmetic (`SFPIADD`) is two's complement,
///   so the raw bits are the useful form -- and `i32::MIN` has one.
/// - `Bool` is `0` or `1` as an `I32` (never `1.0`: an FP32 op sees `1` as a
///   denormal and would flush it).
///
/// `Packed` is the exception: a weight stored in fewer bytes than FP32, tiles of its
/// [`TileFormat`] in slots of that format's size (BF16, `docs/guide/storage-formats.md`; or
/// BFP8/4/2), which only a product reads, as its `B` ([`SrcRoute::Tf32WithB`]); every other op
/// refuses it by its elem. The format is the edge's (`docs/learnings/dataflow-compiler.md` §4).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Elem {
    F32,
    I32,
    Bool,
    Packed(TileFormat),
}

impl Elem {
    /// A weight stored BF16.
    pub const BF16: Elem = Elem::Packed(TileFormat::BF16);
}

/// The packed formats, as a snapshot numbers them ([`DramTensor::write_to`]).
const PACKED: [TileFormat; 6] = [
    TileFormat::FP32,
    TileFormat::BF16,
    TileFormat::FP16,
    TileFormat::BFP8,
    TileFormat::BFP4,
    TileFormat::BFP2,
];

/// A `[rows, cols]` matrix of 32-bit datums in GDDR, tiled, FP32 unless
/// [`DramTensor::elem`] says otherwise. See the module documentation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DramTensor {
    pub rows: usize,
    pub cols: usize,
    pub elem: Elem,
    pub placement: Placement,
    /// What the padding holds. Behind a cell because filling it changes no
    /// element of the tensor: the session refreshes it through a shared
    /// reference ([`DramTensor::set_pad`]).
    pub(crate) pad: std::cell::Cell<Pad>,
}

impl DramTensor {
    /// Its shape, format, padding and place in a snapshot (`Session::take_snapshot`), not its values.
    #[doc(hidden)]
    pub fn write_to(&self, w: &mut Writer) {
        w.len(self.rows);
        w.len(self.cols);
        match self.elem {
            Elem::F32 => w.u64(0),
            Elem::I32 => w.u64(1),
            Elem::Bool => w.u64(2),
            Elem::Packed(f) => {
                let at = PACKED.iter().position(|&p| p == f);
                w.len(3 + at.expect("every packed format is listed"));
            }
        }
        w.flag(self.pad() == Pad::Zero);
        self.placement.write_to(w);
    }

    /// What [`DramTensor::write_to`] wrote, on a chip of the channels `of`.
    #[doc(hidden)]
    pub fn read_from(r: &mut Reader, of: &[DramChannel]) -> Option<DramTensor> {
        let (rows, cols) = (r.size()?, r.size()?);
        let elem = match r.size()? {
            0 => Elem::F32,
            1 => Elem::I32,
            2 => Elem::Bool,
            n => Elem::Packed(*PACKED.get(n - 3)?),
        };
        let pad = std::cell::Cell::new(match r.flag()? {
            true => Pad::Zero,
            false => Pad::Undefined,
        });
        Some(DramTensor {
            rows,
            cols,
            elem,
            placement: Placement::read_from(r, of)?,
            pad,
        })
    }

    /// What the padding holds.
    pub fn pad(&self) -> Pad {
        self.pad.get()
    }

    /// Record what the padding holds. A tensor with no ragged edge has no
    /// padding, which is trivially zero.
    pub fn set_pad(&self, pad: Pad) {
        self.pad
            .set(if self.has_padding() { pad } else { Pad::Zero });
    }

    /// Does any tile hold datums past the last row or column?
    pub fn has_padding(&self) -> bool {
        self.rows % 32 != 0 || self.cols % 32 != 0
    }

    /// Tile rows and columns.
    pub fn grid(&self) -> [usize; 2] {
        [self.rows.div_ceil(32), self.cols.div_ceil(32)]
    }

    /// This tensor as an op record names it (`tt_isa::dm::record::TensorRef`).
    pub fn tensor_ref(&self) -> TensorRef {
        self.placement.tensor_ref(self.grid()[1])
    }

    /// The slot of tile `(i, j)`.
    pub fn tile(&self, i: usize, j: usize) -> DramRange {
        let [_, ct] = self.grid();
        self.placement.slot(i * ct + j)
    }

    /// The format of this tensor's tiles: FP32 for every elem but a packed weight's.
    pub fn format(&self) -> TileFormat {
        match self.elem {
            Elem::Packed(format) => format,
            Elem::F32 | Elem::I32 | Elem::Bool => TileFormat::FP32,
        }
    }

    /// A BFP tensor's slots as a stored BFP weight ([`Elem::Packed`]): a product's `B`
    /// ([`SrcRoute::Tf32WithB`]). A BFP tensor's padding is zero.
    pub fn from_bfp(t: crate::bfp::BfpTensor) -> Self {
        let d = DramTensor {
            rows: t.rows(),
            cols: t.cols(),
            elem: Elem::Packed(TileFormat::new(t.format().l1_format())),
            placement: t.placement,
            pad: std::cell::Cell::new(Pad::Undefined),
        };
        d.set_pad(Pad::Zero);
        d
    }

    /// A BF16 tensor's slots as a stored BF16 weight ([`Elem::BF16`]): a product's `B`
    /// ([`SrcRoute::Tf32WithB`]), whose padding is `pad`.
    pub fn from_bf16(t: crate::bf16::Bf16Tensor, pad: Pad) -> Self {
        let d = DramTensor {
            rows: t.rows,
            cols: t.cols,
            elem: Elem::BF16,
            placement: t.placement,
            pad: std::cell::Cell::new(Pad::Undefined),
        };
        d.set_pad(pad);
        d
    }

    /// A stored BFP weight's slots as a [`crate::bfp::BfpTensor`] (the same allocation, for the
    /// BFP ops: widening, downloading, copying); `None` for any other elem.
    pub fn as_bfp(&self) -> Option<crate::bfp::BfpTensor> {
        let Elem::Packed(format) = self.elem else {
            return None;
        };
        let format = crate::bfp::BfpFormat::of(format)?;
        Some(crate::bfp::BfpTensor::from_parts(
            self.rows,
            self.cols,
            format,
            self.placement.clone(),
        ))
    }

    /// A stored BF16 weight's slots as a [`crate::bf16::Bf16Tensor`] (the same allocation,
    /// for the BF16 ops: widening, downloading); `None` for any other elem.
    pub fn as_bf16(&self) -> Option<crate::bf16::Bf16Tensor> {
        (self.elem == Elem::BF16).then(|| crate::bf16::Bf16Tensor {
            rows: self.rows,
            cols: self.cols,
            placement: self.placement.clone(),
        })
    }

    /// Allocate a `[rows, cols]` FP32 tensor, contents undefined.
    pub fn alloc(alloc: &mut DramAlloc, rows: usize, cols: usize) -> Result<Self> {
        Self::alloc_elem(alloc, rows, cols, Elem::F32)
    }

    /// Allocate a `[rows, cols]` tensor of `elem`, contents undefined. A BF16 tensor takes BF16
    /// slots (2,112 bytes a tile, half an FP32 tile's), which its reference names
    /// ([`tt_isa::dm::record::TensorRef::slot`]); every other elem an FP32 tile's.
    pub fn alloc_elem(alloc: &mut DramAlloc, rows: usize, cols: usize, elem: Elem) -> Result<Self> {
        let tiles = rows.div_ceil(32).max(1) * cols.div_ceil(32).max(1);
        let slot = match elem {
            Elem::BF16 => tt_isa::dm::BF16_TILE_SLOT,
            _ => TILE_SLOT,
        };
        let t = DramTensor {
            rows,
            cols,
            elem,
            placement: alloc.alloc_slots(tiles, slot)?,
            pad: std::cell::Cell::new(Pad::Undefined),
        };
        t.set_pad(Pad::Undefined);
        Ok(t)
    }

    /// Upload row-major `values`: tilized on the host once, then one bulk
    /// write per channel.
    pub fn upload<T: Transport>(
        dev: &mut Device<T>,
        w: &Window,
        alloc: &mut DramAlloc,
        values: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        let bits: Vec<u32> = values.iter().map(|v| v.to_bits()).collect();
        Self::upload_bits(dev, w, alloc, &bits, rows, cols, Elem::F32)
    }

    /// Upload row-major datums of `elem`, as their bits: an `I32`'s two's
    /// complement, a `Bool`'s `0` or `1` (anything else refused).
    #[allow(clippy::too_many_arguments)]
    pub fn upload_bits<T: Transport>(
        dev: &mut Device<T>,
        w: &Window,
        alloc: &mut DramAlloc,
        values: &[u32],
        rows: usize,
        cols: usize,
        elem: Elem,
    ) -> Result<Self> {
        if values.len() != rows * cols {
            return Err(TensorError::Shape(format!(
                "{} values for a [{rows}, {cols}] tensor",
                values.len()
            )));
        }
        let t = Self::alloc_elem(alloc, rows, cols, elem)?;
        t.write_bits(dev, w, values)?;
        Ok(t)
    }

    /// Refuse a tensor whose slots are not an FP32 tile's (BF16 or BFP tiles: a BF16 tensor's
    /// datums go through `Session::upload_bf16` / `download_bf16`, a BFP one's through its
    /// [`DramTensor::as_bfp`]) where `what` moves 4-byte datums a 4,096-byte tile.
    pub(crate) fn expect_fp32_slots(&self, what: &str) -> Result<()> {
        if self.placement.slot_bytes == TILE_SLOT {
            return Ok(());
        }
        Err(TensorError::Shape(format!(
            "a {:?} tensor in {}-byte slots is not {what}: use its own format's transfer",
            self.elem, self.placement.slot_bytes
        )))
    }

    /// Refuse anything but `want`, naming `op`.
    pub fn expect(&self, op: &str, want: Elem) -> Result<()> {
        if self.elem == want {
            Ok(())
        } else {
            Err(TensorError::Elem {
                op: op.into(),
                got: self.elem,
                wants: want,
            })
        }
    }

    /// Overwrite every datum of this tensor, in its own slots: a trace's input
    /// between replays (`crate::trace`). The padding becomes zero, as an
    /// upload's. A view (rows of another tensor) is refused: its slots are
    /// someone else's.
    pub fn write<T: Transport>(
        &self,
        dev: &mut Device<T>,
        w: &Window,
        values: &[f32],
    ) -> Result<()> {
        self.expect("a write of FP32 values", Elem::F32)?;
        let bits: Vec<u32> = values.iter().map(|v| v.to_bits()).collect();
        self.write_bits(dev, w, &bits)
    }

    /// [`DramTensor::write`] of datums as their bits, whatever the element
    /// type; a `Bool` tensor takes only `0` and `1`.
    pub fn write_bits<T: Transport>(
        &self,
        dev: &mut Device<T>,
        w: &Window,
        values: &[u32],
    ) -> Result<()> {
        let images = self.tile_images(values)?;
        self.write_images(dev, w, &images)
    }

    /// What [`DramTensor::write_bits`] writes: each tile's image
    /// ([`matmul::TILE_IMAGE_BYTES`], header and datums), in tile order,
    /// after every check a write makes.
    pub fn tile_images(&self, values: &[u32]) -> Result<Vec<u8>> {
        self.check_write(values.len(), Some(values))?;
        let tiles = self.placement.tiles;
        let mut out = vec![0u8; tiles * matmul::TILE_IMAGE_BYTES];
        // The tilizer moves bits: every pattern is kept, NaN payloads included.
        matmul::tilize_into(
            |i| values[i],
            self.rows,
            self.cols,
            0..tiles,
            &mut out,
            matmul::TILE_IMAGE_BYTES,
        );
        Ok(out)
    }

    /// The checks every write makes: `len` datums for this tensor, its own
    /// slots (not a view's), and a `Bool` tensor's `bits` only `0` and `1`.
    pub fn check_write(&self, len: usize, bits: Option<&[u32]>) -> Result<()> {
        self.expect_fp32_slots("written as 32-bit datums")?;
        if let (Elem::Bool, Some(values)) = (self.elem, bits) {
            if let Some(i) = values.iter().position(|&v| v > 1) {
                return Err(TensorError::Shape(format!(
                    "a Bool tensor's datum {i} is {:#x}, not 0 or 1",
                    values[i]
                )));
            }
        }
        let (rows, cols) = (self.rows, self.cols);
        if len != rows * cols {
            return Err(TensorError::Shape(format!(
                "{len} values for a [{rows}, {cols}] tensor"
            )));
        }
        if !self.placement.owned {
            return Err(TensorError::Shape(
                "a view's slots are another tensor's: write that one".into(),
            ));
        }
        Ok(())
    }

    /// Write [`DramTensor::tile_images`]'s images to their slots from the
    /// host, through the BAR.
    pub fn write_images<T: Transport>(
        &self,
        dev: &mut Device<T>,
        w: &Window,
        images: &[u8],
    ) -> Result<()> {
        let t = self;
        let img = matmul::TILE_IMAGE_BYTES;
        // Laid by column: each tile to its own slot (a weight's, written once).
        if t.placement.by_column.is_some() {
            for (tile, image) in images.chunks_exact(img).enumerate() {
                let s = t.placement.slot(tile);
                let r = s
                    .channel()
                    .range(s.offset(), img as u64)
                    .expect("inside its slot");
                dev.dram_write(w, r, image)?;
            }
            t.set_pad(Pad::Zero);
            return Ok(());
        }
        let per = t.placement.channels.len();
        let mut regions = vec![vec![0u8; (t.placement.slots * TILE_SLOT) as usize]; per];
        for (tile, image) in images.chunks_exact(img).enumerate() {
            let (c, i) = (tile % per, tile / per);
            let at = i * TILE_SLOT as usize;
            regions[c][at..at + img].copy_from_slice(image);
        }
        // Only the slots tiles occupy: a one-tile tensor has one slot's worth
        // on one channel, not a slot on every channel.
        let tiles = images.len() / img;
        for (c, bytes) in regions.iter().enumerate() {
            let used = tiles / per + usize::from(c < tiles % per);
            if used == 0 {
                continue;
            }
            let bytes = &bytes[..used * TILE_SLOT as usize];
            let r = t.placement.channels[c]
                .range(t.placement.base[c], bytes.len() as u64)
                .expect("allocated");
            dev.dram_write(w, r, bytes)?;
        }
        // `tilize_f32` pads with zeros.
        t.set_pad(Pad::Zero);
        Ok(())
    }

    /// This tensor's slots read as `elem`, a view (nothing copied, nothing freed with it), between
    /// the 32-bit integer types whose words are the same integers: a `Bool`'s canonical `0`/`1`
    /// words are the `I32` `0` and `1`, so a comparison's result is counted by the integer ops
    /// (`Session::route_pages`). Any other pair is refused.
    pub fn retyped(&self, elem: Elem) -> Result<Self> {
        if !matches!(
            (self.elem, elem),
            (Elem::Bool, Elem::I32) | (Elem::I32, Elem::I32) | (Elem::Bool, Elem::Bool)
        ) {
            return Err(TensorError::Elem {
                op: format!("a {:?} tensor read as {elem:?}", self.elem),
                got: self.elem,
                wants: Elem::Bool,
            });
        }
        let v = DramTensor {
            rows: self.rows,
            cols: self.cols,
            elem,
            placement: Placement {
                owned: false,
                ..self.placement.clone()
            },
            pad: self.pad.clone(),
        };
        v.set_pad(self.pad());
        Ok(v)
    }

    /// Rows `[first_row, first_row + rows)` of this tensor, all columns, as a
    /// view of the same slots: nothing is copied. `first_row` must start a tile
    /// row, and the view must end at one or at this tensor's last row. Freeing
    /// the view frees nothing; the caller keeps this tensor alive meanwhile.
    pub fn rows_view(&self, first_row: usize, rows: usize) -> Result<Self> {
        let [_, ct] = self.grid();
        let end = first_row + rows;
        if first_row % 32 != 0
            || (end % 32 != 0 && end != self.rows)
            || end > self.rows
            || rows == 0
        {
            return Err(TensorError::Shape(format!(
                "rows {first_row}..{end} of {} are not whole tile rows",
                self.rows
            )));
        }
        let v = DramTensor {
            rows,
            cols: self.cols,
            elem: self.elem,
            placement: Placement {
                tiles: rows.div_ceil(32) * ct,
                first: self.placement.first + first_row / 32 * ct,
                owned: false,
                ..self.placement.clone()
            },
            pad: self.pad.clone(),
        };
        // A view that stops at a tile row has none of the parent's padding
        // rows, only its padding columns: no better known than the parent's.
        v.set_pad(self.pad());
        Ok(v)
    }

    /// Columns `[first_col, first_col + cols)` of a one-tile-row tensor (at most 32 rows), all
    /// rows, as a view of the same slots: a run of consecutive tiles from a first-tile offset, as
    /// [`DramTensor::rows_view`] is for rows; nothing is copied. A tensor split along `N` over
    /// several cards keeps each card's columns in its view of one whole-width tensor, which a
    /// product writes (`Session::matmul_dram_into`) and an exchange fills
    /// (`crate::mesh::Mesh::exchange_into`): the whole row is then there, with no join op
    /// (`docs/guide/multi-card.md`).
    ///
    /// `first_col` must start a tile column and the view end at one or at this tensor's last
    /// column; the tensor must be interleaved (a tensor laid by column names its tiles by its own
    /// grid). Freeing the view frees nothing; the caller keeps this tensor alive meanwhile.
    ///
    /// **Padding.** The view's tiles are this tensor's, padding rows and all, and a view is made
    /// to be written: this tensor's claim drops to [`Pad::Undefined`] (a later op that needs zero
    /// padding repairs a copy), and the view starts with the claim this tensor had. Never the
    /// reverse: nothing written through a view raises its parent's claim.
    pub fn cols_view(&self, first_col: usize, cols: usize) -> Result<Self> {
        let end = first_col + cols;
        if self.rows > 32 || self.rows == 0 {
            return Err(TensorError::Shape(format!(
                "a column view of [{}, {}]: only a tensor of one tile row has its columns' \
                 tiles consecutive",
                self.rows, self.cols
            )));
        }
        if first_col % 32 != 0
            || (end % 32 != 0 && end != self.cols)
            || end > self.cols
            || cols == 0
        {
            return Err(TensorError::Shape(format!(
                "columns {first_col}..{end} of {} are not whole tile columns",
                self.cols
            )));
        }
        if self.placement.by_column.is_some() {
            return Err(TensorError::Shape(
                "a column view of a tensor laid by column: its tiles are named by its own grid"
                    .into(),
            ));
        }
        let claim = self.pad();
        let v = DramTensor {
            rows: self.rows,
            cols,
            elem: self.elem,
            placement: self
                .placement
                .borrowed_tiles(first_col / 32, cols.div_ceil(32)),
            pad: std::cell::Cell::new(claim),
        };
        v.set_pad(claim);
        self.set_pad(Pad::Undefined);
        Ok(v)
    }

    /// This interleaved tensor's tiles, in their order, as a `[rows, cols]` tensor of as many tiles
    /// (`rows` and `cols` need not be this tensor's, nor whole tiles): a view, nothing copied or
    /// owned. An element-wise op over whole tiles reads it as it would this tensor, so a
    /// tensor-parallel engine sends a chunk's `[m, n]` partial as one run of a one-row destination
    /// (`burn_tt::tp`'s cards' sum). Its claim is [`Pad::Undefined`]: its padding is wherever this
    /// tensor's ragged tiles put it.
    pub fn tiles_view(&self, rows: usize, cols: usize) -> Result<Self> {
        self.tiles_shape(rows, cols)?;
        Ok(DramTensor {
            rows,
            cols,
            elem: self.elem,
            placement: self.placement.borrowed_tiles(0, self.placement.tiles),
            pad: std::cell::Cell::new(Pad::Undefined),
        })
    }

    /// [`DramTensor::tiles_view`], this tensor's slots and all: a `[rows, cols]` tensor that owns
    /// what this one did.
    pub fn into_tiles(self, rows: usize, cols: usize) -> Result<Self> {
        self.tiles_shape(rows, cols)?;
        Ok(DramTensor {
            rows,
            cols,
            elem: self.elem,
            placement: self.placement,
            pad: std::cell::Cell::new(Pad::Undefined),
        })
    }

    fn tiles_shape(&self, rows: usize, cols: usize) -> Result<()> {
        if self.placement.by_column.is_some()
            || rows == 0
            || cols == 0
            || rows.div_ceil(32) * cols.div_ceil(32) != self.placement.tiles
        {
            return Err(TensorError::Shape(format!(
                "the {} tiles of [{}, {}] as [{rows}, {cols}] (an interleaved tensor's tiles, as \
                 many)",
                self.placement.tiles, self.rows, self.cols
            )));
        }
        Ok(())
    }

    /// `[rows, cols]` (`rows` at most 32) over this one-tile-row tensor's consecutive tiles from
    /// tile column `first_col / 32`: a column view ([`DramTensor::cols_view`]) of any width and
    /// height its tiles hold, ragged last column included. A tensor-parallel engine's gather
    /// destinations are such views of one reserved tensor a card (`burn_tt::tp`). Its claim is
    /// [`Pad::Undefined`], and its parent's drops to it, as for `cols_view`.
    pub fn run_view(&self, first_col: usize, rows: usize, cols: usize) -> Result<Self> {
        let [rt, ct] = self.grid();
        if rt != 1
            || !(1..=32).contains(&rows)
            || first_col % 32 != 0
            || cols == 0
            || first_col / 32 + cols.div_ceil(32) > ct
        {
            return Err(TensorError::Shape(format!(
                "a [{rows}, {cols}] run of tiles from column {first_col} of [{}, {}]",
                self.rows, self.cols
            )));
        }
        if self.placement.by_column.is_some() {
            return Err(TensorError::Shape(
                "a run of tiles of a tensor laid by column: its tiles are named by its own grid"
                    .into(),
            ));
        }
        let v = DramTensor {
            rows,
            cols,
            elem: self.elem,
            placement: self
                .placement
                .borrowed_tiles(first_col / 32, cols.div_ceil(32)),
            pad: std::cell::Cell::new(Pad::Undefined),
        };
        v.set_pad(Pad::Undefined);
        self.set_pad(Pad::Undefined);
        Ok(v)
    }

    /// `[rows, cols]` (`rows` at most this tensor's) over this one-tile-row tensor's consecutive
    /// tiles from tile column `first_col / 32`, **to be read**: a prefix of a row (a padded
    /// vocabulary's logits narrowed to the real one, `[1, 201024]` to `[1, 200058]`) with nothing
    /// copied. Where [`DramTensor::run_view`] is made to be written, this one leaves its parent's
    /// claim as it is, and claims [`Pad::Undefined`] itself unless it ends where its parent does
    /// (then its parent's claim): the datums past its last column or row are its parent's real
    /// ones. Since it owns no slots, an op that needs zero padding repairs a copy of it, never its
    /// tiles (`Session::meet`), so no repair writes the parent's columns. Freeing it frees nothing;
    /// the caller keeps this tensor alive meanwhile.
    pub fn read_view(&self, first_col: usize, rows: usize, cols: usize) -> Result<Self> {
        let [rt, ct] = self.grid();
        if rt != 1
            || !(1..=self.rows).contains(&rows)
            || first_col % 32 != 0
            || cols == 0
            || first_col + cols > self.cols
        {
            return Err(TensorError::Shape(format!(
                "a [{rows}, {cols}] read view from column {first_col} of [{}, {}]",
                self.rows, self.cols
            )));
        }
        debug_assert!(first_col / 32 + cols.div_ceil(32) <= ct);
        if self.placement.by_column.is_some() {
            return Err(TensorError::Shape(
                "a read view of a tensor laid by column: its tiles are named by its own grid"
                    .into(),
            ));
        }
        let claim = match rows == self.rows && first_col + cols == self.cols {
            true => self.pad(),
            false => Pad::Undefined,
        };
        let v = DramTensor {
            rows,
            cols,
            elem: self.elem,
            placement: self
                .placement
                .borrowed_tiles(first_col / 32, cols.div_ceil(32)),
            pad: std::cell::Cell::new(claim),
        };
        v.set_pad(claim);
        Ok(v)
    }

    /// This tensor's slots under a second name that owns none of them: freeing it frees nothing
    /// (an op's result written into a tensor the caller holds).
    pub(crate) fn alias(&self) -> Self {
        DramTensor {
            rows: self.rows,
            cols: self.cols,
            elem: self.elem,
            placement: self.placement.borrowed_tiles(0, self.placement.tiles),
            pad: self.pad.clone(),
        }
    }

    /// Tile `k`'s slot, in tile order (row-major over the grid).
    pub fn slot(&self, k: usize) -> DramRange {
        self.placement.slot(k)
    }

    /// Row-major values from tiles' datums packed in tile order, 4 KiB each
    /// (what [`host_dma_jobs`]'s downloads leave in host memory).
    pub fn from_packed(&self, packed: &[u8]) -> Vec<f32> {
        matmul::detilize_packed(packed, self.rows, self.cols)
    }

    /// Download to row-major values: one bulk read per channel, or, for a
    /// view or a small tensor, only what its data occupies.
    pub fn download<T: Transport>(&self, dev: &mut Device<T>, w: &Window) -> Result<Vec<f32>> {
        self.expect("a download as FP32 values", Elem::F32)?;
        self.download_any(dev, w)
    }

    /// Download to row-major datums as their bits, whatever the element type.
    pub fn download_bits<T: Transport>(&self, dev: &mut Device<T>, w: &Window) -> Result<Vec<u32>> {
        Ok(self
            .download_any(dev, w)?
            .iter()
            .map(|v| v.to_bits())
            .collect())
    }

    fn download_any<T: Transport>(&self, dev: &mut Device<T>, w: &Window) -> Result<Vec<f32>> {
        self.expect_fp32_slots("read as 32-bit datums")?;
        // A small tensor, or a view: tile by tile, and of each tile only the
        // faces and face rows its data reaches -- a `[1, n]` row is 64 bytes
        // from each of two faces, not 4 KiB per tile.
        if self.placement.first != 0
            || self.placement.tiles < 2 * self.placement.channels.len()
            || self.placement.by_column.is_some()
        {
            let [rt, ct] = self.grid();
            let mut packed = vec![0u8; self.placement.tiles * 4096];
            for i in 0..rt {
                let rows = (self.rows - 32 * i).min(32);
                for j in 0..ct {
                    let cols = (self.cols - 32 * j).min(32);
                    let s = self.tile(i, j);
                    let tile = &mut packed[(i * ct + j) * 4096..][..4096];
                    for (fr, fc) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                        if 16 * fr >= rows || 16 * fc >= cols {
                            continue;
                        }
                        let face_rows = (rows - 16 * fr).min(16);
                        let at = ((fr * 2 + fc) * 256 * 4) as u64;
                        let len = face_rows * 16 * 4;
                        let r = s
                            .channel()
                            .range(s.offset() + TILE_DATA + at, len as u64)
                            .expect("in the slot");
                        dev.dram_read(w, r, &mut tile[at as usize..at as usize + len])?;
                    }
                }
            }
            return Ok(matmul::detilize_packed(&packed, self.rows, self.cols));
        }
        let per = self.placement.channels.len();
        let mut regions = Vec::with_capacity(per);
        for c in 0..per {
            let r = self.placement.channels[c]
                .range(self.placement.base[c], self.placement.slots * TILE_SLOT)
                .expect("allocated");
            let mut bytes = vec![0u8; r.len() as usize];
            dev.dram_read(w, r, &mut bytes)?;
            regions.push(bytes);
        }
        let mut packed = Vec::with_capacity(self.placement.tiles * 4096);
        for tile in 0..self.placement.tiles {
            let (c, i) = (tile % per, tile / per);
            let at = i * TILE_SLOT as usize + TILE_DATA as usize;
            packed.extend_from_slice(&regions[c][at..at + 4096]);
        }
        Ok(matmul::detilize_packed(&packed, self.rows, self.cols))
    }

    /// Download every datum of every tile, padding included, as a row-major
    /// `[32 * rt, 32 * ct]` matrix: what the hardware sees, for checking what
    /// [`DramTensor::pad`] claims.
    pub fn download_padded<T: Transport>(
        &self,
        dev: &mut Device<T>,
        w: &Window,
    ) -> Result<Vec<f32>> {
        let [rt, ct] = self.grid();
        let mut packed = vec![0u8; rt * ct * 4096];
        for i in 0..rt {
            for j in 0..ct {
                let s = self.tile(i, j);
                let r = s
                    .channel()
                    .range(s.offset() + TILE_DATA, 4096)
                    .expect("in the slot");
                dev.dram_read(w, r, &mut packed[(i * ct + j) * 4096..][..4096])?;
            }
        }
        Ok(matmul::detilize_packed(&packed, 32 * rt, 32 * ct))
    }
}

/// Tile slots a unit stages a [`host_dma_jobs`] batch in: two halves of
/// this many, a batch moving in or out of one while the other's moves go on.
pub const HOST_DMA_BATCH: usize = 64;
const _: () = assert!(2 * HOST_DMA_BATCH as u64 * TILE_SLOT <= tt_isa::l1::DATA.len());

/// Moves between host memory and tiles `tiles` of the tensor `x`, by the
/// card (`tt_isa::dm::op::HOST_READ` / `HOST_WRITE`), one job a unit, each
/// unit a contiguous run of the tiles. In host memory tile `k` is at
/// `host + (k - tiles.start) * TILE_SLOT`, its datums `TILE_DATA` in -- the
/// same stride and offset as tile slots in L1, so a batch is one host move of
/// its consecutive slots and one record (`record::READ_RUN` /
/// `record::WRITE_RUN`) for its tiles in GDDR. An upload writes the datums
/// (a slot's header is the unpacker's to skip, as a kernel's outputs'); a
/// download brings whole slots.
///
/// Each unit's tiles go in batches of [`HOST_DMA_BATCH`], alternating
/// halves of its staging: batch `b + 1` comes in while batch `b` goes out. An
/// upload is a [`Step::Transfer`] of depth two (B brings a batch in, NC
/// writes it, and the half batch `b + 2` refills is free once NC's writes are
/// acknowledged); a download is a list on B, a `WAIT` between its batches.
/// The data arena must be free of other work: the lists run behind
/// everything queued before them on the unit, whose lists end with their
/// kernels done.
pub fn host_dma_jobs(
    x: TensorRef,
    tiles: std::ops::Range<usize>,
    upload: bool,
    host: u64,
    units: usize,
) -> Vec<Job> {
    use tt_isa::dm::op;
    let len = tiles.len();
    let units = units.max(1).min(len.max(1));
    let base = tt_isa::l1::DATA.base;
    let at = |b: usize| base + ((b % 2) * HOST_DMA_BATCH) as u64 * TILE_SLOT;
    let host_move = |first: usize, n: usize, l1: u64| {
        let h = host + (first - tiles.start) as u64 * TILE_SLOT;
        let kind = if upload {
            op::HOST_READ
        } else {
            op::HOST_WRITE
        };
        [
            kind,
            h as u32,
            (h >> 32) as u32,
            0,
            l1 as u32,
            (n as u64 * TILE_SLOT) as u32,
            0,
            0,
        ]
    };
    let dram_run = |first: usize, n: usize, l1: u64| -> [[u32; 8]; 3] {
        let head = if upload {
            [
                record::WRITE_RUN,
                first as u32,
                n as u32,
                l1 as u32,
                0,
                0,
                0,
                0,
            ]
        } else {
            [
                record::READ_RUN,
                first as u32,
                n as u32,
                l1 as u32,
                0,
                0,
                0,
                0,
            ]
        };
        [head, x.encode()[0], x.encode()[1]]
    };
    let wait = [op::WAIT, 0, 0, 0, 0, 0, 0, 0];
    (0..units)
        .map(|u| {
            let run = tiles.start + u * len / units..tiles.start + (u + 1) * len / units;
            let batches: Vec<(usize, usize)> = run
                .clone()
                .step_by(HOST_DMA_BATCH)
                .map(|f| (f, HOST_DMA_BATCH.min(run.end - f)))
                .collect();
            // An upload is a transfer: B brings a batch in from the host, NC
            // writes it to GDDR, the halves taking turns.
            if upload {
                return vec![Step::Transfer {
                    what: "host dma upload",
                    depth: 2,
                    batches: batches
                        .iter()
                        .enumerate()
                        .map(|(b, &(f, n))| TransferBatch {
                            read: vec![host_move(f, n, at(b))],
                            write: dram_run(f, n, at(b)).to_vec(),
                        })
                        .collect(),
                }];
            }
            // An upload brings a batch in from the host and writes it to
            // GDDR; a download reads it from GDDR and sends it to the host.
            let bring = |b: usize, entries: &mut Vec<[u32; 8]>| {
                let (f, n) = batches[b];
                if upload {
                    entries.push(host_move(f, n, at(b)));
                } else {
                    entries.extend(dram_run(f, n, at(b)));
                }
            };
            let send = |b: usize, entries: &mut Vec<[u32; 8]>| {
                let (f, n) = batches[b];
                if upload {
                    entries.extend(dram_run(f, n, at(b)));
                } else {
                    entries.push(host_move(f, n, at(b)));
                }
            };
            let mut entries = Vec::new();
            for b in 0..batches.len() {
                if b == 0 {
                    bring(b, &mut entries);
                }
                entries.push(wait);
                send(b, &mut entries);
                if b + 1 < batches.len() {
                    bring(b + 1, &mut entries);
                }
            }
            entries.push(wait);
            vec![Step::List {
                what: if upload {
                    "host dma upload"
                } else {
                    "host dma download"
                },
                entries,
            }]
        })
        .collect()
}

/// Packed tiles (`slot` bytes a tile, its data from [`TILE_DATA`] in, `data` bytes long) moved
/// from host memory to their slots in `placement`, by the card: in host memory tile `k` is at
/// `host + (k - tiles.start) * slot`, the same stride as its batch in L1. One job a unit, each a
/// contiguous run of the tiles, in batches of [`HOST_DMA_BATCH`] alternating halves of its
/// staging, as [`host_dma_jobs`]' upload: B brings a batch in from the host (`HOST_READ`), NC
/// writes each tile's data to its slot (`WRITE`, the entry `crate::bfp::compress` scatters
/// with), so any layout (interleaved or by column) and any slot size is written where it lies.
/// The data arena must be free of other work, as for [`host_dma_jobs`].
pub fn host_packed_upload_jobs(
    placement: &Placement,
    slot: u64,
    data: u64,
    tiles: std::ops::Range<usize>,
    host: u64,
    units: usize,
) -> Vec<Job> {
    use tt_isa::dm::op;
    assert!(
        slot % 64 == 0 && TILE_DATA + data <= slot,
        "a packed tile fits its slot"
    );
    let len = tiles.len();
    let units = units.max(1).min(len.max(1));
    let base = tt_isa::l1::DATA.base;
    let at = |b: usize| base + ((b % 2) * HOST_DMA_BATCH) as u64 * slot;
    (0..units)
        .map(|u| {
            let run = tiles.start + u * len / units..tiles.start + (u + 1) * len / units;
            let batches = run
                .clone()
                .step_by(HOST_DMA_BATCH)
                .enumerate()
                .map(|(b, f)| {
                    let n = HOST_DMA_BATCH.min(run.end - f);
                    let h = host + (f - tiles.start) as u64 * slot;
                    let l1 = at(b);
                    TransferBatch {
                        read: vec![[
                            op::HOST_READ,
                            h as u32,
                            (h >> 32) as u32,
                            0,
                            l1 as u32,
                            (n as u64 * slot) as u32,
                            0,
                            0,
                        ]],
                        write: (0..n)
                            .map(|k| {
                                let to = placement.slot(f + k);
                                [
                                    op::WRITE,
                                    to.channel().index() as u32,
                                    0,
                                    (to.offset() + TILE_DATA) as u32,
                                    (l1 + k as u64 * slot + TILE_DATA) as u32,
                                    data as u32,
                                    0,
                                    0,
                                ]
                            })
                            .collect(),
                    }
                });
            vec![Step::Transfer {
                what: "host packed upload",
                depth: 2,
                batches: batches.collect(),
            }]
        })
        .collect()
}

/// Whole tile slots moved between GDDR and host memory as they lie, header and all, so of any storage
/// format, layout and mix of sizes: slot `k` at `host` plus the bytes of the slots before it. As
/// [`host_dma_jobs`], a contiguous share a unit in batches of [`HOST_DMA_BATCH`]: an upload is a
/// transfer (B brings a batch in from the host, NC writes its slots), a download a list on B. What
/// a download brought, an upload puts back in slots of the same sizes, wherever they are. The data
/// arena must be free of other work, as for [`host_dma_jobs`].
pub fn host_slot_jobs(slots: &[DramRange], upload: bool, host: u64, units: usize) -> Vec<Job> {
    use tt_isa::dm::op;
    let mut starts = Vec::with_capacity(slots.len() + 1);
    let mut end = 0u64;
    for s in slots {
        assert!(
            s.offset() % 64 == 0 && s.len() % 64 == 0 && s.len() <= TILE_SLOT,
            "a tile's slot: {s:?}"
        );
        starts.push(end);
        end += s.len();
    }
    starts.push(end);
    let len = slots.len();
    let units = units.max(1).min(len.max(1));
    let half = |b: usize| tt_isa::l1::DATA.base + ((b % 2) * HOST_DMA_BATCH) as u64 * TILE_SLOT;
    (0..units)
        .map(|u| {
            let run = u * len / units..(u + 1) * len / units;
            let batches: Vec<([u32; 8], Vec<[u32; 8]>)> = run
                .clone()
                .step_by(HOST_DMA_BATCH)
                .enumerate()
                .map(|(b, first)| {
                    let last = (first + HOST_DMA_BATCH).min(run.end);
                    let (h, l1) = (host + starts[first], half(b));
                    let bytes = (starts[last] - starts[first]) as u32;
                    let kind = [op::HOST_WRITE, op::HOST_READ][usize::from(upload)];
                    let whole = [kind, h as u32, (h >> 32) as u32, 0, l1 as u32, bytes, 0, 0];
                    let each = (first..last).map(|k| {
                        let s = &slots[k];
                        [
                            [op::READ, op::WRITE][usize::from(upload)],
                            s.channel().index() as u32,
                            0,
                            s.offset() as u32,
                            (l1 + starts[k] - starts[first]) as u32,
                            s.len() as u32,
                            0,
                            0,
                        ]
                    });
                    (whole, each.collect())
                })
                .collect();
            if upload {
                let batches = batches.into_iter().map(|(whole, each)| TransferBatch {
                    read: vec![whole],
                    write: each,
                });
                return vec![Step::Transfer {
                    what: "host slots upload",
                    depth: 2,
                    batches: batches.collect(),
                }];
            }
            // Batch `b + 1` comes in while batch `b` goes out.
            let wait = [op::WAIT, 0, 0, 0, 0, 0, 0, 0];
            let mut entries = Vec::new();
            let mut out = None;
            for (whole, each) in batches {
                entries.extend(out.take());
                entries.extend(each);
                entries.push(wait);
                out = Some(whole);
            }
            entries.extend(out);
            entries.push(wait);
            vec![Step::List {
                what: "host slots download",
                entries,
            }]
        })
        .collect()
}

/// One run of bytes [`host_bytes_upload_jobs`] writes: `len` bytes of pinned host memory at NoC
/// address `host` to `offset` on GDDR channel `channel`, both 64-byte aligned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostBytes {
    pub channel: u32,
    pub offset: u64,
    pub len: u64,
    pub host: u64,
}

/// The most bytes one [`host_bytes_upload_jobs`] batch moves: a half of the staging
/// [`host_dma_jobs`] uses.
pub const HOST_BYTES_PIECE: u64 = (HOST_DMA_BATCH as u64 * TILE_SLOT) / 64 * 64;

/// Raw bytes moved from host memory to GDDR by the card, with no tile semantics (a trace's
/// stored stream: `Session::end_trace`). Each run is cut into pieces of at most
/// [`HOST_BYTES_PIECE`], dealt out to `units` in contiguous shares, and each unit's are one
/// [`Step::Transfer`] as [`host_packed_upload_jobs`]' are: B brings a piece in from the host
/// (`HOST_READ`) into one half of its staging, NC writes it to its place (`WRITE`, on the NIU and
/// port its writes own), the halves taking turns. The data arena must be free of other work, as
/// for [`host_dma_jobs`].
pub fn host_bytes_upload_jobs(runs: &[HostBytes], units: usize) -> Vec<Job> {
    use tt_isa::dm::op;
    let mut pieces: Vec<HostBytes> = Vec::new();
    for r in runs {
        assert!(
            r.offset % 64 == 0 && r.host % 64 == 0,
            "a run of bytes starts 64-byte aligned on both sides: {r:?}"
        );
        let mut at = 0;
        while at < r.len {
            let host = r.host + at;
            // A host move never crosses a 4 GiB boundary of its address (`HOST_READ`).
            let to_boundary = (1u64 << 32) - (host & 0xffff_ffff);
            let len = HOST_BYTES_PIECE.min(r.len - at).min(to_boundary);
            pieces.push(HostBytes {
                len,
                offset: r.offset + at,
                host,
                ..*r
            });
            at += len;
        }
    }
    let len = pieces.len();
    let units = units.max(1).min(len.max(1));
    let base = tt_isa::l1::DATA.base;
    let at = |b: usize| base + (b % 2) as u64 * HOST_BYTES_PIECE;
    (0..units)
        .map(|u| {
            let share = &pieces[u * len / units..(u + 1) * len / units];
            let batches = share
                .iter()
                .enumerate()
                .map(|(b, p)| {
                    let l1 = at(b);
                    TransferBatch {
                        read: vec![[
                            op::HOST_READ,
                            p.host as u32,
                            (p.host >> 32) as u32,
                            0,
                            l1 as u32,
                            p.len as u32,
                            0,
                            0,
                        ]],
                        write: vec![[
                            op::WRITE,
                            p.channel,
                            0,
                            p.offset as u32,
                            l1 as u32,
                            p.len as u32,
                            0,
                            0,
                        ]],
                    }
                })
                .collect();
            vec![Step::Transfer {
                what: "host bytes upload",
                depth: 2,
                batches,
            }]
        })
        .collect()
}

/// Bytes between rows of a row-major tensor in host memory for
/// [`row_major_dma_jobs`]: its row's bytes, rounded up to 64 so every row
/// starts congruent with L1 as the card's DMA requires.
pub fn row_major_stride(cols: usize) -> usize {
    (cols * 4).next_multiple_of(64)
}

/// Moves between a row-major `[rows, cols]` matrix in host memory (rows
/// [`row_major_stride`] bytes apart from `host`) and the tensor `x`'s tiles
/// in GDDR, the tile layout made on the card: one job a unit. The matrix goes
/// in chunks -- a tile row's 32 rows, across up to [`TILIZE_CHUNK`] tile
/// columns -- dealt out to the units in turn, so a short wide tensor still
/// uses them all. An upload brings a chunk's rows into L1 (one host move for
/// a whole band, else one a row), `TILIZE`s each tile into a slot, and
/// `WRITE_RUN`s the slots' datums to GDDR; a download `READ_RUN`s the slots,
/// `UNTILIZE`s them into rows, and sends the rows to the host. Rows and
/// columns past the matrix are zeros going up and never written coming back.
/// The data arena must be free of other work, as for [`host_dma_jobs`].
pub fn row_major_dma_jobs(
    x: TensorRef,
    [rows, cols]: [usize; 2],
    upload: bool,
    host: u64,
    units: usize,
) -> Vec<Job> {
    use tt_isa::dm::{fill, op};
    let (rt, ct) = (rows.div_ceil(32).max(1), cols.div_ceil(32).max(1));
    let stride = row_major_stride(cols) as u64;
    let row_bytes = (cols * 4) as u64;
    // Chunks small enough to spread over the units, and to fit the arena.
    let per_unit = (rt * ct).div_ceil(units.max(1));
    let width = TILIZE_CHUNK.min(ct).min(per_unit.max(1));
    let chunks: Vec<(usize, usize, usize)> = (0..rt)
        .flat_map(|i| {
            (0..ct)
                .step_by(width)
                .map(move |j0| (i, j0, width.min(ct - j0)))
        })
        .collect();
    let units = units.max(1).min(chunks.len());
    let slots = tt_isa::l1::DATA.base;
    let band = slots + (TILIZE_CHUNK as u64) * TILE_SLOT;
    let wait = [op::WAIT, 0, 0, 0, 0, 0, 0, 0];
    (0..units)
        .map(|u| {
            let mut entries = Vec::new();
            let mut batches = Vec::new();
            for &(i, j0, n) in chunks.iter().skip(u).step_by(units) {
                let valid_rows = (rows - 32 * i).min(32);
                // A whole band is one host move, its L1 rows `stride` apart;
                // part of one is a move a row, its L1 rows the chunk's width.
                let whole = j0 == 0 && n == ct;
                let l1_stride = if whole { stride } else { n as u64 * 128 };
                let seg = if whole {
                    stride
                } else {
                    // The last chunk ends at the row's end (past it, the next
                    // row's columns, which a download must not overwrite).
                    (n as u64 * 128).min((row_bytes - j0 as u64 * 128).next_multiple_of(64))
                };
                let host_at = |r: usize| host + (32 * i + r) as u64 * stride + j0 as u64 * 128;
                let host_moves = |entries: &mut Vec<[u32; 8]>| {
                    let kind = if upload {
                        op::HOST_READ
                    } else {
                        op::HOST_WRITE
                    };
                    let mv = |h: u64, l1: u64, len: u64| {
                        [
                            kind,
                            h as u32,
                            (h >> 32) as u32,
                            0,
                            l1 as u32,
                            len as u32,
                            0,
                            0,
                        ]
                    };
                    if whole {
                        entries.push(mv(host_at(0), band, valid_rows as u64 * stride));
                    } else {
                        for r in 0..valid_rows {
                            entries.push(mv(host_at(r), band + r as u64 * l1_stride, seg));
                        }
                    }
                };
                let first = (i * ct + j0) as u32;
                let run = |kind: u32| {
                    [
                        [kind, first, n as u32, slots as u32, 0, 0, 0, 0],
                        x.encode()[0],
                        x.encode()[1],
                    ]
                };
                let layout = |kind: u32, entries: &mut Vec<[u32; 8]>| {
                    for k in 0..n {
                        let j = j0 + k;
                        let valid_cols = (cols - 32 * j).min(32);
                        entries.push([
                            kind,
                            (band + k as u64 * 128) as u32,
                            l1_stride as u32,
                            (slots + k as u64 * TILE_SLOT + TILE_DATA) as u32,
                            fill::param(valid_rows as u32, valid_cols as u32),
                            0,
                            0,
                            0,
                        ]);
                    }
                };
                // Each `TILIZE` / `UNTILIZE` waits for every move before it,
                // so the next chunk's moves into the band and the slots
                // never overtake this one's out of them. An upload's chunk is
                // one transfer batch at depth one: B brings the rows in and
                // tilizes them into the slots, NC writes the slots out, and
                // only then does B bring the next chunk's rows.
                if upload {
                    let mut read = Vec::new();
                    host_moves(&mut read);
                    layout(op::TILIZE, &mut read);
                    batches.push(TransferBatch {
                        read,
                        write: run(record::WRITE_RUN).to_vec(),
                    });
                } else {
                    entries.extend(run(record::READ_RUN));
                    layout(op::UNTILIZE, &mut entries);
                    host_moves(&mut entries);
                }
            }
            if upload {
                return vec![Step::Transfer {
                    what: "host dma upload, tilized on the card",
                    depth: 1,
                    batches,
                }];
            }
            entries.push(wait);
            vec![Step::List {
                what: "host dma download, untilized on the card",
                entries,
            }]
        })
        .collect()
}

/// Most tile columns a [`row_major_dma_jobs`] chunk spans: its slots and its
/// band of rows (32 of them, 128 bytes a tile column) inside the data arena,
/// for any matrix whose padded row fits the band (a wider one goes a chunk
/// at a time, a move a row).
pub const TILIZE_CHUNK: usize = 96;
const _: () = assert!(TILIZE_CHUNK as u64 * (TILE_SLOT + 32 * 128) <= tt_isa::l1::DATA.len());

/// One step of a [`Job`], run on one tile.
#[derive(Clone, Debug)]
pub enum Step {
    /// A data-mover list on the tile's RISCV B: entries (`tt_isa::dm::Entry`)
    /// and op records (`tt_isa::dm::record`), which the mover expands. Any
    /// length: the session splits it into lists the mover takes, never inside
    /// a record.
    List {
        /// What it is, for [`stats`].
        what: &'static str,
        entries: Vec<[u32; 8]>,
    },
    /// A kernel on the tile's resident roles: its three role programs, run
    /// concurrently, and the semaphores its plan gave it as a run initialises
    /// them (`crate::l1::Plan::semaphore_init`). It must leave every one where
    /// it started (`Kernel::restores_semaphores`), since the mover runs it
    /// back to back with no setup between runs.
    Kernel {
        roles: Arc<[Vec<Instruction>; 3]>,
        init: Vec<crate::runtime::SemaphoreInit>,
        /// Each role's MOP Expander configuration (`runtime::Kernel::mop`):
        /// the kernels of one list share it, so a list ends where it changes.
        mop: Box<[Option<tt_isa::frontend::mop::MopConfig>; 3]>,
        /// Each role's block repeats (`runtime::Kernel::loops`): shared by a
        /// list's kernels as `mop` is, since the table is a descriptor word.
        loops: Arc<[Vec<crate::code::Loop>; 3]>,
        /// Which half of a double-buffered pair this kernel's block is staged
        /// in (`matmul::Staging::SlotsHalf`), if it is: the session may then
        /// overlap the moves of a unit's next and last blocks with it
        /// (checklist 9.15). `None` runs it as one `KERNEL`.
        half: Option<u8>,
    },
    /// A standalone transfer through L1: B reads each batch in and NC writes
    /// it out, one credit a batch (`tt_isa::dataflow::Stream::Transfer`).
    /// Consecutive transfers of the same depth on a tile share one shared
    /// packet (`dm::op::PAIR`) with no kernel in it, so B only reads and NC
    /// only writes GDDR.
    Transfer {
        /// What it is, for [`stats`].
        what: &'static str,
        /// Batches in flight: 1, the next batch reads only after this one's
        /// writes are acknowledged, or 2, alternating halves of a staging
        /// area. The builder places each batch's slots to match.
        depth: u16,
        batches: Vec<TransferBatch>,
    },
}

/// One credit of a [`Step::Transfer`]: the entries B runs to fill its slots
/// (reads, and what shapes them: host moves, tilizes, padding fills) and the
/// entries NC runs to write them out (`WRITE` entries and writing records).
/// Each side must stay within [`TRANSFER_SIDE_MAX`] entries, so a batch fits a
/// packet.
#[derive(Clone, Debug)]
pub struct TransferBatch {
    pub read: Vec<[u32; 8]>,
    pub write: Vec<[u32; 8]>,
}

/// Most entries either side of a [`TransferBatch`] may hold: with its two
/// credits, a batch's side stays under half a packet (`tt_isa::dm::LIST_MAX`).
pub const TRANSFER_SIDE_MAX: usize = 240;

/// Steps that must run in order on one tile, from one L1 staging area. The
/// jobs of one op are independent of each other: each reads only GDDR and
/// writes only its own output tiles, so they may run on different tiles, in
/// any order, and give the same bits.
pub type Job = Vec<Step>;

/// What an op leaves to run: its output, already allocated, and its jobs.
pub struct Work {
    pub out: DramTensor,
    pub jobs: Vec<Job>,
    /// What the op is, for the L2 graph ([`crate::graph`]): every op says.
    pub desc: crate::graph::OpDesc,
}

/// `0..len` in contiguous runs: one per unit while there is an item for each,
/// more if a run would exceed `max` items, and as even as integer division
/// allows (no two runs differ by more than one item).
pub fn runs(len: usize, units: usize, max: usize) -> Vec<std::ops::Range<usize>> {
    let parts = units.max(1).min(len).max(len.div_ceil(max.max(1)));
    (0..parts)
        .map(|p| p * len / parts..(p + 1) * len / parts)
        .collect()
}

/// `[mc, nc]` output tiles per block, shrunk from the one-tile plan's until
/// there are at least `units` blocks or no output tile is left to split.
/// Shrinking only ever makes a block smaller, so it still fits wherever the
/// plan's did, and `K` is never touched: each output tile is the same
/// accumulation, in the same order, whichever block it falls in.
pub fn blocks([mt, nt]: [usize; 2], [mc, nc]: [usize; 2], units: usize) -> [usize; 2] {
    let (mut pm, mut pn) = (mt.div_ceil(mc), nt.div_ceil(nc));
    let (mut mc, mut nc) = (mc, nc);
    while mt.div_ceil(mc) * nt.div_ceil(nc) < units && (mc > 1 || nc > 1) {
        // Split the wider side of the block, so blocks stay square-ish and
        // each tile's gather reuses as much of its operands as it can.
        if nc >= mc && nc > 1 {
            pn += 1;
            nc = nt.div_ceil(pn);
        } else {
            pm += 1;
            mc = mt.div_ceil(pm);
        }
    }
    [mc, nc]
}

/// Whether a GDDR matmul gains by pipelining (`Staging::SlotsHalf`): `K`
/// still whole in half the arena, at least two blocks a unit to overlap, and
/// no more than twice the operand tiles gathered. Half-arena blocks are
/// smaller, so each output block re-gathers its operands more often; past
/// twice, card 0 found the gathers outweigh the overlap (1024^3 on 8 tiles:
/// 1x2-tile blocks, x2.18 the tiles, 1.3x slower), and below two blocks a
/// unit there is nothing to overlap.
pub fn pipelining_pays(
    [m, k, n]: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
) -> bool {
    let [mt, kt, nt] = [m.div_ceil(32), k.div_ceil(32), n.div_ceil(32)];
    // What each staging's plan needs of the arena: noted below only where both answers decide.
    let floors = std::cell::Cell::new(0);
    // Tiles gathered over the whole op, and blocks, for a staging.
    let gathered = |st: Staging| -> Option<(usize, usize)> {
        let (s, floor) = matmul::plan_floor([m, k, n], route, fidelity, st);
        let s = s?;
        if s.tiles[1] < kt {
            return None;
        }
        floors.set(floors.get().max(floor));
        let [mc, nc] = blocks([mt, nt], [s.tiles[0], s.tiles[2]], units);
        let (mut tiles, mut count) = (0, 0);
        for i0 in (0..mt).step_by(mc) {
            for j0 in (0..nt).step_by(nc) {
                tiles += (mc.min(mt - i0) + nc.min(nt - j0)) * kt;
                count += 1;
            }
        }
        Some((tiles, count))
    };
    let (Some((full, _)), Some((half, count))) =
        (gathered(Staging::Slots), gathered(Staging::SlotsHalf))
    else {
        // A staging that cannot hold `K` whole cannot in a smaller arena either: no smaller arena
        // changes the answer.
        return false;
    };
    // Both plans decide; a smaller arena that narrowed either could change the answer
    // (`docs/guide/l1-residency.md`).
    crate::l1::note_planned(crate::l1::Planned {
        top: 0,
        need: floors.get(),
    });
    count >= 2 * units.max(1) && half <= 2 * full
}

/// `op(A) @ op(B)`, where `op` is a transpose when asked, all in GDDR: the
/// data mover gathers each block's tiles into L1 (transposing where needed),
/// the resident roles compute it, and the mover writes the output tiles back.
/// Nothing but descriptors, programs and semaphores crosses PCIe.
///
/// Chunked by [`matmul::plan_in`]. When `K` fits, the output blocks are made
/// small enough for `units` tiles to share ([`blocks`]). Otherwise each output
/// tile is one [`Job`], continuing its FP32 accumulator across resident K
/// blocks in the original Matrix Unit traversal order.
#[allow(clippy::too_many_arguments)]
pub fn matmul_dram(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    a_transposed: bool,
    b: &DramTensor,
    b_transposed: bool,
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
    allow_mop: bool,
    pipeline: bool,
) -> Result<Work> {
    matmul_dram_limited(
        alloc,
        a,
        a_transposed,
        b,
        b_transposed,
        route,
        fidelity,
        units,
        allow_mop,
        pipeline,
        None,
        Reads {
            thin: true,
            resident_a: false,
            unpack_b: false,
            packed_a: None,
            stacked_a: None,
            stream_k: false,
            stream_prefetch: false,
            prefetch_units: [usize::MAX; 2],
            block_stream: BlockStream::Off,
            reuse: Reuse::Off,
            out: crate::matmul::Out::Fp32,
        },
    )
}

/// A development probe (`docs/guide/matmul.md`, the bound on reading `A` once a
/// product): every GDDR matmul block is gathered [`record::GATHER_A_RESIDENT`], reading only `B`.
/// **The products are wrong** (`A`'s slots hold whatever they held); only their time means anything.
static PROBE_SKIP_A: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Turn [`PROBE_SKIP_A`] on or off, process-wide. Dev-facing: a timing bound, never a result.
#[doc(hidden)]
pub fn probe_skip_a_reads(on: bool) {
    PROBE_SKIP_A.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// A development probe (`docs/guide/matmul.md`, `silicon_probe_pair_cost`): a
/// blocked product's chunks gather nothing (a `WAIT` stands in), so its kernels compute on whatever
/// the slots hold. What is left is the kernels and their handshakes. A routed or grouped product's
/// gathers go too, their index's read with them ([`route_gathers`], `step382`). **The products are
/// wrong**; only their time means anything.
static PROBE_SKIP_BLOCK_GATHERS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Turn [`PROBE_SKIP_BLOCK_GATHERS`] on or off, process-wide. Dev-facing: a timing bound, never a
/// result.
#[doc(hidden)]
pub fn probe_skip_block_gathers(on: bool) {
    PROBE_SKIP_BLOCK_GATHERS.store(on, std::sync::atomic::Ordering::SeqCst);
}

pub(crate) fn probing_skip_block_gathers() -> bool {
    PROBE_SKIP_BLOCK_GATHERS.load(std::sync::atomic::Ordering::Relaxed)
}

/// [`PROBE_SKIP_A`] for the products of [`matmul_dram_batched`] alone (attention's `Q K^T` and
/// `P V`): the bound on sharing a batched product's `A` reads (`roadmap.md`, "F4b's leftovers").
/// **The products are wrong**; only their time means anything.
static PROBE_SKIP_BATCHED_A: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Turn [`PROBE_SKIP_BATCHED_A`] on or off, process-wide. Dev-facing: a timing bound, never a
/// result.
#[doc(hidden)]
pub fn probe_skip_batched_a_reads(on: bool) {
    PROBE_SKIP_BATCHED_A.store(on, std::sync::atomic::Ordering::SeqCst);
}

thread_local! {
    /// Whether this thread is lowering a batched product's jobs ([`matmul_dram_batched_limited`]).
    static LOWERING_BATCHED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`PROBE_SKIP_BATCHED_A`] for a batched product's re-reads alone: `A` gathered by the first
/// column block of each row strip, skipped by the rest. What a pull of `A` could save at best (its
/// copies made free); the products are wrong.
static PROBE_SKIP_BATCHED_A_REREADS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Turn [`PROBE_SKIP_BATCHED_A_REREADS`] on or off, process-wide. Dev-facing: a timing bound,
/// never a result.
#[doc(hidden)]
pub fn probe_skip_batched_a_rereads(on: bool) {
    PROBE_SKIP_BATCHED_A_REREADS.store(on, std::sync::atomic::Ordering::SeqCst);
}

pub(crate) fn probing_skip_a_rereads() -> bool {
    PROBE_SKIP_BATCHED_A_REREADS.load(std::sync::atomic::Ordering::Relaxed)
        && LOWERING_BATCHED.with(std::cell::Cell::get)
}

/// [`PROBE_SKIP_BATCHED_A`]'s twin for `B`: a batched product's `B` (attention's keys and values)
/// not read ([`record::GATHER_B_RESIDENT`]), the bound on what a narrower KV cache can save
/// (`roadmap.md`, "A BF16 KV cache"). **The products are wrong**; only their time means anything.
static PROBE_SKIP_BATCHED_B: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Turn [`PROBE_SKIP_BATCHED_B`] on or off, process-wide. Dev-facing: a timing bound, never a
/// result.
#[doc(hidden)]
pub fn probe_skip_batched_b_reads(on: bool) {
    PROBE_SKIP_BATCHED_B.store(on, std::sync::atomic::Ordering::SeqCst);
}

pub(crate) fn probing_skip_batched_b() -> bool {
    PROBE_SKIP_BATCHED_B.load(std::sync::atomic::Ordering::Relaxed)
        && LOWERING_BATCHED.with(std::cell::Cell::get)
}

pub(crate) fn probing_skip_a() -> bool {
    PROBE_SKIP_A.load(std::sync::atomic::Ordering::Relaxed)
        || (PROBE_SKIP_BATCHED_A.load(std::sync::atomic::Ordering::Relaxed)
            && LOWERING_BATCHED.with(std::cell::Cell::get))
}

/// A development probe (`docs/guide/matmul.md`, the stream fully ahead of the
/// products): a product with a packed `A` gathers nothing, so it reads no `B` (its `GATHER` reads
/// only `B`, [`record::GATHER_A_RESIDENT`]), and the session prefetches nothing. What is left of a
/// step is its products' compute, control and barriers and the small ops: the step with its weight
/// stream made free. **The products are wrong**; only their time means anything.
static PROBE_SKIP_WEIGHTS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Turn [`PROBE_SKIP_WEIGHTS`] on or off, process-wide. Dev-facing: a timing bound, never a result.
#[doc(hidden)]
pub fn probe_skip_weight_reads(on: bool) {
    PROBE_SKIP_WEIGHTS.store(on, std::sync::atomic::Ordering::SeqCst);
}

pub(crate) fn probing_skip_weights() -> bool {
    PROBE_SKIP_WEIGHTS.load(std::sync::atomic::Ordering::Relaxed)
}

/// A gather list with its `B`-only `GATHER` left out under [`PROBE_SKIP_WEIGHTS`] (only where `A`
/// is packed, so the record reads nothing else); a `WAIT` stands in where nothing is left.
pub(crate) fn probe_gather(
    mut gather: Vec<[u32; 8]>,
    record: [[u32; 8]; 5],
    packed_a: bool,
) -> Vec<[u32; 8]> {
    if packed_a && probing_skip_weights() {
        if gather.is_empty() {
            gather.push([tt_isa::dm::op::WAIT, 0, 0, 0, 0, 0, 0, 0]);
        }
    } else {
        gather.extend(record);
    }
    gather
}

/// A development probe (`docs/guide/matmul.md`, the bound of reading a weight
/// in larger pieces): each one-row product's weight stream (a `GATHER` with
/// [`record::GATHER_STREAM`] and `A` resident, so it reads only `B`) reads its bytes from a scratch
/// region of their size, contiguous in one channel (unit `u`'s in channel `u % 8`, X9's layout),
/// in plain `READ`s of this many bytes, landing in the same slots. A read ahead
/// ([`record::GATHER_PREFETCH`]) is left as it is. The scratch holds whatever GDDR held: **the
/// products are wrong**; only their time means anything. The reads run under B's own cap
/// (`TT_IN_FLIGHT_CAP`), not the stream's. 0 is off.
static PROBE_CONTIGUOUS_B: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// [`PROBE_CONTIGUOUS_B`]'s bytes moved to plain reads, and left read ahead, since it was set.
static PROBE_CONTIGUOUS_BYTES: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Turn [`PROBE_CONTIGUOUS_B`] on with entries of `entry_bytes` (a positive multiple of 64), or
/// off, process-wide; zeroes its byte counts. Dev-facing: a timing bound, never a result.
#[doc(hidden)]
pub fn probe_contiguous_b(entry_bytes: Option<u32>) {
    use std::sync::atomic::Ordering::SeqCst;
    let entry = entry_bytes.unwrap_or(0);
    assert!(
        entry % tt_isa::dram::ALIGN as u32 == 0,
        "a contiguous read's entry is whole 64-byte units: {entry}"
    );
    PROBE_CONTIGUOUS_B.store(entry, SeqCst);
    for c in &PROBE_CONTIGUOUS_BYTES {
        c.store(0, SeqCst);
    }
}

/// [`PROBE_CONTIGUOUS_B`]'s bytes since it was set: `[moved to contiguous reads, left read ahead]`,
/// counted as ops are queued (an op queued twice, as a capture's run and its trace's, counts once
/// each time).
#[doc(hidden)]
pub fn probe_contiguous_b_bytes() -> [u64; 2] {
    PROBE_CONTIGUOUS_BYTES
        .each_ref()
        .map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
}

pub(crate) fn probing_contiguous_b() -> Option<u32> {
    match PROBE_CONTIGUOUS_B.load(std::sync::atomic::Ordering::Relaxed) {
        0 => None,
        n => Some(n),
    }
}

/// What [`PROBE_CONTIGUOUS_B`] does with a `GATHER` record's header: `Some((B's bytes, its first
/// slot in L1))` for a weight stream it moves, `None` for any other gather (it counts a read
/// ahead's bytes as left).
pub(crate) fn contiguous_b_bytes(header: &[u32; 8]) -> Result<Option<(u64, u32)>> {
    let flags = header[1];
    let refuse = |code| TensorError::Shape(format!("a gather's flags ({flags:#x}): {code}"));
    let bytes = || -> Result<u64> {
        let slot = record::gather_b_tile_format(flags)
            .map_err(refuse)?
            .slot_bytes();
        Ok(record::gather_kt(flags) as u64 * header[7] as u64 * slot)
    };
    if flags & record::GATHER_PREFETCH != 0 {
        PROBE_CONTIGUOUS_BYTES[1].fetch_add(bytes()?, std::sync::atomic::Ordering::Relaxed);
        return Ok(None);
    }
    if flags & record::GATHER_STREAM == 0 {
        return Ok(None);
    }
    if flags & record::GATHER_A_RESIDENT == 0 || flags & 2 != 0 {
        return Err(TensorError::Shape(format!(
            "a weight stream that reads more than an untransposed `B` ({flags:#x})"
        )));
    }
    Ok(Some((bytes()?, header[3])))
}

/// A weight stream's `B`, `bytes` from L1 `b_at` on, as plain `READ`s of `entry` bytes from
/// `(channel, off)` on: contiguous in GDDR and in L1 (the record lands tile `(kk, j)` at
/// `b_at + (kk * cols + j) * slot`, one span), the last read shorter, the port rotating as
/// `GATHER`'s does. Each read stays inside [`tt_isa::l1::LISTED`] and keeps the NoC's 64-byte
/// congruence.
pub(crate) fn contiguous_b_reads(
    b_at: u32,
    bytes: u64,
    (channel, off): (u32, u64),
    entry: u32,
) -> Result<Vec<[u32; 8]>> {
    let align = tt_isa::dram::ALIGN;
    let listed = tt_isa::l1::LISTED;
    let end = b_at as u64 + bytes;
    if entry == 0 || entry as u64 % align != 0 {
        return Err(TensorError::Shape(format!(
            "a contiguous read of {entry} bytes"
        )));
    }
    if (b_at as u64) < listed.base || end > listed.end {
        return Err(TensorError::Shape(format!(
            "a weight stream's slots {b_at:#x}..{end:#x} leave the listed L1"
        )));
    }
    if off % align != b_at as u64 % align {
        return Err(TensorError::Shape(format!(
            "GDDR {off:#x} and L1 {b_at:#x} differ mod {align}"
        )));
    }
    if off + bytes > u32::MAX as u64 + 1 {
        return Err(TensorError::Shape(format!(
            "a scratch region past a 32-bit offset ({off:#x} + {bytes})"
        )));
    }
    let mut reads = Vec::new();
    let mut at = 0u64;
    while at < bytes {
        let len = (bytes - at).min(entry as u64);
        reads.push([
            tt_isa::dm::op::READ,
            channel,
            (reads.len() % 3) as u32,
            (off + at) as u32,
            (b_at as u64 + at) as u32,
            len as u32,
            0,
            0,
        ]);
        at += len;
    }
    PROBE_CONTIGUOUS_BYTES[0].fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
    Ok(reads)
}

/// Phase C1's negative control (`step268_column_weights`): a weight laid by column named with its
/// channels rotated by one, so each column is read from the next column's channel. Host paths
/// (writes, downloads) still address it by [`Placement::slot`].
static PROBE_COLUMN_SHIFT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Turn [`PROBE_COLUMN_SHIFT`] on or off (a gate's control, never a result).
#[doc(hidden)]
pub fn probe_column_shift(on: bool) {
    PROBE_COLUMN_SHIFT.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// Native BF16's negative control (`step270_native_bf16`): one tensor of BF16 slots (its
/// allocation's serial plus one; 0 for none) named with no slot, as every reference was before
/// slots were named, so a run steps it at FP32 slots and reads other tiles' bytes. Host paths
/// (writes, downloads) still address it by [`Placement::slot`].
static PROBE_UNNAMED_SLOT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Name `t`'s BF16 slots as none ([`PROBE_UNNAMED_SLOT`]), or stop (`None`): a gate's control,
/// never a result.
#[doc(hidden)]
pub fn probe_unnamed_slot(t: Option<&DramTensor>) {
    let v = t.map_or(0, |t| t.placement.serial + 1);
    PROBE_UNNAMED_SLOT.store(v, std::sync::atomic::Ordering::SeqCst);
}

/// How a GDDR matmul reads `A` ([`matmul_dram_limited`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Reads<'a> {
    /// `A`'s last tile row is read as only its [`thin_rows`] (off, whole tiles: the output's
    /// padding rows are then what `A`'s held).
    pub thin: bool,
    /// A unit's later blocks of the same `A` rows do not read it again
    /// ([`record::GATHER_A_RESIDENT`]): with `K` whole under [`Staging::Slots`], `A` is at the
    /// same slots for every block.
    pub resident_a: bool,
    /// A transposed `B` is transposed by the kernel's unpacker (`tile_op::matmul::Plan::unpack_b`).
    pub unpack_b: bool,
    /// `A` (one row) as [`pack_row`] laid it out, `[K / 32, 32]`: each block reads its
    /// `K / 1024` tiles instead of a thin read a `K` tile (`tile_op::matmul::Plan::packed_a`).
    /// The tensor, not only its reference: the product reads it, and not `A`, from GDDR, which
    /// its description says ([`crate::graph::OpDesc`]).
    pub packed_a: Option<&'a DramTensor>,
    /// `A`'s few rows stacked ([`stack_rows`]), which a product streamed in one-tile-row blocks
    /// reads instead.
    pub stacked_a: Option<&'a DramTensor>,
    /// With `packed_a`, each output column's `K` in chunks the mover reads while the kernel
    /// computes the chunk before (`tile_op::matmul::Schedule::Stream`).
    pub stream_k: bool,
    /// A streamed product's columns may be prefetched too ([`matmul_dram_prefetching`]).
    pub stream_prefetch: bool,
    /// The most prefetching units a product takes, its `K` whole and streamed: a streamed
    /// column reads only its first chunks ahead, so the two kinds want different counts.
    pub prefetch_units: [usize; 2],
    /// Whether a product of several tile rows runs as 2-D blocks with `K` streamed
    /// ([`BlockStream`]).
    pub block_stream: BlockStream,
    /// Whether a blocked product's units share their reads of `A`, and of `B` ([`Reuse`]).
    pub reuse: Reuse,
    /// How the result is packed (`tile_op::matmul()`): FP32, or a BF16 result (roadmap W1).
    pub out: crate::matmul::Out,
}

/// Whether the units of a product of 2-D blocks with `K` streamed ([`BlockStream`]) that read
/// the same strip of `A`, or of `B`, share its reads (X4, H1; `crate::tile_op::reuse`). Bit for
/// bit the unshared product: the copies only move bytes into the slots a read would fill.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Reuse {
    /// Each unit reads its own strips.
    #[default]
    Off,
    /// At most `holders` units of a group read a strip of `A` from GDDR, and the others copy it
    /// from one of them (`op::READ_L1`, credited both ways). With `b_holders`, `B`'s strips too:
    /// at most that many units of a column group read one, the groups are one size, and the
    /// units past them run nothing (`crate::tile_op::distribute::Shared`).
    Pull {
        holders: usize,
        b_holders: Option<usize>,
    },
    /// Where a measurement chose it ([`BlockStream::Measured`]); unmeasured, nothing is shared
    /// (`crate::tile_op::reuse::share`).
    Auto,
    /// The units are a grid of rows (consecutive units on one tile row, the first row's width),
    /// each grid row a group of the deal and each column of it a column group: the first unit
    /// of a grid row reads its strips of `A` from GDDR and multicasts them along the row, the
    /// first grid row's units read the strips of `B` and multicast them down their columns
    /// (`op::WRITE_L1_MCAST`, credited both ways; roadmap W2, `crate::tile_op::multicast`).
    /// `a` and `b` say which operands are shared.
    Multicast { a: bool, b: bool },
}

impl Reuse {
    /// `TT_OPERAND_REUSE`: `off`, `auto`, `pull`, `pull:<holders>` (one by default) or
    /// `pull:<holders>,<b_holders>` (`B` shared too), or `mcast` / `mcast:a|b|ab`
    /// ([`Reuse::Multicast`], both operands by default); [`Reuse::Auto`] when unset, the session's
    /// default since F4b.2 (a measured choice pulls `A` where it gains; nothing else shares).
    pub fn from_env() -> Self {
        match std::env::var("TT_OPERAND_REUSE") {
            Err(_) => Reuse::Auto,
            Ok(v) => v
                .parse()
                .unwrap_or_else(|e| panic!("TT_OPERAND_REUSE={v}: {e}")),
        }
    }
}

impl std::str::FromStr for Reuse {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s.split_once(':') {
            None if s == "off" || s == "0" => Ok(Reuse::Off),
            None if s == "auto" => Ok(Reuse::Auto),
            None if s == "pull" => Ok(Reuse::Pull {
                holders: 1,
                b_holders: None,
            }),
            None if s == "mcast" => Ok(Reuse::Multicast { a: true, b: true }),
            Some(("mcast", which)) => match which {
                "a" => Ok(Reuse::Multicast { a: true, b: false }),
                "b" => Ok(Reuse::Multicast { a: false, b: true }),
                "ab" => Ok(Reuse::Multicast { a: true, b: true }),
                _ => Err(format!("`mcast:{which}`: expected `a`, `b` or `ab`")),
            },
            Some(("pull", h)) => {
                let count = |c: &str| match c.trim().parse::<usize>() {
                    Ok(n) if n > 0 => Ok(n),
                    _ => Err(format!("`pull:{h}`: expected positive holder counts")),
                };
                match h.split_once(',') {
                    None => Ok(Reuse::Pull {
                        holders: count(h)?,
                        b_holders: None,
                    }),
                    Some((a, b)) => Ok(Reuse::Pull {
                        holders: count(a)?,
                        b_holders: Some(count(b)?),
                    }),
                }
            }
            _ => Err(format!(
                "expected `off`, `auto`, `pull`, `pull:<holders>`, `pull:<holders>,<b_holders>`, \
                 `mcast` or `mcast:a|b|ab`, not `{s}`"
            )),
        }
    }
}

/// Whether a GDDR product of at least two tile rows runs as `[mb, nb]` blocks of output tiles,
/// each job streaming `K` in chunks of at most `kq` tiles and reading its `A` and `B` strips once
/// (`tile_op::matmul::Schedule::BlockStream`, `docs/guide/matmul.md`). Bit for bit the
/// other paths: each output tile's `K` chain is the same, in the same order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BlockStream {
    /// Never.
    Off,
    /// Where [`block_stream_plan`] finds a shape whose modelled time beats the other paths'.
    #[default]
    Auto,
    /// Always where the product allows one, with this `[mb, kq, nb]` (each clamped to the
    /// product): a gate's or a sweep's.
    Fixed([usize; 3]),
    /// In a trace, where [`BlockStream::Auto`] blocks a product: the block and the operand reuse
    /// timed fastest on the card the first time a capture plans the product's question
    /// ([`BlockQuestion`], `Session::matmul_dram`, the capture paused for it), from
    /// [`block_stream_candidates`] and a climb ([`block_stream_neighbours`]). An eager product,
    /// and one nothing was measured for, runs [`BlockStream::Auto`]'s: what is timed is a product
    /// inside a trace, and an eager one also pays its planning every call. Bit for bit
    /// [`BlockStream::Auto`]'s product: every candidate is.
    Measured,
}

impl BlockStream {
    /// `TT_MATMUL_BLOCK`: `off`, `auto`, `measured` or `mb,kq,nb`; [`BlockStream::Measured`] when
    /// unset, the session's default since F4b.2 (on ttsim and in eager products, `Auto`'s block).
    pub fn from_env() -> Self {
        match std::env::var("TT_MATMUL_BLOCK") {
            Err(_) => BlockStream::Measured,
            Ok(v) => v
                .parse()
                .unwrap_or_else(|e| panic!("TT_MATMUL_BLOCK={v}: {e}")),
        }
    }
}

impl std::str::FromStr for BlockStream {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s {
            "off" | "0" => Ok(BlockStream::Off),
            "auto" | "1" => Ok(BlockStream::Auto),
            "measured" => Ok(BlockStream::Measured),
            _ => {
                let parts: Vec<usize> = s
                    .split(',')
                    .map(|p| p.trim().parse::<usize>())
                    .collect::<std::result::Result<_, _>>()
                    .map_err(|e| {
                        format!("expected `off`, `auto`, `measured` or `mb,kq,nb`: {e}")
                    })?;
                match parts[..] {
                    [mb, kq, nb] if mb > 0 && kq > 0 && nb > 0 => {
                        Ok(BlockStream::Fixed([mb, kq, nb]))
                    }
                    _ => Err(
                        "expected `off`, `auto`, `measured` or three positive `mb,kq,nb`".into(),
                    ),
                }
            }
        }
    }
}

/// The rows of `op(A)`'s last tile row a matmul reads when it reads only what
/// it uses ([`record::gather_rows`]): `m % 32` when that is 1..=16 and `A` is
/// not transposed, otherwise 0 (whole tiles). An `m = 1` decode product reads
/// one row of each `A` tile instead of 32.
pub fn thin_rows(m: usize, a_transposed: bool) -> u32 {
    match m % 32 {
        r @ 1..=16 if !a_transposed => r as u32,
        _ => 0,
    }
}

/// Bytes of one face row (16 datums) of a packed row's tiles ([`pack_row`]): 64 in FP32, 32 in
/// BF16. A packed `A`'s pairs start `K` tile `kk`'s unpack this many bytes a row into its packed
/// face ([`crate::matmul::packed_a_pairs`]). Only FP32 and BF16 rows are packed.
pub const fn packed_row_bytes(format: TileFormat) -> u64 {
    match format.l1() {
        tt_isa::tile::L1Format::Bf16 => 32,
        _ => 64,
    }
}

/// One row of `K` values (`t`, `[1, K]`, `K` a multiple of 32) laid out `[K / 32, 32]`: row
/// `kk` is `t`'s columns `32 kk..32 kk + 32`, the row of `t`'s tile `kk` that holds data. A
/// product's packed `A` ([`Reads::packed_a`]): it reads `K / 1024` tiles, where a thin read
/// reads `K / 32`, an entry each. Spread over `units`: each reads its tiles' rows (one entry a
/// tile) and writes each row's two face rows into place (two `WRITE`s), B reading and NC
/// writing ([`Step::Transfer`]), no kernel. Data movement only, so bit for bit; the last tile's
/// rows past `K / 32` are not written (padding, `Undefined`).
///
/// FP32 or BF16 (a BF16 activation, roadmap W1): the packed row keeps `t`'s format, its face
/// rows [`packed_row_bytes`] long. A BFP row is refused: its exponents are shared along 16
/// datums of a face row, which one row's move cannot carry alone.
/// The tensor a packed row of `kt` tiles of `elem` (F32 or BF16) is laid in ([`pack_row`], a
/// packed twin): `[kt, 32]` in FP32-sized slots whatever the format, which a product reads with
/// `READ_RUN` a `TILE_SLOT` a tile; its padding undefined.
pub(crate) fn packed_row_tensor(
    alloc: &mut DramAlloc,
    kt: usize,
    elem: Elem,
) -> Result<DramTensor> {
    Ok(DramTensor {
        rows: kt,
        cols: 32,
        elem,
        placement: alloc.alloc_slots(kt.div_ceil(32), TILE_SLOT)?,
        pad: std::cell::Cell::new(Pad::Undefined),
    })
}

pub fn pack_row(alloc: &mut DramAlloc, t: &DramTensor, units: usize) -> Result<Work> {
    if t.rows != 1 || t.cols % 32 != 0 {
        return Err(TensorError::Shape(format!(
            "a packed row is [1, K] with K whole tiles, not [{}, {}]",
            t.rows, t.cols
        )));
    }
    pack_rows(alloc, t, units)
}

/// [`pack_row`] of each of `t`'s rows (`[rows, K]`, `K` whole tiles) in one op: row
/// `r`'s packed row is the `ceil(K / 1024)` tiles from tile `r ceil(K / 1024)` of the result (laid
/// as [`packed_row_tensor`] lays one), a product's packed `A` for that row alone (a routed product
/// of several rows, [`matmul_routed_rows`]). Row `r` of each of `t`'s tiles is read from its first
/// face-row on (faces `2 (r / 16)` and the next) and its two face rows written into place, as
/// [`pack_row`] moves row 0's: for one row, [`pack_row`]'s jobs exactly.
pub fn pack_rows(alloc: &mut DramAlloc, t: &DramTensor, units: usize) -> Result<Work> {
    pack_rows_to(Some(alloc), t, None, units)
}

/// [`pack_rows`] undone: `dense`'s `rows` packed rows of `cols` (whole tiles) datums as a
/// `[rows, cols]` tensor of the same element type, its rows past the last undefined. Data movement
/// only, bit for bit.
pub fn unpack_rows(
    alloc: &mut DramAlloc,
    dense: &DramTensor,
    rows: usize,
    cols: usize,
    units: usize,
) -> Result<Work> {
    let row_bytes = face_row_bytes(dense, UNPACK_ROWS)?;
    let face = 16 * row_bytes;
    let (kt, s) = (cols / 32, cols.div_ceil(1024));
    if rows == 0 || cols == 0 || cols % 32 != 0 || dense.grid() != [rows * s, 1] {
        return Err(TensorError::Shape(format!(
            "[{}, {}] is not {rows} packed rows of {cols} (whole tiles)",
            dense.rows, dense.cols
        )));
    }
    let out = DramTensor::alloc_elem(alloc, rows, cols, dense.elem)?;
    let jobs = face_row_jobs(
        dense,
        rows * kt,
        |item| (item / kt * s * 32 + item % kt, 0),
        |item, half| {
            let (r, kk) = (item / kt, item % kt);
            let in_tile = (r % 32) as u64;
            let f = 2 * (in_tile / 16) + half;
            Some((
                out.tile(r / 32, kk),
                TILE_DATA + f * face + (in_tile % 16) * row_bytes,
            ))
        },
        None,
        units,
        UNPACK_ROWS,
    );
    let jobs = match jobs {
        Ok(jobs) => jobs,
        Err(e) => {
            alloc.free(&out.placement);
            return Err(e);
        }
    };
    out.set_pad(Pad::Undefined);
    let desc = crate::graph::OpDesc::new("unpack_rows", [dense], [&out]);
    Ok(Work { out, jobs, desc })
}

/// [`pack_row`] of `t` into `out`, a packed row already made for it ([`packed_row_tensor`] of
/// `t`'s tiles and element type): a constant's packed twin refreshed after it was written in
/// place (`Session::replay`). The same jobs, so the same bytes.
pub(crate) fn pack_row_into(t: &DramTensor, out: &DramTensor, units: usize) -> Result<Work> {
    if t.rows != 1
        || t.cols % 32 != 0
        || out.elem != t.elem
        || [out.rows, out.cols] != [t.cols / 32, 32]
    {
        return Err(TensorError::Shape(format!(
            "a packed row of [{}, {}] {:?} into [{}, {}] {:?}",
            t.rows, t.cols, t.elem, out.rows, out.cols, out.elem
        )));
    }
    pack_rows_to(None, t, Some(out), units)
}

fn pack_rows_to(
    alloc: Option<&mut DramAlloc>,
    t: &DramTensor,
    into: Option<&DramTensor>,
    units: usize,
) -> Result<Work> {
    let row_bytes = face_row_bytes(t, "a packed row")?;
    if t.rows == 0 || t.cols % 32 != 0 {
        return Err(TensorError::Shape(format!(
            "packed rows are [rows, K] with K whole tiles, not [{}, {}]",
            t.rows, t.cols
        )));
    }
    // A face is 16 face rows.
    let face = 16 * row_bytes;
    let (kt, rows) = (t.cols / 32, t.rows);
    let s = kt.div_ceil(32);
    let out = match (into, alloc) {
        (Some(out), _) => out.clone(),
        (None, Some(alloc)) if rows == 1 => packed_row_tensor(alloc, kt, t.elem)?,
        (None, Some(alloc)) => DramTensor {
            rows: rows * s * 32,
            cols: 32,
            elem: t.elem,
            placement: alloc.alloc_slots(rows * s, TILE_SLOT)?,
            pad: std::cell::Cell::new(Pad::Undefined),
        },
        (None, None) => unreachable!("a packed row is made or given"),
    };
    let jobs = face_row_jobs(
        t,
        rows * kt,
        |item| (item / kt, item % kt),
        |item, half| {
            let (r, kk) = (item / kt, item % kt);
            let (dst, d) = (out.tile(r * s + kk / 32, 0), (kk % 32) as u64);
            let f = 2 * (d / 16) + half;
            Some((dst, TILE_DATA + f * face + (d % 16) * row_bytes))
        },
        None,
        units,
        "packed row",
    )?;
    out.set_pad(Pad::Undefined);
    let desc = crate::graph::OpDesc::new("pack_row", [t], [&out]);
    Ok(Work { out, jobs, desc })
}

/// Bytes of one face row of `t`'s tiles ([`packed_row_bytes`]) for a move of whole face rows
/// ([`pack_rows`], [`split_row`]): FP32 or BF16 for a packed row, any 32-bit element or BF16 for a
/// split. A BFP tensor is refused: its exponents are shared along 16 datums of a face row, which
/// one row's move cannot carry alone.
fn face_row_bytes(t: &DramTensor, what: &str) -> Result<u64> {
    let ok = match t.elem {
        Elem::F32 | Elem::BF16 => true,
        Elem::I32 | Elem::Bool => [SPLIT_ROW, UNPACK_ROWS].contains(&what),
        _ => false,
    };
    if !ok {
        return Err(TensorError::Elem {
            op: what.into(),
            got: t.elem,
            wants: Elem::F32,
        });
    }
    Ok(packed_row_bytes(t.format()))
}

/// The rows a tile of a stack ([`stack_rows`]) gives each tile of a tensor of `rows` rows, where one
/// may be made: a power of two, 2 to 8. (One row has a packing of its own, [`pack_row`]; more than
/// eight would halve the reads at best.)
pub(crate) fn stack_height(rows: usize) -> Option<usize> {
    (2..=8).contains(&rows).then(|| rows.next_power_of_two())
}

/// Whether chunks of `kq` tiles may be read from a stack: its tiles, a [`TILE_SLOT`] each in L1 and
/// one more than a chunk fills where the chunk starts inside one, then fit where `kq` BF16 tiles do.
pub(crate) fn stacks(kq: usize) -> bool {
    kq >= 4
}

/// Products built to read a stack in this process: what a gate reads to know one did.
static STACKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Stacks made by an op of their own ([`stack_rows`]) in this process.
static STACKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many stacks an op of their own has made in this process, not the op whose result it is.
pub fn stacks_made() -> u64 {
    STACKED.load(std::sync::atomic::Ordering::Relaxed)
}

/// How many products have been built to read a stack ([`stack_rows`]) in this process.
pub fn stacks_read() -> u64 {
    STACKS.load(std::sync::atomic::Ordering::Relaxed)
}

static PROBE_STACK_SHIFT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A gate's negative control, never a result: each tile's rows stacked from its second row on.
#[doc(hidden)]
pub fn probe_stack_shift(on: bool) {
    PROBE_STACK_SHIFT.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// The tensor `kt` tiles' first `rows` rows are stacked in ([`stack_rows`], a producer's twin): one
/// tile row of BF16 tiles, its padding undefined.
pub(crate) fn stack_tensor(alloc: &mut DramAlloc, kt: usize, rows: usize) -> Result<DramTensor> {
    let out = DramTensor::alloc_elem(alloc, 32, 32 * (kt * rows).div_ceil(32), Elem::BF16)?;
    out.set_pad(Pad::Undefined);
    Ok(out)
}

/// Whether a result's twin ([`Session::set_packed_twins`]) is a stack: two tiles or more side
/// by side (of [`crate::session::PACKED_A_K_TILES`] or more), where a packed row's are a column.
///
/// [`Session::set_packed_twins`]: crate::session::Session::set_packed_twins
pub(crate) fn twin_stacks(twin: &DramTensor) -> bool {
    twin.cols > 32
}

/// The writes that put tiles `tiles`' first `rows` rows into `stack` ([`stack_rows`]): BF16 tiles
/// whose datums lie from `at` in L1, `step` apart; two writes a tile, a face's rows each.
pub(crate) fn stack_writes(
    stack: &DramTensor,
    rows: usize,
    tiles: std::ops::Range<usize>,
    at: u64,
    step: u64,
) -> Vec<[u32; 8]> {
    let line = packed_row_bytes(TileFormat::BF16);
    let face = 16 * line;
    let shift = match PROBE_STACK_SHIFT.load(std::sync::atomic::Ordering::Relaxed) {
        true => line,
        false => 0,
    };
    let write = |(q, kk): (usize, usize)| {
        let (dst, r) = (stack.tile(0, kk * rows / 32), (kk * rows % 32) as u64);
        [0, 1].map(|half| {
            let to = (2 * (r / 16) + half) * face + (r % 16) * line;
            [
                tt_isa::dm::op::WRITE,
                dst.channel().index() as u32,
                0,
                (dst.offset() + TILE_DATA + to) as u32,
                (at + q as u64 * step + half * face + shift) as u32,
                (rows as u64 * line) as u32,
                0,
                0,
            ]
        })
    };
    tiles.enumerate().flat_map(write).collect()
}

/// `t` (BF16, `[2..=8, K]`, `K` whole tiles) with the rows it has stacked: tile `kk`'s first
/// `rows` ([`stack_height`]) rows are rows `kk rows % 32` on of tile `kk rows / 32` of the result, one
/// tile row of BF16 tiles. What the units of a product of few rows read of `A` is then a tile for
/// `32 / rows` of `K`, not two faces of each, most of which it does not use
/// (`matmul::BlockStreamLayout::a_offset`). Data movement alone (a read and two writes a tile), so bit
/// for bit; rows past `t`'s are what its padding holds.
pub fn stack_rows(alloc: &mut DramAlloc, t: &DramTensor, units: usize) -> Result<Work> {
    use tt_isa::dm::op;
    let rows = stack_height(t.rows).filter(|_| t.elem == Elem::BF16 && t.cols % 32 == 0);
    let Some(rows) = rows.filter(|_| t.cols > 0) else {
        return Err(TensorError::Shape(format!(
            "a stack of [{}, {}] {:?}: 2 to 8 rows of whole BF16 tiles",
            t.rows, t.cols, t.elem
        )));
    };
    let (kt, line) = (t.cols / 32, packed_row_bytes(TileFormat::BF16));
    let group = 64.min(kt);
    let stage = staging("stacked rows", group)? + TILE_DATA;
    let out = stack_tensor(alloc, kt, rows)?;
    let jobs = runs(kt, units, group)
        .into_iter()
        .map(|run| {
            let write = stack_writes(&out, rows, run.clone(), stage, TILE_SLOT);
            let read = run
                .enumerate()
                .map(|(q, kk)| {
                    let src = t.tile(0, kk);
                    [
                        op::READ,
                        src.channel().index() as u32,
                        (kk % tt_isa::dram::PORTS as usize) as u32,
                        (src.offset() + TILE_DATA) as u32,
                        (stage + q as u64 * TILE_SLOT) as u32,
                        ((16 + rows as u64 + 1) * line) as u32,
                        0,
                        0,
                    ]
                })
                .collect();
            vec![Step::Transfer {
                what: "stacked rows",
                depth: 1,
                batches: vec![TransferBatch { read, write }],
            }]
        })
        .collect();
    STACKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let desc = crate::graph::OpDesc::new("stack_rows", [t], [&out]);
    Ok(Work { out, jobs, desc })
}

const SPLIT_ROW: &str = "split row";
const UNPACK_ROWS: &str = "unpacked rows";

/// Where a face row half goes ([`face_row_jobs`]'s `dst`): a slot's range and the byte offset
/// inside it.
type FaceRowDst<'a> = dyn Fn(usize, u64) -> Option<(DramRange, u64)> + 'a;

/// The jobs of a move of one row of each of `n` source tiles of `t` ([`pack_rows`],
/// [`split_row`]): item `q`'s source tile is `t.tile(r / 32, kk)` and its row `r % 32`
/// (`source(q)` gives `(r, kk)`), read from that row's first face row on (faces `2 (r % 32 / 16)`
/// and the next) into a slot of its own, then its two face rows written each where `dst(q, half)`
/// says (a slot's range and the byte offset inside it), or not at all for `None`, and again
/// where `also(q, half)` says (a one-row split's packed twin). Spread over `units`, at most 64
/// tiles a job, 32 with `also` (two writes a tile each: a batch's side stays within
/// `TRANSFER_SIDE_MAX`): B reads, NC writes ([`Step::Transfer`]), no kernel, so bit for bit.
pub(crate) fn face_row_jobs(
    t: &DramTensor,
    n: usize,
    source: impl Fn(usize) -> (usize, usize),
    dst: impl Fn(usize, u64) -> Option<(DramRange, u64)>,
    also: Option<&FaceRowDst<'_>>,
    units: usize,
    what: &'static str,
) -> Result<Vec<Job>> {
    use tt_isa::dm::op;
    let group: usize = if also.is_some() { 32 } else { 64 };
    let row_bytes = face_row_bytes(t, what)?;
    let face = 16 * row_bytes;
    let stage = staging("packed row slots", group.min(n))?;
    Ok(runs(n, units, group)
        .into_iter()
        .map(|run| {
            let (mut read, mut write) = (Vec::new(), Vec::new());
            for (q, item) in run.enumerate() {
                let (r, kk) = source(item);
                let (src, slot) = (t.tile(r / 32, kk), stage + q as u64 * TILE_SLOT);
                let r = (r % 32) as u64;
                // Row `r` of faces `2 (r / 16)` and the next: the first's rows from `r` on, then
                // the second's row `r` (row 0: face 0 whole, then face 1's first row).
                let from = TILE_DATA + 2 * (r / 16) * face + (r % 16) * row_bytes;
                read.push([
                    op::READ,
                    src.channel().index() as u32,
                    (kk % tt_isa::dram::PORTS as usize) as u32,
                    (src.offset() + from) as u32,
                    (slot + from) as u32,
                    (face + row_bytes) as u32,
                    0,
                    0,
                ]);
                for (half, to) in (0..2u64)
                    .flat_map(|half| [Some(dst(item, half)), also.map(|f| f(item, half))])
                    .enumerate()
                {
                    let half = half as u64 / 2;
                    let Some(Some((to, at))) = to else {
                        continue;
                    };
                    write.push([
                        op::WRITE,
                        to.channel().index() as u32,
                        0,
                        (to.offset() + at) as u32,
                        (slot + from + half * face) as u32,
                        row_bytes as u32,
                        0,
                        0,
                    ]);
                }
            }
            vec![Step::Transfer {
                what,
                depth: 1,
                batches: vec![TransferBatch { read, write }],
            }]
        })
        .collect())
}

/// [`split_row`]'s negative controls (`step312_split_row`). Process-wide; a gate's control,
/// never a result.
static PROBE_SPLIT_ROW: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// A [`split_row`] control ([`probe_split_row`]).
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitRowProbe {
    /// The move as built.
    Off = 0,
    /// Each face row lands one output row further on (a head off by one), the last row's in the
    /// first.
    RowShifted = 1,
    /// Each source tile's two face rows land in each other's place.
    HalvesSwapped = 2,
}

/// Turn a [`split_row`] control on, or off with [`SplitRowProbe::Off`].
#[doc(hidden)]
pub fn probe_split_row(p: SplitRowProbe) {
    PROBE_SPLIT_ROW.store(p as u8, std::sync::atomic::Ordering::SeqCst);
}

/// One source row's runs of `w` values laid out as the rows of a `[rows, w]` tensor
/// ([`split_row`]): output row `j` is row `at[0]`'s columns `at[1] + j stride..at[1] + j stride +
/// w`. `stride == w` is one run of `rows w` consecutive values (attention's heads split out of a
/// one-row projection, `[1, h hd]` as `[h, hd]`); a wider stride takes every head's first `w`
/// columns (Qwen3.5's queries, each head's `hd` beside its gate's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowSplit {
    pub at: [usize; 2],
    pub rows: usize,
    pub w: usize,
    pub stride: usize,
}

impl RowSplit {
    /// One run of `rows w` values from `at`, in rows of `w`.
    pub fn run(at: [usize; 2], rows: usize, w: usize) -> Self {
        RowSplit {
            at,
            rows,
            w,
            stride: w,
        }
    }

    /// The source columns it reads past `at[1]`: up to the last row's end.
    fn span(&self) -> usize {
        self.rows
            .saturating_sub(1)
            .saturating_mul(self.stride)
            .saturating_add(self.w)
    }

    /// The source tiles [`split_row`] reads, counted from `at[1]`'s: those that hold a value it
    /// takes, an entry each, which its units are spread over.
    fn tiles(&self) -> Vec<usize> {
        (0..self.span().div_ceil(32))
            .filter(|kk| (0..2).any(|half| self.place(32 * kk + 16 * half).is_some()))
            .collect()
    }

    /// Where source column `at[1] + x` goes, if anywhere: its output row and column.
    fn place(&self, x: usize) -> Option<(usize, usize)> {
        let (j, y) = (x / self.stride, x % self.stride);
        (j < self.rows && y < self.w).then_some((j, y))
    }
}

/// Row `s.at[0]`'s runs of `t` from column `s.at[1]` (a multiple of 32) laid out `[s.rows, s.w]`
/// ([`RowSplit`]): attention's head split of a one-row projection, which changes the stored
/// matrix, so no view in tiles holds it. `w` and the stride are multiples of 16, so every 16 datums
/// of a source tile's face row land as one face row of the output, or nowhere; `w = 32` of a whole
/// row is [`pack_row`]'s layout, in a tensor of `t`'s own slot size.
///
/// Spread over the source tiles that hold a value it takes, one entry a tile on `units`: each reads
/// its row (one read) and writes its face rows into place (up to two `WRITE`s), B reading and NC
/// writing ([`Step::Transfer`]), no kernel, as [`pack_rows`] moves. Where the per-element
/// [`repack`] builds a job an output tile (a 24-head row's 4 tiles: 4 units, each reading 24
/// source tiles), this spreads the same bytes over as many units as there are source tiles. Data
/// movement only, so bit for bit, any 32-bit element or BF16; BFP is refused
/// ([`face_row_bytes`]). The output's padding (past `w` columns in its last tile column, past
/// `rows` rows) is not written: [`Pad::Undefined`].
///
/// `twin`, for one output row of F32 whole tiles: the row's packed twin (`[w / 32, 32]`, as
/// [`pack_row`] lays it out, [`Session::packed_twin`]) written by the same jobs, each face row
/// also written to its place there, as [`repack_many`]'s twin: a norm or a product after it
/// reads the row with no packing op.
///
/// [`Session::packed_twin`]: crate::session::Session::packed_twin
pub fn split_row(
    alloc: &mut DramAlloc,
    t: &DramTensor,
    s: RowSplit,
    units: usize,
    twin: Option<&DramTensor>,
) -> Result<Work> {
    let row_bytes = face_row_bytes(t, SPLIT_ROW)?;
    let RowSplit {
        at: [r, c0],
        rows,
        w,
        stride,
    } = s;
    if r >= t.rows
        || c0 % 32 != 0
        || rows == 0
        || w == 0
        || w % 16 != 0
        || stride < w
        || stride % 16 != 0
        || c0 + s.span() > t.cols
        || t.placement.by_column.is_some()
    {
        return Err(TensorError::Shape(format!(
            "a split row: row {r} of [{}, {}] from column {c0} as {rows} rows of {w} a stride of \
             {stride} apart (columns from a tile, w and the stride multiples of 16, the stride at \
             least w, inside an interleaved tensor)",
            t.rows, t.cols
        )));
    }
    if let Some(twin) = twin {
        if rows != 1
            || w % 32 != 0
            || t.elem != Elem::F32
            || twin.elem != Elem::F32
            || [twin.rows, twin.cols] != [w / 32, 32]
        {
            return Err(TensorError::Shape(format!(
                "a packed twin [{}, {}] {:?} for a split row of {rows} rows of {w} {:?}: one F32 \
                 row of whole tiles",
                twin.rows, twin.cols, twin.elem, t.elem
            )));
        }
    }
    let face = 16 * row_bytes;
    let out = DramTensor::alloc_elem(alloc, rows, w, t.elem)?;
    let probe = PROBE_SPLIT_ROW.load(std::sync::atomic::Ordering::Relaxed);
    // The twin's control ([`probe_twin_row_shift`]): each face row one twin row on, in its face.
    let shift = PROBE_TWIN_ROW_SHIFT.load(std::sync::atomic::Ordering::Relaxed) as usize;
    // The source tiles that hold a value it takes (with a stride wider than `w`, a head's other
    // columns may fill whole tiles).
    let tiles = s.tiles();
    // Output column `y` of the one row at the twin's row `y / 32`, column `y % 32`.
    let to_twin = twin.map(|twin| {
        let tiles = &tiles;
        move |q: usize, half: u64| {
            let (_, y) = s.place(32 * tiles[q] + 16 * half as usize)?;
            let (tr, tc) = (y / 32, y % 32);
            let f = 2 * ((tr % 32) / 16) + tc / 16;
            Some((
                twin.tile(tr / 32, 0),
                TILE_DATA + f as u64 * face + ((tr + shift) % 16) as u64 * row_bytes,
            ))
        }
    });
    let jobs = face_row_jobs(
        t,
        tiles.len(),
        |q| (r, c0 / 32 + tiles[q]),
        |q, half| {
            let half = match probe == SplitRowProbe::HalvesSwapped as u8 {
                true => 1 - half,
                false => half,
            };
            // The source face row's first datum, counted from `c0`: its output row and column.
            let (mut j, y) = s.place(32 * tiles[q] + 16 * half as usize)?;
            if probe == SplitRowProbe::RowShifted as u8 {
                j = (j + 1) % rows;
            }
            let f = 2 * ((j % 32) / 16) + (y % 32) / 16;
            Some((
                out.tile(j / 32, y / 32),
                TILE_DATA + f as u64 * face + (j % 16) as u64 * row_bytes,
            ))
        },
        to_twin.as_ref().map(|f| f as &FaceRowDst<'_>),
        units,
        SPLIT_ROW,
    );
    let jobs = match jobs {
        Ok(j) => j,
        Err(e) => {
            alloc.free(&out.placement);
            return Err(e);
        }
    };
    out.set_pad(Pad::Undefined);
    let mut desc = crate::graph::OpDesc::new("split_row", [t], [&out]);
    if let Some(twin) = twin {
        desc = desc.writing(twin);
    }
    Ok(Work { out, jobs, desc })
}

/// The most live rows a dense form carries ([`rows_to_dense`]):
/// at 16 a tile's rows 0..16 of faces 0 and 1 are already half its bytes,
/// so past it whole tiles are sent (a prompt chunk's 32 rows fill them).
pub const DENSE_ROWS_MAX: usize = 16;

/// The rows a dense form of `m` live rows carries: `m` rounded up to a power of two, so a tile's
/// share (`128 m'` bytes of FP32: its faces 0 and 1, rows `0..m'`) divides a slot's 4,096 data
/// bytes and never straddles two slots. `None` for 0 or past [`DENSE_ROWS_MAX`].
pub fn dense_rows(m: usize) -> Option<usize> {
    (1..=DENSE_ROWS_MAX)
        .contains(&m)
        .then(|| m.next_power_of_two())
}

/// The slots the dense form of an FP32 `[m, n]` takes ([`rows_to_dense`]): `ceil(n / 32)` tiles'
/// shares of `128 m'` bytes, end to end. `None` where [`dense_rows`] is.
pub fn dense_slots(m: usize, n: usize) -> Option<usize> {
    let r = dense_rows(m)?;
    Some((n.div_ceil(32) * 128 * r).div_ceil(4096))
}

static DENSE_SKEW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DENSE_FIRST_ROW: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// A negative control for the dense form: [`rows_from_dense`] reads every share `bytes` late (a
/// multiple of 16: the mover's smallest shift, a write's congruence; a one-element shift of 4
/// bytes is refused by its alignment check). **Results wrong.** Process-wide; never for real work.
#[doc(hidden)]
pub fn probe_dense_skew(bytes: u64) {
    DENSE_SKEW.store(bytes, std::sync::atomic::Ordering::Relaxed);
}

/// A negative control for the dense form: [`rows_to_dense`] takes each tile's rows from `row` on
/// (another batch index's row in place of row 0's). **Results wrong.** Process-wide; never for
/// real work.
#[doc(hidden)]
pub fn probe_dense_first_row(row: usize) {
    DENSE_FIRST_ROW.store(row, std::sync::atomic::Ordering::Relaxed);
}

/// Where tile `kk`'s face `h` rows lie in a dense form of `r` rows a tile: the slot, and the byte
/// within it (past the slot's header).
fn dense_at(kk: usize, h: usize, r: usize) -> (usize, u64) {
    let p = (kk * 2 + h) * 64 * r;
    (p / 4096, TILE_DATA + (p % 4096) as u64)
}

/// The checks both directions share: `t` an FP32 `[m, n]` of one tile row, interleaved (a view of
/// one is), `m` at most [`DENSE_ROWS_MAX`]; `dense` FP32, one tile row, interleaved, at least
/// [`dense_slots`] tiles. Returns the rows a tile's share carries and `t`'s tile columns.
fn dense_check(t: &DramTensor, dense: &DramTensor, what: &str) -> Result<(usize, usize)> {
    let refuse = |why: String| {
        Err(TensorError::Shape(format!(
            "{what} of [{}, {}] ({:?}) through [{}, {}] ({:?}): {why}",
            t.rows, t.cols, t.elem, dense.rows, dense.cols, dense.elem
        )))
    };
    if t.elem != Elem::F32 || dense.elem != Elem::F32 {
        return refuse("FP32 only (a row-parallel product's partials)".into());
    }
    let Some(r) = dense_rows(t.rows) else {
        return refuse(format!(
            "1 to {DENSE_ROWS_MAX} rows (more fill half a tile: send whole tiles)"
        ));
    };
    if t.placement.by_column.is_some() || dense.placement.by_column.is_some() {
        return refuse("a tensor laid by column".into());
    }
    if dense.rows > 32 || t.rows > 32 {
        return refuse("more than one tile row".into());
    }
    let need = dense_slots(t.rows, t.cols).expect("checked");
    if dense.grid()[1] < need {
        return refuse(format!("the dense form needs {need} slots"));
    }
    Ok((r, t.cols.div_ceil(32)))
}

/// Tiles a dense move's batch takes: two shares a tile, in a staging run of at most 32 slots.
const DENSE_GROUP: usize = 64;

/// The jobs of `t`'s rows into a dense form:
/// tile `kk`'s rows `0..m'` of faces 0 and 1 (two reads of `64 m'` bytes) end to end at byte
/// `128 m' kk` of `dense` ([`dense_at`]; one write a tile). Data movement only (B reads, NC
/// writes, no kernel), so bit for bit; rows past `t`'s live ones are moved as they lie. A decode
/// row's partial of `[1, 2048]` FP32, 256 KiB of whole tiles, is 8 KiB (2 slots) this way.
pub fn rows_to_dense_jobs(t: &DramTensor, dense: &DramTensor, units: usize) -> Result<Vec<Job>> {
    let (_, nt) = dense_check(t, dense, "a dense form")?;
    runs(nt, units, DENSE_GROUP)
        .into_iter()
        .map(|run| dense_pack_steps(t, dense, &run.collect::<Vec<_>>()))
        .collect()
}

/// The steps that pack tiles `tiles` of `t` (at most [`DENSE_GROUP`]) into `dense`: one
/// transfer, two reads and one write a tile ([`rows_to_dense_jobs`]).
fn dense_pack_steps(t: &DramTensor, dense: &DramTensor, tiles: &[usize]) -> Result<Vec<Step>> {
    use tt_isa::dm::op;
    let (r, _) = dense_check(t, dense, "a dense form")?;
    let first = DENSE_FIRST_ROW.load(std::sync::atomic::Ordering::Relaxed);
    if first + r > 16 {
        return Err(TensorError::Shape(format!(
            "a dense form from row {first}: past a face"
        )));
    }
    let piece = 64 * r;
    let stage = staging(
        "dense rows",
        (16 + DENSE_GROUP * 2 * piece).div_ceil(TILE_SLOT as usize),
    )? + TILE_DATA;
    let (mut read, mut write) = (Vec::new(), Vec::new());
    for (q, &kk) in tiles.iter().enumerate() {
        let src = t.tile(0, kk);
        let at = stage + (q * 2 * piece) as u64;
        for h in 0..2u64 {
            read.push([
                op::READ,
                src.channel().index() as u32,
                (kk % tt_isa::dram::PORTS as usize) as u32,
                (src.offset() + TILE_DATA + h * 1024 + first as u64 * 64) as u32,
                (at + h * piece as u64) as u32,
                piece as u32,
                0,
                0,
            ]);
        }
        let (s, off) = dense_at(kk, 0, r);
        let dst = dense.tile(0, s);
        write.push([
            op::WRITE,
            dst.channel().index() as u32,
            0,
            (dst.offset() + off) as u32,
            at as u32,
            (2 * piece) as u32,
            0,
            0,
        ]);
    }
    Ok(vec![Step::Transfer {
        what: "dense rows",
        depth: 1,
        batches: vec![TransferBatch { read, write }],
    }])
}

static DENSE_MISDEAL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A control for the dense form dealt as its product (`Session::matmul_dram_half_dense`): each
/// tile packed by the job after its writer's (another unit), so the barrier between the product
/// and the pack is needed, and kept. Bit for bit the same; process-wide; for gates.
#[doc(hidden)]
pub fn probe_dense_misdeal(on: bool) {
    DENSE_MISDEAL.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Which of `jobs` writes each tile of `t` (one tile row): the job whose moves (its lists'
/// entries and records as the movers expand them, its transfers' writes) write the tile's first
/// datum. `None` where a tile is written by no job or by two.
pub fn tile_writers(jobs: &[Job], t: &DramTensor) -> Option<Vec<usize>> {
    use tt_isa::dm::op;
    let nt = t.grid()[1];
    let at: Vec<(u32, u64)> = (0..nt)
        .map(|kk| {
            let s = t.tile(0, kk);
            (s.channel().index() as u32, s.offset() + TILE_DATA)
        })
        .collect();
    let mut writer: Vec<Option<usize>> = vec![None; nt];
    for (j, job) in jobs.iter().enumerate() {
        let mut writes: Vec<(u32, u64, u64)> = Vec::new();
        let mut note = |w: [u32; 8]| {
            if w[0] == op::WRITE {
                writes.push((w[1], u64::from(w[3]), u64::from(w[3]) + u64::from(w[5])));
            }
        };
        for step in job {
            match step {
                Step::List { entries, .. } => {
                    let mut i = 0;
                    while i < entries.len() {
                        let n = record::len(entries[i][0]).max(1);
                        if record::is_record(entries[i][0]) {
                            let rec = entries.get(i..i + n)?;
                            record::expand(rec, |w| {
                                note(w);
                                Ok(())
                            })
                            .ok()?;
                        } else {
                            note(entries[i]);
                        }
                        i += n;
                    }
                }
                Step::Transfer { batches, .. } => {
                    for b in batches {
                        b.write.iter().for_each(|&w| note(w));
                    }
                }
                Step::Kernel { .. } => {}
            }
        }
        for (kk, &(ch, a)) in at.iter().enumerate() {
            if writes
                .iter()
                .any(|&(c, lo, hi)| c == ch && lo <= a && a < hi)
            {
                match writer[kk] {
                    Some(p) if p != j => return None,
                    _ => writer[kk] = Some(j),
                }
            }
        }
    }
    writer.into_iter().collect()
}

/// [`rows_to_dense_jobs`] dealt by `writers` (each tile's job, [`tile_writers`]): job `j` of the
/// `jobs` returned packs the tiles job `j` of the product wrote, in order (a job with none is
/// empty), so a session running both on the same spread packs each tile on its writer's unit.
pub fn rows_to_dense_dealt_jobs(
    t: &DramTensor,
    dense: &DramTensor,
    writers: &[usize],
    jobs: usize,
) -> Result<Vec<Job>> {
    let (_, nt) = dense_check(t, dense, "a dense form")?;
    if writers.len() != nt || writers.iter().any(|&j| j >= jobs) {
        return Err(TensorError::Shape(format!(
            "a dense form dealt by {} writers over {jobs} jobs, of {nt} tiles",
            writers.len()
        )));
    }
    let shift = usize::from(DENSE_MISDEAL.load(std::sync::atomic::Ordering::Relaxed));
    let mut out: Vec<Job> = vec![Vec::new(); jobs];
    for (j, job) in out.iter_mut().enumerate() {
        let tiles: Vec<usize> = (0..nt)
            .filter(|&kk| (writers[kk] + shift) % jobs == j)
            .collect();
        for group in tiles.chunks(DENSE_GROUP) {
            job.extend(dense_pack_steps(t, dense, group)?);
        }
    }
    Ok(out)
}

/// The jobs of a dense form ([`rows_to_dense_jobs`]) back into `into`'s rows (`[m, n]`, the shape
/// it was made from): each tile's share read (one read) and its faces 0 and 1 rows `0..m'` written
/// in place (two writes). `into`'s other rows are left as they were.
pub fn rows_from_dense_jobs(
    dense: &DramTensor,
    into: &DramTensor,
    units: usize,
) -> Result<Vec<Job>> {
    use tt_isa::dm::op;
    let (r, nt) = dense_check(into, dense, "rows from a dense form")?;
    let skew = DENSE_SKEW.load(std::sync::atomic::Ordering::Relaxed);
    let piece = 64 * r;
    let stage = staging(
        "dense rows",
        (16 + skew as usize + DENSE_GROUP * 2 * piece).div_ceil(TILE_SLOT as usize),
    )? + TILE_DATA;
    Ok(runs(nt, units, DENSE_GROUP)
        .into_iter()
        .map(|run| {
            let (mut read, mut write) = (Vec::new(), Vec::new());
            for (q, kk) in run.enumerate() {
                let at = stage + skew + (q * 2 * piece) as u64;
                let (s, off) = dense_at(kk, 0, r);
                let src = dense.tile(0, s);
                read.push([
                    op::READ,
                    src.channel().index() as u32,
                    (kk % tt_isa::dram::PORTS as usize) as u32,
                    (src.offset() + off + skew) as u32,
                    at as u32,
                    (2 * piece) as u32,
                    0,
                    0,
                ]);
                let dst = into.tile(0, kk);
                for h in 0..2u64 {
                    write.push([
                        op::WRITE,
                        dst.channel().index() as u32,
                        0,
                        (dst.offset() + TILE_DATA + h * 1024) as u32,
                        (at + h * piece as u64) as u32,
                        piece as u32,
                        0,
                        0,
                    ]);
                }
            }
            vec![Step::Transfer {
                what: "rows from dense",
                depth: 1,
                batches: vec![TransferBatch { read, write }],
            }]
        })
        .collect())
}

/// [`matmul_dram`] with `K` blocked to at most `max_k_tiles`, reading `A` as `reads` says.
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_dram_limited(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    a_transposed: bool,
    b: &DramTensor,
    b_transposed: bool,
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
    allow_mop: bool,
    pipeline: bool,
    max_k_tiles: Option<std::num::NonZeroUsize>,
    reads: Reads<'_>,
) -> Result<Work> {
    matmul_dram_prefetching(
        alloc,
        a,
        a_transposed,
        b,
        b_transposed,
        route,
        fidelity,
        units,
        allow_mop,
        pipeline,
        max_k_tiles,
        reads,
        &[],
        units,
        &[],
        &[],
        None,
    )
    .map(|(work, ..)| work)
}

/// What a list that reads a product's `B` ahead of it is called: the session puts it in a unit's
/// trace stream ahead of the wait that orders the unit after the ops before the product
/// (`tile_op::matmul::Plan::push_prefetched_jobs`).
pub const PREFETCH: &str = "weight prefetch";

/// What a list that reads a product's `B` ahead on a unit that runs the ops before the product
/// is called (`docs/guide/matmul.md`): its `GATHER` carries
/// [`record::GATHER_PREFETCH`], so the ops' own drains leave its reads in flight, and the job's
/// gather list ends with the `WAIT` that drains them. The capture moves it back in the unit's
/// stream to just after the last weight-streaming product, or towards the last one the unit took
/// part in (`Session::set_prefetch_anchor`); the capture's own run, and any run that is not
/// captured, read it where the job is.
pub const BUSY_PREFETCH: &str = "busy weight prefetch";

/// [`matmul_dram_limited`], with `prefetch` (units at or past `units`, below `spread`) each
/// taking one job of the product whose `B` its own list reads ahead ([`PREFETCH`],
/// `tile_op::matmul::Plan::push_prefetched_jobs`) -- where the product is one row with a packed `A` and
/// its `K` whole or streamed (a prefetching unit's one job is in the first half when pipelined). Returns the work, `Some(spread)` when its jobs are dealt over
/// `spread` units (job `j` to unit `j % spread`), else `None` (over `units`, `prefetch` unused).
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_dram_prefetching(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    a_transposed: bool,
    b: &DramTensor,
    b_transposed: bool,
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
    allow_mop: bool,
    pipeline: bool,
    max_k_tiles: Option<std::num::NonZeroUsize>,
    reads: Reads<'_>,
    prefetch: &[usize],
    spread: usize,
    busy: &[Option<u64>],
    tiles: &[(u8, u8)],
    deal: Option<&[u32]>,
) -> Result<(Work, Option<usize>)> {
    matmul_dram_prefetching_into(
        alloc,
        a,
        a_transposed,
        b,
        b_transposed,
        route,
        fidelity,
        units,
        allow_mop,
        pipeline,
        max_k_tiles,
        reads,
        prefetch,
        spread,
        busy,
        tiles,
        deal,
        None,
    )
}

/// [`matmul_dram_prefetching`] with its result written into `into` where given (a tensor the
/// caller holds, or a column view of one, [`DramTensor::cols_view`]): `[m, n]` of the result's
/// element. The work's `out` then names `into`'s slots and owns none of them.
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_dram_prefetching_into(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    a_transposed: bool,
    b: &DramTensor,
    b_transposed: bool,
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
    allow_mop: bool,
    pipeline: bool,
    max_k_tiles: Option<std::num::NonZeroUsize>,
    reads: Reads,
    prefetch: &[usize],
    spread: usize,
    busy: &[Option<u64>],
    tiles: &[(u8, u8)],
    deal: Option<&[u32]>,
    into: Option<&DramTensor>,
) -> Result<(Work, Option<usize>)> {
    let edge = |packed: Option<TileFormat>| packed.map_or(Elem::F32, Elem::Packed);
    a.expect("a matmul", edge(route.packed_a()))?;
    b.expect("a matmul", edge(route.packed_b()))?;
    // A transposed packed `B` only where the kernel's unpacker transposes it (BF16): the mover
    // transposes FP32 datums alone.
    if route.packed_b().is_some()
        && b_transposed
        && !(reads.unpack_b && route.unpacks_transposed_b())
    {
        return Err(TensorError::Shape(
            "a packed `B` is read untransposed, but a BF16 one the unpacker transposes: store \
             its transpose"
                .into(),
        ));
    }
    // A packed `A` is read untransposed and as whole tiles, or -- BF16 only -- as its last tile
    // row's live rows or as a packed row ([`pack_row`]).
    let packed_row_ok = route.packed_a() == Some(TileFormat::BF16);
    if route.packed_a().is_some()
        && (a_transposed || ((reads.thin || reads.packed_a.is_some()) && !packed_row_ok))
    {
        return Err(TensorError::Shape(format!(
            "a packed `A` ({:?}) is read untransposed and as whole tiles{}",
            route.packed_a(),
            if packed_row_ok {
                ""
            } else {
                ", or as its live rows or a packed row in BF16 only"
            }
        )));
    }
    let (m, ka) = if a_transposed {
        (a.cols, a.rows)
    } else {
        (a.rows, a.cols)
    };
    let (kb, n) = if b_transposed {
        (b.cols, b.rows)
    } else {
        (b.rows, b.cols)
    };
    if ka != kb {
        return Err(TensorError::Shape(format!(
            "[{m}, {ka}] @ [{kb}, {n}]: inner dimensions differ"
        )));
    }
    let k = ka;
    if let Some(t) = into {
        let elem = crate::tile_op::matmul::result_elem(reads.out);
        if [t.rows, t.cols] != [m, n] || t.elem != elem {
            return Err(TensorError::Shape(format!(
                "a [{m}, {n}] {elem:?} product into a [{}, {}] {:?} tensor",
                t.rows, t.cols, t.elem
            )));
        }
    }
    let [mt, kt, nt] = [m.div_ceil(32), k.div_ceil(32), n.div_ceil(32)];
    let (staging, floor, [mc, kc, nc]) =
        chunk_plan([m, k, n], route, fidelity, units, pipeline, max_k_tiles)?;
    // A packed `A` takes a few slots, not `K`'s: its K blocks are as few as fit.
    let kc = match reads.packed_a {
        Some(_) if kc < kt => packed_k_block(kt, max_k_tiles, route, fidelity)?,
        _ => kc,
    };
    // Several tile rows: 2-D blocks with `K` streamed, where the mode asks for them and the
    // modelled time beats this plan's.
    let mut by = match max_k_tiles {
        Some(_) => BlockSource::Forced,
        None => BlockSource::Planner,
    };
    if reads.packed_a.is_none() && max_k_tiles.is_none() {
        let question = block_question(
            [mt, kt, nt],
            [mc, kc, nc],
            [a_transposed, b_transposed],
            units,
            route,
            fidelity,
        );
        // A one-tile-row product measured to stream `K` in blocks (review D1), `A` unshared.
        let thin = match reads.block_stream {
            BlockStream::Measured => ThinQuestion::of(
                [m, k, n],
                [a_transposed, b_transposed],
                route,
                fidelity,
                units,
            ),
            _ => None,
        };
        let thin_choice = thin.and_then(|q| thin_measured_choice(&q));
        let thin_block = thin_choice.flatten().and_then(|c| match c {
            ThinChoice::Block(block) => Some((block, Reuse::Off)),
            ThinChoice::PulledBlock(block, holders) => Some((
                block,
                Reuse::Pull {
                    holders,
                    b_holders: None,
                },
            )),
            ThinChoice::Pull(_) => None,
        });
        // A measured product runs its winner where it fits; one not measured yet, `Auto`'s.
        let (mode, reuse) = match (thin_block, reads.block_stream, measured_choice(&question)) {
            (Some((block, reuse)), _, _) => (BlockStream::Fixed(block), reuse),
            (None, BlockStream::Measured, Some(Some(c))) if measured_fits(&question, c.block) => {
                (BlockStream::Fixed(c.block), c.reuse)
            }
            (None, BlockStream::Measured, Some(None)) => (BlockStream::Off, reads.reuse),
            (None, mode, _) => (mode, reads.reuse),
        };
        by = match (reads.block_stream, thin.filter(|_| thin_choice.is_some())) {
            (BlockStream::Fixed(_), _) => BlockSource::Forced,
            (BlockStream::Off | BlockStream::Auto, _) => BlockSource::Planner,
            (BlockStream::Measured, Some(q)) => thin_source(&q),
            // A measured block that does not fit here leaves the mode as asked.
            (BlockStream::Measured, None) if mode == BlockStream::Measured => {
                BlockSource::Unmeasured
            }
            (BlockStream::Measured, None) => block_source(&question),
        };
        if let Some((shape, layout)) = block_stream_plan(
            mode,
            [mt, kt, nt],
            units,
            question.other_us(),
            route,
            fidelity,
        ) {
            let side = |t: &DramTensor, transposed| crate::tile_op::matmul::Side {
                at: t.tensor_ref(),
                transposed,
                elem: t.elem,
                live_rows: reads.thin,
            };
            // `A`'s stack, where the blocks take whole tiles of it (`Session::stack_for`).
            let stack = reads
                .stacked_a
                .zip(stack_height(m))
                .filter(|_| matches!(reuse, Reuse::Off | Reuse::Auto) && stacks(layout.tiles[1]));
            let mut op = crate::tile_op::matmul(
                side(a, a_transposed),
                side(b, b_transposed),
                [m, k, n],
                route,
                fidelity,
                reads.unpack_b && route.unpacks_transposed_b(),
                None,
                crate::tile_op::matmul::Schedule::BlockStream {
                    tiles: layout.tiles,
                    stacked: stack.map(|(s, rows)| (s.tensor_ref(), rows)),
                },
                reads.out,
                crate::matmul::PackLayout::Tiles,
            )?;
            op.share = crate::tile_op::reuse::share(reuse, tiles);
            if let (1, Some(share)) = (mt, &mut op.share) {
                // As a whole-`K` one-row product's ([`thin_share`]).
                share.early = share.b_holders.is_none() && share.multicast.is_none();
            }
            // `B` read ahead under the ops since the last weights (`tile_op::lower`).
            if op.share.as_ref().is_none_or(|s| s.early) {
                op.ahead = busy.to_vec();
            }
            STACKS.fetch_add(
                u64::from(stack.is_some()),
                std::sync::atomic::Ordering::Relaxed,
            );
            op.reads = vec![
                crate::graph::Declared::of_tensor(stack.map_or(a, |(s, _)| s)),
                crate::graph::Declared::of_tensor(b),
            ];
            let mut work = op.build_into(alloc, units, Overlap::Off, into)?;
            work.desc.name = "matmul";
            work.desc.products = planned_product(
                [mt, kt, nt],
                [1, units],
                ("block stream", shape.tiles),
                by,
                Some(shape.us),
                route,
            );
            return Ok((work, None));
        }
    }
    // The plan's block is what runs, so the arena must keep it (`matmul::plan_floor`) -- except
    // where a packed `A`'s `K` is blocked: its blocks are `packed_k_block`'s, noted where they are
    // placed (`tile_op::allocate`), and its jobs a column each, whatever the plan's width; and a smaller arena keeps `K`
    // blocked (`docs/guide/l1-residency.md`: `down` at 8192, 8960 and 14,336 laid
    // out and timed alike past the plan's floor).
    if !(reads.packed_a.is_some() && kc < kt) {
        crate::l1::note_planned(crate::l1::Planned {
            top: 0,
            need: floor,
        });
    }
    let col_runs = thin_runs([mt, kt, nt], [kc, nc], staging, units);
    let share = match reads.packed_a {
        Some(_) => None,
        None => thin_share(
            ThinQuestion::of(
                [m, k, n],
                [a_transposed, b_transposed],
                route,
                fidelity,
                units,
            ),
            reads.reuse,
            tiles,
        ),
    };
    let [mc, nc] = blocks([mt, nt], [mc, nc], units);
    let (ra, rb) = (a.tensor_ref(), b.tensor_ref());
    let c = match into {
        Some(t) => t.alias(),
        None => {
            DramTensor::alloc_elem(alloc, m, n, crate::tile_op::matmul::result_elem(reads.out))?
        }
    };
    let rc = c.tensor_ref();
    let mut jobs = Vec::new();
    if reads.packed_a.is_some() && (m != 1 || a_transposed) {
        return Err(TensorError::Shape(format!(
            "a packed `A` is one row read as it is, not [{m}, {k}] transposed {a_transposed}"
        )));
    }
    let plan = crate::tile_op::matmul::Plan {
        tiles: [mt, kt, nt],
        m,
        block: [mc, nc],
        k_block: kc,
        staging,
        units,
        route,
        fidelity,
        allow_mop,
        thin: if reads.thin {
            thin_rows(m, a_transposed)
        } else {
            0
        },
        resident_a: reads.resident_a && staging == Staging::Slots,
        b_by_column: false,
        col_runs,
        unpack_b: reads.unpack_b && route.unpacks_transposed_b(),
        packed_a: reads.packed_a.map(DramTensor::tensor_ref),
        // Only where `K` would be blocked: a whole `K` is one batch a column, and each chunk
        // batch's own reload, pack and retire (~3 us a chunk, profile `1792358552`) cost a unit
        // of several columns more than the compute they hide.
        stream_k: reads.stream_k
            && reads.packed_a.is_some()
            && mt == 1
            && staging == Staging::Slots
            && kc < kt,
        busy: busy.to_vec(),
        deal: deal.map(<[u32]>::to_vec),
        out: reads.out,
        pack: crate::matmul::PackLayout::Tiles,
        share,
    };
    let prefetch = &prefetch[..prefetch
        .len()
        .min(reads.prefetch_units[usize::from(plan.stream_k)])];
    let prefetching = !prefetch.is_empty()
        && plan.packed_a.is_some()
        && mt == 1
        && if plan.stream_k {
            reads.stream_prefetch
        } else {
            kc >= kt
        }
        && prefetch.iter().all(|&u| (units..spread).contains(&u));
    let pushed = if prefetching {
        plan.push_prefetched_jobs(
            &mut jobs,
            [ra, rb, rc],
            [a_transposed, b_transposed],
            prefetch,
            spread,
        )
    } else {
        plan.push_jobs(&mut jobs, [ra, rb, rc], [a_transposed, b_transposed])
            .map(|tile| vec![tile])
    };
    let tiles = match pushed {
        Ok(tiles) => tiles,
        Err(e) => {
            alloc.free(&c.placement);
            return Err(e);
        }
    };
    // A packed `A` is read from its packed row, and `A` itself not at all
    // (`record::GATHER_A_RESIDENT`).
    let a_read = reads.packed_a.unwrap_or(a);
    // Under `PROBE_SKIP_WEIGHTS` a product with a packed `A` gathers nothing: it reads no `B`.
    let b_read = (reads.packed_a.is_none() || !probing_skip_weights()).then_some(b);
    let mut desc = tiles.into_iter().fold(
        crate::graph::OpDesc::new("matmul", std::iter::once(a_read).chain(b_read), [&c]),
        crate::graph::OpDesc::with_tile,
    );
    // The block that was forced fits no block stream: what runs is the planner's.
    if by == BlockSource::Forced && max_k_tiles.is_none() {
        by = BlockSource::Planner;
    }
    // A packed row's plan is its own, which no model was asked about.
    let model = reads.packed_a.is_none() && max_k_tiles.is_none();
    desc.products = planned_product(
        [mt, kt, nt],
        [1, units],
        other_form([mt, kt, nt], [mc, kc, nc]),
        by,
        model.then(|| blocked_paths_model([mt, kt, nt], [mc, kc, nc], units)),
        route,
    );
    Ok((Work { out: c, jobs, desc }, prefetching.then_some(spread)))
}

/// What the session measures of a one-tile-row product of several rows (a batch's,
/// `docs/guide/matmul.md`): whether its units pull `A` from holders, and from how many
/// ([`thin_share`]), or stream `K` in one-tile-row blocks ([`ThinChoice::Block`], review D1). Each unit reads all of such a product's `A` (its rows are every unit's), so
/// at 32 rows `A`'s reads cost as much as the weights' (the 1.7B's batch-32 step, `A` made free,
/// 24.06 -> 19.30 ms, `1795227763`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ThinQuestion {
    pub m: usize,
    pub tiles: [usize; 3],
    pub transposed: [bool; 2],
    pub route: SrcRoute,
    pub fidelity: Fidelity,
    pub units: usize,
}

impl ThinQuestion {
    /// `op(A) @ op(B)`, `[m, k, n]`, on `units`: `None` unless it is one tile row of more than
    /// one row (a one-row `A` is packed: batch 1 never shares) over two or more column tiles and
    /// units.
    pub fn of(
        [m, k, n]: [usize; 3],
        transposed: [bool; 2],
        route: SrcRoute,
        fidelity: Fidelity,
        units: usize,
    ) -> Option<Self> {
        let tiles = [m.div_ceil(32), k.div_ceil(32), n.div_ceil(32)];
        (tiles[0] == 1 && m > 1 && tiles[2] >= 2 && units >= 2).then_some(Self {
            m,
            tiles,
            transposed,
            route,
            fidelity,
            units,
        })
    }
}

/// The holders a measured one-tile-row product may pull `A` from ([`ThinQuestion`]): each
/// holder's L1 serves its readers' copies, so with ~96 readers a few holders would each serve
/// megabytes.
pub const THIN_PULL_HOLDERS: [usize; 3] = [8, 16, 32];

/// The one-tile-row blocks a measured [`ThinQuestion`] also times, `[1, kq, nb]`
/// ([`BlockStream::Fixed`] at one tile row): `K` streamed `kq` tiles a chunk with its partials in
/// L1, and `nb` output columns a job, so each `A` chunk read serves `nb` columns (review D1's
/// bound, `1795801332`-`1795801529`: at 32 rows `down` 140.8 -> 83.0 us at `[1, 32, 2]`, `qkv`
/// 69.2 -> 49.2 at `[1, 32, 4]`).
pub const THIN_BLOCKS: [[usize; 3]; 6] = [
    [1, 16, 2],
    [1, 32, 2],
    [1, 64, 2],
    [1, 16, 4],
    [1, 32, 4],
    [1, 64, 4],
];

/// The blocks a measured one-tile-row product of `nt` output columns on `units` units also times:
/// [`THIN_BLOCKS`], and where a unit's even share is wider than they are, blocks that wide, so that
/// every unit runs one job and reads `A` once: `A` is every job's, and a wide product's jobs read it
/// more often than they need (the 624 + 624 columns of Muse Glimmer's `gate|up` in jobs of 4 on 96
/// units: 312 times). And two columns of half of `K` a chunk, the whole of which is read ahead
/// (`tile_op::lower`).
pub fn thin_blocks([kt, nt]: [usize; 2], units: usize) -> Vec<[usize; 3]> {
    let share = nt.div_ceil(units.max(1));
    let widest = THIN_BLOCKS.iter().map(|b| b[2]).max().unwrap_or(0);
    let wide = [8, 16, 32]
        .into_iter()
        .filter(|_| share > widest)
        .flat_map(|kq| [[1, kq, share.div_ceil(2)], [1, kq, share]]);
    let half = kt.div_ceil(2);
    let whole = (half > 64 && half <= 128).then_some([1, half, 2]);
    THIN_BLOCKS.into_iter().chain(wide).chain(whole).collect()
}

/// How a measured one-tile-row product of several rows runs, other than unshared: `A` pulled
/// from holders, or `K` streamed in one-tile-row blocks (`A` unshared). Bit for bit either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ThinChoice {
    /// `A` pulled from this many holders a group ([`thin_share`]).
    Pull(usize),
    /// [`BlockStream::Fixed`] with this `[1, kq, nb]` ([`THIN_BLOCKS`]).
    Block([usize; 3]),
    /// Such a block with `A` pulled from this many holders: a unit's mover takes ~0.33 us to issue
    /// a read however short, and `A` read alone is one a tile of `K`, twice a chunk's reads of a `B`
    /// laid by column (Muse Glimmer's `o`, 64 `K` tiles: 31 of its 60 us, `1798030631`).
    PulledBlock([usize; 3], usize),
}

/// The holders a [`ThinChoice::PulledBlock`] candidate pulls from.
pub const THIN_BLOCK_HOLDERS: [usize; 2] = [8, 16];

/// Each candidate a [`ThinQuestion`]'s measurement timed (`None` unshared) and its time in us.
pub type ThinTrials = Vec<(Option<ThinChoice>, f64)>;

/// Each [`ThinQuestion`]'s choice (`None`: unshared), and every candidate's time.
type ThinMeasurements = std::collections::HashMap<ThinQuestion, (Option<ThinChoice>, ThinTrials)>;

fn thin_measurements() -> std::sync::MutexGuard<'static, ThinMeasurements> {
    static MEASURED: std::sync::OnceLock<std::sync::Mutex<ThinMeasurements>> =
        std::sync::OnceLock::new();
    MEASURED.get_or_init(Default::default).lock().unwrap()
}

/// What was measured for `q` in this process: `Some(choice)` (`None` inside: unshared), or
/// `None` where it was not measured yet.
pub fn thin_measured_choice(q: &ThinQuestion) -> Option<Option<ThinChoice>> {
    if let Some(m) = thin_measurements().get(q) {
        return Some(m.0);
    }
    // Measured by an earlier process ([`use_block_cache`]): kept for this one, nothing timed.
    let choice = disk_choices()
        .as_ref()?
        .thin
        .get(&format!("{q:?}"))
        .copied()?;
    from_file().insert(format!("{q:?}"));
    thin_measurements().insert(*q, (choice, Vec::new()));
    Some(choice)
}

/// What `q`'s measurement timed, each candidate's holders and us, if it was measured.
pub fn thin_measured_trials(q: &ThinQuestion) -> Option<ThinTrials> {
    thin_measurements().get(q).map(|m| m.1.clone())
}

/// Every [`ThinQuestion`] measured in this process: its choice and what was timed.
pub fn thin_measured() -> Vec<(ThinQuestion, Option<ThinChoice>, ThinTrials)> {
    thin_measurements()
        .iter()
        .map(|(q, (c, t))| (*q, *c, t.clone()))
        .collect()
}

/// Keep `choice` as `q`'s for the rest of the process, with what was timed.
pub(crate) fn note_thin_measured(q: ThinQuestion, choice: Option<ThinChoice>, timed: ThinTrials) {
    // Only a measurement that timed something is kept for later processes: one that failed
    // (nothing timed) is this process's.
    if !timed.is_empty() {
        persist(format!("T\t{q:?}\t{}", encode_thin(choice)), |d| {
            d.thin.insert(format!("{q:?}"), choice);
        });
    }
    thin_measurements().insert(q, (choice, timed));
}

/// How a one-tile-row product of several rows shares its `A` reads under `reuse`: an explicit
/// [`Reuse::Pull`] as asked (its holders; `B` is never shared here), [`Reuse::Auto`] what a
/// measurement chose (`Session`'s, in a capture; a [`ThinChoice::Block`] reads `A` unshared),
/// nothing otherwise or unmeasured. Bit for bit
/// either way: a copy lands the bytes a read would, in the same slots.
pub(crate) fn thin_share(
    q: Option<ThinQuestion>,
    reuse: Reuse,
    tiles: &[(u8, u8)],
) -> Option<crate::tile_op::Share> {
    let q = q?;
    let holders = match reuse {
        Reuse::Pull { holders, .. } => holders,
        Reuse::Auto => match thin_measured_choice(&q).flatten()? {
            ThinChoice::Pull(holders) => holders,
            ThinChoice::Block(_) | ThinChoice::PulledBlock(..) => return None,
        },
        Reuse::Off | Reuse::Multicast { .. } => return None,
    };
    crate::tile_op::reuse::share(
        Reuse::Pull {
            holders,
            b_holders: None,
        },
        tiles,
    )
    .map(|share| crate::tile_op::Share {
        early: true,
        ..share
    })
}

/// A one-tile-row product's output columns, one run a job, in the order a
/// session deals them (job `j` to unit `j % units`): whole rounds of the plan's
/// width `nc`, then what is left as even runs over as many units as it covers.
/// [`blocks`] cuts every job `nc` wide, so the last round's few jobs leave most
/// units idle while some do a whole block more (`[1, 2048] @ [2048, 8192]`, `nc`
/// 2 on 120 units: 8 units run two jobs of 2, 4 columns; spread, 16 run 2 + 1,
/// and no unit more than the 3 that 256 columns over 120 units need). For
/// `K` whole and unpipelined only (`None` otherwise, and with no columns past
/// one per unit to deal). Each output tile's accumulation is unchanged: only
/// which job holds it moves.
pub fn thin_runs(
    [mt, kt, nt]: [usize; 3],
    [kc, nc]: [usize; 2],
    staging: Staging,
    units: usize,
) -> Option<Vec<std::ops::Range<usize>>> {
    if mt != 1 || kc < kt || staging != Staging::Slots || nt <= units || nc == 0 {
        return None;
    }
    let full = nt / (units * nc) * units * nc;
    let mut out: Vec<_> = (0..full).step_by(nc).map(|j| j..j + nc).collect();
    out.extend(
        runs(nt - full, units, nc)
            .into_iter()
            .map(|r| full + r.start..full + r.end),
    );
    Some(out)
}

/// The even deal's probe (`docs/guide/matmul.md`): a one-row product with
/// prefetching units and `K` whole deals its in-span columns over its own units **and** its
/// prefetching ones ([`dealt_runs`]), each unit's share by its weight (indexed by unit, a missing
/// weight 1; none: even). Set, it takes precedence over the session's even deal
/// (`Session::set_even_deal`, on by default); off (`None`), the session's choice stands. Bit for
/// bit either way: only which unit holds a column moves. Dev-facing: position weights were bounded
/// and killed (a unit's rate follows the load its deal gives it).
static PROBE_DEAL: std::sync::Mutex<Option<Vec<u32>>> = std::sync::Mutex::new(None);

/// Turn [`PROBE_DEAL`] on with these per-unit weights (empty: even), or off, process-wide.
#[doc(hidden)]
pub fn probe_deal(weights: Option<Vec<u32>>) {
    *PROBE_DEAL.lock().unwrap_or_else(|e| e.into_inner()) = weights;
}

pub(crate) fn probing_deal() -> Option<Vec<u32>> {
    PROBE_DEAL.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// `total` cut in proportion to `weights` (all zero counts as all one), in whole parts summing
/// to `total`: each its floor, then one more to the largest remainders, ties to the later.
pub fn weighted_counts(total: usize, weights: &[u32]) -> Vec<usize> {
    if weights.is_empty() {
        return Vec::new();
    }
    let ones = weights.iter().all(|&w| w == 0);
    let w = |i: usize| if ones { 1 } else { u128::from(weights[i]) };
    let sum: u128 = (0..weights.len()).map(w).sum();
    let mut out: Vec<usize> = (0..weights.len())
        .map(|i| (total as u128 * w(i) / sum) as usize)
        .collect();
    let mut left = total - out.iter().sum::<usize>();
    // The remainders, as numerators over `sum`, largest first, the later first among equals.
    let mut order: Vec<usize> = (0..weights.len()).collect();
    order.sort_by_key(|&i| {
        (
            std::cmp::Reverse(total as u128 * w(i) % sum),
            std::cmp::Reverse(i),
        )
    });
    for i in order {
        if left == 0 {
            break;
        }
        out[i] += 1;
        left -= 1;
    }
    out
}

/// [`PROBE_DEAL`]'s deal of columns `cols` at most `nc` a run: per unit of `deal` (a product's own
/// units `0..units` first, then its prefetching units), its runs in order. Round 0 gives each own
/// unit `nc` columns (its first job, which it reads ahead where it is busy); every unit of `deal`
/// then takes its weighted share ([`weighted_counts`], `weights` by unit, a missing weight 1) of
/// the rest, in rounds of at most `nc` each, the columns of a round in `deal`'s order -- so
/// neighbours start on neighbouring channels, as [`thin_runs`]' rounds do. `None` where the own
/// units' first round would not fit.
pub fn dealt_runs(
    cols: std::ops::Range<usize>,
    nc: usize,
    units: usize,
    deal: &[usize],
    weights: &[u32],
) -> Option<Vec<Vec<std::ops::Range<usize>>>> {
    if nc == 0 || units == 0 || deal.len() < units || cols.len() < units * nc {
        return None;
    }
    let rest = cols.len() - units * nc;
    let w: Vec<u32> = deal
        .iter()
        .map(|&u| weights.get(u).copied().unwrap_or(1))
        .collect();
    let share = weighted_counts(rest, &w);
    let mut out: Vec<Vec<std::ops::Range<usize>>> = vec![Vec::new(); deal.len()];
    let mut j = cols.start;
    for runs in out.iter_mut().take(units) {
        runs.push(j..j + nc);
        j += nc;
    }
    let mut taken = vec![0usize; deal.len()];
    while j < cols.end {
        for (d, runs) in out.iter_mut().enumerate() {
            let t = nc.min(share[d] - taken[d]);
            if t > 0 {
                runs.push(j..j + t);
                taken[d] += t;
                j += t;
            }
        }
    }
    Some(out)
}

/// `A` slots a K block of `count` tiles takes with `A` packed: the packed tiles its `K` range
/// may span.
pub(crate) fn packed_a_slots(count: usize) -> usize {
    count.div_ceil(32) + 1
}

/// The K block of a product with a packed `A` ([`Reads::packed_a`]): `kt` cut into the fewest
/// blocks of equal size (at most `limit`) whose layout ([`matmul::k_block_layout_with`]) and
/// programs fit. `down` (`K` = 8192) takes two of 128 where a thin `A`'s 64 slots a block left
/// four of 64: half the blocks' compute between reads, and half the partials through GDDR.
fn packed_k_block(
    kt: usize,
    limit: Option<std::num::NonZeroUsize>,
    route: SrcRoute,
    fidelity: Fidelity,
) -> Result<usize> {
    let limit = limit.map_or(kt, |l| l.get());
    for blocks in 2..=kt {
        let kc = kt.div_ceil(blocks);
        if kc > limit {
            continue;
        }
        // A measurement: the block chosen is noted where it is placed (`tile_op::allocate`).
        let Ok((layout, reload)) = crate::l1::unnoted(|| {
            matmul::k_block_layout_with(kc, packed_a_slots(kc), route.packed_row_slots())
        }) else {
            continue;
        };
        let layout = matmul::Layout {
            outputs: matmul::packed_a_pairs(
                &layout.outputs,
                layout.a_at,
                0,
                route.packed_row_bytes(),
            ),
            ..layout
        };
        let fits = [None, Some(reload)].into_iter().all(|r| {
            matmul::k_block_kernel(
                &layout,
                r,
                route,
                fidelity,
                false,
                matmul::LiveRows::All,
                matmul::Out::Fp32,
            )
            .iter()
            .all(|p| {
                p.len() <= tt_isa::mailbox::PROGRAM_MAX as usize
                    && p.len() * 4 <= tt_isa::l1::PROGRAM_CACHE.len() as usize / 2
            })
        });
        if fits {
            return Ok(kc);
        }
    }
    Err(TensorError::Shape(
        "no K-block matmul of a packed A fits".into(),
    ))
}

/// Fewest chunks a streamed column's `K` is cut into (`tile_op::matmul::Schedule::Stream`): the
/// mover reads one while the kernel computes the one before, so the last's compute is what is
/// left after the reads.
const MIN_STREAM_CHUNKS: usize = 4;

/// The chunk size of a `kt`-tile `K` streamed with a packed `A` (`tile_op::matmul::Schedule::Stream`),
/// and its layout: an even number of chunks (a column's first in half 0, so a unit's columns
/// alternate halves throughout), at least [`MIN_STREAM_CHUNKS`], each at most `limit` tiles (the
/// K block the product would otherwise take), the fewest whose layout and programs fit.
pub(crate) fn stream_chunks(
    kt: usize,
    limit: usize,
    route: SrcRoute,
    fidelity: Fidelity,
) -> Result<(usize, matmul::StreamLayout)> {
    for chunks in (MIN_STREAM_CHUNKS..=kt.max(MIN_STREAM_CHUNKS)).step_by(2) {
        let kq = kt.div_ceil(chunks);
        if kt.div_ceil(kq) % 2 != 0 || kq > limit {
            continue;
        }
        if let Some(layout) = stream_chunk_fits(kt, kq, route, fidelity) {
            return Ok((kq, layout));
        }
    }
    Err(TensorError::Shape(format!(
        "no K-streamed matmul of {kt} K tiles fits"
    )))
}

/// The layout of a `kt`-tile `K` streamed in chunks of `kq` with a packed `A`
/// ([`stream_chunks`]' test of one chunk size), if it and its programs fit.
fn stream_chunk_fits(
    kt: usize,
    kq: usize,
    route: SrcRoute,
    fidelity: Fidelity,
) -> Option<matmul::StreamLayout> {
    let a_slots = packed_a_slots(kt);
    // A measurement: the chunks chosen are noted where they are placed (`tile_op::allocate`).
    let layout =
        crate::l1::unnoted(|| matmul::k_stream_layout(kq, a_slots, route.b_slot())).ok()?;
    let fits = (0..2).all(|c| {
        let (l, r) = layout.chunk(c, c * kq, kq, route.packed_row_bytes());
        matmul::k_block_kernel(
            &l,
            r,
            route,
            fidelity,
            false,
            matmul::LiveRows::All,
            matmul::Out::Fp32,
        )
        .iter()
        .all(|p| {
            p.len() <= tt_isa::mailbox::PROGRAM_MAX as usize
                && p.len() * 4 <= tt_isa::l1::PROGRAM_CACHE.len() as usize / 2
        })
    });
    fits.then_some(layout)
}

/// How [`matmul_routed`]'s index moves its `B` ([`record::GATHER_INDEXED`]).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Routed {
    /// `B`'s column blocks: `[1, K] @ [K, experts block]`, the result `[1, k block]`, block `r`
    /// of it from `B`'s block `ids[r]` (a mixture-of-experts layer's `gate` or `up`).
    Columns,
    /// `B`'s row blocks: `[1, k block] @ [experts block, N]`, the result `[1, N]`, `A`'s block
    /// `r` against `B`'s block `ids[r]` (its `down`).
    Rows,
}

/// A routed product's jobs ([`crate::session::Session::matmul_routed`]): `a`, one row, packed as
/// `packed` ([`pack_row`]); `b` a whole matrix of `experts` blocks of `block` tiles (columns or
/// rows, `mode`); the blocks `ids[row, 0..k]` (an I32 tensor) chosen on the card. The product is
/// the plain one over `B`'s first `k` blocks, its column runs (or `K` chunks) cut at the blocks,
/// each `GATHER` then a [`record::GATHER_INDEXED`] of its block's index, so the card reads the
/// chosen blocks; each job first reads the index's tile into `idx_slot`, a tile slot no layout of
/// the job uses (the caller keeps it out of the arena). Each output tile's `K` chain is the plain
/// product's over the chosen blocks: ascending, through FP32 partials.
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_routed(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    packed: &DramTensor,
    b: &DramTensor,
    ids: &DramTensor,
    [row, k]: [usize; 2],
    block: usize,
    mode: Routed,
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
    idx_slot: u64,
    out: matmul::Out,
) -> Result<Work> {
    routed_checks(a, b, ids, [row, k], block, mode, route)?;
    if a.rows != 1 {
        return Err(TensorError::Shape(format!(
            "a routed matmul: [{}, {}] @ [{}, {}]: one row, whole tiles",
            a.rows, a.cols, b.rows, b.cols
        )));
    }
    let n = routed_n(b, k, block, mode);
    let c = DramTensor::alloc_elem(alloc, 1, n, crate::tile_op::matmul::result_elem(out))?;
    let jobs = routed_row_jobs(
        a,
        packed,
        b,
        ids,
        [row, k],
        block,
        mode,
        route,
        fidelity,
        units,
        idx_slot,
        out,
        &c,
        0,
    );
    match jobs {
        // `A` is read from its packed row, and itself not at all; each job reads its index tile.
        Ok((jobs, tile)) => {
            let desc =
                crate::graph::OpDesc::new("routed matmul", [packed, b, ids], [&c]).with_tile(tile);
            Ok(Work { out: c, jobs, desc })
        }
        Err(e) => {
            alloc.free(&c.placement);
            Err(e)
        }
    }
}

/// The most rows [`matmul_routed_rows`] takes: one tile row of `A` and of the result.
pub const ROUTED_ROWS_MAX: usize = 32;

/// [`matmul_routed`] over `t` rows at once (`2..=`[`ROUTED_ROWS_MAX`]), one op: row `i` of the
/// `[t, N]` result is row `i` of `a` against the blocks `ids[row0 + i, 0..k]`, by the jobs the
/// one-row product of that row alone makes (the same tile op, schedule, `K` chains and fidelity:
/// bit for bit its result), each row's `A` its own packed row of `packed` ([`pack_rows`]). The
/// rows' jobs follow one another over the units, each row's continuing a unit's halves from the
/// jobs before (`TileOp::jobs_described`'s `first`). Each row's output lands in its own row of the
/// shared output tiles: its scatters, which would write whole tiles over the other rows', become
/// two face-row writes a tile from row 0 of its output slots ([`scatter_one_row_to_row`]). Rows
/// `t..32` of the result are not written (its padding undefined).
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_routed_rows(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    packed: &DramTensor,
    b: &DramTensor,
    ids: &DramTensor,
    [row0, k]: [usize; 2],
    block: usize,
    mode: Routed,
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
    idx_slot: u64,
    out: matmul::Out,
) -> Result<Work> {
    let t = a.rows;
    if !(2..=ROUTED_ROWS_MAX).contains(&t) {
        return Err(TensorError::Shape(format!(
            "a routed matmul of rows: {t} rows of `A` (2 to {ROUTED_ROWS_MAX}) with indices \
             {row0}..{} of {}",
            row0 + t,
            ids.rows
        )));
    }
    let mut joined = matmul_routed_joined(
        alloc,
        a,
        packed,
        &[b],
        ids,
        [row0, k],
        block,
        mode,
        route,
        fidelity,
        units,
        idx_slot,
        out,
    )?;
    let c = joined.outs.pop().expect("one product's result");
    Ok(Work {
        out: c,
        jobs: joined.jobs,
        desc: joined.desc,
    })
}

/// What [`matmul_routed_joined`] built: each product's result, in the order of its matrices, and
/// the one op's jobs and description.
pub(crate) struct JoinedWork {
    pub outs: Vec<DramTensor>,
    pub jobs: Vec<Job>,
    pub desc: crate::graph::OpDesc,
}

impl JoinedWork {
    /// One product's work.
    pub(crate) fn of(w: Work) -> JoinedWork {
        JoinedWork {
            outs: vec![w.out],
            jobs: w.jobs,
            desc: w.desc,
        }
    }
}

/// Several routed products of one `a` (`t` rows, `1..=`[`ROUTED_ROWS_MAX`]) against matrices `bs`
/// of one shape and format, as **one op** (`docs/guide/mixture-of-experts.md`): a
/// mixture-of-experts layer's `gate` and `up`. Product `p`'s result is the one a routed product of
/// `a` and `bs[p]` alone makes ([`matmul_routed`], [`matmul_routed_rows`]), by its own jobs (the
/// same tile op, schedule, `K` chains and fidelity: bit for bit, ADR 0005), each product's jobs
/// following the one before over the same units and continuing a unit's halves. `a` is read from
/// `packed`, packed once for all of them.
///
/// The products are the op's **ordered parts** (`graph::OpDesc::parts`): none reads or writes what
/// another writes, which their declarations say and the capture holds the moves to
/// (`barriers::check_parts`), so nothing inside the op needs a barrier.
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_routed_joined(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    packed: &DramTensor,
    bs: &[&DramTensor],
    ids: &DramTensor,
    [row0, k]: [usize; 2],
    block: usize,
    mode: Routed,
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
    idx_slot: u64,
    out: matmul::Out,
) -> Result<JoinedWork> {
    let t = a.rows;
    let first_b = *bs
        .first()
        .ok_or_else(|| TensorError::Shape("a routed op of no products".into()))?;
    if bs.iter().any(|b| {
        [b.rows, b.cols] != [first_b.rows, first_b.cols]
            || b.format() != first_b.format()
            || b.elem != first_b.elem
    }) {
        return Err(TensorError::Shape(
            "routed products in one op: every matrix of one shape and format".into(),
        ));
    }
    if !(1..=ROUTED_ROWS_MAX).contains(&t) || row0 + t > ids.rows {
        return Err(TensorError::Shape(format!(
            "a routed matmul of rows: {t} rows of `A` (1 to {ROUTED_ROWS_MAX}) with indices \
             {row0}..{} of {}",
            row0 + t,
            ids.rows
        )));
    }
    for i in 0..t {
        routed_checks(a, first_b, ids, [row0 + i, k], block, mode, route)?;
    }
    let kt = a.cols / 32;
    let rows_of = packed_rows_slots(kt);
    if t > 1 && packed.placement.tiles() < t * rows_of {
        return Err(TensorError::Shape(format!(
            "a routed matmul of {t} rows: their packed rows take {} tiles, not {}",
            t * rows_of,
            packed.placement.tiles()
        )));
    }
    let n = routed_n(first_b, k, block, mode);
    let elem = crate::tile_op::matmul::result_elem(out);
    let mut outs: Vec<DramTensor> = Vec::with_capacity(bs.len());
    let free_all = |alloc: &mut DramAlloc, outs: &[DramTensor]| {
        for c in outs {
            alloc.free(&c.placement);
        }
    };
    for _ in bs {
        match DramTensor::alloc_elem(alloc, t, n, elem) {
            Ok(c) => outs.push(c),
            Err(e) => {
                free_all(alloc, &outs);
                return Err(e);
            }
        }
    }
    let swapped = ROWS_SWAPPED.load(std::sync::atomic::Ordering::Relaxed);
    let aliased = PARTS_ALIASED.load(std::sync::atomic::Ordering::Relaxed);
    let mut all: Vec<Job> = Vec::new();
    // The row of `A` each job reads.
    let mut rows = Vec::new();
    let mut parts = Vec::with_capacity(bs.len());
    let built = bs
        .iter()
        .zip(&outs)
        .enumerate()
        .try_for_each(|(p, (b, c))| {
            // The negative control: every product after the first writes the first one's result.
            let c = match aliased && p > 0 {
                true => &outs[0],
                false => c,
            };
            let mut tile0 = None;
            for i in 0..t {
                let row = match t {
                    1 => packed.clone(),
                    _ => packed_row_of(packed, i, kt),
                };
                let (mut jobs, tile) = routed_row_jobs(
                    a,
                    &row,
                    b,
                    ids,
                    [row0 + i, k],
                    block,
                    mode,
                    route,
                    fidelity,
                    units,
                    idx_slot,
                    out,
                    c,
                    all.len(),
                )?;
                if t > 1 {
                    let at = if swapped { t - 1 - i } else { i };
                    scatter_one_row_to_row(&mut jobs, c, at)?;
                }
                tile0.get_or_insert(tile);
                rows.extend(std::iter::repeat_n(i, jobs.len()));
                all.extend(jobs);
            }
            // `A` is read from its packed rows, and itself not at all; each job reads its index tile.
            let mut part = crate::graph::OpDesc::new("routed matmul", [packed, *b, ids], [c]);
            if let Some(tile) = tile0 {
                part = part.with_tile(tile);
            }
            parts.push(part);
            Ok(())
        });
    if let Err(e) = built {
        free_all(alloc, &outs);
        return Err(e);
    }
    // Job `g` runs on unit `g % units` after job `g - units`. A job holding its row's `A` in one
    // slot for all its blocks (a streamed product's `GATHER_A_RESIDENT`) first reads it there,
    // while the job before on the unit may still be computing from that slot (the run's slot-reuse
    // waits keep a gather off the two halves' slots only): harmless when that job's row is the
    // same (the same bytes, as a one-row product's jobs all are, and each product's of one row),
    // a race when it is another row's (seen on ttsim: the earlier row's result wrong). There, an
    // empty list ends the unit's run of blocks (`Session`'s ownership regions: a run's reader
    // waits for its kernels), and the next row's run starts once the last's kernels are done.
    let units = units.max(1);
    for g in (units..all.len()).rev() {
        if rows[g] != rows[g - units] && holds_a(&all[g]) {
            all[g].insert(
                0,
                Step::List {
                    what: "routed rows' break",
                    entries: Vec::new(),
                },
            );
        }
    }
    let desc = match parts.len() {
        1 => parts.pop().expect("one part"),
        _ => crate::graph::OpDesc::ordered("routed matmul", parts),
    };
    Ok(JoinedWork {
        outs,
        jobs: all,
        desc,
    })
}

/// A **grouped** product (`docs/guide/mixture-of-experts.md`):
/// `a`'s tile rows are pages, each up to 32 tokens routed to one expert, and page `p` is multiplied
/// by the block of `b` that `pid`'s row `p` names on the card (an `[P, 1]` I32 tensor). `Columns`:
/// `[32, K] @ [K, block 32]`, a mixture-of-experts layer's `gate` or `up` for the page's expert,
/// into tile row `p` of a `[P 32, block 32]` result. `Rows`: `[32, block 32] @ [block 32, N]`, its
/// `down`, into tile row `p` of a `[P 32, N]` result. Each page is the plain product of its tile
/// row against block 0, its jobs' gathers then read the page's block
/// ([`record::GATHER_INDEXED`], [`route_gathers`]), so a page streams its expert's weights once
/// for all its tokens, where [`matmul_routed_rows`] streams a token's experts once a token. An
/// index at or past `b`'s blocks stops the mover (`DOMAIN`) before it reads: a page of no tokens
/// names a block the caller keeps zero, or any valid one (its rows are never read).
///
/// With `skip` (`docs/guide/mixture-of-experts.md`), a page whose id is that block or past it holds
/// no tokens (`route::Unused::ZeroBlock`'s id): it reads neither `A` nor `B`
/// ([`record::GATHER_INDEXED`]'s skip word) and its rows of the result are undefined, its kernels
/// run on what their slots hold. The last page, always unused, is still read and computed as named:
/// its last row is the slot every pick not on the card reads (a zero row against a zero weight).
/// Unless `skip` is `b`'s blocks (`route::Unused::Skipped`: one card, no zero block, no pick off
/// the card): then its id names no block and it is skipped as the others are.
///
/// With `dense` (`docs/guide/storage-formats.md`), the result is not tiles but its rows laid
/// dense, as [`crate::index::dense_rows_jobs`] lays a table's (`[pages 32, ceil(N / 1024)]`
/// slots of 1,024 datums, row `r`'s datums in order in tile row `r`'s slots), for
/// [`crate::index::select_dense_jobs`] to pick rows from with no copy: each page's 32 rows are
/// written into their slots by its runs' writers, as [`RowsWrite`] says. With the untilize only
/// the pack and the writes differ: the reads (blocking, order, `A` held) and every datum computed
/// are the tiled product's, so the bits are its own. Face rows also narrow the runs to
/// [`FACE_ROWS_RUN`] tile columns, the same datums (`K` whole). An FP32 result with `K` whole in
/// `Dst` only.
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_grouped(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    b: &DramTensor,
    pid: &DramTensor,
    block: usize,
    mode: Routed,
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
    idx_slot: u64,
    out: matmul::Out,
    skip: Option<usize>,
    dense: Option<RowsWrite>,
) -> Result<Work> {
    let narrow = (dense == Some(RowsWrite::FaceRows)).then_some(FACE_ROWS_RUN);
    grouped_runs(
        alloc, a, b, pid, block, mode, route, fidelity, units, idx_slot, out, skip, dense, narrow,
    )
}

/// The most tile columns a run of a grouped product written as face rows
/// ([`RowsWrite::FaceRows`]) packs: its 64 writes a tile and its reads fit one packet with the
/// block's credits ([`tt_isa::dm::LIST_MAX`] entries). `K` is whole in `Dst`, so a narrower run
/// gives the same datums.
pub(crate) const FACE_ROWS_RUN: usize = 4;

/// [`matmul_grouped`] with its runs at most `narrow` tile columns wide.
#[allow(clippy::too_many_arguments)]
fn grouped_runs(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    b: &DramTensor,
    pid: &DramTensor,
    block: usize,
    mode: Routed,
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
    idx_slot: u64,
    out: matmul::Out,
    skip: Option<usize>,
    dense: Option<RowsWrite>,
    narrow: Option<usize>,
) -> Result<Work> {
    let edge = |packed: Option<TileFormat>| packed.map_or(Elem::F32, Elem::Packed);
    a.expect("a grouped matmul", edge(route.packed_a()))?;
    b.expect("a grouped matmul", edge(route.packed_b()))?;
    let [br, bc] = b.grid();
    let pages = a.rows / 32;
    let (k, n, bound) = match mode {
        Routed::Columns => (a.cols, block * 32, bc / block.max(1)),
        Routed::Rows => (block * 32, b.cols, br / block.max(1)),
    };
    if block == 0
        || a.rows % 32 != 0
        || pages == 0
        || a.cols % 32 != 0
        || b.cols % 32 != 0
        || b.rows % 32 != 0
        || bound == 0
        || match mode {
            Routed::Columns => a.cols != b.rows || bc % block != 0,
            Routed::Rows => a.cols != block * 32 || br % block != 0,
        }
    {
        return Err(TensorError::Shape(format!(
            "a grouped matmul: pages [{}, {}] against [{}, {}] in blocks of {block} tiles ({mode:?}): \
             whole tile rows of `A`, whole blocks of `B`",
            a.rows, a.cols, b.rows, b.cols
        )));
    }
    if pid.elem != Elem::I32 || pid.rows < pages {
        return Err(TensorError::Shape(format!(
            "a grouped matmul of {pages} pages: their ids an I32 [pages, 1] tensor, not {:?} [{}, {}]",
            pid.elem, pid.rows, pid.cols
        )));
    }
    if let Some(skip) = skip {
        if skip == 0 || skip > bound {
            return Err(TensorError::Shape(format!(
                "a grouped matmul skipping pages that name block {skip} or past: 1 to {bound}"
            )));
        }
    }
    let [mt, kt, nt] = [1, k / 32, n / 32];
    let shape = matmul::plan_in([32, k, n], route, fidelity, Staging::Slots)
        .ok_or_else(|| TensorError::Shape(format!("[32, {k}] @ [{k}, {n}] fits no chunk")))?;
    let [mc, kc, nc] = shape.tiles;
    // `K` blocks that never cross one of `B`'s row blocks (`Rows`: `K` is one block, so any cut of
    // it from 0 does not).
    let kc = if kc < kt {
        k_block_size(kc, route, fidelity)?
    } else {
        kc
    };
    // A page's blocks all on one unit, in a row, its `A` held across them
    // (`record::GATHER_A_RESIDENT`, `K` whole): the page reads its `A` once and its block once.
    // Its blocks dealt over the units instead read its `A` once a block (the first form:
    // 18 times a page at Inkling 2 Mini's `gate`, 518 of a product's 811 MB, profile
    // `1797668322`). Pages go to units in turn but the last ([`page_unit`]), a unit's pages one
    // after another.
    //
    // A `B` laid by column is read by column, each of a job's columns in pieces of up to 16 KiB
    // where it read a tile a request, and the page's id once, by its first job: 0.38 (one unit
    // reading) to 0.77 (120) of a page's time at Qwen4's shapes (card 0, `1797737273`;
    // `docs/guide/mixture-of-experts.md`).
    // `K` whole only: a `K` block is a part of a column.
    let by_column = b.placement.layout() == Layout::ByColumn && kc == kt;
    if dense.is_some() && (out != matmul::Out::Fp32 || kc < kt) {
        return Err(TensorError::Shape(format!(
            "a grouped matmul written as dense rows: an FP32 result with `K` whole in `Dst`, \
             not {out:?} with [32, {k}] @ [{k}, {n}] in `K` blocks of {kc} tiles"
        )));
    }
    let plan = crate::tile_op::matmul::Plan {
        tiles: [mt, kt, nt],
        m: 32,
        block: blocks([mt, nt], [mc, narrow.map_or(nc, |w| nc.min(w))], 1),
        k_block: kc,
        staging: Staging::Slots,
        units: 1,
        route,
        fidelity,
        allow_mop: false,
        thin: 0,
        resident_a: true,
        b_by_column: by_column,
        col_runs: None,
        unpack_b: false,
        packed_a: None,
        stream_k: false,
        busy: Vec::new(),
        deal: None,
        out,
        pack: match dense {
            Some(RowsWrite::Untilize) => matmul::PackLayout::Rows,
            Some(RowsWrite::FaceRows) | None => matmul::PackLayout::Tiles,
        },
        share: None,
    };
    let c = match dense {
        None => DramTensor::alloc_elem(
            alloc,
            pages * 32,
            n,
            crate::tile_op::matmul::result_elem(out),
        )?,
        // A slot a row for every 32 tile columns ([`crate::index::dense_rows_jobs`]).
        Some(_) => DramTensor::alloc_elem(alloc, pages * 32 * 32, nt.div_ceil(32) * 32, Elem::F32)?,
    };
    let units = units.max(1);
    // Each unit's jobs in order; job `r` of unit `u` is laid at `r units + u` (job `j` runs on
    // unit `j % units`), a unit with fewer jobs given empty ones.
    let mut per_unit: Vec<Vec<(usize, Job)>> = vec![Vec::new(); units.min(pages)];
    let name = match dense {
        None => "grouped matmul",
        Some(_) => "grouped matmul to dense rows",
    };
    let mut desc = crate::graph::OpDesc::new(name, [a, b, pid], [&c]);
    for p in 0..pages {
        let mut ra = a.tensor_ref();
        ra.first += (p * a.grid()[1]) as u32;
        // Dense rows: the scatters name the result's first tile and are then made writes of the
        // page's rows (`dense_row_writes`).
        let mut rc = c.tensor_ref();
        if dense.is_none() {
            rc.first += (p * nt) as u32;
        }
        // The page's jobs as one unit's (the plan's one unit: its later blocks hold `A`), then
        // routed to its block.
        let mut page = Vec::new();
        let built = plan
            .push_jobs(&mut page, [ra, b.tensor_ref(), rc], [false, false])
            .and_then(|tile| {
                if let Some(how) = dense {
                    dense_row_writes(&mut page, rc, p, &c, how)?;
                }
                let skip = skip.filter(|&s| p + 1 < pages || s == bound);
                let of = [p, block, bound];
                let page = route_gathers(page, pid, of, mode, idx_slot, skip, by_column)?;
                per_unit[page_unit(p, pages, units)].extend(page.into_iter().map(|job| (p, job)));
                Ok(tile)
            });
        match built {
            Ok(tile) => desc = desc.with_tile(tile),
            Err(e) => {
                alloc.free(&c.placement);
                return Err(e);
            }
        }
    }
    let rounds = per_unit.iter().map(Vec::len).max().unwrap_or(0);
    let mut jobs: Vec<Job> = vec![Vec::new(); rounds * units];
    let mut page_of: Vec<usize> = vec![usize::MAX; rounds * units];
    for (u, js) in per_unit.into_iter().enumerate() {
        for (r, (p, job)) in js.into_iter().enumerate() {
            jobs[r * units + u] = job;
            page_of[r * units + u] = p;
        }
    }
    // As in [`matmul_routed_joined`]: a job holding its `A` resident while the job before on its
    // unit, another page's, may still compute from that slot waits for it.
    for g in (units..jobs.len()).rev() {
        if page_of[g] != page_of[g - units] && holds_a(&jobs[g]) {
            jobs[g].insert(
                0,
                Step::List {
                    what: "grouped pages' break",
                    entries: Vec::new(),
                },
            );
        }
    }
    Ok(Work { out: c, jobs, desc })
}

/// The unit that runs page `p` of a grouped product's `pages` ([`matmul_grouped`]): the pages in
/// turn, but the last to the unit least likely to hold a page that is read. A route table's used
/// pages come first and the last page is always read (it is never skipped), so that is, of the
/// units with the fewest pages, the one whose latest page is furthest on: the first idle unit, or
/// the last unit once every unit has one. No unit gets more pages than in turn, and no more of
/// them used, however many are (`the_last_page_goes_where_no_used_one_is`).
pub(crate) fn page_unit(p: usize, pages: usize, units: usize) -> usize {
    match p + 1 == pages {
        true => p.min(units - 1),
        false => p % units,
    }
}

/// How a grouped product written as dense rows ([`matmul_grouped`]'s `dense`) gets each run's
/// rows into their slots. Both write the same bytes to the same places.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum RowsWrite {
    /// The kernel packs its tiles as ever ([`matmul::PackLayout::Tiles`]); the writer writes
    /// each tile's 32 rows as their two 64-byte face rows: 64 writes a tile. What ttsim runs (it
    /// refuses the untilize), and on the card the untilize's cross-check; 64-byte writes are
    /// slow there (`docs/learnings/performance-log.md`).
    FaceRows,
    /// The kernel packs a run's tile row as 32 row-major rows, the packer's untilize
    /// ([`matmul::PackLayout::Rows`]), and the writer writes each row's piece of a slot in one
    /// write: 32 writes a run of up to 32 tile columns. Silicon only (`step369_pack_rows`).
    Untilize,
}

/// `jobs`' scatters of `rc` (one tile row of a page's result, from slots `stride` apart) made the
/// writes of page `page`'s rows into `dense` ([`crate::index::dense_rows_jobs`]' layout: tile row
/// `r` of the result is slot row `32 page + r`, its tile column `j` at slot `j / 32`, datums
/// `32 (j % 32)..`), as `how` says, from the same slots on the same writer. Refused by name where
/// a record names `rc` in any other way, or a scatter is not one tile row.
pub(crate) fn dense_row_writes(
    jobs: &mut [Job],
    rc: record::TensorRef,
    page: usize,
    dense: &DramTensor,
    how: RowsWrite,
) -> Result<()> {
    use tt_isa::dm::op;
    let enc = rc.encode();
    let names_rc =
        |e: &[[u32; 8]], i: usize| e.get(i + 1) == Some(&enc[0]) && e.get(i + 2) == Some(&enc[1]);
    let ports = tt_isa::dram::PORTS as u32;
    // A tile row's 32 FP32 datums.
    let row = 32 * 4u64;
    for job in jobs.iter_mut() {
        for step in job.iter_mut() {
            let Step::List { entries, .. } = step else {
                continue;
            };
            let mut out = Vec::with_capacity(entries.len());
            let mut i = 0;
            while i < entries.len() {
                let h = entries[i];
                let n = record::len(h[0]).max(1);
                if !(record::is_record(h[0]) && names_rc(entries, i)) {
                    out.extend_from_slice(&entries[i..(i + n).min(entries.len())]);
                    i += n;
                    continue;
                }
                let [_, at, stride, i0, rows, j0, cols, _] = h.map(u64::from);
                if h[0] != record::SCATTER || i0 != 0 || rows != 1 {
                    return Err(TensorError::Shape(format!(
                        "a grouped matmul written as dense rows: its record {:#x} names its \
                         result other than as one tile row's scatter",
                        h[0]
                    )));
                }
                let mut port = 0u32;
                // Row `r`'s datums from `32 j + skip` on, `len` bytes from L1 `from`.
                let mut write = |r: u64, j: u64, skip: u64, from: u64, len: u64| {
                    let to = dense.tile(32 * page + r as usize, (j / 32) as usize);
                    out.push([
                        op::WRITE,
                        to.channel().index() as u32,
                        port,
                        (to.offset() + TILE_DATA + (j % 32) * row + 4 * skip) as u32,
                        from as u32,
                        len as u32,
                        0,
                        0,
                    ]);
                    port = (port + 1) % ports;
                };
                match how {
                    // Tile row `r` is face row `r % 16` of faces `2 (r / 16)` and `+ 1`.
                    RowsWrite::FaceRows => {
                        for k in 0..cols {
                            for r in 0..32 {
                                for half in 0..2 {
                                    let face = 2 * (r / 16) + half;
                                    let from = at + k * stride + (face * 256 + r % 16 * 16) * 4;
                                    write(r, j0 + k, 16 * half, from, row / 2);
                                }
                            }
                        }
                    }
                    // Row `r` of the run's block at `at + r 128 cols`, each piece within one slot.
                    RowsWrite::Untilize => {
                        if stride != TILE_SLOT {
                            return Err(TensorError::Shape(format!(
                                "a grouped matmul written as dense rows: its outputs {stride} \
                                 bytes apart, not a slot"
                            )));
                        }
                        let pitch = cols * row;
                        for r in 0..32 {
                            let mut j = j0;
                            while j < j0 + cols {
                                let end = (j0 + cols).min((j / 32 + 1) * 32);
                                write(r, j, 0, at + r * pitch + (j - j0) * row, (end - j) * row);
                                j = end;
                            }
                        }
                    }
                }
                i += 3;
            }
            *entries = out;
        }
    }
    Ok(())
}

/// What a grouped product's jobs ([`matmul_grouped`]) read and write, unit by unit, with the
/// pages' ids `pid` as the card would find them: each [`record::GATHER_INDEXED`] resolved by its
/// index (a skipped page's to nothing), each list counted as the movers expand it
/// ([`crate::profile_mode::OpBytes`]). The host's count: a capture's own count reads every index as 0.
pub(crate) fn grouped_bytes(
    jobs: &[Job],
    units: usize,
    pid: &[u32],
    idx_slot: u64,
) -> Vec<crate::profile_mode::OpBytes> {
    let units = units.max(1);
    let mut per_unit = vec![crate::profile_mode::OpBytes::default(); units];
    // The tile row of the ids each unit's index slot holds.
    let mut held = vec![0usize; units];
    for (j, job) in jobs.iter().enumerate() {
        let u = j % units;
        for step in job {
            let Step::List { entries, .. } = step else {
                continue;
            };
            let mut i = 0;
            while i < entries.len() {
                let n = record::len(entries[i][0]).max(1);
                let rec = &entries[i..(i + n).min(entries.len())];
                i += n;
                match rec[0][0] {
                    record::READ_RUN if u64::from(rec[0][3]) == idx_slot => {
                        held[u] = rec[0][1] as usize;
                        per_unit[u].count(rec);
                    }
                    record::GATHER_INDEXED => {
                        let row0 = held[u] * 32;
                        let mut index = |at: u32| {
                            let w = (u64::from(at) - idx_slot - TILE_DATA) / 4;
                            let (face, r) = (w / 256, (w % 256) / 16);
                            pid.get(row0 + (face / 2 * 16 + r) as usize)
                                .copied()
                                .unwrap_or(u32::MAX)
                        };
                        if let Ok(g) = record::indexed_gather(rec, &mut index) {
                            per_unit[u].count(&g);
                        }
                    }
                    _ => per_unit[u].count(rec),
                }
            }
        }
    }
    per_unit
}

static PARTS_ALIASED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A negative control for a joined routed op ([`matmul_routed_joined`]): every product after the
/// first writes the first one's result, and says so, so its parts write one tensor from different
/// units with no barrier between them. Refused at submission (`graph::OpDesc::part_conflict`), or,
/// with that check off (`graph::probe_parts_undeclared`), at the capture's end
/// (`barriers::check_parts`). **Results wrong.** Process-wide; never for real work.
#[doc(hidden)]
pub fn probe_joined_parts_aliased(on: bool) {
    PARTS_ALIASED.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether any of `job`'s gathers holds its `A` resident ([`record::GATHER_A_RESIDENT`]): read
/// into its slot once, before the blocks that use it.
pub(crate) fn holds_a(job: &Job) -> bool {
    job.iter().any(|step| match step {
        Step::List { entries, .. } => {
            let mut i = 0;
            let mut held = false;
            while i < entries.len() {
                let h = entries[i];
                held |= matches!(h[0], record::GATHER | record::GATHER_INDEXED)
                    && h[1] & record::GATHER_A_RESIDENT != 0;
                i += record::len(h[0]).max(1);
            }
            held
        }
        Step::Kernel { .. } | Step::Transfer { .. } => false,
    })
}

static ROWS_SWAPPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A negative control for [`matmul_routed_rows`]: each row's output written to the mirrored row's
/// place (row `i` of `t` to row `t - 1 - i`). **Results wrong.** Process-wide; never for real work.
#[doc(hidden)]
pub fn probe_routed_rows_swapped(on: bool) {
    ROWS_SWAPPED.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The checks every routed product makes of its operands, for row `row` of `ids`.
fn routed_checks(
    a: &DramTensor,
    b: &DramTensor,
    ids: &DramTensor,
    [row, k]: [usize; 2],
    block: usize,
    mode: Routed,
    route: SrcRoute,
) -> Result<()> {
    let edge = |packed: Option<TileFormat>| packed.map_or(Elem::F32, Elem::Packed);
    a.expect("a routed matmul", edge(route.packed_a()))?;
    b.expect("a routed matmul", edge(route.packed_b()))?;
    ids.expect("a routed matmul's indices", Elem::I32)?;
    let [br, bc] = b.grid();
    let refuse = |why: String| Err(TensorError::Shape(format!("a routed matmul: {why}")));
    if a.rows > ROUTED_ROWS_MAX
        || a.cols % 32 != 0
        || b.rows % 32 != 0
        || (b.cols % 32 != 0 && mode == Routed::Columns)
    {
        return refuse(format!(
            "[{}, {}] @ [{}, {}]: one tile row, whole tiles",
            a.rows, a.cols, b.rows, b.cols
        ));
    }
    if row >= ids.rows || k == 0 || k > ids.cols.min(32) || block == 0 {
        return refuse(format!(
            "indices {row}, 0..{k} of [{}, {}] in blocks of {block} tiles",
            ids.rows, ids.cols
        ));
    }
    let bound = match mode {
        Routed::Columns if b.rows == a.cols && bc % block == 0 => bc / block,
        Routed::Rows if a.cols == k * block * 32 && br % block == 0 => br / block,
        _ => {
            return refuse(format!(
                "{mode:?} of [{}, {}] @ [{}, {}], {k} blocks of {block} tiles",
                a.rows, a.cols, b.rows, b.cols
            ))
        }
    };
    if k > bound {
        return refuse(format!("{k} of {bound} blocks"));
    }
    Ok(())
}

/// A routed product's result columns: `k` blocks of `block` tiles (columns), or `b`'s (rows).
fn routed_n(b: &DramTensor, k: usize, block: usize, mode: Routed) -> usize {
    match mode {
        Routed::Columns => k * block * 32,
        Routed::Rows => b.cols,
    }
}

/// The jobs of one row's routed product ([`routed_checks`] passed), `a`'s row read from `packed`,
/// writing `c`'s first tile row (as its `[1, N]` result), its jobs the `first`-th on of their op
/// (`TileOp::jobs_described`).
#[allow(clippy::too_many_arguments)]
fn routed_row_jobs(
    a: &DramTensor,
    packed: &DramTensor,
    b: &DramTensor,
    ids: &DramTensor,
    [row, k]: [usize; 2],
    block: usize,
    mode: Routed,
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
    idx_slot: u64,
    out: matmul::Out,
    c: &DramTensor,
    first: usize,
) -> Result<(Vec<Job>, crate::graph::TileDesc)> {
    use crate::tile_op::matmul::{Schedule, Side};
    let edge = |packed: Option<TileFormat>| packed.map_or(Elem::F32, Elem::Packed);
    let [br, bc] = b.grid();
    let (kt, nt, bound) = match mode {
        Routed::Columns => (a.cols / 32, k * block, bc / block),
        Routed::Rows => (k * block, bc, br / block),
    };
    let [m, kk, n] = [1, kt * 32, nt * 32];
    let (staging, _, [_, kc, nc]) = chunk_plan([m, kk, n], route, fidelity, units, false, None)?;
    let schedule = match mode {
        // Each output column's `K` chain is the plain product's whatever the cut: column runs cut
        // at the blocks, `K` whole where it fits, or one column a job, `K` streamed.
        Routed::Columns if kc >= kt => {
            let runs = thin_runs([1, kt, nt], [kc, nc], staging, units).unwrap_or_else(|| {
                (0..nt)
                    .step_by(nc.max(1))
                    .map(|j| j..(j + nc).min(nt))
                    .collect()
            });
            let cut: Vec<std::ops::Range<usize>> = runs
                .into_iter()
                .flat_map(|r| {
                    let mut pieces = Vec::new();
                    let mut j = r.start;
                    while j < r.end {
                        let end = r.end.min((j / block + 1) * block);
                        pieces.push(j..end);
                        j = end;
                    }
                    pieces
                })
                .collect();
            let width = cut.iter().map(|r| r.len()).max().unwrap_or(1);
            Schedule::Blocks {
                block: [1, width],
                cols: Some(cut),
                staging,
                resident_a: false,
                b_by_column: false,
                allow_mop: false,
            }
        }
        Routed::Columns => {
            let limit = packed_k_block(kt, None, route, fidelity)?;
            let (kq, _) = stream_chunks(kt, limit, route, fidelity)?;
            Schedule::Stream { kq, cols: None }
        }
        // `K` in chunks that divide a block, so each chunk's gather lies in one: the largest whose
        // layout and programs fit, an even number of them (a unit's columns alternate halves).
        Routed::Rows => {
            let kq = (1..=block)
                .rev()
                .filter(|d| block % d == 0 && (kt / d) % 2 == 0)
                .find(|&d| stream_chunk_fits(kt, d, route, fidelity).is_some())
                .ok_or_else(|| {
                    TensorError::Shape(format!(
                        "a routed matmul: no chunk of a {block}-tile block streams {kt} K tiles"
                    ))
                })?;
            Schedule::Stream { kq, cols: None }
        }
    };
    let mut op = crate::tile_op::matmul(
        Side {
            at: a.tensor_ref(),
            transposed: false,
            elem: edge(route.packed_a()),
            live_rows: false,
        },
        Side {
            at: b.tensor_ref(),
            transposed: false,
            elem: edge(route.packed_b()),
            live_rows: false,
        },
        [m, kk, n],
        route,
        fidelity,
        false,
        Some(packed.tensor_ref()),
        schedule,
        out,
        crate::matmul::PackLayout::Tiles,
    )?;
    op.results[0].layout = crate::tile_op::Layout::Tiles(c.tensor_ref());
    let (jobs, tile) = op.jobs_described(units, Overlap::Off, first)?;
    let jobs = route_gathers(jobs, ids, [row, block, bound], mode, idx_slot, None, false)?;
    Ok((jobs, tile))
}

/// The tiles one packed row of `kt` tiles takes ([`packed_row_tensor`]).
fn packed_rows_slots(kt: usize) -> usize {
    kt.div_ceil(32)
}

/// Row `i`'s packed row in `packed`, a [`pack_rows`] result of `kt`-tile rows: a view of its tiles.
fn packed_row_of(packed: &DramTensor, i: usize, kt: usize) -> DramTensor {
    let s = packed_rows_slots(kt);
    DramTensor {
        rows: kt,
        cols: 32,
        elem: packed.elem,
        placement: packed.placement.borrowed_tiles(i * s, s),
        pad: std::cell::Cell::new(Pad::Undefined),
    }
}

/// A one-row product's jobs, built to write `c`'s first tile row whole (each [`record::SCATTER`]
/// of `c` one tile row from slots `stride` apart, the product's row in row 0 of each), made to
/// write only row `r` of `c` (`r < 32`): each scatter becomes, a tile column, two writes of row 0's
/// face-rows (faces 0 and 1) to row `r`'s (faces `2 (r / 16)` and `2 (r / 16) + 1`, row `r % 16`),
/// from the same slots on the same writer, so the other rows' outputs in the same tiles are left
/// as they are. Refused by name where a record names `c` in any other way (a partial's reload), or
/// a scatter is not one tile row.
fn scatter_one_row_to_row(jobs: &mut [Job], c: &DramTensor, r: usize) -> Result<()> {
    use tt_isa::dm::op;
    let enc = c.tensor_ref().encode();
    let nt = c.grid()[1];
    let row_bytes = packed_row_bytes(c.format());
    let face = 16 * row_bytes;
    let (r, ports) = (r as u64, tt_isa::dram::PORTS as u64);
    let names_c =
        |e: &[[u32; 8]], i: usize| e.get(i + 1) == Some(&enc[0]) && e.get(i + 2) == Some(&enc[1]);
    for job in jobs.iter_mut() {
        for step in job.iter_mut() {
            let Step::List { entries, .. } = step else {
                continue;
            };
            let mut out = Vec::with_capacity(entries.len());
            let mut i = 0;
            while i < entries.len() {
                let h = entries[i];
                let n = record::len(h[0]).max(1);
                if !(record::is_record(h[0]) && names_c(entries, i)) {
                    out.extend_from_slice(&entries[i..(i + n).min(entries.len())]);
                    i += n;
                    continue;
                }
                let [_, at, stride, i0, rows, j0, cols, _] = h.map(u64::from);
                if h[0] != record::SCATTER || i0 != 0 || rows != 1 || (j0 + cols) as usize > nt {
                    return Err(TensorError::Shape(format!(
                        "a routed matmul of rows: its record {:#x} names its result other than \
                         as one tile row's scatter",
                        h[0]
                    )));
                }
                for j in 0..cols {
                    let dst = c.tile(0, (j0 + j) as usize);
                    for half in 0..2 {
                        let f = 2 * (r / 16) + half;
                        out.push([
                            op::WRITE,
                            dst.channel().index() as u32,
                            ((j0 + j + half) % ports) as u32,
                            (dst.offset() + TILE_DATA + f * face + (r % 16) * row_bytes) as u32,
                            (at + j * stride + half * face) as u32,
                            row_bytes as u32,
                            0,
                            0,
                        ]);
                    }
                }
                i += 3;
            }
            *entries = out;
        }
    }
    Ok(())
}

/// Each of `jobs`' `GATHER`s as a [`record::GATHER_INDEXED`] of the block it reads (`B`'s first
/// `k` blocks stand for the chosen ones), each job reading the index's tile into `idx_slot` before
/// its first, or with `ids_once` the first job alone (the jobs run on one unit, in order, and the
/// slot is outside the arena): see [`matmul_routed`]. With `skip`, an index at or past it reads
/// nothing ([`matmul_grouped`]).
pub(crate) fn route_gathers(
    mut jobs: Vec<Job>,
    ids: &DramTensor,
    [row, block, bound]: [usize; 3],
    mode: Routed,
    idx_slot: u64,
    skip: Option<usize>,
    ids_once: bool,
) -> Result<Vec<Job>> {
    let ct = ids.grid()[1];
    let refs = ids.tensor_ref().encode();
    let read = [
        [
            record::READ_RUN,
            ((row / 32) * ct) as u32,
            1,
            idx_slot as u32,
            0,
            ct as u32,
            0,
            0,
        ],
        refs[0],
        refs[1],
    ];
    // Row `q` of the slot's tile, read as row 0 of an `idx_at` moved by its place in the face
    // layout (as `SELECT_ROWS` reads a row of indices).
    let q = row % 32;
    let idx_at = idx_slot as u32 + ((q / 16 * 512 + q % 16 * 16) * 4) as u32;
    let block = block as u32;
    let wrong = |why: &str| TensorError::Shape(format!("a routed matmul's gather {why}"));
    let mut first = true;
    for job in &mut jobs {
        first |= !ids_once;
        for step in job.iter_mut() {
            let entries = match step {
                Step::List { entries, .. } => entries,
                Step::Transfer { .. } | Step::Kernel { .. } => continue,
            };
            let mut out = Vec::with_capacity(entries.len() + 4);
            let mut i = 0;
            while i < entries.len() {
                let n = record::len(entries[i][0]).max(1);
                let mut rec = entries[i..(i + n).min(entries.len())].to_vec();
                i += n;
                if rec[0][0] != record::GATHER {
                    out.extend(rec);
                    continue;
                }
                if probing_skip_block_gathers() {
                    out.push([tt_isa::dm::op::WAIT, 0, 0, 0, 0, 0, 0, 0]);
                    continue;
                }
                let flags = rec[0][1];
                if flags & (2 | record::GATHER_B_RESIDENT | record::GATHER_PREFETCH) != 0 {
                    return Err(wrong("reads a transposed, resident or prefetched B"));
                }
                let r = match mode {
                    Routed::Columns => {
                        let (j0, cols) = (rec[0][6], rec[0][7]);
                        if j0 % block + cols > block {
                            return Err(wrong("crosses a block's columns"));
                        }
                        rec[0][6] = j0 % block;
                        j0 / block
                    }
                    Routed::Rows => {
                        let (at, ct) = (rec[3][2], rec[3][3]);
                        let tile_row = at / ct;
                        if tile_row % block + record::gather_kt(flags) > block {
                            return Err(wrong("crosses a block's rows"));
                        }
                        rec[3][2] = (tile_row % block) * ct + at % ct;
                        tile_row / block
                    }
                };
                if first {
                    out.extend_from_slice(&read);
                    first = false;
                }
                rec[0][0] = record::GATHER_INDEXED;
                rec.push([
                    idx_at,
                    r,
                    block,
                    bound as u32,
                    match mode {
                        Routed::Columns => record::GATHER_INDEXED_COLUMNS,
                        Routed::Rows => record::GATHER_INDEXED_ROWS,
                    },
                    skip.map_or(0, |s| s as u32),
                    0,
                    0,
                ]);
                out.extend(rec);
            }
            *entries = out;
        }
    }
    Ok(jobs)
}

/// Size both first and continuation programs against the resident-cache limit.
pub(crate) fn k_block_size(mut kc: usize, route: SrcRoute, fidelity: Fidelity) -> Result<usize> {
    loop {
        if let Ok((layout, reload)) = crate::l1::unnoted(|| matmul::k_block_layout(kc)) {
            let fits = [None, Some(reload)].into_iter().all(|r| {
                matmul::k_block_kernel(
                    &layout,
                    r,
                    route,
                    fidelity,
                    false,
                    matmul::LiveRows::All,
                    matmul::Out::Fp32,
                )
                .iter()
                .all(|p| {
                    p.len() <= tt_isa::mailbox::PROGRAM_MAX as usize
                        && p.len() * 4 <= tt_isa::l1::PROGRAM_CACHE.len() as usize / 2
                })
            });
            if fits {
                return Ok(kc);
            }
        }
        if kc == 1 {
            return Err(TensorError::Shape("no resident K-block matmul fits".into()));
        }
        kc = kc.div_ceil(2);
    }
}

/// What [`block_stream_plan`]'s model takes a unit to spend on a K-tile pair, on an output tile's
/// reload and pack a chunk, and on a chunk's batch (its launch, credits and retire), in us; and
/// GDDR's read rates, a card's and one unit's, in bytes a us. From card 0's sweeps
/// (`docs/guide/matmul.md`; a `kq` sweep of a `4 x 6` block of `down`,
/// `1792857249`-`1792857286`, ~3-5 us a chunk of 24 outputs; blocks of 24-64 outputs, 0.4-0.6 us a
/// pair at HiFi4). The card's rate is what a product reading under its compute reached: shapes
/// that asked ~400 GB/s ran slower than their compute, none of the fast ones read more than ~315.
/// The pair re-fitted for the tiles order (`matmul::PairOrder::Tiles`, P4, card 1): its kernel alone,
/// gathers left out, runs a pair in ~0.14-0.23 us at HiFi4 (`silicon_probe_pair_cost::without_gathers`,
/// `1793037314`); at 0.4 the model kept blocks that read more than they need (`down` at 1,024 rows:
/// `[4, 4, 6]` 18.5 TFLOPS with a BF16 `B`, the re-fitted model's `[6, 4, 6]` 22.2, `1793039350`-`1793039358`).
const BLOCK_PAIR_US: f64 = 0.2;
const BLOCK_OUTPUT_US: f64 = 0.15;
const BLOCK_BATCH_US: f64 = 2.0;
const CARD_READ_BYTES_PER_US: f64 = 320_000.0;
const UNIT_READ_BYTES_PER_US: f64 = 7_000.0;
const TILE_BYTES: f64 = 4096.0;

/// The longest side of a block [`block_stream_plan`] considers: the kernel's programs are
/// unrolled an output tile (P1b loops them).
pub const BLOCK_SIDE_MAX: usize = 16;

/// The programs [`block_stream_plan`] builds to check a candidate's fit, at most, before it gives
/// up on a product.
const BLOCK_FIT_TRIES: usize = 8;

/// A K-streamed blocked product's shape ([`BlockStream`]): `[mb, kq, nb]`, its chunks a job, and
/// what [`block_stream_plan`]'s model makes of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockStreamShape {
    pub tiles: [usize; 3],
    pub chunks: usize,
    /// Modelled time, us.
    pub us: f64,
    /// GDDR bytes read.
    pub bytes: f64,
}

/// How a captured op's product was cut into work, by what it was chosen, and what the model gave it
/// and its nearest rivals: so that a profile can set the modelled time beside the measured one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProductPlan {
    /// `[M, K, N]` in tiles, of each of `items` products, on `units` units each.
    pub tiles: [usize; 3],
    pub items: usize,
    pub units: usize,
    /// `block stream` (blocks with `K` streamed in chunks, partial results kept in L1), `K blocks`
    /// (one output tile a job, partial results through GDDR) or `whole K`.
    pub form: &'static str,
    /// `[M, K, N]` tiles a piece of work takes; the pieces a job is, one after another; the jobs.
    pub block: [usize; 3],
    pub chunks: usize,
    pub jobs: usize,
    pub by: BlockSource,
    /// Its modelled time in nanoseconds; `None` where no model was asked.
    pub model_ns: Option<u64>,
    /// Of the block streams the model was given: how many it puts at the same time as the one that
    /// runs (itself included), the one among them of the fewest chunks, and the best after it.
    pub tied: usize,
    pub fewest: Option<Rival>,
    pub next: Option<Rival>,
}

/// Who chose a product's block ([`ProductPlan`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum BlockSource {
    /// The planner's model, as the mode asks ([`BlockStream::Auto`]).
    Planner,
    /// The planner's model under [`BlockStream::Measured`]: nothing was timed for this product (a
    /// capture that applies a plan, measurement off or failed, a batched product), or what was
    /// does not fit here.
    Unmeasured,
    /// Timed on the card by this process.
    Measured,
    /// Timed by an earlier process, read from the choices' file ([`use_block_cache`]).
    File,
    /// Asked for by the caller or `TT_MATMUL_BLOCK`.
    Forced,
}

impl std::fmt::Display for BlockSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.pad(match self {
            BlockSource::Planner => "planner",
            BlockSource::Unmeasured => "planner, not measured",
            BlockSource::Measured => "measured",
            BlockSource::File => "file",
            BlockSource::Forced => "forced",
        })
    }
}

/// The questions whose choice was read from the file, in their `Debug` form as it keeps them.
fn from_file() -> std::sync::MutexGuard<'static, std::collections::HashSet<String>> {
    static FROM_FILE: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<String>>> =
        std::sync::OnceLock::new();
    FROM_FILE.get_or_init(Default::default).lock().unwrap()
}

/// Who chose what [`measured_choice`] answers for `q`. A choice kept without times is the
/// planner's: nothing was timed.
fn block_source(q: &BlockQuestion) -> BlockSource {
    let timed = measurements().get(q).is_some_and(|m| m.1.is_some());
    match timed {
        false => BlockSource::Unmeasured,
        true if from_file().contains(&format!("{q:?}")) => BlockSource::File,
        true => BlockSource::Measured,
    }
}

/// [`block_source`] of a one-tile-row product's question.
fn thin_source(q: &ThinQuestion) -> BlockSource {
    if from_file().contains(&format!("{q:?}")) {
        return BlockSource::File;
    }
    match thin_measured_trials(q) {
        Some(t) if !t.is_empty() => BlockSource::Measured,
        _ => BlockSource::Unmeasured,
    }
}

/// A block that could have run ([`ProductPlan`]): its tiles, its chunks a job, its modelled time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rival {
    pub block: [usize; 3],
    pub chunks: usize,
    pub model_ns: u64,
}

impl ProductPlan {
    /// Times its units go round: more products than units take turns.
    pub fn rounds(&self, units: usize) -> usize {
        (self.items * self.units).div_ceil(units.max(1)).max(1)
    }

    /// The jobs a unit runs, at most.
    pub fn jobs_a_unit(&self, units: usize) -> usize {
        self.jobs.div_ceil(self.units.max(1)) * self.rounds(units)
    }
}

/// Whether products built are to say how they were planned ([`ProductPlan`]): while a capture counts
/// its ops, in the profile mode or for a plan.
static COUNT_PRODUCTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn count_products(on: bool) {
    COUNT_PRODUCTS.store(on, std::sync::atomic::Ordering::Relaxed);
}

fn ns(us: f64) -> u64 {
    (us * 1e3).round() as u64
}

/// The form and block of a product of `tiles` that runs `[mc, kc, nc]` without streaming `K`
/// ([`blocked_paths_model`]'s two).
fn other_form(tiles: [usize; 3], block: [usize; 3]) -> (&'static str, [usize; 3]) {
    match block[1] < tiles[1] {
        true => ("K blocks", [1, block[1], 1]),
        false => ("whole K", block),
    }
}

/// The [`ProductPlan`] of a product about to be built; none where nothing counts. `model_us`: the
/// modelled time of what runs, where the model was asked.
fn planned_product(
    tiles: [usize; 3],
    [items, units]: [usize; 2],
    (form, block): (&'static str, [usize; 3]),
    by: BlockSource,
    model_us: Option<f64>,
    route: SrcRoute,
) -> Vec<ProductPlan> {
    if !COUNT_PRODUCTS.load(std::sync::atomic::Ordering::Relaxed) {
        return Vec::new();
    }
    let rivals = match model_us {
        Some(_) if tiles[0] > 1 && tiles[1] > 1 => {
            crate::l1::unnoted(|| model_shapes(tiles, units, route))
        }
        _ => Vec::new(),
    };
    let rival = |s: &BlockStreamShape| Rival {
        block: s.tiles,
        chunks: s.chunks,
        model_ns: ns(s.us),
    };
    let streams = form == "block stream";
    let same = |s: &&BlockStreamShape| streams && Some(ns(s.us)) == model_us.map(ns);
    vec![ProductPlan {
        tiles,
        items,
        units,
        form,
        block,
        chunks: tiles[1].div_ceil(block[1].max(1)),
        jobs: tiles[0].div_ceil(block[0].max(1)) * tiles[2].div_ceil(block[2].max(1)),
        by,
        model_ns: model_us.map(ns),
        tied: rivals.iter().filter(same).count(),
        fewest: rivals
            .iter()
            .filter(same)
            .min_by_key(|s| s.chunks)
            .map(rival),
        next: rivals
            .iter()
            .find(|s| !streams || s.tiles != block)
            .map(rival),
    }]
}

/// [`BlockStreamShape`] of `[mt, kt, nt]` tiles in `[mb, kq, nb]` blocks over `units` units: `None`
/// where the chunks a job are odd (a unit's chunks must alternate halves from job to job) or the
/// block is wider than the product.
pub fn block_stream_model(
    [mt, kt, nt]: [usize; 3],
    [mb, kq, nb]: [usize; 3],
    units: usize,
) -> Option<BlockStreamShape> {
    if mb == 0 || kq == 0 || nb == 0 || mb > mt || nb > nt || kq > kt {
        return None;
    }
    let chunks = kt.div_ceil(kq);
    if chunks % 2 != 0 {
        return None;
    }
    let (row_blocks, col_blocks) = (mt.div_ceil(mb), nt.div_ceil(nb));
    let jobs = row_blocks * col_blocks;
    let rounds = jobs.div_ceil(units.max(1)) as f64;
    // Every block reads its rows' `A` and its columns' `B` once, over the whole of `K`.
    let bytes = (col_blocks * mt + row_blocks * nt) as f64 * kt as f64 * TILE_BYTES;
    let compute = chunks as f64 * BLOCK_BATCH_US
        + (mb * nb) as f64 * (kt as f64 * BLOCK_PAIR_US + chunks as f64 * BLOCK_OUTPUT_US);
    let read = (mb + nb) as f64 * kt as f64 * TILE_BYTES / UNIT_READ_BYTES_PER_US;
    // A chunk's reads run under the chunk before's compute.
    let us = (bytes / CARD_READ_BYTES_PER_US).max(rounds * compute.max(read));
    Some(BlockStreamShape {
        tiles: [mb, kq, nb],
        chunks,
        us,
        bytes,
    })
}

/// The same model of the product's other paths: `[mc, kc, nc]` as `matmul_dram_prefetching`
/// runs it (after [`blocks`]), `K` whole (its reads and compute one after another under
/// [`Staging::Slots`]) or in K blocks of one output tile, the partial through GDDR.
pub fn blocked_paths_model(
    [mt, kt, nt]: [usize; 3],
    [mc, kc, nc]: [usize; 3],
    units: usize,
) -> f64 {
    let units = units.max(1);
    if kc >= kt {
        let (row_blocks, col_blocks) = (mt.div_ceil(mc), nt.div_ceil(nc));
        let rounds = (row_blocks * col_blocks).div_ceil(units) as f64;
        let bytes = (col_blocks * mt + row_blocks * nt) as f64 * kt as f64 * TILE_BYTES;
        let job = BLOCK_BATCH_US
            + (mc * nc) as f64 * (kt as f64 * BLOCK_PAIR_US + BLOCK_OUTPUT_US)
            + (mc + nc) as f64 * kt as f64 * TILE_BYTES / UNIT_READ_BYTES_PER_US;
        (bytes / CARD_READ_BYTES_PER_US).max(rounds * job)
    } else {
        let blocks = kt.div_ceil(kc) as f64;
        let rounds = (mt * nt).div_ceil(units) as f64;
        let tiles = 2.0 * kt as f64 + 2.0 * (blocks - 1.0);
        let bytes = (mt * nt) as f64 * tiles * TILE_BYTES;
        let job = blocks * (BLOCK_BATCH_US + BLOCK_OUTPUT_US)
            + kt as f64 * BLOCK_PAIR_US
            + tiles * TILE_BYTES / UNIT_READ_BYTES_PER_US;
        (bytes / CARD_READ_BYTES_PER_US).max(rounds * job)
    }
}

/// A GDDR product's chunk plan before a packed `A`'s `K` blocks, as
/// [`matmul_dram_prefetching`] makes it: its staging, the arena's floor for it
/// ([`matmul::plan_floor`]) and its `[mc, kc, nc]` tiles.
fn chunk_plan(
    [m, k, n]: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
    pipeline: bool,
    max_k_tiles: Option<std::num::NonZeroUsize>,
) -> Result<(Staging, u64, [usize; 3])> {
    let kt = k.div_ceil(32);
    // Pipelined (checklist 9.15): each block in half the arena, consecutive
    // blocks of a unit alternating halves, so the session can move the next
    // block in and the last one out while one computes -- if `K` still fits
    // whole in half the arena.
    let staging = if pipeline && pipelining_pays([m, k, n], route, fidelity, units) {
        Staging::SlotsHalf
    } else {
        Staging::Slots
    };
    let (shape, floor) = matmul::plan_floor([m, k, n], route, fidelity, staging);
    let shape = shape
        .ok_or_else(|| TensorError::Shape(format!("[{m}, {k}] @ [{k}, {n}] fits no chunk")))?;
    let [mc, kc, nc] = shape.tiles;
    let kc = max_k_tiles.map_or(kc, |limit| kc.min(limit.get()));
    let kc = if kc < kt {
        k_block_size(kc, route, fidelity)?
    } else {
        kc
    };
    Ok((staging, floor, [mc, kc, nc]))
}

/// What a blocked product's block depends on ([`block_stream_plan`]): its tiles, which operands
/// are read transposed, units, route (its operands' formats) and fidelity, and the other paths'
/// modelled time.
/// [`BlockStream::Measured`] times each question once a process. Not the arena: a residency
/// plan pass plans in the whole arena and its planned capture below its region, which is placed
/// above what every op of the pass needed, so a block chosen in the pass is the capture's too;
/// one that does not fit where it is asked runs `Auto`'s ([`measured_fits`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlockQuestion {
    pub tiles: [usize; 3],
    /// `A` and `B` read transposed: a gradient's product of the same tiles is another question.
    pub transposed: [bool; 2],
    pub units: usize,
    pub route: SrcRoute,
    pub fidelity: Fidelity,
    other_bits: u64,
}

impl BlockQuestion {
    /// The other paths' modelled time, us ([`blocked_paths_model`]).
    pub fn other_us(&self) -> f64 {
        f64::from_bits(self.other_bits)
    }
}

/// What [`BlockStream::Measured`] runs a question's product as: the block, and how its units
/// share their reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlockChoice {
    pub block: [usize; 3],
    pub reuse: Reuse,
}

/// A question's choice, and the times it was chosen by: `Auto`'s block (unpulled) and the
/// choice's, us. No times where it was not timed (a measurement that failed keeps `Auto`'s).
type Measurements =
    std::collections::HashMap<BlockQuestion, (Option<BlockChoice>, Option<[f64; 2]>)>;

fn measurements() -> std::sync::MutexGuard<'static, Measurements> {
    static MEASURED: std::sync::OnceLock<std::sync::Mutex<Measurements>> =
        std::sync::OnceLock::new();
    MEASURED.get_or_init(Default::default).lock().unwrap()
}

/// What was measured for `q` in this process: `Some(None)` where nothing blocks it (the other
/// paths run), `None` where it was not measured yet.
pub fn measured_choice(q: &BlockQuestion) -> Option<Option<BlockChoice>> {
    if let Some(m) = measurements().get(q) {
        return Some(m.0);
    }
    // Measured by an earlier process ([`use_block_cache`]): kept for this one. A choice that does
    // not fit where it is asked runs `Auto`'s, as a measured one does ([`measured_fits`]).
    let m = disk_choices()
        .as_ref()?
        .blocks
        .get(&format!("{q:?}"))
        .copied()?;
    from_file().insert(format!("{q:?}"));
    measurements().insert(*q, m);
    Some(m.0)
}

/// Keep `choice` as `q`'s for the rest of the process, with `times`, `[Auto's, the choice's]`
/// in us, if it was timed.
pub(crate) fn note_measured(
    q: BlockQuestion,
    choice: Option<BlockChoice>,
    times: Option<[f64; 2]>,
) {
    // Kept for later processes where it was decided: timed, or nothing to block. A measurement
    // that failed (a choice, no times) is this process's.
    if choice.is_none() || times.is_some() {
        persist(
            format!(
                "B\t{q:?}\t{}\t{}",
                encode_choice(choice),
                encode_times(times)
            ),
            |d| {
                d.blocks.insert(format!("{q:?}"), (choice, times));
            },
        );
    }
    measurements().insert(q, (choice, times));
}

/// Keep what a measurement of `q` came to: its choice and times, or, where it failed, `first`
/// (`Auto`'s block) without times.
pub(crate) fn note_measurement<E: std::fmt::Display>(
    q: BlockQuestion,
    first: BlockChoice,
    timed: std::result::Result<(BlockChoice, [f64; 2]), E>,
) {
    let (choice, times) = match timed {
        Ok((c, t)) => (c, Some(t)),
        Err(e) => {
            // Not silent: the product then runs `Auto`'s block for the rest of the process.
            eprintln!(
                "TT_MATMUL_BLOCK=measured: {:?} on {} units not measured ({e}); it runs Auto's \
                 block {:?}",
                q.tiles, q.units, first.block
            );
            (first, None)
        }
    };
    note_measured(q, Some(choice), times);
}

/// A question a measurement would have answered ([`BlockQuestion`] or [`ThinQuestion`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Question {
    Block(BlockQuestion),
    Thin(ThinQuestion),
}

/// The questions being measured now, each by one thread.
static ASKED: std::sync::Mutex<Vec<Question>> = std::sync::Mutex::new(Vec::new());
static ANSWERED: std::sync::Condvar = std::sync::Condvar::new();

/// A question this thread alone measures until it is dropped ([`ask`]).
pub(crate) struct Asking(Question);

/// Wait until no other thread is measuring `q`, then measure it alone: two cards built at once ask
/// the same questions, and one answer is both's. The caller looks for that answer first. A thread
/// that asked `q` again before dropping this would wait for itself: a measurement runs its product
/// with the block and the reuse it times, which asks nothing about it.
pub(crate) fn ask(q: Question) -> Asking {
    let mut asked = ASKED.lock().unwrap_or_else(|p| p.into_inner());
    while asked.contains(&q) {
        asked = ANSWERED.wait(asked).unwrap_or_else(|p| p.into_inner());
    }
    asked.push(q);
    Asking(q)
}

impl Drop for Asking {
    fn drop(&mut self) {
        let mut asked = ASKED.lock().unwrap_or_else(|p| p.into_inner());
        asked.retain(|q| *q != self.0);
        ANSWERED.notify_all();
    }
}

fn unanswered() -> std::sync::MutexGuard<'static, Vec<Question>> {
    static UNANSWERED: std::sync::Mutex<Vec<Question>> = std::sync::Mutex::new(Vec::new());
    UNANSWERED.lock().unwrap_or_else(|p| p.into_inner())
}

/// Keep `q` as a question this process left unanswered (`Session::set_measurement` off).
pub(crate) fn note_unanswered(q: Question) {
    let mut u = unanswered();
    if !u.contains(&q) {
        u.push(q);
    }
}

/// Every question the block cache had no answer for while measurement was off
/// (`Session::set_measurement`), in the order met: each ran what a failed measurement runs.
pub fn unanswered_questions() -> Vec<Question> {
    unanswered().clone()
}

/// Every candidate a measurement timed, with its time in us (the first time where it was timed
/// again), and the candidates that did not capture: what a choice was made from.
pub type Trials = (Vec<(BlockChoice, f64)>, Vec<BlockChoice>);

fn trials() -> std::sync::MutexGuard<'static, std::collections::HashMap<BlockQuestion, Trials>> {
    static TRIALS: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<BlockQuestion, Trials>>,
    > = std::sync::OnceLock::new();
    TRIALS.get_or_init(Default::default).lock().unwrap()
}

/// Keep what `q`'s measurement timed ([`measured_trials`]).
pub(crate) fn note_trials(q: BlockQuestion, t: Trials) {
    trials().insert(q, t);
}

/// What `q`'s measurement timed in this process, if it was measured: which candidates a choice
/// saw is a matter of the times (a climb follows them), so a block chosen in one context and
/// not another is told apart here (reached and slower, or never reached).
pub fn measured_trials(q: &BlockQuestion) -> Option<Trials> {
    trials().get(q).cloned()
}

/// Every question measured in this process, its choice, and `[Auto's, the choice's]` times, us.
pub fn measured() -> Vec<(BlockQuestion, Option<BlockChoice>, Option<[f64; 2]>)> {
    measurements()
        .iter()
        .map(|(q, (c, t))| (*q, *c, *t))
        .collect()
}

/// Forget every measurement: a gate's, to measure again.
pub fn forget_measured() {
    measurements().clear();
    trials().clear();
    from_file().clear();
    // What earlier processes measured is forgotten too (the file stays): the gate measures again.
    if let Some(d) = disk_choices().as_mut() {
        d.blocks.clear();
        d.thin.clear();
    }
    crate::shortlist::forget();
}

/// The candidates an earlier build's search of `q` among `candidates` kept, with their times, us
/// ([`crate::shortlist`]).
pub(crate) fn shortlisted(
    q: &BlockQuestion,
    candidates: &[BlockChoice],
) -> Option<Vec<(BlockChoice, f64)>> {
    crate::shortlist::kept(&format!("B {q:?}"), among_blocks(candidates))?
        .iter()
        .map(|(c, us)| Some((decode_choice(c)??, *us)))
        .collect()
}

/// Keep the fastest of `timed`, a full search of `q` among `candidates` ([`shortlisted`]).
pub(crate) fn note_shortlist(
    q: &BlockQuestion,
    candidates: &[BlockChoice],
    timed: &[(BlockChoice, f64)],
) {
    let best = crate::shortlist::best(timed, |c| std::mem::discriminant(&c.reuse));
    crate::shortlist::keep(
        format!("B {q:?}"),
        among_blocks(candidates),
        best.iter()
            .map(|&(c, us)| (encode_choice(Some(c)), us))
            .collect(),
    );
}

fn among_blocks(candidates: &[BlockChoice]) -> u64 {
    crate::shortlist::among(candidates.iter().map(|&c| encode_choice(Some(c))))
}

/// [`shortlisted`], of a one-tile-row product.
pub(crate) fn thin_shortlisted(
    q: &ThinQuestion,
    candidates: &[Option<ThinChoice>],
) -> Option<ThinTrials> {
    crate::shortlist::kept(&format!("T {q:?}"), among_thin(candidates))?
        .iter()
        .map(|(c, us)| Some((decode_thin(c)?, *us)))
        .collect()
}

/// [`note_shortlist`], of a one-tile-row product.
pub(crate) fn note_thin_shortlist(
    q: &ThinQuestion,
    candidates: &[Option<ThinChoice>],
    timed: &ThinTrials,
) {
    let best = crate::shortlist::best(timed, |c| c.map(|c| std::mem::discriminant(&c)));
    crate::shortlist::keep(
        format!("T {q:?}"),
        among_thin(candidates),
        best.iter().map(|&(c, us)| (encode_thin(c), us)).collect(),
    );
}

fn among_thin(candidates: &[Option<ThinChoice>]) -> u64 {
    crate::shortlist::among(candidates.iter().map(|&c| encode_thin(c)))
}

/// The measured choices kept on disk across processes ([`use_block_cache`]), keyed by each
/// question's `Debug` form: a question whose fields change is another question.
struct DiskChoices {
    path: std::path::PathBuf,
    blocks: std::collections::HashMap<String, (Option<BlockChoice>, Option<[f64; 2]>)>,
    thin: std::collections::HashMap<String, Option<ThinChoice>>,
    /// Lines read from earlier processes, and appended by this one.
    read: usize,
    kept: usize,
}

/// The measured-choice file in use ([`use_block_cache`]): what a measurement printed beside it
/// was chosen by.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockCache {
    /// The file's fingerprint (`crate::cache::build`, with the firmware images): its name.
    pub fingerprint: String,
    /// Pinned by `TT_BLOCK_CHOICES`, not chosen by this build's fingerprint.
    pub pinned: bool,
    pub path: std::path::PathBuf,
    /// Choices read from earlier processes, and measured and kept by this one.
    pub read: usize,
    pub kept: usize,
}

/// The measured-choice file in use, if any (none on the simulator, or with `TT_CACHE=0`).
pub fn block_cache() -> Option<BlockCache> {
    let disk = disk_choices();
    let d = disk.as_ref()?;
    Some(BlockCache {
        fingerprint: d
            .path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default(),
        path: d.path.clone(),
        pinned: std::env::var_os("TT_BLOCK_CHOICES").is_some(),
        read: d.read,
        kept: d.kept,
    })
}

fn disk_choices() -> std::sync::MutexGuard<'static, Option<DiskChoices>> {
    static DISK: std::sync::Mutex<Option<DiskChoices>> = std::sync::Mutex::new(None);
    DISK.lock().unwrap_or_else(|p| p.into_inner())
}

/// Read and keep the measured choices ([`BlockStream::Measured`]) that earlier processes made
/// under `fingerprint` (`crate::cache::build`: this build's source, every knob, and the firmware), and
/// append this process's to the same file: a product measured once is not measured again by the
/// next build. Every choice is among bit-equivalent schedules (ADR 0005) and is checked to fit
/// where it is asked, so a stale one costs speed, never bits. `Session` calls this on silicon
/// when GDDR is enabled; nothing is read or written with caches off (`TT_CACHE=0`). Returns the
/// file, or `None` without one. A line that does not parse is skipped.
///
/// `TT_BLOCK_CHOICES=<file>` pins the file instead, whatever the fingerprint: an A/B of a code
/// change compares trace words made with the same choices (measuring again picks among near-ties
/// anew: 3 of Qwen4's 18 one-row choices moved between two measurements by one build, runs
/// `1796695350` and `1796695590`). A pinned file may be another build's; the startup report says so.
pub fn use_block_cache(fingerprint: crate::cache::Fingerprint) -> Option<std::path::PathBuf> {
    let path = match std::env::var_os("TT_BLOCK_CHOICES") {
        Some(pinned) => std::path::PathBuf::from(pinned),
        None => crate::cache::root()?
            .join("blocks")
            .join(format!("{}.tsv", fingerprint.hex())),
    };
    let mut disk = disk_choices();
    if disk.as_ref().is_some_and(|d| d.path == path) {
        return Some(path);
    }
    let mut d = DiskChoices {
        path: path.clone(),
        blocks: Default::default(),
        thin: Default::default(),
        read: 0,
        kept: 0,
    };
    if let Ok(text) = std::fs::read_to_string(&path) {
        for line in text.lines() {
            let f: Vec<&str> = line.split('\t').collect();
            match f.as_slice() {
                ["B", q, c, t] => {
                    if let (Some(c), Some(t)) = (decode_choice(c), decode_times(t)) {
                        d.blocks.insert(q.to_string(), (c, t));
                        d.read += 1;
                    }
                }
                ["T", q, c] => {
                    if let Some(c) = decode_thin(c) {
                        d.thin.insert(q.to_string(), c);
                        d.read += 1;
                    }
                }
                _ => {}
            }
        }
    }
    *disk = Some(d);
    Some(path)
}

/// Append `line` to the choices' file and keep it in memory with `keep`, if a file is in use.
/// A write that fails is reported once and the cache dropped: the process measures as without it.
fn persist(line: String, keep: impl FnOnce(&mut DiskChoices)) {
    let mut disk = disk_choices();
    let Some(d) = disk.as_mut() else {
        return;
    };
    let written = (|| {
        use std::io::Write;
        if let Some(dir) = d.path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&d.path)?;
        // One write a line, so lines from processes appending at once do not interleave.
        f.write_all(format!("{line}\n").as_bytes())
    })();
    match written {
        Ok(()) => {
            d.kept += 1;
            keep(d)
        }
        Err(e) => {
            eprintln!(
                "tt-kernels: measured choices not kept in {} ({e}); this process goes on without",
                d.path.display()
            );
            *disk = None;
        }
    }
}

fn encode_reuse(r: Reuse) -> String {
    match r {
        Reuse::Off => "off".into(),
        Reuse::Auto => "auto".into(),
        Reuse::Pull {
            holders,
            b_holders: None,
        } => format!("pull:{holders}"),
        Reuse::Pull {
            holders,
            b_holders: Some(b),
        } => format!("pull:{holders},{b}"),
        Reuse::Multicast { a, b } => {
            format!(
                "mcast:{}{}",
                if a { "a" } else { "" },
                if b { "b" } else { "" }
            )
        }
    }
}

fn decode_reuse(s: &str) -> Option<Reuse> {
    Some(match s {
        "off" => Reuse::Off,
        "auto" => Reuse::Auto,
        _ => {
            if let Some(h) = s.strip_prefix("pull:") {
                let mut it = h.split(',');
                let holders = it.next()?.parse().ok()?;
                let b_holders = it.next().map(str::parse).transpose().ok()?;
                if it.next().is_some() {
                    return None;
                }
                Reuse::Pull { holders, b_holders }
            } else {
                let m = s.strip_prefix("mcast:")?;
                if !matches!(m, "" | "a" | "b" | "ab") {
                    return None;
                }
                Reuse::Multicast {
                    a: m.contains('a'),
                    b: m.contains('b'),
                }
            }
        }
    })
}

fn decode_triple(s: &str) -> Option<[usize; 3]> {
    let v: Vec<usize> = s
        .split(',')
        .map(str::parse)
        .collect::<std::result::Result<_, _>>()
        .ok()?;
    v.try_into().ok()
}

fn encode_choice(c: Option<BlockChoice>) -> String {
    match c {
        None => "none".into(),
        Some(BlockChoice {
            block: [m, k, n],
            reuse,
        }) => {
            format!("{m},{k},{n};{}", encode_reuse(reuse))
        }
    }
}

fn decode_choice(s: &str) -> Option<Option<BlockChoice>> {
    if s == "none" {
        return Some(None);
    }
    let (block, reuse) = s.split_once(';')?;
    Some(Some(BlockChoice {
        block: decode_triple(block)?,
        reuse: decode_reuse(reuse)?,
    }))
}

fn encode_times(t: Option<[f64; 2]>) -> String {
    match t {
        None => "-".into(),
        Some([a, b]) => format!("{a:?},{b:?}"),
    }
}

fn decode_times(s: &str) -> Option<Option<[f64; 2]>> {
    if s == "-" {
        return Some(None);
    }
    let (a, b) = s.split_once(',')?;
    Some(Some([a.parse().ok()?, b.parse().ok()?]))
}

fn encode_thin(c: Option<ThinChoice>) -> String {
    match c {
        None => "none".into(),
        Some(ThinChoice::Pull(h)) => format!("pull:{h}"),
        Some(ThinChoice::Block([a, b, c])) => format!("block:{a},{b},{c}"),
        Some(ThinChoice::PulledBlock([a, b, c], h)) => format!("pulled-block:{h}:{a},{b},{c}"),
    }
}

fn decode_thin(s: &str) -> Option<Option<ThinChoice>> {
    if s == "none" {
        return Some(None);
    }
    if let Some(h) = s.strip_prefix("pull:") {
        return Some(Some(ThinChoice::Pull(h.parse().ok()?)));
    }
    if let Some(s) = s.strip_prefix("pulled-block:") {
        let (h, block) = s.split_once(':')?;
        let block = decode_triple(block)?;
        return Some(Some(ThinChoice::PulledBlock(block, h.parse().ok()?)));
    }
    Some(Some(ThinChoice::Block(decode_triple(
        s.strip_prefix("block:")?,
    )?)))
}

/// The question of a `[mt, kt, nt]`-tile product whose other paths are `[mc, kc, nc]` chunks
/// on `units` units, in the current arena.
fn block_question(
    [mt, kt, nt]: [usize; 3],
    [mc, kc, nc]: [usize; 3],
    transposed: [bool; 2],
    units: usize,
    route: SrcRoute,
    fidelity: Fidelity,
) -> BlockQuestion {
    let [bmc, bnc] = blocks([mt, nt], [mc, nc], units);
    BlockQuestion {
        tiles: [mt, kt, nt],
        transposed,
        units,
        route,
        fidelity,
        other_bits: blocked_paths_model([mt, kt, nt], [bmc, kc, bnc], units).to_bits(),
    }
}

/// Whether `q`'s product can run as `block` here: inside the product, its chunks a job even, its
/// layout and programs fitting the current arena ([`measured_fits`]). A sweep's filter.
pub fn block_stream_fits(q: &BlockQuestion, block: [usize; 3]) -> bool {
    let ([mt, kt, nt], [mb, kq, nb]) = (q.tiles, block);
    (1..=mt).contains(&mb)
        && (1..=nt).contains(&nb)
        && (1..=kt).contains(&kq)
        && mb.max(nb) <= 63
        && kt.div_ceil(kq) % 2 == 0
        && measured_fits(q, block)
}

/// Whether `q`'s product fits `block` in the current arena, its layout and programs as
/// [`block_stream_plan`] checks them.
fn measured_fits(q: &BlockQuestion, block: [usize; 3]) -> bool {
    let arena = crate::l1::arena();
    matmul::block_stream_bytes(block, q.route.slots()) + 256 <= arena.len()
        && crate::l1::unnoted(|| {
            matmul::block_stream_layout(block, q.route.slots())
                .is_ok_and(|layout| block_stream_programs_fit(&layout, q.route, q.fidelity))
        })
}

/// The question [`matmul_dram_prefetching`] asks of `op(A) @ op(B)`, `[m, k, n]`, `transposed`
/// saying which operands are, on `units` units, where it may run as 2-D blocks: `None` for one
/// tile row or one `K` tile.
pub fn product_question(
    [m, k, n]: [usize; 3],
    transposed: [bool; 2],
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
    pipeline: bool,
) -> Result<Option<BlockQuestion>> {
    let tiles = [m.div_ceil(32), k.div_ceil(32), n.div_ceil(32)];
    if tiles[0] < 2 || tiles[1] < 2 {
        return Ok(None);
    }
    let (_, _, chunks) = chunk_plan([m, k, n], route, fidelity, units, pipeline, None)?;
    Ok(Some(block_question(
        tiles, chunks, transposed, units, route, fidelity,
    )))
}

/// The blocks [`BlockStream::Measured`] times first, `[mb, kq, nb]` and whether `A` is pulled:
/// re-swept for the subblocked kernel (`docs/guide/matmul.md`;
/// `silicon_probe_block_sweep`, card 0, 2026-10-30, `1793346207`-`1793351145`) over the four F4b
/// shapes with an FP32, BF16 and BFP8 `B` and three model shapes (the MOSS-Image DiT's qkv and
/// down projections at 1,024 tokens, Qwen3.5's gate at 512) with an FP32 and BF16 `B`: the fewest
/// blocks that, with `Auto`'s own, come within 4% of each sweep's best (greedy, every case 96% or
/// more); the list before reached 79-92% at four of the 18. Two kept from it: the packed formats'
/// `[6, 4, 12]` (BFP4 and BFP2 were not re-swept) and a 512-row prefill's `[4, 4, 18]`. The
/// analytical models rank none of these near their top, and the peaks are narrow.
pub const MEASURED_BLOCKS: [([usize; 3], bool); 16] = [
    // Deep `K` chunks at large blocks, beside both FP32 sets (review K1, 2026-11-26): a climb
    // from `[8,3,9]` cannot reach them (`[8,5,9]` and deeper do not fit). `[2048,8192]@[8192,2048]`
    // LoFi takes `[8,8,6]`, -9-11%; the 1.7B's 1,024-row `gate|up` too (performance-log.md).
    ([8, 8, 6], true),
    ([6, 8, 8], true),
    ([7, 8, 7], true),
    ([8, 8, 5], true),
    ([8, 4, 6], true),
    ([8, 2, 9], true),
    ([7, 4, 4], true),
    ([4, 8, 5], true),
    ([4, 4, 10], true),
    ([4, 4, 8], true),
    ([7, 4, 9], true),
    ([5, 8, 8], true),
    ([5, 3, 16], true),
    ([8, 1, 10], true),
    ([6, 4, 12], true),
    // A 512-row prefill's: few block rows over many units.
    ([4, 4, 18], false),
];

/// Products of at most this many tile rows also time [`SHORT_MEASURED_BLOCKS`]: a short prefill
/// chunk's (64-256 rows).
pub const SHORT_ROWS: usize = 8;

/// The blocks [`BlockStream::Measured`] times first for a product of at most [`SHORT_ROWS`] tile
/// rows, after [`MEASURED_BLOCKS`] (H14, `docs/learnings/dataflow-compiler.md` §13): swept with a
/// BF16 `B` (`silicon_probe_block_sweep`, card 1, 2026-10-31, `1793473918`, `1793474596`,
/// `1793475537`, `1793475578`, `1793475681`) over the SmolLM2-1.7B's four products at 64, 128 and
/// 256 rows and Qwen3.5-4B's `gate|up` and `down` at 64 and 128: the fewest blocks that, with
/// `Auto`'s own, come within 4% of each sweep's best (greedy; every case within 1.4%). Every block
/// of [`MEASURED_BLOCKS`] is four rows or more, so at 64 rows none fitted and only
/// `Auto`'s block and a climb from it were timed: the climb stops at `K` chunks of 4-5 where these
/// stream 8-16, and a 1.7B layer's four 64-row products ran 835 us against these blocks' 691.
/// Re-swept at the performance contract (BF16 `A`, BFP8 `B`, HiFi2; every block a climb can reach,
/// `silicon_probe_performance_contract::prefill_map`, card 0, 2026-11-17, `1794928260`-`1794938195`):
/// the 1.7B's eight products at 128 and 256 rows chose within 2% of their sweep's best but the
/// 256-row `gate|up`, `[8,4,8]` at 276 us against `[4,8,9]` pulled at 252.6; `[4,4,9]` pulled is
/// listed, and a climb from it stops at `K` chunks of 5 and 6, which gain nothing.
pub const SHORT_MEASURED_BLOCKS: [([usize; 3], bool); 12] = [
    ([2, 8, 9], false),
    ([2, 16, 3], false),
    ([1, 16, 2], false),
    ([2, 8, 4], false),
    ([2, 8, 3], false),
    ([2, 8, 2], false),
    ([2, 16, 5], false),
    ([2, 16, 2], false),
    ([4, 8, 4], false),
    ([4, 4, 10], false),
    ([4, 4, 9], true),
    ([4, 8, 9], true),
];

/// The sides and `K` chunks a measured climb steps between ([`block_stream_neighbours`]).
const MEASURE_SIDES: [usize; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20, 24];
const MEASURE_KQS: [usize; 9] = [1, 2, 3, 4, 5, 6, 8, 12, 16];

/// `c` with `A` pulled as `pull` says, or not.
fn choice(block: [usize; 3], pulled: bool, pull: Option<Reuse>) -> Option<BlockChoice> {
    match (pulled, pull) {
        (false, _) => Some(BlockChoice {
            block,
            reuse: Reuse::Off,
        }),
        (true, Some(reuse)) => Some(BlockChoice { block, reuse }),
        (true, None) => None,
    }
}

/// What [`BlockStream::Measured`] times first for `q`: [`BlockStream::Auto`]'s block, unpulled
/// and pulled, then [`MEASURED_BLOCKS`] (and [`SHORT_MEASURED_BLOCKS`] for a short chunk's),
/// each `kq` the longest at most its own whose chunks a job are even here, those that fit ([`block_stream_fits`]). A pulled one runs with `pull`
/// (`None`: the session shares nothing, and none is pulled). Empty where `Auto` blocks nothing:
/// the other paths run, measured or not.
pub fn block_stream_candidates(q: &BlockQuestion, pull: Option<Reuse>) -> Vec<BlockChoice> {
    let Some((first, _)) = block_stream_plan(
        BlockStream::Auto,
        q.tiles,
        q.units,
        q.other_us(),
        q.route,
        q.fidelity,
    ) else {
        return Vec::new();
    };
    let kt = q.tiles[1];
    let short: &[([usize; 3], bool)] = if q.tiles[0] <= SHORT_ROWS {
        &SHORT_MEASURED_BLOCKS
    } else {
        &[]
    };
    let listed = MEASURED_BLOCKS
        .iter()
        .chain(short)
        .filter_map(|&([mb, kq, nb], pulled)| {
            even_chunks(kt, kq)
                .filter(|&k| k <= kq)
                .map(|k| ([mb, k, nb], pulled))
        });
    let mut out: Vec<BlockChoice> = Vec::new();
    for (block, pulled) in [(first.tiles, false), (first.tiles, true)]
        .into_iter()
        .chain(listed)
    {
        if let Some(c) = choice(block, pulled, pull) {
            if !out.contains(&c) && block_stream_fits(q, block) {
                out.push(c);
            }
        }
    }
    out
}

/// The blocks one step from `c` that fit `q`: the next side or chunk below and above each of
/// `mb`, `kq` and `nb` ([`MEASURE_SIDES`], [`MEASURE_KQS`]), and `c` with `A` pulled or not.
pub fn block_stream_neighbours(
    q: &BlockQuestion,
    c: BlockChoice,
    pull: Option<Reuse>,
) -> Vec<BlockChoice> {
    let steps = |v: usize, grid: &[usize]| {
        [
            grid.iter().rev().find(|&&g| g < v).copied(),
            grid.iter().find(|&&g| g > v).copied(),
        ]
    };
    let [mb, kq, nb] = c.block;
    let pulled = c.reuse != Reuse::Off;
    let mut blocks: Vec<([usize; 3], bool)> = vec![(c.block, !pulled)];
    for m in steps(mb, &MEASURE_SIDES).into_iter().flatten() {
        blocks.push(([m, kq, nb], pulled));
    }
    for k in steps(kq, &MEASURE_KQS).into_iter().flatten() {
        blocks.push(([mb, k, nb], pulled));
    }
    for n in steps(nb, &MEASURE_SIDES).into_iter().flatten() {
        blocks.push(([mb, kq, n], pulled));
    }
    blocks
        .into_iter()
        .filter_map(|(block, pulled)| choice(block, pulled, pull))
        .filter(|n| block_stream_fits(q, n.block))
        .collect()
}

/// Every block of `[mt, kt, nt]` tiles on `units` units that fits the arena with `route`'s
/// slots, by [`block_stream_model`]'s time, then its bytes; sides up to [`BLOCK_SIDE_MAX`].
fn model_shapes([mt, kt, nt]: [usize; 3], units: usize, route: SrcRoute) -> Vec<BlockStreamShape> {
    let arena = crate::l1::arena();
    let fits_arena = |tiles: [usize; 3]| {
        // Two semaphores pairs' worth of slack past the slots.
        matmul::block_stream_bytes(tiles, route.slots()) + 256 <= arena.len()
    };
    let mut kqs: Vec<usize> = (1..=kt).filter(|&kq| kt.div_ceil(kq) % 2 == 0).collect();
    // Of the `kq`s with the same chunks a job, the shortest: the same work and reloads
    // in fewer slots.
    kqs.dedup_by_key(|kq| kt.div_ceil(*kq));
    let mut all = Vec::new();
    for mb in 1..=mt.min(BLOCK_SIDE_MAX) {
        for nb in 1..=nt.min(BLOCK_SIDE_MAX) {
            for &kq in &kqs {
                if fits_arena([mb, kq, nb]) {
                    all.extend(block_stream_model([mt, kt, nt], [mb, kq, nb], units));
                }
            }
        }
    }
    all.sort_by(|a, b| a.us.total_cmp(&b.us).then(a.bytes.total_cmp(&b.bytes)));
    all
}

/// The largest `kq <= limit` whose chunks a job are even, or the smallest above it.
fn even_chunks(kt: usize, limit: usize) -> Option<usize> {
    let even = |kq: usize| kt.div_ceil(kq) % 2 == 0;
    (1..=limit.min(kt))
        .rev()
        .find(|&kq| even(kq))
        .or_else(|| (limit + 1..=kt).find(|&kq| even(kq)))
}

/// Whether a block's first and continuing chunks' programs, as they run
/// ([`matmul::block_stream_programs`]), fit a role's program slot and half the program cache, as
/// [`k_block_size`] asks of a K block's.
fn block_stream_programs_fit(
    layout: &matmul::BlockStreamLayout,
    route: SrcRoute,
    fidelity: Fidelity,
) -> bool {
    let dst = matmul::dst_row_plan(layout.tiles[2]);
    // Either `B` order (`BlockStreamLayout::b_by_column`): by column adds a word a subblock.
    let orders = [false, true].map(|b_by_column| matmul::BlockStreamLayout {
        b_by_column,
        ..layout.clone()
    });
    (0..2).all(|c| {
        orders.iter().all(|layout| {
            let (roles, loops, _) = matmul::block_stream_programs(
                layout,
                c,
                layout.tiles,
                route,
                fidelity,
                false,
                matmul::LiveRows::All,
                dst.as_ref(),
                crate::matmul::Out::Fp32,
            );
            roles.iter().zip(loops.iter()).all(|(p, l)| {
                let code = crate::code::Code {
                    ins: p.clone(),
                    loops: l.clone(),
                };
                code.stored().is_ok_and(|(words, _)| {
                    words.len() <= tt_isa::mailbox::PROGRAM_MAX as usize
                        && crate::program_cache::admitted(words.len())
                })
            })
        })
    })
}

/// The shape and layout a `[mt, kt, nt]`-tile product runs in under `mode` ([`BlockStream`]) on
/// `units` units, in the current arena; `None` where it runs another way: [`BlockStream::Off`], a
/// product of one tile row or one `K` tile, no shape that fits, or under [`BlockStream::Auto`] none
/// whose modelled time beats `other_us` (the other paths', [`blocked_paths_model`]) by a tenth.
/// Planned once a process for each question.
pub(crate) fn block_stream_plan(
    mode: BlockStream,
    [mt, kt, nt]: [usize; 3],
    units: usize,
    other_us: f64,
    route: SrcRoute,
    fidelity: Fidelity,
) -> Option<(BlockStreamShape, matmul::BlockStreamLayout)> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    // What is measured is chosen before ([`measured_choice`]); before it is, `Auto`'s.
    let mode = match mode {
        BlockStream::Measured => BlockStream::Auto,
        m => m,
    };
    // One tile row (a batch's decode, W3) only as a gate or a sweep asks (`Fixed`): `Auto`'s model
    // was fitted to products of several (`docs/guide/matmul.md`).
    let one_row = mt == 1 && matches!(mode, BlockStream::Fixed(_));
    if mode == BlockStream::Off || (mt < 2 && !one_row) || kt < 2 {
        return None;
    }
    type Key = (BlockStream, [usize; 3], usize, u64, SrcRoute, Fidelity, u64);
    type Value = Option<(BlockStreamShape, matmul::BlockStreamLayout)>;
    static CACHE: OnceLock<Mutex<HashMap<Key, Value>>> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    let arena = crate::l1::arena();
    let key = (
        mode,
        [mt, kt, nt],
        units,
        other_us.to_bits(),
        route,
        fidelity,
        arena.end,
    );
    if let Some(v) = cache.lock().unwrap().get(&key) {
        return v.clone();
    }
    let fits_arena = |tiles: [usize; 3]| {
        // Two semaphores pairs' worth of slack past the slots.
        matmul::block_stream_bytes(tiles, route.slots()) + 256 <= arena.len()
    };
    let mut candidates: Vec<BlockStreamShape> = match mode {
        BlockStream::Off | BlockStream::Measured => Vec::new(),
        BlockStream::Fixed([mb, kq, nb]) => {
            // The program cache's variant holds six bits a side (`tile_op::matmul::Schedule::BlockStream`).
            let (mb, nb) = (mb.min(mt).min(63), nb.min(nt).min(63));
            even_chunks(kt, kq)
                .and_then(|kq| block_stream_model([mt, kt, nt], [mb, kq, nb], units))
                .into_iter()
                .collect()
        }
        BlockStream::Auto => model_shapes([mt, kt, nt], units, route),
    };
    candidates.sort_by(|a, b| a.us.total_cmp(&b.us).then(a.bytes.total_cmp(&b.bytes)));
    // The candidates' layouts are measurements: the chosen one is noted where it is placed
    // (`tile_op::allocate`).
    let value = crate::l1::unnoted(|| {
        candidates
            .into_iter()
            .filter(|s| mode != BlockStream::Auto || s.us < 0.9 * other_us)
            .filter(|s| fits_arena(s.tiles))
            .take(BLOCK_FIT_TRIES)
            .find_map(|s| {
                matmul::block_stream_layout(s.tiles, route.slots())
                    .ok()
                    .filter(|layout| block_stream_programs_fit(layout, route, fidelity))
                    .map(|layout| (s, layout))
            })
    });
    if let (BlockStream::Fixed(asked), None) = (mode, &value) {
        // Once a question (the cache keeps the answer): a sweep must not time the other paths
        // as if they were the blocked one.
        eprintln!(
            "TT_MATMUL_BLOCK={asked:?}: no such blocked product of {mt} x {kt} x {nt} tiles \
             fits (L1 or a role's program); it runs the other paths"
        );
    }
    cache.lock().unwrap().insert(key, value.clone());
    value
}

/// The shape [`block_stream_plan`] chooses, without its layout: what a gate or a benchmark reports.
pub fn block_stream_choice(
    mode: BlockStream,
    tiles: [usize; 3],
    units: usize,
    other_us: f64,
    route: SrcRoute,
    fidelity: Fidelity,
) -> Option<BlockStreamShape> {
    crate::l1::unnoted(|| block_stream_plan(mode, tiles, units, other_us, route, fidelity))
        .map(|(s, _)| s)
}

/// A gate's negative control (`step229_block_stream_product`): a blocked product's chunks take
/// their `K` ranges last first, so each output tile's chain is accumulated out of order. **The
/// products are wrong** wherever the order matters.
static PROBE_REVERSE_CHUNKS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Turn [`PROBE_REVERSE_CHUNKS`] on or off, process-wide. A gate's control, never a result.
#[doc(hidden)]
pub fn probe_reverse_chunks(on: bool) {
    PROBE_REVERSE_CHUNKS.store(on, std::sync::atomic::Ordering::SeqCst);
}

pub(crate) fn probing_reverse_chunks() -> bool {
    PROBE_REVERSE_CHUNKS.load(std::sync::atomic::Ordering::SeqCst)
}

/// One operand of a [`matmul_dram_batched`] product: the block of a tensor
/// whose top-left element is `at` (a multiple of 32 on both axes), read
/// transposed or not. Its extent is the product's `[m, k]` or `[k, n]`
/// (transposed: `[k, m]`, `[n, k]`) of the tensor's elements.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Block {
    pub at: [usize; 2],
    pub transposed: bool,
}

/// Whether a block of `extent` elements at `at` in `t` is one
/// [`matmul_dram_batched`] reads where it lies: inside `t`, starting on a
/// tile and, where it does not end on one, ending at `t`'s own edge.
pub fn block_fits(t: &DramTensor, [r0, c0]: [usize; 2], [r, c]: [usize; 2]) -> bool {
    r0 + r <= t.rows
        && c0 + c <= t.cols
        && r0 % 32 == 0
        && c0 % 32 == 0
        && (r % 32 == 0 || r0 + r == t.rows)
        && (c % 32 == 0 || c0 + c == t.cols)
}

/// [`block_ref`] for an operand laid out a block per whole tile rows, each
/// block's tail rows its own zero padding: the block must start on a tile and
/// its tile rows lie inside `t`, but may end inside it.
fn padded_block_ref(
    t: &DramTensor,
    at: [usize; 2],
    extent: [usize; 2],
    what: &str,
) -> Result<TensorRef> {
    let ([r0, c0], [r, c]) = (at, extent);
    let fits = r0 % 32 == 0
        && r0 + r.div_ceil(32) * 32 <= t.grid()[0] * 32
        && block_fits(t, [0, c0], [t.rows, c]);
    if !fits {
        return Err(TensorError::Shape(format!(
            "{what}: a padded [{r}, {c}] block at [{r0}, {c0}] of a [{}, {}] tensor is not \
             whole tile rows inside it",
            t.rows, t.cols
        )));
    }
    let mut x = t.tensor_ref();
    x.first += ((r0 / 32) * t.grid()[1] + c0 / 32) as u32;
    Ok(x)
}

/// A block of `extent` elements at `at` in `t`, as a record names it: the
/// tensor's ref with its first tile moved to the block's, the row stride
/// kept. Refused unless the block starts on a tile and, where it does not end
/// on one, ends at the tensor's own edge -- a ragged edge inside the tensor
/// would read its neighbour's elements as padding.
pub(crate) fn block_ref(
    t: &DramTensor,
    at: [usize; 2],
    extent: [usize; 2],
    what: &str,
) -> Result<TensorRef> {
    let ([r0, c0], [r, c]) = (at, extent);
    if !block_fits(t, at, extent) {
        return Err(TensorError::Shape(format!(
            "{what}: a [{r}, {c}] block at [{r0}, {c0}] of a [{}, {}] tensor is not whole tiles \
             inside it",
            t.rows, t.cols
        )));
    }
    let mut x = t.tensor_ref();
    x.first += ((r0 / 32) * t.grid()[1] + c0 / 32) as u32;
    Ok(x)
}

/// `op(A_i) @ op(B_i)` for every `i` of `items` -- blocks of `a` and `b`,
/// each `[m, k] @ [k, n]` after its transposes -- as one op: the products'
/// jobs together, each product's output written from tile row `i mt` (`mt`
/// the tile rows of `m`) of one `[items.len() mt 32, n]` tensor -- the stacked
/// `[items.len() m, n]` when `m` is whole tiles; otherwise each product's last
/// tile row ends in padding rows of its own ([`Session::matmul_dram_batched`]
/// compacts them). A batched matmul of resident operands, and of views into
/// them (a head's columns of a projection), with no copy: each block is
/// gathered where it lies. Every product is [`matmul_dram`]'s, bit for bit,
/// including accumulator reloads across K blocks.
///
/// [`Session::matmul_dram_batched`]: crate::session::Session::matmul_dram_batched
#[allow(clippy::too_many_arguments)]
pub fn matmul_dram_batched(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    b: &DramTensor,
    items: &[(Block, Block)],
    [m, k, n]: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
    allow_mop: bool,
    pipeline: bool,
) -> Result<Work> {
    matmul_dram_batched_limited(
        alloc,
        a,
        b,
        items,
        [m, k, n],
        route,
        fidelity,
        units,
        allow_mop,
        pipeline,
        None,
        [false; 2],
        false,
        BlockStream::Off,
    )
}

/// [`matmul_dram_batched`] with a K block limit, and `padded` saying which
/// operands are laid out a block per whole tile rows, each block's tail rows
/// zero ([`Session::matmul_dram_batched`] makes them): such a block may end
/// inside the tensor, since what follows it to the tile boundary is its own
/// zero padding, not a neighbour's elements.
///
/// [`Session::matmul_dram_batched`]: crate::session::Session::matmul_dram_batched
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_dram_batched_limited(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    b: &DramTensor,
    items: &[(Block, Block)],
    [m, k, n]: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    units: usize,
    allow_mop: bool,
    pipeline: bool,
    max_k_tiles: Option<std::num::NonZeroUsize>,
    padded: [bool; 2],
    unpack_b: bool,
    block_stream: BlockStream,
) -> Result<Work> {
    // [`PROBE_SKIP_BATCHED_A`] applies to what is lowered here, and only here.
    struct Lowering;
    impl Drop for Lowering {
        fn drop(&mut self) {
            LOWERING_BATCHED.with(|b| b.set(false));
        }
    }
    LOWERING_BATCHED.with(|b| b.set(true));
    let _lowering = Lowering;
    let edge = |packed: Option<TileFormat>| packed.map_or(Elem::F32, Elem::Packed);
    a.expect("a matmul", edge(route.packed_a()))?;
    b.expect("a matmul", edge(route.packed_b()))?;
    let batch = items.len();
    if batch == 0 || m == 0 || k == 0 || n == 0 {
        return Err(TensorError::Shape(format!(
            "{batch} x [{m}, {k}] @ [{k}, {n}]: nothing to compute"
        )));
    }
    // No measurement asks a batched product's question.
    let planner = match block_stream {
        BlockStream::Measured => BlockSource::Unmeasured,
        _ => BlockSource::Planner,
    };
    let [mt, kt, nt] = [m.div_ceil(32), k.div_ceil(32), n.div_ceil(32)];
    let per_item = units.div_ceil(batch).max(1);
    let staging = if pipeline && pipelining_pays([m, k, n], route, fidelity, per_item) {
        Staging::SlotsHalf
    } else {
        Staging::Slots
    };
    let shape = matmul::plan_in([m, k, n], route, fidelity, staging)
        .ok_or_else(|| TensorError::Shape(format!("[{m}, {k}] @ [{k}, {n}] fits no chunk")))?;
    let [mc, kc, nc] = shape.tiles;
    let kc = max_k_tiles.map_or(kc, |limit| kc.min(limit.get()));
    let kc = if kc < kt {
        k_block_size(kc, route, fidelity)?
    } else {
        kc
    };
    let mut refs = Vec::with_capacity(batch);
    for (ba, bb) in items {
        let ea = if ba.transposed { [k, m] } else { [m, k] };
        let eb = if bb.transposed { [n, k] } else { [k, n] };
        let operand = |t, padded, at, extent, what| {
            if padded {
                padded_block_ref(t, at, extent, what)
            } else {
                block_ref(t, at, extent, what)
            }
        };
        refs.push((
            operand(a, padded[0], ba.at, ea, "a batched matmul's left operand")?,
            operand(b, padded[1], bb.at, eb, "a batched matmul's right operand")?,
            [ba.transposed, bb.transposed],
        ));
    }
    // Each product as 2-D blocks with `K` streamed (`docs/guide/matmul.md`), where
    // the mode asks for them and the model beats this plan's on the units each product gets:
    // attention's `P V` over a long prefix otherwise reads `P` once an output column and `V` once
    // an output row, with every partial through GDDR (one output tile a job, `Schedule::KBlocks`).
    if max_k_tiles.is_none() {
        let [bmc, bnc] = blocks([mt, nt], [mc, nc], per_item);
        let other = blocked_paths_model([mt, kt, nt], [bmc, kc, bnc], per_item);
        if let Some((shape, layout)) =
            block_stream_plan(block_stream, [mt, kt, nt], per_item, other, route, fidelity)
        {
            let rows = if batch == 1 { m } else { batch * mt * 32 };
            let c = DramTensor::alloc(alloc, rows, n)?;
            let (mut jobs, mut tiles) = (Vec::new(), Vec::new());
            for (i, (ra, rb, [ta, tb])) in refs.into_iter().enumerate() {
                let mut rc = c.tensor_ref();
                rc.first += (i * mt * nt) as u32;
                let side = |at, transposed, elem| crate::tile_op::matmul::Side {
                    at,
                    transposed,
                    elem,
                    // Whole tiles: attention's products are not the decode weights' reads.
                    live_rows: false,
                };
                let built = crate::tile_op::matmul(
                    side(ra, ta, edge(route.packed_a())),
                    side(rb, tb, edge(route.packed_b())),
                    [m, k, n],
                    route,
                    fidelity,
                    unpack_b && route.unpacks_transposed_b(),
                    None,
                    crate::tile_op::matmul::Schedule::BlockStream {
                        tiles: layout.tiles,
                        stacked: None,
                    },
                    crate::matmul::Out::Fp32,
                    crate::matmul::PackLayout::Tiles,
                )
                .and_then(|mut op| {
                    op.results[0].layout = crate::tile_op::Layout::Tiles(rc);
                    op.jobs_described(per_item, Overlap::Off, 0)
                });
                match built {
                    Ok((j, tile)) => {
                        jobs.extend(j);
                        tiles.push(tile);
                    }
                    Err(e) => {
                        alloc.free(&c.placement);
                        return Err(e);
                    }
                }
            }
            let mut desc = tiles.into_iter().fold(
                crate::graph::OpDesc::new("batched matmul", [a, b], [&c]),
                crate::graph::OpDesc::with_tile,
            );
            let by = match block_stream {
                BlockStream::Fixed(_) => BlockSource::Forced,
                _ => planner,
            };
            desc.products = planned_product(
                [mt, kt, nt],
                [batch, per_item],
                ("block stream", shape.tiles),
                by,
                Some(shape.us),
                route,
            );
            return Ok(Work { out: c, jobs, desc });
        }
    }
    let plan = crate::tile_op::matmul::Plan {
        tiles: [mt, kt, nt],
        m,
        block: blocks([mt, nt], [mc, nc], per_item),
        k_block: kc,
        staging,
        units,
        route,
        fidelity,
        allow_mop,
        // Whole tiles: attention's products are not the decode weights' reads
        // (`docs/guide/matmul.md`), and their padding claims stay as they were.
        thin: 0,
        resident_a: false,
        b_by_column: false,
        col_runs: None,
        unpack_b: unpack_b && route.unpacks_transposed_b(),
        packed_a: None,
        stream_k: false,
        busy: Vec::new(),
        deal: None,
        out: crate::matmul::Out::Fp32,
        pack: crate::matmul::PackLayout::Tiles,
        share: None,
    };
    let rows = if batch == 1 { m } else { batch * mt * 32 };
    let c = DramTensor::alloc(alloc, rows, n)?;
    let mut jobs = Vec::new();
    let mut desc = crate::graph::OpDesc::new("batched matmul", [a, b], [&c]);
    let block = [plan.block[0], kc, plan.block[1]];
    desc.products = planned_product(
        [mt, kt, nt],
        [batch, per_item],
        other_form([mt, kt, nt], block),
        match max_k_tiles {
            Some(_) => BlockSource::Forced,
            None => planner,
        },
        Some(blocked_paths_model([mt, kt, nt], block, per_item)),
        route,
    );
    for (i, (ra, rb, t)) in refs.into_iter().enumerate() {
        let mut rc = c.tensor_ref();
        rc.first += (i * mt * nt) as u32;
        match plan.push_jobs(&mut jobs, [ra, rb, rc], t) {
            Ok(tile) => desc = desc.with_tile(tile),
            Err(e) => {
                alloc.free(&c.placement);
                return Err(e);
            }
        }
    }
    Ok(Work { out: c, jobs, desc })
}

/// Held by a host test while it changes or depends on a process-wide switch
/// (`tile_op::distribute::set_col_once`, the pair order, ...): tests run side by side in one
/// process.
#[cfg(test)]
pub(crate) static SWITCHES: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Distribution (X3), the dealing of an op's items over units, is the pass's
/// (`tile_op::distribute`); its tunables keep their paths here.
pub use crate::tile_op::distribute::{
    pipeline_share, pipelined_runs, row_runs, set_col_once, set_pipeline_share_percent, Overlap,
    CAPTURED_PIPELINE_SHARE, MIN_PIPELINED_RUN, PIPELINE_SHARE, PIPELINE_SHARE_PER_UNIT,
};

/// `slots` tile slots of scratch for the mover's own use, planned in the data
/// arena (`crate::l1`): where an element-wise run or a column sum stages its
/// tiles.
/// `want` staging slots, or as many as the arena holds ([`crate::l1::arena`]) where fewer: an even
/// number, at least two, so batches can alternate halves.
fn arena_group(want: usize) -> usize {
    let slots = (crate::l1::arena().len() / TILE_SLOT) as usize;
    want.min(slots / 2 * 2).max(2)
}

fn staging(name: &'static str, slots: usize) -> Result<u64> {
    let mut req = crate::l1::Requirements::new(1);
    let b = req.scratch(name, slots as u64 * TILE_SLOT, tt_isa::dram::ALIGN, 0..1);
    let plan = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    Ok(plan.addr(b))
}

/// What an element-wise op ([`sfpu_eltwise`]) computes: a `crate::kind` or
/// `sfpu::ops::kind_sfpu` op, and its scalar where it takes one.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Eltwise {
    pub kind: u32,
    pub scalar: f32,
    /// A second immediate, for the kinds that take two (`CLAMP`'s bounds,
    /// `HARD_SIGMOID`'s slope and offset); `0.0` for the rest.
    pub scalar2: f32,
}

/// What an element-wise op is once its operands' shapes are read: its kind
/// (`ADD_ROW` is `ADD` with a row broadcast) and how `b` meets `a` -- the same
/// shape, one row (`[1, cols]`), one column (`[rows, 1]`) or a block of whole
/// tile rows repeated down `a`'s (`[R, cols]`, `R` a multiple of 32 dividing
/// `a`'s rows), the last three only for the kinds that take one
/// (`sfpu::ops::broadcasts`). Refuses anything else.
pub fn broadcast_of(
    op: Eltwise,
    a: &DramTensor,
    b: Option<&DramTensor>,
) -> Result<(u32, crate::sfpu::ops::Broadcast)> {
    use crate::kind;
    use crate::sfpu::kernel::Operands;
    use crate::sfpu::ops::{broadcasts, Broadcast};
    eltwise_formats(
        op.kind,
        &[Some(a), b].into_iter().flatten().collect::<Vec<_>>(),
    )?;
    let binary = match crate::sfpu::ops::operands(op.kind) {
        Some(o) => o != Operands::Unary,
        None => {
            return Err(TensorError::Shape(format!(
                "no element-wise op {:#x}",
                op.kind
            )))
        }
    };
    let shape = |t: &DramTensor| (t.rows, t.cols);
    if let Some(r) = crate::sfpu::chain::get(op.kind).and_then(|c| c.reduces()) {
        reduction_rows(&r, &[Some(a), b].into_iter().flatten().collect::<Vec<_>>())?;
        return Ok((op.kind, Broadcast::None));
    }
    match (binary, b) {
        (false, _) => Ok((op.kind, Broadcast::None)),
        (true, None) => Err(TensorError::Shape("a binary op needs two operands".into())),
        (true, Some(b)) if op.kind == kind::ADD_ROW => {
            if shape(b) == (1, a.cols) {
                Ok((kind::ADD, Broadcast::Row))
            } else {
                Err(TensorError::Shape(format!(
                    "[{}, {}] + row [{}, {}]",
                    a.rows, a.cols, b.rows, b.cols
                )))
            }
        }
        (true, Some(b)) if shape(b) == shape(a) => Ok((op.kind, Broadcast::None)),
        (true, Some(b)) if broadcasts(op.kind) && shape(b) == (1, a.cols) => {
            Ok((op.kind, Broadcast::Row))
        }
        (true, Some(b)) if broadcasts(op.kind) && shape(b) == (a.rows, 1) => {
            Ok((op.kind, Broadcast::Col))
        }
        (true, Some(b)) if broadcasts(op.kind) && block_repeats(a, b).is_some() => {
            Ok((op.kind, Broadcast::Block))
        }
        (true, Some(b)) => Err(TensorError::Shape(format!(
            "[{}, {}] and [{}, {}]: neither the same shape nor a row, a column or a block of whole \
             tile rows to broadcast",
            a.rows, a.cols, b.rows, b.cols
        ))),
    }
}

/// Checks the operands of a chain with a row sum (`sfpu::chain::Chain::reduces`), in order: as
/// wide as each other, those read before the sum `r.rows` rows, those read after it one row. Its
/// result is then one row (`[1, cols]`), the tile row's.
pub fn reduction_rows(r: &crate::sfpu::chain::Reduction, operands: &[&DramTensor]) -> Result<()> {
    let cols = operands[0].cols;
    for (k, t) in operands.iter().enumerate() {
        let want = if r.before[k] { r.rows as usize } else { 1 };
        if t.cols != cols || t.rows != want {
            return Err(TensorError::Shape(format!(
                "a row sum over {} rows: operand {k} is [{}, {}], not [{want}, {cols}]",
                r.rows, t.rows, t.cols
            )));
        }
    }
    Ok(())
}

/// How many times `b`'s rows repeat down `a`'s, if `b` is a [`Broadcast::Block`] of `a`: as
/// wide, at least two repeats, and its rows whole tiles (so a repeat never splits one).
///
/// [`Broadcast::Block`]: crate::sfpu::ops::Broadcast::Block
pub fn block_repeats(a: &DramTensor, b: &DramTensor) -> Option<usize> {
    (b.cols == a.cols && b.rows % 32 == 0 && b.rows > 0 && b.rows < a.rows && a.rows % b.rows == 0)
        .then(|| a.rows / b.rows)
}

/// The element type `kind`'s output has.
pub(crate) fn output_elem(kind: u32) -> Elem {
    crate::sfpu::ops::elems(kind).out
}

/// How an element-wise op of `kind` holds its operands and its result, given them (roadmap W1,
/// native BF16 arithmetic; `sfpu::kernel::Formats`): FP32 when each operand is the type `kind`
/// takes; BF16 when every operand is BF16 and `kind` takes F32 alone, its result then BF16 where
/// `kind`'s is F32. A BF16 op computes the F32 op on its operands widened (`bf16::expand`) and
/// rounds its result once as `bf16::compress` does: bit for bit that composition. Refuses a BF16
/// operand beside another type, and one for a kind that takes another type.
pub(crate) fn eltwise_formats(
    kind: u32,
    operands: &[&DramTensor],
) -> Result<crate::sfpu::kernel::Formats> {
    use crate::sfpu::kernel::{Formats, Out};
    let name = || format!("element-wise op {kind:#x}");
    let sig = crate::sfpu::ops::elems(kind);
    if !operands.iter().any(|t| t.elem == Elem::BF16) {
        for (t, &want) in operands.iter().zip(sig.inputs) {
            t.expect(&name(), want)?;
        }
        return Ok(Formats::FP32);
    }
    if let Some(&other) = sig.inputs.iter().find(|&&e| e != Elem::F32) {
        return Err(TensorError::Elem {
            op: format!("{} (BF16 operands; it takes {:?})", name(), sig.inputs),
            got: Elem::BF16,
            wants: other,
        });
    }
    for t in operands {
        t.expect(&format!("{} on BF16 operands", name()), Elem::BF16)?;
    }
    let out = match sig.out {
        Elem::F32 => bf16_result(),
        _ => Out::Fp32,
    };
    Ok(Formats { bf16_in: true, out })
}

/// [`eltwise_formats`] with the result's element type asked for: `None` or the type the op makes
/// on `operands` take [`eltwise_formats`]' formats; BF16 for an op whose result is F32 on F32
/// operands rounds that result once, ties-even, in `Dst` before a BF16 pack (`bf16_result`): bit
/// for bit the F32 op and then `bf16::compress`'s narrowing, with no F32 result written between
/// (a norm's or an activation's output that a product reads as its BF16 `A`). Refuses any other.
pub(crate) fn eltwise_formats_as(
    kind: u32,
    operands: &[&DramTensor],
    out: Option<Elem>,
) -> Result<crate::sfpu::kernel::Formats> {
    use crate::sfpu::kernel::Formats;
    let formats = eltwise_formats(kind, operands)?;
    let natural = result_elem(kind, formats);
    match out {
        None => Ok(formats),
        Some(e) if e == natural => Ok(formats),
        Some(Elem::BF16) if natural == Elem::F32 && !formats.bf16_in => Ok(Formats {
            bf16_in: false,
            out: bf16_result(),
        }),
        Some(e) => Err(TensorError::Elem {
            op: format!("element-wise op {kind:#x} asked for a {e:?} result"),
            got: e,
            wants: natural,
        }),
    }
}

/// How a result asked for as BF16 is made: [`Out::Bf16`](crate::sfpu::kernel::Out::Bf16), or
/// what [`probe_bf16_result`] names for a gate.
pub(crate) fn bf16_result() -> crate::sfpu::kernel::Out {
    use crate::sfpu::kernel::Out;
    match PROBE_BF16_RESULT.load(std::sync::atomic::Ordering::Relaxed) {
        1 => Out::Bf16AsFp32,
        2 => Out::Fp32,
        3 => Out::Bf16Unrounded,
        _ => Out::Bf16,
    }
}

/// The element type of `kind`'s result held as `formats` says.
pub(crate) fn result_elem(kind: u32, formats: crate::sfpu::kernel::Formats) -> Elem {
    use crate::sfpu::kernel::Out;
    match formats.out {
        Out::Bf16 | Out::Bf16Unrounded => Elem::BF16,
        Out::Fp32 | Out::Bf16AsFp32 => output_elem(kind),
    }
}

static PROBE_BF16_RESULT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

static PROBE_TILE_CASTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The F32 <-> BF16 conversions a job a tile (`bf16::expand`, `bf16::compress`) instead of the
/// SFPU kernel's runs (`tile_op::cast`): the oracle `step270_native_bf16` holds the runs to.
/// Gates only.
#[doc(hidden)]
pub fn probe_tile_casts(on: bool) {
    PROBE_TILE_CASTS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn probing_tile_casts() -> bool {
    PROBE_TILE_CASTS.load(std::sync::atomic::Ordering::Relaxed)
}

/// What an element-wise op on BF16 operands makes of an F32 kind's result, and a product asked
/// for a BF16 result (`Session::matmul_dram_as`), for gates only (`step270_native_bf16`): `Bf16` (the default, and the only form outside a gate);
/// `Bf16AsFp32`, rounded and packed as FP32, the simulator's form since ttsim refuses the BF16
/// pack (`PACR` mode 0x105); and the negative controls `Fp32` (not rounded) and `Bf16Unrounded`
/// (packed as BF16 without the quantize, which the packer truncates).
#[doc(hidden)]
pub fn probe_bf16_result(out: crate::sfpu::kernel::Out) {
    use crate::sfpu::kernel::Out;
    let v = match out {
        Out::Bf16 => 0,
        Out::Bf16AsFp32 => 1,
        Out::Fp32 => 2,
        Out::Bf16Unrounded => 3,
    };
    PROBE_BF16_RESULT.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// Element-wise `a (op) b` -- or `a (op) scalar`, or a ternary op's `c` --
/// with everything in GDDR, on the SFPU: each run of tiles a job of three steps -- the
/// mover gathers the run's operands into L1 (`record::READ_RUN`), the
/// resident roles run the SFPU kernel over them (`crate::sfpu::kernel`), the
/// mover scatters the outputs (`record::WRITE_RUN`). `None` when the op has no
/// SFPU program.
///
/// The roles' programs are memoised by op, scalar and run length, so a
/// model's repeated ops reuse them, and so does the program cache.
#[allow(clippy::too_many_arguments)]
pub fn sfpu_eltwise(
    alloc: &mut DramAlloc,
    op: Eltwise,
    a: &DramTensor,
    b: Option<&DramTensor>,
    c: Option<&DramTensor>,
    units: usize,
    overlap: Overlap,
    twin: Option<&DramTensor>,
) -> Result<Option<Work>> {
    sfpu_eltwise_as(alloc, op, a, b, c, units, overlap, twin, None)
}

/// [`sfpu_eltwise`] with its result's element type asked for ([`eltwise_formats_as`]).
#[allow(clippy::too_many_arguments)]
pub fn sfpu_eltwise_as(
    alloc: &mut DramAlloc,
    op: Eltwise,
    a: &DramTensor,
    b: Option<&DramTensor>,
    c: Option<&DramTensor>,
    units: usize,
    overlap: Overlap,
    twin: Option<&DramTensor>,
    out: Option<Elem>,
) -> Result<Option<Work>> {
    let (kind, bcast) = broadcast_of(op, a, b)?;
    if crate::sfpu::integer::operation(kind).is_some_and(|(op, _)| op == 15 || op == 16) {
        if out.is_some_and(|e| e != output_elem(kind)) {
            return Err(TensorError::Shape(
                "integer division makes its own type alone".into(),
            ));
        }
        return sfpu_divide(alloc, Eltwise { kind, ..op }, a, b, bcast).map(Some);
    }
    match crate::tile_op::eltwise_as(
        op,
        BlockOperand::whole(a),
        b.map(BlockOperand::whole),
        c.map(BlockOperand::whole),
        twin,
        out,
    )? {
        Some(mut tile_op) => tile_op.build(alloc, units, overlap).map(Some),
        None => Ok(None),
    }
}

/// A product's jobs (`c` one tile row, `[1, n]`) also writing `c`'s packed twin
/// ([`packed_twin_writes`]): after each list's [`record::SCATTER`] of `c`'s one tile row from
/// slots a tile apart, the writes of those tiles' data rows, on the same writer from the same
/// slots. Only if those scatters cover every one of `c`'s tile columns; `false`, and the jobs
/// untouched, otherwise (the twin is then not `c`'s).
pub(crate) fn twin_one_row_scatters(jobs: &mut [Job], c: &DramTensor, twin: &DramTensor) -> bool {
    let enc = c.tensor_ref().encode();
    let nt = c.grid()[1];
    // `c`'s one-row scatters in `entries`: (index, slot of the first tile, first column, columns).
    let scatters = |entries: &[[u32; 8]]| -> Vec<(usize, u64, usize, usize)> {
        (0..entries.len())
            .filter(|&i| {
                entries[i][0] == record::SCATTER
                    && entries.get(i + 1) == Some(&enc[0])
                    && entries.get(i + 2) == Some(&enc[1])
            })
            .filter_map(|i| {
                let [_, at, stride, i0, rows, j0, cols, _] = entries[i].map(|w| w as usize);
                (i0 == 0
                    && rows == 1
                    && stride as u64 == TILE_SLOT
                    && at as u64 >= TILE_DATA
                    && j0 + cols <= nt)
                    .then_some((i, at as u64, j0, cols))
            })
            .collect()
    };
    let mut covered = vec![false; nt];
    for job in jobs.iter() {
        for step in job {
            if let Step::List { entries, .. } = step {
                for (_, _, j0, cols) in scatters(entries) {
                    covered[j0..j0 + cols].iter_mut().for_each(|c| *c = true);
                }
            }
        }
    }
    if !covered.iter().all(|&c| c) {
        return false;
    }
    for job in jobs.iter_mut() {
        for step in job.iter_mut() {
            let Step::List { entries, .. } = step else {
                continue;
            };
            // From the last, so the earlier indices stay put.
            // A product's `out_at` is its first output's datums, a slot's `TILE_DATA` in.
            for (i, at, j0, cols) in scatters(entries).into_iter().rev() {
                let writes = packed_twin_writes(twin, j0, cols, at - TILE_DATA);
                entries.splice(i + 3..i + 3, writes);
            }
        }
    }
    true
}

/// A one-tile-row product's jobs, built to write `c` (`[rows <= 32, n]`, a stand-in whose tiles
/// are never written), made to write `whole`'s tile columns `runs` instead (`(first tile column,
/// tiles)` of `whole`, in the product's column order): the product's tile column `j` goes to
/// the run holding it, counted over the runs end to end ([`Session::matmul_dram_into_runs`]).
/// Each [`record::SCATTER`] of `c` is cut where its columns cross from one run to the next,
/// each piece naming `whole` at its own columns from its own slots; each reload of a partial
/// ([`record::READ_RUN`] of `c`, a K-blocked product's) is mapped alike. Nothing an output
/// column computes changes: its `K` chain is its own whichever columns share the product.
/// Refused by name where a record names `c` in any other way, where a scatter is not one tile
/// row, or where the scatters leave one of `c`'s columns unwritten.
///
/// [`Session::matmul_dram_into_runs`]: crate::session::Session::matmul_dram_into_runs
pub(crate) fn scatter_one_row_into_runs(
    jobs: &mut [Job],
    c: &DramTensor,
    whole: &DramTensor,
    runs: &[(usize, usize)],
) -> Result<()> {
    let enc = c.tensor_ref().encode();
    let to = whole.tensor_ref().encode();
    let nt = c.grid()[1];
    if runs.iter().map(|r| r.1).sum::<usize>() != nt || c.grid()[0] != 1 {
        return Err(TensorError::Shape(format!(
            "a product's {nt} tile columns into runs {runs:?} of tile columns"
        )));
    }
    // `c`'s tile columns `j0..j0 + cols` as pieces: (offset in the range, whole's column, tiles).
    let pieces = |j0: usize, cols: usize| -> Vec<(usize, usize, usize)> {
        let mut out = Vec::new();
        let mut at = 0;
        for &(first, tiles) in runs {
            let (lo, hi) = (j0.max(at), (j0 + cols).min(at + tiles));
            if lo < hi {
                out.push((lo - j0, first + lo - at, hi - lo));
            }
            at += tiles;
        }
        out
    };
    let names_c =
        |e: &[[u32; 8]], i: usize| e.get(i + 1) == Some(&enc[0]) && e.get(i + 2) == Some(&enc[1]);
    let mut covered = vec![false; nt];
    for job in jobs.iter_mut() {
        for step in job.iter_mut() {
            let Step::List { entries, .. } = step else {
                continue;
            };
            let mut out = Vec::with_capacity(entries.len());
            let mut i = 0;
            while i < entries.len() {
                let h = entries[i];
                if !names_c(entries, i) {
                    out.push(h);
                    i += 1;
                    continue;
                }
                match h[0] {
                    record::SCATTER => {
                        let [_, at, stride, i0, rows, j0, cols, _] = h.map(|w| w as usize);
                        if i0 != 0 || rows != 1 || j0 + cols > nt {
                            return Err(TensorError::Shape(format!(
                                "a product into runs of columns scatters tile rows {i0}..{} \
                                 and columns {j0}..{} of a one-tile-row result of {nt}",
                                i0 + rows,
                                j0 + cols
                            )));
                        }
                        covered[j0..j0 + cols].iter_mut().for_each(|c| *c = true);
                        for (o, g, n) in pieces(j0, cols) {
                            out.push([
                                record::SCATTER,
                                (at + o * stride) as u32,
                                stride as u32,
                                0,
                                1,
                                g as u32,
                                n as u32,
                                0,
                            ]);
                            out.extend(to);
                        }
                    }
                    record::READ_RUN if h[4] == 0 && h[6] == 0 => {
                        let [_, first, count, at, ..] = h.map(|w| w as usize);
                        if first + count > nt {
                            return Err(TensorError::Shape(format!(
                                "a product into runs of columns reloads tiles {first}..{} of {nt}",
                                first + count
                            )));
                        }
                        for (o, g, n) in pieces(first, count) {
                            let slot = (at as u64 + o as u64 * TILE_SLOT) as u32;
                            out.push([record::READ_RUN, g as u32, n as u32, slot, 0, h[5], 0, 0]);
                            out.extend(to);
                        }
                    }
                    other => {
                        return Err(TensorError::Shape(format!(
                            "a product into runs of columns: its record {other:#x} names its \
                             result, which only its scatters and reloads may"
                        )))
                    }
                }
                i += 3;
            }
            *entries = out;
        }
    }
    match covered.iter().position(|&c| !c) {
        Some(j) => Err(TensorError::Shape(format!(
            "a product into runs of columns leaves its tile column {j} unwritten"
        ))),
        None => Ok(()),
    }
}

/// The writes that put one-row tiles' data rows, packed, into `twin` (`[K / 32, 32]`, as
/// [`pack_row`] lays them out): output tiles `first..first + count`, each in the slot after the
/// last from `at` with its data in row 0, two face-row writes a tile on the writer -- 64 bytes
/// for an FP32 twin, 32 for a BF16 one (a BF16 result's tiles are packed as BF16, their faces
/// 512 bytes apart; roadmap W1).
pub fn packed_twin_writes(twin: &DramTensor, first: usize, count: usize, at: u64) -> Vec<[u32; 8]> {
    use tt_isa::dm::op;
    let row = packed_row_bytes(twin.format());
    let face = 16 * row;
    // The negative control's shift: the face row after the data row.
    let shift = match PROBE_TWIN_ROW_SHIFT.load(std::sync::atomic::Ordering::Relaxed) {
        true => row,
        false => 0,
    };
    (0..count)
        .flat_map(|n| {
            let (kk, slot) = (first + n, at + shift + n as u64 * TILE_SLOT);
            let (dst, r) = (twin.tile(kk / 32, 0), (kk % 32) as u64);
            (0..2u64).map(move |half| {
                [
                    op::WRITE,
                    dst.channel().index() as u32,
                    0,
                    (dst.offset() + TILE_DATA + (2 * (r / 16) + half) * face + (r % 16) * row)
                        as u32,
                    (slot + TILE_DATA + half * face) as u32,
                    row as u32,
                    0,
                    0,
                ]
            })
        })
        .collect()
}

/// One operand of [`sfpu_eltwise_blocks`]: the `dims` block of `tensor` whose
/// top-left element is `at`, read where it lies ([`block_fits`]: on tile
/// boundaries, ragged only at the tensor's own edge) -- a gate's columns of a
/// fused projection, a head's columns of `q`.
#[derive(Copy, Clone, Debug)]
pub struct BlockOperand<'a> {
    pub tensor: &'a DramTensor,
    pub at: [usize; 2],
    pub dims: [usize; 2],
}

impl<'a> BlockOperand<'a> {
    /// All of `t`.
    pub fn whole(t: &'a DramTensor) -> Self {
        BlockOperand {
            tensor: t,
            at: [0, 0],
            dims: [t.rows, t.cols],
        }
    }

    /// The block as a tensor of its own for what reads only its shape, type
    /// and padding (`broadcast_of`, `OpPadding::produces`): never for its
    /// slots, whose row stride is the parent's. Its padding is the parent's
    /// where the block is ragged (only ever at the parent's edge), and none
    /// where it is whole tiles.
    pub fn shape_only(&self) -> DramTensor {
        let t = DramTensor {
            rows: self.dims[0],
            cols: self.dims[1],
            elem: self.tensor.elem,
            placement: Placement {
                owned: false,
                ..self.tensor.placement.clone()
            },
            pad: std::cell::Cell::new(self.tensor.pad()),
        };
        t.set_pad(self.tensor.pad());
        t
    }

    pub(crate) fn tensor_ref(&self, what: &str) -> Result<TensorRef> {
        block_ref(self.tensor, self.at, self.dims, what)
    }
}

/// The rows of each tile an element-wise op on a tensor of `rows` rows computes
/// ([`crate::sfpu::ops::code_for_rows`]): a single tile row's own rows (a decode step's `[1, W]`
/// activation is one of 32) where [`crate::sfpu::ops::row_limited_at`], else 32. Below 32 the
/// output's padding rows are whatever `Dst` held: `Pad::Undefined`.
pub fn eltwise_rows(kind: u32, rows: usize) -> u32 {
    if rows < 32 && crate::sfpu::ops::row_limited_at(kind, rows as u32) {
        rows as u32
    } else {
        32
    }
}

/// Checked full-width integer division. The packer publishes canonical
/// domain flags; NC validates them before scattering, without host reads.
fn sfpu_divide(
    alloc: &mut DramAlloc,
    op: Eltwise,
    a: &DramTensor,
    b: Option<&DramTensor>,
    bcast: crate::sfpu::ops::Broadcast,
) -> Result<Work> {
    use crate::sfpu::{
        kernel,
        ops::{self, Broadcast},
    };
    use tt_isa::dm::op as mover;
    if bcast == Broadcast::Block {
        return Err(TensorError::Shape(format!(
            "integer division {:#x} by a block of rows repeated: not implemented",
            op.kind
        )));
    }
    // Reserve C as an independent status buffer through Requirements. The
    // actual unary/binary role signature never gathers or unpacks a C input.
    let layout = kernel::plan_layout(1, kernel::Operands::Ternary)
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (operands, code) = ops::code2(op.kind, [op.scalar, op.scalar2]).expect("integer division");
    let (roles, loops) =
        kernel::roles_code_validated(&layout, operands, &code, true, kernel::Formats::FP32);
    let roles = Arc::new(roles);
    let loops = Arc::new(loops);
    let out = DramTensor::alloc_elem(alloc, a.rows, a.cols, Elem::I32)?;
    let [rt, ct] = a.grid();
    let ra = a.tensor_ref().encode();
    let rb = b.map(|t| t.tensor_ref().encode());
    let ro = out.tensor_ref().encode();
    let b_at = layout.b_at.expect("divisor operand");
    let flags_at = layout.c_at.expect("declared domain status slots");
    let mut jobs = Vec::new();
    for tile in 0..rt * ct {
        let read = |at: u64, flags: u32, reference: [[u32; 8]; 2]| {
            vec![
                [
                    record::READ_RUN,
                    tile as u32,
                    1,
                    at as u32,
                    flags,
                    ct as u32,
                    0,
                    0,
                ],
                reference[0],
                reference[1],
            ]
        };
        let mut gather = read(layout.a_at, 0, ra);
        if let Some(rb) = rb {
            let flags = match bcast {
                Broadcast::None | Broadcast::Block => 0,
                Broadcast::Row => 1,
                Broadcast::Col => 2,
            };
            gather.extend(read(b_at, flags, rb));
            if bcast == Broadcast::Row {
                // Materialize this one row within its local tile so the
                // long divide body can use the runner's compact row loop.
                for row in 1..32 {
                    for col in [0, 16] {
                        gather.push([
                            mover::COPY_WORDS,
                            (b_at + TILE_DATA + tt_isa::dm::face_index(0, col) as u64 * 4) as u32,
                            (b_at + TILE_DATA + tt_isa::dm::face_index(row, col) as u64 * 4) as u32,
                            16,
                            4,
                            4,
                            0,
                            0,
                        ]);
                    }
                }
            }
        }
        jobs.push(vec![
            Step::List {
                what: "integer division gather",
                entries: gather,
            },
            Step::Kernel {
                roles: roles.clone(),
                init: layout.init.clone(),
                mop: Box::new([None; 3]),
                loops: loops.clone(),
                half: None,
            },
            Step::List {
                what: "checked integer division scatter",
                entries: vec![
                    [
                        mover::CHECK_FLAGS,
                        flags_at as u32,
                        (a.rows - tile / ct * 32).min(32) as u32,
                        (a.cols - tile % ct * 32).min(32) as u32,
                        0,
                        0,
                        0,
                        0,
                    ],
                    [
                        record::WRITE_RUN,
                        tile as u32,
                        1,
                        layout.out_at as u32,
                        0,
                        0,
                        0,
                        0,
                    ],
                    ro[0],
                    ro[1],
                ],
            },
        ]);
    }
    out.set_pad(Pad::Undefined);
    let desc = crate::graph::OpDesc::new("integer divide", [a].into_iter().chain(b), [&out]);
    Ok(Work { out, jobs, desc })
}

pub(crate) type SfpuPrograms = (
    crate::sfpu::kernel::Layout,
    Arc<[Vec<Instruction>; 3]>,
    Arc<[Vec<crate::code::Loop>; 3]>,
);

/// Materialize shape/index constants from descriptor immediates. This is
/// deliberately separate from tensor upload: traces replay the same metadata
/// without a host data write, and movers only fill/copy raw words.
pub(crate) fn metadata(
    alloc: &mut DramAlloc,
    bits: &[u32],
    dims: [usize; 2],
    elem: Elem,
) -> Result<Work> {
    use tt_isa::dm::{fill, op};
    let [rows, cols] = dims;
    if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(bits.len()) {
        return Err(TensorError::Shape("invalid metadata dimensions".into()));
    }
    let mut req = crate::l1::Requirements::new(1);
    let dst = req.scratch("metadata destination", TILE_SLOT, 64, 0..1);
    let constant = req.scratch("metadata immediate", TILE_SLOT, 64, 0..1);
    let plan = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (dst, constant) = (plan.addr(dst), plan.addr(constant));
    let out = DramTensor::alloc_elem(alloc, rows, cols, elem)?;
    let mut jobs = Vec::new();
    let mut rereads = false;
    let ct = cols.div_ceil(32);
    for tile in 0..out.placement.tiles() {
        let mut positions = Vec::new();
        for r in 0..32.min(rows - tile / ct * 32) {
            for c in 0..32.min(cols - tile % ct * 32) {
                positions.push((
                    bits[(tile / ct * 32 + r) * cols + tile % ct * 32 + c],
                    tt_isa::dm::face_index(r, c),
                ));
            }
        }
        positions.sort_unstable();
        let mut batches = Vec::new();
        let range = out.tile(tile / ct, tile % ct);
        let mut next = 0;
        while next < positions.len() {
            let mut read = Vec::new();
            if batches.is_empty() {
                read.extend([
                    [op::FILL, 0, fill::param(1, 1), constant as u32, 0, 0, 0, 0],
                    [
                        op::COPY_WORDS,
                        (constant + TILE_DATA + 4) as u32,
                        (dst + TILE_DATA) as u32,
                        1024,
                        0,
                        4,
                        0,
                        0,
                    ],
                ]);
            } else {
                read.push([
                    op::READ,
                    range.channel().index() as u32,
                    0,
                    range.offset() as u32,
                    dst as u32,
                    TILE_SLOT as u32,
                    0,
                    0,
                ]);
            }
            let mut prior = None;
            let mut taken = 0;
            // Up to 200 words a batch, fewer when each needs its own fill: a word costs two
            // entries unless it repeats the one before, and a side must fit a packet
            // ([`TRANSFER_SIDE_MAX`]); the word count alone cannot bound it.
            while taken < 200 && next + taken < positions.len() {
                let (value, index) = positions[next + taken];
                let fresh = prior != Some(value);
                if read.len() + 1 + usize::from(fresh) > TRANSFER_SIDE_MAX {
                    break;
                }
                if fresh {
                    read.push([
                        op::FILL,
                        value,
                        fill::param(1, 1),
                        constant as u32,
                        0,
                        0,
                        0,
                        0,
                    ]);
                    prior = Some(value);
                }
                read.push([
                    op::COPY_WORDS,
                    (constant + TILE_DATA + 4) as u32,
                    (dst + TILE_DATA + index as u64 * 4) as u32,
                    1,
                    0,
                    4,
                    0,
                    0,
                ]);
                taken += 1;
            }
            next += taken;
            batches.push(TransferBatch {
                read,
                write: vec![[
                    op::WRITE,
                    range.channel().index() as u32,
                    0,
                    (range.offset() + TILE_DATA) as u32,
                    (dst + TILE_DATA) as u32,
                    4096,
                    0,
                    0,
                ]],
            });
        }
        rereads |= batches.len() > 1;
        jobs.push(vec![Step::Transfer {
            what: "resident metadata",
            depth: 1,
            batches,
        }]);
    }
    out.set_pad(Pad::Zero);
    let desc = match rereads {
        // A tile of more than one batch reads back what the batch before wrote.
        true => crate::graph::OpDesc::new("metadata", [&out], [&out]),
        false => crate::graph::OpDesc::new("metadata", [], [&out]),
    };
    Ok(Work { out, jobs, desc })
}

#[cfg(test)]
pub(crate) fn sfpu_group_for_tests(
    kind: u32,
    scalar: f32,
    operands: crate::sfpu::kernel::Operands,
) -> usize {
    let bcast = if kind == crate::kind::ADD_ROW {
        crate::sfpu::ops::Broadcast::Row
    } else {
        crate::sfpu::ops::Broadcast::None
    };
    let kind = if kind == crate::kind::ADD_ROW {
        crate::kind::ADD
    } else {
        kind
    };
    sfpu_group(
        Eltwise {
            scalar2: 0.0,
            kind,
            scalar,
        },
        bcast,
        operands,
        false,
        crate::sfpu::kernel::Formats::FP32,
    )
}

/// `half`: in half the arena, for a pipelined run.
pub(crate) fn sfpu_group(
    op: Eltwise,
    bcast: crate::sfpu::ops::Broadcast,
    operands: crate::sfpu::kernel::Operands,
    half: bool,
    formats: crate::sfpu::kernel::Formats,
) -> usize {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    // Measuring builds the op's role programs twice over: once per op kind,
    // scalar, broadcast and formats, not once per op.
    // By the arena's end too (`crate::l1::arena`): a group is sized from it.
    type Key = (
        u32,
        u32,
        u32,
        crate::sfpu::ops::Broadcast,
        bool,
        crate::sfpu::kernel::Formats,
        u64,
    );
    type Memo = Mutex<HashMap<Key, usize>>;
    static MEMO: OnceLock<Memo> = OnceLock::new();
    let key = (
        op.kind,
        op.scalar.to_bits(),
        op.scalar2.to_bits(),
        bcast,
        half,
        formats,
        crate::l1::arena().end,
    );
    let memo = MEMO.get_or_init(Default::default);
    if let Some(&g) = memo.lock().unwrap_or_else(|p| p.into_inner()).get(&key) {
        return g;
    }
    let g = measure_sfpu_group(op, bcast, operands, half, formats);
    memo.lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(key, g);
    g
}

fn measure_sfpu_group(
    op: Eltwise,
    bcast: crate::sfpu::ops::Broadcast,
    operands: crate::sfpu::kernel::Operands,
    half: bool,
    formats: crate::sfpu::kernel::Formats,
) -> usize {
    const GROUP: usize = 64;
    // The programs' lengths, which do not depend on where the layout sits: measured in the whole of
    // `DATA`, whatever the arena, and not noted as the op's.
    let lens = |n: usize| -> [usize; 3] {
        let layout = crate::l1::unnoted(|| {
            crate::sfpu::kernel::plan_layout_in(n, operands, tt_isa::l1::DATA)
        })
        .expect("two tiles always fit DATA");
        let (_, math) = crate::sfpu::ops::code_for_rows_as(
            op.kind,
            [op.scalar, op.scalar2],
            bcast,
            32,
            formats.out.quantized(),
        )
        .expect("checked by the caller");
        crate::sfpu::kernel::roles_code_as(&layout, operands, &math, formats)
            .0
            .map(|p| p.len())
    };
    // Two tiles and three: a run of two or more repeats one tile's block
    // (`sfpu::kernel::roles_looped`), so nothing grows a tile, and the bound is
    // only the arena's; a role that did grow is bounded by its slot.
    let (two, three) = (lens(2), lens(3));
    let max = tt_isa::mailbox::PROGRAM_MAX as usize;
    let by_program = (0..3)
        .map(|r| {
            let per = three[r].saturating_sub(two[r]);
            let fixed = two[r].saturating_sub(2 * per);
            assert!(fixed < max, "a run's fixed program exceeds its slot");
            (max - fixed).checked_div(per).unwrap_or(usize::MAX)
        })
        .min()
        .unwrap();
    let arena = if half {
        crate::matmul::half()
    } else {
        crate::l1::arena().len()
    };
    GROUP
        .min(crate::sfpu::kernel::max_tiles_in(operands, arena))
        .min(by_program)
        .max(1)
}

/// One run's layout and role programs over the L1 it was given (`l1`, `tile_op::allocate`),
/// memoised by op, scalar, length and `half` (the half of the arena a pipelined run is staged in;
/// `None` for the whole arena), which with the arena's end fix where it was placed; `b_once`: a
/// column's one tile of `B` held for the whole run ([`row_runs`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn sfpu_programs(
    op: Eltwise,
    bcast: crate::sfpu::ops::Broadcast,
    operands: crate::sfpu::kernel::Operands,
    len: usize,
    half: Option<u8>,
    rows: u32,
    b_once: bool,
    formats: crate::sfpu::kernel::Formats,
    l1: &crate::l1::Placed,
) -> Result<SfpuPrograms> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    type Key = (
        u32,
        u32,
        u32,
        crate::sfpu::ops::Broadcast,
        usize,
        Option<u8>,
        u32,
        bool,
        crate::sfpu::kernel::Formats,
        u64,
    );
    type Memo = Mutex<HashMap<Key, SfpuPrograms>>;
    static MEMO: OnceLock<Memo> = OnceLock::new();
    // The programs name the layout's addresses, planned in the arena (`crate::l1::arena`).
    let key = (
        op.kind,
        op.scalar.to_bits(),
        op.scalar2.to_bits(),
        bcast,
        len,
        half,
        rows,
        b_once,
        formats,
        crate::l1::arena().end,
    );
    let memo = MEMO.get_or_init(Default::default);
    if let Some(p) = memo.lock().unwrap_or_else(|p| p.into_inner()).get(&key) {
        return Ok(p.clone());
    }
    // `B` held once uses the first of its slots.
    let layout = crate::sfpu::kernel::Layout {
        b_once,
        b_per: None,
        ..crate::sfpu::kernel::Layout::placed(len, operands, l1)
    };
    let (_, math) = crate::sfpu::ops::code_for_rows_as(
        op.kind,
        [op.scalar, op.scalar2],
        bcast,
        rows,
        formats.out.quantized(),
    )
    .expect("checked by the caller");
    let (roles, loops) = crate::sfpu::kernel::roles_code_as(&layout, operands, &math, formats);
    let p = (layout, Arc::new(roles), Arc::new(loops));
    memo.lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(key, p.clone());
    Ok(p)
}

/// `a` reduced over `axis` by `op` on the SFPU (`crate::sfpu::reduce`):
/// `[rows, 1]` over columns, `[1, cols]` over rows. Each run of output tiles is
/// a job: the mover gathers their lines of input tiles (column-major for a
/// reduction over rows), the kernel accumulates and folds them, the mover
/// writes the outputs.
pub fn sfpu_reduce(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    op: crate::sfpu::reduce::ReduceOp,
    axis: crate::sfpu::reduce::Axis,
    units: usize,
    overlap: Overlap,
) -> Result<Work> {
    sfpu_reduce_then(alloc, a, op, axis, units, overlap, None)
}

/// [`sfpu_reduce`] with `then`'s exact unary kind applied to the result before the pack
/// ([`ReduceThen`]): bit for bit the kind run on the stored result. A softmax's
/// `clamp_min(max(x))` and `clamp_min(sum(e))` are each one op so. Refused for a reduction too
/// long for one tile's programs (the chunked form has no finish to add to).
pub fn sfpu_reduce_then(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    op: crate::sfpu::reduce::ReduceOp,
    axis: crate::sfpu::reduce::Axis,
    units: usize,
    overlap: Overlap,
    then: ReduceThen,
) -> Result<Work> {
    crate::tile_op::reduce(a, op, axis, then)?.build(alloc, units, overlap)
}

/// Most tile rows whose too-long reduction over columns is split over units
/// ([`reduce_splits`]). More rows than this are jobs enough for a card as they are; the choice is
/// the shape's, not the card's, because a split sum's order is part of its result.
pub const SPLIT_ROWS: usize = 8;

/// Whether a `[rows, cols]` reduction over its columns is split ([`reduce_split_partials`]): too
/// long for one run ([`reduce_then_fits`]), so one unit a tile row folds it chunk after chunk,
/// and of at most [`SPLIT_ROWS`] tile rows, its partials then one run that takes `then`.
pub fn reduce_splits(
    op: crate::sfpu::reduce::ReduceOp,
    [rows, cols]: [usize; 2],
    then: ReduceThen,
) -> bool {
    use crate::sfpu::reduce::{Axis, ROW_CHUNK};
    (1..=SPLIT_ROWS).contains(&rows.div_ceil(32))
        && !reduce_then_fits(op, Axis::Cols, [rows, cols], None)
        && reduce_then_fits(
            op,
            Axis::Cols,
            [rows, 32 * cols.div_ceil(32 * ROW_CHUNK)],
            then,
        )
}

/// The first half of a split reduction over `a`'s columns (`Session::reduce_in`): each
/// [`ROW_CHUNK`](crate::sfpu::reduce::ROW_CHUNK) tiles of a tile row accumulated by a job of its
/// own, the unfolded accumulator a tile of the `[rows, 32 chunks]` result. Reduced over its
/// columns in turn, that is the row's reduction (`sfpu::reduce::reference_split`). The programs
/// are a chunked reduction's first chunk's ([`Combine::GddrPartials`]); the chunks are the
/// contract's, whatever the units.
///
/// [`Combine::GddrPartials`]: crate::tile_op::Combine::GddrPartials
pub fn reduce_split_partials(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    op: crate::sfpu::reduce::ReduceOp,
) -> Result<Work> {
    use crate::sfpu::reduce::{continuation_roles, plan_chunk_layout, Axis, ROW_CHUNK};
    a.expect("a split reduction", op.elem())?;
    let [rt, ct] = a.grid();
    let chunks = ct.div_ceil(ROW_CHUNK);
    let c = plan_chunk_layout(1).map_err(|e| TensorError::Shape(e.to_string()))?;
    // Two programs at most: a whole chunk's, and the last's.
    let last = ct - (chunks - 1) * ROW_CHUNK;
    let valid = match a.cols % 32 {
        0 => 32,
        v => v as u32,
    };
    let code = |tiles: usize, valid: u32| {
        let (roles, loops) = continuation_roles(&c, op, Axis::Cols, false, tiles, valid, false);
        (Arc::new(roles), Arc::new(loops))
    };
    let tail = code(last, valid);
    let whole = match (last, valid) {
        (ROW_CHUNK, 32) => tail.clone(),
        _ => code(ROW_CHUNK, 32),
    };
    let out = DramTensor::alloc_elem(alloc, a.rows, 32 * chunks, op.elem())?;
    let (ra, ro) = (a.tensor_ref().encode(), out.tensor_ref().encode());
    let mut jobs = Vec::with_capacity(rt * chunks);
    for row in 0..rt {
        for chunk in 0..chunks {
            let (tiles, (roles, loops)) = match chunk + 1 == chunks {
                true => (last, tail.clone()),
                false => (ROW_CHUNK, whole.clone()),
            };
            let first = row * ct + chunk * ROW_CHUNK;
            let run = |op: u32, first: usize, tiles: usize, at: u64, ct: usize| {
                [
                    op,
                    first as u32,
                    tiles as u32,
                    at as u32,
                    0,
                    ct as u32,
                    0,
                    0,
                ]
            };
            jobs.push(vec![
                Step::List {
                    what: "reduce partial gather",
                    entries: vec![
                        run(record::READ_RUN, first, tiles, c.layout.in_at, ct),
                        ra[0],
                        ra[1],
                    ],
                },
                Step::Kernel {
                    roles,
                    init: c.layout.init.clone(),
                    mop: Box::new([None; 3]),
                    loops,
                    half: None,
                },
                Step::List {
                    what: "reduce partial scatter",
                    entries: vec![
                        run(
                            record::WRITE_RUN,
                            row * chunks + chunk,
                            1,
                            c.layout.out_at,
                            0,
                        ),
                        ro[0],
                        ro[1],
                    ],
                },
            ]);
        }
    }
    let desc = crate::graph::OpDesc::new("reduce_partials", [a], [&out]);
    Ok(Work { out, jobs, desc })
}

/// Each row's `sqrt(mean(a a) + eps)` over its columns, `[rows, 1]`, on the SFPU
/// (`crate::sfpu::norm`): bit for bit `MUL(a, a)`, the sum over columns, `MUL_SCALAR(1/cols)`,
/// `ADD_SCALAR(eps)` and `SQRT`, with no tensor between them. A reduction's kernel, one job a
/// tile row: the mover reads the row, the kernel sums its squares and takes the statistic, the
/// mover writes the column. A row longer than one job takes (`sfpu::norm::fits`) is refused.
pub fn sfpu_rms(alloc: &mut DramAlloc, a: &DramTensor, eps: f32) -> Result<Work> {
    sfpu_row_statistic(alloc, a, crate::sfpu::norm::Statistic::Rms { eps })
}

/// [`sfpu_rms`] of any statistic of a row's sum of squares (`crate::sfpu::norm::Statistic`): an
/// L2 clip's factor as well as RMSNorm's statistic, `[rows, 1]`.
pub fn sfpu_row_statistic(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    stat: crate::sfpu::norm::Statistic,
) -> Result<Work> {
    use crate::sfpu::{norm, reduce};
    a.expect("a row statistic", Elem::F32)?;
    if !norm::fits(a.cols) {
        return Err(TensorError::Shape(format!(
            "a row of {} columns does not fit one row statistic job",
            a.cols
        )));
    }
    let [rt, per] = a.grid();
    let layout = reduce::plan_layout(1, per).map_err(|e| TensorError::Shape(e.to_string()))?;
    let (whole, last) = row_statistic_roles(a, stat, &layout);
    let out = DramTensor::alloc_elem(alloc, a.rows, 1, Elem::F32)?;
    let (ra, ro) = (a.tensor_ref(), out.tensor_ref());
    let jobs = (0..rt)
        .map(|k| {
            // As a reduction over columns gathers and scatters a run of one output. Whole
            // tiles even for a decode row: reading only its rows (`1024 + 64 r` bytes a tile)
            // measured slower, 21.0 us a 2048-wide row against 19.2 (`docs/learnings/performance-log.md`).
            let gather = [
                [
                    record::READ_RUN,
                    (k * per) as u32,
                    per as u32,
                    layout.in_at as u32,
                    0,
                    per as u32,
                    0,
                    0,
                ],
                ra.encode()[0],
                ra.encode()[1],
            ];
            let scatter = [
                [
                    record::WRITE_RUN,
                    k as u32,
                    1,
                    layout.out_at as u32,
                    0,
                    0,
                    0,
                    0,
                ],
                ro.encode()[0],
                ro.encode()[1],
            ];
            vec![
                Step::List {
                    what: "rms gather",
                    entries: gather.to_vec(),
                },
                Step::Kernel {
                    roles: match &whole {
                        Some(w) if k + 1 < rt => w.0.clone(),
                        _ => last.0.clone(),
                    },
                    init: layout.init.clone(),
                    mop: Box::new([None; 3]),
                    loops: match &whole {
                        Some(w) if k + 1 < rt => w.1.clone(),
                        _ => last.1.clone(),
                    },
                    half: None,
                },
                Step::List {
                    what: "rms scatter",
                    entries: scatter.to_vec(),
                },
            ]
        })
        .collect();
    let desc = crate::graph::OpDesc::new("rms", [a], [&out]);
    Ok(Work { out, jobs, desc })
}

/// The first op of a split row statistic (`sfpu::norm::splits`): the squares of each
/// `sfpu::norm::PART_TILES` tiles of a tile row summed by a job of its own, `[rows, 32 parts]`, a
/// part's 32 column sums a tile. [`row_statistic_of_parts`] is the second.
pub fn row_statistic_parts(alloc: &mut DramAlloc, a: &DramTensor) -> Result<Work> {
    use crate::sfpu::norm;
    a.expect("a split row statistic", Elem::F32)?;
    if !norm::splits(a.cols) {
        return Err(TensorError::Shape(format!(
            "a row of {} columns does not split into parts of {} tiles",
            a.cols,
            norm::PART_TILES
        )));
    }
    let [rt, per] = a.grid();
    let parts = per.div_ceil(norm::PART_TILES);
    let out = DramTensor::alloc_elem(alloc, a.rows, 32 * parts, Elem::F32)?;
    let runs: Vec<[usize; 3]> = (0..rt * parts)
        .map(|j| {
            let (row, first) = (j / parts, j % parts * norm::PART_TILES);
            [row, row * per + first, norm::PART_TILES.min(per - first)]
        })
        .collect();
    let jobs = statistic_jobs(a, &out, &runs, |tiles, rows| {
        (norm::math_part(tiles, rows), Vec::new())
    })?;
    let desc = crate::graph::OpDesc::new("rms_parts", [a], [&out]);
    Ok(Work { out, jobs, desc })
}

/// The second op of a split row statistic: each row's statistic, `[rows, 1]`, over `cols` columns
/// from [`row_statistic_parts`]' sums of them.
pub fn row_statistic_of_parts(
    alloc: &mut DramAlloc,
    parts: &DramTensor,
    cols: usize,
    stat: crate::sfpu::norm::Statistic,
) -> Result<Work> {
    use crate::sfpu::norm;
    parts.expect("a split row statistic's parts", Elem::F32)?;
    let [rt, per] = parts.grid();
    if !norm::splits(cols) || per != (cols / 32).div_ceil(norm::PART_TILES) {
        return Err(TensorError::Shape(format!(
            "{per} parts of a row of {cols} columns"
        )));
    }
    let out = DramTensor::alloc_elem(alloc, parts.rows, 1, Elem::F32)?;
    let runs: Vec<[usize; 3]> = (0..rt).map(|row| [row, row * per, per]).collect();
    let jobs = statistic_jobs(parts, &out, &runs, |tiles, rows| {
        norm::math_of_parts(tiles, cols, stat, rows)
    })?;
    let desc = crate::graph::OpDesc::new("rms", [parts], [&out]);
    Ok(Work { out, jobs, desc })
}

/// A job for each of `runs` (`[tile row, first tile, tiles]` of `a`), in the order of `out`'s
/// tiles: the run read, `math(tiles, rows)`'s programs (one an input tile, then the finishing one)
/// run over it, and one tile written. The tile rows but the last hold 32 rows.
#[allow(clippy::type_complexity)]
pub(crate) fn statistic_jobs(
    a: &DramTensor,
    out: &DramTensor,
    runs: &[[usize; 3]],
    math: impl Fn(usize, u32) -> (Vec<Vec<Instruction>>, Vec<Instruction>),
) -> Result<Vec<Vec<Step>>> {
    use crate::sfpu::reduce;
    let [rt, per] = a.grid();
    let (ra, ro) = (a.tensor_ref().encode(), out.tensor_ref().encode());
    // A program a run length and rows held: four at most.
    let mut made: std::collections::BTreeMap<(usize, usize), (StatRoles, reduce::Layout)> =
        Default::default();
    let mut jobs = Vec::with_capacity(runs.len());
    for (k, &[row, first, tiles]) in runs.iter().enumerate() {
        let rows = if row + 1 < rt {
            32
        } else {
            a.rows - 32 * (rt - 1)
        };
        if let std::collections::btree_map::Entry::Vacant(e) = made.entry((tiles, rows)) {
            let layout =
                reduce::plan_layout(1, tiles).map_err(|e| TensorError::Shape(e.to_string()))?;
            let roles_for = |rows: usize| -> StatRoles {
                let (sums, fin) = math(tiles, rows as u32);
                let (roles, loops) = reduce::roles_code(&layout, &sums, &fin);
                (Arc::new(roles), Arc::new(loops))
            };
            let fits = |r: &StatRoles| {
                let max = tt_isa::mailbox::PROGRAM_MAX as usize;
                r.0.iter().all(|p| p.len() <= max)
            };
            // Unrolled over a few rows' groups the programs can outgrow a slot: the whole tile
            // row's then, which compute each row the same way ([`row_statistic_roles`]).
            let limited = roles_for(rows);
            let roles = if fits(&limited) {
                limited
            } else {
                roles_for(32)
            };
            e.insert((roles, layout));
        }
        let ((roles, loops), layout) = &made[&(tiles, rows)];
        let run = |op: u32, first: usize, tiles: usize, at: u64, ct: usize| {
            [
                op,
                first as u32,
                tiles as u32,
                at as u32,
                0,
                ct as u32,
                0,
                0,
            ]
        };
        jobs.push(vec![
            Step::List {
                what: "rms part gather",
                entries: vec![
                    run(record::READ_RUN, first, tiles, layout.in_at, per),
                    ra[0],
                    ra[1],
                ],
            },
            Step::Kernel {
                roles: roles.clone(),
                init: layout.init.clone(),
                mop: Box::new([None; 3]),
                loops: loops.clone(),
                half: None,
            },
            Step::List {
                what: "rms part scatter",
                entries: vec![run(record::WRITE_RUN, k, 1, layout.out_at, 0), ro[0], ro[1]],
            },
        ]);
    }
    Ok(jobs)
}

/// A row statistic's role programs, as a kernel step holds them, and their block repeats
/// (`sfpu::reduce::roles_code`: a program's size does not grow with the row's tiles).
type StatRoles = (Arc<[Vec<Instruction>; 3]>, Arc<[Vec<crate::code::Loop>; 3]>);

/// The role programs of a row statistic of `a` over `layout` (`sfpu::norm::math_of`): a whole tile
/// row's (`None` under 32 rows), and the last tile row's. A tile row's programs run over the row
/// groups its rows occupy: a ragged last tile row (a decode step's one row) has its own. Unrolled
/// over those row groups, its programs can outgrow a program slot (2048 columns at 18 to 31 rows;
/// the mover refuses the kernel with `PROGRAM`): there the whole tile row's, which compute each row
/// the same way.
fn row_statistic_roles(
    a: &DramTensor,
    stat: crate::sfpu::norm::Statistic,
    layout: &crate::sfpu::reduce::Layout,
) -> (Option<StatRoles>, StatRoles) {
    let valid = match a.cols % 32 {
        0 => 32,
        v => v as u32,
    };
    statistic_roles(a.rows, a.grid()[1], valid, stat, layout)
}

/// [`row_statistic_roles`] of a statistic over `per` tiles, the last one's first `valid`
/// columns, for a tensor of `rows` rows: a group's tiles of a grouped statistic.
fn statistic_roles(
    rows: usize,
    per: usize,
    valid: u32,
    stat: crate::sfpu::norm::Statistic,
    layout: &crate::sfpu::reduce::Layout,
) -> (Option<StatRoles>, StatRoles) {
    use crate::sfpu::{norm, reduce};
    let roles_for = |rows: usize| -> StatRoles {
        let (squares, fin) = norm::math_of(per, valid, stat, rows as u32);
        let (roles, loops) = reduce::roles_code(layout, &squares, &fin);
        (Arc::new(roles), Arc::new(loops))
    };
    let whole = (rows >= 32).then(|| roles_for(32));
    let fits = |(roles, _): &StatRoles| {
        roles
            .iter()
            .all(|p| p.len() <= tt_isa::mailbox::PROGRAM_MAX as usize)
    };
    let last = match rows % 32 {
        0 => whole.clone().expect("a whole tile row"),
        r => {
            let limited = roles_for(r);
            if fits(&limited) {
                limited
            } else {
                whole.clone().unwrap_or_else(|| roles_for(32))
            }
        }
    };
    (whole, last)
}

/// [`sfpu_rms`] of one row of `cols` columns (whole tiles) from its packed layout (`packed`,
/// `[cols / 32, 32]`, [`pack_row`]): one job, `cols / 1024` tiles read where the row is
/// `cols / 32` entries. The same sums in the same order (`sfpu::norm::math_packed`), so bit for
/// bit [`sfpu_rms`]'s `[1, 1]`.
pub fn sfpu_rms_packed(
    alloc: &mut DramAlloc,
    packed: &DramTensor,
    cols: usize,
    eps: f32,
) -> Result<Work> {
    use crate::sfpu::{norm, reduce};
    packed.expect("a packed RMS statistic", Elem::F32)?;
    if cols % 32 != 0 || (packed.rows, packed.cols) != (cols / 32, 32) {
        return Err(TensorError::Shape(format!(
            "[{}, {}] is not a packed row of {cols} columns",
            packed.rows, packed.cols
        )));
    }
    let [pt, _] = packed.grid();
    let layout = reduce::plan_layout(1, pt).map_err(|e| TensorError::Shape(e.to_string()))?;
    let (squares, fin) = norm::math_packed(cols, eps);
    let roles = Arc::new(reduce::roles(&layout, &squares, &fin));
    let out = DramTensor::alloc_elem(alloc, 1, 1, Elem::F32)?;
    let (rp, ro) = (packed.tensor_ref(), out.tensor_ref());
    let gather = [
        [
            record::READ_RUN,
            0,
            pt as u32,
            layout.in_at as u32,
            0,
            1,
            0,
            0,
        ],
        rp.encode()[0],
        rp.encode()[1],
    ];
    let scatter = [
        [record::WRITE_RUN, 0, 1, layout.out_at as u32, 0, 0, 0, 0],
        ro.encode()[0],
        ro.encode()[1],
    ];
    let jobs = vec![vec![
        Step::List {
            what: "rms gather",
            entries: gather.to_vec(),
        },
        Step::Kernel {
            roles,
            init: layout.init.clone(),
            mop: Box::new([None; 3]),
            loops: Default::default(),
            half: None,
        },
        Step::List {
            what: "rms scatter",
            entries: scatter.to_vec(),
        },
    ]];
    let desc = crate::graph::OpDesc::new("rms_packed", [packed], [&out]);
    Ok(Work { out, jobs, desc })
}

/// One semaphore initialisation for every kernel of `job`, where their plans agree on each
/// semaphore's starting value (the matmul's, SFPU's and reduction's do: theirs number from zero in
/// the same order). A kernel leaves every semaphore as it found it, those it never takes
/// included, so the union is each one's own. Consecutive blocks join one ownership region only
/// with equal initialisations: one region a job, not one a kernel (~3.5 us each). Where two
/// disagree, `job` is left as it is.
pub(crate) fn share_semaphore_init(job: &mut Job) {
    let mut all: Vec<crate::runtime::SemaphoreInit> = Vec::new();
    for step in job.iter() {
        if let Step::Kernel { init, .. } = step {
            for &(sem, value, max) in init {
                match all.iter().find(|(s, _, _)| *s == sem) {
                    Some(&(_, v, m)) if (v, m) != (value, max) => return,
                    Some(_) => {}
                    None => all.push((sem, value, max)),
                }
            }
        }
    }
    all.sort_by_key(|(s, _, _)| s.index());
    for step in job.iter_mut() {
        if let Step::Kernel { init, .. } = step {
            *init = all.clone();
        }
    }
}

/// `out`'s rows plus `values`' rows at the rows `indices` name, in index order, written over
/// `out` in place: Burn's `select_add` along rows (an embedding's gradient), the indices resident
/// (`[n, 1]` I32) and never read by the host. One job a group of `out`'s tile columns (no two
/// jobs touch one byte), and in it one block an index: the index's tile read, `SELECT_ROWS` of
/// `out`'s row `indices[j]` and of `values`' row `j` (`positions`, `[n, 1]` I32, holds `j`), an
/// `ADD` of the two (`kind::ADD`, the row's tiles), and `SCATTER_ROWS` of the sum back to row
/// `indices[j]`. Both records' slots are unknown to the region's footprint check, so each
/// block's gather waits for the block before to be written out and released
/// (`RELEASED`, `Release::Written`) and a row repeated reads the sum the last one wrote: each row's
/// additions are made in index order, bit for bit Flex's loop. An index outside `out`'s rows is
/// the select's `DOMAIN`.
pub(crate) fn select_add_rows_jobs(
    out: &DramTensor,
    indices: &DramTensor,
    positions: &DramTensor,
    values: &DramTensor,
    units: usize,
) -> Result<Vec<Job>> {
    use crate::sfpu::kernel::{self as sk, Operands};
    use crate::sfpu::ops::{code_for_rows, Broadcast};
    use tt_isa::dm::op;
    let n = indices.rows;
    out.expect("a select-add's table", Elem::F32)?;
    values.expect("a select-add's values", Elem::F32)?;
    indices.expect("a select-add's indices", Elem::I32)?;
    positions.expect("a select-add's positions", Elem::I32)?;
    if n == 0
        || indices.cols != 1
        || (positions.rows, positions.cols) != (n, 1)
        || (values.rows, values.cols) != (n, out.cols)
        || out.rows == 0
        || out.rows > i32::MAX as usize
        || !out.placement.owned()
    {
        return Err(TensorError::Shape(format!(
            "a select-add of [{n}, {}] indices and [{}, {}] values into an owned [{}, {}] table",
            indices.cols, values.rows, values.cols, out.rows, out.cols
        )));
    }
    let ct = out.grid()[1];
    // A block's slots: the index and position tiles, then a group's columns of `out`'s row,
    // `values`' row and their sum.
    let room = ((crate::l1::arena().len() / TILE_SLOT) as usize).saturating_sub(2) / 3;
    let width = ct
        .div_ceil(units.max(1))
        .clamp(1, room.min(SELECT_ADD_TILES));
    let base = tt_isa::l1::DATA.base;
    let (idx_at, pos_at) = (base, base + TILE_SLOT);
    let slots = width as u64 * TILE_SLOT;
    let [a_at, b_at, o_at] = [0, 1, 2].map(|k| base + 2 * TILE_SLOT + k * slots);
    if !tt_isa::l1::DATA.contains(base, 2 * TILE_SLOT + 3 * slots) {
        return Err(TensorError::Shape(
            "a select-add's slots are outside the data arena".into(),
        ));
    }
    crate::l1::note_planned_top(o_at + slots);
    let (_, add) = code_for_rows(
        crate::kind::ADD,
        [0.0, 0.0],
        Broadcast::None,
        eltwise_rows(crate::kind::ADD, 1),
    )
    .ok_or_else(|| TensorError::Shape("no ADD program".into()))?;
    let (out_ref, values_ref) = (out.tensor_ref().encode(), values.tensor_ref().encode());
    let read_tile = |range: tt_isa::dram::DramRange, at: u64, port: u32| {
        [
            op::READ,
            range.channel().index() as u32,
            port % tt_isa::dram::PORTS as u32,
            range.offset() as u32,
            at as u32,
            range.len() as u32,
            0,
            0,
        ]
    };
    let mut jobs = Vec::new();
    for g in 0..ct.div_ceil(width) {
        let (j0, j1) = (g * width, ((g + 1) * width).min(ct));
        let cols = j1 - j0;
        let planned = sk::plan_layout(cols, Operands::Binary)
            .map_err(|e| TensorError::Shape(e.to_string()))?;
        let layout = sk::Layout {
            tiles: cols,
            a_at,
            b_at: Some(b_at),
            b_once: false,
            b_per: None,
            c_at: None,
            out_at: o_at,
            sems: planned.sems,
            init: planned.init,
        };
        let (roles, loops) = sk::roles_code(&layout, Operands::Binary, &add);
        let (roles, loops) = (Arc::new(roles), Arc::new(loops));
        let mut job = Vec::new();
        for j in 0..n {
            // Index `j` is row `q` of its tile: the records read it at `(0, 0)` of the slot that
            // row starts.
            let q = (j % 32) as u64;
            let row = (q / 16 * 512 + q % 16 * 16) * 4;
            let mut gather = vec![
                read_tile(indices.tile(j / 32, 0), idx_at, 0),
                read_tile(positions.tile(j / 32, 0), pos_at, 1),
                [
                    record::SELECT_ROWS,
                    (idx_at + row) as u32,
                    1,
                    out.rows as u32,
                    j0 as u32,
                    cols as u32,
                    a_at as u32,
                    0,
                ],
            ];
            gather.extend(out_ref);
            gather.push([
                record::SELECT_ROWS,
                (pos_at + row) as u32,
                1,
                n as u32,
                j0 as u32,
                cols as u32,
                b_at as u32,
                0,
            ]);
            gather.extend(values_ref);
            let mut scatter = vec![[
                record::SCATTER_ROWS,
                (idx_at + row) as u32,
                1,
                out.rows as u32,
                j0 as u32,
                cols as u32,
                o_at as u32,
                0,
            ]];
            scatter.extend(out_ref);
            job.extend([
                Step::List {
                    what: "select-add gather",
                    entries: gather,
                },
                Step::Kernel {
                    roles: roles.clone(),
                    init: layout.init.clone(),
                    mop: Box::new([None; 3]),
                    loops: loops.clone(),
                    half: None,
                },
                Step::List {
                    what: "select-add scatter",
                    entries: scatter,
                },
            ]);
        }
        jobs.push(job);
    }
    Ok(jobs)
}

/// The most tile columns one [`select_add_rows_jobs`] job takes: as a row select's group.
const SELECT_ADD_TILES: usize = 24;

/// The most picks a row of [`combine_dense_jobs`]' picks may have: one row of an index tile.
pub const COMBINE_PICKS_MAX: usize = 32;

/// Where [`combine_dense_jobs`]' kernel holds a tile's running sum in `Dst`, and the pick it adds.
const COMBINE_SUM_ROW: u32 = crate::sfpu::kernel::A_ROW;
const COMBINE_PICK_ROW: u32 = crate::sfpu::kernel::B_ROW;

/// A [`combine_dense_jobs`] control ([`probe_combine_dense`]): negative controls for its gate.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CombineProbe {
    /// The op as built.
    Off = 0,
    /// The unpacker reads each pick's block with `Tileize_mode` off: 1,024 contiguous datums
    /// from its first, not 32 rows at the pitch.
    TileizeOff = 1,
    /// The packer packs the row-major sum as it lies (a plain pack), not in face order.
    FaceOrderOff = 2,
}

static PROBE_COMBINE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Turn a [`combine_dense_jobs`] control on, or off with [`CombineProbe::Off`]. Process-wide;
/// a gate's negative control only (**results wrong**).
#[doc(hidden)]
pub fn probe_combine_dense(p: CombineProbe) {
    PROBE_COMBINE.store(p as u8, std::sync::atomic::Ordering::SeqCst);
}

fn probing_combine() -> CombineProbe {
    match PROBE_COMBINE.load(std::sync::atomic::Ordering::SeqCst) {
        1 => CombineProbe::TileizeOff,
        2 => CombineProbe::FaceOrderOff,
        _ => CombineProbe::Off,
    }
}

/// One half of [`combine_dense_jobs`]' double-buffered staging: the picks' index tile, its
/// columns laid as rows, the picks' rows (`rows`: the first datum of pick 0's block, `TILE_DATA`
/// mod 64 as a dense slot's datums are) and the sums' output slots.
#[derive(Clone, Copy, Debug)]
struct CombineHalf {
    idx: u64,
    by_pick: u64,
    rows: u64,
    out: u64,
}

/// [`combine_dense_jobs`]' L1: two halves for blocks of up to `w` tile columns of `k` picks, and
/// the kernel's four semaphores (`unpacked`, `free`, `computed`, `pick free`).
#[derive(Clone, Debug)]
struct CombinePlan {
    halves: [CombineHalf; 2],
    sems: [tt_isa::sync::Semaphore; 4],
    init: Vec<crate::runtime::SemaphoreInit>,
}

/// What [`combine_dense_jobs`] needs in L1 for blocks of `w` tile columns of `k` picks: per
/// half, the picks' index tile and its transpose (a slot each), the picks' rows (`k` blocks of
/// 32 rows of `w 128` bytes, one alignment unit more so the first datum is `TILE_DATA` mod 64)
/// and `w` output slots; then the semaphores, declared in the SFPU kernel's order (the first
/// three start as its do).
fn combine_requirements(
    k: usize,
    w: usize,
) -> (
    crate::l1::Requirements,
    [[crate::l1::Buf; 4]; 2],
    [crate::l1::Sem; 4],
) {
    const NAMES: [[&str; 4]; 2] = [
        [
            "combine picks 0",
            "combine picks by pick 0",
            "combine rows 0",
            "combine sums 0",
        ],
        [
            "combine picks 1",
            "combine picks by pick 1",
            "combine rows 1",
            "combine sums 1",
        ],
    ];
    let mut req = crate::l1::Requirements::new(1);
    let rows = (k * w) as u64 * 32 * 128 + 64;
    let bufs = NAMES.map(|[idx, by_pick, staged, sums]| {
        [
            req.scratch(idx, TILE_SLOT, 64, 0..1),
            req.scratch(by_pick, TILE_SLOT, 64, 0..1),
            req.scratch(staged, rows, 64, 0..1),
            req.scratch(sums, w as u64 * TILE_SLOT, 64, 0..1),
        ]
    });
    let sems = [
        req.semaphore("combine unpacked", 0, 0..1),
        req.semaphore("combine Dst free", 1, 0..1),
        req.semaphore("combine computed", 0, 0..1),
        req.semaphore("combine pick free", 0, 0..1),
    ];
    (req, bufs, sems)
}

/// [`combine_requirements`] placed in the arena, `None` where they do not fit.
fn combine_plan(k: usize, w: usize) -> Option<CombinePlan> {
    let (req, bufs, sems) = combine_requirements(k, w);
    let plan = req.plan(crate::l1::arena()).ok()?;
    let halves = bufs.map(|[idx, by_pick, rows, out]| CombineHalf {
        idx: plan.addr(idx),
        by_pick: plan.addr(by_pick),
        rows: plan.addr(rows) + TILE_DATA,
        out: plan.addr(out),
    });
    // The mover does not check the records' slots against the data arena: this does.
    let block = (k * w) as u64 * 32 * 128;
    let inside = halves.iter().all(|h| {
        tt_isa::l1::DATA.contains(h.idx, TILE_SLOT)
            && tt_isa::l1::DATA.contains(h.by_pick, TILE_SLOT)
            && tt_isa::l1::DATA.contains(h.rows, block)
            && tt_isa::l1::DATA.contains(h.out, w as u64 * TILE_SLOT)
    });
    inside.then(|| CombinePlan {
        halves,
        sems: sems.map(|s| plan.semaphore(s)),
        init: plan.semaphore_init(),
    })
}

/// The widest block of [`combine_dense_jobs`] for `k` picks whose two halves fit the arena (at
/// most 32 tile columns, a dense slot's), and its plan; `None` where not even one column fits.
fn combine_width(k: usize) -> Option<(usize, CombinePlan)> {
    (1..=32)
        .rev()
        .find_map(|w| combine_plan(k, w).map(|p| (w, p)))
}

/// The role programs of one [`combine_dense_jobs`] block of `w` tile columns of `k` picks staged
/// in `half`: per tile column, T0 tileizes each pick's 32 rows into `Dst`
/// (`datapath::unpack_tileize_block_to_dst`, the row pitch `w 128` bytes) -- pick 0 into the sum's
/// rows, a copy, so `-0.0` and every NaN stay as they are, each later pick into the pick's --
/// T1 adds each later pick to the sum in pick order (`sfpu::ops::add_code_at`: `kind::ADD`'s
/// program, the sum its first operand, as `float_add(sum, pick)`), and T2 packs the row-major sum
/// in face order (`datapath::pack_face_order_body`) to the column's output slot. The semaphores:
/// `free` (the sum's and the pick's rows are free: T2 -> T0), `unpacked` (picks 0 and 1, then
/// each later one, are in `Dst`: T0 -> T1), `pick free` (T1 has added the pick: T1 -> T0) and
/// `computed` (the sum is whole: T1 -> T2). A run leaves each where it found it.
fn combine_roles(
    k: usize,
    w: usize,
    half: &CombineHalf,
    sems: &[tt_isa::sync::Semaphore; 4],
    probe: CombineProbe,
) -> Result<crate::code::LoopedRoles> {
    use crate::datapath as dp;
    use tt_isa::backend::{self, Before, ConfigWords};
    use tt_isa::sync::{self, Unit};
    let [unpacked, free, computed, pick_free] = *sems;
    let pitch = (w * 128) as u32;
    let first = |j: usize, c: usize| half.rows + (j * 32 * w * 128 + c * 128) as u64;
    let refused =
        |e: dp::TileizeError| TensorError::Shape(format!("a dense combine's tileize: {e:?}"));
    let tileize = |j: usize, c: usize, row: u32| dp::unpack_tileize_block_to_dst(first(j, c), row);

    let mut unpack = dp::thread_config();
    unpack.extend(dp::clear_unpacker0_adcs());
    let mut words = ConfigWords::new();
    dp::unpack_tileize_block_config(
        &mut words,
        tt_isa::tile::L1Format::Fp32,
        dp::TileizeInto::Dst,
        first(0, 0),
        pitch,
    )
    .map_err(refused)?;
    if probe == CombineProbe::TileizeOff {
        use tt_isa::cfg::generated::thcon;
        for field in [
            thcon::THCON_SEC0_REG2_Tileize_mode,
            thcon::THCON_SEC0_REG2_Shift_amount_cntx0,
            thcon::THCON_SEC0_REG2_Shift_amount_cntx1,
            thcon::THCON_SEC0_REG2_Shift_amount_cntx2,
        ] {
            words.set(field, 0).expect("a field of unpacker 0's word");
        }
    }
    unpack.extend(dp::config_program(&words));
    for c in 0..w {
        unpack.extend(sync::take(free, Before::UNPACKER));
        unpack.extend(tileize(0, c, COMBINE_SUM_ROW).map_err(refused)?);
        if k > 1 {
            unpack.extend(tileize(1, c, COMBINE_PICK_ROW).map_err(refused)?);
        }
        unpack.extend(sync::post_after(Unit::Unpacker0, unpacked));
        for j in 2..k {
            unpack.extend(sync::take(pick_free, Before::UNPACKER));
            unpack.extend(tileize(j, c, COMBINE_PICK_ROW).map_err(refused)?);
            unpack.extend(sync::post_after(Unit::Unpacker0, unpacked));
        }
    }
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());
    // Unpacker 0 left as a plain tile unpack configures it: no later program inherits the
    // tileize (every unpack configuration writes the word whole as well).
    let mut plain = ConfigWords::new();
    dp::tile_unpack_config(&mut plain, half.idx);
    unpack.extend(dp::config_program(&plain));

    // One tile column's adds, repeated a column.
    let add = crate::sfpu::ops::add_code_at(COMBINE_SUM_ROW, COMBINE_PICK_ROW, COMBINE_SUM_ROW);
    let mut math = crate::code::Code::plain(vec![dp::state_id()]);
    let block = math.ins.len() as u32;
    math = math.then(crate::code::Code::plain(
        sync::take(unpacked, Before::SFPU).to_vec(),
    ));
    for j in 1..k {
        if j > 1 {
            math = math.then(crate::code::Code::plain(
                sync::take(unpacked, Before::SFPU).to_vec(),
            ));
        }
        math = math.then(add.clone());
        let next = if j + 1 < k { pick_free } else { computed };
        math = math.then(crate::code::Code::plain(
            sync::post_after(Unit::Sfpu, next).to_vec(),
        ));
    }
    if k == 1 {
        math = math.then(crate::code::Code::plain(
            sync::post_after(Unit::Sfpu, computed).to_vec(),
        ));
    }
    if w > 1 {
        math.loops.push(crate::code::Loop {
            start: block,
            len: math.ins.len() as u32 - block,
            count: w as u32,
        });
    }

    let mut pack = vec![dp::state_id()];
    for c in 0..w {
        pack.extend(sync::take(computed, Before::PACKER));
        let to = half.out + c as u64 * TILE_SLOT + TILE_DATA;
        if probe == CombineProbe::FaceOrderOff {
            pack.extend(dp::pack_tile_from_dst(to, COMBINE_SUM_ROW));
        } else {
            let mut words = ConfigWords::new();
            if c == 0 {
                dp::pack_face_order_config(&mut words, to, COMBINE_SUM_ROW, 1, dp::TILE_BYTES)
                    .map_err(|e| {
                        TensorError::Shape(format!("a dense combine's face-order pack: {e:?}"))
                    })?;
            } else {
                // The configuration stands; only the output moves (`pack_with_config` drains
                // the last column's `PACR`s first).
                words
                    .set(
                        tt_isa::cfg::generated::thcon::THCON_SEC0_REG1_L1_Dest_addr,
                        dp::pack_dest_units(to),
                    )
                    .unwrap();
            }
            pack.extend(dp::pack_with_config(&words, &dp::pack_face_order_body(1)));
        }
        pack.extend(sync::post_after(Unit::Packer, free));
    }
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());
    let loops = [Vec::new(), math.loops, Vec::new()];
    let code = [unpack, math.ins, pack];
    for (t, (c, l)) in code.iter().zip(&loops).enumerate() {
        crate::code::check(l, c.len() as u32)
            .map_err(|e| TensorError::Shape(format!("a dense combine's role {t} program: {e}")))?;
    }
    Ok((code, loops))
}

/// One block of [`combine_dense_jobs`]: token tile row `ti`, tile columns `j0..j0 + w` (within
/// one dense slot).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CombineBlock {
    ti: usize,
    j0: usize,
    w: usize,
}

/// [`combine_dense_jobs`]' blocks, unit by unit: the `[tile rows, tile columns]` output's tiles
/// in row-major order dealt as evenly as integer division allows (a unit's run of tiles at most
/// one more than another's: `runs`), each unit's run cut where a tile row or a dense slot (32
/// tile columns) ends, and each piece into as few blocks of at most `wmax` columns as it takes,
/// as even as integer division allows.
fn combine_blocks([ort, ct]: [usize; 2], units: usize, wmax: usize) -> Vec<Vec<CombineBlock>> {
    runs(ort * ct, units, ort * ct)
        .into_iter()
        .map(|run| {
            let mut blocks = Vec::new();
            let mut at = run.start;
            while at < run.end {
                let (ti, j) = (at / ct, at % ct);
                let end = run.end.min(ti * ct + ct).min(ti * ct + (j / 32 + 1) * 32);
                let len = end - at;
                let pieces = len.div_ceil(wmax);
                let mut j0 = j;
                for p in 0..pieces {
                    let w = len / pieces + usize::from(p < len % pieces);
                    blocks.push(CombineBlock { ti, j0, w });
                    j0 += w;
                }
                at = end;
            }
            blocks
        })
        .collect()
}

/// The fused MoE combine (`docs/guide/mixture-of-experts.md`): `output[i]` the sum, in
/// pick order from the first, of the rows `picks[i][0..k]` of a table laid dense (`dense`, its
/// slots, [`crate::index::dense_rows_jobs`]' layout; `rows` the table's, which no pick may
/// reach). Bit for bit the composed combine -- each pick's rows selected
/// ([`crate::index::select_dense_jobs`]) and added in order (`kind::ADD`, `float_add(sum,
/// pick)`) -- in one op: no pick is written out, and no row is laid out as tiles by B.
///
/// A block is 32 tokens (one tile row of `output`) by up to `w` tile columns within one dense
/// slot, its jobs a unit's run of output tiles ([`combine_blocks`]); blocks alternate between two
/// halves of L1, double-buffered. Per block:
/// - **B** reads the tokens' index tile (`picks`, `[t, k]` I32: a token's picks along a row),
///   lays each pick's column out as a row (two `COPY_WORDS` of 16 indices; the record reads its
///   indices along a row), then each pick's 32 rows of the block in one read a row
///   ([`record::SELECT_ROWS_DENSE`]) into its row-major block (pitch `w 128` bytes). Rows past
///   `t` (a ragged last tile row) are read from `zero` (a zeroed tile) instead, so the sum's
///   padding rows are `+0.0`, as a select's are.
/// - **T0/T1/T2** ([`combine_roles`]): each tile column's picks tileized into `Dst`, added in
///   pick order on the SFPU, the sum packed in face order.
/// - **NC** writes the block's `w` output tiles.
///
/// An index outside `0..rows` is the mover's `DOMAIN`, before any read.
pub(crate) fn combine_dense_jobs(
    dense: &DramTensor,
    rows: usize,
    picks: &DramTensor,
    zero: Option<&DramTensor>,
    output: &DramTensor,
    units: usize,
) -> Result<Vec<Job>> {
    use tt_isa::dm::op;
    picks.expect("a dense combine's picks", Elem::I32)?;
    let (t, k) = (picks.rows, picks.cols);
    let [ort, ct] = output.grid();
    if t == 0
        || k == 0
        || k > COMBINE_PICKS_MAX
        || output.rows != t
        || output.elem != Elem::F32
        || dense.elem != Elem::F32
        || rows == 0
        || rows > i32::MAX as usize
        || dense.grid() != [rows, ct.div_ceil(32)]
    {
        return Err(TensorError::Shape(format!(
            "a dense combine: [t, k] I32 picks (k 1 to {COMBINE_PICKS_MAX}) of the [{rows}, n] \
             table's rows laid dense into an F32 [t, n] output, not [{t}, {k}] picks, {:?} \
             [{}, {}] slots and a {:?} [{}, {}] output",
            dense.elem,
            dense.grid()[0],
            dense.grid()[1],
            output.elem,
            output.rows,
            output.cols
        )));
    }
    let zero = match (t % 32, zero) {
        (0, _) => None,
        (_, Some(z)) if z.elem == Elem::F32 => Some(z.tile(0, 0)),
        _ => {
            return Err(TensorError::Shape(format!(
                "a dense combine of {t} tokens: a ragged tile row reads its padding rows from \
                 a zeroed F32 tile"
            )))
        }
    };
    let (wmax, plan) = combine_width(k).ok_or_else(|| {
        TensorError::Shape(format!(
            "a dense combine of {k} picks: one tile column's two halves do not fit the arena"
        ))
    })?;
    let probe = probing_combine();
    // Each half's programs, a block width each, built once.
    type Programs = (Arc<[Vec<Instruction>; 3]>, Arc<[Vec<crate::code::Loop>; 3]>);
    let mut programs: BTreeMap<(usize, usize), Programs> = BTreeMap::new();
    let ports = tt_isa::dram::PORTS as u32;
    let dense_ref = dense.tensor_ref().encode();
    let mut jobs = Vec::new();
    for unit in combine_blocks([ort, ct], units, wmax) {
        let mut job = Vec::new();
        for (b, CombineBlock { ti, j0, w }) in unit.into_iter().enumerate() {
            let h = b % 2;
            let half = &plan.halves[h];
            let count = 32.min(t - 32 * ti);
            let range = picks.tile(ti, 0);
            let mut gather = vec![[
                op::READ,
                range.channel().index() as u32,
                0,
                range.offset() as u32,
                half.idx as u32,
                range.len() as u32,
                0,
                0,
            ]];
            // Pick `j`'s column of 32 tokens (two faces' column `j % 16`, 16 rows each, 64 bytes
            // apart) laid as row `j` (its two faces' row `j % 16`).
            for j in 0..k {
                for h16 in 0..2 {
                    let from =
                        half.idx + TILE_DATA + 4 * tt_isa::dm::face_index(16 * h16, j) as u64;
                    let to =
                        half.by_pick + TILE_DATA + 4 * tt_isa::dm::face_index(j, 16 * h16) as u64;
                    gather.push([op::COPY_WORDS, from as u32, to as u32, 16, 64, 4, 0, 0]);
                }
            }
            let block = (32 * w * 128) as u64;
            for j in 0..k {
                // Row `j` of the slot, read as row 0 of one moved by its place in the face layout.
                let q = j as u64;
                let row = (q / 16 * 512 + q % 16 * 16) * 4;
                gather.push([
                    record::SELECT_ROWS,
                    (half.by_pick + row) as u32,
                    count as u32,
                    rows as u32,
                    (j0 / 32) as u32,
                    w as u32,
                    (half.rows + j as u64 * block) as u32,
                    record::SELECT_ROWS_DENSE
                        | ((j0 % 32) as u32) << record::SELECT_ROWS_ASIDE_SHIFT,
                ]);
                gather.extend(dense_ref);
            }
            if let Some(z) = zero.filter(|_| count < 32) {
                let mut n = 0u32;
                for j in 0..k as u64 {
                    let end = half.rows + (j + 1) * block;
                    let mut at = half.rows + j * block + (count * w * 128) as u64;
                    while at < end {
                        let len = (end - at).min(4096);
                        gather.push([
                            op::READ,
                            z.channel().index() as u32,
                            n % ports,
                            (z.offset() + TILE_DATA) as u32,
                            at as u32,
                            len as u32,
                            0,
                            0,
                        ]);
                        n += 1;
                        at += len;
                    }
                }
            }
            let scatter = (0..w)
                .map(|c| {
                    let to = output.tile(ti, j0 + c);
                    [
                        op::WRITE,
                        to.channel().index() as u32,
                        c as u32 % ports,
                        (to.offset() + TILE_DATA) as u32,
                        (half.out + c as u64 * TILE_SLOT + TILE_DATA) as u32,
                        4096,
                        0,
                        0,
                    ]
                })
                .collect();
            let (roles, loops) = match programs.get(&(h, w)) {
                Some(p) => p.clone(),
                None => {
                    let (code, loops) = combine_roles(k, w, half, &plan.sems, probe)?;
                    let p = (Arc::new(code), Arc::new(loops));
                    programs.insert((h, w), p.clone());
                    p
                }
            };
            job.extend([
                Step::List {
                    what: "dense combine gather",
                    entries: gather,
                },
                Step::Kernel {
                    roles,
                    init: plan.init.clone(),
                    mop: Box::new([None; 3]),
                    loops,
                    half: Some(h as u8),
                },
                Step::List {
                    what: "dense combine scatter",
                    entries: scatter,
                },
            ]);
        }
        jobs.push(job);
    }
    Ok(jobs)
}

/// `a / sqrt(mean(a a) + eps)` for a decode row `a` (`[1, K]`) whose packed row (`[K / 32, 32]`,
/// [`pack_row`]) is `packed`: RMSNorm up to its scale, as one op. Each job takes a run of `a`'s
/// tiles and computes the statistic itself from `packed` ([`sfpu_rms_packed`]'s kernel), then
/// divides its tiles by it (`kind_sfpu::DIV`, the column broadcast, one row): bit for bit the
/// statistic op and the `DIV` after it, with no barrier between them and no unit waiting on one
/// that computed the statistic alone. With `gamma` (`[1, K]`), each job then multiplies its tiles
/// by `gamma`'s (`kind::MUL`, the element-wise op's program): bit for bit the norm, then the
/// product by its scale. `twin`, if given, receives the result's packed row. `out` is the result's
/// type: `Elem::BF16` rounds the last kernel's result once in `Dst` and packs it BF16 (its twin
/// too), bit for bit the F32 norm narrowed (`Session::bf16_from_f32`); every value before it stays
/// FP32.
#[allow(clippy::too_many_arguments)]
pub fn rms_divide(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    packed: &DramTensor,
    gamma: Option<&DramTensor>,
    eps: f32,
    units: usize,
    twin: Option<&DramTensor>,
    out: Elem,
) -> Result<Work> {
    use crate::sfpu::kernel::{self as sk, Formats, Operands};
    use crate::sfpu::ops::{code_for_rows_as, kind_sfpu, Broadcast};
    use crate::sfpu::{norm, reduce};
    a.expect("an RMS division", Elem::F32)?;
    let last = match out {
        Elem::F32 => Formats::FP32,
        Elem::BF16 => Formats {
            bf16_in: false,
            out: bf16_result(),
        },
        other => {
            return Err(TensorError::Elem {
                op: "an RMS norm's result".into(),
                got: other,
                wants: Elem::F32,
            })
        }
    };
    if let Some(t) = twin {
        t.expect(
            "an RMS norm's packed twin",
            result_elem(kind_sfpu::DIV, last),
        )?;
    }
    // The quotient's formats: the last kernel's without a scale, else FP32.
    let quotient = if gamma.is_some() { Formats::FP32 } else { last };
    packed.expect("a packed RMS statistic", Elem::F32)?;
    let cols = a.cols;
    if a.rows != 1 || cols % 32 != 0 || (packed.rows, packed.cols) != (cols / 32, 32) {
        return Err(TensorError::Shape(format!(
            "an RMS division of [{}, {cols}] by the packed row [{}, {}]",
            a.rows, packed.rows, packed.cols
        )));
    }
    if let Some(g) = gamma {
        g.expect("an RMS norm's scale", Elem::F32)?;
        if (g.rows, g.cols) != (1, cols) {
            return Err(TensorError::Shape(format!(
                "an RMS norm of [1, {cols}] scaled by [{}, {}]",
                g.rows, g.cols
            )));
        }
    }
    let [pt, _] = packed.grid();
    let ct = a.grid()[1];
    let div = Eltwise {
        kind: kind_sfpu::DIV,
        scalar: 0.0,
        scalar2: 0.0,
    };
    // A run's slots: the packed row, the statistic, its tiles of `a` and of the quotient, and
    // with a scale its tiles of `gamma` and of the product.
    let per_tile = if gamma.is_some() { 4 } else { 2 };
    let by_slots =
        ((crate::l1::arena().len() / TILE_SLOT) as usize).saturating_sub(pt + 1) / per_tile;
    let group = sfpu_group(
        div,
        Broadcast::Col,
        Operands::ColBroadcast,
        false,
        crate::sfpu::kernel::Formats::FP32,
    )
    .min(by_slots);
    if group == 0 {
        return Err(TensorError::Shape(format!(
            "an RMS division's packed row of {pt} tiles leaves no slots"
        )));
    }
    let stat_layout = reduce::plan_layout(1, pt).map_err(|e| TensorError::Shape(e.to_string()))?;
    let stat_layout = reduce::Layout {
        in_at: tt_isa::l1::DATA.base,
        out_at: tt_isa::l1::DATA.base + pt as u64 * TILE_SLOT,
        ..stat_layout
    };
    let a_at = stat_layout.out_at + TILE_SLOT;
    let (squares, fin) = norm::math_packed(cols, eps);
    let stat_roles = Arc::new(reduce::roles(&stat_layout, &squares, &fin));
    let (_, code) = code_for_rows_as(
        div.kind,
        [0.0, 0.0],
        Broadcast::Col,
        eltwise_rows(div.kind, 1),
        quotient.out.quantized(),
    )
    .ok_or_else(|| TensorError::Shape("no column-broadcast DIV program".into()))?;
    let scale = match gamma {
        Some(_) => Some(
            code_for_rows_as(
                crate::kind::MUL,
                [0.0, 0.0],
                Broadcast::None,
                eltwise_rows(crate::kind::MUL, 1),
                last.out.quantized(),
            )
            .ok_or_else(|| TensorError::Shape("no MUL program".into()))?
            .1,
        ),
        None => None,
    };
    let out = DramTensor::alloc_elem(alloc, 1, cols, result_elem(kind_sfpu::DIV, last))?;
    let (rp, ra, ro) = (packed.tensor_ref(), a.tensor_ref(), out.tensor_ref());
    let rg = gamma.map(|g| g.tensor_ref());
    let mut jobs = Vec::new();
    for run in runs(ct, units, group) {
        let len = run.len();
        let planned = sk::plan_layout(len, Operands::ColBroadcast)
            .map_err(|e| TensorError::Shape(e.to_string()))?;
        let layout = sk::Layout {
            tiles: len,
            a_at,
            b_at: Some(stat_layout.out_at),
            b_once: true,
            b_per: None,
            c_at: None,
            out_at: a_at + len as u64 * TILE_SLOT,
            sems: planned.sems,
            init: planned.init,
        };
        // The product by the scale: `gamma`'s tiles after the quotient's, the product's after
        // those.
        let slots = len as u64 * TILE_SLOT;
        let scaled = match &scale {
            Some(mul) => {
                let planned = sk::plan_layout(len, Operands::Binary)
                    .map_err(|e| TensorError::Shape(e.to_string()))?;
                let product = sk::Layout {
                    tiles: len,
                    a_at: layout.out_at,
                    b_at: Some(layout.out_at + slots),
                    b_once: false,
                    b_per: None,
                    c_at: None,
                    out_at: layout.out_at + 2 * slots,
                    sems: planned.sems,
                    init: planned.init,
                };
                let (roles, loops) = sk::roles_code_as(&product, Operands::Binary, mul, last);
                Some((product, roles, loops))
            }
            None => None,
        };
        let result_at = scaled
            .as_ref()
            .map_or(layout.out_at, |(product, _, _)| product.out_at);
        crate::l1::note_planned_top(result_at + slots);
        let (roles, loops) = sk::roles_code_as(&layout, Operands::ColBroadcast, &code, quotient);
        let read = |x: &TensorRef, start: usize, n: usize, at: u64, grid_ct: usize| {
            [
                [
                    record::READ_RUN,
                    start as u32,
                    n as u32,
                    at as u32,
                    0,
                    grid_ct as u32,
                    0,
                    0,
                ],
                x.encode()[0],
                x.encode()[1],
            ]
        };
        let mut gather = read(&rp, 0, pt, stat_layout.in_at, 1).to_vec();
        gather.extend(read(&ra, run.start, len, a_at, ct));
        if let (Some(rg), Some((product, _, _))) = (&rg, &scaled) {
            let g_at = product.b_at.expect("a binary layout");
            gather.extend(read(rg, run.start, len, g_at, ct));
        }
        let mut scatter = vec![
            [
                record::WRITE_RUN,
                run.start as u32,
                len as u32,
                result_at as u32,
                0,
                0,
                0,
                0,
            ],
            ro.encode()[0],
            ro.encode()[1],
        ];
        if let Some(twin) = twin {
            scatter.extend(packed_twin_writes(twin, run.start, len, result_at));
        }
        let mut job = vec![
            Step::List {
                what: "rms divide gather",
                entries: gather,
            },
            Step::Kernel {
                roles: stat_roles.clone(),
                init: stat_layout.init.clone(),
                mop: Box::new([None; 3]),
                loops: Default::default(),
                half: None,
            },
            Step::List {
                what: "rms divide statistic",
                entries: Vec::new(),
            },
            Step::List {
                what: "rms divide",
                entries: Vec::new(),
            },
            Step::Kernel {
                roles: Arc::new(roles),
                init: layout.init.clone(),
                mop: Box::new([None; 3]),
                loops: Arc::new(loops),
                half: None,
            },
        ];
        if let Some((product, roles, loops)) = scaled {
            job.extend([
                Step::List {
                    what: "rms divide quotient",
                    entries: Vec::new(),
                },
                Step::List {
                    what: "rms divide scale",
                    entries: Vec::new(),
                },
                Step::Kernel {
                    roles: Arc::new(roles),
                    init: product.init,
                    mop: Box::new([None; 3]),
                    loops: Arc::new(loops),
                    half: None,
                },
            ]);
        }
        job.push(Step::List {
            what: "rms divide scatter",
            entries: scatter,
        });
        jobs.push(job);
        share_semaphore_init(jobs.last_mut().expect("just pushed"));
    }
    let desc = crate::graph::OpDesc::new(
        "rms_divide",
        [packed, a].into_iter().chain(gamma),
        [&out].into_iter().chain(twin),
    );
    Ok(Work { out, jobs, desc })
}

/// `a` (F32 `[rows, cols]`) with each row's statistic of its sum of squares applied to it, as one
/// op: RMSNorm up to its scale (`Statistic::Rms`, the row divided by its statistic,
/// `kind_sfpu::DIV`) or an L2 clip (`Statistic::L2Clip`, the row times its factor, `kind::MUL`).
/// With `gamma` (`[1, cols]`), the result is then multiplied by it (`kind::MUL`, a row broadcast
/// down `a`'s rows). `out` is the result's type: `Elem::BF16` rounds the last kernel's result once
/// in `Dst` before a BF16 pack; every value before it stays FP32.
///
/// Each job takes a tile row and a run of its tiles (`runs(cols / 32, units, ..)`): it reads the
/// tile row's tiles once, computes every row's statistic from them ([`sfpu_row_statistic`]'s
/// kernel, its programs for the tile row's rows), divides or multiplies its run of those same tiles
/// by it (the column broadcast's kernel, its operand the statistic's tile where the statistic's
/// packer left it), then multiplies by `gamma`'s tiles, and writes its run. Bit for bit
/// [`sfpu_row_statistic`], the element-wise op by its column, the product by `gamma` and a BF16
/// result's narrowing as separate ops (`Session::rms_norm_as` and `Session::l2_clip` off this
/// path): the same programs on the same tiles, the statistic's tile packed and unpacked in L1 as
/// the separate ops pack and read it in GDDR. A job that shares a tile row with others computes
/// the same statistic again, so no unit waits on another's: no barrier inside the op.
///
/// Its slots (the tile row's tiles, the statistic, the run's results, `gamma`'s and the product's
/// tiles) are declared as one set of `l1::Requirements`. Refused for a row that does not fit one
/// statistic job (`sfpu::norm::fits`), for one column (whose divisor is no broadcast), and where
/// the tile row leaves no slots for a run.
pub fn row_statistic_apply(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    stat: crate::sfpu::norm::Statistic,
    gamma: Option<&DramTensor>,
    units: usize,
    out: Elem,
) -> Result<Work> {
    row_statistic_apply_grouped(alloc, a, stat, gamma, 1, units, out)
}

/// [`row_statistic_apply`] with each row split into `groups` groups of `cols / groups` columns,
/// each with a statistic of its own: a grouped RMSNorm (`Statistic::Rms`), each group divided by
/// its own statistic and the whole row then scaled by `gamma` (`[1, cols]`, a scale a column).
/// Each job takes a tile row, a group and a run of that group's tiles (`runs(group tiles, units,
/// ..)`, `units` a group): it reads only its group's tiles, so the jobs of different groups
/// share no reads. Bit for bit, group by group, [`sfpu_row_statistic`] of the group's columns,
/// the division by its column and the product by `gamma`'s columns as separate ops. One group is
/// [`row_statistic_apply`] itself, its records unchanged. More than one group: the group's
/// width a whole number of tiles (no tile holds two groups) that fits one statistic job
/// (`sfpu::norm::fits`), and each tile row as tall as the tensor's (rows in any number: a
/// ragged last tile row has its own statistic programs, as [`sfpu_row_statistic`]'s).
pub fn row_statistic_apply_grouped(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    stat: crate::sfpu::norm::Statistic,
    gamma: Option<&DramTensor>,
    groups: usize,
    units: usize,
    out: Elem,
) -> Result<Work> {
    row_statistic_apply_from(alloc, &RowSource::Whole(a), stat, gamma, groups, units, out)
}

/// What [`row_statistic_apply_from`] reads its rows from.
#[derive(Clone, Debug)]
pub enum RowSource<'a> {
    /// A tensor's rows, its groups side by side.
    Whole(&'a DramTensor),
    /// Each group's `[rows, width]` block of `tensor`, read where it lies at its own origin
    /// (whole tiles: R1-general's read in place, `restores/r1-general-spec.md` step 1): the
    /// groups of a row as the tile-aligned column blocks a view names (attention's heads of a
    /// joined projection, a head-major tensor's heads read token-major), with no copy made of
    /// them first. The result is `[rows, groups width]`, as the copy's would be.
    Blocks {
        tensor: &'a DramTensor,
        rows: usize,
        width: usize,
        at: Vec<[usize; 2]>,
    },
}

impl RowSource<'_> {
    fn tensor(&self) -> &DramTensor {
        match self {
            RowSource::Whole(t) | RowSource::Blocks { tensor: t, .. } => t,
        }
    }

    /// `[rows, cols]` of the rows read.
    fn dims(&self) -> [usize; 2] {
        match self {
            RowSource::Whole(t) => [t.rows, t.cols],
            RowSource::Blocks {
                rows, width, at, ..
            } => [*rows, width * at.len()],
        }
    }
}

/// [`row_statistic_apply_grouped`] over a [`RowSource`]: a tensor, or each group's block of one.
/// With blocks, `gamma` is `[1, cols]` (each group its own columns of it) or `[1, width]` (every
/// group the same scale), and `groups` is the blocks' count.
pub fn row_statistic_apply_from(
    alloc: &mut DramAlloc,
    source: &RowSource<'_>,
    stat: crate::sfpu::norm::Statistic,
    gamma: Option<&DramTensor>,
    groups: usize,
    units: usize,
    out: Elem,
) -> Result<Work> {
    let a = source.tensor();
    let [a_rows, a_cols] = source.dims();
    use crate::session::RowStatProbe;
    use crate::sfpu::kernel::{self as sk, Formats};
    use crate::sfpu::norm::{self, Statistic};
    use crate::sfpu::ops::{code_for_rows_as, kind_sfpu, Broadcast};
    use crate::sfpu::reduce;
    let probe = crate::session::probing_row_stat();
    let gamma = gamma.filter(|_| probe != RowStatProbe::SkipGamma);
    a.expect("a row statistic's apply", Elem::F32)?;
    if let RowSource::Blocks { at, width, .. } = source {
        if at.len() != groups || width % 32 != 0 {
            return Err(TensorError::Shape(format!(
                "a row statistic over {} blocks of {width} columns in {groups} groups: one whole \
                 number of tiles a group",
                at.len()
            )));
        }
    }
    if (groups == 1 && !norm::fits(a_cols)) || a_cols < 2 {
        return Err(TensorError::Shape(format!(
            "a row statistic applied to rows of {} columns: one job takes 2 to {}",
            a_cols,
            32 * norm::MAX_TILES
        )));
    }
    if groups == 0 || a_cols % groups != 0 {
        return Err(TensorError::Shape(format!(
            "{} columns in {groups} groups: not a whole number of columns a group",
            a_cols
        )));
    }
    let width = a_cols / groups;
    if groups > 1 && (width % 32 != 0 || !norm::fits(width)) {
        return Err(TensorError::Shape(format!(
            "groups of {width} columns: a grouped statistic takes whole tiles a group, 32 to {}",
            32 * norm::MAX_TILES
        )));
    }
    let last = match out {
        Elem::F32 => Formats::FP32,
        Elem::BF16 => Formats {
            bf16_in: false,
            out: bf16_result(),
        },
        other => {
            return Err(TensorError::Elem {
                op: "a row statistic's apply".into(),
                got: other,
                wants: Elem::F32,
            })
        }
    };
    let apply = Eltwise {
        kind: match stat {
            Statistic::Rms { .. } => kind_sfpu::DIV,
            Statistic::L2Clip { .. } => crate::kind::MUL,
        },
        scalar: 0.0,
        scalar2: 0.0,
    };
    // The applied op's formats: the last kernel's without a scale, else FP32.
    let applied = if gamma.is_some() { Formats::FP32 } else { last };
    if let Some(g) = gamma {
        g.expect("a row statistic's scale", Elem::F32)?;
        let shared = matches!(source, RowSource::Blocks { width, .. } if g.cols == *width);
        if g.rows != 1 || (g.cols != a_cols && !shared) {
            return Err(TensorError::Shape(format!(
                "a row statistic of [{}, {}] scaled by [{}, {}]",
                a_rows, a_cols, g.rows, g.cols
            )));
        }
    }
    let [rt, per] = [a_rows.div_ceil(32), a_cols.div_ceil(32)];
    // The tiles of a group: all of them for one group.
    let tpg = per / groups;
    // The programs the separate ops run (`tile_op::eltwise_as`): the column broadcast of the
    // statistic, then `gamma` as `broadcast_of` meets it -- the same shape for one row, a row
    // broadcast for more -- each over the rows `eltwise_rows` gives `a`'s.
    let (apply_operands, apply_code) = code_for_rows_as(
        apply.kind,
        [0.0, 0.0],
        Broadcast::Col,
        eltwise_rows(apply.kind, a_rows),
        applied.out.quantized(),
    )
    .ok_or_else(|| TensorError::Shape("no column-broadcast program to apply".into()))?;
    let mul = Eltwise {
        kind: crate::kind::MUL,
        scalar: 0.0,
        scalar2: 0.0,
    };
    let scale_bcast = if a_rows == 1 {
        Broadcast::None
    } else {
        Broadcast::Row
    };
    let scale = match gamma {
        Some(_) => Some(
            code_for_rows_as(
                mul.kind,
                [0.0, 0.0],
                scale_bcast,
                eltwise_rows(mul.kind, a_rows),
                last.out.quantized(),
            )
            .ok_or_else(|| TensorError::Shape("no MUL program for a scale".into()))?,
        ),
        None => None,
    };
    // A run's slots beside the tile row's and the statistic's: its results, and with a scale its
    // tiles of `gamma` and of the product.
    let per_tile = if gamma.is_some() { 3 } else { 1 };
    let by_slots =
        ((crate::l1::arena().len() / TILE_SLOT) as usize).saturating_sub(tpg + 1) / per_tile;
    let mut group = sfpu_group(apply, Broadcast::Col, apply_operands, false, applied).min(by_slots);
    if let Some((operands, _)) = &scale {
        group = group.min(sfpu_group(mul, scale_bcast, *operands, false, last));
    }
    if group == 0 {
        return Err(TensorError::Shape(format!(
            "a row statistic's group of {tpg} tiles leaves no slots"
        )));
    }
    let runs = runs(tpg, units, group);
    let longest = runs.iter().map(|r| r.len()).max().unwrap_or(1);
    let req = {
        let mut req = crate::l1::Requirements::new(1);
        let align = tt_isa::dram::ALIGN;
        let slots = |n: usize| n as u64 * TILE_SLOT;
        req.scratch("row tiles", slots(tpg), align, 0..1);
        req.scratch("row statistic", slots(1), align, 0..1);
        req.scratch("row applied", slots(longest), align, 0..1);
        if gamma.is_some() {
            req.scratch("row scale", slots(longest), align, 0..1);
            req.scratch("row scaled", slots(longest), align, 0..1);
        }
        Arc::new(req)
    };
    let plan = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let l1 = crate::l1::Placed::new(req, plan, 0);
    let (tiles_at, stat_at, applied_at) = (
        l1.addr("row tiles"),
        l1.addr("row statistic"),
        l1.addr("row applied"),
    );
    let scale_at = gamma.map(|_| (l1.addr("row scale"), l1.addr("row scaled")));
    // The statistic's kernel reads the tile row where the gather put it, and packs where the
    // applied kernel reads its column.
    let stat_layout = reduce::Layout {
        in_at: tiles_at,
        out_at: stat_at,
        ..reduce::plan_layout(1, tpg).map_err(|e| TensorError::Shape(e.to_string()))?
    };
    // A group's columns: a whole row's, its last tile ragged, for one group; whole tiles else.
    let valid = match width % 32 {
        0 => 32,
        v => v as u32,
    };
    let (whole, last_roles) = match probe {
        RowStatProbe::FirstRows => {
            let (squares, fin) = norm::math_of(tpg, valid, stat, 1);
            let (roles, loops) = reduce::roles_code(&stat_layout, &squares, &fin);
            let roles: StatRoles = (Arc::new(roles), Arc::new(loops));
            (Some(roles.clone()), roles)
        }
        _ => statistic_roles(a_rows, tpg, valid, stat, &stat_layout),
    };
    let result = DramTensor::alloc_elem(alloc, a_rows, a_cols, result_elem(apply.kind, last))?;
    let (ra, ro) = (a.tensor_ref(), result.tensor_ref());
    // Where group `s` of tile row `k` is read: the tensor's row at the group's columns, or the
    // group's block at its tile row.
    let group_refs: Option<Vec<TensorRef>> = match source {
        RowSource::Whole(_) => None,
        RowSource::Blocks {
            tensor,
            rows,
            width,
            at,
        } => Some(
            at.iter()
                .map(|&o| block_ref(tensor, o, [*rows, *width], "a row statistic's group"))
                .collect::<Result<_>>()?,
        ),
    };
    // A scale `[1, width]` every group shares: read from its own first tile for each group.
    let gamma_shared = gamma.is_some_and(|g| g.cols != a_cols);
    let rg = gamma.map(|g| g.tensor_ref());
    let read = |x: &TensorRef, start: usize, n: usize, at: u64, grid_ct: usize| {
        [
            [
                record::READ_RUN,
                start as u32,
                n as u32,
                at as u32,
                0,
                grid_ct as u32,
                0,
                0,
            ],
            x.encode()[0],
            x.encode()[1],
        ]
    };
    let gather_what = match stat {
        Statistic::Rms { .. } => "rms apply gather",
        Statistic::L2Clip { .. } => "l2 clip gather",
    };
    let mut jobs = Vec::new();
    for (k, s) in (0..rt).flat_map(|k| (0..groups).map(move |s| (k, s))) {
        let stat_roles = match &whole {
            Some(w) if k + 1 < rt => w.clone(),
            _ => last_roles.clone(),
        };
        // The group's first tile in the row; the probe reads group 0's tiles for every group.
        let (first, read_first) = match probe {
            RowStatProbe::FirstGroup => (s * tpg, 0),
            _ => (s * tpg, s * tpg),
        };
        for run in &runs {
            let len = run.len();
            let planned = sk::plan_layout(len, apply_operands)
                .map_err(|e| TensorError::Shape(e.to_string()))?;
            let layout = sk::Layout {
                tiles: len,
                a_at: tiles_at + run.start as u64 * TILE_SLOT,
                b_at: Some(stat_at),
                b_once: true,
                b_per: None,
                c_at: None,
                out_at: applied_at,
                sems: planned.sems,
                init: planned.init,
            };
            let (roles, loops) = sk::roles_code_as(&layout, apply_operands, &apply_code, applied);
            let scaled = match (&scale, scale_at) {
                (Some((operands, code)), Some((g_at, p_at))) => {
                    let planned = sk::plan_layout(len, *operands)
                        .map_err(|e| TensorError::Shape(e.to_string()))?;
                    let product = sk::Layout {
                        tiles: len,
                        a_at: applied_at,
                        b_at: Some(g_at),
                        b_once: false,
                        b_per: None,
                        c_at: None,
                        out_at: p_at,
                        sems: planned.sems,
                        init: planned.init,
                    };
                    let (roles, loops) = sk::roles_code_as(&product, *operands, code, last);
                    Some((product, roles, loops))
                }
                _ => None,
            };
            let result_at = scaled
                .as_ref()
                .map_or(applied_at, |(product, _, _)| product.out_at);
            let mut gather = match &group_refs {
                None => read(&ra, k * per + read_first, tpg, tiles_at, per).to_vec(),
                Some(refs) => read(&refs[read_first / tpg], k * tpg, tpg, tiles_at, tpg).to_vec(),
            };
            if let (Some(rg), Some((g_at, _))) = (&rg, scale_at) {
                let (at, grid) = if gamma_shared {
                    (run.start, tpg)
                } else {
                    (first + run.start, per)
                };
                gather.extend(read(rg, at, len, g_at, grid));
            }
            let scatter = vec![
                [
                    record::WRITE_RUN,
                    (k * per + first + run.start) as u32,
                    len as u32,
                    result_at as u32,
                    0,
                    0,
                    0,
                    0,
                ],
                ro.encode()[0],
                ro.encode()[1],
            ];
            let mut job = vec![
                Step::List {
                    what: gather_what,
                    entries: gather,
                },
                Step::Kernel {
                    roles: stat_roles.0.clone(),
                    init: stat_layout.init.clone(),
                    mop: Box::new([None; 3]),
                    loops: stat_roles.1.clone(),
                    half: None,
                },
                Step::List {
                    what: "row statistic",
                    entries: Vec::new(),
                },
                Step::List {
                    what: "row statistic apply",
                    entries: Vec::new(),
                },
                Step::Kernel {
                    roles: Arc::new(roles),
                    init: layout.init.clone(),
                    mop: Box::new([None; 3]),
                    loops: Arc::new(loops),
                    half: None,
                },
            ];
            if let Some((product, roles, loops)) = scaled {
                job.extend([
                    Step::List {
                        what: "row statistic applied",
                        entries: Vec::new(),
                    },
                    Step::List {
                        what: "row statistic scale",
                        entries: Vec::new(),
                    },
                    Step::Kernel {
                        roles: Arc::new(roles),
                        init: product.init,
                        mop: Box::new([None; 3]),
                        loops: Arc::new(loops),
                        half: None,
                    },
                ]);
            }
            job.push(Step::List {
                what: "row statistic scatter",
                entries: scatter,
            });
            share_semaphore_init(&mut job);
            jobs.push(job);
        }
    }
    let desc = crate::graph::OpDesc::new(
        match groups {
            1 => "row_statistic_apply",
            _ => "grouped_row_statistic_apply",
        },
        [a].into_iter().chain(gamma),
        [&result],
    );
    Ok(Work {
        out: result,
        jobs,
        desc,
    })
}

/// Whether a one-row product's transposed `B` of one tile row (`A S^T`, `S` an interleaved
/// activation of at most 32 rows) is read a channel's run a request: each of `S`'s `n` channels
/// holds every `n`th tile of the row in consecutive slots, so the row is `n` runs, read in pieces
/// of up to 16 KiB as a weight laid by column is (`record::BSpan`), against one request a tile
/// today, which a weight stream's two reads in flight hold to ~0.24 us each
/// (`docs/learnings/performance-log.md`: Inkling's residual mixes' scores, 72 FP32 tiles in 18.7 us
/// on one unit). The kernel names the same pairs in the same `K` order at the runs' slots
/// (`tile_op::matmul`'s `Mma::b_runs`), so the sum is the same. Kept 2026-12-10 (-1.19% one card,
/// -1.03% two); on, off only for gates' comparisons ([`set_channel_runs`]). Read as a product is built.
static CHANNEL_RUNS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// [`CHANNEL_RUNS`]: whether a transposed one-row `B` is read a channel's run a request.
pub fn channel_runs() -> bool {
    CHANNEL_RUNS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Turn [`CHANNEL_RUNS`] on or off, process-wide. For gates' and benches' A/B. Dev-facing.
#[doc(hidden)]
pub fn set_channel_runs(on: bool) {
    CHANNEL_RUNS.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// Gathers this process has built to read `B` a channel's run a request ([`CHANNEL_RUNS`]).
pub(crate) static CHANNEL_RUN_GATHERS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// How many gathers reading `B` a channel's run a request this process has built: what a gate
/// reads to know a product took [`CHANNEL_RUNS`].
pub fn channel_run_gathers() -> u64 {
    CHANNEL_RUN_GATHERS.load(std::sync::atomic::Ordering::Relaxed)
}

static PROBE_CHANNEL_RUNS_UNPERMUTED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A negative control for gates: with [`CHANNEL_RUNS`] on, the gathers still read `B` a channel's
/// run a request (its slots in run order), but the kernel names `B`'s tiles in `K` order, as
/// though they lay so. **Results wrong.** Process-wide, read as a product is built; never for
/// real work.
#[doc(hidden)]
pub fn probe_channel_runs_unpermuted(on: bool) {
    PROBE_CHANNEL_RUNS_UNPERMUTED.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether [`probe_channel_runs_unpermuted`] is on.
pub(crate) fn probing_channel_runs_unpermuted() -> bool {
    PROBE_CHANNEL_RUNS_UNPERMUTED.load(std::sync::atomic::Ordering::Relaxed)
}

/// The widest row, in tiles, whose plain softmax runs as one op ([`softmax_short_rows`]): a job
/// holds its tile row three times over in L1 (the row, `e` and the result).
pub const SOFTMAX_SHORT_TILES: usize = 8;

static PROBE_SOFTMAX_SHORT_UNZEROED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A negative control for gates: [`softmax_short_rows`] leaves its padding as `DIV` left it,
/// though the session still declares it zero (`Session::softmax_short`), so a product along the
/// softmax's columns sums it. **Results wrong.** Process-wide; never for real work.
#[doc(hidden)]
pub fn probe_softmax_short_unzeroed(on: bool) {
    PROBE_SOFTMAX_SHORT_UNZEROED.store(on, std::sync::atomic::Ordering::Relaxed);
}

static PROBE_SOFTMAX_SHORT_ROWS_SHORT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A negative control for gates: [`softmax_short_rows`]' row-limited programs also take a tile row of 5 to 8 live rows, at one 4-row group, one group fewer than its live
/// rows, so its last live rows are left as `Dst` held them. **Results wrong.** Process-wide; never
/// for real work.
#[doc(hidden)]
pub fn probe_softmax_short_rows_short(on: bool) {
    PROBE_SOFTMAX_SHORT_ROWS_SHORT.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether rows of `[rows, cols]` take [`softmax_short_rows`]: 2 to `32 SOFTMAX_SHORT_TILES`
/// columns, any rows.
pub fn softmax_short_fits(rows: usize, cols: usize) -> bool {
    rows > 0 && (2..=32 * SOFTMAX_SHORT_TILES).contains(&cols)
}

/// The zero mask [`softmax_short_rows`] reads for a tile row of `rows` rows of `cols` columns:
/// `[rows, cols]` of `1.0`, its padding zero. Made with zero padding (`Session::metadata`) and kept
/// by the session, one a shape: data, so the programs are every shape's.
pub fn softmax_short_mask_words(rows: usize, cols: usize) -> Vec<u32> {
    vec![1.0f32.to_bits(); rows * cols]
}

/// Burn's plain softmax over each row of `x` (F32 `[rows, cols]`, `ActivationOps::softmax`'s
/// default: the row maximum, `exp(x - max)`, its row sum, the division), as one op, its padding
/// written as zeros (the result claims `Pad::Zero`; `docs/guide/kernel-fusion.md`).
///
/// One job a tile row, on one unit: the mover reads the tile row once, then four kernels run on
/// it where it lies in L1 -- the maximum over columns (the reduction's own programs,
/// `sfpu::reduce::math_programs`, its padding columns masked), `SUB_EXP` by that column, the sum
/// over columns of `e`, and `DIV` of `e` by the sum (the column broadcast's programs,
/// `sfpu::ops::code_for_rows_as`, as `Session::eltwise3_as` builds them) -- and the mover writes
/// the result. Bit for bit [`Session::reduce`], the element-wise ops by their columns, the
/// second reduction and the division as separate ops, with each statistic's tile and `e`
/// packed and unpacked in L1 where the separate ops pack and read them in GDDR (raw FP32, as
/// [`row_statistic_apply`] carries its statistic).
///
/// The only addition: where the tile row has padding (fewer than 32 rows, or a ragged last
/// column tile), a fifth kernel, the stock `MASK_WHERE` (a predicated move of raw words), takes
/// each datum of `DIV`'s result where `masks`' tile row for its rows (`[rows, cols]` of `1.0`,
/// zero padding: [`softmax_short_mask_words`]) is non-zero, and the mask's own `+0.0` elsewhere.
/// The data's bits are `DIV`'s; every padding datum is `+0.0`, where the separate ops left
/// whatever `Dst` held, so a product whose `K` is the columns (a residual mix's `P S`) needs no
/// refill of `P`'s padding. The shape is in the mask, not in a program: every shape of `per` tiles
/// a row runs the same element-wise programs (over whole tiles, the live rows' bits the
/// row-limited programs'), and only the reductions' masked columns specialise a program, as the
/// separate ops' own do; a trace of many shapes keeps fewer programs a unit than the separate ops
/// (`step321`'s footprint check; the per-shape zeroing program it replaced filled a unit's
/// program cache on the card, run `1796861221`).
///
/// `scale`, where given, is attention's `softmax(x * scale)`: a sixth kernel first, `MUL_SCALAR`
/// on the row in L1 (the program `Session::eltwise` builds for it), bit for bit the separate
/// `mul_scalar` whose result the separate ops read back from GDDR.
///
/// `masks`: `[the mask for 32 rows, the mask for the last tile row's rows]`, each where a tile
/// row of that height has padding. Refused unless [`softmax_short_fits`], where a needed mask is
/// missing or of another shape, and where a kernel's programs do not fit.
pub fn softmax_short_rows(
    alloc: &mut DramAlloc,
    x: &DramTensor,
    masks: [Option<&DramTensor>; 2],
    scale: Option<f32>,
) -> Result<Work> {
    use crate::sfpu::kernel::{self as sk, Formats, Operands};
    use crate::sfpu::ops::{code_for_rows_as, kind_sfpu, Broadcast};
    use crate::sfpu::reduce::{self, Axis, ReduceOp};
    x.expect("a short-row softmax", Elem::F32)?;
    if !softmax_short_fits(x.rows, x.cols) {
        return Err(TensorError::Shape(format!(
            "a short-row softmax of [{}, {}]: 2 to {} columns",
            x.rows,
            x.cols,
            32 * SOFTMAX_SHORT_TILES
        )));
    }
    let [rt, per] = x.grid();
    let valid = match x.cols % 32 {
        0 => 32,
        v => v as u32,
    };
    let rows_of = |k: usize| match (k + 1 == rt, x.rows % 32) {
        (true, r) if r != 0 => r,
        _ => 32,
    };
    let unzeroed = PROBE_SOFTMAX_SHORT_UNZEROED.load(std::sync::atomic::Ordering::Relaxed);
    // The mask a tile row of `rows` rows reads, where it has padding.
    let mask_for = |rows: usize| -> Result<Option<TensorRef>> {
        if rows == 32 && valid == 32 {
            return Ok(None);
        }
        let m = masks[usize::from(rows < 32)].ok_or_else(|| {
            TensorError::Shape(format!("a short-row softmax's [{rows}, {}] mask", x.cols))
        })?;
        if [m.rows, m.cols] != [rows, x.cols] || m.elem != Elem::F32 {
            return Err(TensorError::Shape(format!(
                "a short-row softmax's mask is [{}, {}] {:?}, not [{rows}, {}] F32",
                m.rows, m.cols, m.elem, x.cols
            )));
        }
        Ok(Some(m.tensor_ref()))
    };
    let fp32 = Formats::FP32;
    // Whole tiles, whatever the rows: a row-limited program computes its rows bit for bit as the
    // whole-tile one does (`sfpu::ops::row_limited_programs_keep_the_computed_rows`), and the
    // mask writes the padding rows. One program a kind for every shape, where the separate ops
    // build one for each count of live rows (and a joined list's script names each).
    let colwise = |kind: u32| {
        code_for_rows_as(kind, [0.0, 0.0], Broadcast::Col, 32, fp32.out.quantized())
            .ok_or_else(|| TensorError::Shape("no column-broadcast program for a softmax".into()))
    };
    // Every run of an element-wise kernel here is at most the row's tiles.
    let sub_exp = Eltwise {
        kind: kind_sfpu::SUB_EXP,
        scalar: 0.0,
        scalar2: 0.0,
    };
    let div = Eltwise {
        kind: kind_sfpu::DIV,
        ..sub_exp
    };
    let (sub_exp_operands, sub_exp_code) = colwise(sub_exp.kind)?;
    let (div_operands, div_code) = colwise(div.kind)?;
    // The scale, over whole tiles or a tile row's live rows.
    let scaled = |s: f32, rows: u32| {
        code_for_rows_as(
            crate::kind::MUL_SCALAR,
            [s, 0.0],
            Broadcast::None,
            rows,
            fp32.out.quantized(),
        )
        .filter(|(o, _)| *o == Operands::Unary)
        .map(|(_, c)| c)
        .ok_or_else(|| TensorError::Shape("no MUL_SCALAR program for a softmax".into()))
    };
    let scale_code = scale.map(|s| scaled(s, 32)).transpose()?;
    // A tile row with padding rows (masked) computes its live rows only,
    // rounded up to the SFPU's 4-row group, in its element-wise kernels: the scale, `SUB_EXP` and
    // `DIV` by their row-limited programs (`sfpu::ops::row_limited_programs_keep_the_computed_rows`).
    // The padding rows' results are left as `Dst` held them and `MASK_WHERE`, whole-tile, writes
    // them `+0.0` as before: the result's bits are unchanged. The reductions keep their
    // whole-tile programs: theirs depend on the columns, so a row-limited twin is a program a
    // column count (step321's footprint gate), where the element-wise ones are one a kind.
    //
    // Only a tile row of one group (1 to 4 live rows: a decode step's 1 to 3 queries) is limited;
    // more rows run the whole-tile programs. A limit for every group count put a program a kind,
    // group and column count in a prefill chunk's trace: its fullest unit's program cache went
    // from 217,716 to 237,488 of 245,760 bytes (runs `1797181578`, `1797181817`).
    let limited = |rows: usize| -> Option<u32> {
        let short = PROBE_SOFTMAX_SHORT_ROWS_SHORT.load(std::sync::atomic::Ordering::Relaxed);
        let most = if short { 8 } else { 4 };
        (rows <= most).then_some(4)
    };
    type RowPrograms = (
        crate::code::Code,
        crate::code::Code,
        Option<crate::code::Code>,
    );
    let programs_for = |limit: u32| -> Result<RowPrograms> {
        let rowwise = |kind: u32, operands: Operands| {
            code_for_rows_as(
                kind,
                [0.0, 0.0],
                Broadcast::Col,
                limit,
                fp32.out.quantized(),
            )
            .filter(|(o, _)| *o == operands)
            .map(|(_, c)| c)
            .ok_or_else(|| TensorError::Shape("no row-limited program for a softmax".into()))
        };
        Ok((
            rowwise(sub_exp.kind, sub_exp_operands)?,
            rowwise(div.kind, div_operands)?,
            scale.map(|s| scaled(s, limit)).transpose()?,
        ))
    };
    // The mask's move over whole tiles: every row, the padding's included.
    let (where_operands, where_code) = code_for_rows_as(
        kind_sfpu::MASK_WHERE,
        [0.0, 0.0],
        Broadcast::None,
        32,
        fp32.out.quantized(),
    )
    .filter(|(o, _)| *o == Operands::Ternary)
    .ok_or_else(|| TensorError::Shape("no MASK_WHERE program for a softmax".into()))?;
    let mut group = sfpu_group(sub_exp, Broadcast::Col, sub_exp_operands, false, fp32)
        .min(sfpu_group(div, Broadcast::Col, div_operands, false, fp32));
    if let Some(s) = scale {
        let mul = Eltwise {
            kind: crate::kind::MUL_SCALAR,
            scalar: s,
            scalar2: 0.0,
        };
        group = group.min(sfpu_group(
            mul,
            Broadcast::None,
            Operands::Unary,
            false,
            fp32,
        ));
    }
    if group < per {
        return Err(TensorError::Shape(format!(
            "a short-row softmax of {per} tiles a row: element-wise runs take {group}"
        )));
    }
    let (inputs_max, _) = reduce::math_programs(ReduceOp::Max, Axis::Cols, per, valid);
    let (inputs_sum, _) = reduce::math_programs(ReduceOp::Sum, Axis::Cols, per, valid);
    let fin_max = finishing(ReduceOp::Max, Axis::Cols, None).expect("a plain fold");
    let fin_sum = finishing(ReduceOp::Sum, Axis::Cols, None).expect("a plain fold");
    // The slots: the same for every shape of `per` tiles a row.
    let req = {
        let mut req = crate::l1::Requirements::new(1);
        let align = tt_isa::dram::ALIGN;
        let slots = |n: usize| n as u64 * TILE_SLOT;
        req.scratch("softmax row", slots(per), align, 0..1);
        req.scratch("softmax maximum", slots(1), align, 0..1);
        req.scratch("softmax e", slots(per), align, 0..1);
        req.scratch("softmax sum", slots(1), align, 0..1);
        req.scratch("softmax mask", slots(per), align, 0..1);
        req.scratch("softmax out", slots(per), align, 0..1);
        Arc::new(req)
    };
    let plan = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let l1 = crate::l1::Placed::new(req, plan, 0);
    let [row_at, max_at, e_at, sum_at, mask_at, out_at] = [
        "softmax row",
        "softmax maximum",
        "softmax e",
        "softmax sum",
        "softmax mask",
        "softmax out",
    ]
    .map(|n| l1.addr(n));
    let planned_reduce =
        reduce::plan_layout(1, per).map_err(|e| TensorError::Shape(e.to_string()))?;
    let reduction = |inputs: &[Vec<Instruction>], fin: &[Instruction], from: u64, to: u64| {
        let layout = reduce::Layout {
            in_at: from,
            out_at: to,
            ..planned_reduce.clone()
        };
        let (roles, loops) = reduce::roles_code(&layout, inputs, fin);
        Step::Kernel {
            roles: Arc::new(roles),
            init: layout.init.clone(),
            mop: Box::new([None; 3]),
            loops: Arc::new(loops),
            half: None,
        }
    };
    // An element-wise kernel over the row's tiles.
    let kernel = |operands: Operands,
                  code: &crate::code::Code,
                  b: Option<(u64, bool)>,
                  c_at: Option<u64>,
                  a_at: u64,
                  to: u64| {
        let planned =
            sk::plan_layout(per, operands).map_err(|e| TensorError::Shape(e.to_string()))?;
        let layout = sk::Layout {
            tiles: per,
            a_at,
            b_at: b.map(|b| b.0),
            b_once: b.is_some_and(|b| b.1),
            b_per: None,
            c_at,
            out_at: to,
            sems: planned.sems,
            init: planned.init,
        };
        let (roles, loops) = sk::roles_code_as(&layout, operands, code, fp32);
        Ok::<_, TensorError>(Step::Kernel {
            roles: Arc::new(roles),
            init: layout.init.clone(),
            mop: Box::new([None; 3]),
            loops: Arc::new(loops),
            half: None,
        })
    };
    let out = DramTensor::alloc_elem(alloc, x.rows, x.cols, Elem::F32)?;
    let (rx, ro) = (x.tensor_ref(), out.tensor_ref());
    let empty = |what: &'static str| Step::List {
        what,
        entries: Vec::new(),
    };
    let read_run = |r: &TensorRef, first: usize, at: u64| {
        [
            [
                record::READ_RUN,
                first as u32,
                per as u32,
                at as u32,
                0,
                per as u32,
                0,
                0,
            ],
            r.encode()[0],
            r.encode()[1],
        ]
    };
    let mut jobs = Vec::with_capacity(rt);
    for k in 0..rt {
        let mask = mask_for(rows_of(k))?.filter(|_| !unzeroed);
        // Row-limited programs only where the mask writes the padding rows.
        let row_programs = match limited(rows_of(k)).filter(|_| mask.is_some()) {
            Some(limit) => Some(programs_for(limit)?),
            None => None,
        };
        let (sub_exp_code, div_code, scale_code) = match &row_programs {
            Some((se, d, sc)) => (se, d, sc.as_ref()),
            None => (&sub_exp_code, &div_code, scale_code.as_ref()),
        };
        let mut gather = read_run(&rx, k * per, row_at).to_vec();
        if let Some(m) = &mask {
            gather.extend(read_run(m, 0, mask_at));
        }
        let scatter = vec![
            [
                record::WRITE_RUN,
                (k * per) as u32,
                per as u32,
                out_at as u32,
                0,
                0,
                0,
                0,
            ],
            ro.encode()[0],
            ro.encode()[1],
        ];
        let mut job = vec![Step::List {
            what: "softmax row gather",
            entries: gather,
        }];
        // A block is a list, a kernel and a list (`execution_groups`): two empty lists between
        // kernels, the one closing a block and the one opening the next.
        let then = |job: &mut Vec<Step>, step: Step, what: &'static str| {
            if job.len() > 1 {
                job.push(empty(what));
                job.push(empty(what));
            }
            job.push(step);
        };
        // Scaled, `x * scale` goes to the `e` slot and `e` to the row's: the slots swap.
        let (x_at, e_at) = match scale_code {
            Some(code) => {
                then(
                    &mut job,
                    kernel(Operands::Unary, code, None, None, row_at, e_at)?,
                    "softmax scale",
                );
                (e_at, row_at)
            }
            None => (row_at, e_at),
        };
        // `DIV` writes the result, or (masked) into `x`'s slot, `x` read by then.
        let divided_at = if mask.is_some() { x_at } else { out_at };
        then(
            &mut job,
            reduction(&inputs_max, &fin_max, x_at, max_at),
            "softmax maximum",
        );
        then(
            &mut job,
            kernel(
                sub_exp_operands,
                sub_exp_code,
                Some((max_at, true)),
                None,
                x_at,
                e_at,
            )?,
            "softmax sub_exp",
        );
        then(
            &mut job,
            reduction(&inputs_sum, &fin_sum, e_at, sum_at),
            "softmax sum",
        );
        then(
            &mut job,
            kernel(
                div_operands,
                div_code,
                Some((sum_at, true)),
                None,
                e_at,
                divided_at,
            )?,
            "softmax div",
        );
        if mask.is_some() {
            // `MASK_WHERE(A, B, C)`: `A`, or `C` where `B` is non-zero; `A` and `B` the mask.
            then(
                &mut job,
                kernel(
                    where_operands,
                    &where_code,
                    Some((mask_at, false)),
                    Some(divided_at),
                    mask_at,
                    out_at,
                )?,
                "softmax masked",
            );
        }
        job.push(Step::List {
            what: "softmax row scatter",
            entries: scatter,
        });
        share_semaphore_init(&mut job);
        jobs.push(job);
    }
    let desc = crate::graph::OpDesc::new(
        "softmax_short_rows",
        [x].into_iter().chain(masks.into_iter().flatten()),
        [&out],
    );
    Ok(Work { out, jobs, desc })
}

/// Most source tiles a row [`pick_normalize_rows`] takes: a router's scores over its experts
/// (Inkling's 128, four tiles), its list a few entries a tile and an index.
pub const PICK_NORMALIZE_TILES: usize = 16;

/// Whether [`pick_normalize_rows`] takes `k` picks a row of a `[rows, cols]` input: 2 to
/// `index::PICK_MANY_MAX` picks, up to [`PICK_NORMALIZE_TILES`] tiles a row, any rows.
pub fn pick_normalize_fits(rows: usize, cols: usize, k: usize) -> bool {
    rows > 0
        && (1..=32 * PICK_NORMALIZE_TILES).contains(&cols)
        && (2..=crate::index::PICK_MANY_MAX).contains(&k)
}

/// For the gate's negative control: the scale applied to the picks before the division
/// (`(p s) / sum`, a reordering a contract lever might make), not to the quotient.
#[doc(hidden)]
static PROBE_PICK_NORMALIZE_SCALE_FIRST: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// For `step323`'s negative control only: [`PROBE_PICK_NORMALIZE_SCALE_FIRST`].
#[doc(hidden)]
pub fn probe_pick_normalize_scale_first(on: bool) {
    PROBE_PICK_NORMALIZE_SCALE_FIRST.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// A router's weights from its picks (`docs/guide/mixture-of-experts.md`): `p = x[r, ids[r, j]]`,
/// then `p / (sum_j p + eps)`, then that times `scale` -- Burn's `x.gather(1, ids)`, `sum_dim(1)`,
/// `add_scalar(eps)`, the division by that column and `mul_scalar(scale)`, each step optional but
/// the pick, the sum and the division -- as one op. Inkling's router (`tt_models::inkling::route`,
/// both); a softmax router's renormalisation (`tt_models::moe::softmax_routing`, neither).
///
/// One job a tile row, on one unit: the mover picks into one tile where it lies in L1, as
/// [`crate::index::pick_many_jobs`] does but zeroing the output's padding with one `FILL` of it
/// (the separate op's output initialization is a `FILL` and a 1,024-word copy), then the
/// reduction's own programs (`sfpu::reduce::math_programs`, columns past `k` masked), `ADD_SCALAR`,
/// `DIV` by that column and `MUL_SCALAR` run on it in L1 (the programs `Session::eltwise` builds,
/// over whole tiles), and the mover writes the result. Bit for bit the separate ops, each
/// intermediate tile packed and unpacked raw FP32 in L1 where they pack and read it in GDDR. The
/// result's padding is what the kernels left (`Pad::Undefined`, as the separate ops leave it).
///
/// Refused unless [`pick_normalize_fits`] with `ids` `[rows, k]` I32 and `x` F32, and where a
/// kernel's program does not exist.
pub fn pick_normalize_rows(
    alloc: &mut DramAlloc,
    x: &DramTensor,
    ids: &DramTensor,
    eps: Option<f32>,
    scale: Option<f32>,
) -> Result<Work> {
    pick_normalize_check(x, ids)?;
    let out = DramTensor::alloc_elem(alloc, x.rows, ids.cols, Elem::F32)?;
    match pick_normalize_jobs(x, ids, &out, eps, scale, None, crate::l1::arena()) {
        Ok(jobs) => {
            let desc = crate::graph::OpDesc::new("pick_normalize_rows", [x, ids], [&out]);
            Ok(Work { out, jobs, desc })
        }
        Err(e) => {
            alloc.free(&out.placement);
            Err(e)
        }
    }
}

fn pick_normalize_check(x: &DramTensor, ids: &DramTensor) -> Result<()> {
    x.expect("a pick's normalisation", Elem::F32)?;
    ids.expect("a pick's normalisation indices", Elem::I32)?;
    let k = ids.cols;
    if !pick_normalize_fits(x.rows, x.cols, k) || ids.rows != x.rows {
        return Err(TensorError::Shape(format!(
            "a pick's normalisation of [{}, {}] by [{}, {k}] indices: 2 to {} picks a row, up to \
             {} columns",
            x.rows,
            x.cols,
            ids.rows,
            crate::index::PICK_MANY_MAX,
            32 * PICK_NORMALIZE_TILES
        )));
    }
    Ok(())
}

/// [`pick_normalize_rows`]' jobs, writing `out`, their slots planned in `arena`. With `from`
/// (`[indices, source]`, L1 slots this unit's job filled before them, one tile row): the indices'
/// tile and `x`'s tiles (from `source`, consecutive slots) are already in L1, and nothing is read.
fn pick_normalize_jobs(
    x: &DramTensor,
    ids: &DramTensor,
    out: &DramTensor,
    eps: Option<f32>,
    scale: Option<f32>,
    from: Option<[u64; 2]>,
    arena: tt_isa::l1::Region,
) -> Result<Vec<Job>> {
    use crate::sfpu::kernel::{self as sk, Formats, Operands};
    use crate::sfpu::ops::{code_for_rows_as, kind_sfpu, Broadcast};
    use crate::sfpu::reduce::{self, Axis, ReduceOp};
    use tt_isa::dm::{fill, op};
    pick_normalize_check(x, ids)?;
    let k = ids.cols;
    let scale_first = PROBE_PICK_NORMALIZE_SCALE_FIRST.load(std::sync::atomic::Ordering::Relaxed);
    let [rt, tiles] = x.grid();
    let fp32 = Formats::FP32;
    let program = |kind: u32, s: f32, bcast: Broadcast| {
        code_for_rows_as(kind, [s, 0.0], bcast, 32, fp32.out.quantized())
            .ok_or_else(|| TensorError::Shape(format!("no program for a pick's {kind:#x}")))
    };
    let (div_operands, div_code) = program(kind_sfpu::DIV, 0.0, Broadcast::Col)?;
    let add = eps
        .map(|s| program(crate::kind::ADD_SCALAR, s, Broadcast::None))
        .transpose()?;
    let mul = scale
        .map(|s| program(crate::kind::MUL_SCALAR, s, Broadcast::None))
        .transpose()?;
    let valid = k as u32;
    let (inputs_sum, _) = reduce::math_programs(ReduceOp::Sum, Axis::Cols, 1, valid);
    let fin_sum = finishing(ReduceOp::Sum, Axis::Cols, None).expect("a plain fold");
    let req = {
        let mut req = crate::l1::Requirements::new(1);
        let align = tt_isa::dram::ALIGN;
        req.scratch("pick indices", TILE_SLOT, align, 0..1);
        req.scratch(
            "pick source",
            PICK_SOURCE_TILES as u64 * TILE_SLOT,
            align,
            0..1,
        );
        for name in [
            "picks",
            "pick sum",
            "pick denominator",
            "pick quotient",
            "pick out",
        ] {
            req.scratch(name, TILE_SLOT, align, 0..1);
        }
        Arc::new(req)
    };
    let plan = req
        .plan(arena)
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let l1 = crate::l1::Placed::new(req, plan, 0);
    let [idx_at, src_at, picks_at, sum_at, den_at, quo_at, out_at] = [
        "pick indices",
        "pick source",
        "picks",
        "pick sum",
        "pick denominator",
        "pick quotient",
        "pick out",
    ]
    .map(|n| l1.addr(n));
    let planned_reduce =
        reduce::plan_layout(1, 1).map_err(|e| TensorError::Shape(e.to_string()))?;
    let reduction = |from: u64, to: u64| {
        let layout = reduce::Layout {
            in_at: from,
            out_at: to,
            ..planned_reduce.clone()
        };
        let (roles, loops) = reduce::roles_code(&layout, &inputs_sum, &fin_sum);
        Step::Kernel {
            roles: Arc::new(roles),
            init: layout.init.clone(),
            mop: Box::new([None; 3]),
            loops: Arc::new(loops),
            half: None,
        }
    };
    // An element-wise kernel over one tile: `b` a column held once, for a binary one.
    let kernel = |operands: Operands, code: &crate::code::Code, b: Option<u64>, a_at, to| {
        let planned =
            sk::plan_layout(1, operands).map_err(|e| TensorError::Shape(e.to_string()))?;
        let layout = sk::Layout {
            tiles: 1,
            a_at,
            b_at: b,
            b_once: b.is_some(),
            b_per: None,
            c_at: None,
            out_at: to,
            sems: planned.sems,
            init: planned.init,
        };
        let (roles, loops) = sk::roles_code_as(&layout, operands, code, fp32);
        Ok::<_, TensorError>(Step::Kernel {
            roles: Arc::new(roles),
            init: layout.init.clone(),
            mop: Box::new([None; 3]),
            loops: Arc::new(loops),
            half: None,
        })
    };
    let empty = |what: &'static str| Step::List {
        what,
        entries: Vec::new(),
    };
    let read = |range: tt_isa::dram::DramRange, at: u64| {
        [
            op::READ,
            range.channel().index() as u32,
            0,
            range.offset() as u32,
            at as u32,
            range.len() as u32,
            0,
            0,
        ]
    };
    if from.is_some() && rt != 1 {
        return Err(TensorError::Shape(format!(
            "a pick from L1 of [{}, {}]: one tile row",
            x.rows, x.cols
        )));
    }
    let idx_at = from.map_or(idx_at, |[i, _]| i);
    let ro = out.tensor_ref();
    let mut jobs = Vec::with_capacity(rt);
    for r in 0..rt {
        let rows = match (r + 1 == rt, x.rows % 32) {
            (true, v) if v != 0 => v,
            _ => 32,
        };
        let mut gather = Vec::new();
        if from.is_none() {
            gather.push(read(ids.tile(r, 0), idx_at));
        }
        gather.extend([
            // Every datum but the picks' `[rows, k]`, which the picks write.
            [
                op::FILL,
                0,
                fill::param(rows as u32, k as u32),
                picks_at as u32,
                0,
                0,
                0,
                0,
            ],
        ]);
        // Each group of up to `PICK_SOURCE_TILES` source tiles, consecutive in L1, one pick of
        // all `k` index columns into the picks' same columns (`op::INDEX_PICK`).
        for t0 in (0..tiles).step_by(PICK_SOURCE_TILES) {
            let n = (tiles - t0).min(PICK_SOURCE_TILES);
            let at = match from {
                Some([_, source]) => source + t0 as u64 * TILE_SLOT,
                None => {
                    for t in 0..n {
                        gather.push(read(x.tile(r, t0 + t), src_at + t as u64 * TILE_SLOT));
                    }
                    src_at
                }
            };
            gather.push([
                op::INDEX_PICK,
                idx_at as u32,
                at as u32,
                picks_at as u32,
                x.cols as u32,
                (t0 * 32) as u32,
                rows as u32,
                tt_isa::dm::index_pick_flags(4, k as u32, n as u32),
            ]);
        }
        let mut job = vec![Step::List {
            what: "pick gather",
            entries: gather,
        }];
        // A block is a list, a kernel and a list (`execution_groups`): two empty lists between
        // kernels, the one closing a block and the one opening the next.
        let then = |job: &mut Vec<Step>, step: Step, what: &'static str| {
            if job.len() > 1 {
                job.push(empty(what));
                job.push(empty(what));
            }
            job.push(step);
        };
        // The probe's reordering scales the picks first (into the quotient's slot).
        let num_at = match (&mul, scale_first) {
            (Some((o, code)), true) => {
                then(
                    &mut job,
                    kernel(*o, code, None, picks_at, quo_at)?,
                    "pick scaled",
                );
                quo_at
            }
            _ => picks_at,
        };
        then(&mut job, reduction(picks_at, sum_at), "pick sum");
        let den = match &add {
            Some((o, code)) => {
                then(
                    &mut job,
                    kernel(*o, code, None, sum_at, den_at)?,
                    "pick eps",
                );
                den_at
            }
            None => sum_at,
        };
        match (&mul, scale_first) {
            (Some((o, code)), false) => {
                let div = kernel(div_operands, &div_code, Some(den), num_at, quo_at)?;
                then(&mut job, div, "pick div");
                then(
                    &mut job,
                    kernel(*o, code, None, quo_at, out_at)?,
                    "pick scale",
                );
            }
            _ => {
                let div = kernel(div_operands, &div_code, Some(den), num_at, out_at)?;
                then(&mut job, div, "pick div");
            }
        }
        job.push(Step::List {
            what: "pick scatter",
            entries: vec![
                [record::WRITE_RUN, r as u32, 1, out_at as u32, 0, 0, 0, 0],
                ro.encode()[0],
                ro.encode()[1],
            ],
        });
        share_semaphore_init(&mut job);
        jobs.push(job);
    }
    Ok(jobs)
}

/// The source tiles one of [`pick_normalize_rows`]' picks reads (`op::INDEX_PICK`'s `tiles`):
/// a `[rows, 256]` row of tiles a pick, its slots 32 KiB of L1.
const PICK_SOURCE_TILES: usize = 8;

/// Rotary position embedding in the rotate-half layout, as one op: `x cos + rotate(x) sin` over
/// the `[rows, cols]` block `x`, whose columns are heads of `head` columns each, `cos` and `sin`
/// laid out as `x` is (each head's table row), `sin` carrying `rotate_half`'s sign. `rotate(x)`
/// is each head's halves swapped, read as `x`'s own tiles at the swapped place: no copy. Each job
/// is two kernels on its run of tiles, `MUL` then `MUL_ADD` (`c + a b`, two roundings): bit for
/// bit the product, the product and the sum. `head / 2` must be whole tiles. `out` is the result's
/// type: `Elem::BF16` rounds the sum once in `Dst` and packs it BF16 (a BF16 KV cache's keys),
/// bit for bit the F32 result narrowed.
pub fn rope_blocks(
    alloc: &mut DramAlloc,
    x: BlockOperand<'_>,
    cos: BlockOperand<'_>,
    sin: BlockOperand<'_>,
    head: usize,
    units: usize,
    out: Elem,
) -> Result<Work> {
    rope_blocks_into(alloc, x, cos, sin, head, units, out, None)
}

/// [`rope_blocks`] with its result written into `into` where given (a tensor the caller holds or
/// a column view of one, `DramTensor::cols_view`), of `x`'s block's dims and the element `out`:
/// tensor parallelism's RoPE on each card's heads into its columns of a whole-width tensor
/// (`docs/guide/multi-card.md`). The work's `out` then owns none of `into`'s slots.
#[allow(clippy::too_many_arguments)]
pub fn rope_blocks_into(
    alloc: &mut DramAlloc,
    x: BlockOperand<'_>,
    cos: BlockOperand<'_>,
    sin: BlockOperand<'_>,
    head: usize,
    units: usize,
    out: Elem,
    into: Option<&DramTensor>,
) -> Result<Work> {
    use crate::sfpu::kernel::{self as sk, Formats, Operands};
    use crate::sfpu::ops::{code_for_rows, code_for_rows_as, kind_sfpu, Broadcast};
    let last = match out {
        Elem::F32 => Formats::FP32,
        Elem::BF16 => Formats {
            bf16_in: false,
            out: bf16_result(),
        },
        other => {
            return Err(TensorError::Elem {
                op: "RoPE's result".into(),
                got: other,
                wants: Elem::F32,
            })
        }
    };
    let [rows, cols] = x.dims;
    if head == 0 || head % 64 != 0 || cols % head != 0 || [cos.dims, sin.dims] != [x.dims; 2] {
        return Err(TensorError::Shape(format!(
            "RoPE over [{rows}, {cols}] in heads of {head}: halves of whole tiles, tables of x's \
             shape"
        )));
    }
    for t in [x.tensor, cos.tensor, sin.tensor] {
        t.expect("RoPE", Elem::F32)?;
    }
    let what = "a RoPE operand";
    let (rx, rc, rs) = (
        x.tensor_ref(what)?,
        cos.tensor_ref(what)?,
        sin.tensor_ref(what)?,
    );
    let shape = x.shape_only();
    let [rt, ct] = shape.grid();
    let (dt, half) = (head / 32, head / 64);
    let live = eltwise_rows(kind_sfpu::MUL_ADD, rows);
    let (_, mul) = code_for_rows(crate::kind::MUL, [0.0, 0.0], Broadcast::None, live)
        .ok_or_else(|| TensorError::Shape("no MUL program".into()))?;
    let (_, mul_add) = code_for_rows_as(
        kind_sfpu::MUL_ADD,
        [0.0, 0.0],
        Broadcast::None,
        live,
        last.out.quantized(),
    )
    .ok_or_else(|| TensorError::Shape("no MUL_ADD program".into()))?;
    // A run's slots: `x`, `cos`, `rotate(x)`, `sin`, the product and the result.
    let group = (((crate::l1::arena().len() / TILE_SLOT) as usize) / 6).min(64);
    let elem = result_elem(kind_sfpu::MUL_ADD, last);
    let out = match into {
        Some(t) => {
            if [t.rows, t.cols] != [rows, cols] || t.elem != elem {
                return Err(TensorError::Shape(format!(
                    "RoPE's [{rows}, {cols}] {elem:?} result into a [{}, {}] {:?} tensor",
                    t.rows, t.cols, t.elem
                )));
            }
            t.alias()
        }
        None => DramTensor::alloc_elem(alloc, rows, cols, elem)?,
    };
    let ro = out.tensor_ref();
    let mut jobs = Vec::new();
    for run in runs(rt * ct, units, group) {
        let len = run.len();
        let slots = len as u64 * TILE_SLOT;
        let base = tt_isa::l1::DATA.base;
        let [x_at, c_at, r_at, s_at, p_at, o_at] = std::array::from_fn(|k| base + k as u64 * slots);
        crate::l1::note_planned_top(o_at + slots);
        let planned = |operands| {
            sk::plan_layout(len, operands).map_err(|e| TensorError::Shape(e.to_string()))
        };
        let (pb, pt) = (planned(Operands::Binary)?, planned(Operands::Ternary)?);
        let product = sk::Layout {
            tiles: len,
            a_at: x_at,
            b_at: Some(c_at),
            b_once: false,
            b_per: None,
            c_at: None,
            out_at: p_at,
            sems: pb.sems,
            init: pb.init,
        };
        let sum = sk::Layout {
            tiles: len,
            a_at: r_at,
            b_at: Some(s_at),
            b_once: false,
            b_per: None,
            c_at: Some(p_at),
            out_at: o_at,
            sems: pt.sems,
            init: pt.init,
        };
        let (product_roles, product_loops) = sk::roles_code(&product, Operands::Binary, &mul);
        let (sum_roles, sum_loops) = sk::roles_code_as(&sum, Operands::Ternary, &mul_add, last);
        let read_run = |r: &TensorRef, at: u64| {
            [
                [
                    record::READ_RUN,
                    run.start as u32,
                    len as u32,
                    at as u32,
                    0,
                    ct as u32,
                    0,
                    0,
                ],
                r.encode()[0],
                r.encode()[1],
            ]
        };
        let mut gather = read_run(&rx, x_at).to_vec();
        gather.extend(read_run(&rc, c_at));
        gather.extend(read_run(&rs, s_at));
        // `rotate(x)`'s tile `n` is `x`'s tile across the head's halves.
        for n in 0..len {
            let t = run.start + n;
            let (i, j) = (t / ct, t % ct);
            let (h, k) = (j / dt, j % dt);
            let src = x
                .tensor
                .tile(x.at[0] / 32 + i, x.at[1] / 32 + h * dt + (k + half) % dt);
            gather.push([
                tt_isa::dm::op::READ,
                src.channel().index() as u32,
                (n % tt_isa::dram::PORTS as usize) as u32,
                src.offset() as u32,
                (r_at + n as u64 * TILE_SLOT) as u32,
                TILE_SLOT as u32,
                0,
                0,
            ]);
        }
        let scatter = [
            [
                record::WRITE_RUN,
                run.start as u32,
                len as u32,
                o_at as u32,
                0,
                0,
                0,
                0,
            ],
            ro.encode()[0],
            ro.encode()[1],
        ];
        let kernel = |roles, loops, init| Step::Kernel {
            roles: Arc::new(roles),
            init,
            mop: Box::new([None; 3]),
            loops: Arc::new(loops),
            half: None,
        };
        let mut job = vec![
            Step::List {
                what: "rope gather",
                entries: gather,
            },
            kernel(product_roles, product_loops, product.init),
            Step::List {
                what: "rope product",
                entries: Vec::new(),
            },
            Step::List {
                what: "rope sum",
                entries: Vec::new(),
            },
            kernel(sum_roles, sum_loops, sum.init),
            Step::List {
                what: "rope scatter",
                entries: scatter.to_vec(),
            },
        ];
        share_semaphore_init(&mut job);
        jobs.push(job);
    }
    let desc = crate::graph::OpDesc::new("rope", [x.tensor, cos.tensor, sin.tensor], [&out]);
    Ok(Work { out, jobs, desc })
}

/// Most tiles of a row one partial of [`argmax_partials`] reads: its programs are a tile's each.
pub const ARGMAX_RUN_MAX: usize = 32;

/// Phase 1 of a row's argmax ([`crate::sfpu::select`]): the `[rows, cols]` F32 rows `a` (`rows`
/// 1..=32, one tile row: a decode step's logits, or a batch's) dealt in runs of tiles over
/// `units`, each run's best key and its index (the row's own column) for each row, in a tile of
/// the `[rows, 32 runs]` result. One row takes the one-row programs, more the `*_rows` ones.
pub fn argmax_partials(alloc: &mut DramAlloc, a: &DramTensor, units: usize) -> Result<Work> {
    argmax_partials_from(alloc, a, units, 0)
}

/// [`argmax_partials`] of `a` read as columns `first..first + cols` of a wider row: each index
/// counted from `first`, so it is the wider row's own column (tensor parallelism's argmax of one
/// card's columns, `a` a column view of them). The partials combine with any other part's of the
/// row as one row's would: the order is total (the key, then the smaller index).
pub fn argmax_partials_from(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    units: usize,
    first: usize,
) -> Result<Work> {
    use crate::sfpu::{reduce, select};
    a.expect("an argmax", Elem::F32)?;
    if !(1..=32).contains(&a.rows) || a.cols == 0 {
        return Err(TensorError::Shape(format!(
            "an argmax of [{}, {}]: one tile row of rows",
            a.rows, a.cols
        )));
    }
    let rows = a.rows;
    let ct = a.grid()[1];
    let all = runs(ct, units, ARGMAX_RUN_MAX);
    let out = DramTensor::alloc(alloc, rows, 32 * all.len())?;
    let (ra, ro) = (a.tensor_ref(), out.tensor_ref());
    let mut jobs = Vec::with_capacity(all.len());
    let last = first + a.cols - 1;
    let (body, fold) = match rows {
        1 => (select::accumulate(last), select::fold()),
        _ => (select::accumulate_rows(last, rows), select::fold_rows(rows)),
    };
    for (j, run) in all.into_iter().enumerate() {
        let len = run.len();
        let layout = match reduce::plan_layout(1, len) {
            Ok(l) => l,
            Err(e) => {
                alloc.free(&out.placement);
                return Err(TensorError::Shape(e.to_string()));
            }
        };
        let (roles, loops) = select::roles(
            &layout,
            len,
            &match rows {
                1 => select::prologue(first + 32 * run.start),
                _ => select::prologue_rows(first + 32 * run.start, rows),
            },
            &body,
            &fold,
        );
        let (roles, loops) = (Arc::new(roles), Arc::new(loops));
        let gather = [
            [
                record::READ_RUN,
                run.start as u32,
                len as u32,
                layout.in_at as u32,
                0,
                ct as u32,
                0,
                0,
            ],
            ra.encode()[0],
            ra.encode()[1],
        ];
        let scatter = [
            [
                record::WRITE_RUN,
                j as u32,
                1,
                layout.out_at as u32,
                0,
                0,
                0,
                0,
            ],
            ro.encode()[0],
            ro.encode()[1],
        ];
        jobs.push(vec![
            Step::List {
                what: "argmax gather",
                entries: gather.to_vec(),
            },
            Step::Kernel {
                roles,
                init: layout.init.clone(),
                mop: Box::new([None; 3]),
                loops,
                half: None,
            },
            Step::List {
                what: "argmax scatter",
                entries: scatter.to_vec(),
            },
        ]);
    }
    let desc = crate::graph::OpDesc::new("argmax_partials", [a], [&out]);
    Ok(Work { out, jobs, desc })
}

/// Each row's argmax of a `[rows, cols]` F32 `a` of any number of rows, at most [`ARGMAX_RUN_MAX`]
/// tiles wide, as an I32 `[rows, 1]`: one op, a job a tile row that folds its tiles and chooses
/// ([`crate::sfpu::select::fold_index_rows`]).
pub fn argmax_tall(alloc: &mut DramAlloc, a: &DramTensor) -> Result<Work> {
    use crate::sfpu::{reduce, select};
    a.expect("an argmax", Elem::F32)?;
    let [rt, ct] = a.grid();
    if a.rows == 0 || a.cols == 0 || ct > ARGMAX_RUN_MAX {
        return Err(TensorError::Shape(format!(
            "an argmax of [{}, {}] in one op: rows of at most {} columns",
            a.rows,
            a.cols,
            32 * ARGMAX_RUN_MAX
        )));
    }
    let layout = reduce::plan_layout(1, ct).map_err(|e| TensorError::Shape(e.to_string()))?;
    let kernel = |rows: usize| {
        let (roles, loops) = select::roles(
            &layout,
            ct,
            &select::prologue_rows(0, rows),
            &select::accumulate_rows(a.cols - 1, rows),
            &select::fold_index_rows(rows),
        );
        Step::Kernel {
            roles: Arc::new(roles),
            init: layout.init.clone(),
            mop: Box::new([None; 3]),
            loops: Arc::new(loops),
            half: None,
        }
    };
    let out = DramTensor::alloc_elem(alloc, a.rows, 1, Elem::I32)?;
    let run = |what: u32, t: &DramTensor, first: usize, n: usize, at: u64| {
        let r = t.tensor_ref().encode();
        let stride = t.grid()[1] as u32;
        vec![
            [what, first as u32, n as u32, at as u32, 0, stride, 0, 0],
            r[0],
            r[1],
        ]
    };
    let whole = kernel(32);
    let jobs = (0..rt)
        .map(|tr| {
            let rows = (a.rows - 32 * tr).min(32);
            vec![
                Step::List {
                    what: "argmax gather",
                    entries: run(record::READ_RUN, a, tr * ct, ct, layout.in_at),
                },
                if rows == 32 {
                    whole.clone()
                } else {
                    kernel(rows)
                },
                Step::List {
                    what: "argmax scatter",
                    entries: run(record::WRITE_RUN, &out, tr, 1, layout.out_at),
                },
            ]
        })
        .collect();
    let desc = crate::graph::OpDesc::new("argmax_tall", [a], [&out]);
    Ok(Work { out, jobs, desc })
}

/// Most partials one job of [`argmax_fold`] or [`argmax_choose`] reads: all of them sit in its L1
/// at once, and its unpacker's program is a tile's each. A row of up to 2,048 tiles (65,536
/// columns) has at most this many partials ([`ARGMAX_RUN_MAX`] tiles a run over at most
/// `ARGMAX_UNITS` units), so its choice is one job; a wider row's partials fold in levels first.
pub const ARGMAX_FAN_IN: usize = 64;

/// One job of a row's argmax past its partials: `tiles` of `partials` (each a best key in row 0
/// and its index in row 4, or for more rows each row's in its even and odd columns) in order, the best kept as [`crate::sfpu::select::combine`] keeps it,
/// then `finish`, written to tile `at` of `out`.
fn argmax_combine_job(
    partials: &DramTensor,
    tiles: std::ops::Range<usize>,
    out: &DramTensor,
    at: usize,
    finish: &[tt_isa::isa::Instruction],
) -> Result<Vec<Step>> {
    use crate::sfpu::{reduce, select};
    let (len, pt) = (tiles.len(), partials.grid()[1]);
    let layout = reduce::plan_layout(1, len).map_err(|e| TensorError::Shape(e.to_string()))?;
    let rows = partials.rows;
    let (prologue, combine) = match rows {
        1 => (select::choice_prologue(), select::combine()),
        _ => (
            select::choice_prologue_rows(rows),
            select::combine_rows(rows),
        ),
    };
    let (roles, loops) = select::roles(&layout, len, &prologue, &combine, finish);
    let (rp, ro) = (partials.tensor_ref(), out.tensor_ref());
    let gather = [
        [
            record::READ_RUN,
            tiles.start as u32,
            len as u32,
            layout.in_at as u32,
            0,
            pt as u32,
            0,
            0,
        ],
        rp.encode()[0],
        rp.encode()[1],
    ];
    let scatter = [
        [
            record::WRITE_RUN,
            at as u32,
            1,
            layout.out_at as u32,
            0,
            0,
            0,
            0,
        ],
        ro.encode()[0],
        ro.encode()[1],
    ];
    Ok(vec![
        Step::List {
            what: "argmax choice gather",
            entries: gather.to_vec(),
        },
        Step::Kernel {
            roles: Arc::new(roles),
            init: layout.init.clone(),
            mop: Box::new([None; 3]),
            loops: Arc::new(loops),
            half: None,
        },
        Step::List {
            what: "argmax choice scatter",
            entries: scatter.to_vec(),
        },
    ])
}

/// A middle level of a row's argmax, for more partials than one choice takes
/// ([`ARGMAX_FAN_IN`]): `partials` in runs of at most that many, each run's best written as a
/// partial again ([`crate::sfpu::select::partial_out`]), one job a run. The best is a total
/// order's and every index is the row's own column, so the levels choose what one choice over
/// every partial would.
pub fn argmax_fold(alloc: &mut DramAlloc, partials: &DramTensor) -> Result<Work> {
    let pt = partials.grid()[1];
    if !(1..=32).contains(&partials.rows) || pt <= ARGMAX_FAN_IN {
        return Err(TensorError::Shape(format!(
            "an argmax level over [{}, {}]: one tile row of more than {ARGMAX_FAN_IN} partials",
            partials.rows, partials.cols
        )));
    }
    let all = runs(pt, 1, ARGMAX_FAN_IN);
    let out = DramTensor::alloc(alloc, partials.rows, 32 * all.len())?;
    let finish = match partials.rows {
        1 => crate::sfpu::select::partial_out(),
        rows => crate::sfpu::select::partial_out_rows(rows),
    };
    let jobs = all
        .into_iter()
        .enumerate()
        .map(|(j, run)| argmax_combine_job(partials, run, &out, j, &finish))
        .collect::<Result<Vec<_>>>();
    match jobs {
        Ok(jobs) => Ok(Work {
            desc: crate::graph::OpDesc::new("argmax_fold", [partials], [&out]),
            out,
            jobs,
        }),
        Err(e) => {
            alloc.free(&out.placement);
            Err(e)
        }
    }
}

/// A row's partials (at most [`ARGMAX_FAN_IN`]) chosen among as one partial again, written to
/// tile `at` of `into` (an F32 tensor of the partials' rows the caller holds): one part of a row
/// split over cards, whose parts' partials, side by side, [`argmax_choose`] chooses among. The
/// work's `out` is an alias of `into`.
pub fn argmax_partial_into(partials: &DramTensor, into: &DramTensor, at: usize) -> Result<Work> {
    let pt = partials.grid()[1];
    let rows = partials.rows;
    if !(1..=32).contains(&rows) || pt == 0 || pt > ARGMAX_FAN_IN {
        return Err(TensorError::Shape(format!(
            "an argmax's partial over [{}, {}]: one tile row of at most {ARGMAX_FAN_IN} partials",
            partials.rows, partials.cols
        )));
    }
    into.expect("an argmax's partials", Elem::F32)?;
    if into.rows != rows || at >= into.grid()[1] {
        return Err(TensorError::Shape(format!(
            "an argmax's partial of {rows} rows into tile {at} of [{}, {}]",
            into.rows, into.cols
        )));
    }
    let finish = match rows {
        1 => crate::sfpu::select::partial_out(),
        _ => crate::sfpu::select::partial_out_rows(rows),
    };
    let job = argmax_combine_job(partials, 0..pt, into, at, &finish)?;
    Ok(Work {
        desc: crate::graph::OpDesc::new("argmax_partial", [partials], [into]),
        out: into.clone(),
        jobs: vec![job],
    })
}

/// Phase 2 of a row's argmax: one job over the partials' tiles, in order (at most
/// [`ARGMAX_FAN_IN`]; [`argmax_fold`] makes fewer); each row's chosen index as an I32 `[rows, 1]`.
pub fn argmax_choose(alloc: &mut DramAlloc, partials: &DramTensor) -> Result<Work> {
    let pt = partials.grid()[1];
    let rows = partials.rows;
    if !(1..=32).contains(&rows) || pt == 0 || pt > ARGMAX_FAN_IN {
        return Err(TensorError::Shape(format!(
            "an argmax's choice over [{}, {}]: one tile row of at most {ARGMAX_FAN_IN} partials",
            partials.rows, partials.cols
        )));
    }
    let out = DramTensor::alloc_elem(alloc, rows, 1, Elem::I32)?;
    let finish = match rows {
        1 => crate::sfpu::select::index_out(),
        _ => crate::sfpu::select::index_out_rows(rows),
    };
    match argmax_combine_job(partials, 0..pt, &out, 0, &finish) {
        Ok(job) => Ok(Work {
            desc: crate::graph::OpDesc::new("argmax_choose", [partials], [&out]),
            out,
            jobs: vec![job],
        }),
        Err(e) => {
            alloc.free(&out.placement);
            Err(e)
        }
    }
}

/// [`top_k_ids`]' padding rules. It reads only each row's first `cols` columns (a column past the
/// end is the smallest key, never chosen) and computes the padding rows apart from the real ones,
/// so it needs nothing of the input's padding; its output's padding (columns `k..32`, rows past
/// the last) is undefined.
pub struct TopKIds;

impl OpPadding for TopKIds {
    fn requires(&self, _: usize) -> PadNeed {
        PadNeed::Any
    }
    fn produces(&self, _: &[&DramTensor]) -> Pad {
        Pad::Undefined
    }
}

/// Most tiles of a row one job of [`top_k_ids`] or [`top_k_partials`] reads: all of them sit in its
/// L1 at once, and its unpacker's program is a tile's each (as [`ARGMAX_RUN_MAX`]).
pub const TOP_K_RUN_MAX: usize = 32;

/// Most partials one job of [`top_k_fold`] or [`top_k_choose`] reads, all in its L1 at once (as
/// [`ARGMAX_FAN_IN`]): a row of up to `32 TOP_K_RUN_MAX TOP_K_FAN_IN` columns' partials are one
/// choice; a wider one's fold in levels first.
pub const TOP_K_FAN_IN: usize = 64;

/// One top-k job: row group `g` of tile row `tr` (which holds `rows` rows) of `input`, its tiles
/// `tiles`, through `prologue`, `body` a tile and `finish`, written to tile `(tr, at)` of `out`: the
/// whole tile where the tile row has one row group (four rows or fewer: the residency planner takes
/// such writes as it takes any op's), otherwise only the group's rows of the left face, and with
/// `both` of the right too (a partial's indices), each 256 bytes of face-rows.
#[allow(clippy::too_many_arguments)]
fn top_k_job(
    input: &DramTensor,
    group: [usize; 3],
    tiles: std::ops::Range<usize>,
    parts: [Vec<tt_isa::isa::Instruction>; 2],
    finish: &crate::code::Code,
    out: &DramTensor,
    at: usize,
    both: bool,
) -> Result<Job> {
    let arena = crate::l1::arena();
    top_k_job_in(input, group, tiles, parts, finish, out, at, both, arena).map(|(job, _)| job)
}

/// [`top_k_job`] with its slots planned in `arena`, and where they were placed: its input tiles
/// from `in_at`, its output tile at `out_at` ([`top_k_pick_normalize`] picks from them).
#[allow(clippy::too_many_arguments)]
fn top_k_job_in(
    input: &DramTensor,
    [tr, g, rows]: [usize; 3],
    tiles: std::ops::Range<usize>,
    [prologue, body]: [Vec<tt_isa::isa::Instruction>; 2],
    finish: &crate::code::Code,
    out: &DramTensor,
    at: usize,
    both: bool,
    arena: tt_isa::l1::Region,
) -> Result<(Job, crate::sfpu::reduce::Layout)> {
    use crate::sfpu::{reduce, topk};
    use tt_isa::dm::{op, TILE_DATA};
    let layout = reduce::plan_layout_in(1, tiles.len(), arena)
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (roles, loops) = topk::roles(&layout, tiles.len(), &prologue, &body, finish);
    let ict = input.grid()[1];
    let ri = input.tensor_ref().encode();
    let gather = vec![
        [
            record::READ_RUN,
            (tr * ict + tiles.start) as u32,
            tiles.len() as u32,
            layout.in_at as u32,
            0,
            ict as u32,
            0,
            0,
        ],
        ri[0],
        ri[1],
    ];
    let oct = out.grid()[1];
    let write = if rows <= 4 {
        let ro = out.tensor_ref().encode();
        vec![
            [
                record::WRITE_RUN,
                (tr * oct + at) as u32,
                1,
                layout.out_at as u32,
                0,
                0,
                0,
                0,
            ],
            ro[0],
            ro[1],
        ]
    } else {
        let to = out.tile(tr, at);
        (0..if both { 2 } else { 1 })
            .map(|h| {
                let face_rows =
                    TILE_DATA + (((4 * g / 16) * 2 + h) * 1024 + (4 * g % 16) * 64) as u64;
                [
                    op::WRITE,
                    to.channel().index() as u32,
                    (g + h) as u32 % tt_isa::dram::PORTS as u32,
                    (to.offset() + face_rows) as u32,
                    (layout.out_at + face_rows) as u32,
                    256,
                    0,
                    0,
                ]
            })
            .collect()
    };
    let job = vec![
        Step::List {
            what: "top-k gather",
            entries: gather,
        },
        Step::Kernel {
            roles: Arc::new(roles),
            init: layout.init.clone(),
            mop: Box::new([None; 3]),
            loops: Arc::new(loops),
            half: None,
        },
        Step::List {
            what: "top-k write",
            entries: write,
        },
    ];
    Ok((job, layout))
}

/// Each tile row's rows and their row groups: `(tile row, group, rows in the tile row)`.
fn top_k_groups(rows: usize) -> impl Iterator<Item = [usize; 3]> {
    (0..rows.div_ceil(32)).flat_map(move |tr| {
        let n = (rows - 32 * tr).min(32);
        (0..n.div_ceil(4)).map(move |g| [tr, g, n])
    })
}

fn top_k_check(a: &DramTensor, k: usize) -> Result<()> {
    a.expect("a top-k", Elem::F32)?;
    if k == 0 || k > crate::sfpu::topk::MAX_K || k > a.cols {
        return Err(TensorError::Shape(format!(
            "a top-{k} of [{}, {}]: 1 to {} indices, at most the row's",
            a.rows,
            a.cols,
            crate::sfpu::topk::MAX_K
        )));
    }
    Ok(())
}

/// The indices of each row's `k` largest elements of the F32 `a` (`[rows, cols]`, at most
/// [`TOP_K_RUN_MAX`] tiles wide), ascending, as an I32 `[rows, k]` ([`crate::sfpu::topk`]: argmax's
/// order, the first of equal keys): one job a group of four rows of a tile row, over the row's
/// tiles. A wider row is [`top_k_partials`], then [`top_k_fold`] levels, then [`top_k_choose`]. The
/// result's padding is undefined. (Each job of a decode step's row writing only its rows, a traced
/// MoE's router made the residency planner's capture take minutes, `residency::assign`; its one job
/// writes the whole tile.)
pub fn top_k_ids(alloc: &mut DramAlloc, a: &DramTensor, k: usize) -> Result<Work> {
    use crate::sfpu::topk;
    top_k_check(a, k)?;
    let ct = a.grid()[1];
    if ct > TOP_K_RUN_MAX {
        return Err(TensorError::Shape(format!(
            "a top-{k} of [{}, {}] in one op: rows of at most {} columns (wider: partials first)",
            a.rows,
            a.cols,
            32 * TOP_K_RUN_MAX
        )));
    }
    let out = DramTensor::alloc_elem(alloc, a.rows, k, Elem::I32)?;
    let jobs = top_k_groups(a.rows)
        .map(|[tr, g, n]| {
            let parts = [topk::prologue(0, k), topk::accumulate(g, a.cols - 1, k)];
            top_k_job(
                a,
                [tr, g, n],
                0..ct,
                parts,
                &topk::finish(g, k),
                &out,
                0,
                false,
            )
        })
        .collect::<Result<Vec<_>>>();
    match jobs {
        Ok(jobs) => {
            let desc = crate::graph::OpDesc::new("top-k ids", [a], [&out]);
            Ok(Work { out, jobs, desc })
        }
        Err(e) => {
            alloc.free(&out.placement);
            Err(e)
        }
    }
}

/// The columns each row leaves out when it keeps its `k` best ([`crate::sfpu::choose`]): `dense` is
/// [`pack_rows`]' result for rows of `cols` whole-tile F32 scores, `limits` an I32 `[rows, 1]`, row
/// `r`'s complete columns its first `limits[r]`. The result is a Bool in `dense`'s form, 1 where a
/// complete column is left out, its padding undefined. One job a row.
pub fn leave_out_rows(
    alloc: &mut DramAlloc,
    dense: &DramTensor,
    cols: usize,
    limits: &DramTensor,
    k: usize,
) -> Result<Work> {
    use crate::sfpu::choose;
    use tt_isa::dm::{op, TILE_DATA};
    dense.expect("a choice's scores", Elem::F32)?;
    limits.expect("a choice's limits", Elem::I32)?;
    let (rows, n) = (limits.rows, choose::tiles(cols));
    if cols == 0
        || n > choose::MAX_TILES
        || !(1..2048).contains(&k)
        || rows == 0
        || limits.cols != 1
        || dense.grid() != [rows * n, 1]
    {
        return Err(TensorError::Shape(format!(
            "the {k} best of {cols} columns a row: dense scores [{}, {}] and limits [{}, {}]; 1 to \
             2,047 of at most {} columns",
            dense.rows,
            dense.cols,
            limits.rows,
            limits.cols,
            1024 * choose::MAX_TILES
        )));
    }
    let layout = choose::plan_layout_in(n, crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (roles, loops) = choose::roles(&layout, cols, k);
    let (roles, loops) = (Arc::new(roles), Arc::new(loops));
    let out = DramTensor {
        elem: Elem::Bool,
        placement: alloc.alloc_slots(rows * n, TILE_SLOT)?,
        pad: std::cell::Cell::new(Pad::Undefined),
        ..*dense
    };
    let run = |what: u32, t: &DramTensor, r: usize, at: u64| {
        let t = t.tensor_ref().encode();
        [
            [what, (r * n) as u32, n as u32, at as u32, 0, 1, 0, 0],
            t[0],
            t[1],
        ]
    };
    let jobs = (0..rows)
        .map(|r| {
            let mut gather = run(record::READ_RUN, dense, r, layout.in_at).to_vec();
            // The face row that holds row `r`'s limit, to the slot's first.
            let (from, in_tile) = (limits.tile(r / 32, 0), r % 32);
            gather.push([
                op::READ,
                from.channel().index() as u32,
                (r % tt_isa::dram::PORTS as usize) as u32,
                (from.offset() + TILE_DATA) as u32
                    + (in_tile / 16 * 2048 + in_tile % 16 * 64) as u32,
                (layout.limit_at + TILE_DATA) as u32,
                64,
                0,
                0,
            ]);
            vec![
                Step::List {
                    what: "choice gather",
                    entries: gather,
                },
                Step::Kernel {
                    roles: roles.clone(),
                    init: layout.init.clone(),
                    mop: Box::new([None; 3]),
                    loops: loops.clone(),
                    half: None,
                },
                Step::List {
                    what: "choice write",
                    entries: run(record::WRITE_RUN, &out, r, layout.out_at).to_vec(),
                },
            ]
        })
        .collect();
    let desc = crate::graph::OpDesc::new("leave out", [dense, limits], [&out]);
    Ok(Work { out, jobs, desc })
}

/// Whether [`top_k_pick_normalize`] takes a router's `[rows, cols]` scores and `k`: one top-k job
/// (at most four rows) over a row [`top_k_ids`] takes in one op, and a pick
/// [`pick_normalize_fits`] takes.
pub fn top_k_pick_normalize_fits(rows: usize, cols: usize, k: usize) -> bool {
    (1..=4).contains(&rows)
        && cols.div_ceil(32) <= TOP_K_RUN_MAX
        && k <= crate::sfpu::topk::MAX_K
        && k <= cols
        && pick_normalize_fits(rows, cols, k)
}

/// A router's choice and its weights as one op on one unit, `(ids, weights)`: the indices of each
/// row's `k` largest elements of `select` ([`top_k_ids`]), then `source`'s elements at them
/// normalised ([`pick_normalize_rows`]: `p / (sum p + eps) * scale`) -- bit for bit those two
/// ops, the pick reading the top-k's indices from the tile its packer wrote and `source`'s tiles
/// from the slots its gather filled, where the two ops round-trip both through GDDR
/// (`docs/guide/mixture-of-experts.md`). `select` is `source` (one read) for
/// a softmax router (`tt_models::moe::softmax_routing`), `source` plus the selection bias for a
/// sigmoid router's (`sigmoid_routing`, Inkling's). The indices are written as [`top_k_ids`]
/// writes them, for the routed products. Refused unless [`top_k_pick_normalize_fits`].
pub fn top_k_pick_normalize(
    alloc: &mut DramAlloc,
    select: &DramTensor,
    source: &DramTensor,
    k: usize,
    eps: Option<f32>,
    scale: Option<f32>,
) -> Result<(Work, DramTensor)> {
    use crate::sfpu::topk;
    top_k_check(select, k)?;
    source.expect("a pick's normalisation", Elem::F32)?;
    if [source.rows, source.cols] != [select.rows, select.cols]
        || !top_k_pick_normalize_fits(select.rows, select.cols, k)
    {
        return Err(TensorError::Shape(format!(
            "a top-{k} and its pick of [{}, {}] from [{}, {}]: one to four rows of the same shape, \
             at most {} columns",
            select.rows,
            select.cols,
            source.rows,
            source.cols,
            32 * TOP_K_RUN_MAX.min(PICK_NORMALIZE_TILES)
        )));
    }
    let ct = select.grid()[1];
    let ids = DramTensor::alloc_elem(alloc, select.rows, k, Elem::I32)?;
    let out = match DramTensor::alloc_elem(alloc, select.rows, k, Elem::F32) {
        Ok(o) => o,
        Err(e) => {
            alloc.free(&ids.placement);
            return Err(e);
        }
    };
    let job = (|| {
        let arena = crate::l1::arena();
        let parts = [
            topk::prologue(0, k),
            topk::accumulate(0, select.cols - 1, k),
        ];
        let (mut job, layout) = top_k_job_in(
            select,
            [0, 0, select.rows],
            0..ct,
            parts,
            &topk::finish(0, k),
            &ids,
            0,
            false,
            arena,
        )?;
        let after = |a: u64| a.next_multiple_of(tt_isa::dram::ALIGN);
        let mut end = after((layout.in_at + ct as u64 * TILE_SLOT).max(layout.out_at + TILE_SLOT));
        let source_at = if source.placement == select.placement {
            layout.in_at
        } else {
            // `source`'s tiles beside `select`'s, read in the top-k's gather.
            let at = end;
            end = after(at + ct as u64 * TILE_SLOT);
            let Some(Step::List { entries, .. }) = job.first_mut() else {
                unreachable!("a top-k job begins with its gather");
            };
            let rs = source.tensor_ref().encode();
            entries.extend([
                [
                    record::READ_RUN,
                    0,
                    ct as u32,
                    at as u32,
                    0,
                    ct as u32,
                    0,
                    0,
                ],
                rs[0],
                rs[1],
            ]);
            at
        };
        if end >= arena.end {
            return Err(TensorError::Shape("a top-k's pick past the arena".into()));
        }
        let rest = tt_isa::l1::Region {
            name: arena.name,
            base: end,
            end: arena.end,
        };
        let mut pick = pick_normalize_jobs(
            source,
            &ids,
            &out,
            eps,
            scale,
            Some([layout.out_at, source_at]),
            rest,
        )?;
        job.append(&mut pick[0]);
        share_semaphore_init(&mut job);
        Ok(job)
    })();
    match job {
        Ok(job) => {
            let desc =
                crate::graph::OpDesc::new("top-k pick normalize", [select, source], [&ids, &out]);
            Ok((
                Work {
                    out,
                    jobs: vec![job],
                    desc,
                },
                ids,
            ))
        }
        Err(e) => {
            alloc.free(&out.placement);
            alloc.free(&ids.placement);
            Err(e)
        }
    }
}

/// A wide row's top-k, its first phase: each row's runs of tiles dealt over `units`
/// ([`runs`], at most [`TOP_K_RUN_MAX`] a run), each run's `k` best of each row as a partial tile
/// of the `[rows, 32 runs]` result (keys in columns `0..k`, the row's own indices, as floats, in
/// `16..16 + k`: [`crate::sfpu::topk::partial_finish`]).
pub fn top_k_partials(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    k: usize,
    units: usize,
) -> Result<Work> {
    use crate::sfpu::topk;
    top_k_check(a, k)?;
    let all = runs(a.grid()[1], units, TOP_K_RUN_MAX);
    let out = DramTensor::alloc(alloc, a.rows, 32 * all.len())?;
    let jobs = top_k_groups(a.rows)
        .flat_map(|[tr, g, n]| {
            all.iter()
                .enumerate()
                .map(move |(j, run)| ([tr, g, n], j, run.clone()))
        })
        .map(|(trg, j, run)| {
            let parts = [
                topk::prologue(32 * run.start, k),
                topk::accumulate(trg[1], a.cols - 1, k),
            ];
            top_k_job(
                a,
                trg,
                run,
                parts,
                &topk::partial_finish(trg[1], k),
                &out,
                j,
                true,
            )
        })
        .collect::<Result<Vec<_>>>();
    match jobs {
        Ok(jobs) => {
            let desc = crate::graph::OpDesc::new("top-k partials", [a], [&out]);
            Ok(Work { out, jobs, desc })
        }
        Err(e) => {
            alloc.free(&out.placement);
            Err(e)
        }
    }
}

/// A middle level of a wide row's top-k, for more partials than one choice takes
/// ([`TOP_K_FAN_IN`]), or for one that holds a row's `k` best with their values
/// ([`Session::top_k_pairs`](crate::session::Session::top_k_pairs)): each row's partials in runs of
/// at most that many, each run's `k` best a partial again. The order is total and every index the row's own, so the levels choose what one
/// choice over every partial would.
pub fn top_k_fold(alloc: &mut DramAlloc, partials: &DramTensor, k: usize) -> Result<Work> {
    use crate::sfpu::topk;
    let pt = partials.grid()[1];
    if pt < 2 || k == 0 || k > topk::MAX_K {
        return Err(TensorError::Shape(format!(
            "a top-{k} level over {pt} partials: at least two, up to {} a row",
            topk::MAX_K
        )));
    }
    let all = runs(pt, 1, TOP_K_FAN_IN);
    let out = DramTensor::alloc(alloc, partials.rows, 32 * all.len())?;
    let jobs = top_k_groups(partials.rows)
        .flat_map(|trg| {
            all.iter()
                .enumerate()
                .map(move |(j, run)| (trg, j, run.clone()))
        })
        .map(|(trg, j, run)| {
            let parts = [topk::prologue(0, k), topk::accumulate_pairs(trg[1], k)];
            top_k_job(
                partials,
                trg,
                run,
                parts,
                &topk::partial_finish(trg[1], k),
                &out,
                j,
                true,
            )
        })
        .collect::<Result<Vec<_>>>();
    match jobs {
        Ok(jobs) => {
            let desc = crate::graph::OpDesc::new("top-k fold", [partials], [&out]);
            Ok(Work { out, jobs, desc })
        }
        Err(e) => {
            alloc.free(&out.placement);
            Err(e)
        }
    }
}

/// A wide row's top-k, its choice: each row's partials (at most [`TOP_K_FAN_IN`];
/// [`top_k_fold`] makes fewer) merged, the `k` chosen indices ascending as an I32 `[rows, k]`.
pub fn top_k_choose(alloc: &mut DramAlloc, partials: &DramTensor, k: usize) -> Result<Work> {
    use crate::sfpu::topk;
    let pt = partials.grid()[1];
    if pt == 0 || pt > TOP_K_FAN_IN {
        return Err(TensorError::Shape(format!(
            "a top-k's choice over {pt} partials: 1 to {TOP_K_FAN_IN}"
        )));
    }
    let out = DramTensor::alloc_elem(alloc, partials.rows, k, Elem::I32)?;
    let jobs = top_k_groups(partials.rows)
        .map(|trg| {
            let parts = [topk::prologue(0, k), topk::accumulate_pairs(trg[1], k)];
            top_k_job(
                partials,
                trg,
                0..pt,
                parts,
                &topk::finish(trg[1], k),
                &out,
                0,
                false,
            )
        })
        .collect::<Result<Vec<_>>>();
    match jobs {
        Ok(jobs) => {
            let desc = crate::graph::OpDesc::new("top-k choose", [partials], [&out]);
            Ok(Work { out, jobs, desc })
        }
        Err(e) => {
            alloc.free(&out.placement);
            Err(e)
        }
    }
}

/// Inclusive scan down matrix rows. Each column tile is a job, so its
/// continuations stay on one unit. A WAIT protects every prior-output reload.
pub fn sfpu_scan(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    op: crate::sfpu::scan::ScanOp,
) -> Result<Work> {
    use crate::sfpu::{kernel, scan};
    use kernel::Operands;
    a.expect("a scan", op.elem())?;
    let [rt, ct] = a.grid();
    let first_layout =
        kernel::plan_layout(1, Operands::Unary).map_err(|e| TensorError::Shape(e.to_string()))?;
    let next_layout =
        kernel::plan_layout(1, Operands::Binary).map_err(|e| TensorError::Shape(e.to_string()))?;
    let first_roles = Arc::new(kernel::roles(
        &first_layout,
        Operands::Unary,
        &scan::program(op, true),
    ));
    let next_roles = Arc::new(kernel::roles(
        &next_layout,
        Operands::Binary,
        &scan::program(op, false),
    ));
    let out = DramTensor::alloc_elem(alloc, a.rows, a.cols, op.elem())?;
    let read = |tensor: &DramTensor, tile: usize, at: u64| {
        vec![
            [record::READ_RUN, tile as u32, 1, at as u32, 0, 0, 0, 0],
            tensor.tensor_ref().encode()[0],
            tensor.tensor_ref().encode()[1],
        ]
    };
    let mut jobs = Vec::new();
    for c in 0..ct {
        let mut steps = Vec::new();
        for r in 0..rt {
            let tile = r * ct + c;
            let layout = if r == 0 { &first_layout } else { &next_layout };
            let mut gather = read(a, tile, layout.a_at);
            if r > 0 {
                gather.insert(0, [tt_isa::dm::op::WAIT, 0, 0, 0, 0, 0, 0, 0]);
                gather.extend(read(&out, tile - ct, layout.b_at.expect("continuation B")));
            }
            steps.push(Step::List {
                what: "scan gather",
                entries: gather,
            });
            steps.push(Step::Kernel {
                roles: if r == 0 {
                    first_roles.clone()
                } else {
                    next_roles.clone()
                },
                init: layout.init.clone(),
                mop: Box::new([None; 3]),
                loops: Default::default(),
                half: None,
            });
            steps.push(Step::List {
                what: "scan scatter",
                entries: vec![
                    [
                        record::WRITE_RUN,
                        tile as u32,
                        1,
                        layout.out_at as u32,
                        0,
                        0,
                        0,
                        0,
                    ],
                    out.tensor_ref().encode()[0],
                    out.tensor_ref().encode()[1],
                ],
            });
        }
        jobs.push(steps);
    }
    let mut desc = crate::graph::OpDesc::new("scan", [a], [&out]);
    if rt > 1 {
        // Each tile row after the first reloads the row before it.
        desc = desc.reading(&out);
    }
    Ok(Work { out, jobs, desc })
}

pub(crate) type ReducePrograms = (
    crate::sfpu::reduce::Layout,
    Arc<[Vec<Instruction>; 3]>,
    Arc<[Vec<crate::code::Loop>; 3]>,
);

/// Most output tiles one reduce run may take, from the slots the data arena
/// (half of it, if `half`) holds and the role programs' length per output
/// tile; `None` if not even one fits.
/// An exact unary kind and its scalar's bits, applied to a reduction's result before its pack
/// ([`sfpu_reduce_then`]).
pub type ReduceThen = Option<(u32, u32)>;

/// A reduction's finishing program: the fold, then `then`'s kind in place on the result
/// (`sfpu::ops::exact_in_place`). `None` if `then` names no exact unary kind.
fn finishing(
    op: crate::sfpu::reduce::ReduceOp,
    axis: crate::sfpu::reduce::Axis,
    then: ReduceThen,
) -> Option<Vec<tt_isa::isa::Instruction>> {
    let mut fin = crate::sfpu::reduce::finish(op, axis);
    if let Some((kind, s)) = then {
        fin.extend(crate::sfpu::ops::exact_in_place(
            kind,
            [f32::from_bits(s), 0.0],
            crate::sfpu::kernel::OUT_ROW,
        )?);
    }
    Some(fin)
}

/// Whether a reduction of a `[rows, cols]` tensor over `axis` with `then` runs as one tile's
/// programs a run ([`sfpu_reduce_then`] takes it), not chunked.
pub fn reduce_then_fits(
    op: crate::sfpu::reduce::ReduceOp,
    axis: crate::sfpu::reduce::Axis,
    [rows, cols]: [usize; 2],
    then: ReduceThen,
) -> bool {
    use crate::sfpu::reduce::Axis;
    let (per, valid) = match axis {
        Axis::Cols => (cols.div_ceil(32), cols % 32),
        Axis::Rows => (rows.div_ceil(32), rows % 32),
    };
    let valid = if valid == 0 { 32 } else { valid as u32 };
    reduce_group(op, axis, per, valid, false, then).is_some()
}

pub(crate) fn reduce_group(
    op: crate::sfpu::reduce::ReduceOp,
    axis: crate::sfpu::reduce::Axis,
    per: usize,
    valid: u32,
    half: bool,
    then: ReduceThen,
) -> Option<usize> {
    use crate::sfpu::reduce::{Axis, ReduceOp};
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    // By the arena's end too (`crate::l1::arena`): a group is sized from it.
    type Key = (ReduceOp, Axis, usize, u32, bool, ReduceThen, u64);
    type Memo = Mutex<HashMap<Key, Option<usize>>>;
    static MEMO: OnceLock<Memo> = OnceLock::new();
    let key = (op, axis, per, valid, half, then, crate::l1::arena().end);
    let memo = MEMO.get_or_init(Default::default);
    if let Some(&g) = memo.lock().unwrap_or_else(|p| p.into_inner()).get(&key) {
        return g;
    }
    let g = measure_reduce_group(op, axis, per, valid, half, then);
    memo.lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(key, g);
    g
}

fn measure_reduce_group(
    op: crate::sfpu::reduce::ReduceOp,
    axis: crate::sfpu::reduce::Axis,
    per: usize,
    valid: u32,
    half: bool,
    then: ReduceThen,
) -> Option<usize> {
    use crate::sfpu::reduce::{math_programs, plan_layout, roles_code};
    const GROUP: usize = 64;
    let arena = if half {
        crate::matmul::half()
    } else {
        crate::l1::arena().len()
    };
    let slots = (arena / TILE_SLOT) as usize;
    let by_slots = slots / (per + 1);
    if by_slots == 0 {
        return None;
    }
    let (inputs, _) = math_programs(op, axis, per, valid);
    let fin = finishing(op, axis, then)?;
    // Measured, not the op's: not noted (`crate::l1::unnoted`), as an SFPU group's are.
    let lens = |n: usize| -> Option<[usize; 3]> {
        let layout = crate::l1::unnoted(|| plan_layout(n, per)).ok()?;
        // As stored: a repeated block once, with its loop table
        // (`sfpu::reduce::roles_code`).
        let (code, loops) = roles_code(&layout, &inputs, &fin);
        Some(std::array::from_fn(|t| code[t].len() + loops[t].len() + 1))
    };
    let max = tt_isa::mailbox::PROGRAM_MAX as usize;
    let one = lens(1)?;
    if one.iter().any(|&l| l > max) {
        return None;
    }
    if by_slots == 1 {
        return Some(1);
    }
    // Two outputs and three: looped, a further output costs nothing.
    let two = lens(2)?;
    if two.iter().any(|&l| l > max) {
        return Some(1);
    }
    if by_slots == 2 {
        return Some(2);
    }
    let three = lens(3)?;
    let by_program = (0..3)
        .map(|r| {
            let per_out = three[r].saturating_sub(two[r]);
            let fixed = two[r].saturating_sub(2 * per_out);
            (max - fixed).checked_div(per_out).unwrap_or(usize::MAX)
        })
        .min()
        .unwrap();
    Some(GROUP.min(by_slots).min(by_program).max(1))
}

/// One run's layout and role programs over the L1 it was given; `half` and `l1` as for
/// [`sfpu_programs`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn reduce_programs(
    op: crate::sfpu::reduce::ReduceOp,
    axis: crate::sfpu::reduce::Axis,
    len: usize,
    per: usize,
    valid: u32,
    half: Option<u8>,
    then: ReduceThen,
    l1: &crate::l1::Placed,
) -> Result<ReducePrograms> {
    use crate::sfpu::reduce::{math_programs, roles_code, Axis, Layout, ReduceOp};
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    type Key = (
        ReduceOp,
        Axis,
        usize,
        usize,
        u32,
        Option<u8>,
        ReduceThen,
        u64,
    );
    // By the arena's end too, which with `half` fixes where the layout was placed.
    type Memo = Mutex<HashMap<Key, ReducePrograms>>;
    static MEMO: OnceLock<Memo> = OnceLock::new();
    let key = (
        op,
        axis,
        len,
        per,
        valid,
        half,
        then,
        crate::l1::arena().end,
    );
    let memo = MEMO.get_or_init(Default::default);
    if let Some(p) = memo.lock().unwrap_or_else(|p| p.into_inner()).get(&key) {
        return Ok(p.clone());
    }
    let layout = Layout::placed(len, per, l1);
    let (inputs, _) = math_programs(op, axis, per, valid);
    let fin = finishing(op, axis, then)
        .ok_or_else(|| TensorError::Shape("a reduction's finishing kind is no exact one".into()))?;
    let (roles, loops) = roles_code(&layout, &inputs, &fin);
    let p = (layout.clone(), Arc::new(roles), Arc::new(loops));
    memo.lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(key, p.clone());
    Ok(p)
}

/// The sum over rows of `a`, as a `[1, cols]` tensor, in `burn-flex`'s order:
/// from `+0.0`, adding rows in order, on the SFPU
/// (`sfpu::reduce::accumulate_in_order`).
///
/// One run per group of output tiles when a column of `a`'s tiles fits one
/// ([`sfpu_reduce`]); otherwise in chunks of `ROW_CHUNK` row tiles, each
/// starting from the last's sums, all of a group's chunks one job on one unit.
pub fn sum_rows(
    alloc: &mut DramAlloc,
    a: &DramTensor,
    units: usize,
    overlap: Overlap,
) -> Result<Work> {
    use crate::sfpu::reduce::{chunk_roles, plan_chunk_layout, Axis, ReduceOp, ROW_CHUNK};
    a.expect("a sum over rows", Elem::F32)?;
    let [rt, ct] = a.grid();
    let valid = match (a.rows % 32) as u32 {
        0 => 32,
        v => v,
    };
    if reduce_group(ReduceOp::Sum, Axis::Rows, rt, valid, false, None).is_some() {
        return sfpu_reduce(alloc, a, ReduceOp::Sum, Axis::Rows, units, overlap);
    }
    // Longer columns stay plain: each chunk gathers the sums the chunk before
    // scattered, which a pipelined list would gather before they land.
    let group = chunk_group().ok_or_else(|| {
        TensorError::Shape("a chunk of a sum over rows does not fit one tile".into())
    })?;
    let out = DramTensor::alloc(alloc, 1, a.cols)?;
    let (ra, ro) = (a.tensor_ref(), out.tensor_ref());
    let mut jobs = Vec::new();
    for run in runs(ct, units, group) {
        let len = run.len();
        let c = match plan_chunk_layout(len) {
            Ok(c) => c,
            Err(e) => {
                alloc.free(&out.placement);
                return Err(TensorError::Shape(e.to_string()));
            }
        };
        let mut steps = Vec::new();
        for (i, r0) in (0..rt).step_by(ROW_CHUNK).enumerate() {
            let tiles = ROW_CHUNK.min(rt - r0);
            let last_valid = if r0 + tiles == rt { valid } else { 32 };
            let mut gather = Vec::new();
            if i > 0 {
                // Require NC release before reloading the prior sums.
                gather.push([tt_isa::dm::op::WAIT, 0, 0, 0, 0, 0, 0, 0]);
                // The last chunk's sums, read back from the output.
                gather.extend([
                    [
                        record::READ_RUN,
                        run.start as u32,
                        len as u32,
                        c.prior_at as u32,
                        0,
                        ct as u32,
                        0,
                        0,
                    ],
                    ro.encode()[0],
                    ro.encode()[1],
                ]);
            }
            for k in 0..len {
                let at = c.layout.in_at + (k * ROW_CHUNK) as u64 * TILE_SLOT;
                gather.extend([
                    [
                        record::READ_RUN,
                        ((run.start + k) * rt + r0) as u32,
                        tiles as u32,
                        at as u32,
                        4,
                        ct as u32,
                        rt as u32,
                        0,
                    ],
                    ra.encode()[0],
                    ra.encode()[1],
                ]);
            }
            steps.push(Step::List {
                what: "sum gather",
                entries: gather,
            });
            steps.push(Step::Kernel {
                roles: Arc::new(chunk_roles(&c, i > 0, tiles, last_valid)),
                init: c.layout.init.clone(),
                mop: Box::new([None; 3]),
                loops: Default::default(),
                half: None,
            });
            steps.push(Step::List {
                what: "sum scatter",
                entries: vec![
                    [
                        record::WRITE_RUN,
                        run.start as u32,
                        len as u32,
                        c.layout.out_at as u32,
                        0,
                        0,
                        0,
                        0,
                    ],
                    ro.encode()[0],
                    ro.encode()[1],
                ],
            });
        }
        jobs.push(steps);
    }
    let mut desc = crate::graph::OpDesc::new("sum_rows", [a], [&out]);
    if rt > ROW_CHUNK {
        // Each chunk after the first reloads the sums the last wrote.
        desc = desc.reading(&out);
    }
    Ok(Work { out, jobs, desc })
}

/// Reads of the tiles whose GDDR slots are `slots` into L1 slots from `at` on, in as few reads as
/// their placement allows: the tiles grouped by channel, each run of consecutive slots on one
/// channel one span, read as plain `READ`s of up to `MAX_REQUEST_BYTES` (a unit's read rate is set
/// by its entries, not their bytes: `docs/learnings/performance-log.md`, 2026-11-30), landing in
/// consecutive L1 slots. Returns the entries and each tile's L1 slot. An interleaved column of
/// tiles is a few spans (a matrix of 4 tile columns over 8 channels: its even rows on one channel,
/// its odd on another, each run consecutive); a placement without runs is a read a tile.
fn span_reads(slots: &[tt_isa::dram::DramRange], at: u64) -> Result<(Vec<[u32; 8]>, Vec<u64>)> {
    let max = tt_isa::noc::niu::MAX_REQUEST_BYTES as u64;
    let mut order: Vec<usize> = (0..slots.len()).collect();
    order.sort_by_key(|&k| (slots[k].channel().index(), slots[k].offset()));
    let mut addr = vec![0u64; slots.len()];
    let mut entries = Vec::new();
    let (mut next, mut i) = (at, 0);
    while i < order.len() {
        let first = slots[order[i]];
        if first.len() != TILE_SLOT || first.offset() % tt_isa::dram::ALIGN != next % 64 {
            return Err(TensorError::Shape(format!(
                "a span read of {} bytes at {:#x} into {next:#x}",
                first.len(),
                first.offset()
            )));
        }
        let mut j = i + 1;
        while j < order.len() {
            let (p, q) = (slots[order[j - 1]], slots[order[j]]);
            if q.channel() != p.channel() || q.offset() != p.offset() + TILE_SLOT {
                break;
            }
            j += 1;
        }
        for (n, &k) in order[i..j].iter().enumerate() {
            addr[k] = next + n as u64 * TILE_SLOT;
        }
        let bytes = (j - i) as u64 * TILE_SLOT;
        let mut done = 0;
        while done < bytes {
            let len = (bytes - done).min(max);
            entries.push([
                tt_isa::dm::op::READ,
                first.channel().index() as u32,
                (entries.len() % tt_isa::dram::PORTS as usize) as u32,
                (first.offset() + done) as u32,
                (next + done) as u32,
                len as u32,
                0,
                0,
            ]);
            done += len;
        }
        next += bytes;
        i = j;
    }
    Ok((entries, addr))
}

/// The column sums of `w`'s products with the column `x` broadcast across it, `[1, w.cols]`:
/// bit for bit `MUL` with `x` broadcast by column ([`crate::sfpu::ops::Broadcast::Col`]) then
/// [`sum_rows`] in `burn-flex`'s order, without the product in GDDR. One job a run of output
/// tile columns; each column's tile rows in chunks ([`products_chunks`]), a chunk's matrix and
/// column tiles read into one half of L1 while the last chunk's kernel works on the other
/// ([`crate::sfpu::reduce::roles_products`]), the running sums carried between them in L1.
/// Refused unless [`sum_products_fits`] (the caller composes the two ops). A router's scores
/// (`docs/guide/mixture-of-experts.md`).
pub fn sum_products_rows(
    alloc: &mut DramAlloc,
    w: &DramTensor,
    x: &DramTensor,
    units: usize,
) -> Result<Work> {
    if x.cols != 1 {
        return Err(TensorError::Shape(format!(
            "a sum of products of [{}, {}] by a column [{}, {}]",
            w.rows, w.cols, x.rows, x.cols
        )));
    }
    sum_products_columns(alloc, w, x, units)
}

/// [`sum_products_rows`] for each column of `x` (`[w.rows, n]`): column `j`'s sums (its products
/// with `w`, bit for bit as [`sum_products_rows`] sums column 0's) are row `32 j` of the result,
/// `[32 n, w.cols]` (`[1, w.cols]` for one column), each other row zero. One job a run of
/// (column, output tile column) pairs, each the one-column jobs' steps with column `j` broadcast
/// ([`crate::sfpu::reduce::accumulate_products_of_column`]): a router's `t` rows of logits as one
/// op, `x` its hidden rows transposed (`docs/guide/mixture-of-experts.md`). Refused as
/// [`sum_products_rows`] is.
pub fn sum_products_columns(
    alloc: &mut DramAlloc,
    w: &DramTensor,
    x: &DramTensor,
    units: usize,
) -> Result<Work> {
    use crate::sfpu::reduce::{
        accumulate_products_of_column, finish, products_prior, products_requirements,
        roles_products, Axis, ProductsLayout, ReduceOp,
    };
    w.expect("a sum of products' matrix", Elem::F32)?;
    x.expect("a sum of products' columns", Elem::F32)?;
    if x.rows != w.rows || x.cols == 0 {
        return Err(TensorError::Shape(format!(
            "a sum of products of [{}, {}] by columns [{}, {}]",
            w.rows, w.cols, x.rows, x.cols
        )));
    }
    let n = x.cols;
    if !sum_products_fits(w.rows, w.cols) {
        return Err(TensorError::Shape(format!(
            "a sum of products of [{}, {}]: a chunk of its column does not fit",
            w.rows, w.cols
        )));
    }
    if n > 1 {
        if let Some(work) = sum_products_lanes(alloc, w, x, units)? {
            return Ok(work);
        }
    }
    let [rt, ct] = w.grid();
    let valid = match (w.rows % 32) as u32 {
        0 => 32,
        v => v,
    };
    let chunks = products_chunks(rt);
    let kq = chunks.iter().map(|c| c.len()).max().unwrap_or(rt);
    let req = Arc::new(products_requirements(kq));
    let plan = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let l1 = crate::l1::Placed::new(req, plan, 0);
    let layout = ProductsLayout::placed(kq, &l1);
    let fin = finish(ReduceOp::Sum, Axis::Rows);
    let out = DramTensor::alloc(alloc, if n == 1 { 1 } else { 32 * n }, w.cols)?;
    let ro = out.tensor_ref();
    // The roles of chunk `k` of a column in half `h`, `x`'s column `j` broadcast, its tiles where
    // `at` says.
    let roles = |k: usize, h: usize, j: usize, at: &[[u64; 2]]| {
        let tiles = chunks[k].clone();
        let last = k + 1 == chunks.len();
        let mut inputs = Vec::new();
        if k > 0 {
            inputs.push(products_prior());
        }
        for n in tiles.clone() {
            let v = if n + 1 == rt { valid } else { 32 };
            inputs.push(accumulate_products_of_column(
                n == 0,
                n + 1 == rt,
                v,
                (j % 32) as u32,
            ));
        }
        let pack_at = if last {
            layout.out_at
        } else {
            layout.prior_at[h ^ 1]
        };
        let no_finish: [tt_isa::isa::Instruction; 0] = [];
        roles_products(
            &layout,
            h,
            (k > 0).then_some(layout.prior_at[h]),
            at,
            pack_at,
            &inputs,
            if last { &fin } else { &no_finish },
        )
    };
    let mut jobs = Vec::new();
    for run in runs(n * ct, units, ct) {
        let mut steps = Vec::new();
        let mut h = 0;
        for pair in run {
            // Column `j` of `x`, output tile column `col`.
            let (j, col) = (pair / ct, pair % ct);
            for (k, tiles) in chunks.iter().enumerate() {
                if pair > 0 || k > 0 {
                    h ^= 1;
                }
                // The chunk's matrix and column tiles, each in as few reads as their channels
                // allow ([`span_reads`]); the unpacker takes each where it landed.
                let w_slots: Vec<_> = tiles.clone().map(|r| w.tile(r, col)).collect();
                let x_slots: Vec<_> = tiles.clone().map(|r| x.tile(r, j / 32)).collect();
                let (mut gather, w_at) = span_reads(&w_slots, layout.w_at[h])?;
                let (x_reads, x_at) = span_reads(&x_slots, layout.x_at[h])?;
                gather.extend(x_reads);
                let at: Vec<[u64; 2]> = w_at.into_iter().zip(x_at).map(|(w, x)| [w, x]).collect();
                let (code, loops) = roles(k, h, j, &at);
                let scatter = if k + 1 == chunks.len() {
                    vec![
                        [
                            record::WRITE_RUN,
                            (j * ct + col) as u32,
                            1,
                            layout.out_at as u32,
                            0,
                            0,
                            0,
                            0,
                        ],
                        ro.encode()[0],
                        ro.encode()[1],
                    ]
                } else {
                    Vec::new()
                };
                steps.extend([
                    Step::List {
                        what: "products gather",
                        entries: gather,
                    },
                    Step::Kernel {
                        roles: Arc::new(code),
                        init: layout.init.clone(),
                        mop: Box::new([None; 3]),
                        loops: Arc::new(loops),
                        half: Some(h as u8),
                    },
                    Step::List {
                        what: "products scatter",
                        entries: scatter,
                    },
                ]);
            }
        }
        jobs.push(steps);
    }
    let name = if n == 1 {
        "sum_products_rows"
    } else {
        "sum_products_columns"
    };
    let desc = crate::graph::OpDesc::new(name, [w, x], [&out]);
    Ok(Work { out, jobs, desc })
}

/// Columns of `x` one job of [`sum_products_lanes`] carries at most: a half of an `x` tile's 32, so
/// a unit's math roles (one a column and chunk kind, ~2.5 KB each) fit its program cache.
pub const PRODUCTS_LANES: usize = 16;

/// [`sum_products_columns`] at many columns, the same result bit for bit: each job a run of up to
/// [`PRODUCTS_LANES`] columns of one `x` tile column against one output tile column, chunk by
/// chunk, each chunk's matrix and column tiles read once for all of the job's columns (not once a
/// column: 2.18 GB at Qwen4's 512-row router) and each column's
/// running sum carried in its own L1 slot. Each column's kernels are the one-column jobs' (the
/// same inputs in the same order), so only the order of the work changes. The tiles land in their
/// rows' order, so a kernel's program depends on its chunk and column alone. `None` where the
/// slots do not fit (the caller takes the one-column jobs).
fn sum_products_lanes(
    alloc: &mut DramAlloc,
    w: &DramTensor,
    x: &DramTensor,
    units: usize,
) -> Result<Option<Work>> {
    use crate::sfpu::reduce::{
        finish, lane_runs, products_lanes_requirements, roles_products_lanes, Axis, ProductsLayout,
        ReduceOp,
    };
    let n = x.cols;
    let [rt, ct] = w.grid();
    let valid = match (w.rows % 32) as u32 {
        0 => 32,
        v => v,
    };
    let chunks = products_chunks(rt);
    let kq = chunks.iter().map(|c| c.len()).max().unwrap_or(rt);
    let groups = n.div_ceil(32);
    // Columns a job: the most (up to `PRODUCTS_LANES`, dividing 32) that still give every unit a job.
    let mut lanes = PRODUCTS_LANES;
    while lanes > 1 && ct * groups * (32 / lanes) < units {
        lanes /= 2;
    }
    // Two sets of `lanes` slots, a queue's jobs alternating: a job's first kernels pack where the
    // queue's last job but one scattered from, which the output credits (two batches) have released.
    let req = Arc::new(products_lanes_requirements(kq, 2 * lanes));
    let Ok(plan) = req.plan(crate::l1::arena()) else {
        return Ok(None);
    };
    let l1 = crate::l1::Placed::new(req, plan, 0);
    let layout = ProductsLayout::placed(kq, &l1);
    let prior_base = l1.addr("products prior");
    let fin = finish(ReduceOp::Sum, Axis::Rows);
    let no_finish: [tt_isa::isa::Instruction; 0] = [];
    let out = DramTensor::alloc(alloc, 32 * n, w.cols)?;
    let ro = out.tensor_ref();
    let subsets = 32 / lanes;
    // Job `p subsets + s`: subset `s` of the columns of pair `p` (`x` tile column `p / ct`, output
    // tile column `p % ct`). A unit takes every `width`-th job, so with `width` a multiple of
    // `subsets` each unit keeps one subset (one set of math roles).
    let jobs_n = groups * ct * subsets;
    let width = units.clamp(1, jobs_n);
    // Each queue's last half: a chunk's tiles go to the other half from the one the queue's last
    // kernel read, whichever job that was (a queue's jobs run as one stream).
    let mut last_half = vec![1usize; width];
    let mut last_set = vec![1usize; width];
    let mut jobs = Vec::with_capacity(jobs_n);
    for job in 0..jobs_n {
        let (p, s) = (job / subsets, job % subsets);
        let (g, col) = (p / ct, p % ct);
        let cols: Vec<usize> = (32 * g + s * lanes..(32 * g + (s + 1) * lanes).min(n)).collect();
        let mut steps = Vec::new();
        if cols.is_empty() {
            jobs.push(steps);
            continue;
        }
        let q = job % width;
        last_set[q] ^= 1;
        let slots = prior_base + (last_set[q] * lanes) as u64 * TILE_SLOT;
        let tile_cols: Vec<u32> = cols.iter().map(|&j| (j % 32) as u32).collect();
        let (runs, order) = lane_runs(&tile_cols);
        for (k, tiles) in chunks.iter().enumerate() {
            let h = last_half[q] ^ 1;
            last_half[q] = h;
            let last = k + 1 == chunks.len();
            // The chunk's tiles, each in its own read, slot `i` of the half row `tiles.start + i`.
            let mut gather = Vec::with_capacity(2 * tiles.len());
            let mut at = Vec::with_capacity(tiles.len());
            for (i, r) in tiles.clone().enumerate() {
                let (wa, xa) = (
                    layout.w_at[h] + i as u64 * TILE_SLOT,
                    layout.x_at[h] + i as u64 * TILE_SLOT,
                );
                gather.extend(span_reads(&[w.tile(r, col)], wa)?.0);
                gather.extend(span_reads(&[x.tile(r, g)], xa)?.0);
                at.push([wa, xa]);
            }
            // One kernel takes all the job's columns, each from its own slot.
            let (code, loops) = roles_products_lanes(
                &layout,
                h,
                k > 0,
                &at,
                tiles.clone(),
                rt,
                valid,
                &runs,
                slots,
                if last { &fin } else { &no_finish },
            );
            let scatter = if last {
                order
                    .iter()
                    .enumerate()
                    .flat_map(|(i, &c)| {
                        let j = 32 * g + c as usize;
                        [
                            [
                                record::WRITE_RUN,
                                (j * ct + col) as u32,
                                1,
                                (slots + i as u64 * TILE_SLOT) as u32,
                                0,
                                0,
                                0,
                                0,
                            ],
                            ro.encode()[0],
                            ro.encode()[1],
                        ]
                    })
                    .collect()
            } else {
                Vec::new()
            };
            // Blocks alternate their halves as a group's must; the reads' half is the chunk's,
            // which the last chunk's kernel did not read.
            steps.extend([
                Step::List {
                    what: "products gather",
                    entries: gather,
                },
                Step::Kernel {
                    roles: Arc::new(code),
                    init: layout.init.clone(),
                    mop: Box::new([None; 3]),
                    loops: Arc::new(loops),
                    half: Some(((steps.len() / 3) % 2) as u8),
                },
                Step::List {
                    what: "products scatter",
                    entries: scatter,
                },
            ]);
        }
        jobs.push(steps);
    }
    let desc = crate::graph::OpDesc::new("sum_products_columns", [w, x], [&out]);
    Ok(Some(Work { out, jobs, desc }))
}

/// The most tile rows a chunk of [`sum_products_rows`] takes.
pub const PRODUCTS_CHUNK: usize = 24;

/// A column's `rt` tile rows as [`sum_products_rows`]' chunks: as few as [`PRODUCTS_CHUNK`]
/// allows, of near-equal size, each at least three (a first input, a middle, a last).
pub fn products_chunks(rt: usize) -> Vec<std::ops::Range<usize>> {
    let n = rt.div_ceil(PRODUCTS_CHUNK).min(rt / 3).max(1);
    (0..n).map(|i| i * rt / n..(i + 1) * rt / n).collect()
}

/// Whether [`sum_products_rows`] takes a `[rows, cols]` matrix: at least three tile rows (a
/// first input, a middle, a last), and a chunk's slots in the data arena.
pub fn sum_products_fits(rows: usize, cols: usize) -> bool {
    let rt = rows.div_ceil(32);
    let kq = products_chunks(rt)
        .iter()
        .map(|c| c.len())
        .max()
        .unwrap_or(0);
    rows > 0
        && cols > 0
        && rt >= 3
        && crate::sfpu::reduce::products_requirements(kq)
            .plan(crate::l1::arena())
            .is_ok()
}

/// Most output tiles one chunk of a long sum over rows may take: by the
/// arena's slots (a prior, `ROW_CHUNK` inputs and an output each) and by the
/// role programs' length; `None` if not even one fits.
fn chunk_group() -> Option<usize> {
    use crate::sfpu::reduce::{chunk_roles, plan_chunk_layout, ROW_CHUNK};
    // By the arena's end (`crate::l1::arena`).
    static MEMO: std::sync::Mutex<std::collections::BTreeMap<u64, Option<usize>>> =
        std::sync::Mutex::new(std::collections::BTreeMap::new());
    let arena = crate::l1::arena();
    if let Some(&g) = MEMO
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get(&arena.end)
    {
        return g;
    }
    let g = (|| {
        let slots = (arena.len() / TILE_SLOT) as usize;
        let by_slots = slots / (ROW_CHUNK + 2);
        let lens = |n: usize| -> Option<[usize; 3]> {
            let c = plan_chunk_layout(n).ok()?;
            Some(chunk_roles(&c, true, ROW_CHUNK, 32).map(|p| p.len()))
        };
        let max = tt_isa::mailbox::PROGRAM_MAX as usize;
        let one = lens(1)?;
        if by_slots == 0 || one.iter().any(|&l| l > max) {
            return None;
        }
        let two = lens(2)?;
        let by_program = (0..3)
            .map(|r| {
                let per_out = (two[r] - one[r]).max(1);
                (max - (one[r] - per_out)) / per_out
            })
            .min()
            .unwrap();
        Some(64.min(by_slots).min(by_program).max(1))
    })();
    MEMO.lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(arena.end, g);
    g
}

/// [`sum_rows`]'s padding rules. It reads only a ragged tensor's valid rows
/// (`record::SUM`), so it needs nothing of the input's padding; its output's
/// padding rows are zeroed, and its padding columns are sums of the input's.
pub struct SumRows;

impl OpPadding for SumRows {
    fn requires(&self, _: usize) -> PadNeed {
        PadNeed::Any
    }
    fn produces(&self, inputs: &[&DramTensor]) -> Pad {
        let a = inputs[0];
        if a.pad() == Pad::Zero || a.cols % 32 == 0 {
            Pad::Zero
        } else {
            Pad::Undefined
        }
    }
}

/// [`matmul_dram`]'s padding rules. The Matrix Unit runs over whole tiles, so
/// both operands' padding along `K` enters every product; zero there, and
/// along `M` and `N`, gives zero in the output's padding too.
pub struct MatmulPadding;

impl OpPadding for MatmulPadding {
    fn requires(&self, _: usize) -> PadNeed {
        PadNeed::Zero
    }
    fn produces(&self, _: &[&DramTensor]) -> Pad {
        Pad::Zero
    }
}

/// For `op(A) @ op(B)`, per operand: is its `K` whole tiles while it has padding
/// elsewhere? Then its padding is all off `K` -- `op(A)`'s past `M`, `op(B)`'s past
/// `N` -- where it reaches only the output's padding rows (columns), never a real
/// datum, so the operand needs no refill whatever it holds there; the output's
/// padding is then undefined unless the operand's was zero. `false` for an
/// operand with no padding at all, or with padding along `K`, which the matmul
/// needs zero ([`MatmulPadding`]).
pub fn matmul_padding_off_k(
    a: &DramTensor,
    a_transposed: bool,
    b: &DramTensor,
    b_transposed: bool,
) -> [bool; 2] {
    // `(K, the other)` of each operand as stored.
    let (ak, am) = if a_transposed {
        (a.rows, a.cols)
    } else {
        (a.cols, a.rows)
    };
    let (bk, bn) = if b_transposed {
        (b.cols, b.rows)
    } else {
        (b.rows, b.cols)
    };
    [ak % 32 == 0 && am % 32 != 0, bk % 32 == 0 && bn % 32 != 0]
}

impl Eltwise {
    /// For the S2 kinds (10.2c): does a zero `a` -- with `b`, `c` zero where
    /// `b_zero`, `c_zero` say -- give a zero (of either sign)? From each op's
    /// algebra, its scalars known.
    fn zero_at_zero(&self, kind: u32, b_zero: bool, c_zero: bool) -> bool {
        use crate::sfpu::ops::{ieee_compare, kind_sfpu::*};
        let (s, s2) = (self.scalar, self.scalar2);
        let is_zero = |x: f32| x.to_bits() & 0x7fff_ffff == 0;
        match kind {
            NEG | ABS | SIGN | LEAKY_RELU | PRELU | IS_NAN | IS_INF => true,
            // `f32::clamp`: `0` stays where `min <= 0 <= max`.
            CLAMP => s <= 0.0 && 0.0 <= s2,
            // The scalar where it is not below (above) zero, `x` for a NaN one.
            CLAMP_MIN => s.is_nan() || s <= 0.0,
            CLAMP_MAX => s.is_nan() || s >= 0.0,
            // `alpha * 0 + beta`, clamped: `beta` (or zero) where `beta <= 0`.
            HARD_SIGMOID => s.is_finite() && s2 <= 0.0,
            EQ..=LE => b_zero && !ieee_compare(kind, 0.0, 0.0),
            EQ_S..=LE_S => !ieee_compare(kind, 0.0, s),
            MASK_FILL => b_zero || is_zero(s),
            MASK_WHERE => b_zero || c_zero,
            // Raw words, so zero is the all-zero word alone (the
            // float kinds' `-0.0` is `i32::MIN` here) and `|0| = 0`.
            INT_MASK_FILL | BOOL_MASK_FILL => b_zero || s.to_bits() == 0,
            INT_MASK_WHERE | BOOL_MASK_WHERE => b_zero || c_zero,
            INT_ABS => true,
            // 10.2d-f: `f(±0) = ±0`.
            SQRT | EXPM1 | TANH | ERF | GELU | SINH | ASINH | ATANH | SIN | TAN | ATAN | ASIN => {
                true
            }
            // The Approx twins of `tanh` and `gelu`.
            crate::sfpu::approx::kind::TANH | crate::sfpu::approx::kind::GELU => true,
            // `0^s = 0` for `s > 0`.
            POW_S => s > 0.0,
            // `g (1/2)` and `g 0 1`: zero with the gradient's padding.
            GELU_BACKWARD | SIGMOID_BACKWARD | LOG_SIGMOID_BACKWARD => b_zero,
            // `0 * 0.5`, then times `y`.
            SILU => true,
            SILU_MUL | crate::sfpu::approx::kind::SILU_MUL => b_zero,
            // `atan2(+0, +0) = +0`.
            ATAN2 => b_zero,
            // `((0 % s) + s) % s` is a zero (the sign of `s`) for a
            // finite nonzero `s`; a zero, infinite or NaN `s` gives NaN.
            REM_S => s.is_finite() && !is_zero(s),
            _ => false,
        }
    }
}

impl OpPadding for Eltwise {
    /// The data mover computes a tile's datums independently, so padding
    /// never reaches a real datum.
    fn requires(&self, _: usize) -> PadNeed {
        PadNeed::Any
    }
    fn produces(&self, inputs: &[&DramTensor]) -> Pad {
        use crate::kind;
        let zero = |i: usize| inputs.get(i).is_some_and(|t| t.pad() == Pad::Zero);
        // A broadcast operand goes into the padding of the dimension it is
        // broadcast along: `0 + b` there is `b`. With no padding along it, the
        // other dimension's padding is `0 (op) 0`, zero for `ADD` and `SUB`.
        if let (Some(a), Some(b)) = (inputs.first(), inputs.get(1)) {
            if (b.rows, b.cols) != (a.rows, a.cols) || self.kind == kind::ADD_ROW {
                let along_clear = if b.rows == 1 {
                    a.rows % 32 == 0
                } else {
                    a.cols % 32 == 0
                };
                use crate::sfpu::ops::kind_sfpu;
                // `0 && b` is false wherever `a`'s padding is, and so is
                // `mask ? 0 : 0`.
                let z = (self.kind == kind_sfpu::BOOL_AND && zero(0))
                    || (self.kind == kind_sfpu::MASK_FILL
                        && zero(0)
                        && self.scalar.to_bits() & 0x7fff_ffff == 0)
                    || (matches!(
                        self.kind,
                        kind_sfpu::INT_MASK_FILL | kind_sfpu::BOOL_MASK_FILL
                    ) && zero(0)
                        && self.scalar.to_bits() == 0)
                    || (matches!(
                        self.kind,
                        kind::ADD
                            | kind::SUB
                            | kind::ADD_ROW
                            | kind_sfpu::BOOL_OR
                            | kind_sfpu::BOOL_XOR
                    ) && zero(0)
                        && zero(1)
                        && along_clear);
                return if z { Pad::Zero } else { Pad::Undefined };
            }
        }
        let z = match self.kind {
            // `0 (op) 0` is a zero.
            kind::ADD | kind::SUB | kind::MUL => zero(0) && zero(1),
            // `0 * s` is a zero unless `s` is infinite or NaN.
            kind::MUL_SCALAR => zero(0) && self.scalar.is_finite(),
            // `0 + s` is a zero only if `s` is.
            kind::ADD_SCALAR => zero(0) && self.scalar == 0.0,
            kind::RELU => zero(0),
            // `a > 0 ? g : 0`: zero where either is.
            kind::RELU_BACKWARD => zero(0) || zero(1),
            // The row goes into every row, padding rows included; a tensor
            // with none keeps only padding columns, `0 + 0`.
            kind::ADD_ROW => zero(0) && zero(1) && inputs[0].rows % 32 == 0,
            // `false && b`, and `false || false`, `false != false`; `!false`
            // is true.
            crate::sfpu::ops::kind_sfpu::BOOL_AND => zero(0) || zero(1),
            crate::sfpu::ops::kind_sfpu::BOOL_OR | crate::sfpu::ops::kind_sfpu::BOOL_XOR => {
                zero(0) && zero(1)
            }
            k => zero(0) && self.zero_at_zero(k, zero(1), zero(2)),
        };
        if z {
            Pad::Zero
        } else {
            Pad::Undefined
        }
    }
}

/// `t`, bit for bit, into a tensor of its own: every tile read whole into L1
/// and its datums written out (`record::READ_RUN`, `record::WRITE_RUN`). Data
/// movement only, so any element type, denormals and NaN payloads included.
/// What a view needs before it can be refilled without touching its parent.
/// Its padding is the source tiles' -- the parent's data, for a view -- so
/// undefined unless `t`'s is zero.
pub fn copy(alloc: &mut DramAlloc, t: &DramTensor, units: usize) -> Result<Work> {
    let group = arena_group(128);
    let stage = staging("copy slots", group)?;
    let out = DramTensor::alloc_elem(alloc, t.rows, t.cols, t.elem)?;
    let [rt, ct] = t.grid();
    let (rs, ro) = (t.tensor_ref(), out.tensor_ref());
    let jobs = runs(rt * ct, units, group)
        .into_iter()
        .map(|run| {
            let (first, count) = (run.start as u32, run.len() as u32);
            // B reads the run into the slots; NC writes them out once the reads
            // have landed (the batch's credit).
            vec![Step::Transfer {
                what: "copy list",
                depth: 1,
                batches: vec![TransferBatch {
                    read: vec![
                        [
                            record::READ_RUN,
                            first,
                            count,
                            stage as u32,
                            0,
                            ct as u32,
                            0,
                            0,
                        ],
                        rs.encode()[0],
                        rs.encode()[1],
                    ],
                    write: vec![
                        [record::WRITE_RUN, first, count, stage as u32, 0, 0, 0, 0],
                        ro.encode()[0],
                        ro.encode()[1],
                    ],
                }],
            }]
        })
        .collect();
    let desc = crate::graph::OpDesc::new("copy", [t], [&out]);
    Ok(Work { out, jobs, desc })
}

/// Copy `src`, bit for bit, into an existing allocated tensor `dst`.
/// Both tensors must have matching dimensions and element type.
pub fn copy_into(src: &DramTensor, dst: &DramTensor, units: usize) -> Result<Work> {
    let (jobs, desc) = copy_all_into(&[(src, dst)], units)?;
    Ok(Work {
        out: dst.clone(),
        jobs,
        desc,
    })
}

/// Most pieces of tensors one batch of [`copy_all_into`] moves: three entries each on either side.
const COPY_PIECES: usize = TRANSFER_SIDE_MAX / 3;

/// Copy each `src`, bit for bit, into the existing tensor `dst` beside it, as one op: the tiles of all
/// pairs, one after another, dealt evenly over the units. The host writes a list a unit, where a copy a
/// pair would write one a unit for each pair. Each pair matches in dimensions and element type, and no
/// `dst` is another tensor of the call.
pub fn copy_all_into(
    pairs: &[(&DramTensor, &DramTensor)],
    units: usize,
) -> Result<(Vec<Job>, crate::graph::OpDesc)> {
    for (i, (src, dst)) in pairs.iter().enumerate() {
        if (src.rows, src.cols, src.elem) != (dst.rows, dst.cols, dst.elem) {
            return Err(TensorError::Shape(format!(
                "copy_into mismatched shapes/elem: src [{}, {}] {:?}, dst [{}, {}] {:?}",
                src.rows, src.cols, src.elem, dst.rows, dst.cols, dst.elem
            )));
        }
        let taken = |t: &DramTensor| t.placement.same_allocation(&dst.placement);
        let others = pairs.iter().enumerate().filter(|&(j, _)| j != i);
        if others.into_iter().any(|(_, (s, d))| taken(s) || taken(d)) {
            return Err(TensorError::Shape(format!(
                "copy_into: destination {i} of {} is another tensor of the same op",
                pairs.len()
            )));
        }
    }
    let group = arena_group(128);
    let stage = staging("copy slots", group)?;
    let tiles = pairs.iter().map(|(src, _)| src.grid().iter().product());
    let total: usize = tiles.clone().sum();
    // Where each pair's tiles begin among all of them.
    let starts: Vec<usize> = tiles
        .scan(0, |at, n: usize| Some(std::mem::replace(at, *at + n)))
        .collect();
    let batch = |pieces: &[(usize, std::ops::Range<usize>)], first: usize| {
        let (mut read, mut write) = (Vec::new(), Vec::new());
        for (pair, at) in pieces {
            let (src, dst) = pairs[*pair];
            let (tile, count) = ((at.start - starts[*pair]) as u32, at.len() as u32);
            let slot = (stage + (at.start - first) as u64 * TILE_SLOT) as u32;
            let cols = src.grid()[1] as u32;
            let (rs, ro) = (src.tensor_ref().encode(), dst.tensor_ref().encode());
            read.extend([
                [record::READ_RUN, tile, count, slot, 0, cols, 0, 0],
                rs[0],
                rs[1],
            ]);
            write.extend([
                [record::WRITE_RUN, tile, count, slot, 0, 0, 0, 0],
                ro[0],
                ro[1],
            ]);
        }
        TransferBatch { read, write }
    };
    let jobs = runs(total, units, group)
        .into_iter()
        .map(|run| {
            // The run's piece of each tensor it reaches into.
            let from = starts.partition_point(|&s| s <= run.start) - 1;
            let pieces: Vec<_> = (from..pairs.len())
                .take_while(|&p| starts[p] < run.end)
                .map(|p| {
                    let end = starts.get(p + 1).copied().unwrap_or(total);
                    (p, run.start.max(starts[p])..run.end.min(end))
                })
                .filter(|(_, at)| !at.is_empty())
                .collect();
            let batches = pieces.chunks(COPY_PIECES);
            vec![Step::Transfer {
                what: "copy_into list",
                depth: 1,
                batches: batches.map(|b| batch(b, run.start)).collect(),
            }]
        })
        .collect();
    // Each `dst` is written, never read: every tile of it whole.
    let desc = crate::graph::OpDesc::new(
        "copy_into",
        pairs.iter().map(|p| p.0),
        pairs.iter().map(|p| p.1),
    );
    Ok((jobs, desc))
}

/// One block a [`copy_blocks`] moves: `extent` elements of the output at
/// `to`, from the source's block at `from` -- of the same extent, or with
/// `transposed`, of the transposed extent, read as its transpose. Both
/// tile-aligned.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BlockMove {
    pub from: [usize; 2],
    pub to: [usize; 2],
    pub extent: [usize; 2],
    pub transposed: bool,
}

/// A new `dims` tensor of `t`'s type, assembled from blocks of `t`, bit for
/// bit: a reshape or permute that moves whole tiles -- a head's columns into
/// its own rows, and back, or a transpose of whole tiles -- as one copy. Each
/// block is read where it lies ([`record::READ_RUN`] over the block's grid,
/// transposing each tile if asked) and written where it goes
/// ([`record::WRITE_RUN`] over the same grid, on the output's ref moved to
/// the block). Refused unless every block is whole tiles inside both tensors
/// (a ragged edge only at a tensor's own edge) and the blocks cover the
/// output exactly once.
pub fn copy_blocks(
    alloc: &mut DramAlloc,
    t: &DramTensor,
    moves: &[BlockMove],
    dims: [usize; 2],
    units: usize,
) -> Result<Work> {
    copy_blocks_with(alloc, t, moves, dims, units, None, false)
}

/// [`copy_blocks`] into `into` where given (a tensor the caller holds or a column view of one, of
/// `dims` and `t`'s type), and with `partial`, blocks that need not cover the output: the tiles
/// no block names are left as they are (unwritten in a new tensor). Tensor parallelism's copy of
/// each card's blocks of a tensor whose cards hold different parts of it
/// (`docs/guide/multi-card.md`). No tile is written twice either way.
pub fn copy_blocks_with(
    alloc: &mut DramAlloc,
    t: &DramTensor,
    moves: &[BlockMove],
    [rows, cols]: [usize; 2],
    units: usize,
    into: Option<&DramTensor>,
    partial: bool,
) -> Result<Work> {
    let group = arena_group(128);
    let out = match into {
        Some(x) => {
            if [x.rows, x.cols] != [rows, cols] || x.elem != t.elem {
                return Err(TensorError::Shape(format!(
                    "a block copy's [{rows}, {cols}] {:?} result into a [{}, {}] {:?} tensor",
                    t.elem, x.rows, x.cols, x.elem
                )));
            }
            x.alias()
        }
        None => DramTensor::alloc_elem(alloc, rows, cols, t.elem)?,
    };
    let checked = (|| {
        let [ort, oct] = out.grid();
        let mut covered = vec![false; ort * oct];
        let mut refs = Vec::with_capacity(moves.len());
        for m in moves {
            let src_extent = if m.transposed {
                [m.extent[1], m.extent[0]]
            } else {
                m.extent
            };
            let rs = block_ref(t, m.from, src_extent, "a block copy's source")?;
            let ro = block_ref(&out, m.to, m.extent, "a block copy's destination")?;
            let [r0, c0] = [m.to[0] / 32, m.to[1] / 32];
            for i in r0..r0 + m.extent[0].div_ceil(32) {
                for j in c0..c0 + m.extent[1].div_ceil(32) {
                    if std::mem::replace(&mut covered[i * oct + j], true) {
                        return Err(TensorError::Shape(format!(
                            "a block copy writes output tile ({i}, {j}) twice"
                        )));
                    }
                }
            }
            refs.push((rs, ro, m.extent, m.transposed));
        }
        if let Some(n) = covered.iter().position(|c| !c).filter(|_| !partial) {
            return Err(TensorError::Shape(format!(
                "a block copy leaves output tile ({}, {}) unwritten",
                n / oct,
                n % oct
            )));
        }
        Ok(refs)
    })();
    let refs = match checked {
        Ok(r) => r,
        Err(e) => {
            alloc.free(&out.placement);
            return Err(e);
        }
    };
    let stage = staging("copy slots", group)?;
    let per = units.div_ceil(moves.len().max(1)).max(1);
    let mut jobs = Vec::new();
    for (rs, ro, [r, c], transposed) in refs {
        let ct = c.div_ceil(32);
        let flags = if transposed { 8 } else { 0 };
        for run in runs(r.div_ceil(32) * ct, per, group) {
            let (first, count) = (run.start as u32, run.len() as u32);
            jobs.push(vec![Step::Transfer {
                what: "block copy list",
                depth: 1,
                batches: vec![TransferBatch {
                    read: vec![
                        [
                            record::READ_RUN,
                            first,
                            count,
                            stage as u32,
                            flags,
                            ct as u32,
                            0,
                            0,
                        ],
                        rs.encode()[0],
                        rs.encode()[1],
                    ],
                    write: vec![
                        [
                            record::WRITE_RUN,
                            first,
                            count,
                            stage as u32,
                            0,
                            ct as u32,
                            0,
                            0,
                        ],
                        ro.encode()[0],
                        ro.encode()[1],
                    ],
                }],
            }]);
        }
    }
    let desc = crate::graph::OpDesc::new("copy_blocks", [t], [&out]);
    Ok(Work { out, jobs, desc })
}

/// Repack logical elements on the card, preserving every bit. `sources`
/// names a source coordinate for each output element in row-major order.
/// Only address metadata is built on the host; B copies words after aligned
/// tile reads and NC writes complete output tiles. Large maps are split into
/// ordered transfer batches, reloading the partially assembled output tile.
///
/// With `twin` (a one-row result's packed twin, [`packed_row_tensor`]'s `[cols / 32, 32]` F32),
/// each output tile's last batch also writes the tile's data row into it, from the slot its own
/// `WRITE_RUN` writes out ([`packed_twin_writes`]): a product's packed `A` then reads the row with
/// no packing op (`docs/learnings/performance-log.md`).
pub fn repack(
    alloc: &mut DramAlloc,
    t: &DramTensor,
    sources: &[[usize; 2]],
    [rows, cols]: [usize; 2],
    twin: Option<&DramTensor>,
) -> Result<Work> {
    let mapping: Vec<_> = sources.iter().copied().map(|at| (0, at)).collect();
    repack_many(alloc, &[t], &mapping, [rows, cols], twin)
}

/// The source tiles a [`repack_many`] batch reads before it copies: their reads are in flight
/// together.
const REPACK_SLOTS: usize = 32;

/// Whether element-wise ops take column-block operands (`docs/learnings/performance-log.md`): an
/// element-wise graph reads `x.reshape([.., k, w]) (op) s.reshape([.., k, 1])` as one op over `x`
/// as it lies, `s` spread ([`spread_cols`]), and a one-row routed product reads its `A`'s packed
/// twin where it has one. On, kept on 2026-12-09 (-3.18% one card, -3.46% two); off only through
/// [`set_column_blocks`], for gates comparing against the old path (the reshapes copy, the product
/// packs its `A`).
pub fn column_blocks() -> bool {
    COLUMN_BLOCKS.load(std::sync::atomic::Ordering::Relaxed)
}

/// [`column_blocks`] set for this process: gates comparing the two paths. Dev-facing.
#[doc(hidden)]
pub fn set_column_blocks(on: bool) {
    COLUMN_BLOCKS.store(on, std::sync::atomic::Ordering::Relaxed);
}

static COLUMN_BLOCKS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Whether every one-row result writes its packed twin (`docs/learnings/performance-log.md`;
/// on): a native repack's one-row result ([`repack_many`]), a reducing chain's one-row
/// result (its twin sized by the result's rows, not its operand's), and, in a capture, a product's
/// one-row `A` that the capture neither made nor wrote (a constant: its pack made once, outside the
/// capture, and kept as the operand's twin). On; [`set_row_twins`] turns it off for gates
/// comparing the old path (a `pack_row` before each such product).
pub fn row_twins() -> bool {
    ROW_TWINS.load(std::sync::atomic::Ordering::Relaxed)
}

/// [`row_twins`] set for this process: gates comparing the two paths. Dev-facing.
#[doc(hidden)]
pub fn set_row_twins(on: bool) {
    ROW_TWINS.store(on, std::sync::atomic::Ordering::Relaxed);
}

static ROW_TWINS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

static PROBE_TWIN_ROW_SHIFT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A negative control for gates: every [`packed_twin_writes`] takes its tile's data from the face
/// row after the one that holds it (row 1, not row 0), so a twin's reader reads another row.
/// **Results wrong.** Process-wide; never for real work.
#[doc(hidden)]
pub fn probe_twin_row_shift(on: bool) {
    PROBE_TWIN_ROW_SHIFT.store(on, std::sync::atomic::Ordering::Relaxed);
}

static PROBE_SPREAD_ROTATED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A negative control for gates: [`spread_cols`] gives block `j` the column of block
/// `(j + 1) % k`. Dev-facing.
#[doc(hidden)]
pub fn probe_spread_rotated(on: bool) {
    PROBE_SPREAD_ROTATED.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// `t` (`[rows, k]`, 32-bit) laid out as a column-block operand (`tile_op::Dim::Blocks`,
/// `tile_op::eltwise_spread`): `[ceil(rows / 32) k 32, 32]`, its tile `i k + j` holding, in every
/// datum of its row `r`, `t`'s datum `(32 i + r, j)` -- the value row `32 i + r` takes over block
/// `j` of a `[rows, k by 32]` tensor, a tile of it beside each of that block's `by` tiles. Rows
/// past `t`'s are left undefined. A job an output tile: the source tile read, then two copies a
/// row (`op::COPY_WORDS` with a source stride of 0: a face row of 16 datums from one), the tile
/// written. Data movement only, bit for bit.
pub fn spread_cols(alloc: &mut DramAlloc, t: &DramTensor) -> Result<Work> {
    use tt_isa::dm::{face_index, op, TILE_DATA};
    if t.rows == 0 || t.cols == 0 || !matches!(t.elem, Elem::F32 | Elem::I32) {
        return Err(TensorError::Shape(format!(
            "a column spread of [{}, {}] {:?}: 32-bit datums",
            t.rows, t.cols, t.elem
        )));
    }
    let mut req = crate::l1::Requirements::new(1);
    let input = req.scratch("column spread source tile", TILE_SLOT, 64, 0..1);
    let output = req.scratch("column spread destination tile", TILE_SLOT, 64, 0..1);
    let layout = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (input, output) = (layout.addr(input), layout.addr(output));
    let (k, rt) = (t.cols, t.rows.div_ceil(32));
    let out = DramTensor::alloc_elem(alloc, rt * k * 32, 32, t.elem)?;
    let rotated = PROBE_SPREAD_ROTATED.load(std::sync::atomic::Ordering::Relaxed);
    let mut jobs = Vec::new();
    for i in 0..rt {
        for j in 0..k {
            let col = if rotated { (j + 1) % k } else { j };
            let src = t.tile(i, col / 32);
            let mut read = vec![[
                op::READ,
                src.channel().index() as u32,
                0,
                src.offset() as u32,
                input as u32,
                TILE_SLOT as u32,
                0,
                0,
            ]];
            for r in 0..32.min(t.rows - i * 32) {
                let from = input + TILE_DATA + 4 * face_index(r, col % 32) as u64;
                for half in 0..2 {
                    read.push([
                        op::COPY_WORDS,
                        from as u32,
                        (output + TILE_DATA + 4 * face_index(r, 16 * half) as u64) as u32,
                        16,
                        0,
                        4,
                        0,
                        0,
                    ]);
                }
            }
            let write = vec![
                [
                    record::WRITE_RUN,
                    (i * k + j) as u32,
                    1,
                    output as u32,
                    0,
                    0,
                    0,
                    0,
                ],
                out.tensor_ref().encode()[0],
                out.tensor_ref().encode()[1],
            ];
            jobs.push(vec![Step::Transfer {
                what: "column spread",
                depth: 1,
                batches: vec![TransferBatch { read, write }],
            }]);
        }
    }
    let desc = crate::graph::OpDesc::new("spread_cols", [t], [&out]);
    Ok(Work { out, jobs, desc })
}

/// A `[1, n]` row of 32-bit datums `t` laid out `[rows, cols]` row-major (`cols` a multiple of 32,
/// `rows` the fewest that hold `n`), the positions past `n` set to `fill`'s bits: a wide row's
/// tiles, which hold one row of 32 each, folded into tiles that hold 32 (a 200,058-token
/// vocabulary's logits are 6,252 tiles as a row, 224 folded). Built from the geometry alone, a
/// batch an output tile: its 32 rows' source tiles read (each row is one source tile's first row,
/// two face rows of 64 bytes) into [`REPACK_SLOTS`] slots, then two copies a row; a tile holding
/// a position past `n` filled first (`op::FILL`, then a word copied into the one datum it skips).
/// Where [`repack`] builds a source an element (host work by the element, ~11 ms for 200k), this
/// builds a few entries a row. Bit for bit.
pub fn fold_row(
    alloc: &mut DramAlloc,
    t: &DramTensor,
    [rows, cols]: [usize; 2],
    fill: u32,
) -> Result<Work> {
    use tt_isa::dm::{face_index, fill as fill_param, op, TILE_DATA};
    let n = t.cols;
    if t.rows != 1
        || n == 0
        || cols == 0
        || cols % 32 != 0
        || rows != n.div_ceil(cols)
        || !matches!(t.elem, Elem::F32 | Elem::I32)
    {
        return Err(TensorError::Shape(format!(
            "a row fold of [{}, {}] {:?} into [{rows}, {cols}]: a 32-bit row, 32-column multiples, \
             the fewest rows that hold it",
            t.rows, t.cols, t.elem
        )));
    }
    let mut req = crate::l1::Requirements::new(1);
    let input = req.scratch(
        "row fold source tiles",
        REPACK_SLOTS as u64 * TILE_SLOT,
        64,
        0..1,
    );
    let output = req.scratch("row fold destination tile", TILE_SLOT, 64, 0..1);
    let layout = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (input, output) = (layout.addr(input), layout.addr(output));
    let out = DramTensor::alloc_elem(alloc, rows, cols, t.elem)?;
    let [rt, ct] = out.grid();
    let copy = |src: u64, dst: u64, count: usize| {
        [
            op::COPY_WORDS,
            src as u32,
            dst as u32,
            count as u32,
            4,
            4,
            0,
            0,
        ]
    };
    let mut jobs = Vec::new();
    for i in 0..rt {
        for j in 0..ct {
            let mut read = Vec::new();
            let mut copies = Vec::new();
            // Positions past `n` in this tile's logical rows: filled before the copies land.
            let last = (i * 32 + 31).min(rows - 1);
            if (last * cols + j * 32 + 32) > n {
                copies.push([
                    op::FILL,
                    fill,
                    fill_param::param(1, 1),
                    output as u32,
                    0,
                    0,
                    0,
                    0,
                ]);
                copies.push(copy(
                    output + TILE_DATA + 4 * face_index(0, 1) as u64,
                    output + TILE_DATA,
                    1,
                ));
            }
            for r in 0..32.min(rows - i * 32) {
                let start = (i * 32 + r) * cols + j * 32;
                if start >= n {
                    break;
                }
                let count = 32.min(n - start);
                // A slot a row: 32 rows, [`REPACK_SLOTS`] slots.
                let slot = input + r as u64 * TILE_SLOT;
                let src = t.tile(0, start / 32);
                // The source's first row: face 0's row 0 (16 words), face 1's row 0 (16 more).
                for (face_col, words) in [(0usize, count.min(16)), (16, count.saturating_sub(16))] {
                    if words == 0 {
                        continue;
                    }
                    let lo = TILE_DATA + 4 * face_index(0, face_col) as u64;
                    let (lo64, hi64) = (lo / 64 * 64, (lo + 4 * words as u64).next_multiple_of(64));
                    read.push([
                        op::READ,
                        src.channel().index() as u32,
                        0,
                        (src.offset() + lo64) as u32,
                        (slot + lo64) as u32,
                        (hi64 - lo64) as u32,
                        0,
                        0,
                    ]);
                    copies.push(copy(
                        slot + lo,
                        output + TILE_DATA + 4 * face_index(r, face_col) as u64,
                        words,
                    ));
                }
            }
            read.append(&mut copies);
            let write = vec![
                [
                    record::WRITE_RUN,
                    (i * ct + j) as u32,
                    1,
                    output as u32,
                    0,
                    0,
                    0,
                    0,
                ],
                out.tensor_ref().encode()[0],
                out.tensor_ref().encode()[1],
            ];
            jobs.push(vec![Step::Transfer {
                what: "row fold",
                depth: 1,
                batches: vec![TransferBatch { read, write }],
            }]);
        }
    }
    let desc = crate::graph::OpDesc::new("fold_row", [t], [&out]);
    Ok(Work { out, jobs, desc })
}

/// One `COPY_WORDS` (`width` 4) or `COPY_HALFWORDS` (2) of a repack, its addresses in bytes
/// from the source slot's and the output slot's data: `count` datums `src_stride` /
/// `dst_stride` apart, repeated `reps` times, each `src_rep` / `dst_rep` past the one before
/// (`tt_isa::dm::op::COPY_WORDS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WordCopy {
    width: u32,
    src: u32,
    dst: u32,
    count: u32,
    src_stride: u32,
    dst_stride: u32,
    reps: u32,
    src_rep: u32,
    dst_rep: u32,
}

impl WordCopy {
    /// The source bytes it reads, as a range from the slot's data.
    pub(crate) fn src_span(&self) -> [u64; 2] {
        let last = (self.reps - 1) as u64 * self.src_rep as u64
            + (self.count - 1) as u64 * self.src_stride as u64;
        [self.src as u64, self.src as u64 + last + self.width as u64]
    }

    /// Its entry, from the source slot's data at `src` to the output slot's at `dst`.
    pub(crate) fn entry(&self, src: u32, dst: u32) -> [u32; 8] {
        use tt_isa::dm::op;
        let (reps, steps) = if self.reps == 1 {
            (0, 0)
        } else {
            (
                self.reps,
                op::copy_rep_strides(self.src_rep as u16, self.dst_rep as u16),
            )
        };
        [
            if self.width == 2 {
                op::COPY_HALFWORDS
            } else {
                op::COPY_WORDS
            },
            src + self.src,
            dst + self.dst,
            self.count,
            self.src_stride,
            self.dst_stride,
            reps,
            steps,
        ]
    }

    /// The `(source datum, destination datum)` pairs it copies, in order.
    #[cfg(test)]
    fn words(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        (0..self.reps).flat_map(move |r| {
            (0..self.count).map(move |n| {
                (
                    (self.src + r * self.src_rep + n * self.src_stride) / self.width,
                    (self.dst + r * self.dst_rep + n * self.dst_stride) / self.width,
                )
            })
        })
    }
}

/// A repack's runs of consecutive datums of `width` bytes, `(source datum, destination datum,
/// count)` in the order they are copied, as the fewest copies a greedy pass finds, the datums and
/// their order kept: single words a constant step apart on both sides become one strided copy,
/// and copies of one shape a constant step apart become one repeated copy (steps under 64 KiB,
/// the destination's moving forward).
pub(crate) fn fold_copies(runs: &[(usize, usize, usize)], width: u32) -> Vec<WordCopy> {
    use tt_isa::dm::op::COPY_REPS_MAX;
    let plain = |(src, dst, count): (usize, usize, usize)| WordCopy {
        width,
        src: width * src as u32,
        dst: width * dst as u32,
        count: count as u32,
        src_stride: width,
        dst_stride: width,
        reps: 1,
        src_rep: 0,
        dst_rep: 0,
    };
    // Whether the last copy is single words gathered by step (so a next word may extend it).
    let mut strided: Vec<WordCopy> = Vec::with_capacity(runs.len());
    let mut open = false;
    for &run in runs {
        let c = plain(run);
        if c.count == 1 {
            let step = |a: u32, b: u32| b.checked_sub(a).filter(|&d| d > 0);
            if let Some(last) = strided.last_mut() {
                let end = (
                    last.src + (last.count - 1) * last.src_stride,
                    last.dst + (last.count - 1) * last.dst_stride,
                );
                if let (Some(ds), Some(dd)) = (step(end.0, c.src), step(end.1, c.dst)) {
                    if last.count == 1 {
                        *last = WordCopy {
                            count: 2,
                            src_stride: ds,
                            dst_stride: dd,
                            ..*last
                        };
                        open = true;
                        continue;
                    }
                    if open && last.count < 1024 && (ds, dd) == (last.src_stride, last.dst_stride) {
                        last.count += 1;
                        continue;
                    }
                }
            }
        }
        open = false;
        strided.push(c);
    }
    let mut out: Vec<WordCopy> = Vec::with_capacity(strided.len());
    for c in strided {
        if let Some(last) = out.last_mut() {
            let shape = |w: &WordCopy| (w.count, w.src_stride, w.dst_stride);
            if shape(last) == shape(&c) && last.reps < COPY_REPS_MAX {
                let at = (
                    last.src + (last.reps - 1) * last.src_rep,
                    last.dst + (last.reps - 1) * last.dst_rep,
                );
                let (ds, dd) = (c.src.wrapping_sub(at.0), c.dst.wrapping_sub(at.1));
                let fits = c.src >= at.0 && c.dst > at.1 && ds <= 0xffff && dd <= 0xffff;
                if fits && (last.reps == 1 || (ds, dd) == (last.src_rep, last.dst_rep)) {
                    *last = WordCopy {
                        reps: last.reps + 1,
                        src_rep: ds,
                        dst_rep: dd,
                        ..*last
                    };
                    continue;
                }
            }
        }
        out.push(c);
    }
    out
}

/// Assemble raw datums from multiple resident tensors using static geometry.
///
/// With `twin`, a one-row F32 result's packed twin is written as [`repack`] describes.
pub fn repack_many(
    alloc: &mut DramAlloc,
    inputs: &[&DramTensor],
    sources: &[(usize, [usize; 2])],
    [rows, cols]: [usize; 2],
    twin: Option<&DramTensor>,
) -> Result<Work> {
    use tt_isa::dm::{face_index, op, TILE_DATA};
    let t = inputs
        .first()
        .ok_or_else(|| TensorError::Shape("repack has no inputs".into()))?;
    if inputs.iter().any(|x| x.elem != t.elem)
        || rows == 0
        || cols == 0
        || rows.checked_mul(cols) != Some(sources.len())
        || sources
            .iter()
            .any(|&(i, [r, c])| inputs.get(i).is_none_or(|x| r >= x.rows || c >= x.cols))
    {
        return Err(TensorError::Shape("invalid native repack mapping".into()));
    }
    if let Some(twin) = twin {
        if rows != 1
            || cols % 32 != 0
            || t.elem != Elem::F32
            || twin.elem != Elem::F32
            || [twin.rows, twin.cols] != [cols / 32, 32]
        {
            return Err(TensorError::Shape(format!(
                "a packed twin [{}, {}] {:?} for a [{rows}, {cols}] {:?} repack: one F32 row of \
                 whole tiles",
                twin.rows, twin.cols, twin.elem, t.elem
            )));
        }
    }
    let mut req = crate::l1::Requirements::new(1);
    let input = req.scratch(
        "repack source tiles",
        REPACK_SLOTS as u64 * TILE_SLOT,
        64,
        0..1,
    );
    let output = req.scratch("repack destination tile", TILE_SLOT, 64, 0..1);
    let layout = req
        .plan(crate::l1::arena())
        .map_err(|e| TensorError::Shape(e.to_string()))?;
    let (input, output) = (layout.addr(input), layout.addr(output));
    let out = DramTensor::alloc_elem(alloc, rows, cols, t.elem)?;
    let [rt, ct] = out.grid();
    let mut jobs = Vec::new();
    let mut rereads = false;
    for i in 0..rt {
        for j in 0..ct {
            let mut tiles =
                std::collections::BTreeMap::<(usize, usize), Vec<(usize, usize)>>::new();
            for r in 0..32.min(rows - i * 32) {
                for c in 0..32.min(cols - j * 32) {
                    let (source, [sr, sc]) = sources[(i * 32 + r) * cols + j * 32 + c];
                    tiles
                        .entry((source, sr / 32 * inputs[source].grid()[1] + sc / 32))
                        .or_default()
                        .push((face_index(sr % 32, sc % 32), face_index(r, c)));
                }
            }
            let range = out.tile(i, j);
            // Read where a batch follows another: it reloads the tile the one before wrote.
            let read_prior = [
                op::READ,
                range.channel().index() as u32,
                0,
                range.offset() as u32,
                output as u32,
                TILE_SLOT as u32,
                0,
                0,
            ];
            let write = vec![
                [
                    record::WRITE_RUN,
                    (i * ct + j) as u32,
                    1,
                    output as u32,
                    0,
                    0,
                    0,
                    0,
                ],
                out.tensor_ref().encode()[0],
                out.tensor_ref().encode()[1],
            ];
            // A batch reads its source tiles into slots of their own, all of them before any copy
            // (B waits for the preceding reads before a `COPY_WORDS`, so the reads are in flight
            // together), then copies their words in the order one slot would have.
            let mut batches = Vec::new();
            let (mut reads, mut copies) = (Vec::new(), Vec::<[u32; 8]>::new());
            let flush = |reads: &mut Vec<[u32; 8]>,
                         copies: &mut Vec<[u32; 8]>,
                         batches: &mut Vec<TransferBatch>| {
                if reads.is_empty() {
                    return;
                }
                let mut read = std::mem::take(reads);
                read.append(copies);
                batches.push(TransferBatch {
                    read,
                    write: write.clone(),
                });
            };
            for ((source, tile), mut words) in tiles {
                let t = inputs[source];
                words.sort_unstable();
                let src = t.tile(tile / t.grid()[1], tile % t.grid()[1]);
                // Consecutive words commonly cover a face-row. Merge
                // them without assuming a tile-coherent logical view.
                let mut merged = Vec::new();
                let mut n = 0;
                while n < words.len() {
                    let (sr, dst) = words[n];
                    let mut count = 1;
                    while n + count < words.len() && words[n + count] == (sr + count, dst + count) {
                        count += 1;
                    }
                    merged.push((sr, dst, count));
                    n += count;
                }
                let folded = fold_copies(&merged, 4);
                // A tile whose copies do not fit one batch is read again for each part.
                for part in folded.chunks(TRANSFER_SIDE_MAX - 2) {
                    if reads.len() == REPACK_SLOTS
                        || 1 + reads.len() + 1 + copies.len() + part.len() > TRANSFER_SIDE_MAX
                    {
                        flush(&mut reads, &mut copies, &mut batches);
                    }
                    if reads.is_empty() && !batches.is_empty() {
                        reads.push(read_prior);
                        rereads = true;
                    }
                    let slot = input + (reads.len() as u64) * TILE_SLOT;
                    // Only the 64-byte span of the slot that holds the part's words (a decode row's
                    // two face rows are 1,152 bytes of 4,160): a unit's reads are bound by its own
                    // stream (~7 GB/s), not by their count. Slot offsets on both sides, so the read
                    // keeps the C64 congruence.
                    let (lo, hi) = part.iter().fold((u64::MAX, 0), |(lo, hi), c| {
                        let [from, to] = c.src_span();
                        (lo.min(TILE_DATA + from), hi.max(TILE_DATA + to))
                    });
                    let (lo, hi) = (lo / 64 * 64, hi.next_multiple_of(64).min(TILE_SLOT));
                    reads.push([
                        op::READ,
                        src.channel().index() as u32,
                        0,
                        (src.offset() + lo) as u32,
                        (slot + lo) as u32,
                        (hi - lo) as u32,
                        0,
                        0,
                    ]);
                    copies.extend(
                        part.iter().map(|c| {
                            c.entry((slot + TILE_DATA) as u32, (output + TILE_DATA) as u32)
                        }),
                    );
                }
            }
            flush(&mut reads, &mut copies, &mut batches);
            // The tile is whole after its last batch: its data row (row 0, the result one row)
            // goes to the twin from the slot that batch writes out.
            if let (Some(twin), Some(last)) = (twin, batches.last_mut()) {
                last.write.extend(packed_twin_writes(twin, j, 1, output));
            }
            jobs.push(vec![Step::Transfer {
                what: "native repack",
                depth: 1,
                batches,
            }]);
        }
    }
    // The inputs a source names, each once.
    let used: std::collections::BTreeSet<usize> = sources.iter().map(|&(i, _)| i).collect();
    let mut desc = crate::graph::OpDesc::new("repack", used.into_iter().map(|i| inputs[i]), [&out]);
    if rereads {
        desc = desc.reading(&out);
    }
    if let Some(twin) = twin {
        desc = desc.writing(twin);
    }
    Ok(Work { out, jobs, desc })
}

/// [`gather_rows`]'s source for a row it leaves as its slot held it (nothing read).
pub const GATHER_HOLE: usize = usize::MAX;

/// Whether a row gather zeroes its output's padding rows and declares them zero
/// (`docs/learnings/performance-log.md`): each edge tile's rows past the last read, as two or three
/// contiguous ranges, from a kept all-zero row ([`gather_rows`]'s `zero`), so a product whose `K`
/// is the gathered rows (attention over a stack of states, `softmax(q S^T) S`) or a reduction
/// over them finds nothing to refill (`Session::meet`'s `fill-pad list`). On (kept 2026-12-09:
/// -2.55% one card, -2.4% two); off only for gates comparing the two paths.
pub fn gather_pad_zero() -> bool {
    GATHER_PAD_ZERO.load(std::sync::atomic::Ordering::Relaxed)
}

/// [`gather_pad_zero`] set for this process: gates comparing the two paths. Dev-facing.
#[doc(hidden)]
pub fn set_gather_pad_zero(on: bool) {
    GATHER_PAD_ZERO.store(on, std::sync::atomic::Ordering::Relaxed);
}

static GATHER_PAD_ZERO: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

static PROBE_GATHER_PAD_SKIP: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A negative control for gates: [`gather_rows`] reads no zeros into its padding rows, though the
/// session still declares them zero ([`gather_pad_zero`]), so a product over the gathered rows
/// sums what the slot held. **Results wrong.** Process-wide; never for real work.
#[doc(hidden)]
pub fn probe_gather_pad_skip(on: bool) {
    PROBE_GATHER_PAD_SKIP.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The padding of a tile whose first `rows` rows are data (`0 < rows < 32`), as byte ranges
/// `(offset from TILE_DATA, length)`: a row is two 64-byte face-rows, 1,024 bytes apart, and a
/// face's rows are contiguous, so rows `rows..32` are the tails of two faces and, below row 16,
/// the whole of the lower two (one range: faces 2 and 3 are adjacent).
fn pad_row_ranges(rows: usize) -> Vec<(u64, u32)> {
    debug_assert!(rows > 0 && rows < 32);
    let (face, r) = if rows < 16 { (0, rows) } else { (2, rows - 16) };
    let tail = (1024 - r * 64) as u32;
    let mut ranges = vec![
        ((face * 1024 + r * 64) as u64, tail),
        (((face + 1) * 1024 + r * 64) as u64, tail),
    ];
    if face == 0 {
        ranges.push((2048, 2048));
    }
    ranges
}

/// The `sources` a row gather's `rows` read from, each once (a [`GATHER_HOLE`] reads none).
fn row_sources<'a>(sources: &[&'a DramTensor], rows: &[(usize, usize)]) -> Vec<&'a DramTensor> {
    let used: std::collections::BTreeSet<usize> = rows
        .iter()
        .map(|&(k, _)| k)
        .filter(|&k| k != GATHER_HOLE)
        .collect();
    used.into_iter().map(|k| sources[k]).collect()
}

/// The fewest rows a unit takes when [`gather_rows`] deals rows, not tiles: each unit in an op
/// costs it a barrier arrival.
pub const GATHER_DEAL_ROWS: usize = 4;

/// A new `[rows.len(), cols]` tensor whose row `i` is row `rows[i].1` of
/// `sources[rows[i].0]`, bit for bit: an embedding's lookup, and the rows a
/// gradient scatters, gathered on the card.
///
/// A tile's row is two 64-byte face-rows (`TILE_DATA + ((r / 16) 2 + h)
/// 1024 + (r % 16) 64`, `h` the half), each congruent to `TILE_DATA` mod 64
/// in every slot, so any source row's face-row moves straight into any
/// output row's with one 64-byte [`dm::op::READ`] -- the mod-64 congruence a
/// GDDR read needs (`tt_isa::dram::ALIGN`), whatever the rows. Output tiles
/// are built in staging slots (64-aligned) by B, then written out by NC, a few
/// tiles to a batch ([`Step::Transfer`]). Two read entries a row a tile
/// column, ~316 cycles each on the mover, except where the rows repeat (a broadcast, `expand`):
/// an output tile whose 32 rows are one aligned source tile's, in order, is one read of the
/// tile's data, and an output tile whose rows and column a slot of its batch already holds is
/// read not at all, that slot written again (tile rows that repeat are dealt a column at a time,
/// so a unit's batches meet their repeats). The same bytes either way. Rows past the last in the last tile row are left as the
/// slot held them: the output's padding is undefined there. So is a row whose source is
/// [`GATHER_HOLE`]: nothing is read for it. With fewer output tiles than `units`, rows are dealt
/// instead (at least [`GATHER_DEAL_ROWS`] a unit), and only the rows gathered are written: the
/// others keep what GDDR held, as undefined.
///
/// With `zero` (a `[1, cols]` tensor of `sources`' datum kind whose tiles are zero throughout,
/// padding included: `Session`'s kept zero row), the padding rows of the last tile row are zeros
/// instead ([`gather_pad_zero`]): read from `zero`'s tile in the same column as two or three
/// contiguous ranges ([`pad_row_ranges`]) -- into each edge tile's slot before it is written out,
/// or, rows dealt, into one slot a unit and written into place. Its columns' padding is still the
/// sources' (each row moved whole).
pub fn gather_rows(
    alloc: &mut DramAlloc,
    sources: &[&DramTensor],
    rows: &[(usize, usize)],
    cols: usize,
    units: usize,
    zero: Option<&DramTensor>,
) -> Result<Work> {
    use tt_isa::dm::{op, TILE_DATA};
    const GROUP: usize = 64;
    let Some(first) = sources.first() else {
        return Err(TensorError::Shape("a row gather with no source".into()));
    };
    let elem = first.elem;
    for (k, t) in sources.iter().enumerate() {
        if t.cols != cols || t.elem != elem {
            return Err(TensorError::Shape(format!(
                "a row gather's source {k} is [{}, {}] {:?}, not [_, {cols}] {elem:?}",
                t.rows, t.cols, t.elem
            )));
        }
    }
    if rows.is_empty() || cols == 0 {
        return Err(TensorError::Shape("a row gather of nothing".into()));
    }
    if let Some((i, &(k, r))) = rows
        .iter()
        .enumerate()
        .find(|(_, &(k, r))| k != GATHER_HOLE && (k >= sources.len() || r >= sources[k].rows))
    {
        return Err(TensorError::Shape(format!(
            "a row gather's row {i} names row {r} of source {k}, which has none"
        )));
    }
    if let Some(z) = zero {
        if z.cols != cols || z.elem != elem || z.rows != 1 || matches!(elem, Elem::Packed(_)) {
            return Err(TensorError::Shape(format!(
                "a row gather's zero row is [{}, {}] {:?}, not [1, {cols}] {elem:?}",
                z.rows, z.cols, z.elem
            )));
        }
    }
    // The padding rows' ranges in an edge tile, read from `zero` (none: whole tiles, or no `zero`,
    // or the negative control's skip).
    let pad = match zero {
        Some(_)
            if rows.len() % 32 != 0
                && !PROBE_GATHER_PAD_SKIP.load(std::sync::atomic::Ordering::Relaxed) =>
        {
            pad_row_ranges(rows.len() % 32)
        }
        _ => Vec::new(),
    };
    // What the padding is read from: only where there are ranges to read.
    let zero = zero.filter(|_| !pad.is_empty());
    let stage = staging("row gather slots", GROUP)?;
    if stage % tt_isa::dram::ALIGN != 0 {
        return Err(TensorError::Shape(
            "row gather staging not 64-aligned".into(),
        ));
    }
    let out = DramTensor::alloc_elem(alloc, rows.len(), cols, elem)?;
    let [ort, oct] = out.grid();
    let face_row =
        |r: usize, h: usize| TILE_DATA + (((r / 16) * 2 + h) * 1024 + (r % 16) * 64) as u64;
    if ort * oct < units {
        // Fewer output tiles than units (a stacked product's `[heads, n]`): a tile's 32 rows on
        // one unit would cost it 64 entries. Dealt by rows instead, each a read of its two face
        // rows (1,024 bytes apart in any tile, so one 1,088-byte read lands both where the
        // output row's go) into a slot of its own, and two 64-byte writes into place.
        // An item `(i, oj, k, sr)`; `k` `GATHER_HOLE` with `i` past the rows: the padding of
        // column `oj`'s edge tile, zeroed after the column's rows.
        let items: Vec<(usize, usize, usize, usize)> = (0..oct)
            .flat_map(|oj| {
                rows.iter()
                    .enumerate()
                    .filter(|(_, &(k, _))| k != GATHER_HOLE)
                    .map(move |(i, &(k, sr))| (i, oj, k, sr))
                    .chain(zero.map(|_| (rows.len(), oj, GATHER_HOLE, 0)))
            })
            .collect();
        let per = items.len().div_ceil(units).clamp(GATHER_DEAL_ROWS, GROUP);
        let jobs = items
            .chunks(per)
            .map(|chunk| {
                let (mut read, mut write) = (Vec::new(), Vec::new());
                // The slot the unit's zeros are read into, once: every column's are alike.
                let mut zeros: Option<u64> = None;
                for (q, &(i, oj, k, sr)) in chunk.iter().enumerate() {
                    if let (GATHER_HOLE, Some(zero)) = (k, zero) {
                        let to = out.tile(ort - 1, oj);
                        let slot = *zeros.get_or_insert_with(|| {
                            let (from, slot) = (zero.tile(0, oj), stage + q as u64 * TILE_SLOT);
                            for (z, &(off, len)) in pad.iter().enumerate() {
                                read.push([
                                    op::READ,
                                    from.channel().index() as u32,
                                    (z % tt_isa::dram::PORTS as usize) as u32,
                                    (from.offset() + TILE_DATA + off) as u32,
                                    (slot + TILE_DATA + off) as u32,
                                    len,
                                    0,
                                    0,
                                ]);
                            }
                            slot
                        });
                        for &(off, len) in &pad {
                            write.push([
                                op::WRITE,
                                to.channel().index() as u32,
                                0,
                                (to.offset() + TILE_DATA + off) as u32,
                                (slot + TILE_DATA + off) as u32,
                                len,
                                0,
                                0,
                            ]);
                        }
                        continue;
                    }
                    let (from, slot) = (sources[k].tile(sr / 32, oj), stage + q as u64 * TILE_SLOT);
                    let r = i % 32;
                    read.push([
                        op::READ,
                        from.channel().index() as u32,
                        (q % tt_isa::dram::PORTS as usize) as u32,
                        (from.offset() + face_row(sr % 32, 0)) as u32,
                        (slot + face_row(r, 0)) as u32,
                        1024 + 64,
                        0,
                        0,
                    ]);
                    let to = out.tile(i / 32, oj);
                    for h in 0..2 {
                        write.push([
                            op::WRITE,
                            to.channel().index() as u32,
                            0,
                            (to.offset() + face_row(r, h)) as u32,
                            (slot + face_row(r, h)) as u32,
                            64,
                            0,
                            0,
                        ]);
                    }
                }
                vec![Step::Transfer {
                    what: "row gather list",
                    depth: 1,
                    batches: vec![TransferBatch { read, write }],
                }]
            })
            .collect();
        let desc = gather_desc(sources, rows, zero, &out);
        return Ok(Work { out, jobs, desc });
    }
    // Each output tile is built in a staging slot by B and written out by NC, a batch of tiles a
    // credit, two batches alternating halves of the staging so NC writes one out while B reads the
    // next. A tile takes the cheapest of three ways to the same bytes:
    // - a slot of its batch already holds the same rows of the same tile column (a broadcast's
    //   repeated tile): nothing is read, and NC writes that slot again;
    // - its 32 rows are one aligned source tile's, in order (a broadcast of whole tiles): one read
    //   of the tile's data brings all 64 face rows;
    // - else a read a face row (two a row), and the edge tile's padding zeros.
    // A batch's sides must each fit a packet's side, and its slots half the staging.
    const SIDE: usize = TRANSFER_SIDE_MAX - 2;
    const HALF: usize = GROUP / 2;
    const _: () = assert!(64 + 3 <= SIDE);
    // Packed tiles are not laid out as 32-bit face rows: their tiles are never read whole here.
    let whole_tiles = !matches!(elem, Elem::Packed(_));
    // Output tile rows whose rows are alike (the same sources, and both or neither the edge tile
    // row), each named by the first such row: every column's tiles there are the same bytes.
    let class: Vec<usize> = {
        // A tile row's rows and whether it is the edge row: its key.
        type TileRow<'a> = (&'a [(usize, usize)], bool);
        let mut first: std::collections::HashMap<TileRow, usize> = Default::default();
        (0..ort)
            .map(|oi| {
                let key = (
                    &rows[oi * 32..(oi * 32 + 32).min(rows.len())],
                    oi == ort - 1,
                );
                *first.entry(key).or_insert(oi)
            })
            .collect()
    };
    // The source tile output tile row `oi` reads whole, if its rows are one, in order:
    // `(source, tile row)`.
    let whole: Vec<Option<(usize, usize)>> = (0..ort)
        .map(|oi| {
            let tile = &rows[oi * 32..(oi * 32 + 32).min(rows.len())];
            let (k, sr) = *tile.first()?;
            (whole_tiles
                && tile.len() == 32
                && k != GATHER_HOLE
                && sr % 32 == 0
                && tile
                    .iter()
                    .enumerate()
                    .all(|(r, &(kr, s))| kr == k && s == sr + r))
            .then_some((k, sr / 32))
        })
        .collect();
    // Where tile rows repeat, a unit takes a column's tiles together, so its batches find them
    // staged; else row by row, as the output lies.
    let distinct = class.iter().enumerate().filter(|&(oi, &c)| c == oi).count();
    let by_column = distinct < ort;
    let tile_at = |t: usize| {
        if by_column {
            (t % ort, t / ort)
        } else {
            (t / oct, t % oct)
        }
    };
    let mut jobs = Vec::new();
    for run in runs(ort * oct, units, GROUP) {
        let mut batches: Vec<TransferBatch> = Vec::new();
        // The open batch: its two sides, and what its slots hold, `(class, column)` in slot order.
        let mut read = Vec::new();
        let mut write = Vec::new();
        let mut staged: Vec<(usize, usize)> = Vec::new();
        let mut n = 0u32;
        for t in run {
            let (oi, oj) = tile_at(t);
            let key = (class[oi], oj);
            let held = staged.contains(&key);
            let reads = match (held, whole[oi]) {
                (true, _) => 0,
                (false, Some(_)) => 1,
                (false, None) => {
                    let edge = if oi == ort - 1 && zero.is_some() {
                        pad.len()
                    } else {
                        0
                    };
                    2 * 32usize.min(rows.len() - oi * 32) + edge
                }
            };
            if !held && staged.len() == HALF || read.len() + reads > SIDE || write.len() + 1 > SIDE
            {
                batches.push(TransferBatch {
                    read: std::mem::take(&mut read),
                    write: std::mem::take(&mut write),
                });
                staged.clear();
                n = 0;
            }
            let first_slot = stage + (batches.len() % 2 * HALF) as u64 * TILE_SLOT;
            let at = match staged.iter().position(|&s| s == key) {
                Some(at) => at,
                None => {
                    staged.push(key);
                    let slot = first_slot + (staged.len() - 1) as u64 * TILE_SLOT;
                    if let Some((src, ti)) = whole[oi] {
                        let from = sources[src].tile(ti, oj);
                        read.push([
                            op::READ,
                            from.channel().index() as u32,
                            n % tt_isa::dram::PORTS as u32,
                            (from.offset() + TILE_DATA) as u32,
                            (slot + TILE_DATA) as u32,
                            4096,
                            0,
                            0,
                        ]);
                        n += 1;
                    } else {
                        for r in 0..32.min(rows.len() - oi * 32) {
                            let (src, sr) = rows[oi * 32 + r];
                            if src == GATHER_HOLE {
                                continue;
                            }
                            let from = sources[src].tile(sr / 32, oj);
                            for h in 0..2 {
                                read.push([
                                    op::READ,
                                    from.channel().index() as u32,
                                    n % tt_isa::dram::PORTS as u32,
                                    (from.offset() + face_row(sr % 32, h)) as u32,
                                    (slot + face_row(r, h)) as u32,
                                    64,
                                    0,
                                    0,
                                ]);
                                n += 1;
                            }
                        }
                        if oi == ort - 1 {
                            if let Some(zero) = zero {
                                // The edge tile's padding rows, zeros from the kept row.
                                let from = zero.tile(0, oj);
                                for &(off, len) in &pad {
                                    read.push([
                                        op::READ,
                                        from.channel().index() as u32,
                                        n % tt_isa::dram::PORTS as u32,
                                        (from.offset() + TILE_DATA + off) as u32,
                                        (slot + TILE_DATA + off) as u32,
                                        len,
                                        0,
                                        0,
                                    ]);
                                    n += 1;
                                }
                            }
                        }
                    }
                    staged.len() - 1
                }
            };
            let slot = first_slot + at as u64 * TILE_SLOT;
            let to = out.tile(oi, oj);
            write.push([
                op::WRITE,
                to.channel().index() as u32,
                write.len() as u32 % tt_isa::dram::PORTS as u32,
                (to.offset() + TILE_DATA) as u32,
                (slot + TILE_DATA) as u32,
                4096,
                0,
                0,
            ]);
        }
        if !write.is_empty() {
            batches.push(TransferBatch { read, write });
        }
        jobs.push(vec![Step::Transfer {
            what: "row gather list",
            depth: 2,
            batches,
        }]);
    }
    let desc = gather_desc(sources, rows, zero, &out);
    Ok(Work { out, jobs, desc })
}

/// A row gather's node: the sources its rows read, and the zero row its padding is read from.
fn gather_desc(
    sources: &[&DramTensor],
    rows: &[(usize, usize)],
    zero: Option<&DramTensor>,
    out: &DramTensor,
) -> crate::graph::OpDesc {
    let mut inputs = row_sources(sources, rows);
    if let Some(z) = zero {
        if !inputs.iter().any(|t| t.placement == z.placement) {
            inputs.push(z);
        }
    }
    crate::graph::OpDesc::new("gather_rows", inputs, [out])
}

/// Rows of `src` written over rows of `dst` in place: `dst` row `d` becomes
/// `src` row `s` for each `(d, s)` of `rows` (each `d` at most once), every
/// other row untouched -- how a scatter of rows (an embedding's gradient)
/// lands in a copy of its table without moving the rest. Each face-row is
/// read into a staging slot at its own offset in a tile (64-byte reads, as
/// [`gather_rows`]'s) by B and written straight to its place in `dst` by NC
/// (64-byte writes: the mod-16 congruence a write needs holds), a batch of
/// them to a credit ([`Step::Transfer`]). The jobs only: the session runs them on `dst` itself.
pub fn write_rows(
    dst: &DramTensor,
    src: &DramTensor,
    rows: &[(usize, usize)],
    units: usize,
) -> Result<Vec<Job>> {
    use tt_isa::dm::{op, TILE_DATA};
    const GROUP: usize = 64;
    if !dst.placement.owned {
        return Err(TensorError::Shape(
            "a view's slots are another tensor's: write that one".into(),
        ));
    }
    if dst.cols != src.cols || dst.elem != src.elem {
        return Err(TensorError::Shape(format!(
            "rows of a [{}, {}] {:?} over a [{}, {}] {:?}",
            src.rows, src.cols, src.elem, dst.rows, dst.cols, dst.elem
        )));
    }
    let mut seen = std::collections::HashSet::new();
    for &(d, s) in rows {
        if d >= dst.rows || s >= src.rows || !seen.insert(d) {
            return Err(TensorError::Shape(format!(
                "a row write of row {s} over row {d}: out of range or twice"
            )));
        }
    }
    let stage = staging("row write slots", GROUP)?;
    let ct = dst.grid()[1];
    let face_row =
        |r: usize, h: usize| TILE_DATA + (((r / 16) * 2 + h) * 1024 + (r % 16) * 64) as u64;
    // One staging slot per (row, tile column) pair, its face-rows at the
    // offsets they have in the destination tile: `GROUP` slots hold `32
    // GROUP` such rows, one per slot row.
    let per_slot = 32;
    let pieces: Vec<(usize, usize, usize)> = rows
        .iter()
        .flat_map(|&(d, s)| (0..ct).map(move |j| (d, s, j)))
        .collect();
    // Batches of `PER_BATCH` pieces (two reads and two writes each, inside a
    // packet's side), alternating halves of the staging.
    const PER_BATCH: usize = TRANSFER_SIDE_MAX / 2 - 1;
    let slots_per_batch = PER_BATCH.div_ceil(per_slot);
    const _: () = assert!(2 * PER_BATCH.div_ceil(32) <= GROUP);
    let mut jobs = Vec::new();
    for run in runs(pieces.len(), units, GROUP * per_slot) {
        let batches = pieces[run]
            .chunks(PER_BATCH)
            .enumerate()
            .map(|(b, batch)| {
                let half = stage + (b % 2 * slots_per_batch) as u64 * TILE_SLOT;
                let mut read = Vec::new();
                let mut write = Vec::new();
                for (k, &(d, s, j)) in batch.iter().enumerate() {
                    // Piece `k` is staged at row `k % 32` of slot `k / 32`: its
                    // own place, and every face-row offset is `TILE_DATA` mod 64
                    // wherever it is, so the read's and the write's congruences
                    // hold.
                    let slot = half + (k / per_slot) as u64 * TILE_SLOT;
                    let r = k % per_slot;
                    let from = src.tile(s / 32, j);
                    let to = dst.tile(d / 32, j);
                    for h in 0..2 {
                        read.push([
                            op::READ,
                            from.channel().index() as u32,
                            (2 * k + h) as u32 % tt_isa::dram::PORTS as u32,
                            (from.offset() + face_row(s % 32, h)) as u32,
                            (slot + face_row(r, h)) as u32,
                            64,
                            0,
                            0,
                        ]);
                        write.push([
                            op::WRITE,
                            to.channel().index() as u32,
                            (2 * k + h) as u32 % tt_isa::dram::PORTS as u32,
                            (to.offset() + face_row(d % 32, h)) as u32,
                            (slot + face_row(r, h)) as u32,
                            64,
                            0,
                            0,
                        ]);
                    }
                }
                TransferBatch { read, write }
            })
            .collect();
        jobs.push(vec![Step::Transfer {
            what: "row write list",
            depth: 2,
            batches,
        }]);
    }
    Ok(jobs)
}

/// The pieces of a run of rows `(d, s, n)` (`dst` rows `d..d + n` from `src` rows `s..s + n`)
/// that stay inside one face band (16 rows) of both tensors, where a face column's rows lie
/// contiguous: `(d, s, rows)` each.
fn row_run_pieces(runs: &[(usize, usize, usize)]) -> Vec<(usize, usize, usize)> {
    let mut pieces = Vec::new();
    for &(mut d, mut s, mut n) in runs {
        while n > 0 {
            let take = n.min(16 - d % 16).min(16 - s % 16);
            pieces.push((d, s, take));
            (d, s, n) = (d + take, s + take, n - take);
        }
    }
    pieces
}

/// Runs of rows of `src` written over rows of `dst` in place: `(d, s, n)` makes `dst` rows
/// `d..d + n` `src` rows `s..s + n`, every other row of `dst` untouched. A short (causal
/// depthwise) convolution's state advanced by a step: `[state, x]`'s last `kernel - 1` rows over
/// the state's own, with no copy of them and no write-back after the step
/// (`crates/tt-models/src/inkling/README.md`, the short convolution with its state in place).
///
/// As [`write_rows`], each face-row is read into a staging slot at its own offset in a tile
/// (B) and written from there to its place in `dst` (NC), a batch to a credit
/// ([`Step::Transfer`]); but the rows of a run that share a face band in both tensors lie
/// contiguous in each face column and move as **one** read and **one** write, so a three-row
/// shift is two reads and two writes a tile column, not six and six. A unit takes whole tile
/// columns: one staging slot for each (source tile row, tile column) a run reads. `dst` and
/// `src` must be different tensors (a shift of a tensor over itself would read rows another
/// piece has already written); each `dst` row is written at most once. 32-bit datums only. The
/// jobs only: the session runs them on `dst` itself ([`RowRunWrite`] is its padding).
pub fn write_row_runs(
    dst: &DramTensor,
    src: &DramTensor,
    runs: &[(usize, usize, usize)],
    units: usize,
) -> Result<Vec<Job>> {
    use tt_isa::dm::{op, TILE_DATA};
    const GROUP: usize = 64;
    if !dst.placement.owned {
        return Err(TensorError::Shape(
            "a view's slots are another tensor's: write that one".into(),
        ));
    }
    if dst.cols != src.cols || dst.elem != src.elem || matches!(dst.elem, Elem::Packed(_)) {
        return Err(TensorError::Shape(format!(
            "row runs of a [{}, {}] {:?} over a [{}, {}] {:?}: 32-bit datums of one width only",
            src.rows, src.cols, src.elem, dst.rows, dst.cols, dst.elem
        )));
    }
    if dst.placement == src.placement {
        return Err(TensorError::Shape(
            "row runs of a tensor over itself: write them from a copy".into(),
        ));
    }
    let mut written = vec![false; dst.rows];
    for &(d, s, n) in runs {
        if n == 0 || d + n > dst.rows || s + n > src.rows {
            return Err(TensorError::Shape(format!(
                "a run of {n} rows from row {s} of {} over row {d} of {}",
                src.rows, dst.rows
            )));
        }
        for w in &mut written[d..d + n] {
            if std::mem::replace(w, true) {
                return Err(TensorError::Shape(format!(
                    "a run of {n} rows over row {d} writes a row twice"
                )));
            }
        }
    }
    let pieces = row_run_pieces(runs);
    // One work item a (source tile row, tile column): its pieces staged in one slot, each at its
    // own rows' offsets (distinct source rows never overlap there).
    let mut tile_rows: Vec<usize> = pieces.iter().map(|&(_, s, _)| s / 32).collect();
    tile_rows.sort_unstable();
    tile_rows.dedup();
    let ct = dst.grid()[1];
    let items: Vec<(usize, usize)> = tile_rows
        .iter()
        .flat_map(|&st| (0..ct).map(move |j| (st, j)))
        .collect();
    let most = tile_rows
        .iter()
        .map(|&st| pieces.iter().filter(|p| p.1 / 32 == st).count())
        .max()
        .unwrap_or(0);
    if items.is_empty() {
        return Ok(Vec::new());
    }
    let stage = staging("row run slots", GROUP)?;
    let face_row =
        |r: usize, h: usize| TILE_DATA + (((r / 16) * 2 + h) * 1024 + (r % 16) * 64) as u64;
    // Items a batch: half the staging, and two entries a piece a face column either side.
    let per_batch = (GROUP / 2).min((TRANSFER_SIDE_MAX - 2) / (2 * most)).max(1);
    let mut jobs = Vec::new();
    for run in self::runs(items.len(), units, GROUP * per_batch) {
        let batches = items[run]
            .chunks(per_batch)
            .enumerate()
            .map(|(b, batch)| {
                let half = stage + (b % 2 * per_batch) as u64 * TILE_SLOT;
                let mut read = Vec::new();
                let mut write = Vec::new();
                for (k, &(st, j)) in batch.iter().enumerate() {
                    let slot = half + k as u64 * TILE_SLOT;
                    let from = src.tile(st, j);
                    for &(d, s, n) in pieces.iter().filter(|p| p.1 / 32 == st) {
                        let to = dst.tile(d / 32, j);
                        // Both offsets are `TILE_DATA` mod 64, where the read's and the
                        // write's congruences hold.
                        for h in 0..2 {
                            let port = (read.len() as u32) % tt_isa::dram::PORTS as u32;
                            read.push([
                                op::READ,
                                from.channel().index() as u32,
                                port,
                                (from.offset() + face_row(s % 32, h)) as u32,
                                (slot + face_row(s % 32, h)) as u32,
                                (64 * n) as u32,
                                0,
                                0,
                            ]);
                            write.push([
                                op::WRITE,
                                to.channel().index() as u32,
                                port,
                                (to.offset() + face_row(d % 32, h)) as u32,
                                (slot + face_row(s % 32, h)) as u32,
                                (64 * n) as u32,
                                0,
                                0,
                            ]);
                        }
                    }
                }
                TransferBatch { read, write }
            })
            .collect();
        jobs.push(vec![Step::Transfer {
            what: "row run write list",
            depth: 2,
            batches,
        }]);
    }
    Ok(jobs)
}

/// [`write_row_runs`]' padding, its inputs `[dst, src]`: only valid rows of `dst` are written,
/// so its row padding is untouched; a ragged column edge's padding columns of a written row are
/// `src`'s, so `dst` keeps its claim where the two agree or there is no such edge.
pub struct RowRunWrite;

impl OpPadding for RowRunWrite {
    fn requires(&self, _input: usize) -> PadNeed {
        PadNeed::Any
    }
    fn produces(&self, inputs: &[&DramTensor]) -> Pad {
        let (dst, src) = (inputs[0], inputs[1]);
        if dst.cols % 32 == 0 || src.pad() == dst.pad() {
            dst.pad()
        } else {
            Pad::Undefined
        }
    }
}

/// Set `t`'s padding to `value` in place: a [`record::FILL_PAD`] over its edge
/// tiles only, dealt out in runs to `units` tiles. Nothing at all when `t`
/// has no ragged edge.
pub fn fill_pad(t: &DramTensor, value: f32, units: usize) -> Result<Vec<Job>> {
    let group = arena_group(192);
    let [rt, ct] = t.grid();
    let (rows, cols) = (t.rows % 32, t.cols % 32);
    let edges = if rows != 0 { ct } else { 0 }
        + if cols != 0 {
            rt - usize::from(rows != 0)
        } else {
            0
        };
    if edges == 0 {
        return Ok(Vec::new());
    }
    let stage = staging("fill-pad slots", group)?;
    let r = t.tensor_ref();
    // B reads each edge tile and fills its padding; NC writes it back. Batches
    // of half the staging alternate, so NC writes one while B fills the next.
    let per_batch = group / 2;
    let head = |op: u32, first: usize, count: usize, stage: u64| {
        [
            op,
            value.to_bits(),
            first as u32,
            count as u32,
            rows as u32,
            cols as u32,
            stage as u32,
            rt as u32,
        ]
    };
    Ok(runs(edges, units, group)
        .into_iter()
        .map(|run| {
            let batches = (run.start..run.end)
                .step_by(per_batch)
                .enumerate()
                .map(|(b, first)| {
                    let count = per_batch.min(run.end - first);
                    let at = stage + (b % 2 * per_batch) as u64 * TILE_SLOT;
                    let side =
                        |op: u32| vec![head(op, first, count, at), r.encode()[0], r.encode()[1]];
                    TransferBatch {
                        read: side(record::FILL_PAD),
                        write: side(record::PAD_WRITE),
                    }
                })
                .collect();
            vec![Step::Transfer {
                what: "fill-pad list",
                depth: 2,
                batches,
            }]
        })
        .collect())
}

/// Host wall-clock time in each stage of the DRAM ops, process-wide: where a
/// device-resident op's time goes. Read with [`stats::take`].
pub mod stats {
    use std::collections::BTreeMap;
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    static TIMES: Mutex<BTreeMap<&'static str, (u64, Duration)>> = Mutex::new(BTreeMap::new());

    pub(crate) fn timed<R>(what: &'static str, f: impl FnOnce() -> R) -> R {
        let t0 = Instant::now();
        let r = f();
        let d = t0.elapsed();
        let mut t = TIMES.lock().unwrap_or_else(|p| p.into_inner());
        let e = t.entry(what).or_default();
        e.0 += 1;
        e.1 += d;
        r
    }

    /// Every stage's calls and time since the last call, and reset.
    pub fn take() -> Vec<(&'static str, u64, Duration)> {
        let mut t = TIMES.lock().unwrap_or_else(|p| p.into_inner());
        std::mem::take(&mut *t)
            .into_iter()
            .map(|(k, (n, d))| (k, n, d))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{
        block_repeats, blocks, broadcast_of, metadata, pipelined_runs, reference, row_runs, runs,
        set_col_once, sfpu_eltwise, DramAlloc, DramTensor, Elem, Eltwise, Job, MatmulPadding,
        OpPadding, Overlap, Pad, PadNeed, Step, SumRows, TransferBatch, TILE_SLOT,
        TRANSFER_SIDE_MAX,
    };
    use crate::kind;

    /// A placement allocated after a snapshot was free then, though its slots were in use at the
    /// snapshot: what held them was freed and reused since. Before that rule, a slot in use at a
    /// trace's end was the trace's for good, and an eager op's buffer landing on it could not be
    /// freed while the trace lived.
    #[test]
    fn a_placement_allocated_after_a_snapshot_was_free_then() {
        let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
        let a = alloc.alloc(64).unwrap();
        let snapshot = alloc.snapshot();
        assert!(!snapshot.was_free(&a), "in use then");
        alloc.free(&a);
        let b = alloc.alloc(64).unwrap();
        assert_eq!(b.base, a.base, "on the same slots");
        assert!(snapshot.was_free(&b));
        assert!(!snapshot.was_free(&a), "what was in use then still was");
    }
    use tt_isa::dm::TILE_DATA;
    use tt_isa::dm::{fill, op, record};
    use tt_isa::dram::Dram;

    /// A repack's folded copies move the words its runs name, in their order; each folded copy
    /// is an entry B decodes; and the shapes a repack meets fold: a column of a tile picked
    /// (single words a face row apart), a transpose. A fold that drops, adds or reorders a word
    /// fails the first check: a strided copy extended at any step fails it (2026-12-18).
    #[test]
    fn folded_repack_copies_move_the_same_words_in_order() {
        use tt_isa::dm::{face_index, Entry, TILE_SLOT};
        let runs_of = |pairs: &[(usize, usize)]| {
            let mut runs = Vec::<(usize, usize, usize)>::new();
            for &(s, d) in pairs {
                match runs.last_mut() {
                    Some((rs, rd, n)) if (*rs + *n, *rd + *n) == (s, d) => *n += 1,
                    _ => runs.push((s, d, 1)),
                }
            }
            runs
        };
        let words = |runs: &[(usize, usize, usize)]| -> Vec<(u32, u32)> {
            runs.iter()
                .flat_map(|&(s, d, n)| (0..n).map(move |k| ((s + k) as u32, (d + k) as u32)))
                .collect()
        };
        let sorted = |mut p: Vec<(usize, usize)>| {
            p.sort_unstable();
            p
        };
        // (name, pairs, copies expected)
        type Case = (&'static str, Vec<(usize, usize)>, usize);
        let cases: Vec<Case> = vec![
            (
                "column 5 of a tile to column 0",
                sorted(
                    (0..32)
                        .map(|r| (face_index(r, 5), face_index(r, 0)))
                        .collect(),
                ),
                1,
            ),
            (
                "rows 0..16, columns 0..8 to rows 16..32",
                sorted(
                    (0..16)
                        .flat_map(|r| {
                            (0..8).map(move |c| (face_index(r, c), face_index(r + 16, c)))
                        })
                        .collect(),
                ),
                1,
            ),
            (
                "a whole row's 32 columns, row 3 to row 0",
                sorted(
                    (0..32)
                        .map(|c| (face_index(3, c), face_index(0, c)))
                        .collect(),
                ),
                1,
            ),
            (
                "a transpose",
                sorted(
                    (0..32)
                        .flat_map(|r| (0..32).map(move |c| (face_index(r, c), face_index(c, r))))
                        .collect(),
                ),
                4,
            ),
            ("a lone word", vec![(7, 9)], 1),
            (
                "two strided copies alike but for the destination's stride",
                (0..4)
                    .map(|k| (16 * k, 16 * k))
                    .chain((0..4).map(|k| (100 + 16 * k, 200 + 32 * k)))
                    .collect(),
                2,
            ),
        ];
        let slot = crate::l1::arena().base as u32;
        let out = slot + TILE_SLOT as u32;
        for (name, pairs, expect) in cases {
            let runs = runs_of(&pairs);
            for width in [4, 2] {
                let copies = super::fold_copies(&runs, width);
                let moved: Vec<_> = copies
                    .iter()
                    .flat_map(|c| c.words().collect::<Vec<_>>())
                    .collect();
                assert_eq!(
                    moved,
                    words(&runs),
                    "{name}, {width}-byte datums: the datums and their order"
                );
                assert_eq!(
                    copies.len(),
                    expect,
                    "{name}, {width}-byte datums: {copies:?}"
                );
                for c in &copies {
                    let e = c.entry(slot + TILE_DATA as u32, out + TILE_DATA as u32);
                    assert!(Entry::decode(0xff, e).is_ok(), "{name}: {e:x?} decodes");
                    assert!(
                        c.src_span()[1] <= TILE_SLOT - TILE_DATA,
                        "{name}: inside the slot"
                    );
                }
            }
        }
    }

    /// The transfer batches of `metadata` for one `rows x cols` of `bits`, and how many words
    /// (single-word copies) they move.
    fn metadata_batches(bits: &[u32], dims: [usize; 2]) -> (Vec<TransferBatch>, usize) {
        let mut alloc = DramAlloc::new(&Dram::FULL);
        let work = metadata(&mut alloc, bits, dims, Elem::F32).unwrap();
        let batches: Vec<_> = work
            .jobs
            .into_iter()
            .flatten()
            .flat_map(|step| match step {
                Step::Transfer { batches, .. } => batches,
                _ => unreachable!("metadata is transfers"),
            })
            .collect();
        let words = batches
            .iter()
            .flat_map(|b| &b.read)
            .filter(|e| e[0] == op::COPY_WORDS && e[3] == 1)
            .count();
        (batches, words)
    }

    /// A tile of constants that all differ costs a fill and a copy each: batching by word count
    /// alone overran a packet ("a transfer batch of resident metadata is too long"), which
    /// panicked the server thread. A tile of one value still batches 200 words at a time.
    #[test]
    fn metadata_batches_fit_a_packet_however_many_words_differ() {
        let different: Vec<u32> = (0..1024).map(|i| 0x3f80_0000 + i * 7919).collect();
        let (batches, words) = metadata_batches(&different, [32, 32]);
        assert_eq!(words, 1024);
        assert!(batches.len() > 6, "all-different words need more batches");
        for b in &batches {
            assert!(b.read.len() <= TRANSFER_SIDE_MAX && b.write.len() <= TRANSFER_SIDE_MAX);
        }
        let (batches, words) = metadata_batches(&[0x3f80_0000; 1024], [32, 32]);
        assert_eq!((words, batches.len()), (1024, 6));
    }

    /// Every padding claim of an SFPU kind (`Eltwise::zero_at_zero`) holds
    /// for its program: zero `A` (either sign), and the other operands zero
    /// where the claim takes them zero and anything (a value, `±inf`, NaN)
    /// where not, by the interpreter.
    #[test]
    fn every_zero_at_zero_claim_holds_for_the_program() {
        use crate::sfpu::kernel::Operands;
        use crate::sfpu::ops::{elems, operands, reference_op, Broadcast};
        use crate::tensor::Elem;
        let scalars = [0.0, 1.0, -1.0, 2.0, 0.5, -0.0, f32::NAN];
        let floats = [1.0, -2.0, f32::INFINITY, f32::NAN];
        let mut checked = 0;
        for kind in 0x100..0x140 {
            let Some(ops) = operands(kind) else { continue };
            let n = match ops {
                Operands::Unary => 1,
                Operands::Ternary => 3,
                _ => 2,
            };
            let sig = elems(kind);
            let others = |i: usize| -> Vec<f32> {
                match sig.inputs.get(i) {
                    Some(Elem::F32) | None => floats.to_vec(),
                    Some(Elem::Bool) => vec![f32::from_bits(1)],
                    Some(Elem::I32) => [1, u32::MAX, 0x8000_0000].map(f32::from_bits).to_vec(),
                    Some(Elem::Packed(_)) => {
                        unreachable!("no element-wise kind takes a packed weight")
                    }
                }
            };
            for s in scalars {
                for s2 in scalars {
                    let e = Eltwise {
                        kind,
                        scalar: s,
                        scalar2: s2,
                    };
                    for (bz, cz) in [(true, true), (false, true), (true, false), (false, false)] {
                        if (n < 2 && !bz) || (n < 3 && !cz) || !e.zero_at_zero(kind, bz, cz) {
                            continue;
                        }
                        let bs = if bz { vec![0.0] } else { others(1) };
                        let cs = if cz { vec![0.0] } else { others(2) };
                        for a in [0.0f32, -0.0] {
                            for &b in &bs {
                                for &c in &cs {
                                    let t = [vec![a; 1024], vec![b; 1024], vec![c; 1024]];
                                    let ins: Vec<&[f32]> = t[..n].iter().map(|v| &v[..]).collect();
                                    let out =
                                        reference_op(kind, [s, s2], Broadcast::None, &ins, 32, 32);
                                    assert!(
                                        out[0].to_bits() & 0x7fff_ffff == 0,
                                        "{kind:#x} ({s}, {s2}) of {a}, {b}, {c}: {}",
                                        out[0]
                                    );
                                    checked += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(checked > 100, "{checked}");
    }

    /// [`row_runs`] cover every tile once, in order, each run inside one tile row and at most
    /// `max` tiles, two a unit where pipelined; never spread over fewer units than the runs they
    /// replace when those were one a unit; and give way where a row is shorter than a pipelined
    /// run or the runs could not give every unit two.
    /// What a column broadcast's runs move a tile, as `tile_op::distribute` counts them: `A`
    /// and `B` in and the result out, `A` in and the result out with `B` held, and `B` once.
    const COL_BROADCAST: [usize; 3] = [3, 2, 1];

    #[test]
    fn row_runs_keep_to_tile_rows() {
        let piped = |rt: usize, ct: usize, units: usize, max: usize| {
            pipelined_runs(rt * ct, 1, units, max, Overlap::Captured).unwrap()
        };
        for (rt, ct, units, max, pipelined) in [
            (64, 256, 120, 36, true),
            (512, 256, 120, 36, true),
            (64, 256, 120, 64, false),
            (3, 80, 5, 20, true),
            (1, 300, 1, 64, false),
            (1, 256, 120, 64, false),
            (7, 41, 3, 14, true),
        ] {
            let old = if pipelined {
                piped(rt, ct, units, max)
            } else {
                runs(rt * ct, units, max)
            };
            let r = row_runs(rt, ct, units, max, pipelined, &old, COL_BROADCAST)
                .unwrap_or_else(|| panic!("[{rt}, {ct}] on {units}: no row runs"));
            let mut next = 0;
            for run in &r {
                assert_eq!(run.start, next, "[{rt}, {ct}]: contiguous");
                assert!(!run.is_empty() && run.len() <= max, "[{rt}, {ct}]: {run:?}");
                assert_eq!(
                    run.start / ct,
                    (run.end - 1) / ct,
                    "[{rt}, {ct}]: {run:?} in one row"
                );
                next = run.end;
            }
            assert_eq!(next, rt * ct);
            if pipelined {
                assert!(
                    r.len() >= 2 * units,
                    "[{rt}, {ct}]: {} runs on {units}",
                    r.len()
                );
            }
            assert!(
                r.len() >= old.len().min(units),
                "[{rt}, {ct}]: {} runs where {} were",
                r.len(),
                old.len()
            );
        }
        // A chunk's RMSNorm division (`[64, 2048]` by `[64, 1]`): cut by rows at the fewest runs,
        // four units took 32 tiles each where 120 took one or two (the first rule; the 1.7B's
        // prefill at 1,000 tokens 8% slower). Costed, it keeps every unit.
        let r = row_runs(2, 64, 120, 64, false, &runs(128, 120, 64), COL_BROADCAST).unwrap();
        assert!(r.len() >= 120, "{} runs", r.len());
        assert_eq!(
            row_runs(
                512,
                8,
                120,
                36,
                true,
                &piped(512, 8, 120, 36),
                COL_BROADCAST
            ),
            None,
            "a row shorter than a pipelined run"
        );
        assert_eq!(
            row_runs(2, 256, 120, 36, true, &runs(512, 120, 12), COL_BROADCAST),
            None,
            "too few runs for every unit"
        );
    }

    /// A column broadcast (`B` `[rows, 1]`) whose rows hold a run each reads, a run, `A`'s tiles
    /// inside one tile row and that row's one tile of `B`, once, into one slot; switched off
    /// ([`set_col_once`]), `B`'s tile beside every tile of `A` as before.
    #[test]
    fn a_column_broadcast_reads_its_row_s_tile_once_a_run() {
        let op = Eltwise {
            kind: crate::sfpu::ops::kind_sfpu::DIV,
            scalar: 0.0,
            scalar2: 0.0,
        };
        let mut alloc = DramAlloc::new(&Dram::FULL);
        let (rows, cols) = (96, 32 * 80);
        let a = DramTensor::alloc_elem(&mut alloc, rows, cols, Elem::F32).unwrap();
        let b = DramTensor::alloc_elem(&mut alloc, rows, 1, Elem::F32).unwrap();
        let ct = a.grid()[1];
        let b_ref = b.tensor_ref().encode();
        let tile_of = |e: &[[u32; 8]]| {
            let mut out = Vec::new();
            expanded(e, &mut out);
            out.into_iter().map(|e| e.unwrap()).collect::<Vec<_>>()
        };
        for (units, overlap) in [
            (1, Overlap::Off),
            (5, Overlap::Captured),
            (4, Overlap::Fresh),
        ] {
            let work = sfpu_eltwise(&mut alloc, op, &a, Some(&b), None, units, overlap, None)
                .unwrap()
                .unwrap();
            for job in &work.jobs {
                let Step::List { entries, .. } = &job[0] else {
                    panic!("a job begins with its gather")
                };
                let (first, count) = (entries[0][1] as usize, entries[0][2] as usize);
                assert_eq!(first / ct, (first + count - 1) / ct, "a run inside one row");
                assert_eq!(entries[3][2], 1, "one tile of B a run");
                let reads = tile_of(&entries[3..6]);
                assert_eq!(reads.len(), 1);
                let want = tile_of(&[
                    [record::READ_RUN, (first / ct) as u32, 1, 0, 0, 1, 0, 0],
                    b_ref[0],
                    b_ref[1],
                ]);
                assert_eq!(
                    (reads[0][1], reads[0][3]),
                    (want[0][1], want[0][3]),
                    "row {}'s tile",
                    first / ct
                );
            }
            alloc.free(&work.out.placement);
        }
        let _held = super::SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
        let was = set_col_once(false);
        let work = sfpu_eltwise(
            &mut alloc,
            op,
            &a,
            Some(&b),
            None,
            5,
            Overlap::Captured,
            None,
        );
        set_col_once(was);
        let work = work.unwrap().unwrap();
        for job in &work.jobs {
            let Step::List { entries, .. } = &job[0] else {
                panic!("a job begins with its gather")
            };
            assert_eq!(
                entries[3][2], entries[0][2],
                "off: B's tile beside every tile of A"
            );
        }
        alloc.free(&work.out.placement);
    }

    /// A [`Broadcast::Block`] op reads, beside each of `A`'s tiles `(i, j)`, `B`'s tile
    /// `(i % B's tile rows, j)`: what a gather expanding `B` to `A`'s shape would have put in the
    /// slot, over runs that start anywhere in a repeat and span several (one unit, several units,
    /// both overlaps), with nothing else of `B` read.
    ///
    /// [`Broadcast::Block`]: crate::sfpu::ops::Broadcast::Block
    #[test]
    fn a_block_broadcast_reads_b_s_tile_rows_again_down_a() {
        use crate::sfpu::ops::Broadcast;
        let op = Eltwise {
            kind: crate::kind::ADD,
            scalar: 0.0,
            scalar2: 0.0,
        };
        let mut checked = 0;
        for (b_rows, repeats, cols) in [(32, 2, 32), (64, 4, 96), (64, 3, 40), (96, 2, 300)] {
            let mut alloc = DramAlloc::new(&Dram::FULL);
            let a = DramTensor::alloc_elem(&mut alloc, b_rows * repeats, cols, Elem::F32).unwrap();
            let b = DramTensor::alloc_elem(&mut alloc, b_rows, cols, Elem::F32).unwrap();
            assert_eq!(broadcast_of(op, &a, Some(&b)).unwrap().1, Broadcast::Block);
            assert_eq!(block_repeats(&a, &b), Some(repeats));
            let ([_, ct], [brt, _]) = (a.grid(), b.grid());
            // What `B`'s tile `t` is read from, by a one-tile plain run.
            let b_ref = b.tensor_ref().encode();
            let source = |t: usize| {
                let mut out = Vec::new();
                expanded(
                    &[
                        [record::READ_RUN, t as u32, 1, 0, 0, ct as u32, 0, 0],
                        b_ref[0],
                        b_ref[1],
                    ],
                    &mut out,
                );
                let e = out[0].clone().unwrap();
                (e[1], e[3])
            };
            for (units, overlap) in [
                (1, Overlap::Off),
                (3, Overlap::Fresh),
                (5, Overlap::Captured),
            ] {
                let work = sfpu_eltwise(&mut alloc, op, &a, Some(&b), None, units, overlap, None)
                    .unwrap()
                    .unwrap();
                for job in &work.jobs {
                    let Step::List { entries, .. } = &job[0] else {
                        panic!("a job begins with its gather")
                    };
                    // `A`'s run first, then `B`'s records.
                    let (first, count) = (entries[0][1] as usize, entries[0][2] as usize);
                    let b_at = entries[3][3];
                    let mut reads = Vec::new();
                    expanded(&entries[3..], &mut reads);
                    let reads: Vec<[u32; 8]> = reads.into_iter().map(Result::unwrap).collect();
                    assert_eq!(reads.len(), count, "a tile of B beside each tile of A");
                    for (n, e) in reads.iter().enumerate() {
                        let t = first + n;
                        let (i, j) = (t / ct, t % ct);
                        assert_eq!(e[4], b_at + (n as u64 * TILE_SLOT) as u32, "slot {n}");
                        assert_eq!(
                            (e[1], e[3]),
                            source((i % brt) * ct + j),
                            "A's tile ({i}, {j}) reads B's ({}, {j})",
                            i % brt
                        );
                        checked += 1;
                    }
                }
                alloc.free(&work.out.placement);
            }
        }
        assert!(checked > 100, "{checked}");
        // Not a block: a `B` whose rows are not whole tiles, or do not divide `A`'s.
        let mut alloc = DramAlloc::new(&Dram::FULL);
        let a = DramTensor::alloc_elem(&mut alloc, 128, 64, Elem::F32).unwrap();
        for rows in [16, 48, 96] {
            let b = DramTensor::alloc_elem(&mut alloc, rows, 64, Elem::F32).unwrap();
            assert!(broadcast_of(op, &a, Some(&b)).is_err(), "[{rows}, 64]");
        }
    }

    /// `entries` with each record expanded, appended to `out`.
    fn expanded(entries: &[[u32; 8]], out: &mut Vec<Result<[u32; 8], Vec<u32>>>) {
        let mut i = 0;
        while i < entries.len() {
            let n = record::len(entries[i][0]);
            if n == 1 {
                out.push(Ok(entries[i]));
            } else {
                record::expand(&entries[i..i + n], |e| {
                    out.push(Ok(e));
                    Ok(())
                })
                .unwrap_or_else(|c| panic!("record refused: code {c}"));
            }
            i += n;
        }
    }

    /// One job as the mover runs it: every entry in order, records expanded,
    /// a `WAIT` between what were separate lists (and, in a transfer, between
    /// a batch's reads and its writes, which the credit orders), and each
    /// kernel as its programs' first words (`None` for a list entry).
    fn stream(job: &Job) -> Vec<Result<[u32; 8], Vec<u32>>> {
        let mut out = Vec::new();
        let mut after_list = false;
        for step in job {
            match step {
                Step::List { entries, .. } => {
                    if after_list {
                        out.push(Ok([op::WAIT, 0, 0, 0, 0, 0, 0, 0]));
                    }
                    expanded(entries, &mut out);
                    after_list = true;
                }
                Step::Transfer { batches, .. } => {
                    if after_list {
                        out.push(Ok([op::WAIT, 0, 0, 0, 0, 0, 0, 0]));
                    }
                    for batch in batches {
                        expanded(&batch.read, &mut out);
                        out.push(Ok([op::WAIT, 0, 0, 0, 0, 0, 0, 0]));
                        expanded(&batch.write, &mut out);
                    }
                    after_list = true;
                }
                Step::Kernel { roles, init, .. } => {
                    let mut k: Vec<u32> = roles.iter().map(|p| p.len() as u32).collect();
                    k.extend(
                        init.iter()
                            .flat_map(|(s, v, m)| [s.index() as u32, *v as u32, *m as u32]),
                    );
                    out.push(Err(k));
                    after_list = false;
                }
            }
        }
        out
    }

    /// Records expand to the entries the old builders made, job for job.
    fn same_jobs(got: &[Job], want: &[Job], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: jobs");
        for (k, (g, w)) in got.iter().zip(want).enumerate() {
            let (g, w) = (stream(g), stream(w));
            assert_eq!(g.len(), w.len(), "{what}: job {k} length");
            for (e, (a, b)) in g.iter().zip(&w).enumerate() {
                assert_eq!(a, b, "{what}: job {k}, entry {e}");
            }
        }
    }

    /// Two allocators in the same state, so both builders place their output
    /// where the other does, and the same operands in each.
    fn pair(dram: &Dram, shapes: &[[usize; 2]]) -> [(DramAlloc, Vec<DramTensor>); 2] {
        [0, 1].map(|_| {
            let mut a = DramAlloc::new(dram);
            let t = shapes
                .iter()
                .map(|&[r, c]| DramTensor::alloc(&mut a, r, c).unwrap())
                .collect();
            (a, t)
        })
    }

    const DRAMS: [u8; 3] = [0xFF, 0b0111_0110, 0b1];

    #[test]
    fn matmul_records_expand_to_the_old_lists() {
        use crate::matmul::{Fidelity, SrcRoute};
        let cases = [
            ([64, 784], false, [784, 128], false),
            ([64, 128], false, [128, 10], false),
            ([64, 10], false, [128, 10], true),
            ([64, 128], true, [64, 10], false),
            ([37, 45], true, [37, 70], false),
            ([96, 320], false, [320, 288], false),
        ];
        for mask in DRAMS {
            let dram = Dram::from_usable_mask(mask);
            for (sa, ta, sb, tb) in cases {
                for units in [1, 3, 8] {
                    let [(mut a1, t1), (mut a2, t2)] = pair(&dram, &[sa, sb]);
                    let route = SrcRoute::Tf32FromFp32;
                    let f = Fidelity::HiFi4;
                    let got = super::matmul_dram(
                        &mut a1, &t1[0], ta, &t1[1], tb, route, f, units, false, false,
                    )
                    .unwrap();
                    let want =
                        reference::matmul_dram(&mut a2, &t2[0], ta, &t2[1], tb, route, f, units)
                            .unwrap();
                    assert_eq!(got.out, want.out);
                    same_jobs(
                        &got.jobs,
                        &want.jobs,
                        &format!("{sa:?}@{sb:?} {mask:#x} {units}"),
                    );
                }
            }
        }
    }

    /// A fill touches exactly the edge tiles, each once, with the valid region
    /// of the tile it is: the corner both edges', the rest one edge's.
    #[test]
    fn fill_pad_touches_each_edge_tile_once() {
        use std::collections::BTreeMap;
        for mask in DRAMS {
            let dram = Dram::from_usable_mask(mask);
            for [r, c] in [[37, 70], [64, 70], [37, 64], [64, 64], [1, 1], [500, 33]] {
                for units in [1, 3, 8] {
                    let mut a = DramAlloc::new(&dram);
                    let t = DramTensor::alloc(&mut a, r, c).unwrap();
                    let [rt, ct] = t.grid();
                    let mut want = BTreeMap::new();
                    for i in 0..rt {
                        for j in 0..ct {
                            let vr = if i == rt - 1 { r % 32 } else { 0 };
                            let vc = if j == ct - 1 { c % 32 } else { 0 };
                            if vr != 0 || vc != 0 {
                                let s = t.tile(i, j);
                                let key = (s.channel().index() as u32, s.offset() as u32);
                                want.insert(
                                    key,
                                    fill::param(
                                        if vr == 0 { 32 } else { vr as u32 },
                                        if vc == 0 { 32 } else { vc as u32 },
                                    ),
                                );
                            }
                        }
                    }
                    let jobs = super::fill_pad(&t, f32::NEG_INFINITY, units).unwrap();
                    let mut got = BTreeMap::new();
                    for job in &jobs {
                        // B reads and fills a batch's tiles; NC writes each back
                        // from its slot, after the batch's credit.
                        let e: Vec<_> = stream(job).into_iter().map(Result::unwrap).collect();
                        let mut filled = BTreeMap::new();
                        for w in e.split(|x| x[0] == op::WAIT) {
                            let reads: Vec<_> = w
                                .iter()
                                .filter(|x| x[0] == op::READ || x[0] == op::FILL)
                                .collect();
                            for pair in reads.chunks(2) {
                                let (rd, cp) = (pair[0], pair[1]);
                                assert_eq!((rd[0], cp[0]), (op::READ, op::FILL));
                                assert_eq!(cp[1], f32::NEG_INFINITY.to_bits());
                                assert_eq!(cp[3], rd[4], "in its slot");
                                assert!(got.insert((rd[1], rd[3]), cp[2]).is_none(), "twice");
                                filled.insert(rd[4] + TILE_DATA as u32, (rd[1], rd[3]));
                            }
                            for wr in w.iter().filter(|x| x[0] == op::WRITE) {
                                let (ch, off) = filled[&wr[4]];
                                assert_eq!((wr[1], wr[3]), (ch, off + TILE_DATA as u32));
                            }
                        }
                    }
                    assert_eq!(got, want, "[{r}, {c}] {mask:#x} {units}");
                    assert!(jobs.len() <= units.max(1) || want.len() > 192 * units);
                }
            }
        }
    }

    /// The pad an op leaves, from its algebra.
    #[test]
    fn ops_declare_the_padding_they_leave() {
        let dram = Dram::from_usable_mask(0xFF);
        let mut a = DramAlloc::new(&dram);
        let zero = DramTensor::alloc(&mut a, 37, 70).unwrap();
        zero.set_pad(Pad::Zero);
        let undef = DramTensor::alloc(&mut a, 37, 70).unwrap();
        let row = DramTensor::alloc(&mut a, 1, 70).unwrap();
        row.set_pad(Pad::Zero);
        let whole = DramTensor::alloc(&mut a, 64, 64).unwrap();
        assert_eq!(
            whole.pad(),
            Pad::Zero,
            "no ragged edge, nothing to be wrong"
        );
        assert_eq!(undef.pad(), Pad::Undefined);
        let e = |kind, scalar| Eltwise {
            scalar2: 0.0,
            kind,
            scalar,
        };
        let p = |op: Eltwise, ins: &[&DramTensor]| op.produces(ins);
        assert_eq!(p(e(kind::ADD, 0.0), &[&zero, &zero]), Pad::Zero);
        assert_eq!(p(e(kind::ADD, 0.0), &[&zero, &undef]), Pad::Undefined);
        assert_eq!(p(e(kind::MUL_SCALAR, 3.0), &[&zero]), Pad::Zero);
        assert_eq!(
            p(e(kind::MUL_SCALAR, f32::INFINITY), &[&zero]),
            Pad::Undefined
        );
        assert_eq!(p(e(kind::MUL_SCALAR, f32::NAN), &[&zero]), Pad::Undefined);
        assert_eq!(p(e(kind::RELU_BACKWARD, 0.0), &[&undef, &zero]), Pad::Zero);
        assert_eq!(p(e(kind::ADD_ROW, 0.0), &[&zero, &row]), Pad::Undefined);
        assert_eq!(SumRows.produces(&[&undef]), Pad::Undefined);
        assert_eq!(SumRows.produces(&[&zero]), Pad::Zero);
        assert_eq!(SumRows.requires(0), PadNeed::Any);
        assert_eq!(MatmulPadding.requires(1), PadNeed::Zero);
        assert_eq!(super::fill_pad(&whole, 0.0, 4).unwrap().len(), 0);
    }

    /// A row view's records name its first tile, so they expand as the
    /// view's own lists did.

    #[test]
    fn runs_cover_every_item_once_evenly_and_within_the_limit() {
        for len in 0..60 {
            for units in 1..12 {
                for max in [1, 5, 96] {
                    let r = runs(len, units, max);
                    let items: Vec<usize> = r.iter().cloned().flatten().collect();
                    assert_eq!(items, (0..len).collect::<Vec<_>>(), "{len} {units} {max}");
                    let sizes: Vec<usize> = r.iter().map(|x| x.len()).collect();
                    assert!(sizes.iter().all(|&n| n <= max), "{sizes:?}");
                    let (lo, hi) = (sizes.iter().min(), sizes.iter().max());
                    if let (Some(lo), Some(hi)) = (lo, hi) {
                        assert!(hi - lo <= 1, "{len} {units} {max}: {sizes:?}");
                    }
                    // One run per unit whenever there are items enough.
                    if len >= units && len <= units * max {
                        assert_eq!(r.len(), units, "{len} {units} {max}");
                    }
                }
            }
        }
    }

    #[test]
    fn blocks_shrink_until_every_unit_has_one_and_never_grow() {
        for (mt, nt) in [(1, 1), (2, 4), (2, 1), (3, 9), (8, 16), (25, 4)] {
            for (mc, nc) in [(mt, nt), (1, nt), (mt.min(2), 1)] {
                for units in [1, 2, 3, 8, 120] {
                    let [bm, bn] = blocks([mt, nt], [mc, nc], units);
                    assert!(bm >= 1 && bm <= mc && bn >= 1 && bn <= nc);
                    let count = mt.div_ceil(bm) * nt.div_ceil(bn);
                    assert!(
                        count >= units.min(mt * nt) || (bm, bn) == (1, 1),
                        "[{mt}, {nt}] from [{mc}, {nc}] for {units}: [{bm}, {bn}] -> {count}"
                    );
                    if units == 1 {
                        assert_eq!([bm, bn], [mc, nc], "one unit keeps the plan's block");
                    }
                }
            }
        }
    }

    /// A thin product's columns are dealt so that the busiest unit holds the
    /// fewest a balanced deal can give it, `ceil(nt / units)`, in jobs no wider
    /// than the plan's block, covering every column once and in order -- and
    /// never more than [`blocks`]' deal gave it. Not for `K` blocked, a
    /// pipelined staging, more than one tile row, or no more columns than units.
    /// [`weighted_counts`] sums to its total, in proportion, the remainder to the larger remainders
    /// and then the later parts.
    #[test]
    fn weighted_counts_cut_a_total_in_proportion() {
        use super::weighted_counts;
        assert_eq!(weighted_counts(10, &[1, 1, 1]), [3, 3, 4]);
        assert_eq!(
            weighted_counts(10, &[0, 0, 0]),
            [3, 3, 4],
            "all zero is even"
        );
        assert_eq!(weighted_counts(6, &[1, 2, 3]), [1, 2, 3]);
        assert_eq!(weighted_counts(7, &[1, 2, 3]), [1, 2, 4]);
        assert_eq!(weighted_counts(5, &[3, 1]), [4, 1]);
        assert_eq!(weighted_counts(0, &[5, 1]), [0, 0]);
        assert_eq!(weighted_counts(4, &[]), Vec::<usize>::new());
        for total in [0, 1, 17, 272, 1000] {
            for w in [&[1u32, 7, 3, 0, 2][..], &[9; 120][..]] {
                assert_eq!(weighted_counts(total, w).iter().sum::<usize>(), total);
            }
        }
    }

    /// [`dealt_runs`] covers every column once, in order of rounds, at most `nc` a run: each own
    /// unit's first run `nc` wide, then each unit's share by weight; a deal whose first round would
    /// not fit is `None`.
    #[test]
    fn dealt_runs_cover_every_column_once_by_weight() {
        use super::dealt_runs;
        // The 1.7B's `gate|up`: 512 columns, 48 read ahead by 24 prefetching units (96..120), the
        // rest over 96 own units at `nc` 2.
        let deal: Vec<usize> = (0..120).collect();
        let runs = dealt_runs(48..512, 2, 96, &deal, &[]).unwrap();
        let mut cover: Vec<usize> = runs.iter().flatten().flat_map(|r| r.clone()).collect();
        cover.sort_unstable();
        assert_eq!(cover, (48..512).collect::<Vec<_>>());
        assert!(runs.iter().flatten().all(|r| !r.is_empty() && r.len() <= 2));
        // Own units: their first job of 2, then 272 in-span columns over 120: 2 each, 32 left to
        // the last 32 (units 88..120), so 88 own units read 2 in span and 8 own units 3.
        let held = |d: usize| runs[d].iter().map(|r| r.len()).sum::<usize>();
        assert!(runs[..96].iter().all(|r| r[0].len() == 2));
        assert_eq!((held(0), held(87), held(88), held(95)), (4, 4, 5, 5));
        assert_eq!((held(96), held(119)), (3, 3));
        // Round 0 in order, then rounds over every unit: the first in-span run is unit 0's.
        assert_eq!(runs[0][0], 48..50);
        assert_eq!(runs[95][0], 238..240);
        assert_eq!(runs[0][1], 240..242);
        assert_eq!(runs[96][0], 242 + 2 * 95..242 + 2 * 95 + 2);
        // Weights by unit: a unit of weight 0 takes nothing past its first job.
        let mut w = vec![1u32; 120];
        w[30] = 0;
        let weighted = dealt_runs(48..512, 2, 96, &deal, &w).unwrap();
        assert_eq!((weighted[30].len(), weighted[30][0].clone()), (1, 108..110));
        // A deal over other units' indices reads their weights.
        let other: Vec<usize> = (0..96).chain(100..124).collect();
        let mut w = vec![1u32; 124];
        w[123] = 0;
        let r = dealt_runs(48..512, 2, 96, &other, &w).unwrap();
        assert!(r[119].is_empty());
        // No room for the first round.
        assert_eq!(dealt_runs(0..191, 2, 96, &deal, &[]), None);
        assert_eq!(dealt_runs(0..512, 0, 96, &deal, &[]), None);
        assert_eq!(dealt_runs(0..512, 2, 96, &deal[..90], &[]), None);
    }

    /// X10's probe on the 1.7B's `gate|up` (`[1, 2048] @ [2048, 16384]`, 96 own units, 24
    /// prefetching): the in-span columns go over all 120, every output column is written once, as
    /// off, each prefetching unit's job read ahead stays its first, and each busy own unit's first
    /// job still reads ahead.
    #[test]
    fn the_probe_deals_the_in_span_columns_over_the_prefetching_units_too() {
        use crate::matmul::{Fidelity, SrcRoute};
        let (units, spread, k, n) = (96, 120, 2048, 16384);
        let prefetch: Vec<usize> = (units..spread).collect();
        let busy = vec![Some(tt_isa::l1::DATA.base); units];
        let built = |deal: Option<&[u32]>| {
            let mut alloc = DramAlloc::new(&Dram::FULL);
            let a = DramTensor::alloc(&mut alloc, 1, k).unwrap();
            let b = DramTensor::alloc(&mut alloc, k, n).unwrap();
            let p = DramTensor::alloc(&mut alloc, k / 32, 32).unwrap();
            let (work, dealt) = super::matmul_dram_prefetching(
                &mut alloc,
                &a,
                false,
                &b,
                false,
                SrcRoute::Tf32FromFp32,
                Fidelity::HiFi4,
                units,
                false,
                false,
                None,
                super::Reads {
                    thin: true,
                    resident_a: true,
                    unpack_b: false,
                    packed_a: Some(&p),
                    stacked_a: None,
                    stream_k: false,
                    stream_prefetch: false,
                    prefetch_units: [usize::MAX; 2],
                    block_stream: super::BlockStream::Off,
                    reuse: super::Reuse::Off,
                    out: crate::matmul::Out::Fp32,
                },
                &prefetch,
                spread,
                &busy,
                &[],
                deal,
            )
            .unwrap();
            assert_eq!(dealt, Some(spread));
            work.jobs
        };
        let first = |job: &Job| match job.first() {
            Some(Step::List { what, .. }) => Some(*what),
            _ => None,
        };
        // Per unit: its output columns, its jobs, and what its first job starts with.
        let per_unit = |jobs: &[Job]| {
            let mut cols = vec![Vec::new(); spread];
            let mut count = vec![0usize; spread];
            let mut starts = vec![None; spread];
            for (j, job) in jobs.iter().enumerate().filter(|(_, j)| !j.is_empty()) {
                let u = j % spread;
                if count[u] == 0 {
                    starts[u] = first(job);
                }
                count[u] += 1;
                for step in job {
                    let Step::List { entries, .. } = step else {
                        continue;
                    };
                    for e in entries.iter().filter(|e| e[0] == record::SCATTER) {
                        cols[u].extend(e[5] as usize..(e[5] + e[6]) as usize);
                    }
                }
            }
            (cols, count, starts)
        };
        let (off_cols, off_count, off_starts) = per_unit(&built(None));
        let (on_cols, on_count, on_starts) = per_unit(&built(Some(&[])));
        let all = |cols: &[Vec<usize>]| {
            let mut v: Vec<usize> = cols.iter().flatten().copied().collect();
            v.sort_unstable();
            v
        };
        assert_eq!(all(&off_cols), (0..n / 32).collect::<Vec<_>>());
        assert_eq!(all(&on_cols), all(&off_cols), "every column once, as off");
        // Off: the prefetching units run their one job; on, past it, the in-span columns.
        assert!(off_count[units..].iter().all(|&c| c == 1));
        assert!(on_count[units..].iter().all(|&c| c > 1));
        let in_span = |c: &[Vec<usize>], u: usize| c[u].len() - 2;
        let most = (0..spread).map(|u| in_span(&on_cols, u)).max().unwrap();
        let least = (0..spread).map(|u| in_span(&on_cols, u)).min().unwrap();
        assert_eq!((least, most), (2, 3), "272 in-span columns over 120");
        assert_eq!(
            (0..spread).map(|u| in_span(&off_cols, u)).max().unwrap(),
            3,
            "off, 80 own units read 3 in span"
        );
        for u in 0..spread {
            let want = match u < units {
                true => Some(super::BUSY_PREFETCH),
                false => Some(super::PREFETCH),
            };
            assert_eq!(on_starts[u], want, "unit {u}");
            assert_eq!(off_starts[u], want, "unit {u}, off");
        }
        // Weights move columns: unit 30 at weight 0 keeps only its first job.
        let mut w = vec![1u32; spread];
        w[30] = 0;
        let (w_cols, ..) = per_unit(&built(Some(&w)));
        assert_eq!(w_cols[30].len(), 2);
        assert_eq!(all(&w_cols), all(&off_cols));
    }

    #[test]
    fn a_wide_product_also_times_one_job_a_unit() {
        use super::{thin_blocks, THIN_BLOCKS};
        // Four columns a unit or fewer: the listed blocks alone.
        assert_eq!(thin_blocks([64, 384], 96), THIN_BLOCKS);
        let halves = thin_blocks([208, 136], 96);
        assert_eq!(
            halves.last(),
            Some(&[1, 104, 2]),
            "all of `K` in two chunks"
        );
        let wide = thin_blocks([512, 1248], 96);
        assert_eq!(wide[..THIN_BLOCKS.len()], THIN_BLOCKS);
        for kq in [8, 16, 32] {
            assert!(wide.contains(&[1, kq, 13]) && wide.contains(&[1, kq, 7]));
        }
    }

    #[test]
    fn thin_runs_give_no_unit_more_than_its_share() {
        use super::thin_runs;
        use crate::matmul::Staging;
        let load = |cols: &mut dyn Iterator<Item = usize>, units: usize| {
            let mut load = vec![0; units];
            for (j, c) in cols.enumerate() {
                load[j % units] += c;
            }
            load.into_iter().max().unwrap()
        };
        for units in [1, 7, 64, 120] {
            for nc in [1, 2, 3] {
                for nt in [
                    units + 1,
                    units * nc,
                    units * nc + 1,
                    2 * units * nc + units / 2 + 1,
                    1536,
                ] {
                    let runs = thin_runs([1, 4, nt], [4, nc], Staging::Slots, units);
                    if nt <= units {
                        assert_eq!(runs, None);
                        continue;
                    }
                    let runs = runs.unwrap();
                    let mut next = 0;
                    for r in &runs {
                        assert_eq!(r.start, next);
                        assert!(!r.is_empty() && r.len() <= nc, "{r:?} wider than {nc}");
                        next = r.end;
                    }
                    assert_eq!(next, nt);
                    let thin = load(&mut runs.iter().map(|r| r.len()), units);
                    assert_eq!(thin, nt.div_ceil(units), "nt {nt} units {units} nc {nc}");
                    let [_, bn] = blocks([1, nt], [1, nc], units);
                    let whole = load(&mut (0..nt).step_by(bn).map(|j| bn.min(nt - j)), units);
                    assert!(whole >= thin);
                }
            }
        }
        assert_eq!(thin_runs([1, 64, 256], [2, 2], Staging::Slots, 120), None);
        assert_eq!(
            thin_runs([1, 64, 256], [64, 2], Staging::SlotsHalf, 120),
            None
        );
        assert_eq!(thin_runs([2, 64, 256], [64, 2], Staging::Slots, 120), None);
        assert_eq!(thin_runs([1, 64, 120], [64, 2], Staging::Slots, 120), None);
    }

    /// What a decode step's `m = 1` products ask of GDDR, from the jobs
    /// `matmul_dram` builds (`docs/guide/matmul.md`): jobs, the rounds the
    /// busiest unit runs, and the bytes its gathers read of `A` and of `B`.
    /// `cargo test -p tt-kernels decode_products -- --nocapture` prints the table.
    #[test]
    fn resident_a_is_read_once_a_unit() {
        use crate::matmul::{Fidelity, SrcRoute};
        let units = 120;
        let count = |k: usize, n: usize, resident_a: bool| {
            let mut alloc = DramAlloc::new(&Dram::FULL);
            let a = DramTensor::alloc(&mut alloc, 1, k).unwrap();
            let b = DramTensor::alloc(&mut alloc, k, n).unwrap();
            let reads = super::Reads {
                thin: true,
                resident_a,
                unpack_b: false,
                packed_a: None,
                stacked_a: None,
                stream_k: false,
                stream_prefetch: false,
                prefetch_units: [usize::MAX; 2],
                block_stream: super::BlockStream::Off,
                reuse: super::Reuse::Off,
                out: crate::matmul::Out::Fp32,
            };
            let work = super::matmul_dram_limited(
                &mut alloc,
                &a,
                false,
                &b,
                false,
                SrcRoute::Tf32FromFp32,
                Fidelity::HiFi4,
                units,
                false,
                false,
                None,
                reads,
            )
            .unwrap();
            let mut per_unit = vec![crate::profile_mode::OpBytes::default(); units];
            for (j, job) in work.jobs.iter().enumerate() {
                for step in job {
                    if let Step::List { entries, .. } = step {
                        per_unit[j % units].count(entries);
                    }
                }
            }
            (work.jobs, per_unit)
        };
        // `gate|up` (three rounds on some units), `q` (one), `down` (K-blocked: never resident).
        for [k, n] in [[2048, 16384], [2048, 2048], [8192, 2048]] {
            let (jobs, off) = count(k, n, false);
            let (resident_jobs, on) = count(k, n, true);
            assert_eq!(jobs.len(), resident_jobs.len());
            // The thin `A` of `K` whole: one `1024 + 64`-byte read a tile.
            let a_once = (k as u64 / 32) * (1024 + 64);
            for u in 0..units {
                let (off, on) = (off[u], on[u]);
                assert_eq!(on.b, off.b, "[{k}, {n}] unit {u}: B unchanged");
                if k == 8192 || off.a == 0 {
                    assert_eq!(on, off, "[{k}, {n}] unit {u}");
                } else {
                    assert_eq!(on.a, a_once, "[{k}, {n}] unit {u}: A once");
                    assert_eq!(off.reads - on.reads, (off.a - a_once) / 1088, "unit {u}");
                }
            }
        }
    }

    /// A grouped product written as dense rows (`RowsWrite`; `docs/guide/storage-formats.md`)
    /// on the host, for both writers, at Qwen4's `down` (`[32, 512] @ [512, 2048]`, BFP8, two
    /// slots a row) and a width whose runs may cross a slot (33 tile columns):
    /// - its reads are the tiled product's, list for list and entry for entry, and its kernels
    ///   too but for the untilize's pack role;
    /// - its writes, run on a host model of each job's L1 -- the run's tiles as the kernel packs
    ///   them, in face order (`FaceRows`) or as the untilize's row block at `128 n` bytes a row
    ///   (`Untilize`) -- and of GDDR, put every datum of every page's rows in its dense slot
    ///   (`index::dense_rows_jobs`' layout) once, from L1 the kernel wrote, and nothing else;
    /// - a BF16 result is refused.
    #[test]
    fn dense_rows_writes_put_each_row_in_its_slot() {
        use crate::matmul::{Fidelity, SrcRoute};
        use std::collections::HashMap;
        use tt_isa::dm::op;
        use tt_isa::format::TileFormat;
        // A scatter's `(at, stride, page, j0, cols)`.
        type Run = (u64, u64, usize, usize, usize);
        let bfp8 = Elem::Packed(TileFormat::BFP8);
        for (pages, ff, n, units) in [(3usize, 512usize, 2048usize, 8usize), (2, 64, 33 * 32, 3)] {
            let blocks = 4;
            let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
            let b = DramTensor::alloc_elem(&mut alloc, blocks * ff, n, bfp8).unwrap();
            let a = DramTensor::alloc(&mut alloc, pages * 32, ff).unwrap();
            let pid = DramTensor::alloc_elem(&mut alloc, pages, 1, Elem::I32).unwrap();
            let route = SrcRoute::edges(a.format(), b.format()).unwrap();
            let work = |alloc: &mut DramAlloc, out, dense, narrow| {
                super::grouped_runs(
                    alloc,
                    &a,
                    &b,
                    &pid,
                    ff / 32,
                    super::Routed::Rows,
                    route,
                    Fidelity::HiFi2,
                    units,
                    0,
                    out,
                    None,
                    dense,
                    narrow,
                )
            };
            let nt = n / 32;
            let what = format!("{pages} pages of [32, {ff}] @ [{ff}, {n}] on {units} units");
            assert!(
                work(
                    &mut alloc,
                    crate::matmul::Out::Bf16,
                    Some(super::RowsWrite::FaceRows),
                    None,
                )
                .is_err(),
                "{what}: a BF16 result is refused"
            );
            // Datum `(page, r, c)` of the product, named.
            let datum =
                |page: usize, r: usize, c: usize| ((page * 32 + r) << 16 | c) as u32 | 1 << 31;
            for how in [super::RowsWrite::FaceRows, super::RowsWrite::Untilize] {
                // The tiled product the writer's runs are as wide as: the untilize's are today's.
                let narrow = (how == super::RowsWrite::FaceRows).then_some(super::FACE_ROWS_RUN);
                let tiled = work(&mut alloc, crate::matmul::Out::Fp32, None, narrow).unwrap();
                // Each scatter of the tiled product: its job, `(at, stride, page, j0, cols)`.
                let mut runs: Vec<Vec<Run>> = Vec::new();
                for job in &tiled.jobs {
                    let mut mine = Vec::new();
                    for step in job {
                        let Step::List { entries, .. } = step else {
                            continue;
                        };
                        for (i, e) in entries.iter().enumerate() {
                            if e[0] == record::SCATTER {
                                let first =
                                    record::TensorRef::decode([entries[i + 1], entries[i + 2]])
                                        .unwrap()
                                        .first as usize;
                                assert_eq!([e[3], e[4]], [0, 1], "{what}: one tile row a run");
                                let page = first / nt;
                                mine.push((
                                    u64::from(e[1]),
                                    u64::from(e[2]),
                                    page,
                                    e[5] as usize,
                                    e[6] as usize,
                                ));
                            }
                        }
                    }
                    runs.push(mine);
                }
                let what = format!("{what}, {how:?}");
                // As the session builds it: `matmul_grouped` chooses the runs.
                let dense = super::matmul_grouped(
                    &mut alloc,
                    &a,
                    &b,
                    &pid,
                    ff / 32,
                    super::Routed::Rows,
                    route,
                    Fidelity::HiFi2,
                    units,
                    0,
                    crate::matmul::Out::Fp32,
                    None,
                    Some(how),
                )
                .unwrap();
                let d = &dense.out;
                assert_eq!(
                    d.grid(),
                    [pages * 32, nt.div_ceil(32)],
                    "{what}: a slot a row"
                );
                assert_eq!(dense.jobs.len(), tiled.jobs.len(), "{what}");
                let mut gddr: HashMap<(u8, u64), u32> = HashMap::new();
                for (j, (dj, tj)) in dense.jobs.iter().zip(&tiled.jobs).enumerate() {
                    assert_eq!(dj.len(), tj.len(), "{what}: job {j}'s steps");
                    // A block (gather, kernel, writes) fits one packet with its credits, header,
                    // launch, waits and barrier (`execution_groups`, `linked_groups`).
                    for w in dj.windows(3) {
                        if let [Step::List { entries: g, .. }, Step::Kernel { .. }, Step::List { entries: s, .. }] =
                            w
                        {
                            assert!(
                                g.len() + s.len() + 6 + 8 + 3 <= tt_isa::dm::LIST_MAX as usize,
                                "{what}: job {j}'s block of {} + {} entries fits a packet",
                                g.len(),
                                s.len()
                            );
                        }
                    }
                    let mut run = runs[j].iter();
                    for (ds, ts) in dj.iter().zip(tj) {
                        match (ds, ts) {
                            (
                                Step::List { what: w, entries },
                                Step::List {
                                    entries: tiles_entries,
                                    ..
                                },
                            ) if !tiles_entries.iter().any(|e| e[0] == record::SCATTER) => {
                                assert_eq!(entries, tiles_entries, "{what}: job {j}'s {w}");
                            }
                            (Step::List { entries, .. }, Step::List { .. }) => {
                                let &(at, stride, page, j0, cols) = run.next().unwrap();
                                // The run's L1 as the kernel packs it.
                                let mut l1: HashMap<u64, u32> = HashMap::new();
                                for k in 0..cols {
                                    for r in 0..32 {
                                        for c in 0..32 {
                                            let v = datum(page, r, 32 * (j0 + k) + c);
                                            let addr = match how {
                                                super::RowsWrite::FaceRows => {
                                                    let face = 2 * (r / 16) + c / 16;
                                                    at + k as u64 * stride
                                                        + 4 * (face * 256 + r % 16 * 16 + c % 16)
                                                            as u64
                                                }
                                                super::RowsWrite::Untilize => {
                                                    at + (r * 128 * cols + 128 * k + 4 * c) as u64
                                                }
                                            };
                                            l1.insert(addr, v);
                                        }
                                    }
                                }
                                let writes = entries.len();
                                let want = match how {
                                    super::RowsWrite::FaceRows => 64 * cols,
                                    // A row's piece in each slot its columns reach.
                                    super::RowsWrite::Untilize => {
                                        32 * ((j0 + cols - 1) / 32 - j0 / 32 + 1)
                                    }
                                };
                                assert_eq!(writes, want, "{what}: job {j}'s writes");
                                for e in entries {
                                    assert_eq!(e[0], op::WRITE, "{what}: job {j}: plain writes");
                                    assert_eq!(
                                        e[3] % 64,
                                        e[4] % 64,
                                        "{what}: ends congruent mod 64"
                                    );
                                    assert!(e[5] <= 4096 && e[5] % 64 == 0, "{what}: {e:?}");
                                    for w in 0..u64::from(e[5]) / 4 {
                                        let v = *l1.get(&(u64::from(e[4]) + 4 * w)).unwrap_or_else(
                                            || panic!("{what}: job {j} writes L1 not packed"),
                                        );
                                        let at = (e[1] as u8, u64::from(e[3]) + 4 * w);
                                        assert!(
                                            gddr.insert(at, v).is_none(),
                                            "{what}: {at:?} written twice"
                                        );
                                    }
                                }
                            }
                            (Step::Kernel { roles: dr, .. }, Step::Kernel { roles: tr, .. }) => {
                                let same = match how {
                                    super::RowsWrite::FaceRows => 3,
                                    super::RowsWrite::Untilize => 2,
                                };
                                assert_eq!(dr[..same], tr[..same], "{what}: job {j}'s kernel");
                                if how == super::RowsWrite::Untilize {
                                    assert_ne!(dr[2], tr[2], "{what}: the untilize's pack");
                                }
                            }
                            _ => panic!("{what}: job {j}: steps differ in kind"),
                        }
                    }
                }
                assert_eq!(gddr.len(), pages * 32 * n, "{what}: every datum once");
                for page in 0..pages {
                    for r in 0..32 {
                        for c in 0..n {
                            let slot = d.tile(32 * page + r, c / 1024);
                            let at = slot.offset() + TILE_DATA + 4 * (c % 1024) as u64;
                            assert_eq!(
                                gddr.get(&(slot.channel().index(), at)),
                                Some(&datum(page, r, c)),
                                "{what}: page {page} row {r} column {c}"
                            );
                        }
                    }
                }
                alloc.free(&dense.out.placement);
            }
        }
    }

    /// The mover entries of a Qwen4-shaped layer chunk's combine, on the busiest unit, from the
    /// host's job lists with records expanded: today's (`down` tiled, eight face-row selects)
    /// against the dense rows' (`down` written dense, eight dense selects). `t` 1,024, `k` 8, `H`
    /// 2,048, 256 experts of `ff` 512 (pages as `route_pages` makes them: `t k / 32 + E`), 120
    /// units. Card time outside products follows entries (~0.18 us an entry). Prints;
    /// `cargo test -p tt-kernels --lib combine_entry_census -- --ignored --nocapture`.
    #[test]
    #[ignore = "a census: prints entry counts, checks nothing"]
    fn combine_entry_census() {
        use crate::matmul::{Fidelity, SrcRoute};
        use tt_isa::dm::op;
        use tt_isa::format::TileFormat;
        let (t, k, h, experts, ff, units) = (1024usize, 8usize, 2048usize, 256usize, 512usize, 120);
        let pages = (t * k).div_ceil(32) + experts;
        // Per unit: B reads, B tilizes, B other entries, NC writes, kernels.
        #[derive(Default, Clone, Copy, Debug)]
        struct Count {
            reads: usize,
            tilizes: usize,
            other: usize,
            writes: usize,
            kernels: usize,
        }
        fn count_into(c: &mut Count, entries: &[[u32; 8]], side_nc: Option<bool>) {
            let mut i = 0;
            while i < entries.len() {
                let n = record::len(entries[i][0]);
                let mut one = |e: [u32; 8]| {
                    match e[0] {
                        op::WRITE => c.writes += 1,
                        _ if side_nc == Some(true) => c.writes += 1,
                        op::READ => c.reads += 1,
                        op::TILIZE => c.tilizes += 1,
                        _ => c.other += 1,
                    }
                    Ok(())
                };
                if n == 1 {
                    one(entries[i]).unwrap();
                } else {
                    record::expand(&entries[i..i + n], &mut one).unwrap();
                }
                i += n;
            }
        }
        let census = |jobs: &[Job], times: usize| -> Vec<Count> {
            let width = units.min(jobs.len()).max(1);
            let mut per = vec![Count::default(); width];
            for (j, job) in jobs.iter().enumerate() {
                let c = &mut per[j % width];
                for step in job {
                    match step {
                        Step::List { entries, .. } => count_into(c, entries, None),
                        Step::Kernel { .. } => c.kernels += 1,
                        Step::Transfer { batches, .. } => {
                            for b in batches {
                                count_into(c, &b.read, Some(false));
                                count_into(c, &b.write, Some(true));
                            }
                        }
                    }
                }
            }
            for c in &mut per {
                *c = Count {
                    reads: c.reads * times,
                    tilizes: c.tilizes * times,
                    other: c.other * times,
                    writes: c.writes * times,
                    kernels: c.kernels * times,
                };
            }
            per
        };
        let show = |what: &str, per: &[Count]| {
            let b = |c: &Count| c.reads + c.tilizes + c.other;
            let busy_b = per.iter().max_by_key(|c| b(c)).unwrap();
            let busy_nc = per.iter().max_by_key(|c| c.writes).unwrap();
            let total = per.iter().fold(Count::default(), |a, c| Count {
                reads: a.reads + c.reads,
                tilizes: a.tilizes + c.tilizes,
                other: a.other + c.other,
                writes: a.writes + c.writes,
                kernels: a.kernels + c.kernels,
            });
            println!(
                "{what}: {} units; busiest B {} (reads {}, tilizes {}, other {}), busiest NC {} \
                 writes; total B reads {}, tilizes {}, other {}, NC writes {}, kernels {}",
                per.len(),
                b(busy_b),
                busy_b.reads,
                busy_b.tilizes,
                busy_b.other,
                busy_nc.writes,
                total.reads,
                total.tilizes,
                total.other,
                total.writes,
                total.kernels
            );
        };
        let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
        let bfp8 = Elem::Packed(TileFormat::BFP8);
        let b = DramTensor::alloc_elem(&mut alloc, experts * ff, h, bfp8).unwrap();
        let a = DramTensor::alloc(&mut alloc, pages * 32, ff).unwrap();
        let pid = DramTensor::alloc_elem(&mut alloc, pages, 1, Elem::I32).unwrap();
        let route = SrcRoute::edges(a.format(), b.format()).unwrap();
        let down = |alloc: &mut DramAlloc, dense| {
            super::matmul_grouped(
                alloc,
                &a,
                &b,
                &pid,
                ff / 32,
                super::Routed::Rows,
                route,
                Fidelity::HiFi2,
                units,
                0,
                crate::matmul::Out::Fp32,
                None,
                dense,
            )
            .unwrap()
        };
        let idx = DramTensor::alloc_elem(&mut alloc, 1, t, Elem::I32).unwrap();
        let out = DramTensor::alloc(&mut alloc, t, h).unwrap();
        let tiled = down(&mut alloc, None);
        show("(c) down, tiled", &census(&tiled.jobs, 1));
        let faces = crate::index::select_rows_jobs(&tiled.out, &idx, 1, &out, units).unwrap();
        show("(a) 8 face-row selects", &census(&faces, k));
        for how in [super::RowsWrite::FaceRows, super::RowsWrite::Untilize] {
            let dense = down(&mut alloc, Some(how));
            show(&format!("(c) down, dense {how:?}"), &census(&dense.jobs, 1));
            if how == super::RowsWrite::Untilize {
                let picks =
                    crate::index::select_dense_jobs(&dense.out, pages * 32, &idx, &out, units)
                        .unwrap();
                show("(b) 8 dense selects", &census(&picks, k));
                let picks = DramTensor::alloc_elem(&mut alloc, t, k, Elem::I32).unwrap();
                let fused =
                    super::combine_dense_jobs(&dense.out, pages * 32, &picks, None, &out, units)
                        .unwrap();
                show("(d) the fused combine", &census(&fused, 1));
                let (w, _) = super::combine_width(k).unwrap();
                let half = 2 * TILE_SLOT + (k * w) as u64 * 4096 + 64 + w as u64 * TILE_SLOT;
                let arena = crate::l1::arena();
                println!(
                    "(d) blocks of up to {w} tile columns; L1 a unit {} bytes (two halves of \
                     {half}) of the arena's {}",
                    2 * half,
                    arena.end - arena.base
                );
            }
        }
    }

    /// [`combine_blocks`] deals every output tile once, a unit's run at most one tile longer
    /// than another's, each block inside one tile row and one dense slot and at most `wmax`
    /// wide.
    #[test]
    fn combine_blocks_deal_every_tile_once_evenly() {
        use super::*;
        for (grid, units, wmax) in [
            ([32, 64], 120, 11),
            ([1, 64], 120, 11),
            ([2, 33], 7, 5),
            ([3, 2], 1, 32),
            ([5, 100], 13, 3),
            ([1, 1], 4, 1),
        ] {
            let [ort, ct] = grid;
            let dealt = combine_blocks(grid, units, wmax);
            let mut seen = vec![0u32; ort * ct];
            let sizes: Vec<usize> = dealt
                .iter()
                .map(|unit| unit.iter().map(|b| b.w).sum())
                .collect();
            for b in dealt.iter().flatten() {
                assert!(
                    b.w >= 1 && b.w <= wmax,
                    "{grid:?}: {b:?} at most {wmax} wide"
                );
                assert!(b.ti < ort && b.j0 + b.w <= ct, "{grid:?}: {b:?} inside");
                assert_eq!(
                    b.j0 / 32,
                    (b.j0 + b.w - 1) / 32,
                    "{grid:?}: {b:?} in one slot"
                );
                for j in b.j0..b.j0 + b.w {
                    seen[b.ti * ct + j] += 1;
                }
            }
            assert!(seen.iter().all(|&n| n == 1), "{grid:?}: every tile once");
            let (lo, hi) = (sizes.iter().min().unwrap(), sizes.iter().max().unwrap());
            assert!(hi - lo <= 1, "{grid:?} over {units}: runs {lo}..={hi}");
            assert_eq!(dealt.len(), units.min(ort * ct), "{grid:?}: a run a unit");
        }
    }

    /// [`combine_dense_jobs`]' kernels fit: for 1 to 32 picks, the widest block's two halves
    /// in the arena and its role programs within the runner's slot and loop rules, with each
    /// negative control too; and every block's lists within a list, ragged or not.
    #[test]
    fn combine_dense_programs_and_lists_fit() {
        use super::*;
        for k in [1, 2, 3, 8, 16, 32] {
            let (w, plan) = combine_width(k).unwrap_or_else(|| panic!("{k} picks fit"));
            assert!(w >= 1);
            for probe in [
                CombineProbe::Off,
                CombineProbe::TileizeOff,
                CombineProbe::FaceOrderOff,
            ] {
                for h in 0..2 {
                    let (code, loops) =
                        combine_roles(k, w, &plan.halves[h], &plan.sems, probe).unwrap();
                    for (c, l) in code.iter().zip(&loops) {
                        assert!(
                            c.len() <= tt_isa::mailbox::PROGRAM_MAX as usize,
                            "{k} picks"
                        );
                        crate::code::check(l, c.len() as u32).unwrap();
                    }
                }
            }
            let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
            let (rows, h) = (96, 33 * 32);
            // Laid dense: a tile row a table row, a slot every 32 tile columns.
            let dense = DramTensor::alloc(&mut alloc, rows * 32, 2 * 32).unwrap();
            let zero = DramTensor::alloc(&mut alloc, 1, 32).unwrap();
            for t in [1, 32, 37, 64] {
                let picks = DramTensor::alloc_elem(&mut alloc, t, k, Elem::I32).unwrap();
                let out = DramTensor::alloc(&mut alloc, t, h).unwrap();
                for units in [1, 8, 120] {
                    let jobs =
                        combine_dense_jobs(&dense, rows, &picks, Some(&zero), &out, units).unwrap();
                    for step in jobs.iter().flatten() {
                        if let Step::List { entries, .. } = step {
                            assert!(entries.len() + 16 < tt_isa::dm::LIST_MAX as usize);
                        }
                    }
                }
            }
        }
    }

    /// What [`combine_dense_jobs`] refuses, by name, before any work: picks not I32, no pick or
    /// more than a row of an index tile, an output not `[t, n]` F32 or a table not laid dense
    /// for it, and a ragged tile row with no zeroed tile to read its padding rows from.
    #[test]
    fn combine_dense_refuses_what_it_cannot_combine() {
        use super::*;
        let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
        let (rows, t) = (64, 40);
        let dense = DramTensor::alloc(&mut alloc, rows * 32, 32).unwrap();
        let zero = DramTensor::alloc(&mut alloc, 1, 32).unwrap();
        let picks = DramTensor::alloc_elem(&mut alloc, t, 8, Elem::I32).unwrap();
        let out = DramTensor::alloc(&mut alloc, t, 64).unwrap();
        let shape = |r: Result<Vec<Job>>| match r {
            Err(TensorError::Shape(m)) => m,
            other => panic!("refused by shape, not {:?}", other.map(|j| j.len())),
        };
        assert!(combine_dense_jobs(&dense, rows, &picks, Some(&zero), &out, 4).is_ok());
        let f32_picks = DramTensor::alloc(&mut alloc, t, 8).unwrap();
        assert!(combine_dense_jobs(&dense, rows, &f32_picks, Some(&zero), &out, 4).is_err());
        let wide = DramTensor::alloc_elem(&mut alloc, t, 33, Elem::I32).unwrap();
        shape(combine_dense_jobs(
            &dense,
            rows,
            &wide,
            Some(&zero),
            &out,
            4,
        ));
        let short = DramTensor::alloc(&mut alloc, t - 1, 64).unwrap();
        shape(combine_dense_jobs(
            &dense,
            rows,
            &picks,
            Some(&zero),
            &short,
            4,
        ));
        let i32_out = DramTensor::alloc_elem(&mut alloc, t, 64, Elem::I32).unwrap();
        shape(combine_dense_jobs(
            &dense,
            rows,
            &picks,
            Some(&zero),
            &i32_out,
            4,
        ));
        // A table of 65 rows is not this one's dense copy, nor one of 33 slots' columns.
        shape(combine_dense_jobs(
            &dense,
            rows + 1,
            &picks,
            Some(&zero),
            &out,
            4,
        ));
        let wide_out = DramTensor::alloc(&mut alloc, t, 33 * 32).unwrap();
        shape(combine_dense_jobs(
            &dense,
            rows,
            &picks,
            Some(&zero),
            &wide_out,
            4,
        ));
        let m = shape(combine_dense_jobs(&dense, rows, &picks, None, &out, 4));
        assert!(m.contains("zeroed"), "{m}");
    }

    /// What a grouped product reads, by unit, at Inkling 2 Mini's shapes on one of two
    /// cards (64 experts and the zero block, `ff` 1152, hidden 2304, a 128-token chunk's 96
    /// pages): each page's `A` once a unit, `B` its block once. `cargo test -p tt-kernels
    /// grouped_products_read -- --nocapture` prints the table.
    #[test]
    fn grouped_products_read_a_page_once_a_unit() {
        use crate::matmul::{Fidelity, SrcRoute};
        use tt_isa::dm::record;
        use tt_isa::format::TileFormat;
        let units = 120;
        let (hidden, ff, blocks, pages) = (2304, 1152, 65, 96);
        let bfp8 = Elem::Packed(TileFormat::BFP8);
        for mode in [super::Routed::Columns, super::Routed::Rows] {
            let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
            let (k, b) = match mode {
                super::Routed::Columns => (
                    hidden,
                    DramTensor::alloc_elem(&mut alloc, hidden, blocks * ff, bfp8).unwrap(),
                ),
                super::Routed::Rows => (
                    ff,
                    DramTensor::alloc_elem(&mut alloc, blocks * ff, hidden, bfp8).unwrap(),
                ),
            };
            let a = DramTensor::alloc(&mut alloc, pages * 32, k).unwrap();
            let pid = DramTensor::alloc_elem(&mut alloc, pages, 1, Elem::I32).unwrap();
            let route = SrcRoute::edges(a.format(), b.format()).unwrap();
            let work = super::matmul_grouped(
                &mut alloc,
                &a,
                &b,
                &pid,
                ff / 32,
                mode,
                route,
                Fidelity::HiFi2,
                units,
                0,
                crate::matmul::Out::Fp32,
                None,
                None,
            )
            .unwrap();
            // Each indexed gather as the gather its index (any valid block) makes.
            let mut per_unit = vec![crate::profile_mode::OpBytes::default(); units];
            for (j, job) in work.jobs.iter().enumerate() {
                for step in job {
                    let Step::List { entries, .. } = step else {
                        continue;
                    };
                    let mut plain = Vec::with_capacity(entries.len());
                    let mut i = 0;
                    while i < entries.len() {
                        let n = record::len(entries[i][0]).max(1);
                        if entries[i][0] == record::GATHER_INDEXED {
                            let g = record::indexed_gather(&entries[i..i + n], &mut |_| 0).unwrap();
                            plain.extend_from_slice(&g);
                        } else {
                            plain.extend_from_slice(&entries[i..(i + n).min(entries.len())]);
                        }
                        i += n;
                    }
                    per_unit[j % units].count(&plain);
                }
            }
            let total =
                per_unit
                    .iter()
                    .fold(crate::profile_mode::OpBytes::default(), |mut t, u| {
                        t.read += u.read;
                        t.reads += u.reads;
                        t.a += u.a;
                        t.b += u.b;
                        t
                    });
            // `B`: each page its expert's block once, a BFP8 slot a tile. `A`: a page's tile row
            // of F32 tiles once, on the one unit it is dealt to.
            let b_tiles = (hidden / 32) * (ff / 32);
            let b_once = (pages * b_tiles) as u64 * TileFormat::BFP8.slot_bytes();
            let a_once = (pages * (k / 32)) as u64 * TileFormat::FP32.slot_bytes();
            println!(
                "{mode:?}: {} jobs, read {:.1} MB in {} reads: A {:.1} MB (once a page {:.1}), B {:.1} MB (a block a page {:.1})",
                work.jobs.len(),
                total.read as f64 / 1e6,
                total.reads,
                total.a as f64 / 1e6,
                a_once as f64 / 1e6,
                total.b as f64 / 1e6,
                b_once as f64 / 1e6,
            );
            assert_eq!(total.b, b_once, "{mode:?}: B once a page");
            assert_eq!(total.a, a_once, "{mode:?}: A once a page");
            // A page's jobs on one unit, and 96 pages on 96 units.
            for (j, job) in work.jobs.iter().enumerate() {
                assert!(
                    job.is_empty() || j % units < pages,
                    "{mode:?}: job {j} on an idle unit"
                );
            }
        }
    }

    /// What skipping the pages that hold no picks saves (`docs/guide/mixture-of-experts.md`): the three
    /// products' jobs built at Inkling 2 Mini's shapes, and at twice its experts, on one of two
    /// cards, each page's id as a route table of uniform and of skewed picks names it, counted unit
    /// by unit (`grouped_bytes`). Beside it, R2's next design, counted and not built: runs of `W`
    /// consecutive pages a unit, `B` read where a run's id changes. `--nocapture` prints the table.
    #[test]
    fn skipped_pages_read_no_weights() {
        use crate::matmul::{Fidelity, SrcRoute};
        use tt_isa::format::TileFormat;
        let units = 120;
        let bfp8 = Elem::Packed(TileFormat::BFP8);
        let route = SrcRoute::edges(TileFormat::FP32, TileFormat::BFP8).unwrap();
        let (hidden, ff, k) = (2304, 1152, 8);
        // A page's weights and tokens over `gate`, `up` and `down`.
        let b_page = 3 * (hidden / 32 * ff / 32) as u64 * TileFormat::BFP8.slot_bytes();
        let a_page = ((2 * hidden + ff) / 32) as u64 * TileFormat::FP32.slot_bytes();
        for (held, skewed, t) in [64usize, 128]
            .into_iter()
            .flat_map(|h| [false, true].map(|s| (h, s)))
            .flat_map(|(h, s)| [128usize, 256, 1024, 2048].map(|t| (h, s, t)))
        {
            let count = expert_picks(t, k, 2 * held, skewed);
            let pages = (t * k).div_ceil(32) + held;
            let mut pid: Vec<u32> = (0..held)
                .flat_map(|e| vec![e as u32; count[e].div_ceil(32)])
                .collect();
            let used = pid.len();
            assert!(used < pages, "the last page is unused");
            // The most pages on a unit and the most of them read, with the last page dealt in turn
            // as the rest are, and as `page_unit` deals it.
            let read_by = |unit: &dyn Fn(usize) -> usize| {
                let mut n = vec![[0u64; 2]; units];
                for p in 0..pages {
                    n[unit(p)][0] += 1;
                    n[unit(p)][1] += u64::from(p < used || p + 1 == pages);
                }
                n
            };
            let in_turn = read_by(&|p| p % units);
            let dealt = read_by(&|p| super::page_unit(p, pages, units));
            let top = |n: &[[u64; 2]], i: usize| n.iter().map(|u| u[i]).max().unwrap();
            assert!(top(&dealt, 0) <= top(&in_turn, 0), "{held} {skewed} {t}");
            assert!(top(&dealt, 1) <= top(&in_turn, 1), "{held} {skewed} {t}");
            pid.resize(pages, held as u32);
            for skip in [None, Some(held)] {
                let mut per_unit = vec![[0u64; 2]; units];
                for (mode, times) in [(super::Routed::Columns, 2), (super::Routed::Rows, 1)] {
                    let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
                    let (kk, [br, bc]) = match mode {
                        super::Routed::Columns => (hidden, [hidden, (held + 1) * ff]),
                        super::Routed::Rows => (ff, [(held + 1) * ff, hidden]),
                    };
                    let b = DramTensor::alloc_elem(&mut alloc, br, bc, bfp8).unwrap();
                    let a = DramTensor::alloc(&mut alloc, pages * 32, kk).unwrap();
                    let ids = DramTensor::alloc_elem(&mut alloc, pages, 1, Elem::I32).unwrap();
                    let work = super::matmul_grouped(
                        &mut alloc,
                        &a,
                        &b,
                        &ids,
                        ff / 32,
                        mode,
                        route,
                        Fidelity::HiFi2,
                        units,
                        0,
                        crate::matmul::Out::Fp32,
                        skip,
                        None,
                    )
                    .unwrap();
                    let counted = super::grouped_bytes(&work.jobs, units, &pid, 0);
                    for (u, n) in per_unit.iter_mut().zip(counted) {
                        *u = [u[0] + times * n.a, u[1] + times * n.b];
                    }
                }
                let sum = per_unit
                    .iter()
                    .fold([0; 2], |t, u| [t[0] + u[0], t[1] + u[1]]);
                let read = if skip.is_some() { used + 1 } else { pages } as u64;
                assert_eq!(sum, [read * a_page, read * b_page], "once a page read");
                if skip.is_some() {
                    // The built jobs read what the deal says, unit by unit.
                    let model = |n: &[u64; 2]| [n[1] * a_page, n[1] * b_page];
                    assert_eq!(per_unit, dealt.iter().map(model).collect::<Vec<_>>());
                    let mean = (used + 1) as f64 / units as f64;
                    println!(
                        "{held} experts a card, skewed {skewed}, {t} tokens, {used} used of \
                         {pages}: the last page in turn, then as dealt: max / mean {:.2} -> {:.2}, \
                         pages a unit {} -> {}, read {} -> {}",
                        top(&in_turn, 1) as f64 / mean,
                        top(&dealt, 1) as f64 / mean,
                        top(&in_turn, 0),
                        top(&dealt, 0),
                        top(&in_turn, 1),
                        top(&dealt, 1),
                    );
                }
                let of = |u: &[u64; 2]| (u[0] + u[1]) as f64;
                let most = per_unit.iter().map(of).fold(0.0, f64::max);
                let mb = |v: u64| v as f64 / 1e6 / t as f64;
                println!(
                    "{held} experts a card, skewed {skewed}, {t} tokens, skip {}: {used} used of \
                     {pages} pages; MB a token B {:.2} A {:.2}; a unit max / mean {:.2}",
                    skip.is_some(),
                    mb(sum[1]),
                    mb(sum[0]),
                    most / (of(&sum) / units as f64),
                );
            }
            for w in 1..=4 {
                // A run ends at a tile of ids: its pages compare ids in one index slot.
                let runs: Vec<_> = pid.chunks(32).flat_map(|tile| tile.chunks(w)).collect();
                let (mut at, mut loads) = (0, 0);
                let mut per_unit = vec![[0usize; 3]; units];
                for (r, run) in runs.iter().enumerate() {
                    let mut held_id = None;
                    for &id in *run {
                        let unit = &mut per_unit[super::page_unit(r, runs.len(), units)];
                        unit[0] += 1;
                        // A skipped page leaves `B` as it was and never counts as holding its id.
                        if at < used || at + 1 == pages {
                            unit[1] += 1;
                            if held_id != Some(id) {
                                loads += 1;
                                unit[2] += 1;
                            }
                            held_id = Some(id);
                        }
                        at += 1;
                    }
                }
                let most = |i: usize| per_unit.iter().map(|u| u[i]).max().unwrap();
                if w == 1 {
                    assert_eq!(loads, used + 1, "R1's own count");
                }
                println!(
                    "    runs of {w}: B {:.2} MB a token; on a unit at most {} pages, {} read, {} \
                     loads of B",
                    (loads as u64 * b_page) as f64 / 1e6 / t as f64,
                    most(0),
                    most(1),
                    most(2),
                );
            }
        }
    }

    /// [`super::page_unit`] against dealing every page in turn, at any number of used pages (a
    /// prefix) with the last one read: every page on a unit there is, never more pages on a unit
    /// nor more of them read, and the last page beside a used one only where every unit has one.
    #[test]
    fn the_last_page_goes_where_no_used_one_is() {
        for units in [1usize, 2, 7, 8, 64, 120] {
            for pages in 1..=3 * units + 2 {
                let unit = |p| super::page_unit(p, pages, units);
                let last = unit(pages - 1);
                let (mut turn, mut dealt) = (vec![0; units], vec![0; units]);
                for p in 0..pages {
                    turn[p % units] += 1;
                    dealt[unit(p)] += 1;
                }
                assert!(
                    dealt.iter().max() <= turn.iter().max(),
                    "{pages} on {units}"
                );
                let (mut turn, mut dealt) = (vec![0; units], vec![0; units]);
                turn[(pages - 1) % units] += 1;
                dealt[last] += 1;
                for used in 0..pages {
                    assert!(
                        dealt.iter().max() <= turn.iter().max(),
                        "{used} of {pages} on {units}"
                    );
                    let full = dealt
                        .iter()
                        .enumerate()
                        .all(|(u, &n)| n > usize::from(u == last));
                    assert!(dealt[last] == 1 || full, "{used} of {pages} on {units}");
                    if used + 1 < pages {
                        turn[used % units] += 1;
                        dealt[unit(used)] += 1;
                    }
                }
            }
        }
    }

    /// How many of `t` tokens' `k` distinct picks each of `experts` takes, from a fixed draw:
    /// uniform, or weighted `1 / rank` with the ranks spread over the experts.
    fn expert_picks(t: usize, k: usize, experts: usize, skewed: bool) -> Vec<usize> {
        let mut x = 0x9e37_79b9_7f4a_7c15u64 ^ t as u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut count = vec![0usize; experts];
        for _ in 0..t {
            let mut left: Vec<f64> = (0..experts)
                .map(|e| match skewed {
                    false => 1.0,
                    true => 1.0 / ((e * 37 % experts) + 1) as f64,
                })
                .collect();
            for _ in 0..k {
                let mut at = next() * left.iter().sum::<f64>();
                let e = (0..experts)
                    .find(|&e| {
                        at -= left[e];
                        at < 0.0 && left[e] > 0.0
                    })
                    .unwrap_or_else(|| left.iter().position(|&w| w > 0.0).unwrap());
                count[e] += 1;
                left[e] = 0.0;
            }
        }
        count
    }

    /// What reading a by-column weight by column costs a grouped product beside reading it a tile a
    /// request, at Qwen4's shapes on one of two cards (256-row chunk) and for Inkling's `down`: the
    /// same L1 addresses, jobs, bytes and number of programs, of nearly the same words, for fewer
    /// requests. `--nocapture` prints the table.
    #[test]
    fn by_column_pages_take_the_same_l1_and_programs() {
        use crate::matmul::{Fidelity, SrcRoute};
        use std::collections::BTreeSet;
        use tt_isa::dm::record;
        use tt_isa::format::TileFormat;
        let units = 120;
        let slot = TileFormat::BFP8.slot_bytes();
        let route = SrcRoute::edges(TileFormat::FP32, TileFormat::BFP8).unwrap();
        for (name, mode, held, hidden, ff, pages) in [
            ("qwen4 gate", super::Routed::Columns, 128, 2048, 512, 192),
            ("qwen4 down", super::Routed::Rows, 128, 2048, 512, 192),
            ("inkling down", super::Routed::Rows, 64, 2304, 1152, 128),
        ] {
            let pid: Vec<u32> = (0..pages).map(|p: usize| p.min(held) as u32).collect();
            let [was, now] = [super::Layout::Interleaved, super::Layout::ByColumn].map(|layout| {
                let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
                let (k, [br, bc]) = match mode {
                    super::Routed::Columns => (hidden, [hidden, (held + 1) * ff]),
                    super::Routed::Rows => (ff, [(held + 1) * ff, hidden]),
                };
                let elem = Elem::Packed(TileFormat::BFP8);
                let mut b = DramTensor::alloc_elem(&mut alloc, br, bc, elem).unwrap();
                b.placement = alloc.alloc_laid([br / 32, bc / 32], slot, layout).unwrap();
                let a = DramTensor::alloc(&mut alloc, pages * 32, k).unwrap();
                let ids = DramTensor::alloc_elem(&mut alloc, pages, 1, Elem::I32).unwrap();
                let out = crate::matmul::Out::Fp32;
                let (f, skip) = (Fidelity::HiFi4, Some(held));
                let work = super::matmul_grouped(
                    &mut alloc,
                    &a,
                    &b,
                    &ids,
                    ff / 32,
                    mode,
                    route,
                    f,
                    units,
                    0,
                    out,
                    skip,
                    None,
                )
                .unwrap();
                let (mut programs, mut at) = (BTreeSet::new(), BTreeSet::new());
                for step in work.jobs.iter().flatten() {
                    match step {
                        Step::Kernel { roles, loops, .. } => {
                            for (t, (ins, loops)) in roles.iter().zip(loops.iter()).enumerate() {
                                let code = crate::code::Code {
                                    ins: ins.clone(),
                                    loops: loops.clone(),
                                };
                                programs.insert((t, code.stored().unwrap().0));
                            }
                        }
                        Step::List { entries, .. } => {
                            let mut i = 0;
                            while i < entries.len() {
                                let e = entries[i];
                                if e[0] == record::GATHER_INDEXED {
                                    at.insert([e[2], e[3]]);
                                }
                                i += record::len(e[0]).max(1);
                            }
                        }
                        Step::Transfer { .. } => {}
                    }
                }
                let words: usize = programs.iter().map(|(_, w)| w.len()).sum();
                let jobs = work.jobs.iter().filter(|j| !j.is_empty()).count();
                let read = super::grouped_bytes(&work.jobs, units, &pid, 0);
                let sum = |f: fn(&crate::profile_mode::OpBytes) -> u64| read.iter().map(f).sum();
                let counts: [u64; 4] = [
                    sum(|u| u.a),
                    sum(|u| u.b),
                    sum(|u| u.read),
                    sum(|u| u.reads),
                ];
                println!(
                    "{name}, {layout:?}: {jobs} jobs, {} programs of {} bytes, A and B at {at:x?}; \
                     reads A {} B {} ids {} bytes in {} requests",
                    programs.len(),
                    words * 4,
                    counts[0],
                    counts[1],
                    counts[2] - counts[0] - counts[1],
                    counts[3],
                );
                (jobs, programs.len(), words, at, counts)
            });
            assert_eq!((was.0, was.1, &was.3), (now.0, now.1, &now.3), "{name}");
            assert_eq!(was.4[..2], now.4[..2], "{name}: the operands' bytes");
            assert!(
                now.2 * 10 <= was.2 * 11,
                "{name}: {} words, {}",
                was.2,
                now.2
            );
            assert!(2 * now.4[3] < was.4[3], "{name}: fewer requests");
        }
    }

    /// `step350`'s many-page shapes (12 pages on 8 units): each page's later blocks hold its `A`,
    /// some units run two pages one after the other, and no page's first block holds `A` (it
    /// reads its own, so no pages' break is needed): what its bits check is that layout.
    #[test]
    fn step350s_many_pages_hold_a_a_page() {
        use crate::matmul::{Fidelity, SrcRoute};
        use tt_isa::format::TileFormat;
        let bfp8 = Elem::Packed(TileFormat::BFP8);
        for (mode, [block, k, n]) in [
            (super::Routed::Columns, [16, 768, 64]),
            (super::Routed::Rows, [24, 96, 768]),
        ] {
            let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
            let (acols, [wr, wc]) = match mode {
                super::Routed::Columns => (k, [k, 4 * block * 32]),
                super::Routed::Rows => (block * 32, [4 * block * 32, n]),
            };
            let a = DramTensor::alloc(&mut alloc, 12 * 32, acols).unwrap();
            let b = DramTensor::alloc_elem(&mut alloc, wr, wc, bfp8).unwrap();
            let pid = DramTensor::alloc_elem(&mut alloc, 12, 1, Elem::I32).unwrap();
            let route = SrcRoute::edges(a.format(), b.format()).unwrap();
            let work = super::matmul_grouped(
                &mut alloc,
                &a,
                &b,
                &pid,
                block,
                mode,
                route,
                Fidelity::HiFi4,
                8,
                0,
                crate::matmul::Out::Fp32,
                None,
                None,
            )
            .unwrap();
            let held = work.jobs.iter().filter(|j| super::holds_a(j)).count();
            let breaks = work
                .jobs
                .iter()
                .filter(|j| {
                    j.iter().any(
                        |s| matches!(s, Step::List { what, .. } if *what == "grouped pages' break"),
                    )
                })
                .count();
            let per_page = held / 12 + 1;
            println!(
                "{mode:?}: {} jobs, {held} holding A ({per_page} blocks a page), {breaks} breaks",
                work.jobs.len()
            );
            assert!(
                per_page > 1 && held % 12 == 0,
                "{mode:?}: a page's later blocks hold A"
            );
            assert_eq!(
                work.jobs.len(),
                8 * 2 * per_page,
                "{mode:?}: two pages on some units"
            );
            assert_eq!(breaks, 0, "{mode:?}: a page's first block reads its own A");
        }
    }

    /// A packed `A` ([`super::pack_row`]) is read as its `K / 1024` packed tiles on a unit's first
    /// block, and not at all on its later ones; `B` is read as before. Without it, each block
    /// reads `K / 32` thin `A` tiles (once a unit with `resident_a`).
    #[test]
    fn a_packed_a_is_read_in_k_over_1024_tiles() {
        use crate::matmul::{Fidelity, SrcRoute};
        let units = 64;
        for (k, n, limit) in [
            (2048, 6144, None),
            (2048, 16384, None),
            (8192, 2048, Some(64)),
            (8192, 2048, None),
        ] {
            let reads_per_unit = |packed: bool| {
                let mut alloc = DramAlloc::new(&Dram::FULL);
                let a = DramTensor::alloc(&mut alloc, 1, k).unwrap();
                let b = DramTensor::alloc(&mut alloc, k, n).unwrap();
                let p = DramTensor::alloc(&mut alloc, k / 32, 32).unwrap();
                let work = super::matmul_dram_limited(
                    &mut alloc,
                    &a,
                    false,
                    &b,
                    false,
                    SrcRoute::Tf32FromFp32,
                    Fidelity::HiFi4,
                    units,
                    false,
                    false,
                    limit.and_then(std::num::NonZeroUsize::new),
                    super::Reads {
                        thin: true,
                        resident_a: true,
                        unpack_b: false,
                        packed_a: packed.then_some(&p),
                        stacked_a: None,
                        stream_k: false,
                        stream_prefetch: false,
                        prefetch_units: [usize::MAX; 2],
                        block_stream: super::BlockStream::Off,
                        reuse: super::Reuse::Off,
                        out: crate::matmul::Out::Fp32,
                    },
                )
                .unwrap();
                let mut per_unit = vec![crate::profile_mode::OpBytes::default(); units];
                for (j, job) in work.jobs.iter().enumerate() {
                    for step in job {
                        if let Step::List { entries, .. } = step {
                            per_unit[j % units].count(entries);
                        }
                    }
                }
                per_unit
            };
            let (off, on) = (reads_per_unit(false), reads_per_unit(true));
            if k == 8192 && limit.is_none() {
                // Packed, `down` fits two K blocks of 128, not four of 64: its partial written
                // once and read back once, not three times.
                let kc = super::packed_k_block(256, None, SrcRoute::Tf32FromFp32, Fidelity::HiFi4);
                assert_eq!(kc.unwrap(), 128);
            }
            let kt = k as u64 / 32;
            for u in 0..units {
                let (off, on) = (off[u], on[u]);
                assert_eq!(on.b, off.b, "[{k}, {n}] unit {u}: B unchanged");
                // Thin `A`, `K` tiles (once a unit with `K` whole), against the packed tiles; and
                // each K block after the first reads its partial back (`down` unlimited: four
                // thin blocks of 64, two packed of 128).
                let (thin_blocks, packed_blocks) = match (k, limit) {
                    (8192, Some(_)) => (4, 4),
                    (8192, None) => (4, 2),
                    _ => (1, 1),
                };
                let packed_tiles = if k == 8192 { kt / 32 } else { kt.div_ceil(32) };
                assert_eq!(
                    off.reads - on.reads,
                    kt - packed_tiles + (thin_blocks - packed_blocks),
                    "[{k}, {n}] unit {u}"
                );
            }
        }
    }

    /// A BF16 `A` packed ([`super::pack_row`], roadmap W1) is read as its `K / 1024` packed tiles,
    /// a [`TILE_SLOT`] each (`READ_RUN`), where unpacked it reads `K / 32` whole BF16 tiles; `B`
    /// is read as before. `down`'s K blocks are the FP32 row's: the packed ring is FP32 slots
    /// whatever `A`'s format.
    #[test]
    fn a_packed_bf16_a_is_read_in_k_over_1024_tiles() {
        use crate::matmul::{Fidelity, SrcRoute};
        use tt_isa::dm::BF16_TILE_SLOT;
        use tt_isa::format::TileFormat;
        let units = 64;
        let route = SrcRoute::edges(TileFormat::BF16, TileFormat::FP32).unwrap();
        assert_eq!(route.packed_row_bytes(), 32);
        assert_eq!(route.packed_row_slots().a, TILE_SLOT);
        let fp32 = super::packed_k_block(256, None, SrcRoute::Tf32FromFp32, Fidelity::HiFi4);
        let bf16 = super::packed_k_block(256, None, route, Fidelity::HiFi4);
        assert_eq!(bf16.unwrap(), fp32.unwrap());
        for (k, n, limit) in [
            (2048, 6144, None),
            (2048, 16384, None),
            (8192, 2048, Some(64)),
            (8192, 2048, None),
        ] {
            let reads_per_unit = |packed: bool| {
                let mut alloc = DramAlloc::new(&Dram::FULL);
                let a = DramTensor::alloc_elem(&mut alloc, 1, k, Elem::BF16).unwrap();
                let b = DramTensor::alloc(&mut alloc, k, n).unwrap();
                let p = DramTensor::alloc(&mut alloc, k / 32, 32).unwrap();
                let work = super::matmul_dram_limited(
                    &mut alloc,
                    &a,
                    false,
                    &b,
                    false,
                    route,
                    Fidelity::HiFi4,
                    units,
                    false,
                    false,
                    limit.and_then(std::num::NonZeroUsize::new),
                    super::Reads {
                        thin: false,
                        resident_a: true,
                        unpack_b: false,
                        packed_a: packed.then_some(&p),
                        stacked_a: None,
                        stream_k: false,
                        stream_prefetch: false,
                        prefetch_units: [usize::MAX; 2],
                        block_stream: super::BlockStream::Off,
                        reuse: super::Reuse::Off,
                        out: crate::matmul::Out::Fp32,
                    },
                )
                .unwrap();
                let mut per_unit = vec![crate::profile_mode::OpBytes::default(); units];
                for (j, job) in work.jobs.iter().enumerate() {
                    for step in job {
                        if let Step::List { entries, .. } = step {
                            per_unit[j % units].count(entries);
                        }
                    }
                }
                per_unit
            };
            let (off, on) = (reads_per_unit(false), reads_per_unit(true));
            // `K` whole: the packed tiles once a unit, against the whole BF16 tiles.
            if k == 8192 {
                continue;
            }
            let packed_tiles = (k as u64 / 32).div_ceil(32);
            for u in 0..units {
                let (off, on) = (off[u], on[u]);
                assert_eq!(on.b, off.b, "[{k}, {n}] unit {u}: B unchanged");
                assert_eq!(
                    on.a, 0,
                    "[{k}, {n}] unit {u}: the gather leaves A to the packed row"
                );
                if off.b == 0 {
                    continue;
                }
                assert_eq!(off.a % BF16_TILE_SLOT, 0, "[{k}, {n}] unit {u}");
                assert_eq!(
                    on.read,
                    on.b + packed_tiles * TILE_SLOT,
                    "[{k}, {n}] unit {u}"
                );
                assert_eq!(
                    off.reads - on.reads,
                    off.a / BF16_TILE_SLOT - packed_tiles,
                    "[{k}, {n}] unit {u}"
                );
            }
        }
    }

    /// A product of four rows streamed in blocks of one tile row: each unit's first job, and only it,
    /// has its first two chunks' `B` read ahead, each chunk's record split in two (`B`'s ahead, `A`'s in
    /// place) with the first waiting for both; between them the records read what they read whole.
    #[test]
    fn a_units_first_block_reads_two_chunks_of_its_b_ahead() {
        use crate::matmul::{Fidelity, SrcRoute};
        use tt_isa::dm::{op, WAIT_PREFETCH};
        let (units, k, n) = (4, 1024, 512);
        let mut alloc = DramAlloc::new(&Dram::FULL);
        let a = DramTensor::alloc(&mut alloc, 4, k).unwrap();
        let b = DramTensor::alloc(&mut alloc, k, n).unwrap();
        let into = DramTensor::alloc(&mut alloc, 4, n).unwrap();
        let mut jobs = |busy: &[Option<u64>]| {
            super::matmul_dram_prefetching_into(
                &mut alloc,
                &a,
                false,
                &b,
                false,
                SrcRoute::Tf32FromFp32,
                Fidelity::HiFi2,
                units,
                false,
                false,
                None,
                super::Reads {
                    thin: true,
                    resident_a: true,
                    unpack_b: false,
                    packed_a: None,
                    stacked_a: None,
                    stream_k: false,
                    stream_prefetch: false,
                    prefetch_units: [usize::MAX; 2],
                    block_stream: super::BlockStream::Fixed([1, 8, 2]),
                    reuse: super::Reuse::Off,
                    out: crate::matmul::Out::Fp32,
                },
                &[],
                units,
                busy,
                &[],
                None,
                Some(&into),
            )
            .unwrap()
            .0
            .jobs
        };
        let data = tt_isa::l1::DATA;
        let records = |job: &Job| -> Vec<Vec<[u32; 8]>> {
            job.iter()
                .filter_map(|s| match s {
                    Step::List { entries, .. } => Some(entries.clone()),
                    _ => None,
                })
                .collect()
        };
        let plain = jobs(&[]);
        let ahead = jobs(&vec![Some(data.base); units]);
        assert_eq!((plain.len(), ahead.len()), (8, 8), "two blocks a unit");
        for (j, (p, q)) in plain.iter().zip(&ahead).enumerate() {
            let (p, q) = (records(p), records(q));
            if j >= units {
                assert_eq!(p[0], q[0], "job {j} is not a unit's first");
                assert_eq!(p.len(), q.len());
                continue;
            }
            assert_eq!(q.len(), p.len() + 1, "one list more");
            let early = &q[0];
            assert_eq!(early.len(), 10, "two records");
            for c in 0..2 {
                // The chunks' gathers are every other list, a chunk's scatter between them.
                let (whole, kept) = (&p[2 * c], &q[1 + 2 * c]);
                let g = whole.iter().position(|e| e[0] == record::GATHER).unwrap();
                let (mut b_only, mut a_only) = (whole[g], whole[g]);
                b_only[1] |= record::GATHER_A_RESIDENT | record::GATHER_PREFETCH;
                a_only[1] |= record::GATHER_B_RESIDENT;
                assert_eq!(early[5 * c], b_only, "job {j}, chunk {c}");
                assert_eq!(kept[g], a_only, "job {j}, chunk {c}");
                assert_eq!(early[5 * c + 1..5 * c + 5], whole[g + 1..g + 5]);
                let waits = kept.last().unwrap()[..2] == [op::WAIT, WAIT_PREFETCH];
                assert_eq!(waits, c == 0, "job {j}, chunk {c}");
            }
            assert_eq!(p[4..], q[5..], "the later chunks");
            // Both halves end at the arena's end.
            let half = u64::from(early[5][3] - early[0][3]);
            assert_eq!(u64::from(early[5][3]) + half, data.end);
        }
        // An op before that planned into the ring, into its lower half alone, or one not known: neither
        // chunk is read ahead, the records what they were.
        let lower = u64::from(records(&plain[0])[0][0][3]);
        let mut some = vec![Some(data.end); units];
        some[1] = Some(lower + 64);
        some[2] = Some(lower);
        some[3] = None;
        for (j, (p, q)) in plain.iter().zip(&jobs(&some)).enumerate() {
            let (p, q) = (records(p), records(q));
            if j == 2 {
                assert_eq!(q.len(), p.len() + 1, "job {j}");
            } else {
                assert_eq!(p, q, "job {j}");
            }
        }
    }

    /// A streamed one-row product: a job a column, each its `K` in an even number of chunks
    /// (at least [`super::MIN_STREAM_CHUNKS`]) in alternating halves, every chunk's gather reading
    /// only `B` (its `K` range: each `B` tile once) but a unit's first, which reads the packed
    /// `A`; and only each column's last chunk writes.
    #[test]
    fn a_units_first_job_reads_its_b_ahead_where_the_ops_before_plan_below_it() {
        use crate::matmul::{Fidelity, SrcRoute};
        use tt_isa::dm::{op, TILE_SLOT, WAIT_PREFETCH};
        let units = 8;
        let (k, n) = (2048, 1024);
        let mut alloc = DramAlloc::new(&Dram::FULL);
        let a = DramTensor::alloc(&mut alloc, 1, k).unwrap();
        let b = DramTensor::alloc(&mut alloc, k, n).unwrap();
        let bt = DramTensor::alloc(&mut alloc, n, k).unwrap();
        let p = DramTensor::alloc(&mut alloc, k / 32, 32).unwrap();
        let mut jobs = |busy: &[Option<u64>], b_transposed: bool| {
            super::matmul_dram_prefetching(
                &mut alloc,
                &a,
                false,
                if b_transposed { &bt } else { &b },
                b_transposed,
                SrcRoute::Tf32FromFp32,
                Fidelity::HiFi4,
                units,
                false,
                false,
                None,
                super::Reads {
                    thin: true,
                    resident_a: true,
                    unpack_b: false,
                    packed_a: Some(&p),
                    stacked_a: None,
                    stream_k: false,
                    stream_prefetch: false,
                    prefetch_units: [usize::MAX; 2],
                    block_stream: super::BlockStream::Off,
                    reuse: super::Reuse::Off,
                    out: crate::matmul::Out::Fp32,
                },
                &[],
                units,
                busy,
                &[],
                None,
            )
            .unwrap()
            .0
            .jobs
        };
        let ahead =
            |job: &Job| matches!(&job[0], Step::List { what, .. } if *what == super::BUSY_PREFETCH);
        let data = tt_isa::l1::DATA;
        // Every unit free below the arena's top: each unit's first job, and only it, reads ahead.
        let all = jobs(&vec![Some(data.base); units], false);
        assert!(all.len() > units, "more than a job a unit");
        for (j, job) in all.iter().enumerate() {
            assert_eq!(ahead(job), j < units, "job {j}");
            if j >= units {
                continue;
            }
            let (
                Step::List { entries: early, .. },
                Step::List {
                    entries: gather, ..
                },
            ) = (&job[0], &job[1])
            else {
                unreachable!("two lists first")
            };
            assert_eq!(early.len(), 5, "the GATHER and its operands");
            assert_eq!(early[0][0], record::GATHER);
            assert_ne!(early[0][1] & record::GATHER_PREFETCH, 0, "flagged");
            assert_eq!(gather.last().unwrap()[..2], [op::WAIT, WAIT_PREFETCH]);
            assert!(gather.iter().all(|e| e[0] != record::GATHER));
            // `B`'s ring ends at the arena's end.
            let [kt, cols] = [k as u64 / 32, early[0][7] as u64];
            assert_eq!(early[0][3] as u64 + kt * cols * TILE_SLOT, data.end);
        }
        // Where an op before planned up into `B`'s ring, or is not known, or `B` is read
        // transposed by the mover: no unit reads ahead.
        let mut some = vec![Some(data.end); units];
        some[3] = Some(data.base);
        some[5] = None;
        let mixed = jobs(&some, false);
        for (j, job) in mixed.iter().enumerate() {
            assert_eq!(ahead(job), j == 3, "job {j}");
        }
        assert!(jobs(&vec![Some(data.base); units], true)
            .iter()
            .all(|j| !ahead(j)));
        assert!(jobs(&[], false).iter().all(|j| !ahead(j)));
    }

    #[test]
    fn a_streamed_column_reads_its_k_in_chunks() {
        use crate::matmul::{Fidelity, SrcRoute};
        let units = 64;
        // `down`'s `K` (blocked anyway), and shorter ones under a block limit.
        for (k, n, limit) in [
            (8192, 2048, None),
            (2048, 6144, Some(16)),
            (1056, 200, Some(9)),
        ] {
            let mut alloc = DramAlloc::new(&Dram::FULL);
            let a = DramTensor::alloc(&mut alloc, 1, k).unwrap();
            let b = DramTensor::alloc(&mut alloc, k, n).unwrap();
            let p = DramTensor::alloc(&mut alloc, k / 32, 32).unwrap();
            let work = super::matmul_dram_limited(
                &mut alloc,
                &a,
                false,
                &b,
                false,
                SrcRoute::Tf32FromFp32,
                Fidelity::HiFi4,
                units,
                false,
                false,
                limit.and_then(std::num::NonZeroUsize::new),
                super::Reads {
                    thin: true,
                    resident_a: true,
                    unpack_b: false,
                    packed_a: Some(&p),
                    stacked_a: None,
                    stream_k: true,
                    stream_prefetch: false,
                    prefetch_units: [usize::MAX; 2],
                    block_stream: super::BlockStream::Off,
                    reuse: super::Reuse::Off,
                    out: crate::matmul::Out::Fp32,
                },
            )
            .unwrap();
            let (kt, nt) = (k / 32, n.div_ceil(32));
            assert_eq!(work.jobs.len(), nt, "[{k}, {n}]: a job a column");
            let mut first_on_unit = vec![true; units];
            let mut b_tiles = 0;
            for (j, job) in work.jobs.iter().enumerate() {
                let chunks = job.len() / 3;
                assert!(
                    chunks >= super::MIN_STREAM_CHUNKS && chunks % 2 == 0,
                    "{chunks} chunks"
                );
                for (c, step) in job.chunks(3).enumerate() {
                    let [Step::List {
                        entries: gather, ..
                    }, Step::Kernel { half, .. }, Step::List {
                        entries: scatter, ..
                    }] = step
                    else {
                        panic!("a chunk is a gather, a kernel and a scatter");
                    };
                    assert_eq!(
                        *half,
                        Some((c % 2) as u8),
                        "[{k}, {n}] column {j} chunk {c}"
                    );
                    assert_eq!(scatter.is_empty(), c + 1 < chunks, "only the last writes");
                    let reads_a = gather[0][0] == record::READ_RUN;
                    assert_eq!(reads_a, std::mem::take(&mut first_on_unit[j % units]));
                    let mut counted = crate::profile_mode::OpBytes::default();
                    counted.count(gather);
                    assert_eq!(counted.a, 0);
                    b_tiles += counted.b / tt_isa::dm::TILE_SLOT;
                }
            }
            assert_eq!(b_tiles, (kt * nt) as u64, "[{k}, {n}]: every B tile once");
        }
    }

    #[test]
    fn a_streamed_product_s_idle_units_read_their_columns_first_two_chunks_ahead() {
        use crate::matmul::{Fidelity, SrcRoute};
        let (units, spread) = (64, 120);
        let prefetch: Vec<usize> = (units..spread).collect();
        let tiles = |entries: &[[u32; 8]]| {
            let mut counted = crate::profile_mode::OpBytes::default();
            counted.count(entries);
            counted.b / tt_isa::dm::TILE_SLOT
        };
        // `down` (1.7B), and a short `K` under a block limit with fewer columns than idle units;
        // a streamed product takes at most its own count (40) of the 56.
        for (k, n, limit) in [(8192, 2048, None), (1056, 200, Some(9))] {
            for on in [true, false] {
                let mut alloc = DramAlloc::new(&Dram::FULL);
                let a = DramTensor::alloc(&mut alloc, 1, k).unwrap();
                let b = DramTensor::alloc(&mut alloc, k, n).unwrap();
                let p = DramTensor::alloc(&mut alloc, k / 32, 32).unwrap();
                let (work, dealt) = super::matmul_dram_prefetching(
                    &mut alloc,
                    &a,
                    false,
                    &b,
                    false,
                    SrcRoute::Tf32FromFp32,
                    Fidelity::HiFi4,
                    units,
                    false,
                    false,
                    limit.and_then(std::num::NonZeroUsize::new),
                    super::Reads {
                        thin: true,
                        resident_a: true,
                        unpack_b: false,
                        packed_a: Some(&p),
                        stacked_a: None,
                        stream_k: true,
                        stream_prefetch: on,
                        prefetch_units: [usize::MAX, 40],
                        block_stream: super::BlockStream::Off,
                        reuse: super::Reuse::Off,
                        out: crate::matmul::Out::Fp32,
                    },
                    &prefetch,
                    spread,
                    &[],
                    &[],
                    None,
                )
                .unwrap();
                let (kt, nt) = ((k / 32) as u64, n.div_ceil(32));
                let mut columns = 0;
                let mut ahead = Vec::new();
                for (slot, job) in work.jobs.iter().enumerate().filter(|(_, j)| !j.is_empty()) {
                    let (pre, rest) = match job.first() {
                        Some(Step::List {
                            what: super::PREFETCH,
                            entries,
                        }) => (Some(tiles(entries)), &job[1..]),
                        _ => (None, &job[..]),
                    };
                    let mut read = pre.unwrap_or(0);
                    let mut first_two = 0;
                    for (c, step) in rest.chunks(3).enumerate() {
                        let [Step::List {
                            entries: gather, ..
                        }, Step::Kernel { half, .. }, Step::List { .. }] = step
                        else {
                            panic!("a chunk is a gather, a kernel and a scatter");
                        };
                        assert_eq!(*half, Some((c % 2) as u8), "slot {slot} chunk {c}");
                        if c < 2 {
                            first_two += tiles(gather);
                        }
                        read += tiles(gather);
                    }
                    assert_eq!(read, kt, "[{k}, {n}] slot {slot}: its column's B once");
                    if let Some(pre) = pre {
                        assert_eq!(first_two, 0, "[{k}, {n}] slot {slot}: chunks 0-1 ahead");
                        assert!(
                            pre < kt,
                            "[{k}, {n}] slot {slot}: only the ring's two halves"
                        );
                        ahead.push(slot);
                    }
                    columns += 1;
                }
                assert_eq!(columns, nt, "[{k}, {n}]: a job a column");
                if on {
                    assert_eq!(dealt, Some(spread));
                    let want: Vec<usize> = prefetch.iter().copied().take(nt.min(40)).collect();
                    assert_eq!(ahead, want, "[{k}, {n}]: the idle units' columns");
                } else {
                    assert_eq!(dealt, None);
                    assert!(ahead.is_empty());
                }
            }
        }
    }

    #[test]
    fn decode_products_jobs_rounds_and_bytes() {
        use crate::matmul::{Fidelity, SrcRoute};
        use tt_isa::dm::TILE_SLOT;
        let units = 120;
        // name, [k, n], B transposed (the tied head reads the table transposed)
        let shapes = [
            ("q/k/v/o", [2048, 2048], false),
            ("gate/up", [2048, 8192], false),
            ("down", [8192, 2048], false),
            ("head", [2048, 49152], true),
            // `Llama::fused`'s products (1.7B): `q|k|v` and `gate|up` as one each.
            ("qkv", [2048, 6144], false),
            ("gate|up", [2048, 16384], false),
        ];
        let mut rows = Vec::new();
        for (name, [k, n], bt) in shapes {
            let mut alloc = DramAlloc::new(&Dram::FULL);
            let a = DramTensor::alloc(&mut alloc, 1, k).unwrap();
            let b = match bt {
                true => DramTensor::alloc(&mut alloc, n, k),
                false => DramTensor::alloc(&mut alloc, k, n),
            }
            .unwrap();
            let work = super::matmul_dram(
                &mut alloc,
                &a,
                false,
                &b,
                bt,
                SrcRoute::Tf32FromFp32,
                Fidelity::HiFi4,
                units,
                false,
                true,
            )
            .unwrap();
            let (mut a_bytes, mut b_bytes, mut gathers) = (0u64, 0u64, 0usize);
            let (mut a_whole, mut gather_reads) = (0u64, 0u64);
            // The profile mode's count of the same lists, records expanded.
            let mut counted = crate::profile_mode::OpBytes::default();
            let mut per_unit = vec![0usize; units];
            for (j, job) in work.jobs.iter().enumerate() {
                per_unit[j % units] += 1;
                for step in job {
                    let Step::List { entries, .. } = step else {
                        continue;
                    };
                    counted.count(entries);
                    for e in entries.iter().filter(|e| e[0] == record::GATHER) {
                        let kt = u64::from(record::gather_kt(e[1]));
                        let [rows, cols] = [u64::from(e[5]), u64::from(e[7])];
                        // A thin last tile row reads through row `r` of face 1.
                        let r = u64::from(e[1] >> record::GATHER_ROWS_SHIFT & 0x1f);
                        let last = if r == 0 { TILE_SLOT } else { 1024 + 64 * r };
                        a_bytes += ((rows - 1) * TILE_SLOT + last) * kt;
                        a_whole += rows * TILE_SLOT * kt;
                        b_bytes += kt * cols * TILE_SLOT;
                        gather_reads += (rows + cols) * kt;
                        gathers += 1;
                    }
                }
            }
            // The counter agrees with the headers, operand by operand; the control is `A` read as
            // whole tiles, which a thin product's count must not match.
            assert_eq!((counted.a, counted.b), (a_bytes, b_bytes), "{name}");
            assert_ne!(
                counted.a, a_whole,
                "{name}: thin reads counted as whole tiles"
            );
            assert!(counted.reads >= gather_reads, "{name}");
            assert!(counted.read >= a_bytes + b_bytes, "{name}");
            let plan = crate::matmul::plan_in(
                [1, k, n],
                SrcRoute::Tf32FromFp32,
                Fidelity::HiFi4,
                crate::matmul::Staging::Slots,
            )
            .unwrap()
            .tiles;
            let busy = per_unit.iter().filter(|&&n| n > 0).count();
            let rounds = *per_unit.iter().max().unwrap();
            let two = per_unit.iter().filter(|&&n| n > 1).count();
            rows.push(format!(
                "{name:8} plan {plan:?} jobs {:4} gathers {gathers:4} busy {busy:3} rounds {rounds} \
                 (units with >1 job: {two:3}) A {:6.1} MB  B {:6.1} MB  A share {:4.1}%  \
                 reads {:6} written {:5.2} MB",
                work.jobs.len(),
                a_bytes as f64 / 1e6,
                b_bytes as f64 / 1e6,
                100.0 * a_bytes as f64 / (a_bytes + b_bytes) as f64,
                counted.reads,
                counted.write as f64 / 1e6,
            ));
            // `B`'s whole tiles are read once: blocks never share a column.
            assert_eq!(b_bytes, (k as u64 / 32) * (n as u64 / 32) * TILE_SLOT);
        }
        println!("{}", rows.join("\n"));
    }
}

#[cfg(test)]
mod reference {
    //! The list builders as they were before op records (9.7a), kept as the
    //! specification `tt_isa::dm::record::expand` is held to: every record
    //! must expand to exactly the entries these built, with an `op::WAIT`
    //! wherever one of their lists ended inside a job.
    use super::*;
    use tt_isa::dm;

    #[allow(clippy::too_many_arguments)]
    pub fn matmul_dram(
        alloc: &mut DramAlloc,
        a: &DramTensor,
        a_transposed: bool,
        b: &DramTensor,
        b_transposed: bool,
        route: SrcRoute,
        fidelity: Fidelity,
        units: usize,
    ) -> Result<Work> {
        let (m, ka) = if a_transposed {
            (a.cols, a.rows)
        } else {
            (a.rows, a.cols)
        };
        let (kb, n) = if b_transposed {
            (b.cols, b.rows)
        } else {
            (b.rows, b.cols)
        };
        if ka != kb {
            return Err(TensorError::Shape(format!(
                "[{m}, {ka}] @ [{kb}, {n}]: inner dimensions differ"
            )));
        }
        let k = ka;
        let (in_fmt, out_fmt) = route.formats();
        let shape = matmul::plan_in([m, k, n], route, fidelity, Staging::Slots)
            .ok_or_else(|| TensorError::Shape(format!("[{m}, {k}] @ [{k}, {n}] fits no chunk")))?;
        let [mc, kc, nc] = shape.tiles;
        let [mt, kt, nt] = [m.div_ceil(32), k.div_ceil(32), n.div_ceil(32)];
        if kc < kt {
            return Err(TensorError::Shape(format!(
                "[{m}, {k}] @ [{k}, {n}] would split K; not on this path"
            )));
        }
        let [mc, nc] = blocks([mt, nt], [mc, nc], units);
        // Tile (i, j) of op(X), as a list entry into L1 slot `to`.
        let fetch = |x: &DramTensor, transposed: bool, i: usize, j: usize, to: u64| -> [u32; 8] {
            let (slot, op) = if transposed {
                (x.tile(j, i), dm::op::READ_TRANSPOSED)
            } else {
                (x.tile(i, j), dm::op::READ)
            };
            let ch = slot.channel();
            [
                op,
                ch.index() as u32,
                (i + j) as u32 % tt_isa::dram::PORTS as u32,
                slot.offset() as u32,
                to as u32,
                TILE_SLOT as u32,
                0,
                0,
            ]
        };
        let c = DramTensor::alloc(alloc, m, n)?;
        let mut jobs = Vec::new();
        for i0 in (0..mt).step_by(mc) {
            let rows = mc.min(mt - i0);
            for j0 in (0..nt).step_by(nc) {
                let cols = nc.min(nt - j0);
                let tiles = [rows, kt, cols];
                let matmul::Layout {
                    a_at: _,
                    b_at,
                    outputs,
                    sems,
                    init,
                } = match matmul::plan_layout_in(tiles, in_fmt, Staging::Slots) {
                    Ok(l) => l,
                    Err(e) => {
                        alloc.free(&c.placement);
                        return Err(e.into());
                    }
                };
                let mut list = Vec::new();
                for i in 0..rows {
                    for kk in 0..kt {
                        let to = matmul::MATMUL_STAGE + (i * kt + kk) as u64 * TILE_SLOT;
                        list.push(fetch(a, a_transposed, i0 + i, kk, to));
                    }
                }
                for kk in 0..kt {
                    for j in 0..cols {
                        let to = b_at + (kk * cols + j) as u64 * TILE_SLOT;
                        list.push(fetch(b, b_transposed, kk, j0 + j, to));
                    }
                }
                // A job of the last tile row alone computes only its rows.
                let live = matmul::LiveRows::for_job(m, i0, rows);
                let roles =
                    matmul::programs((tiles, Staging::Slots), route, fidelity, sems, live, || {
                        let (words, _) = matmul::matmul_kernel(
                            &outputs, sems, in_fmt, out_fmt, fidelity, false, false, live,
                        );
                        words
                    });

                // Only the datums go back: the packer writes nothing else, and the
                // unpacker skips the header whatever it holds (`step18_dram_matmul`).
                let mut back = Vec::with_capacity(rows * cols);
                for i in 0..rows {
                    for j in 0..cols {
                        let out = outputs[i * cols + j].out;
                        let slot = c.tile(i0 + i, j0 + j);
                        let data = slot
                            .channel()
                            .range(slot.offset() + TILE_DATA, 4096)
                            .expect("inside the slot");
                        back.push([
                            dm::op::WRITE,
                            data.channel().index() as u32,
                            (i + j) as u32 % tt_isa::dram::PORTS as u32,
                            data.offset() as u32,
                            out as u32,
                            4096,
                            0,
                            0,
                        ]);
                    }
                }
                jobs.push(vec![
                    Step::List {
                        what: "matmul gather",
                        entries: list,
                    },
                    Step::Kernel {
                        roles,
                        init,
                        mop: Box::new([None; 3]),
                        loops: Default::default(),
                        half: None,
                    },
                    Step::List {
                        what: "matmul scatter",
                        entries: back,
                    },
                ]);
            }
        }
        let desc = crate::graph::OpDesc::new("matmul", [a, b], [&c]);
        Ok(Work { out: c, jobs, desc })
    }
}

#[cfg(test)]
mod overlap_tests {
    use super::{pipeline_share, pipelined_runs, Overlap};

    /// `len` one-tile items on `units`, in runs of at most 64 tiles.
    fn runs(len: usize, units: usize, overlap: Overlap) -> bool {
        pipelined_runs(len, 1, units, 64, overlap).is_some()
    }

    #[test]
    fn a_serialized_op_never_overlaps() {
        for units in [1, 8, 32] {
            assert!(!runs(1 << 20, units, Overlap::Off), "{units} units");
        }
    }

    /// Where card 0 measured fresh ops: on one tile overlap gained from 49
    /// tiles; on eight it lost to 1152 tiles a unit and gained from 1568
    /// (`PIPELINE_SHARE_PER_UNIT`); on 32 it lost at every size measured.
    #[test]
    fn a_fresh_op_asks_more_of_each_unit_the_more_units_there_are() {
        assert_eq!(pipeline_share(Overlap::Fresh, 1), 48);
        assert!(runs(48, 1, Overlap::Fresh) && !runs(47, 1, Overlap::Fresh));
        let eight = pipeline_share(Overlap::Fresh, 8);
        assert!((1152..=1568).contains(&eight), "{eight}");
        // 2048 x 2048 is 4096 tiles: 512 a unit, which lost.
        assert!(!runs(4096, 8, Overlap::Fresh));
        assert!(runs(8 * eight, 8, Overlap::Fresh) && !runs(8 * eight - 1, 8, Overlap::Fresh));
        // 4096 x 4096 is 16384 tiles: 2048 a unit, which gained.
        assert!(runs(16384, 8, Overlap::Fresh));
        // 6144 x 6144 is 36864 tiles: 1152 a unit on 32, which lost 1.38.
        assert!(!runs(36864, 32, Overlap::Fresh));
    }

    /// A replay pays no host time for its runs: a capture overlaps from 32
    /// tiles a unit, whatever the units (8 tiles a unit lost 1.6% on 32).
    #[test]
    fn a_captured_op_asks_the_same_of_every_unit() {
        for units in [1, 2, 8, 32] {
            let share = pipeline_share(Overlap::Captured, units);
            assert_eq!(share, 32);
            assert!(runs(share * units, units, Overlap::Captured), "{units}");
            assert!(
                !runs(share * units - 1, units, Overlap::Captured),
                "{units}"
            );
        }
        // 512 x 512 on 8 units, 32 on 32 units.
        assert!(runs(256, 8, Overlap::Captured) && !runs(256, 32, Overlap::Captured));
        assert!(runs(1024, 32, Overlap::Captured));
        // A capture never asks less than a fresh op's one-unit share.
        assert!(pipeline_share(Overlap::Fresh, 1) > pipeline_share(Overlap::Captured, 1));
    }
}

#[cfg(test)]
mod block_stream_tests {
    use super::*;

    fn reads(mode: BlockStream) -> Reads<'static> {
        Reads {
            thin: true,
            resident_a: true,
            unpack_b: true,
            packed_a: None,
            stacked_a: None,
            stream_k: false,
            stream_prefetch: false,
            prefetch_units: [usize::MAX; 2],
            block_stream: mode,
            reuse: Reuse::Off,
            out: crate::matmul::Out::Fp32,
        }
    }

    fn work(mkn: [usize; 3], units: usize, mode: BlockStream) -> Work {
        let [m, k, n] = mkn;
        let mut alloc = DramAlloc::new(&Dram::FULL);
        let a = DramTensor::alloc(&mut alloc, m, k).unwrap();
        let b = DramTensor::alloc(&mut alloc, k, n).unwrap();
        matmul_dram_limited(
            &mut alloc,
            &a,
            false,
            &b,
            false,
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            units,
            false,
            true,
            None,
            reads(mode),
        )
        .unwrap()
    }

    #[test]
    fn a_blocked_job_reads_its_strips_once_and_writes_its_block_once() {
        // 8 x 16 x 13 tiles, ragged along `N` against 3 x 5 blocks.
        let [mt, kt, nt] = [8, 16, 13];
        let [mb, kq, nb] = [3, 4, 5];
        let work = work(
            [mt * 32, kt * 32, nt * 32],
            7,
            BlockStream::Fixed([mb, kq, nb]),
        );
        let (row_blocks, col_blocks) = (mt.div_ceil(mb), nt.div_ceil(nb));
        assert_eq!(work.jobs.len(), row_blocks * col_blocks);
        let mut read_tiles = 0;
        let mut written = 0;
        for job in &work.jobs {
            let halves: Vec<u8> = job
                .iter()
                .filter_map(|s| match s {
                    Step::Kernel { half, .. } => *half,
                    _ => None,
                })
                .collect();
            assert_eq!(halves.len(), kt / kq, "a kernel a chunk");
            assert_eq!(
                halves.len() % 2,
                0,
                "chunks even, so units alternate halves"
            );
            assert!(halves.iter().enumerate().all(|(c, &h)| h as usize == c % 2));
            let (mut k_read, mut scatters, mut block) = (0, 0, None);
            for (index, step) in job.iter().enumerate() {
                let Step::List { entries, .. } = step else {
                    continue;
                };
                for e in entries {
                    match e[0] {
                        record::GATHER => {
                            let count = record::gather_kt(e[1]) as usize;
                            let [rows, cols] = [e[5] as usize, e[7] as usize];
                            assert!(block.is_none_or(|b| b == [rows, cols]));
                            block = Some([rows, cols]);
                            read_tiles += (rows + cols) * count;
                            k_read += count;
                        }
                        record::SCATTER => {
                            assert_eq!(index, job.len() - 1, "only the last chunk writes");
                            written += (e[4] * e[6]) as usize;
                            scatters += 1;
                        }
                        _ => {}
                    }
                }
            }
            assert_eq!(k_read, kt, "the job reads its strips over `K` once");
            assert_eq!(scatters, 1);
        }
        assert_eq!(written, mt * nt);
        assert_eq!(read_tiles, (col_blocks * mt + row_blocks * nt) * kt);
    }

    /// Off, a `K` of one tile, and one tile row unless a block is asked for (`Auto`'s model was
    /// fitted to several rows) take the other paths; one tile row in a `Fixed` block streams
    /// (review D1).
    #[test]
    fn off_and_a_single_row_take_the_other_paths() {
        let blocked = |work: &Work| {
            work.jobs.iter().flatten().any(|s| {
                matches!(
                    s,
                    Step::List { what, .. } if what.starts_with("blocked")
                )
            })
        };
        for (mkn, mode) in [
            ([256, 512, 512], BlockStream::Off),
            ([1, 512, 512], BlockStream::Auto),
            ([32, 512, 512], BlockStream::Auto),
            ([256, 32, 512], BlockStream::Fixed([4, 4, 4])),
        ] {
            assert!(!blocked(&work(mkn, 8, mode)), "{mkn:?} {mode:?}");
        }
        for m in [1, 17, 32] {
            let mkn = [m, 512, 512];
            assert!(
                blocked(&work(mkn, 8, BlockStream::Fixed([1, 4, 2]))),
                "{mkn:?}: one tile row in an asked-for block streams"
            );
        }
    }

    /// A looped block's programs are one output's block a role, whatever the block
    /// (`docs/guide/matmul.md`); unrolled, the unpack role grows ~130 words an
    /// output.
    #[test]
    fn looped_block_programs_do_not_grow_with_the_block() {
        let stored = |tiles: [usize; 3], c: usize| -> [usize; 3] {
            let layout = matmul::block_stream_layout(tiles, matmul::Slots::FP32).unwrap();
            let (code, loops) = matmul::block_stream_kernel_looped(
                &layout,
                c,
                tiles,
                SrcRoute::Tf32FromFp32,
                Fidelity::HiFi4,
                false,
                matmul::LiveRows::All,
                crate::matmul::Out::Fp32,
            )
            .expect("the loops fit");
            std::array::from_fn(|t| {
                crate::code::Code {
                    ins: code[t].clone(),
                    loops: loops[t].clone(),
                }
                .stored()
                .unwrap()
                .0
                .len()
            })
        };
        for c in 0..2 {
            let small = stored([2, 2, 2], c);
            let large = stored([8, 2, 8], c);
            assert_eq!(small, large, "chunk {c}: the same words, more repeats");
            assert!(small.iter().all(|&w| w < 400), "chunk {c}: {small:?} words");
        }
    }

    /// The model's choices for SmolLM2-1.7B's prefill products on 120 units, against its model of
    /// the other paths. Printed for the plan's record; the bound is the model's, not a measurement.
    #[test]
    fn the_17b_prefill_products_plan_blocks_that_read_less() {
        let units = 120;
        let cases = [
            ("gate|up", [2048, 16384]),
            ("down", [8192, 2048]),
            ("qkv", [2048, 3072]),
            ("o", [2048, 2048]),
        ];
        for m in [64, 512, 2048] {
            for (name, [k, n]) in cases {
                let tiles = [m / 32, k / 32, n / 32];
                let (shape, _) = matmul::plan_floor(
                    [m, k, n],
                    SrcRoute::Tf32FromFp32,
                    Fidelity::HiFi4,
                    Staging::Slots,
                );
                let [mc, kc, nc] = shape.unwrap().tiles;
                let kc = if kc < tiles[1] {
                    k_block_size(kc, SrcRoute::Tf32FromFp32, Fidelity::HiFi4).unwrap()
                } else {
                    kc
                };
                let [mc, nc] = blocks([tiles[0], tiles[2]], [mc, nc], units);
                let other = blocked_paths_model(tiles, [mc, kc, nc], units);
                let choice = block_stream_choice(
                    BlockStream::Auto,
                    tiles,
                    units,
                    other,
                    SrcRoute::Tf32FromFp32,
                    Fidelity::HiFi4,
                );
                println!(
                    "m {m} {name}: other [{mc}, {kc}, {nc}] {other:.0} us; blocked {choice:?}"
                );
                if m >= 512 {
                    let s = choice.expect("a long prefill's products block");
                    assert!(s.us < other);
                }
            }
        }
    }
}

/// The bound's host side (`roadmap.md`, "F4b's leftovers"): what each batched attention product
/// of a prefill chunk runs as, and whether its units could share `A` at all.
#[cfg(test)]
mod batched_questions {
    use super::*;

    /// `cargo test -p tt-kernels batched_attention_questions -- --ignored --nocapture`
    #[test]
    #[ignore = "a table for the bound, not a claim"]
    fn batched_attention_questions() {
        let route = SrcRoute::Tf32FromFp32;
        let fidelity = Fidelity::HiFi4;
        // (what, items, [m, k, n])
        let mut cases: Vec<(&str, usize, [usize; 3])> = Vec::new();
        for prefix in [512, 1024, 4096, 8192] {
            // SmolLM2-1.7B: 32 heads of 64, chunks of 512 attending to `prefix`.
            cases.push(("1.7B qk", 32, [512, 64, prefix]));
            cases.push(("1.7B pv", 32, [512, prefix, 64]));
            // Qwen3.5-4B's attention layers, grouped-query folded: 4 key/value heads of 256, 4
            // query heads a group, chunks of 16 (the bench's) and 512.
            for chunk in [16, 512] {
                cases.push(("Qwen3.5 qk", 4, [4 * chunk, 256, prefix]));
                cases.push(("Qwen3.5 pv", 4, [4 * chunk, prefix, 256]));
            }
        }
        println!(
            "| product | items | [m, k, n] | units | per item | path | block [mb, kq, nb] | A read x | \
             shared at per item | per item, floor | shared at floor |"
        );
        for units in [120usize, 64] {
            for &(what, batch, [m, k, n]) in &cases {
                let [mt, kt, nt] = [m.div_ceil(32), k.div_ceil(32), n.div_ceil(32)];
                let per_item = units.div_ceil(batch).max(1);
                let floor = (units / batch).max(1);
                let staging = if pipelining_pays([m, k, n], route, fidelity, per_item) {
                    Staging::SlotsHalf
                } else {
                    Staging::Slots
                };
                let Some(shape) = matmul::plan_in([m, k, n], route, fidelity, staging) else {
                    println!(
                        "| {what} | {batch} | {:?} | {units} | fits no chunk |",
                        [m, k, n]
                    );
                    continue;
                };
                let [mc, kc, nc] = shape.tiles;
                let kc = if kc < kt {
                    k_block_size(kc, route, fidelity).unwrap_or(kc)
                } else {
                    kc
                };
                let [bmc, bnc] = blocks([mt, nt], [mc, nc], per_item);
                let other = blocked_paths_model([mt, kt, nt], [bmc, kc, bnc], per_item);
                let plan = block_stream_plan(
                    BlockStream::Auto,
                    [mt, kt, nt],
                    per_item,
                    other,
                    route,
                    fidelity,
                );
                let share = |u: usize, [mb, nb]: [usize; 2]| {
                    crate::tile_op::distribute::shared(
                        mt.div_ceil(mb),
                        nt.div_ceil(nb),
                        u,
                        crate::tile_op::reuse::AUTO_HOLDERS,
                        None,
                    )
                    .is_some()
                };
                let (path, block, reads, at_item, at_floor) = match plan {
                    Some((s, _)) => {
                        let [mb, kq, nb] = s.tiles;
                        (
                            "block stream",
                            format!("[{mb}, {kq}, {nb}]"),
                            nt.div_ceil(nb),
                            share(per_item, [mb, nb]),
                            share(floor, [mb, nb]),
                        )
                    }
                    None => (
                        "blocks",
                        format!("[{bmc}, {kc}, {bnc}]"),
                        nt.div_ceil(bnc),
                        false,
                        false,
                    ),
                };
                println!(
                    "| {what} | {batch} | {:?} | {units} | {per_item} | {path} | {block} | {reads} \
                     | {at_item} | {floor} | {at_floor} |",
                    [m, k, n]
                );
            }
        }
    }
}

/// The contiguous-weight probe's rewrite (`docs/guide/matmul.md`).
#[cfg(test)]
mod contiguous_b {
    /// [`super::contiguous_b_reads`]: a weight stream's span moved to plain reads covers its slots
    /// exactly, front to back, in one channel, each read congruent mod 64, the last shorter; and
    /// what would leave the listed L1, break the congruence or misname an entry is refused.
    #[test]
    fn a_contiguous_weight_stream_tiles_its_slots_exactly() {
        use super::contiguous_b_reads;
        use tt_isa::dm::op;
        let (b_at, slot) = (0x2_0000u32, 2112u64);
        for (kt, cols, entry) in [
            (64u64, 2u64, 16_384u32),
            (64, 1, 2112),
            (13, 3, 65_536),
            (1, 1, 64),
        ] {
            let bytes = kt * cols * slot;
            let (ch, off) = (5u32, 0x40_0000u64);
            let reads = contiguous_b_reads(b_at, bytes, (ch, off), entry).unwrap();
            let what = format!("{kt} x {cols} slots in {entry}-byte reads");
            assert_eq!(reads.len() as u64, bytes.div_ceil(entry as u64), "{what}");
            let mut at = 0u64;
            for (i, r) in reads.iter().enumerate() {
                assert_eq!(
                    [r[0], r[1], r[2]],
                    [op::READ, ch, (i % 3) as u32],
                    "{what}: read {i}"
                );
                assert_eq!(r[3] as u64, off + at, "{what}: read {i}'s GDDR offset");
                assert_eq!(r[4] as u64, b_at as u64 + at, "{what}: read {i}'s slot");
                assert_eq!(
                    r[3] as u64 % 64,
                    r[4] as u64 % 64,
                    "{what}: read {i} congruent"
                );
                assert!(r[5] > 0 && r[5] <= entry, "{what}: read {i}'s length");
                assert_eq!([r[6], r[7]], [0, 0]);
                at += r[5] as u64;
            }
            assert_eq!(at, bytes, "{what}: the span covered exactly");
        }
        let ok = |b_at, bytes, off, entry| contiguous_b_reads(b_at, bytes, (0, off), entry).is_ok();
        assert!(ok(b_at, 4224, 0, 2112), "the control");
        assert!(!ok(b_at, 4224, 32, 2112), "GDDR and L1 differ mod 64");
        assert!(
            !ok(b_at, 4224, 0, 100),
            "an entry not of whole 64-byte units"
        );
        assert!(!ok(b_at, 4224, 0, 0), "an empty entry");
        let listed = tt_isa::l1::LISTED;
        assert!(
            !ok(listed.base as u32 - 64, 4224, 0, 2112),
            "below the listed L1"
        );
        assert!(
            !ok((listed.end - 4160) as u32, 4224, 0, 2112),
            "past the listed L1"
        );
    }

    /// [`super::contiguous_b_bytes`] moves a weight stream (`B` only) and nothing else: a read
    /// ahead and a plain gather stay, and a stream that would also read `A` is refused.
    #[test]
    fn only_a_weight_stream_is_moved_to_contiguous_reads() {
        use super::contiguous_b_bytes;
        use tt_isa::dm::record;
        let bf16 = record::gather_b_format(tt_isa::tile::L1Format::Bf16).unwrap();
        let header = |flags: u32| {
            [
                record::GATHER,
                flags | 64 << 8,
                0x3_0000,
                0x2_0000,
                0,
                1,
                4,
                3,
            ]
        };
        let stream = record::GATHER_STREAM | record::GATHER_A_RESIDENT;
        assert_eq!(
            contiguous_b_bytes(&header(stream | bf16)).unwrap(),
            Some((64 * 3 * 2112, 0x2_0000)),
            "BF16: 64 terms of 3 columns"
        );
        assert_eq!(
            contiguous_b_bytes(&header(stream)).unwrap(),
            Some((64 * 3 * super::TILE_SLOT, 0x2_0000)),
            "FP32"
        );
        let ahead = record::GATHER_PREFETCH | record::GATHER_A_RESIDENT | bf16;
        assert_eq!(
            contiguous_b_bytes(&header(ahead)).unwrap(),
            None,
            "a read ahead"
        );
        assert_eq!(
            contiguous_b_bytes(&header(bf16)).unwrap(),
            None,
            "a plain gather"
        );
        assert!(
            contiguous_b_bytes(&header(record::GATHER_STREAM | bf16)).is_err(),
            "a stream that reads `A` too"
        );
        assert!(
            contiguous_b_bytes(&header(stream | 2)).is_err(),
            "a transposed `B`"
        );
    }
}

#[cfg(test)]
mod by_column_tests {
    use super::*;
    use tt_isa::dram::Dram;

    /// The by-column placement (`docs/guide/storage-formats.md`): a grid laid by column puts
    /// tile `(r, c)` on channel `c % n` at slot `(c / n) * rows + r` of the region there (the
    /// layout's definition, the oracle here), every tile in a slot of its own inside the regions,
    /// which are each `cols.div_ceil(n) * rows` slots: the bytes of the interleaved grid but for
    /// at most one column a channel. A row view names the same slots; its reference carries the
    /// layout; a grid laid by column is refused a reference under another width.
    /// A weight is laid by column only where that takes no more slots a channel than
    /// interleaved, or a part in 256 more: the 1.7B's and Qwen3.5-4B's weights (columns a multiple of 8), not the 135M's
    /// 18 columns, nor any column count on a 7-channel chip that leaves a channel's region short.
    #[test]
    fn a_weight_is_laid_by_column_only_where_it_takes_hardly_more_gddr() {
        let (by, flat) = (Layout::ByColumn, Layout::Interleaved);
        for (grid, n, want) in [
            ([64, 192], 8, by),     // the 1.7B's `qkv`
            ([256, 64], 8, by),     // its `down`
            ([80, 288], 8, by),     // Qwen3.5-4B's
            ([18, 18], 8, flat),    // the 135M's `q`: 3 columns a channel, 2 on six of them
            ([18, 48], 8, by),      // its `gate`
            ([64, 64], 7, flat),    // 10 columns a channel against 586 slots
            ([64, 70], 7, by),      // whole columns on every channel
            ([1, 5], 8, by),        // one row: as many slots as interleaved
            ([144, 2], 8, by),      // Inkling's message gates' `D`: a channel a column
            ([72, 4], 8, by),       // its router
            ([96, 5], 8, by),       // fewer columns than channels
            ([96, 9], 8, flat),     // more: 2 columns a channel on one, 1 on seven
            ([208, 3157], 8, by),   // half a head of 202,048 columns: 395 a channel for 394.6
            ([208, 1020], 8, flat), // 128 for 127.5: over a part in 256
            ([64, 6], 7, by),       // a 7-channel chip's narrow weight
            ([0, 8], 8, flat),      // nothing to hold (`alloc_laid` refuses it by column)
            ([0, 2], 8, flat),      // nothing to hold, narrow
            ([4, 8], 0, flat),      // no channels
            ([usize::MAX, 9], 8, flat),
        ] {
            assert_eq!(Layout::for_weight(by, grid, n), want, "{grid:?} over {n}");
            assert_eq!(
                Layout::for_weight(flat, grid, n),
                flat,
                "{grid:?} over {n}, not asked"
            );
            if want == by && n > 0 {
                // Each channel's region: whole columns, `cols.div_ceil(n)` of them, or a narrow
                // weight's one on each of `cols` channels: a part in 256 more slots than
                // interleaved's at most.
                let [rows, cols] = grid;
                let (k, per) = match cols < n {
                    true => (cols, rows),
                    false => (n, cols.div_ceil(n) * rows),
                };
                let flat = (rows * cols).div_ceil(n) * n;
                assert!(k * per <= flat + flat / 256, "{grid:?} over {n}");
            }
        }
    }

    #[test]
    fn a_grid_laid_by_column_holds_each_tile_once_where_the_layout_puts_it() {
        for mask in [0xFFu8, 0b1011_0110] {
            let dram = Dram::from_usable_mask(mask);
            let mut a = DramAlloc::new(&dram);
            let n = a.channel_count();
            for (rows, cols, slot) in [
                (64usize, 64usize, 2112u64),
                (7, 13, TILE_SLOT),
                (3, 1, 1088),
            ] {
                let what = format!("mask {mask:#x}, [{rows}, {cols}] tiles, slot {slot}");
                let p = a.alloc_laid([rows, cols], slot, Layout::ByColumn).unwrap();
                let flat = a
                    .alloc_laid([rows, cols], slot, Layout::Interleaved)
                    .unwrap();
                assert_eq!(p.layout(), Layout::ByColumn);
                assert_eq!(p.tiles(), rows * cols, "{what}");
                assert_eq!(p.slots, (cols.div_ceil(n) * rows) as u64, "{what}");
                assert!(
                    p.slots - flat.slots <= rows as u64,
                    "{what}: at most a column a channel more than interleaved"
                );
                let mut seen = std::collections::HashSet::new();
                let n = p.channels.len();
                for r in 0..rows {
                    for c in 0..cols {
                        let s = p.slot(r * cols + c);
                        let k = c % n;
                        let want = p.base[k] + ((c / n) * rows + r) as u64 * slot;
                        assert_eq!(s.channel(), p.channels[k], "{what}: ({r}, {c}) channel");
                        assert_eq!(s.offset(), want, "{what}: ({r}, {c}) offset");
                        assert!(want + slot <= p.base[k] + p.slots * slot, "{what}: inside");
                        assert!(seen.insert((k, want)), "{what}: ({r}, {c}) shares a slot");
                    }
                }
                let x = p.tensor_ref(cols);
                assert_eq!(x.col_tiles, rows as u32, "{what}");
                assert_eq!(x.n as usize, p.channels.len(), "{what}");
                assert_eq!(TensorRef::decode(x.encode()), Ok(x), "{what}");
                // A view of rows from the second on: the same slots, its reference offset.
                if rows > 1 {
                    let v = p.borrowed_tiles(cols, (rows - 1) * cols);
                    for t in 0..(rows - 1) * cols {
                        assert_eq!(v.slot(t), p.slot(t + cols), "{what}: view tile {t}");
                    }
                    assert_eq!(v.tensor_ref(cols).first, cols as u32);
                }
                let wrong = std::panic::catch_unwind(|| p.tensor_ref(cols + 1));
                assert!(wrong.is_err(), "{what}: another width misnames it");
                a.free(&p);
                a.free(&flat);
            }
        }
    }

    /// Slots a placement holds over all its channels.
    fn held(p: &Placement) -> u64 {
        p.slots * p.channels.len() as u64
    }

    /// A grid of fewer columns than channels, by column: a channel a column, `rows` slots on each,
    /// its bytes once (`rows * cols` slots, as interleaved rounds to); each tile in its column's
    /// channel at its row's slot; its reference names those channels alone and decodes back.
    #[test]
    fn a_narrow_grid_by_column_takes_a_channel_a_column_and_its_bytes_once() {
        for mask in [0xFFu8, 0b1011_0110] {
            let dram = Dram::from_usable_mask(mask);
            let mut a = DramAlloc::new(&dram);
            let n = a.channel_count();
            for (rows, cols, slot) in [
                (144usize, 2usize, 1088u64),
                (72, 4, 2112),
                (5, 1, TILE_SLOT),
            ] {
                let cols = cols.min(n - 1);
                let what = format!("mask {mask:#x}, [{rows}, {cols}] tiles, slot {slot}");
                let p = a.alloc_laid([rows, cols], slot, Layout::ByColumn).unwrap();
                assert_eq!(p.layout(), Layout::ByColumn, "{what}");
                assert_eq!(p.channels.len(), cols, "{what}: a channel a column");
                assert_eq!(p.slots, rows as u64, "{what}");
                assert_eq!(held(&p), (rows * cols) as u64, "{what}: its bytes once");
                let distinct: std::collections::HashSet<_> = p.channels.iter().collect();
                assert_eq!(distinct.len(), cols, "{what}: no channel twice");
                for r in 0..rows {
                    for c in 0..cols {
                        let s = p.slot(r * cols + c);
                        assert_eq!(s.channel(), p.channels[c], "{what}: ({r}, {c})");
                        assert_eq!(
                            s.offset(),
                            p.base[c] + r as u64 * slot,
                            "{what}: ({r}, {c})"
                        );
                    }
                }
                let x = p.tensor_ref(cols);
                assert_eq!(x.n as usize, cols, "{what}");
                assert_eq!(x.col_tiles, rows as u32, "{what}");
                assert_eq!(TensorRef::decode(x.encode()), Ok(x), "{what}");
                for (i, ch) in p.channels.iter().enumerate() {
                    assert_eq!(x.channels[i], ch.index(), "{what}: channel {i}");
                    assert_eq!(x.base[i] as u64, p.base[i], "{what}: base {i}");
                }
                a.free(&p);
            }
        }
    }

    /// The negative control: the same narrow grid on every channel (the layout before narrow
    /// weights were laid by column) holds `n / cols` times its bytes, so the "bytes once" check
    /// above refuses it.
    #[test]
    fn a_narrow_grid_on_every_channel_would_hold_its_bytes_many_times() {
        let mut a = DramAlloc::new(&Dram::from_usable_mask(0xFF));
        let n = a.channel_count();
        let [rows, cols] = [144usize, 2usize];
        let wide = a.alloc_slots(cols.div_ceil(n) * n * rows, 1088).unwrap();
        assert_eq!(held(&wide), (n * rows) as u64);
        assert_ne!(
            held(&wide),
            (rows * cols) as u64,
            "4x the slots of its tiles"
        );
        a.free(&wide);
    }

    /// Successive narrow grids start where the last ended, so they spread over every channel;
    /// freeing one gives each of its regions back to its own channel; a grid that does not fit
    /// gives back what it took.
    #[test]
    fn narrow_grids_rotate_over_the_channels_and_come_back_whole() {
        let mut a = DramAlloc::new(&Dram::from_usable_mask(0xFF));
        let n = a.channel_count();
        let before: Vec<u64> = a.free.iter().map(|f| f.values().sum()).collect();
        let mut taken = Vec::new();
        let mut used = vec![0usize; n];
        for cols in [2usize, 2, 3, 4, 1, 5] {
            let p = a.alloc_laid([10, cols], 1088, Layout::ByColumn).unwrap();
            for ch in &p.channels {
                let i = a.channels.iter().position(|k| k == ch).unwrap();
                used[i] += 1;
            }
            taken.push(p);
        }
        // 17 columns over 8 channels in turn: every channel two or three.
        assert!(used.iter().all(|&u| (2..=3).contains(&u)), "{used:?}");
        assert_eq!(taken[0].channels[0], a.channels[0]);
        assert_eq!(
            taken[1].channels[0], a.channels[2],
            "the next starts after the last"
        );
        for p in &taken {
            a.free(p);
        }
        let after: Vec<u64> = a.free.iter().map(|f| f.values().sum()).collect();
        assert_eq!(after, before, "every region back on its own channel");
        // Fill one channel: a narrow grid that would take it is refused and keeps nothing.
        let at = a.narrow_next;
        let last = (at + 1) % n;
        let room = a.free[last].values().sum::<u64>();
        let filler = a.alloc_on(last, room).unwrap();
        let before: Vec<u64> = a.free.iter().map(|f| f.values().sum()).collect();
        let refused = a.alloc_laid([10, 2], 1088, Layout::ByColumn);
        assert!(
            matches!(refused, Err(TensorError::OutOfMemory { .. })),
            "{refused:?}"
        );
        let after: Vec<u64> = a.free.iter().map(|f| f.values().sum()).collect();
        assert_eq!(after, before, "the refused grid gave back its first column");
        assert_eq!(a.narrow_next, at, "a refused grid moves no start");
        a.free(&filler);
    }

    /// A trace stream refused its one contiguous block names the channel's free total and its
    /// largest block, so a refusal says whether the channel is full or only cut up (Inkling's
    /// 1,024-row chunk, 2026-12-19: "no 153699520 contiguous bytes left on channel 0" said neither).
    #[test]
    fn a_refused_stream_block_names_what_the_channel_has_free() {
        let mut a = DramAlloc::new(&Dram::FULL);
        let total = a.free[0].values().sum::<u64>();
        let first = a.alloc_on(0, 4 * TILE_SLOT).unwrap();
        let _middle = a.alloc_on(0, 4 * TILE_SLOT).unwrap();
        a.free(&first);
        // Free: the first 4 slots, then everything after the middle block. Ask for more than the
        // larger run but less than both together: cut up, not full.
        let largest = total - 8 * TILE_SLOT;
        let free = total - 4 * TILE_SLOT;
        let ask = largest + TILE_SLOT;
        let e = a.alloc_on(0, ask).unwrap_err().to_string();
        assert!(
            e.contains(&format!("{free} free, largest block {largest}")),
            "{e}"
        );
        // Its free map: the 4 slots before the middle block are under 1 MiB, the tail after it a
        // run of its own; and every channel's free bytes and largest run.
        let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
        let tail = format!("{:.1}+{:.1}", mib(8 * TILE_SLOT), mib(largest));
        assert!(e.contains(&format!("[{tail}], and 1 smaller")), "{e}");
        let channels = (0..a.free.len())
            .filter(|i| e.contains(&format!("{i}: ")))
            .count();
        assert_eq!(channels, a.free.len(), "every channel named: {e}");
        assert_eq!(
            a.free[0].values().sum::<u64>(),
            free,
            "a refusal takes nothing"
        );
    }
}

#[cfg(test)]
mod block_source_tests {
    use super::*;

    /// A choice kept without times is the planner's first pick, not a measurement's: what a session
    /// keeps when measuring is off. **Control:** with times it is measured, and one that came from
    /// the choices' file says so.
    #[test]
    fn a_choice_nothing_timed_is_the_planners() {
        let question = |nt: usize| {
            product_question(
                [256, 8192, nt * 32],
                [false, false],
                SrcRoute::Tf32FromFp32,
                Fidelity::HiFi4,
                8,
                true,
            )
            .unwrap()
            .expect("several rows and K tiles")
        };
        let choice = Some(BlockChoice {
            block: [1, 4, 1],
            reuse: Reuse::Off,
        });
        // Questions no other test asks: the measurements are the process's.
        let (untimed, timed, filed) = (question(1237), question(1239), question(1241));
        assert_eq!(block_source(&untimed), BlockSource::Unmeasured);
        note_measured(untimed, choice, None);
        assert_eq!(measured_choice(&untimed), Some(choice));
        assert_eq!(block_source(&untimed), BlockSource::Unmeasured);
        note_measured(timed, choice, Some([2.0, 1.0]));
        assert_eq!(block_source(&timed), BlockSource::Measured);
        note_measured(filed, choice, Some([2.0, 1.0]));
        from_file().insert(format!("{filed:?}"));
        assert_eq!(block_source(&filed), BlockSource::File);
    }

    /// A measurement that failed leaves the planner's pick, and it is not called measured.
    /// **Control:** one that succeeded is.
    #[test]
    fn a_failed_measurement_measured_nothing() {
        let question = |nt: usize| {
            product_question(
                [256, 8192, nt * 32],
                [false, false],
                SrcRoute::Tf32FromFp32,
                Fidelity::HiFi4,
                8,
                true,
            )
            .unwrap()
            .expect("several rows and K tiles")
        };
        let pick = |kq| BlockChoice {
            block: [1, kq, 1],
            reuse: Reuse::Off,
        };
        let (failed, timed) = (question(1243), question(1245));
        note_measurement(failed, pick(4), Err("a tile was reset"));
        assert_eq!(measured_choice(&failed), Some(Some(pick(4))));
        assert_eq!(block_source(&failed), BlockSource::Unmeasured);
        note_measurement::<String>(timed, pick(4), Ok((pick(8), [2.0, 1.0])));
        assert_eq!(measured_choice(&timed), Some(Some(pick(8))));
        assert_eq!(block_source(&timed), BlockSource::Measured);
    }
}

#[cfg(test)]
mod one_asker_a_question {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    /// A second thread that asks what a first is measuring waits for it; another question does not.
    #[test]
    fn a_second_asker_waits_for_the_first() {
        let question = |m| {
            Question::Thin(ThinQuestion {
                m,
                tiles: [1, 7, 9],
                transposed: [false; 2],
                route: SrcRoute::Tf32FromFp32,
                fidelity: Fidelity::HiFi4,
                units: 3,
            })
        };
        let first = ask(question(2));
        let (said, heard) = mpsc::channel();
        std::thread::scope(|s| {
            for m in [2, 3] {
                let said = said.clone();
                s.spawn(move || {
                    let _asking = ask(question(m));
                    said.send(m).unwrap();
                });
            }
            assert_eq!(heard.recv().unwrap(), 3);
            assert!(heard.recv_timeout(Duration::from_millis(100)).is_err());
            drop(first);
            assert_eq!(heard.recv().unwrap(), 2);
        });
    }
}

#[cfg(test)]
mod measured_choices_on_disk {
    use super::*;

    #[test]
    fn every_choice_and_time_reads_back_as_written() {
        let reuses = [
            Reuse::Off,
            Reuse::Auto,
            Reuse::Pull {
                holders: 4,
                b_holders: None,
            },
            Reuse::Pull {
                holders: 2,
                b_holders: Some(8),
            },
            Reuse::Multicast { a: true, b: false },
            Reuse::Multicast { a: false, b: true },
            Reuse::Multicast { a: true, b: true },
            Reuse::Multicast { a: false, b: false },
        ];
        for reuse in reuses {
            assert_eq!(decode_reuse(&encode_reuse(reuse)), Some(reuse));
            let c = Some(BlockChoice {
                block: [2, 8, 4],
                reuse,
            });
            assert_eq!(decode_choice(&encode_choice(c)), Some(c));
        }
        assert_eq!(decode_choice(&encode_choice(None)), Some(None));
        for t in [None, Some([12.5, 9.75]), Some([f64::NAN, 1e-3])] {
            let back = decode_times(&encode_times(t)).unwrap();
            assert_eq!(
                back.map(|[a, b]| [a.to_bits(), b.to_bits()]),
                t.map(|[a, b]| [a.to_bits(), b.to_bits()])
            );
        }
        for c in [
            None,
            Some(ThinChoice::Pull(3)),
            Some(ThinChoice::Block([1, 4, 2])),
            Some(ThinChoice::PulledBlock([1, 52, 7], 16)),
        ] {
            assert_eq!(decode_thin(&encode_thin(c)), Some(c));
        }
    }

    #[test]
    fn a_damaged_entry_does_not_parse() {
        for bad in [
            "",
            "1,2;off",
            "1,2,3",
            "1,2,3;",
            "1,2,3;pull:",
            "1,2,3;mcast:c",
            "x,2,3;off",
        ] {
            assert_eq!(decode_choice(bad), None, "{bad:?}");
        }
        for bad in ["", "1", "a,b"] {
            assert_eq!(decode_times(bad), None, "{bad:?}");
        }
        for bad in ["", "pull:", "block:1,2", "other"] {
            assert_eq!(decode_thin(bad), None, "{bad:?}");
        }
    }
}
