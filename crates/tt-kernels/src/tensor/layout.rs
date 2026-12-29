//! Where a tensor's tiles lie in GDDR: how they are dealt to channels ([`Layout`]) and the slots
//! they take ([`Slots`]).

use tt_isa::dm::record::TensorRef;
use tt_isa::dram::{DramChannel, DramRange};

use super::matmul_dram::probes::{PROBE_COLUMN_SHIFT, PROBE_UNNAMED_SLOT};
use crate::codec::{Reader, Writer};
use crate::lease::Placement;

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
/// each of `channels[i]`. It owns nothing: a [`Placement`] does.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Slots {
    pub(super) channels: Vec<DramChannel>,
    pub(super) base: Vec<u64>,
    pub(super) slots: u64,
    pub(super) slot_bytes: u64,
    pub(super) tiles: usize,
    /// A view's first tile within the allocation it borrows from.
    pub(super) first: usize,
    /// Laid by column ([`Layout::ByColumn`]): the grid's `[rows, columns]` in tiles; `None`
    /// interleaved.
    pub(super) by_column: Option<[usize; 2]>,
    /// Is it the whole allocation, as it was made? A view ([`DramTensor::rows_view`]) is not,
    /// though it holds the allocation as the tensor it is of does.
    pub(super) owned: bool,
    /// When its slots were allocated, in the allocator's order (a view's are its parent's):
    /// what a [`FreeSnapshot`] tells apart from its own moment.
    pub(super) serial: u64,
}

impl Slots {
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

    /// Its bytes in a snapshot (`Session::take_snapshot`); [`Slots::read_from`] reads them back.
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

    /// What [`Slots::write_to`] wrote, its channels among `of`, the chip's.
    pub(crate) fn read_from(r: &mut Reader, of: &[DramChannel]) -> Option<Slots> {
        Some(Slots {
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
    /// The whole allocation these are slots of.
    pub(crate) fn whole(&self) -> Slots {
        if self.owned {
            return self.clone();
        }
        Slots {
            first: 0,
            tiles: self.slots as usize * self.channels.len(),
            by_column: None,
            owned: true,
            ..self.clone()
        }
    }

    /// Is this the allocation as it was made, or a view of it?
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
    pub(crate) fn same_allocation(&self, other: &Slots) -> bool {
        self.channels == other.channels && self.base == other.base
    }

    /// Are `self` and `other` one allocation by when it was made, not where: where a capture
    /// reuses its own tensors' GDDR (`DramAlloc::start_pool`), a later tensor can take an earlier
    /// one's slots, base for base.
    pub(crate) fn same_serial(&self, other: &Slots) -> bool {
        self.serial == other.serial
    }

    /// The allocation's serial, shared by its views ([`crate::graph::TensorId`]).
    pub(crate) fn serial(&self) -> u64 {
        self.serial
    }

    /// A placement known only by its serial, for the graph's unit tests.
    #[cfg(test)]
    pub(crate) fn with_serial(serial: u64) -> Slots {
        Slots {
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

impl Placement {
    /// All of it, as a view.
    pub(crate) fn view(&self) -> Placement {
        self.borrowed_tiles(0, self.tiles)
    }

    /// `tiles` of its tiles from `first` on, as a view.
    pub(crate) fn borrowed_tiles(&self, first: usize, tiles: usize) -> Placement {
        self.named(Slots {
            first: self.first + first,
            tiles,
            owned: false,
            ..(**self).clone()
        })
    }
}
