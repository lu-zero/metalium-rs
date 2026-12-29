//! What `silicon_probe_read_cost` runs on a card's units: the shipped records' lists, the bare loop's
//! tables, and the bytes each must leave in L1. Shared with the simulator gate (`step386`), which runs
//! the same lists on one unit first (`docs/learnings/performance-log.md`, "What one read costs the mover").

use tt_device::tlb::WindowKind;
use tt_device::Window;
use tt_isa::dm::op;
use tt_isa::dm::record::{self, TensorRef};
use tt_isa::dram::Dram;
use tt_isa::noc::niu::DramRequest;
use tt_isa::noc::read_loop as rl;
use tt_isa::noc::{Noc0, NocCoord};
use tt_isa::tile::L1Format;

use crate::bench::pattern;
use crate::harness::Dev;
use crate::read_loop::{poisoned, request};

pub type Entry = [u32; 8];

/// Where reads land: 256 KiB clear of the mover's regions, as `silicon_bench_memory`'s.
pub const L1: u32 = 0x2_0000;
/// The index words, past the widest strip below.
pub const IDX: u32 = L1 + 0x3_D000;
/// Each channel's data: its own pattern, so a read from the wrong channel is caught.
const BASE: u64 = 64 << 20;
const SPAN: usize = 16 << 20;
pub const FACE_ROW: u32 = 64;
pub const BFP8: u32 = tt_isa::format::TileFormat::BFP8.slot_bytes() as u32;
const DATA: u32 = tt_isa::dm::TILE_DATA as u32;
const SLOT: u32 = tt_isa::dm::TILE_SLOT as u32;

/// The data every list reads, in each channel of a chip.
pub struct Placed {
    pub w: Window,
    pub dram: Dram,
    /// By channel, in the grid's order.
    data: Vec<Vec<u8>>,
    channels: Vec<u8>,
}

impl Placed {
    pub fn write(d: &mut Dev<'_>) -> Placed {
        let w = d.alloc_window(WindowKind::TwoMib).unwrap();
        let w4 = d.alloc_window(WindowKind::FourGib).unwrap();
        let dram = d.dram_grid(&w).unwrap();
        let (mut data, mut channels) = (Vec::new(), Vec::new());
        for ch in dram.channels() {
            let bytes = pattern(SPAN, 7 + 2 * ch.index() as u32);
            d.dram_write(&w4, ch.range(BASE, SPAN as u64).unwrap(), &bytes)
                .unwrap();
            data.push(bytes);
            channels.push(ch.index());
        }
        assert_eq!(data.len(), 8, "the placements assume all eight channels");
        Placed {
            w,
            dram,
            data,
            channels,
        }
    }

    /// `len` bytes at `offset` past [`BASE`] of the `c`th channel.
    fn bytes(&self, c: usize, offset: usize, len: u32) -> &[u8] {
        &self.data[c][offset..offset + len as usize]
    }

    /// Every channel, `ct` tiles wide, from tile `first`. It names no slot: a record reads FP32's, and
    /// a gather whatever its format flags say (a reference can name only FP32's or BF16's).
    fn tensor(&self, ct: u32, first: u32) -> TensorRef {
        let mut t = TensorRef {
            n: 8,
            base: [BASE as u32; 8],
            ct,
            first,
            ..TensorRef::default()
        };
        t.channels.copy_from_slice(&self.channels);
        t
    }
}

/// A step of a fixed sequence (`tt_tests::bench::pattern`'s), for addresses.
fn next(s: &mut u32) -> u32 {
    *s ^= *s << 13;
    *s ^= *s >> 17;
    *s ^= *s << 5;
    *s
}

/// One unit's records, what they read, and the bytes the last one leaves in L1.
pub struct Work {
    pub list: Vec<Entry>,
    pub reads: u32,
    /// Index words to write first: address, value.
    pub index: Vec<(u32, u32)>,
    /// Address in L1, bytes.
    pub landed: Vec<(u32, Vec<u8>)>,
}

/// A selection's shape: rows a record, tile columns, records, the table's rows and tile columns.
const ROWS: u32 = 32;
const COLS: u32 = 24;
const RECORDS: u32 = 16;
const TABLE_ROWS: u32 = 4096;
const TABLE_CT: u32 = 96;
const _: () = assert!(TABLE_ROWS / 32 * TABLE_CT / 8 * SLOT <= SPAN as u32);
const _: () = assert!(L1 + COLS * SLOT <= IDX);

pub fn select(card: &Placed, unit: usize) -> Work {
    let table = card.tensor(TABLE_CT, 0).encode();
    let j0 = unit as u32 % (TABLE_CT / COLS) * COLS;
    let mut seed = 0x5EED | (unit as u32) << 16;
    let mut out = Work {
        list: Vec::new(),
        reads: RECORDS * ROWS * COLS * 2,
        index: Vec::new(),
        landed: Vec::new(),
    };
    let face_row = |r: u32, h: u32| DATA + ((r / 16 * 2 + h) * 16 + r % 16) * FACE_ROW;
    for q in 0..RECORDS {
        // Row `q` of one index slot.
        let at = IDX + q * FACE_ROW;
        out.list
            .push([record::SELECT_ROWS, at, ROWS, TABLE_ROWS, j0, COLS, L1, 0]);
        out.list.extend(table);
        for r in 0..ROWS {
            let v = next(&mut seed) % TABLE_ROWS;
            out.index.push((at + DATA + (r / 16 * 256 + r % 16) * 4, v));
            if q + 1 < RECORDS {
                continue;
            }
            for j in 0..COLS {
                let t = v / 32 * TABLE_CT + j0 + j;
                for h in 0..2 {
                    let from = t / 8 * SLOT + face_row(v % 32, h);
                    let bytes = card.bytes(t as usize % 8, from as usize, FACE_ROW).to_vec();
                    out.landed.push((L1 + j * SLOT + face_row(r, h), bytes));
                }
            }
        }
    }
    out
}

/// An indexed gather's shape: a page's `K` by columns of one expert, records, distinct row blocks.
const KT: u32 = 36;
const FF: u32 = 6;
const PAGES: u32 = 80;
const BLOCKS: u32 = 4;
const EXPERTS: u32 = 128;
const _: () = assert!(BLOCKS * KT * EXPERTS * FF / 8 * BFP8 <= SPAN as u32);
const _: () = assert!(L1 + KT * FF * BFP8 <= IDX);

pub fn indexed(card: &Placed, unit: usize) -> Work {
    let ct = EXPERTS * FF;
    let a = card.tensor(KT, 0).encode();
    let flags =
        KT << 8 | record::GATHER_A_RESIDENT | record::gather_b_format(L1Format::Bfp8).unwrap();
    let mut list = Vec::new();
    for p in 0..PAGES {
        let b = card.tensor(ct, p % BLOCKS * KT * ct).encode();
        list.extend([
            [record::GATHER_INDEXED, flags, L1, L1, 0, 1, 0, FF],
            a[0],
            a[1],
            b[0],
            b[1],
            [IDX, 0, FF, EXPERTS, record::GATHER_INDEXED_COLUMNS, 0, 0, 0],
        ]);
    }
    let first = (PAGES - 1) % BLOCKS * KT * ct;
    let landed = (0..KT * FF)
        .map(|i| {
            let t = first + i / FF * ct + unit as u32 * FF + i % FF;
            let from = (t / 8 * BFP8) as usize;
            (
                L1 + i * BFP8,
                card.bytes(t as usize % 8, from, BFP8).to_vec(),
            )
        })
        .collect();
    Work {
        list,
        reads: PAGES * KT * FF,
        index: vec![(IDX + DATA, unit as u32)],
        landed,
    }
}

/// Whether the tile `at` holds what its last record read.
pub fn holds(d: &mut Dev<'_>, card: &Placed, at: NocCoord<Noc0>, work: &Work) -> bool {
    let mut l1 = vec![0u8; (IDX - L1) as usize];
    d.l1_read(&card.w, at, L1 as u64, &mut l1).unwrap();
    work.landed.iter().all(|(to, bytes)| {
        let at = (to - L1) as usize;
        l1[at..at + bytes.len()] == bytes[..]
    })
}

/// An elementwise operand's shapes for [`band`]: what it reads, `k` tiles a read, its slot, its tiles a unit.
pub const BANDS: [(&str, u32, u32, u32); 9] = [
    ("F32, a tile a read", 1, SLOT, 48),
    ("F32, 2 tiles a read", 2, SLOT, 48),
    ("F32, 3 tiles a read", 3, SLOT, 48),
    ("BF16, a tile a read", 1, BF16_SLOT, 56),
    ("BF16, 4 tiles a read", 4, BF16_SLOT, 56),
    ("BF16, 7 tiles a read", 7, BF16_SLOT, 56),
    ("BFP8, a tile a read", 1, BFP8, 56),
    ("BFP8, 4 tiles a read", 4, BFP8, 56),
    ("BFP8, 8 tiles a read", 8, BFP8, 56),
];
const BF16_SLOT: u32 = tt_isa::dm::BF16_TILE_SLOT as u32;
const _: () = assert!(48 * SLOT <= IDX - L1 && 56 * BF16_SLOT <= IDX - L1);
const _: () = assert!(120 * 48 / 8 * SLOT <= SPAN as u32 && 7 * BF16_SLOT <= 16 << 10);
const _: () = assert!(56 * BFP8 <= IDX - L1 && 8 * BFP8 <= 16 << 10);

/// One unit's share of an elementwise operand, read as plain `READ` entries of `k` slots each, a band of
/// `k` tiles lying together in one channel and the bands taking the channels in turn (the audit's
/// channel-banded layout; `k` = 1 is today's tile-interleaved one), repeated as often as a list holds.
/// Every unit's bands are its own. `reads` counts tiles.
pub fn band(card: &Placed, unit: usize, k: u32, slot: u32, tiles: u32) -> Work {
    assert_eq!(tiles % k, 0);
    let bands = tiles / k;
    let passes = (tt_isa::dm::LIST_MAX - 1) / bands;
    let mut list = Vec::new();
    let mut landed = Vec::new();
    for b in 0..bands {
        let g = unit as u32 * bands + b;
        let c = (g % 8) as usize;
        let off = g / 8 * k * slot;
        let to = L1 + b * k * slot;
        list.push([
            op::READ,
            card.channels[c] as u32,
            g % 3,
            (BASE + off as u64) as u32,
            to,
            k * slot,
            0,
            0,
        ]);
        landed.push((to, card.bytes(c, off as usize, k * slot).to_vec()));
    }
    let one = list.clone();
    for _ in 1..passes {
        list.extend_from_slice(&one);
    }
    Work {
        list,
        reads: tiles * passes,
        index: Vec::new(),
        landed,
    }
}

/// One unit's table for the bare loop, and the window of L1 it must leave.
pub type Table = (Vec<DramRequest>, Vec<u8>);

/// `count` reads of `len` bytes at scattered places, the channels in turn, packed in L1.
pub fn scattered(card: &Placed, tile: NocCoord<Noc0>, unit: usize, len: u32, count: u32) -> Table {
    let mut seed = 0xB0BA | (unit as u32 + 1) << 16;
    let mut window = Vec::new();
    let requests = (0..count)
        .map(|i| {
            let c = (i as usize + unit) % card.channels.len();
            let off = next(&mut seed) % (SPAN as u32 / len) * len;
            window.extend_from_slice(card.bytes(c, off as usize, len));
            request(
                &card.dram,
                tile,
                card.channels[c],
                (i % 3) as u8,
                BASE + off as u64,
                L1 + i * len,
                len,
            )
        })
        .collect();
    (requests, window)
}

/// A selection's own reads, in its own order: the first [`rl::TABLE_MAX`] of what `unit`'s
/// `SELECT_ROWS` records expand to (`record::expand_reads`), ten rows of neighbouring tiles.
pub fn as_a_select(card: &Placed, tile: NocCoord<Noc0>, unit: usize) -> Table {
    let work = select(card, unit);
    let mut reads = Vec::new();
    let index = |at: u32| work.index.iter().find(|w| w.0 == at).unwrap().1;
    record::expand_reads(&work.list[..3], index, |e| {
        reads.push(e);
        Ok(())
    })
    .unwrap();
    reads.truncate(rl::TABLE_MAX as usize);
    let mut window = poisoned((COLS * SLOT) as usize);
    let requests = reads
        .iter()
        .map(|&[kind, ch, port, off, to, len, _, _]| {
            assert_eq!((kind, len), (op::READ, FACE_ROW));
            let c = card.channels.iter().position(|&x| x as u32 == ch).unwrap();
            let from = (off as u64 - BASE) as usize;
            let at = (to - L1) as usize;
            window[at..at + len as usize].copy_from_slice(card.bytes(c, from, len));
            request(&card.dram, tile, ch as u8, port as u8, off as u64, to, len)
        })
        .collect();
    (requests, window)
}
