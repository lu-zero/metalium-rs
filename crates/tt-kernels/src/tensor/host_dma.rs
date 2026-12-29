//! Jobs that move tiles between host memory and GDDR by the card's own reads and writes.

use tt_isa::dm::record::TensorRef;
use tt_isa::dm::{record, TILE_DATA, TILE_SLOT};
use tt_isa::dram::DramRange;

use super::work::{Job, Step, TransferBatch};
use crate::lease::Placement;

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

/// Packed tiles (`slot` bytes a tile, its values from `values` in, `data` bytes long) moved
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
    [values, data]: [u64; 2],
    tiles: std::ops::Range<usize>,
    host: u64,
    units: usize,
) -> Vec<Job> {
    use tt_isa::dm::op;
    assert!(
        slot % 64 == 0 && values + data <= slot,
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
                                    (to.offset() + values) as u32,
                                    (l1 + k as u64 * slot + values) as u32,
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
