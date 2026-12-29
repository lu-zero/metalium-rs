//! Operands laid by column, and `B` taken into L1 by column.

use super::*;
use crate::dm::record::tests::*;
extern crate std;
use std::vec::Vec;

/// The retired mark of X9's two-copy layout ([`REF_LAID_FOR_READER`]) costs the hot arm
/// nothing and changes nothing: a one-channel `B` carrying it, interleaved, is read a tile at a
/// time, exactly the bytes to exactly the slots the record defines (the oracle: tile
/// `(kk, j0 + j)` of a tensor `ct` wide at `base + (first + kk * ct + j0 + j) * slot`, into
/// `b_at + (kk * cols + j) * slot`), as an unmarked one is; a read ahead and the pump's cursor
/// give the same reads.
#[test]
fn the_retired_laid_for_reader_mark_reads_a_tile_at_a_time() {
    let bf16 = gather_b_format(crate::tile::L1Format::Bf16).unwrap();
    for (flags, slot) in [
        (GATHER_STREAM | bf16, 2112u32),
        (GATHER_STREAM, TILE_SLOT as u32),
    ] {
        for (kt, j0, cols, ct, first) in [(13u32, 0u32, 1u32, 1u32, 0u32), (7, 2, 3, 9, 5)] {
            let what =
                std::format!("slot {slot}, kt {kt}, j0 {j0}, cols {cols}, ct {ct}, first {first}");
            let mut b = TensorRef {
                n: 1,
                first,
                ct,
                ..TensorRef::default()
            };
            (b.channels[0], b.base[0]) = (6, 0x40_0000);
            let mut oracle = Vec::new();
            for kk in 0..kt {
                for j in 0..cols {
                    let t = first + kk * ct + j0 + j;
                    oracle.push([
                        op::READ,
                        6,
                        0,
                        0x40_0000 + t * slot,
                        0x2_0000 + (kk * cols + j) * slot,
                        slot,
                        0,
                        0,
                    ]);
                }
            }
            let expanded = |rec: &[[u32; 8]]| {
                let mut reads = Vec::new();
                expand_reads(
                    rec,
                    |_| 0,
                    |e| {
                        reads.push(e);
                        Ok(())
                    },
                )
                .unwrap();
                reads
            };
            let marked = expanded(&b_gather(flags, kt, j0, cols, &b, true));
            let plain = expanded(&b_gather(flags, kt, j0, cols, &b, false));
            assert_eq!(marked, plain, "{what}: the mark changes nothing");
            assert_eq!(marked.len() as u32, kt * cols, "{what}: a read a tile");
            assert_eq!(units_moved(&marked), units_moved(&oracle), "{what}: bytes");
            let mut ahead = b_gather(flags, kt, j0, cols, &b, true);
            ahead[0][1] = ahead[0][1] & !GATHER_STREAM | GATHER_PREFETCH;
            let reads = expanded(&ahead);
            assert_eq!(reads, marked, "{what}: ahead's reads are the stream's");
            let cursor = PrefetchCursor::new(&ahead).unwrap().unwrap();
            let pumped: Vec<_> = cursor.map(Result::unwrap).collect();
            assert_eq!(pumped, reads, "{what}: the cursor's reads");
        }
    }
}

/// Where tile `(r, c)` of [`by_column`]'s tensor sits, from the layout's definition
/// (`docs/guide/storage-formats.md`): column `c` on channel `c % n`, its
/// row `r` at slot `(c / n) * col_tiles + r` there.
fn by_column_oracle(x: &TensorRef, r: u32, c: u32, slot: u32) -> (u32, u32) {
    let n = x.n as u32;
    let k = (c % n) as usize;
    (
        x.channels[k] as u32,
        x.base[k] + ((c / n) * x.col_tiles + r) * slot,
    )
}

/// [`walk_by_column`]'s reads of `x`, untransposed: rows `r0..r0 + outer` from column `c0`.
fn walked(
    x: &TensorRef,
    r0: u32,
    c0: u32,
    outer: u32,
    inner: u32,
    slot: u32,
) -> Result<Vec<[u32; 8]>, u32> {
    let w = ColumnWalk {
        r0,
        c0,
        outer,
        inner,
        at: 0,
        slot,
        transposed: None,
        thin: 0,
    };
    let mut reads = Vec::new();
    walk_by_column(x, &w, &mut |e| {
        reads.push(e);
        Ok(())
    })?;
    Ok(reads)
}

/// A reference laid by column survives its encoding; each tile along any row, from any
/// column, is where the layout puts it; a walk past its row's end or the columns' length is
/// refused, not read from the next; the reference is refused where it names nothing.
#[test]
fn a_tensor_laid_by_column_puts_each_column_in_one_channel() {
    for (n, ct, col_tiles, first) in [(8u8, 20u32, 6u32, 0u32), (3, 7, 4, 9), (1, 3, 5, 0)] {
        let x = by_column(n, ct, col_tiles, first);
        let w = x.encode();
        assert_eq!(w[0][4], REF_BY_COLUMN);
        assert_eq!(w[0][5], col_tiles);
        assert_eq!(TensorRef::decode(w), Ok(x));
        let (r_first, c_first) = (first / ct, first % ct);
        let rows = col_tiles - r_first;
        let range = Err(super::super::error::RANGE);
        for slot in [TILE_SLOT as u32, 2112] {
            for r0 in 0..rows {
                for c0 in 0..ct - c_first {
                    let inner = ct - c_first - c0;
                    let got = walked(&x, r0, c0, 1, inner, slot).unwrap();
                    let want: Vec<_> = (0..inner)
                        .map(|k| by_column_oracle(&x, r_first + r0, c_first + c0 + k, slot))
                        .collect();
                    let at: Vec<_> = got.iter().map(|e| (e[1], e[3])).collect();
                    assert_eq!(at, want, "row {r0}, from {c0}, slot {slot}");
                    assert_eq!(
                        walked(&x, r0, c0, 1, inner + 1, slot),
                        range,
                        "past the row"
                    );
                }
            }
            assert_eq!(
                walked(&x, rows, 0, 1, 1, slot),
                range,
                "past the columns' length"
            );
        }
    }
    // Interleaved stays as it was: no flag, no length.
    let plain = TensorRef {
        n: 8,
        ct: 4,
        ..TensorRef::default()
    };
    assert_eq!(plain.encode()[0][4..6], [0, 0]);
    // A mark with no length, or over no columns, names nothing.
    let mut w = by_column(8, 4, 2, 0).encode();
    w[0][5] = 0;
    assert_eq!(TensorRef::decode(w), Err(super::super::error::RANGE));
    let mut w = by_column(8, 4, 2, 0).encode();
    w[0][3] = 0;
    assert_eq!(TensorRef::decode(w), Err(super::super::error::RANGE));
}

/// A block over a `B` laid by column, read by row as today's kernels read it: a read a
/// tile, each tile from where the layout puts it into `b_at + (kk * cols + j) * slot`, in
/// the interleaved walk's order. Transposed, each tile `(j0 + j, kk)` as it lies, moved
/// transposed or (unpacked) as it lies. A row's walk past its last column is refused, and so
/// is a read ahead of the record: [`PrefetchCursor`] walks interleaved tiles only.
#[test]
fn a_block_reads_a_b_laid_by_column_a_tile_at_a_time() {
    let bf16 = gather_b_format(crate::tile::L1Format::Bf16).unwrap();
    for flags in [0, bf16] {
        let slot = gather_b_slot(flags).unwrap() as u32;
        for (n, ct, col_tiles, first, kt, j0, cols) in [
            (8u8, 64u32, 64u32, 0u32, 16u32, 8u32, 12u32),
            (8, 20, 10, 40, 4, 3, 17),
            (3, 7, 5, 1, 3, 2, 4),
        ] {
            let what = std::format!("slot {slot}, n {n}, ct {ct}, first {first}, j0 {j0}");
            let b = by_column(n, ct, col_tiles, first);
            let rec = b_gather(flags, kt, j0, cols, &b, false);
            let reads = expanded_reads(&rec).unwrap();
            let mut oracle = Vec::new();
            for kk in 0..kt {
                for j in 0..cols {
                    let t = first + kk * ct + j0 + j;
                    let (ch, off) = by_column_oracle(&b, t / ct, t % ct, slot);
                    let to = 0x2_0000 + (kk * cols + j) * slot;
                    oracle.push([op::READ, ch, (kk + j0 + j) % PORTS, off, to, slot, 0, 0]);
                }
            }
            assert_eq!(reads, oracle, "{what}");
            let mut ahead = rec.clone();
            ahead[0][1] |= GATHER_PREFETCH;
            let layout = super::super::error::LAYOUT;
            assert_eq!(expanded_reads(&ahead), Err(layout), "{what}: ahead");
            let pump = PrefetchCursor::new(&ahead).map(|_| ());
            assert_eq!(pump, Err(layout), "{what}: pump");
            // One column past the row's end.
            let wide = b_gather(flags, kt, ct - cols, cols + 1, &b, false);
            let past = Err(super::super::error::RANGE);
            assert_eq!(expanded_reads(&wide), past, "{what}: past the row");
        }
    }
    // Transposed (whole tiles): tile `(kk, j0 + j)` of op(B) is `(j0 + j, kk)` as it lies.
    let b = by_column(8, 12, 40, 0);
    for (extra, op) in [
        (2, op::READ_TRANSPOSED),
        (2 | GATHER_B_UNPACK_TRANSPOSE, op::READ),
    ] {
        let (kt, j0, cols) = (12u32, 5u32, 9u32);
        let rec = b_gather(extra, kt, j0, cols, &b, false);
        let mut oracle = Vec::new();
        for kk in 0..kt {
            for j in 0..cols {
                let (ch, off) = by_column_oracle(&b, j0 + j, kk, TILE_SLOT as u32);
                let to = 0x2_0000 + (kk * cols + j) * TILE_SLOT as u32;
                let slot = TILE_SLOT as u32;
                oracle.push([op, ch, (kk + j0 + j) % PORTS, off, to, slot, 0, 0]);
            }
        }
        assert_eq!(
            expanded_reads(&rec).unwrap(),
            oracle,
            "transposed {extra:#x}"
        );
        // Down a column past its length (rows 5..14 of 13): refused, not read from the next.
        let short = by_column(8, 12, 13, 0);
        let rec = b_gather(extra, kt, j0, cols, &short, false);
        let past = Err(super::super::error::RANGE);
        assert_eq!(expanded_reads(&rec), past, "transposed {extra:#x}, past");
    }
}

/// A multicast sender of `A` beside a resident weight: a `B` laid by column (marked or not)
/// that the record does not read leaves it inline, its `A` reads through [`Sink::read`] as an
/// interleaved `B`'s record's are, entry for entry. Read, the same `B` sends it out of line.
#[test]
fn an_a_beside_a_b_laid_by_column_is_read_inline() {
    struct Counted(Vec<[u32; 8]>, usize);
    impl Sink for Counted {
        fn entry(&mut self, e: [u32; 8]) -> Result<(), u32> {
            self.0.push(e);
            Ok(())
        }
        fn read(&mut self, ch: u32, port: u32, off: u32, to: u32, len: u32) -> Result<(), u32> {
            self.1 += 1;
            self.entry([op::READ, ch, port, off, to, len, 0, 0])
        }
    }
    let a = TensorRef {
        n: 2,
        ct: 6,
        channels: [3, 5, 0, 0, 0, 0, 0, 0],
        base: [0x10_0000, 0x20_0000, 0, 0, 0, 0, 0, 0],
        ..TensorRef::default()
    };
    let interleaved = TensorRef {
        n: 1,
        ct: 4,
        ..TensorRef::default()
    };
    let (rows, kt) = (3u32, 6u32);
    let run = |flags: u32, b: &TensorRef, mark: bool| {
        let (ar, mut br) = (a.encode(), b.encode());
        if mark {
            br[0][4] |= REF_L1_BY_COLUMN;
        }
        let h = [GATHER, flags | kt << 8, 0x8_0000, 0x2_0000, 1, rows, 0, 2];
        let mut sink = Counted(Vec::new(), 0);
        expand_reads_into(&[h, ar[0], ar[1], br[0], br[1]], |_| 0, &mut sink).map(|_| sink)
    };
    let want = run(GATHER_B_RESIDENT, &interleaved, false).unwrap();
    assert_eq!(
        (want.0.len(), want.1),
        ((rows * kt) as usize, (rows * kt) as usize)
    );
    for mark in [false, true] {
        let got = run(GATHER_B_RESIDENT, &by_column(2, 4, kt, 0), mark).unwrap();
        assert_eq!(got.0, want.0, "marked {mark}");
        assert_eq!(got.1, want.1, "marked {mark}: every `A` read inline");
        // Read a tile at a time, `B` by column goes out of line: no read reaches
        // `Sink::read`. Read by column (marked), `A` stays in line, and the entries are the
        // out-of-line expansion's.
        let b = by_column(2, 4, kt, 0);
        let read = run(0, &b, mark).unwrap();
        if !mark {
            assert_eq!(read.1, 0, "read a tile at a time");
            continue;
        }
        assert_eq!(
            read.1,
            (rows * kt) as usize,
            "read by column: every `A` read inline"
        );
        let (ar, mut br) = (a.encode(), b.encode());
        br[0][4] |= REF_L1_BY_COLUMN;
        let h = [GATHER, kt << 8, 0x8_0000, 0x2_0000, 1, rows, 0, 2];
        let rec = [h, ar[0], ar[1], br[0], br[1]];
        let (mut oracle, slot) = (Vec::new(), TILE_SLOT as u32);
        gather_by_column(&rec, &a, &b, [slot, slot], &mut |e| {
            oracle.push(e);
            Ok(())
        })
        .unwrap();
        assert_eq!(read.0, oracle, "the out-of-line expansion's entries");
        assert!(read.0.len() > (rows * kt) as usize, "`B`'s span read too");
    }
}

/// A stored weight on a product's left: an `A` laid by column is read as an interleaved `A`
/// is, a read a tile into `a_at + (i * kt + kk) * slot`, each from where the layout puts it:
/// whole, packed (its own slot), its last row's first rows alone (`thin`), and transposed
/// (tile `(kk, i0 + i)` as it lies, moved transposed).
#[test]
fn a_block_reads_an_a_laid_by_column_a_tile_at_a_time() {
    let bf16 = gather_a_format(crate::tile::L1Format::Bf16).unwrap();
    let a = by_column(8, 24, 30, 24 * 2);
    let b = TensorRef {
        n: 1,
        ct: 1,
        ..TensorRef::default()
    };
    let (i0, rows, kt, a_at) = (3u32, 5u32, 11u32, 0x8_0000u32);
    for (flags, t, thin) in [
        (0, false, 0),
        (bf16, false, 0),
        (gather_rows(5), false, 5),
        (bf16 | gather_rows(5), false, 5),
        (1, true, 0),
    ] {
        let slot = gather_a_slot(flags).unwrap() as u32;
        let (ar, br) = (a.encode(), b.encode());
        let h = [
            GATHER,
            flags | GATHER_B_RESIDENT | kt << 8,
            a_at,
            0x2_0000,
            i0,
            rows,
            0,
            1,
        ];
        let rec = [h, ar[0], ar[1], br[0], br[1]];
        let mut oracle = Vec::new();
        for i in 0..rows {
            for kk in 0..kt {
                let to = a_at + (i * kt + kk) * slot;
                let port = (i0 + i + kk) % PORTS;
                let (tr, tc) = if t {
                    let n = a.first + kk * a.ct + i0 + i;
                    (n / a.ct, n % a.ct)
                } else {
                    let n = a.first + (i0 + i) * a.ct + kk;
                    (n / a.ct, n % a.ct)
                };
                let (ch, off) =
                    by_column_oracle(&a, tr, tc, if t { TILE_SLOT as u32 } else { slot });
                oracle.push(if t {
                    [
                        op::READ_TRANSPOSED,
                        ch,
                        port,
                        off,
                        to,
                        TILE_SLOT as u32,
                        0,
                        0,
                    ]
                } else if thin != 0 && i + 1 == rows {
                    let d = TILE_DATA as u32;
                    let row = if flags & GATHER_A_FORMAT_MASK == 0 {
                        64
                    } else {
                        32
                    };
                    let bytes = (16 + thin) * row;
                    [op::READ, ch, port, off + d, to + d, bytes, 0, 0]
                } else {
                    [op::READ, ch, port, off, to, slot, 0, 0]
                });
            }
        }
        assert_eq!(expanded_reads(&rec).unwrap(), oracle, "flags {flags:#x}");
    }
}

/// A record with an operand laid by column goes out of line ([`gather_by_column`]), and its
/// other, interleaved operand is read there exactly as the arm reads it: `A` whole, packed,
/// thin and transposed beside a `B` laid by column, and `B` untransposed, packed, transposed
/// and unpacked beside an `A` laid by column, each equal to the same record's reads with both
/// interleaved (over 5 channels, so the walk wraps, from a `first` past 0).
#[test]
fn an_interleaved_operand_beside_one_laid_by_column_is_read_as_the_arm_reads_it() {
    let flat = |x: TensorRef| TensorRef {
        n: 5,
        col_tiles: 0,
        ..x
    };
    let (i0, rows, kt, j0, cols) = (3u32, 5u32, 11u32, 2u32, 6u32);
    let (a_at, b_at) = (0x8_0000u32, 0x2_0000u32);
    let record = |flags: u32, a: &TensorRef, b: &TensorRef| {
        let (ar, br) = (a.encode(), b.encode());
        let h = [GATHER, flags | kt << 8, a_at, b_at, i0, rows, j0, cols];
        [h, ar[0], ar[1], br[0], br[1]]
    };
    let a_reads = (rows * kt) as usize;
    // `A` interleaved (`ct` 30, `first` 7) beside `B` laid by column, and its twin.
    let (a, b) = (flat(by_column(8, 30, 40, 7)), by_column(8, 40, 12, 0));
    let bf16 = gather_a_format(crate::tile::L1Format::Bf16).unwrap();
    for flags in [0, bf16, gather_rows(5), 1] {
        let cold = expanded_reads(&record(flags, &a, &b)).unwrap();
        let arm = expanded_reads(&record(flags, &a, &flat(b))).unwrap();
        assert_eq!(cold[..a_reads], arm[..a_reads], "A, flags {flags:#x}");
        assert_ne!(
            cold[a_reads..],
            arm[a_reads..],
            "B read by column, flags {flags:#x}"
        );
    }
    // `B` interleaved (`ct` 40, `first` 3) beside `A` laid by column, and its twin.
    let (a, b) = (by_column(8, 16, 10, 0), flat(by_column(8, 40, 40, 3)));
    let packed = gather_b_format(crate::tile::L1Format::Bf16).unwrap();
    let unpacked = 2 | GATHER_B_UNPACK_TRANSPOSE;
    for flags in [0, packed, 2, unpacked] {
        let cold = expanded_reads(&record(flags, &a, &b)).unwrap();
        let arm = expanded_reads(&record(flags, &flat(a), &b)).unwrap();
        assert_eq!(cold[a_reads..], arm[a_reads..], "B, flags {flags:#x}");
        assert_eq!(cold.len(), arm.len(), "flags {flags:#x}");
        assert_ne!(
            cold[..a_reads],
            arm[..a_reads],
            "A read by column, flags {flags:#x}"
        );
    }
}

/// Phase C1's decode read: a `B` laid by column, taken into L1 by column
/// ([`REF_L1_BY_COLUMN`], tile `(kk, j)` at `b_at + (j * kt + kk) * slot`), is read a run a
/// column in pieces of at most one request, each run on its column's channel, and moves
/// exactly the bytes, to exactly the slots, that a read a tile would (the oracle, from the
/// layout's definition). A stream's chunk (`first` past row 0) and a view's columns (`j0`)
/// alike; a read ahead reads the same pieces and the pump's cursor gives them.
#[test]
fn a_b_laid_by_column_read_by_column_comes_in_large_pieces() {
    let bf16 = gather_b_format(crate::tile::L1Format::Bf16).unwrap();
    let bfp8 = gather_b_format(crate::tile::L1Format::Bfp8).unwrap();
    for flags in [0, bf16, bfp8] {
        let slot = gather_b_slot(flags).unwrap() as u32;
        for (n, ct, col_tiles, first, kt, j0, cols) in [
            (8u8, 64u32, 64u32, 0u32, 64u32, 9u32, 2u32),
            (8, 64, 256, 64 * 32, 32, 13, 1),
            (8, 512, 64, 0, 64, 500, 5),
            (3, 7, 9, 7 * 2 + 1, 5, 1, 4),
            (1, 3, 600, 0, 600, 0, 3),
        ] {
            let what = std::format!(
                "slot {slot}, n {n}, ct {ct}, col_tiles {col_tiles}, first {first}, kt {kt}, \
                 j0 {j0}, cols {cols}"
            );
            let b = by_column(n, ct, col_tiles, first);
            let mut rec = b_gather(flags | GATHER_STREAM, kt, j0, cols, &b, false);
            rec[3][4] |= REF_L1_BY_COLUMN;
            let reads = expanded_reads(&rec).unwrap();
            let mut oracle = Vec::new();
            for kk in 0..kt {
                for j in 0..cols {
                    let t = first + kk * ct + j0 + j;
                    let (ch, off) = by_column_oracle(&b, t / ct, t % ct, slot);
                    oracle.push([
                        op::READ,
                        ch,
                        0,
                        off,
                        0x2_0000 + (j * kt + kk) * slot,
                        slot,
                        0,
                        0,
                    ]);
                }
            }
            assert_eq!(
                units_moved(&reads),
                units_moved(&oracle),
                "{what}: the bytes moved"
            );
            let per_column = (kt * slot).div_ceil(16384);
            assert_eq!(reads.len() as u32, cols * per_column, "{what}: reads");
            assert!(
                reads.iter().all(|r| r[5] <= 16384 && r[2] < PORTS),
                "{what}"
            );
            assert!(
                reads.iter().all(|r| r[3] % 64 == r[4] % 64),
                "{what}: congruent"
            );
            // Each column's pieces come from its own channel, the columns' pieces in turn.
            for (k, r) in reads.iter().enumerate() {
                let c = (first % ct) + j0 + k as u32 % cols;
                assert_eq!(
                    r[1],
                    b.channels[(c % n as u32) as usize] as u32,
                    "{what}: channel"
                );
            }
            let mut ahead = rec.clone();
            ahead[0][1] = ahead[0][1] & !GATHER_STREAM | GATHER_PREFETCH;
            let expanded = expanded_reads(&ahead).unwrap();
            assert_eq!(expanded, reads, "{what}: ahead's reads are the stream's");
            let cursor = PrefetchCursor::new(&ahead).unwrap().unwrap();
            assert_eq!(
                cursor.left(),
                expanded.len() as u32,
                "{what}: the cursor's count"
            );
            let pumped: Vec<_> = cursor.map(Result::unwrap).collect();
            assert_eq!(pumped, expanded, "{what}: the cursor's reads");
        }
    }
}

/// What a layout mark cannot describe is refused ([`super::super::error::LAYOUT`]) before
/// anything is read: an L1 order by column over an interleaved, transposed or resident `B`
/// or on `A`, a reader's piece mark beside a layout by column; and every record but a
/// [`GATHER`] refuses a tensor laid by column, where the same record interleaved expands.
/// A block past its columns or their length is out of range.
#[test]
fn what_a_layout_by_column_cannot_take_is_refused() {
    use super::super::error::{LAYOUT, RANGE};
    let by_col = by_column(8, 16, 8, 0);
    let interleaved = TensorRef {
        n: 8,
        ct: 16,
        channels: [0, 1, 2, 3, 4, 5, 6, 7],
        ..TensorRef::default()
    };
    let read = |rec: &[[u32; 8]]| expanded_reads(rec).map(|_| ());
    // The order by column over an interleaved `B`.
    let mut rec = b_gather(GATHER_STREAM, 4, 0, 2, &interleaved, false);
    rec[3][4] |= REF_L1_BY_COLUMN;
    assert_eq!(read(&rec), Err(LAYOUT));
    assert_eq!(
        PrefetchCursor::new(&{
            let mut r = rec.clone();
            r[0][1] = r[0][1] & !GATHER_STREAM | GATHER_PREFETCH;
            r
        }),
        Err(LAYOUT)
    );
    // Transposed, on `A`, or marked laid for its reader too. Resident, the mark names the
    // order the slots hold: nothing is read.
    let mut rec = b_gather(0, 4, 0, 2, &by_col, false);
    rec[0][1] |= 2;
    rec[3][4] |= REF_L1_BY_COLUMN;
    assert_eq!(read(&rec), Err(LAYOUT));
    let mut rec = b_gather(0, 4, 0, 2, &by_col, false);
    rec[0][1] |= GATHER_B_RESIDENT;
    rec[3][4] |= REF_L1_BY_COLUMN;
    assert_eq!(read(&rec), Ok(()), "resident and marked: nothing read");
    let mut rec = b_gather(0, 4, 0, 2, &interleaved, false);
    rec[0][1] |= GATHER_B_RESIDENT;
    rec[3][4] |= REF_L1_BY_COLUMN;
    // A `B` the record does not read is not checked: no read can land where the mark says.
    assert_eq!(
        read(&rec),
        Ok(()),
        "resident, marked over an interleaved `B`"
    );
    let mut rec = b_gather(0, 4, 0, 2, &by_col, false);
    rec[1][4] |= REF_L1_BY_COLUMN;
    assert_eq!(read(&rec), Err(LAYOUT));
    let mut rec = b_gather(GATHER_STREAM, 4, 0, 2, &by_col, false);
    rec[3][4] |= REF_LAID_FOR_READER;
    assert_eq!(read(&rec), Err(LAYOUT));
    // Past the grid's columns, or the columns' length.
    let mut rec = b_gather(GATHER_STREAM, 4, 15, 2, &by_col, false);
    rec[3][4] |= REF_L1_BY_COLUMN;
    assert_eq!(read(&rec), Err(RANGE));
    let mut rec = b_gather(GATHER_STREAM, 9, 0, 2, &by_col, false);
    rec[3][4] |= REF_L1_BY_COLUMN;
    assert_eq!(read(&rec), Err(RANGE));
    let mut rec = b_gather(0, 9, 0, 2, &by_col, false);
    assert_eq!(read(&rec), Err(RANGE), "a tile at a time, past the length");
    rec[0][1] |= GATHER_B_RESIDENT;
    assert_eq!(read(&rec), Ok(()), "resident: nothing of `B` read");
    // Every other record.
    for head in [
        [SCATTER, 0x2_0000, TILE_SLOT as u32, 0, 1, 0, 1, 0],
        [FILL_PAD, 0, 0, 1, 1, 0, 0x2_0000, 1],
        [PAD_WRITE, 0, 0, 1, 1, 0, 0x2_0000, 1],
        [READ_RUN, 0, 2, 0x2_0000, 0, 16, 0, 0],
        [WRITE_RUN, 0, 2, 0x2_0000, 0, 0, 0, 0],
        [SELECT_ROWS, 0x3_0000, 1, 32, 0, 2, 0x2_0000, 0],
        [SCATTER_ROWS, 0x3_0000, 1, 32, 0, 2, 0x2_0000, 0],
    ] {
        let rec_of = |x: &TensorRef| {
            let [x0, x1] = x.encode();
            [head, x0, x1]
        };
        assert_eq!(
            expand(&rec_of(&interleaved), |_| Ok(())),
            Ok(()),
            "op {:#x} interleaved",
            head[0]
        );
        assert_eq!(
            expand(&rec_of(&by_col), |_| Ok(())),
            Err(LAYOUT),
            "op {:#x} by column",
            head[0]
        );
        let mut marked = rec_of(&interleaved);
        marked[1][4] |= REF_L1_BY_COLUMN;
        assert_eq!(
            expand(&marked, |_| Ok(())),
            Err(LAYOUT),
            "op {:#x} marked",
            head[0]
        );
    }
}
