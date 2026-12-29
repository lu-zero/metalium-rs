use super::*;

/// Each index's two face-rows of every tile column are read to the output
/// row's, from the tile `TensorRef::tile` names, in an order and by an
/// offset the face layout (`face_index`) gives independently of `expand`'s
/// own arithmetic -- across a channel wrap mid-row, a view that starts
/// mid-grid, the first and last rows, and a row either side of a tile.
#[test]
fn select_rows_reads_the_face_rows_of_each_index() {
    let mut table = t(3, 5);
    table.first = 2;
    let bound = 100; // four tile rows, the last ragged
    let values = [
        0u32, 99, 31, 32, 33, 5, 5, 64, 17, 16, 63, 95, 1, 2, 3, 4, 5, 6,
    ];
    let (j0, cols) = (1u32, 3u32);
    let rec = select(table, bound, values.len() as u32, j0, cols);
    let mut got = Vec::new();
    expand_reads(&rec, l1_of(&values), |e| {
        got.push(e);
        Ok(())
    })
    .unwrap();
    let mut want = Vec::new();
    for (r, &v) in values.iter().enumerate() {
        for j in 0..cols {
            let (ch, off) = table.tile(v / 32, j0 + j).unwrap();
            for h in 0..2usize {
                let from = off as u64
                    + TILE_DATA
                    + 4 * crate::dm::face_index((v % 32) as usize, 16 * h) as u64;
                let to = STAGE as u64
                    + j as u64 * TILE_SLOT
                    + TILE_DATA
                    + 4 * crate::dm::face_index(r, 16 * h) as u64;
                let n = want.len() as u32;
                want.push([op::READ, ch, n % PORTS, from as u32, to as u32, 64, 0, 0]);
            }
        }
    }
    assert_eq!(got, want);
    // What a GDDR read needs (`Descriptor::decode`): source and
    // destination congruent mod 64, whichever row either is.
    for e in &got {
        assert_eq!(e[3] % 64, e[4] % 64);
    }
    assert_eq!(got.len(), values.len() * cols as usize * 2);
}

/// A dense table's rows ([`SELECT_ROWS_DENSE`]): one read an index, of the slot
/// `TensorRef::tile` names for the row and the column group, to the block row of its place.
/// Refused: a group over two slots, one past the row, an index at the bound.
#[test]
fn select_rows_reads_a_dense_row_in_one_piece() {
    for half in [0, SELECT_ROWS_BF16] {
        dense_rows_read_in_one_piece(half);
    }
}

fn dense_rows_read_in_one_piece(half: u32) {
    let mut table = t(3, 2); // rows of 2 slots, 64 columns of 32 datums
    table.first = 5;
    table.slot = half * BF16_TILE_SLOT as u32;
    let (column, slot) = (128 >> half, table.slot_bytes());
    let values = [0u32, 99, 7, 7, 98];
    let rec = |bound, j0, cols| {
        let mut rec = select(table, bound, values.len() as u32, j0, cols);
        rec[0][4] = j0 / 32;
        rec[0][7] = half | SELECT_ROWS_DENSE | (j0 % 32) << SELECT_ROWS_ASIDE_SHIFT;
        rec
    };
    for (j0, cols) in [(0u32, 16u32), (16, 16), (48, 16), (33, 4), (32, 32)] {
        let mut got = Vec::new();
        expand_reads(&rec(100, j0, cols), l1_of(&values), |e| {
            got.push(e);
            Ok(())
        })
        .unwrap();
        let want: Vec<[u32; 8]> = (values.iter().enumerate())
            .map(|(r, &v)| {
                let (ch, off) = table.tile_in(v, j0 / 32, slot).unwrap();
                let from = off + TILE_DATA as u32 + j0 % 32 * column;
                let to = STAGE + r as u32 * cols * column;
                [
                    op::READ,
                    ch,
                    r as u32 % PORTS,
                    from,
                    to,
                    cols * column,
                    0,
                    0,
                ]
            })
            .collect();
        assert_eq!(got, want, "{j0} + {cols}");
    }
    let refused = |rec: &[[u32; 8]; 3]| expand_reads(rec, l1_of(&values), |_| panic!("a read"));
    for (j0, cols) in [(24, 16), (64, 1), (60, 8), (u32::MAX, 2)] {
        let r = refused(&rec(100, j0, cols));
        assert_eq!(r, Err(crate::dm::error::RANGE), "{j0} + {cols}");
    }
    assert_eq!(refused(&rec(99, 0, 16)), Err(crate::dm::error::DOMAIN));
    // The flag and the table's slots agree.
    let mut other = rec(100, 0, 16);
    other[0][7] ^= SELECT_ROWS_BF16;
    assert_eq!(refused(&other), Err(crate::dm::error::RANGE));
}

/// Rows laid dense, `2^k` a slot ([`scatter_rows_dense`]): each index's row is one write a slot,
/// at the place its row has among its slot's datums in memory order, from the staged rows' own
/// dense places; ranges and repeated indices as in face order. Refused: more than 16 rows a slot,
/// a slot past the row, an index at the bound, a datum size the tensor does not have.
#[test]
fn scatter_rows_writes_dense_rows_in_one_piece() {
    for (half, log) in [0, SCATTER_ROWS_BF16]
        .into_iter()
        .flat_map(|h| (0..=4).map(move |l| (h, l)))
    {
        let mut x = t(3, 5);
        x.first = 2;
        x.slot = half * BF16_TILE_SLOT as u32;
        let (per, len, slot) = (1u32 << log, (4096 >> half) >> log, x.slot_bytes());
        let values = [0u32, 99, 7, 6, 7, 98];
        let (j0, cols, count) = (1u32, 3u32, values.len() as u32);
        let flags = half | scatter_rows_dense(per);
        let writes = |rec: [[u32; 8]; 3], values: &[u32]| {
            let mut got = Vec::new();
            expand_writes(&rec, l1_of(values), |e| {
                got.push((e[1], e[3], e[4], e[5]));
                Ok(())
            })
            .map(|()| got)
        };
        let row = |r: usize| {
            (0..cols).map(move |j| {
                let (ch, off) = x.tile_in(values[r] / per, j0 + j, slot).unwrap();
                let to = off + TILE_DATA as u32 + values[r] % per * len;
                (ch, to, STAGE + (r as u32 * cols + j) * len, len)
            })
        };
        // Index 2 names index 4's row: the later one's is written.
        let want: Vec<_> = [0, 1, 3, 4, 5].into_iter().flat_map(row).collect();
        let rec = |bound, flags| scatter(x, bound, count, j0, cols, flags);
        assert_eq!(
            writes(rec(100, flags), &values).unwrap(),
            want,
            "{half} {log}"
        );
        let mut split = writes(rec(100, flags | scatter_rows_range(0..3)), &values).unwrap();
        split.extend(writes(rec(100, flags | scatter_rows_range(3..6)), &values).unwrap());
        assert_eq!(split, want, "{half} {log}: two ranges");
        use crate::dm::error::{DOMAIN, RANGE};
        assert_eq!(writes(rec(99, flags), &values), Err(DOMAIN));
        assert_eq!(
            writes(rec(100, flags ^ SCATTER_ROWS_BF16), &values),
            Err(RANGE)
        );
        assert_eq!(writes(rec(100, flags | 1 << 3), &values), Err(RANGE));
        let five = half | SCATTER_ROWS_DENSE | 5 << 24;
        assert_eq!(writes(rec(100, five), &values), Err(RANGE));
        assert_eq!(
            writes(scatter(x, 100, count, 3, 3, flags), &values),
            Err(RANGE)
        );
    }
}

/// A BF16 table's rows (roadmap W1, the BF16 lookup): what the expansion's reads and copies
/// do, run against a GDDR and an L1 of bytes, puts every datum of each index's row in its
/// output row, bit for bit, where the face layout (`face_index`) says, independently of
/// `expand`'s arithmetic, and touches no row past `count`. Every read is 32 bytes, congruent
/// mod 64 at both ends; a row whose parity differs from its source's goes through the aside
/// region, so both kinds occur, and every copy comes after every read.
#[test]
fn select_rows_moves_bf16_rows_whole_through_the_aside_region() {
    let mut table = t(3, 5);
    table.first = 2;
    table.slot = BF16_TILE_SLOT as u32;
    let bound = 100;
    let values = [
        0u32, 99, 31, 32, 33, 5, 5, 64, 17, 16, 63, 95, 1, 2, 3, 4, 5, 6,
    ];
    let (j0, cols, count) = (1u32, 3u32, values.len() as u32);
    let aside = 0x6_0000u32;
    let [m0, m1] = table.encode();
    let flags = SELECT_ROWS_BF16 | (aside / 64) << SELECT_ROWS_ASIDE_SHIFT;
    let rec = [
        [SELECT_ROWS, IDX, count, bound, j0, cols, STAGE, flags],
        m0,
        m1,
    ];
    let mut got = Vec::new();
    expand_reads(&rec, l1_of(&values), |e| {
        got.push(e);
        Ok(())
    })
    .unwrap();
    let gddr =
        |ch: u32, at: u32| (ch.wrapping_mul(7919) ^ at.wrapping_mul(2_654_435_761) >> 7) as u8;
    let mut l1 = std::collections::HashMap::<u32, u8>::new();
    let (mut reads, mut copies, mut moved) = (0, 0, 0);
    for e in &got {
        match e[0] {
            op::READ => {
                assert_eq!(copies, 0, "a read after a copy");
                assert_eq!((e[5], e[3] % 64), (32, e[4] % 64), "{e:x?}");
                for b in 0..32 {
                    l1.insert(e[4] + b, gddr(e[1], e[3] + b));
                }
                moved += u32::from(e[4] >= aside);
                reads += 1;
            }
            crate::dm::op::COPY_HALFWORDS => {
                assert_eq!(e[3..6], [16, 2, 2]);
                assert!(e[1] >= aside && e[2] < aside, "{e:x?}");
                for b in 0..32 {
                    let v = l1[&(e[1] + b)];
                    l1.insert(e[2] + b, v);
                }
                copies += 1;
            }
            other => panic!("an entry {other:#x}"),
        }
    }
    assert_eq!(reads, count * cols * 2);
    assert_eq!(copies, moved);
    assert!(
        copies > 0 && copies < reads,
        "both kinds: {copies} of {reads}"
    );
    for (r, &v) in values.iter().enumerate() {
        for j in 0..cols {
            let (ch, off) = table.tile_in(v / 32, j0 + j, BF16_TILE_SLOT).unwrap();
            for c in 0..32 {
                let from =
                    off + TILE_DATA as u32 + 2 * crate::dm::face_index((v % 32) as usize, c) as u32;
                let to = STAGE
                    + j * TILE_SLOT as u32
                    + TILE_DATA as u32
                    + 2 * crate::dm::face_index(r, c) as u32;
                for b in 0..2 {
                    assert_eq!(
                        l1.get(&(to + b)),
                        Some(&gddr(ch, from + b)),
                        "row {r} (index {v}), tile column {j}, column {c}"
                    );
                }
            }
        }
    }
    // Rows past `count` are the slot's as it was.
    for j in 0..cols {
        for r in count as usize..32 {
            for c in 0..32 {
                let to = STAGE
                    + j * TILE_SLOT as u32
                    + TILE_DATA as u32
                    + 2 * crate::dm::face_index(r, c) as u32;
                assert!(!l1.contains_key(&to), "row {r} written");
            }
        }
    }
    // A BF16 flag with an FP32 table, an FP32 record of a BF16 table, an undefined flag bit.
    let fp32 = t(3, 5);
    let [f0, f1] = fp32.encode();
    for (flags, refs) in [
        (SELECT_ROWS_BF16, [f0, f1]),
        (0, [m0, m1]),
        (SELECT_ROWS_BF16 | SELECT_ROWS_DENSE, [f0, f1]),
        (SELECT_ROWS_DENSE, [m0, m1]),
        (SELECT_ROWS_DENSE | 4, [f0, f1]),
        (aside << 2, [f0, f1]),
    ] {
        let rec = [
            [SELECT_ROWS, IDX, 1, bound, 0, 1, STAGE, flags],
            refs[0],
            refs[1],
        ];
        assert_eq!(
            expand_reads(&rec, l1_of(&[0]), |_| Ok(())),
            Err(crate::dm::error::RANGE),
            "{flags:#x}"
        );
    }
}

/// Blocks of rows ([`select_rows_block`]): the reads put every datum of each block's rows in the
/// output's rows, where the face layout says, for either datum size; each is one piece, its ends
/// congruent mod 64, and only as many as the blocks' faces. Refused: a block of 32, more rows
/// than a tile's, an aside region or the dense form with it, an index at the bound.
#[test]
fn select_rows_reads_a_block_of_rows_in_one_piece_a_face() {
    for (half, log) in [0u32, 1]
        .into_iter()
        .flat_map(|h| (1..=4).map(move |l| (h, l)))
    {
        let mut table = t(3, 5);
        table.first = 2;
        table.slot = [0, BF16_TILE_SLOT as u32][half as usize];
        let (size, bytes) = (1u32 << log, 4 >> half);
        let bound = 96 >> log;
        let values: Vec<u32> = (0..32 >> log).map(|r| (r * 5 + 2) % bound).collect();
        let (j0, cols, count) = (1u32, 3u32, values.len() as u32);
        let flags = (half * SELECT_ROWS_BF16) | select_rows_block(size);
        let rec = |count: u32, bound: u32, flags: u32| {
            let [m0, m1] = table.encode();
            [
                [SELECT_ROWS, IDX, count, bound, j0, cols, STAGE, flags],
                m0,
                m1,
            ]
        };
        let mut l1 = std::collections::HashMap::<u32, (u32, u32)>::new();
        let mut reads = 0;
        expand_reads(&rec(count, bound, flags), l1_of(&values), |e| {
            assert_eq!((e[0], e[5]), (op::READ, 16 * bytes * size));
            assert_eq!(e[3] % 64, e[4] % 64, "{e:x?}");
            for b in 0..e[5] {
                assert!(l1.insert(e[4] + b, (e[1], e[3] + b)).is_none());
            }
            reads += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(reads, count * cols * 2);
        for (r, j, c) in (0..count * size)
            .flat_map(|r| (0..cols).flat_map(move |j| (0..32).map(move |c| (r, j, c))))
        {
            let v = values[(r / size) as usize] * size + r % size;
            let slot = if half == 1 { BF16_TILE_SLOT } else { TILE_SLOT };
            let (ch, off) = table.tile_in(v / 32, j0 + j, slot).unwrap();
            let at = |row: u32| {
                TILE_DATA as u32 + bytes * crate::dm::face_index(row as usize, c as usize) as u32
            };
            let to = STAGE + j * TILE_SLOT as u32 + at(r);
            assert_eq!(
                l1.get(&to),
                Some(&(ch, off + at(v % 32))),
                "{size}: {r} {j} {c}"
            );
        }
        let refused = |rec: [[u32; 8]; 3]| {
            expand_reads(&rec, l1_of(&values), |_| panic!("a read")).unwrap_err()
        };
        use crate::dm::error::{DOMAIN, LENGTH, RANGE};
        assert_eq!(refused(rec(count + 1, bound, flags)), LENGTH);
        assert_eq!(refused(rec(0, bound, flags)), LENGTH);
        assert_eq!(refused(rec(count, u32::MAX, flags)), LENGTH);
        assert_eq!(
            refused(rec(count, *values.iter().max().unwrap(), flags)),
            DOMAIN
        );
        for bad in [5 << 4, flags | 1 << 8, flags | SELECT_ROWS_DENSE, flags ^ 1] {
            assert_eq!(refused(rec(1, bound, bad)), RANGE, "{bad:#x}");
        }
    }
}

/// An index at or past `bound`, or a negative one, is `DOMAIN` before a
/// single read is issued -- whichever position it is in -- and the last
/// row is the last that passes. The host's `expand` reads every index as 0
/// and still checks the geometry.
#[test]
fn select_rows_refuses_an_index_out_of_range_before_any_read() {
    let table = t(4, 3);
    for (values, ok) in [
        ([0u32, 99, 5], true),
        ([0, 100, 5], false),
        ([0, 1, 100], false),
        ([u32::MAX, 1, 2], false),
        ([1, 2, 0x8000_0000], false),
    ] {
        let rec = select(table, 100, values.len() as u32, 0, 3);
        let mut issued = 0;
        let got = expand_reads(&rec, l1_of(&values), |_| {
            issued += 1;
            Ok(())
        });
        if ok {
            assert_eq!((got, issued), (Ok(()), 3 * 3 * 2), "{values:?}");
        } else {
            assert_eq!(
                (got, issued),
                (Err(crate::dm::error::DOMAIN), 0),
                "{values:?}"
            );
        }
    }
    let rec = select(table, 100, 4, 0, 3);
    let mut issued = 0;
    expand(&rec, |_| {
        issued += 1;
        Ok(())
    })
    .unwrap();
    assert_eq!(issued, 4 * 3 * 2);
}

#[test]
fn select_rows_refuses_what_it_should() {
    use crate::dm::error::{DIRECTION, LENGTH, RANGE};
    let table = t(3, 4);
    let ok = select(table, 64, 3, 1, 3);
    let run = |rec: &[[u32; 8]]| expand_reads(rec, |_| 0, |_| Ok(()));
    assert_eq!(run(&ok), Ok(()));
    // The writer's code does not hold it.
    assert_eq!(expand_writes(&ok, |_| 0, |_| Ok(())), Err(DIRECTION));
    assert_eq!(direction(SELECT_ROWS), Some(Direction::Read));
    assert_eq!(len(SELECT_ROWS), 3);
    for (word, value, want) in [
        (2, 0, LENGTH),       // no indices
        (2, 33, LENGTH),      // more than a tile of them
        (3, 0, LENGTH),       // no rows
        (3, 1 << 31, LENGTH), // more than an I32 names
        (5, 0, LENGTH),       // no tile columns
        (4, 2, RANGE),        // columns 2..5 of 4
        (5, 4, RANGE),        // columns 1..5 of 4
        (7, 1, RANGE),        // packed BF16 is not implemented
        (7, 8, RANGE),        // an unknown flag
    ] {
        let mut bad = ok;
        bad[0][word] = value;
        assert_eq!(run(&bad), Err(want), "word {word} = {value:#x}");
    }
    // A table so tall and wide that a tile number could pass a `u32`.
    let wide = TensorRef {
        ct: 1 << 16,
        ..t(3, 1)
    };
    let mut huge = select(wide, i32::MAX as u32, 3, 0, 3);
    assert_eq!(run(&huge), Err(RANGE));
    huge[0][3] = 1 << 10; // 32 tile rows of 65,536 tiles do fit
    assert_eq!(run(&huge), Ok(()));
    // No table: its channel count is zero.
    let mut none = ok;
    none[1][0] = 0;
    assert_eq!(run(&none), Err(RANGE));
}
