use super::*;

/// The writes a `SCATTER_ROWS` of distinct `values` must make, from the
/// face layout (`face_index`) and `TensorRef::tile`, independently of
/// `expand`'s arithmetic: staged row `r`'s two face-rows of each tile
/// column to row `values[r]`'s, the ports rotating.
fn scattered(x: &TensorRef, values: &[u32], j0: u32, cols: u32) -> Vec<[u32; 8]> {
    let mut want = Vec::new();
    for (r, &v) in values.iter().enumerate() {
        for j in 0..cols {
            let (ch, off) = x.tile(v / 32, j0 + j).unwrap();
            for h in 0..2usize {
                let to = off as u64
                    + TILE_DATA
                    + 4 * crate::dm::face_index((v % 32) as usize, 16 * h) as u64;
                let from = STAGE as u64
                    + j as u64 * TILE_SLOT
                    + TILE_DATA
                    + 4 * crate::dm::face_index(r, 16 * h) as u64;
                let n = want.len() as u32;
                want.push([op::WRITE, ch, n % PORTS, to as u32, from as u32, 64, 0, 0]);
            }
        }
    }
    want
}

/// Each index's staged row goes to its two face-rows of every tile column
/// of the destination -- across a channel wrap mid-row, a view that starts
/// mid-grid, the first and last rows, and a row either side of a tile --
/// with the indices in a row of their tile or in a column of it.
#[test]
fn scatter_rows_writes_the_face_rows_of_each_index() {
    let mut x = t(3, 5);
    x.first = 2;
    let bound = 100;
    let values = [
        0u32, 99, 31, 32, 33, 5, 64, 17, 16, 63, 95, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14,
        15, 18, 19, 20, 21, 22, 23, 24,
    ];
    let (j0, cols) = (1u32, 3u32);
    let want = scattered(&x, &values, j0, cols);
    for (flags, l1) in [
        (
            0,
            std::boxed::Box::new(l1_of(&values)) as std::boxed::Box<dyn FnMut(u32) -> u32>,
        ),
        (
            SCATTER_ROWS_COLUMN,
            std::boxed::Box::new(l1_column_of(&values)),
        ),
    ] {
        let rec = scatter(x, bound, values.len() as u32, j0, cols, flags);
        let mut got = Vec::new();
        expand_writes(&rec, l1, |e| {
            got.push(e);
            Ok(())
        })
        .unwrap();
        assert_eq!(got, want, "flags {flags}");
        // What a GDDR write needs: congruent mod 16 (and these mod 64).
        for e in &got {
            assert_eq!(e[3] % 64, e[4] % 64);
        }
    }
}

/// A BF16 tensor's rows (roadmap W1, a BF16 KV cache's write): the expansion's writes, run
/// against an L1 and a GDDR of bytes, put every datum of each staged row in its destination
/// row, bit for bit, where the face layout (`face_index`) says, independently of `expand`'s
/// arithmetic, and write nothing else. Every write is 32 bytes, congruent mod 16 (what a
/// write needs); rows of both parities are written straight. A BF16 flag on an FP32 tensor,
/// and an FP32 record on a BF16 one, are refused.
#[test]
fn scatter_rows_writes_bf16_rows_whole() {
    let mut x = t(3, 5);
    x.first = 2;
    x.slot = BF16_TILE_SLOT as u32;
    let bound = 100;
    let values = [0u32, 99, 31, 32, 33, 5, 64, 17, 16, 63, 95, 1, 2, 3, 4, 6];
    let (j0, cols, count) = (1u32, 3u32, values.len() as u32);
    let rec = scatter(x, bound, count, j0, cols, SCATTER_ROWS_BF16);
    let mut got = Vec::new();
    expand_writes(&rec, l1_of(&values), |e| {
        got.push(e);
        Ok(())
    })
    .unwrap();
    assert_eq!(got.len() as u32, count * cols * 2);
    let staged = |at: u32| (at.wrapping_mul(2_654_435_761) >> 11) as u8;
    let mut gddr = std::collections::HashMap::<(u32, u32), u8>::new();
    let mut parities = [0; 2];
    for e in &got {
        assert_eq!(e[0], op::WRITE);
        assert_eq!((e[5], e[3] % 16), (32, e[4] % 16), "{e:x?}");
        parities[usize::from((e[3] ^ e[4]) % 64 != 0)] += 1;
        for b in 0..32 {
            assert!(gddr.insert((e[1], e[3] + b), staged(e[4] + b)).is_none());
        }
    }
    assert!(parities[0] > 0 && parities[1] > 0, "{parities:?}");
    for (r, &v) in values.iter().enumerate() {
        for j in 0..cols {
            let (ch, off) = x.tile_in(v / 32, j0 + j, BF16_TILE_SLOT).unwrap();
            for c in 0..32 {
                let to =
                    off + TILE_DATA as u32 + 2 * crate::dm::face_index((v % 32) as usize, c) as u32;
                let from = STAGE
                    + j * TILE_SLOT as u32
                    + TILE_DATA as u32
                    + 2 * crate::dm::face_index(r, c) as u32;
                for b in 0..2 {
                    assert_eq!(gddr[&(ch, to + b)], staged(from + b), "row {v} column {c}");
                }
            }
        }
    }
    // The flag and the tensor's slots agree, or nothing is written.
    let mut fp32 = x;
    fp32.slot = 0;
    for rec in [
        scatter(fp32, bound, count, j0, cols, SCATTER_ROWS_BF16),
        scatter(x, bound, count, j0, cols, 0),
    ] {
        assert_eq!(
            expand_writes(&rec, l1_of(&values), |_| Ok(())),
            Err(crate::dm::error::RANGE)
        );
    }
}

/// When indices repeat, only the last of them is written -- its staged
/// row, not an earlier one's -- whichever positions they are in.
#[test]
fn scatter_rows_writes_a_repeated_row_once_from_its_last_index() {
    let x = t(2, 2);
    let values = [5u32, 7, 5, 9, 7, 7, 40];
    let rec = scatter(x, 64, values.len() as u32, 0, 2, 0);
    let mut got = Vec::new();
    expand_writes(&rec, l1_of(&values), |e| {
        got.push(e);
        Ok(())
    })
    .unwrap();
    // The staged rows written: 2 (row 5), 3 (row 9), 5 (row 7), 6 (row 40).
    let mut want = Vec::new();
    for (r, v) in [(2usize, 5u32), (3, 9), (5, 7), (6, 40)] {
        for j in 0..2 {
            let (ch, off) = x.tile(v / 32, j).unwrap();
            for h in 0..2usize {
                let to = off as u64
                    + TILE_DATA
                    + 4 * crate::dm::face_index((v % 32) as usize, 16 * h) as u64;
                let from = STAGE as u64
                    + j as u64 * TILE_SLOT
                    + TILE_DATA
                    + 4 * crate::dm::face_index(r, 16 * h) as u64;
                want.push((ch, to as u32, from as u32));
            }
        }
    }
    let got: Vec<_> = got.iter().map(|e| (e[1], e[3], e[4])).collect();
    assert_eq!(got, want);
}

/// Records that split one batch's indices into ranges make, between them,
/// exactly the writes of one record over them all, each once: a repeated
/// row only from its last index, whichever range that is in. A range that
/// is empty, reversed or past 32 is refused.
#[test]
fn scatter_rows_ranges_split_one_records_writes() {
    let x = t(2, 3);
    let values = [5u32, 7, 5, 9, 7, 7, 40, 3, 9, 12, 5];
    let n = values.len() as u32;
    let writes = |flags: u32| {
        let rec = scatter(x, 64, n, 1, 2, flags);
        let mut got = Vec::new();
        expand_writes(&rec, l1_of(&values), |e| {
            got.push(e);
            Ok(())
        })
        .map(|()| got)
    };
    let whole = writes(0).unwrap();
    for cuts in [&[0u32, 11][..], &[0, 3, 11], &[0, 1, 6, 9, 11], &[0, 4, 32]] {
        let mut split = Vec::new();
        for w in cuts.windows(2) {
            split.extend(writes(scatter_rows_range(w[0]..w[1])).unwrap());
        }
        let addresses = |v: &[[u32; 8]]| {
            let mut a: Vec<_> = v.iter().map(|e| (e[1], e[3], e[4])).collect();
            a.sort_unstable();
            a
        };
        assert_eq!(addresses(&split), addresses(&whole), "{cuts:?}");
        let mut to: Vec<_> = split.iter().map(|e| (e[1], e[3])).collect();
        to.sort_unstable();
        to.dedup();
        assert_eq!(to.len(), split.len(), "{cuts:?}: an address written twice");
    }
    for bad in [(3, 3), (5, 2), (0, 33), (40, 41)] {
        assert_eq!(
            writes(bad.0 << 8 | bad.1 << 16),
            Err(crate::dm::error::RANGE),
            "{bad:?}"
        );
    }
}

/// What a `SCATTER_ROWS` of distinct `values` must leave in GDDR, datum by datum, from the
/// face layout (`face_index`) and `TensorRef::tile_in` alone: each staged row's datums of
/// every tile column at its index's row. `writes`, run against an L1 of patterned bytes and
/// a GDDR of bytes, must put exactly those bytes there, write nothing else, and write no
/// address twice. An `Err` names the first datum that differs.
fn check_scatter_bytes(
    x: &TensorRef,
    values: &[u32],
    j0: u32,
    cols: u32,
    writes: &[[u32; 8]],
) -> Result<(), std::string::String> {
    let (elem, slot) = match x.slot {
        0 => (4u32, TILE_SLOT),
        s => (2, s as u64),
    };
    let staged = |at: u32| (at.wrapping_mul(2_654_435_761) >> 11) as u8;
    let mut gddr = std::collections::HashMap::<(u32, u32), u8>::new();
    for e in writes {
        if e[0] != op::WRITE || e[3] % 16 != e[4] % 16 {
            return Err(std::format!("not a congruent write: {e:x?}"));
        }
        for b in 0..e[5] {
            if gddr.insert((e[1], e[3] + b), staged(e[4] + b)).is_some() {
                return Err(std::format!("{:x?} written twice", (e[1], e[3] + b)));
            }
        }
    }
    let mut want = 0;
    for (r, &v) in values.iter().enumerate() {
        for j in 0..cols {
            let (ch, off) = x.tile_in(v / 32, j0 + j, slot).unwrap();
            for c in 0..32 {
                let to = off
                    + TILE_DATA as u32
                    + elem * crate::dm::face_index((v % 32) as usize, c) as u32;
                let from = STAGE
                    + j * TILE_SLOT as u32
                    + TILE_DATA as u32
                    + elem * crate::dm::face_index(r, c) as u32;
                for b in 0..elem {
                    want += 1;
                    if gddr.get(&(ch, to + b)) != Some(&staged(from + b)) {
                        return Err(std::format!("row {v} tile column {j} datum {c}"));
                    }
                }
            }
        }
    }
    match gddr.len() == want {
        true => Ok(()),
        false => Err(std::format!("{} bytes written, {want} wanted", gddr.len())),
    }
}

/// A whole tile row (roadmap W2, a prefill chunk's cache write): 32 consecutive indices
/// from a multiple of 32 are one write of each tile column's data, FP32 or BF16, across a
/// channel wrap and from a view that starts mid-grid, and leave GDDR exactly as the face-row
/// writes would. Indices that are not such a row -- misaligned, 31 of them, a gap, out of
/// order, or a range short of all 32 -- keep the face-row writes, with the same bytes.
#[test]
fn scatter_rows_writes_a_whole_tile_row_as_tiles() {
    let (bound, j0, cols) = (128u32, 1u32, 4u32);
    let run = |x: TensorRef, values: &[u32], flags: u32| {
        let mut got = Vec::new();
        expand_writes(
            &scatter(x, bound, values.len() as u32, j0, cols, flags),
            l1_of(values),
            |e| {
                got.push(e);
                Ok(())
            },
        )
        .unwrap();
        got
    };
    let from = |v0: u32, n: u32| (v0..v0 + n).collect::<Vec<_>>();
    let mut gap = from(32, 32);
    gap[31] = 0;
    let mut swapped = from(64, 32);
    swapped.swap(3, 4);
    for (half, data) in [(false, 4096), (true, 2048)] {
        let mut x = t(3, 6);
        x.first = 2;
        let flag = if half {
            x.slot = BF16_TILE_SLOT as u32;
            SCATTER_ROWS_BF16
        } else {
            0
        };
        for v0 in [0u32, 32, 64, 96] {
            let values = from(v0, 32);
            for flags in [flag, flag | scatter_rows_range(0..32)] {
                let got = run(x, &values, flags);
                assert_eq!(got.len() as u32, cols, "{v0} {flags:#x}");
                assert!(got.iter().all(|e| e[5] == data), "{got:x?}");
                check_scatter_bytes(&x, &values, j0, cols, &got).unwrap();
            }
        }
        for values in [
            from(36, 32),
            from(48, 32),
            from(32, 31),
            gap.clone(),
            swapped.clone(),
        ] {
            let got = run(x, &values, flag);
            assert_eq!(got.len(), values.len() * cols as usize * 2, "{values:?}");
            check_scatter_bytes(&x, &values, j0, cols, &got).unwrap();
        }
        // A batch split between records keeps its face-rows, and the parts make the whole.
        let values = from(32, 32);
        let mut split = run(x, &values, flag | scatter_rows_range(0..16));
        split.extend(run(x, &values, flag | scatter_rows_range(16..32)));
        assert_eq!(split.len(), 32 * cols as usize * 2);
        check_scatter_bytes(&x, &values, j0, cols, &split).unwrap();
        // The check sees a tile write in the wrong place: misaligned indices written as
        // tile row 36 / 32 is the negative control.
        let values = from(36, 32);
        let wrong: Vec<_> = (0..cols)
            .map(|j| {
                let slot = if half { BF16_TILE_SLOT } else { TILE_SLOT };
                let (ch, off) = x.tile_in(1, j0 + j, slot).unwrap();
                let from = STAGE + j * TILE_SLOT as u32 + TILE_DATA as u32;
                [op::WRITE, ch, 0, off + TILE_DATA as u32, from, data, 0, 0]
            })
            .collect();
        assert!(check_scatter_bytes(&x, &values, j0, cols, &wrong).is_err());
    }
}

/// An index at or past `bound`, or a negative one, is `DOMAIN` before a
/// single write is issued, wherever it is; the host's `expand` reads
/// every index as 0 (one row, written once) and checks the geometry.
#[test]
fn scatter_rows_refuses_an_index_out_of_range_before_any_write() {
    let x = t(4, 3);
    for (values, ok) in [
        ([0u32, 99, 5], true),
        ([0, 100, 5], false),
        ([0, 1, 100], false),
        ([u32::MAX, 1, 2], false),
        ([1, 2, 0x8000_0000], false),
    ] {
        let rec = scatter(x, 100, values.len() as u32, 0, 3, 0);
        let mut issued = 0;
        let got = expand_writes(&rec, l1_of(&values), |_| {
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
    let rec = scatter(x, 100, 4, 0, 3, SCATTER_ROWS_COLUMN);
    let mut issued = 0;
    expand(&rec, |_| {
        issued += 1;
        Ok(())
    })
    .unwrap();
    assert_eq!(issued, 3 * 2);
}

#[test]
fn scatter_rows_refuses_what_it_should() {
    use crate::dm::error::{DIRECTION, LENGTH, RANGE};
    let x = t(3, 4);
    let ok = scatter(x, 64, 3, 1, 3, 0);
    let run = |rec: &[[u32; 8]]| expand_writes(rec, |_| 0, |_| Ok(()));
    assert_eq!(run(&ok), Ok(()));
    // The reader's code does not hold it, nor does its mover run it.
    assert_eq!(expand_reads(&ok, |_| 0, |_| Ok(())), Err(DIRECTION));
    assert_eq!(direction(SCATTER_ROWS), Some(Direction::Write));
    assert_eq!(len(SCATTER_ROWS), 3);
    assert!(crate::dm::Mover::NC.permits(SCATTER_ROWS));
    assert!(!crate::dm::Mover::B.permits(SCATTER_ROWS));
    for (word, value, want) in [
        (2, 0, LENGTH),       // no indices
        (2, 33, LENGTH),      // more than a tile of them
        (3, 0, LENGTH),       // no rows
        (3, 1 << 31, LENGTH), // more than an I32 names
        (5, 0, LENGTH),       // no tile columns
        (4, 2, RANGE),        // columns 2..5 of 4
        (5, 4, RANGE),        // columns 1..5 of 4
        (7, 1, RANGE),        // 16-bit datums are not implemented
        (7, 8, RANGE),        // an unknown flag
    ] {
        let mut bad = ok;
        bad[0][word] = value;
        assert_eq!(run(&bad), Err(want), "word {word} = {value:#x}");
    }
    let wide = TensorRef {
        ct: 1 << 16,
        ..t(3, 1)
    };
    assert_eq!(run(&scatter(wide, i32::MAX as u32, 3, 0, 3, 0)), Err(RANGE));
    let mut none = ok;
    none[1][0] = 0;
    assert_eq!(run(&none), Err(RANGE));
}
