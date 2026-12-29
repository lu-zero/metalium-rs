//! `GATHER_INDEXED`.

use super::*;

/// `gather` (a [`b_gather`]) as a [`GATHER_INDEXED`] of index `r` at [`IDX`] over `block`-tile
/// blocks of `bound`, in `mode`.
fn indexed(gather: &[[u32; 8]], r: u32, block: u32, bound: u32, mode: u32) -> Vec<[u32; 8]> {
    let mut rec = gather.to_vec();
    rec[0][0] = GATHER_INDEXED;
    rec.push([IDX, r, block, bound, mode, 0, 0, 0]);
    rec
}

fn reads_with(rec: &[[u32; 8]], ids: &[u32]) -> Result<Vec<[u32; 8]>, u32> {
    let mut reads = Vec::new();
    expand_reads(rec, l1_of(ids), |e| {
        reads.push(e);
        Ok(())
    })?;
    Ok(reads)
}

/// Columns: the reads of a [`GATHER`] whose `j0` is moved by the index's blocks, for each
/// index and each place of the record in its block, `B` interleaved and laid by column (read
/// by column into L1, in spans).
#[test]
fn an_indexed_gather_reads_the_chosen_block_s_columns() {
    let (block, bound) = (3, 5);
    let interleaved = t(4, block * bound);
    let laid = by_column(4, block * bound, 2, 0);
    for b in [interleaved, laid] {
        for (j0, cols) in [(0, 3), (1, 2), (2, 1), (0, 1)] {
            let gather = b_gather(0, 2, j0, cols, &b, false);
            let mut gather_l1 = gather.clone();
            if b.col_tiles != 0 {
                gather_l1[3][4] |= REF_L1_BY_COLUMN;
            }
            for r in [0u32, 5, 17, 31] {
                for v in 0..bound {
                    let mut ids = vec![bound - 1; 32];
                    ids[r as usize] = v;
                    let rec = indexed(&gather_l1, r, block, bound, GATHER_INDEXED_COLUMNS);
                    let mut moved = gather_l1.clone();
                    moved[0][6] = v * block + j0;
                    assert_eq!(
                        reads_with(&rec, &ids),
                        expanded_reads(&moved),
                        "{b:?}: columns {j0}+{cols}, index {r} = {v}"
                    );
                    assert!(!reads_with(&rec, &ids).unwrap().is_empty());
                }
            }
        }
    }
}

/// Rows: the reads of a [`GATHER`] whose `B` starts `v block` tile rows down.
#[test]
fn an_indexed_gather_reads_the_chosen_block_s_rows() {
    let (block, bound, ct) = (4, 6, 3);
    for (k_first, kt) in [(0, 4), (1, 3), (2, 2), (3, 1)] {
        for b in [t(2, ct), by_column(3, ct, block * bound, 0)] {
            let mut b = b;
            b.first = k_first * ct;
            let gather = b_gather(0, kt, 1, 2, &b, false);
            for v in 0..bound {
                let mut ids = vec![0; 32];
                ids[9] = v;
                let rec = indexed(&gather, 9, block, bound, GATHER_INDEXED_ROWS);
                let mut moved_b = b;
                moved_b.first = (v * block + k_first) * ct;
                let moved = b_gather(0, kt, 1, 2, &moved_b, false);
                assert_eq!(
                    reads_with(&rec, &ids),
                    expanded_reads(&moved),
                    "{b:?}: K from {k_first} for {kt}, index {v}"
                );
            }
        }
    }
}

/// Rows, `B` transposed by the unpacker (attention's keys, `[positions, head_dim]`: op(B)'s
/// columns are its tile rows): the reads of a [`GATHER`] whose `B` starts `v block` tile rows
/// down, for each index and each place of the record's columns in its block.
#[test]
fn an_indexed_gather_reads_the_chosen_block_s_rows_of_a_transposed_b() {
    let (block, bound, ct) = (4u32, 5u32, 2u32);
    let flags = 2 | GATHER_B_UNPACK_TRANSPOSE;
    for (j0, cols) in [(0, 4), (1, 3), (2, 2), (3, 1), (0, 1)] {
        let b = t(2, ct);
        let gather = b_gather(flags, ct, j0, cols, &b, false);
        for v in 0..bound {
            let mut ids = vec![0; 32];
            ids[7] = v;
            let rec = indexed(&gather, 7, block, bound, GATHER_INDEXED_ROWS);
            let mut moved_b = b;
            moved_b.first = v * block * ct;
            let moved = b_gather(flags, ct, j0, cols, &moved_b, false);
            let got = reads_with(&rec, &ids);
            assert_eq!(
                got,
                expanded_reads(&moved),
                "columns {j0}+{cols}, index {v}"
            );
            assert!(!got.unwrap().is_empty());
        }
    }
}

/// Skipped blocks (`docs/guide/mixture-of-experts.md`): with `skip` in word 5, an index below it
/// reads as without it, and one at or past it -- `bound` and past too -- reads nothing at all,
/// neither `A` nor `B` (streamed, by column or not), in both modes; its geometry is still
/// checked (a record past its block refused whatever the index). Without `skip` an index at
/// `bound` is still refused.
#[test]
fn an_indexed_gather_reads_nothing_for_a_skipped_block() {
    use super::super::error::{DOMAIN, RANGE};
    let (block, bound) = (3, 5);
    let cases = [
        (
            GATHER_INDEXED_COLUMNS,
            b_gather(0, 2, 1, 2, &t(4, block * bound), false),
        ),
        (
            GATHER_INDEXED_COLUMNS,
            b_gather(GATHER_STREAM, 2, 0, 3, &t(4, block * bound), false),
        ),
        (GATHER_INDEXED_ROWS, b_gather(0, 2, 1, 2, &t(2, 3), false)),
        (
            GATHER_INDEXED_ROWS,
            b_gather(0, 3, 0, 3, &by_column(3, 3, block * bound, 0), false),
        ),
    ];
    for (mode, gather) in cases {
        for skip in 1..=bound {
            for v in [0, 1, skip - 1, skip, bound - 1, bound, bound + 7, u32::MAX] {
                let mut ids = vec![0; 32];
                ids[7] = v;
                let mut rec = indexed(&gather, 7, block, bound, mode);
                let plain = reads_with(&rec, &ids);
                rec[5][5] = skip;
                let got = reads_with(&rec, &ids);
                if v >= skip {
                    assert_eq!(got, Ok(Vec::new()), "mode {mode}, skip {skip}, index {v}");
                } else {
                    assert_eq!(got, plain, "mode {mode}, skip {skip}, index {v}");
                    assert!(!got.unwrap().is_empty());
                }
            }
        }
        let rec = indexed(&gather, 7, block, bound, mode);
        let mut ids = vec![0; 32];
        ids[7] = bound;
        assert_eq!(
            reads_with(&rec, &ids),
            Err(DOMAIN),
            "no skip, index {bound}"
        );
    }
    // The geometry is checked for a skipped block too: columns 1..4 of a 3-column block.
    let mut over = indexed(
        &b_gather(0, 2, 1, 3, &t(4, block * bound), false),
        7,
        block,
        bound,
        GATHER_INDEXED_COLUMNS,
    );
    over[5][5] = 1;
    let mut ids = vec![0; 32];
    ids[7] = 4;
    assert_eq!(reads_with(&over, &ids), Err(RANGE));
}

/// The host's expansion has no L1: it reads the index as 0, so it checks the geometry.
#[test]
fn the_host_reads_an_indexed_gather_s_index_as_zero() {
    let gather = b_gather(0, 2, 1, 2, &t(2, 12), false);
    let rec = indexed(&gather, 3, 4, 3, GATHER_INDEXED_COLUMNS);
    let mut first = gather.clone();
    first[0][6] = 1;
    let mut host = Vec::new();
    expand(&rec, |e| {
        host.push(e);
        Ok(())
    })
    .unwrap();
    assert_eq!(Ok(host), expanded_reads(&first));
}

/// Every refusal before any read: an index at or past `bound` (a negative one is a large
/// `u32`), a record past its block or its moved block past `B`, a transposed, resident or
/// prefetched `B`, an unknown mode, stray words, a zero block or bound.
#[test]
fn an_indexed_gather_refuses_what_it_should_before_any_read() {
    use super::super::error::{DOMAIN, LENGTH, RANGE};
    let (block, bound) = (3, 4);
    let b = t(2, block * bound);
    let gather = b_gather(0, 2, 0, 3, &b, false);
    let ok = indexed(&gather, 2, block, bound, GATHER_INDEXED_COLUMNS);
    let with = |v: u32| {
        let mut ids = vec![0; 32];
        ids[2] = v;
        ids
    };
    let refused = |rec: &[[u32; 8]], ids: &[u32]| {
        let mut n = 0;
        let r = expand_reads(rec, l1_of(ids), |_| {
            n += 1;
            Ok(())
        });
        assert_eq!(n, 0, "nothing read before the refusal");
        r.unwrap_err()
    };
    assert!(reads_with(&ok, &with(bound - 1)).is_ok());
    assert_eq!(refused(&ok, &with(bound)), DOMAIN);
    assert_eq!(refused(&ok, &with(u32::MAX)), DOMAIN);
    assert_eq!(refused(&ok, &with(-5i32 as u32)), DOMAIN);
    // Past the block: columns 1..4 of a 3-column block; and a block moved past `B`'s columns.
    let over = indexed(&b_gather(0, 2, 1, 3, &b, false), 2, block, bound, 0);
    assert_eq!(refused(&over, &with(0)), RANGE);
    let short = indexed(&b_gather(0, 2, 0, 3, &t(2, 8), false), 2, block, bound, 0);
    assert!(reads_with(&short, &with(1)).is_ok());
    assert_eq!(refused(&short, &with(2)), RANGE);
    // Rows past the block: `K` of 2 from row 2 of a 3-row block.
    let mut deep = b;
    deep.first = 2 * deep.ct;
    let rows = indexed(&b_gather(0, 2, 0, 1, &deep, false), 2, block, bound, 1);
    assert_eq!(refused(&rows, &with(0)), RANGE);
    // `B` transposed, resident or prefetched.
    for flag in [2, GATHER_B_RESIDENT, GATHER_PREFETCH] {
        let rec = indexed(&b_gather(flag, 2, 0, 3, &b, false), 2, block, bound, 0);
        assert_eq!(refused(&rec, &with(0)), RANGE, "flag {flag:#x}");
    }
    // Transposed: only with the unpacker's transpose and moved by rows, its columns (`B`'s
    // tile rows) inside one block.
    let keys = t(2, 2);
    let unpacked = 2 | GATHER_B_UNPACK_TRANSPOSE;
    let fine = indexed(
        &b_gather(unpacked, 2, 0, 3, &keys, false),
        2,
        block,
        bound,
        1,
    );
    assert!(reads_with(&fine, &with(bound - 1)).is_ok());
    assert_eq!(refused(&fine, &with(bound)), DOMAIN);
    let moved = indexed(&b_gather(2, 2, 0, 3, &keys, false), 2, block, bound, 1);
    assert_eq!(refused(&moved, &with(0)), RANGE, "transposed by the mover");
    let by_cols = indexed(
        &b_gather(unpacked, 2, 0, 3, &keys, false),
        2,
        block,
        bound,
        0,
    );
    assert_eq!(
        refused(&by_cols, &with(0)),
        RANGE,
        "transposed, moved by columns"
    );
    let past = indexed(
        &b_gather(unpacked, 2, 1, 3, &keys, false),
        2,
        block,
        bound,
        1,
    );
    assert_eq!(
        refused(&past, &with(0)),
        RANGE,
        "columns 1..4 of a 3-row block"
    );
    let mut odd = ok.clone();
    odd[5][4] = 2;
    assert_eq!(refused(&odd, &with(0)), RANGE);
    for w in 6..8 {
        let mut stray = ok.clone();
        stray[5][w] = 1;
        assert_eq!(refused(&stray, &with(0)), RANGE, "word {w}");
    }
    // A skip past `bound`.
    let mut skip_past = ok.clone();
    skip_past[5][5] = bound + 1;
    assert_eq!(refused(&skip_past, &with(0)), RANGE, "skip past bound");
    let mut far = ok.clone();
    far[5][1] = 32;
    assert_eq!(refused(&far, &with(0)), RANGE);
    for (w, v) in [(2, 0), (3, 0), (2, MAX_EXTENT + 1)] {
        let mut zero = ok.clone();
        zero[5][w] = v;
        assert_eq!(refused(&zero, &with(0)), LENGTH, "word {w} = {v}");
    }
    assert_eq!(len(GATHER_INDEXED), 6);
    assert_eq!(direction(GATHER_INDEXED), Some(Direction::Read));
    // Unresolved, the sink's expansion refuses it: its caller resolves it first.
    struct Nothing;
    impl Sink for Nothing {
        fn entry(&mut self, _: [u32; 8]) -> Result<(), u32> {
            panic!("nothing is read")
        }
    }
    assert_eq!(
        expand_reads_into(&ok, l1_of(&with(0)), &mut Nothing),
        Err(super::super::error::OP)
    );
    assert_eq!(
        expand_writes(&ok, |_| 0, |_| Ok(())),
        Err(super::super::error::DIRECTION)
    );
}
