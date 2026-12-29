use super::*;
extern crate std;
use std::vec;
use std::vec::Vec;

mod bf16;
mod gather;
mod indexed;
mod poke;
mod scatter_rows;
mod select_rows;

const IDX: u32 = 0x2_0000;
const STAGE: u32 = 0x4_0000;

/// An L1 holding `values` as the index tile at `IDX`: the reader a record
/// is expanded with, which refuses any address but an index word's.
fn l1_of(values: &[u32]) -> impl FnMut(u32) -> u32 {
    let mut words = std::collections::HashMap::new();
    for (r, &v) in values.iter().enumerate() {
        words.insert(IDX + 16 + crate::dm::face_index(0, r) as u32 * 4, v);
    }
    move |at| *words.get(&at).unwrap_or_else(|| panic!("read of {at:#x}"))
}

/// A `SELECT_ROWS` of `count` indices from `bound` rows, tile columns
/// `j0..j0 + cols` of `table`.
fn select(table: TensorRef, bound: u32, count: u32, j0: u32, cols: u32) -> [[u32; 8]; 3] {
    let [m0, m1] = table.encode();
    [[SELECT_ROWS, IDX, count, bound, j0, cols, STAGE, 0], m0, m1]
}

/// An L1 holding `values` as an index tile at `IDX` in column 0 (an
/// `[n, 1]` index tensor's tile), refusing any other address.
fn l1_column_of(values: &[u32]) -> impl FnMut(u32) -> u32 {
    let mut words = std::collections::HashMap::new();
    for (r, &v) in values.iter().enumerate() {
        words.insert(IDX + 16 + crate::dm::face_index(r, 0) as u32 * 4, v);
    }
    move |at| *words.get(&at).unwrap_or_else(|| panic!("read of {at:#x}"))
}

/// A `SCATTER_ROWS` of `count` indices into `bound` rows, tile columns
/// `j0..j0 + cols` of `x`.
fn scatter(x: TensorRef, bound: u32, count: u32, j0: u32, cols: u32, flags: u32) -> [[u32; 8]; 3] {
    let [m0, m1] = x.encode();
    [
        [SCATTER_ROWS, IDX, count, bound, j0, cols, STAGE, flags],
        m0,
        m1,
    ]
}

fn t(n: u8, ct: u32) -> TensorRef {
    let mut r = TensorRef {
        n,
        ct,
        ..Default::default()
    };
    for i in 0..n as usize {
        r.channels[i] = i as u8;
        r.base[i] = 0x1000 * (i as u32 + 1);
    }
    r
}

#[test]
fn a_tensor_ref_round_trips() {
    let mut r = t(8, 25);
    r.first = 7;
    r.channels = [7, 6, 5, 4, 3, 2, 1, 0];
    assert_eq!(TensorRef::decode(r.encode()), Ok(r));
    let mut bad = r.encode();
    bad[0][0] = 9;
    assert!(TensorRef::decode(bad).is_err());
}

#[test]
fn tiles_interleave_over_the_channels() {
    let r = t(3, 4);
    // Tile 5 (row 1, column 1): channel 5 % 3 = 2, slot 5 / 3 = 1.
    assert_eq!(r.tile(1, 1), Ok((2, 0x3000 + TILE_SLOT as u32)));
    assert!(t(0, 4).tile(0, 0).is_err());
}

#[test]
fn records_have_their_lengths_and_refuse_what_they_should() {
    let mut rec = [[0u32; 8]; 3];
    rec[0] = [SCATTER, 0x8_0010, TILE_SLOT as u32, 0, 1, 0, 2, 0];
    [rec[1], rec[2]] = t(1, 2).encode();
    let mut got = [[0u32; 8]; 4];
    let mut n = 0;
    expand(&rec, |e| {
        got[n] = e;
        n += 1;
        Ok(())
    })
    .unwrap();
    assert_eq!(n, 2);
    assert_eq!(got[1][4], 0x8_0010 + TILE_SLOT as u32);
    // A zero extent, a wrong length, and a plain entry are all refused.
    let mut zero = rec;
    zero[0][4] = 0;
    assert_eq!(expand(&zero, |_| Ok(())), Err(crate::dm::error::LENGTH));
    assert_eq!(expand(&rec[..2], |_| Ok(())), Err(crate::dm::error::OP));
    assert_eq!(
        expand(&[[op::READ, 0, 0, 0, 0, 0, 0, 0]], |_| Ok(())),
        Err(crate::dm::error::OP)
    );
    // `emit`'s error stops the expansion.
    assert_eq!(expand(&rec, |_| Err(42)), Err(42));
}
/// A gather of `B` only (`A` resident), `kt` terms of `cols` columns from `j0`, `B` in `b`,
/// marked [`REF_LAID_FOR_READER`] where `laid`.
pub(super) fn b_gather(
    flags: u32,
    kt: u32,
    j0: u32,
    cols: u32,
    b: &TensorRef,
    laid: bool,
) -> Vec<[u32; 8]> {
    let a = TensorRef {
        n: 1,
        ct: 1,
        ..TensorRef::default()
    };
    let (a, mut b) = (a.encode(), b.encode());
    if laid {
        b[0][4] = REF_LAID_FOR_READER;
    }
    let b_at = 0x2_0000;
    Vec::from([
        [
            GATHER,
            flags | GATHER_A_RESIDENT | kt << 8,
            0x8_0000,
            b_at,
            0,
            1,
            j0,
            cols,
        ],
        a[0],
        a[1],
        b[0],
        b[1],
    ])
}

/// Each 64-byte unit a list of reads moves: `(channel, GDDR offset, L1 address)`, sorted.
pub(super) fn units_moved(reads: &[[u32; 8]]) -> Vec<(u32, u32, u32)> {
    let mut out = Vec::new();
    for r in reads {
        assert_eq!(r[0], op::READ, "{r:?}");
        assert_eq!(r[5] % 64, 0, "whole 64-byte units: {r:?}");
        for k in (0..r[5]).step_by(64) {
            out.push((r[1], r[3] + k, r[4] + k));
        }
    }
    out.sort_unstable();
    out
}

/// A tensor laid by column over `n` channels, `ct` columns of `col_tiles` tiles: channel `c`
/// at `0x40_0000 + 0x1_0000 * c`.
pub(super) fn by_column(n: u8, ct: u32, col_tiles: u32, first: u32) -> TensorRef {
    let mut x = TensorRef {
        n,
        first,
        ct,
        col_tiles,
        ..TensorRef::default()
    };
    for c in 0..n as usize {
        (x.channels[c], x.base[c]) = (7 - c as u8, 0x40_0000 + 0x1_0000 * c as u32);
    }
    x
}

pub(super) fn expanded_reads(rec: &[[u32; 8]]) -> Result<Vec<[u32; 8]>, u32> {
    let mut reads = Vec::new();
    expand_reads(
        rec,
        |_| 0,
        |e| {
            reads.push(e);
            Ok(())
        },
    )?;
    Ok(reads)
}
