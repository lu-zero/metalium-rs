//! What BFP8 tiles hold of values, by the host's own packer and the documented decoding: the oracle
//! of a product packed BFP8 and of an op that reads one. It shares nothing with the kernels.

use tt_isa::format::TileFormat;
use tt_isa::tile::bfp8_to_bf16;
use tt_layout::bfp::{pack_tiles, BfpFormat};

/// `v`, `[rows, cols]`, each value as a BFP8 tile gives it back.
pub fn round_trip(v: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let image = TileFormat::BFP8.image();
    let header = image.header_bytes();
    let bytes = image.total_bytes() - header;
    let ct = cols.div_ceil(32);
    let tiles = rows.div_ceil(32) * ct;
    let mut packed = vec![0u8; tiles * bytes];
    let row = |r: usize| &v[r * cols..(r + 1) * cols];
    let format = BfpFormat::Bfp8;
    pack_tiles(row, rows, cols, 0..tiles, format, &mut packed, bytes);
    let mut out = vec![0f32; rows * cols];
    for (at, x) in out.iter_mut().enumerate() {
        let (r, c) = (at / cols, at % cols);
        let tile = &packed[(r / 32 * ct + c / 32) * bytes..][..bytes];
        let (r, c) = (r % 32, c % 32);
        let datum = (r / 16 * 2 + c / 16) * 256 + r % 16 * 16 + c % 16;
        let exponent = tile[image.exponent_byte_offset(datum).unwrap() - header];
        let bits = tile[image.datum_bit_offset(datum) / 8 - header];
        *x = f32::from_bits(u32::from(bfp8_to_bf16(bits, exponent)) << 16);
    }
    out
}

#[test]
fn a_group_keeps_seven_bits_of_its_largest() {
    let mut v = vec![0f32; 32 * 64];
    v[..4].copy_from_slice(&[1.0, 1.0 / 64.0, 1.0 / 256.0, -0.75]);
    // Another group: its own exponent.
    v[16] = 1.0 / 256.0;
    let got = round_trip(&v, 32, 64);
    assert_eq!(&got[..4], &[1.0, 1.0 / 64.0, 0.0, -0.75]);
    assert_eq!(got[16], 1.0 / 256.0);
    assert_eq!(
        round_trip(&got, 32, 64),
        got,
        "a second trip changes nothing"
    );
}
