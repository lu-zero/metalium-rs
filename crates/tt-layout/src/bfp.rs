//! Host block-float packing: the card's packer, bit for bit, so a weight can be put into its
//! stored format on the host and uploaded packed (a quarter to a sixteenth of its F32 bytes)
//! instead of uploaded as F32 and packed on the card.
//!
//! The semantics are the packer's as measured on both cards (`step92_bfp_formats`, against an
//! independent f64 oracle; `step94_bfp_storage` for the resident conversion,
//! `docs/learnings/silicon-operating-notes.md`, "Block-float formats"):
//!
//! - each value is truncated to BF16 (its low 16 bits dropped);
//! - each group of 16 consecutive datums (a face row) shares the largest raw exponent of its
//!   values;
//! - a value's BFP8 magnitude is its 8-bit significand scaled to that exponent, rounded half
//!   away from zero and clamped to 127; BFP4 and BFP2 then keep the magnitude's top bits;
//! - a zero magnitude drops its sign; a zero or subnormal value packs to zero; an exponent-255
//!   value keeps its significand's top bits (`64 + m / 2`, rounded), its group's exponent 255.
//!
//! The arithmetic here is integer shifts, not the oracle's f64 scaling: the gates hold the two
//! (and the card) to the same bytes. Datums are in the tile's order: four 16x16 faces (top left,
//! top right, bottom left, bottom right), each row-major, as `tt_kernels::matmul::tilize_into`
//! lays an F32 tile out.

use tt_isa::format::TileFormat;
use tt_isa::tile::{L1Format, TileImage};

/// Datums in a tile, and in a group sharing one exponent.
const TILE_DATUMS: usize = 1024;
const GROUP: usize = 16;

/// A block-float storage format the host packs.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BfpFormat {
    Bfp8,
    Bfp4,
    Bfp2,
}

impl BfpFormat {
    /// The tile's L1 format.
    pub const fn l1(self) -> L1Format {
        match self {
            BfpFormat::Bfp8 => L1Format::Bfp8,
            BfpFormat::Bfp4 => L1Format::Bfp4,
            BfpFormat::Bfp2 => L1Format::Bfp2,
        }
    }

    /// The image of one tile: header, exponent section, datums.
    pub const fn image(self) -> TileImage {
        TileFormat::new(self.l1()).image()
    }

    const fn width(self) -> u32 {
        match self {
            BfpFormat::Bfp8 => 8,
            BfpFormat::Bfp4 => 4,
            BfpFormat::Bfp2 => 2,
        }
    }
}

/// The BFP8 magnitude (0..=127) of a value of BF16 `bits` in a group whose shared exponent is
/// `shared`, as the packer rounds it.
fn magnitude(bits: u16, shared: u8) -> u8 {
    let exponent = (bits >> 7) & 0xff;
    if exponent == 0 {
        return 0;
    }
    // The value is `s * 2^(e - 134)` with its 8-bit significand `s`; a quantum is
    // `2^(shared - 133)`, so the magnitude is `s / 2^(shared - e + 1)`. An exponent-255 value
    // has `shared` 255 and scales the same way (`64 + m / 2`).
    let significand = 0x80 | u32::from(bits & 0x7f);
    let shift = u32::from(shared) - u32::from(exponent) + 1;
    let rounded = if shift >= 10 {
        0
    } else {
        (significand + (1 << (shift - 1))) >> shift
    };
    rounded.min(127) as u8
}

/// Pack one tile's 1,024 datums, in tile order (`datum(i)` gives datum `i`'s F32 bits), into
/// `out`: the exponent section and the datums of `format`'s image, from the end of its header
/// to its end (`image().total_bytes() - image().header_bytes()` bytes), which is what the card's
/// conversion writes (the header is not). `out` is overwritten whole.
pub fn pack_tile(datum: impl Fn(usize) -> u32, format: BfpFormat, out: &mut [u8]) {
    let image = format.image();
    let header = image.header_bytes();
    assert_eq!(
        out.len(),
        image.total_bytes() - header,
        "a {format:?} tile's exponents and datums"
    );
    out.fill(0);
    let width = format.width();
    let mut bf16 = [0u16; GROUP];
    for group in 0..TILE_DATUMS / GROUP {
        for (k, b) in bf16.iter_mut().enumerate() {
            *b = (datum(group * GROUP + k) >> 16) as u16;
        }
        let shared = bf16
            .iter()
            .map(|b| ((b >> 7) & 0xff) as u8)
            .max()
            .unwrap_or(0);
        let at = image
            .exponent_byte_offset(group * GROUP)
            .expect("a block-float image has an exponent section");
        out[at - header] = shared;
        for (k, &b) in bf16.iter().enumerate() {
            let m = magnitude(b, shared) >> (8 - width);
            if m == 0 {
                continue;
            }
            let sign = ((b >> 15) as u8) << (width - 1);
            let bit = image.datum_bit_offset(group * GROUP + k) - header * 8;
            out[bit / 8] |= (m | sign) << (bit % 8);
        }
    }
}

/// One group of [`pack_tiles`]: its 16 datums, `W` bits each and the first lowest, into `out`, and
/// its shared exponent returned. [`pack_tile`]'s arithmetic without its branches, so a compiler
/// vectorises it.
#[inline(always)]
fn pack_group<const W: u32>(values: &[u32; GROUP], out: &mut [u8]) -> u8 {
    let exponent = |x: u32| ((x >> 23) & 0xff) as i32;
    let shared = values.iter().fold(0, |m, &x| m.max(exponent(x)));
    let mut datums = [0u32; GROUP];
    for (d, &x) in datums.iter_mut().zip(values) {
        let e = exponent(x);
        // At a shift of 10 the 8-bit significand rounds to 0, as at any more.
        let shift = (shared - e + 1).min(10);
        let significand = (0x80 | (x >> 16) & 0x7f) as i32 as f32;
        // `significand / 2^shift`: exact, and a multiple of 2^-10.
        let scaled = significand * f32::from_bits(((127 - shift) as u32) << 23);
        // To the nearest integer, a tie up: 2^-11 more puts a tie above the half and carries no
        // other value past one. Under 2^23 the F32 sum's low bits are the integer.
        let rounded = ((scaled + 1.0 / 2048.0) + 8_388_608.0).to_bits() & 0xff;
        let magnitude = rounded.min(127) >> (8 - W);
        let magnitude = magnitude & u32::from(e != 0).wrapping_neg();
        let sign = (x >> 31) << (W - 1);
        *d = magnitude | sign & u32::from(magnitude != 0).wrapping_neg();
    }
    let per = (8 / W) as usize;
    for (byte, d) in out.iter_mut().zip(datums.chunks_exact(per)) {
        *byte = (0..per).fold(0, |b, k| b | d[k] << (k as u32 * W)) as u8;
    }
    shared as u8
}

/// Pack tiles `tiles` of a `[rows, cols]` matrix of F32 values (`row(r)` is its row `r`, `cols`
/// values; zeros past `rows` and `cols`) into `out`, one tile every `stride` bytes from its start,
/// each as [`pack_tile`] writes it. Tile `t` is tile row `t / ct`, column `t % ct`, with `ct` the
/// matrix's tile columns.
pub fn pack_tiles<'a>(
    row: impl Fn(usize) -> &'a [f32],
    rows: usize,
    cols: usize,
    tiles: std::ops::Range<usize>,
    format: BfpFormat,
    out: &mut [u8],
    stride: usize,
) {
    match format {
        BfpFormat::Bfp8 => pack_tiles_of::<8>(row, rows, cols, tiles, format, out, stride),
        BfpFormat::Bfp4 => pack_tiles_of::<4>(row, rows, cols, tiles, format, out, stride),
        BfpFormat::Bfp2 => pack_tiles_of::<2>(row, rows, cols, tiles, format, out, stride),
    }
}

/// Tiles whose values [`pack_source`] asks its source for at once: 128 KiB of them, a core's own cache.
const STRIP: usize = 32;

/// [`pack_tiles`] of a matrix given by the block ([`crate::source::RowSource`]): the same bytes, with only a strip
/// of its values in memory at a time.
pub fn pack_source(
    source: &(impl crate::source::RowSource + ?Sized),
    tiles: std::ops::Range<usize>,
    format: BfpFormat,
    out: &mut [u8],
    stride: usize,
) {
    let [rows, cols] = source.shape();
    let ct = cols.div_ceil(32).max(1);
    let mut strip = vec![0f32; STRIP * TILE_DATUMS];
    let mut t = tiles.start;
    while t < tiles.end {
        let (i, j) = (t / ct, t % ct);
        let n = STRIP.min(ct - j).min(tiles.end - t);
        let (r, c) = (
            32 * i..(32 * i + 32).min(rows),
            32 * j..(32 * (j + n)).min(cols),
        );
        let (height, width) = (r.len(), c.len());
        source.fill(r, c, &mut strip, width);
        pack_tiles(
            |k| &strip[k * width..][..width],
            height,
            width,
            0..n,
            format,
            &mut out[(t - tiles.start) * stride..],
            stride,
        );
        t += n;
    }
}

/// [`pack_tiles`] in `format`, whose datums are `W` bits.
fn pack_tiles_of<'a, const W: u32>(
    row: impl Fn(usize) -> &'a [f32],
    rows: usize,
    cols: usize,
    tiles: std::ops::Range<usize>,
    format: BfpFormat,
    out: &mut [u8],
    stride: usize,
) {
    let image = format.image();
    let header = image.header_bytes();
    let bytes = image.total_bytes() - header;
    assert!(stride >= bytes, "a slot holds a tile");
    let datums_at = image.datum_bit_offset(0) / 8 - header;
    let group_bytes = GROUP * W as usize / 8;
    let ct = cols.div_ceil(32).max(1);
    for (n, t) in tiles.enumerate() {
        let (i, j) = (t / ct, t % ct);
        let out = &mut out[n * stride..][..bytes];
        out.fill(0);
        let (exponents, datums) = out.split_at_mut(datums_at);
        for r in (0..32).take_while(|r| 32 * i + r < rows) {
            let line = &row(32 * i + r)[..cols];
            for side in 0..2 {
                let Some(from) = line.get(32 * j + GROUP * side..) else {
                    continue;
                };
                let mut values = [0u32; GROUP];
                match from.first_chunk::<GROUP>() {
                    Some(from) => values = from.map(f32::to_bits),
                    None => values
                        .iter_mut()
                        .zip(from)
                        .for_each(|(v, x)| *v = x.to_bits()),
                }
                // Faces are top left, top right, bottom left, bottom right, 16 groups each.
                let group = 16 * (2 * (r / 16) + side) + r % 16;
                let datums = &mut datums[group * group_bytes..][..group_bytes];
                exponents[group] = pack_group::<W>(&values, datums);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A source's tiles are those of its matrix, in every format, at ragged shapes, from any tile on; the
    /// control: other values' differ.
    #[test]
    fn a_source_packs_as_its_matrix() {
        use crate::source::{RowSource, Rows};
        for [rows, cols] in [[32, 32], [70, 1100], [33, 2080], [5, 3]] {
            let values: Vec<f32> = (0..rows * cols)
                .map(|i| {
                    f32::from_bits((i as u32).wrapping_mul(0x9e37_79b9) & 0x83ff_ffff | 0x3c00_0000)
                })
                .collect();
            let source = Rows::new(&values, [rows, cols]);
            assert_eq!(source.values(), values);
            let tiles = rows.div_ceil(32) * cols.div_ceil(32);
            for format in [BfpFormat::Bfp8, BfpFormat::Bfp4, BfpFormat::Bfp2] {
                let bytes = format.image().total_bytes() - format.image().header_bytes();
                let stride = bytes + 16;
                for run in [0..tiles, tiles / 3..tiles, tiles - 1..tiles] {
                    let (mut want, mut got) = (
                        vec![0xa5u8; run.len() * stride],
                        vec![0xa5u8; run.len() * stride],
                    );
                    let row = |r: usize| &values[r * cols..][..cols];
                    pack_tiles(row, rows, cols, run.clone(), format, &mut want, stride);
                    pack_source(&source, run.clone(), format, &mut got, stride);
                    assert!(got == want, "[{rows}, {cols}] {format:?} tiles {run:?}");
                    if rows > 5 {
                        let other: Vec<f32> = values.iter().rev().copied().collect();
                        pack_source(
                            &Rows::new(&other, [rows, cols]),
                            run,
                            format,
                            &mut got,
                            stride,
                        );
                        assert!(got != want);
                    }
                }
            }
        }
    }

    /// `step92_bfp_formats`' independent oracle, with its f64 scaling, over BF16-truncated
    /// values: the bytes the card's packer wrote on both cards.
    fn f64_oracle(values: &[f32], format: BfpFormat) -> Vec<u8> {
        let image = format.image();
        let mut result = vec![0u8; image.total_bytes()];
        for (group, row) in values.chunks_exact(16).enumerate() {
            let exponent = row.iter().map(|v| (v.to_bits() >> 23) as u8).max().unwrap();
            result[image.header_bytes() + group] = exponent;
            let quantum = 2.0f64.powi(exponent as i32 - 127 - 6);
            for (col, value) in row.iter().enumerate() {
                let bits = value.to_bits() & 0xffff0000;
                let scaled = if bits & 0x7f800000 == 0 {
                    0.0
                } else if bits & 0x7f800000 == 0x7f800000 {
                    64.0 + ((bits >> 16) & 127) as f64 / 2.0
                } else {
                    f32::from_bits(bits).abs() as f64 / quantum
                };
                let magnitude = scaled.round().min(127.0) as u8;
                let width = format.width();
                let magnitude = magnitude >> (8 - width);
                let datum = if magnitude == 0 {
                    0
                } else {
                    magnitude | (((bits >> 31) as u8) << (width - 1))
                };
                let at = image.datum_bit_offset(group * 16 + col);
                result[at / 8] |= datum << (at % 8);
            }
        }
        result[image.header_bytes()..].to_vec()
    }

    const FORMATS: [BfpFormat; 3] = [BfpFormat::Bfp8, BfpFormat::Bfp4, BfpFormat::Bfp2];

    fn packed(values: &[f32], format: BfpFormat) -> Vec<u8> {
        let image = format.image();
        let mut out = vec![0xa5; image.total_bytes() - image.header_bytes()];
        pack_tile(|i| values[i].to_bits(), format, &mut out);
        out
    }

    #[test]
    fn step92s_tile_packs_as_the_card_packed_it() {
        // The tile `step92_bfp_formats` packed on both cards: graded magnitudes, then every
        // special alone in a group and all of them together in one.
        let mut values: Vec<f32> = (0..1024)
            .map(|i| {
                ((i % 16) as f32 - 8.0 + if i % 3 == 0 { 65.0 / 1024.0 } else { 0.0 })
                    * 2.0f32.powi((i / 16 % 9) - 4)
            })
            .collect();
        let specials = [
            0u32, 0x80000000, 1, 0x80000001, 0x00010000, 0x80010000, 0x007fffff, 0x807fffff,
            0x00800000, 0x80800000, 0x7f7fffff, 0xff7fffff, 0x7f800000, 0xff800000, 0x7fc12345,
            0xffc12345,
        ];
        for (group, bits) in specials.into_iter().enumerate() {
            values[group * 16..group * 16 + 16].fill(f32::from_bits(bits));
        }
        for (value, bits) in values[256..272].iter_mut().zip(specials) {
            *value = f32::from_bits(bits);
        }
        for format in FORMATS {
            assert_eq!(
                packed(&values, format),
                f64_oracle(&values, format),
                "{format:?}"
            );
        }
    }

    #[test]
    fn random_tiles_pack_as_the_oracle_does() {
        // A xorshift stream of raw bit patterns over every exponent, and of values a few binades
        // apart within each group (where rounding and the shift matter).
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for round in 0..400 {
            let values: Vec<f32> = (0..1024)
                .map(|_| {
                    let r = next();
                    if round % 2 == 0 {
                        f32::from_bits(r as u32)
                    } else {
                        let e = 120 + (r >> 40) % 12;
                        f32::from_bits(
                            ((r >> 63) << 31) as u32 | (e << 23) as u32 | (r as u32 & 0x7f_ffff),
                        )
                    }
                })
                .collect();
            for format in FORMATS {
                assert_eq!(
                    packed(&values, format),
                    f64_oracle(&values, format),
                    "round {round} {format:?}"
                );
            }
        }
    }

    #[test]
    fn a_tie_rounds_away_from_zero_not_to_even() {
        // Under a group exponent of 1.0 a quantum is 2^-6; 2.5 quanta (1.25 * 2^-5, a BF16 value)
        // round to 3 away from zero, where ties to even would give 2.
        let mut values = vec![0f32; 1024];
        values[0] = 1.0;
        values[1] = 2.5 * 2f32.powi(-6);
        values[2] = -2.5 * 2f32.powi(-6);
        let got = packed(&values, BfpFormat::Bfp8);
        let image = BfpFormat::Bfp8.image();
        let byte = |i: usize| got[image.datum_bit_offset(i) / 8 - image.header_bytes()];
        assert_eq!((byte(0), byte(1), byte(2)), (64, 3, 0x80 | 3));
    }

    #[test]
    fn a_matrix_tiles_in_face_order_with_zero_edges() {
        let (rows, cols) = (40, 50);
        let v: Vec<f32> = (0..rows * cols).map(|i| (i % 97) as f32 - 48.0).collect();
        let format = BfpFormat::Bfp8;
        let image = format.image();
        let bytes = image.total_bytes() - image.header_bytes();
        let stride = bytes + 64;
        let mut out = vec![0u8; 4 * stride];
        let row = |r: usize| &v[r * cols..][..cols];
        pack_tiles(row, rows, cols, 0..4, format, &mut out, stride);
        for t in 0..4 {
            let (ti, tj) = (t / 2, t % 2);
            let mut tile = vec![0f32; 1024];
            for (d, x) in tile.iter_mut().enumerate() {
                let (face, r, k) = (d / 256, d / 16 % 16, d % 16);
                let (row, col) = (32 * ti + 16 * (face / 2) + r, 32 * tj + 16 * (face % 2) + k);
                if row < rows && col < cols {
                    *x = v[row * cols + col];
                }
            }
            assert_eq!(
                &out[t * stride..][..bytes],
                f64_oracle(&tile, format),
                "tile {t}"
            );
        }
    }

    /// The tiles of `[rows, cols]` values, each by [`pack_tile`], one every `stride` bytes.
    fn by_tile(v: &[f32], rows: usize, cols: usize, format: BfpFormat, stride: usize) -> Vec<u8> {
        let bytes = format.image().total_bytes() - format.image().header_bytes();
        let ct = cols.div_ceil(32);
        let mut out = vec![0xa5; rows.div_ceil(32) * ct * stride];
        for (t, slot) in out.chunks_exact_mut(stride).enumerate() {
            let datum = |d: usize| {
                let (face, r, k) = (d / 256, d / 16 % 16, d % 16);
                let row = 32 * (t / ct) + 16 * (face / 2) + r;
                let col = 32 * (t % ct) + 16 * (face % 2) + k;
                match row < rows && col < cols {
                    true => v[row * cols + col].to_bits(),
                    false => 0,
                }
            };
            pack_tile(datum, format, &mut slot[..bytes]);
        }
        out
    }

    #[test]
    fn a_matrix_packs_every_value_under_every_exponent_as_its_tiles_do() {
        // Every BF16 value of every group exponent, from the group's own down to eleven under it
        // (past a shift of ten nothing is left) and of exponent 0, its low F32 bits set (they are
        // dropped). Column 15 of each group holds the group's exponent.
        let mut v: Vec<f32> = Vec::new();
        for shared in 0..256u32 {
            let under = (0..=11).filter_map(|d| shared.checked_sub(d));
            for e in under.chain([0]) {
                for m in 0..256u32 {
                    if v.len() % 16 == 15 {
                        v.push(f32::from_bits(shared << 23));
                    }
                    let (sign, m) = (m >> 7, m & 0x7f);
                    v.push(f32::from_bits(sign << 31 | e << 23 | m << 16 | 0xffff));
                }
            }
            while v.len() % 16 != 0 {
                v.push(f32::from_bits(shared << 23));
            }
        }
        let cols = 96;
        v.resize(v.len().next_multiple_of(cols), 0.0);
        let rows = v.len() / cols;
        for format in FORMATS {
            let stride = format.image().total_bytes();
            let mut out = vec![0xa5; rows.div_ceil(32) * 3 * stride];
            let tiles = 0..rows.div_ceil(32) * 3;
            let row = |r: usize| &v[r * cols..][..cols];
            pack_tiles(row, rows, cols, tiles, format, &mut out, stride);
            assert!(out == by_tile(&v, rows, cols, format, stride), "{format:?}");
        }
    }

    #[test]
    fn a_matrix_of_any_shape_packs_as_its_tiles_do() {
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for round in 0..200 {
            let (rows, cols) = (1 + next() as usize % 70, 1 + next() as usize % 70);
            let v: Vec<f32> = (0..rows * cols)
                .map(|_| f32::from_bits(next() as u32))
                .collect();
            let format = FORMATS[round % 3];
            let stride = format.image().total_bytes() + 16 * (round % 2);
            let tiles = rows.div_ceil(32) * cols.div_ceil(32);
            // In two runs, as threads split them: the second starts inside the matrix.
            let cut = tiles / 2;
            let mut out = vec![0xa5; tiles * stride];
            let (a, b) = out.split_at_mut(cut * stride);
            let row = |r: usize| &v[r * cols..][..cols];
            pack_tiles(row, rows, cols, 0..cut, format, a, stride);
            pack_tiles(row, rows, cols, cut..tiles, format, b, stride);
            assert!(
                out == by_tile(&v, rows, cols, format, stride),
                "[{rows}, {cols}] {format:?}"
            );
        }
    }
}
