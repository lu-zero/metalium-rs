//! The layout of a tile of datums in L1: what the unpacker reads and the packer
//! writes.
//!
//! # What a "tile" actually is
//!
//! Not a 32x32 square. `UNPACR_Regular.md`'s input address generator treats the
//! datums of a tile as a flat four-dimensional array indexed `W`, `Z`, `Y`, `X`
//! with `X` varying fastest:
//!
//! ```text
//! FirstDatum = ((W * ZDim + Z) * YDim + Y) * XDim + X
//! ```
//!
//! The dimensions come from a [`TileDescriptor`] in backend configuration, so the
//! familiar 32x32-tile-of-four-16x16-faces shape is a *choice of descriptor*, not a
//! property of the hardware. Building a layout library around a hardcoded 32x32
//! would bake in an assumption the specification does not make, so this module
//! models the descriptor and leaves the shape to the caller.
//!
//! # Sources, and how far they can be trusted
//!
//! `UNPACR_Regular.md` and `FloatBitPatterns.md` describe every chip together and
//! say where Blackhole differs (`TTArchitecture == Blackhole`), so both are
//! authoritative here.
//!
//! # This is not `isa::generated::datum`
//!
//! That table describes the `SrcA`/`SrcB`/`Dst` **register files**: 19-bit datums in
//! `Src`, 16- or 32-bit swizzled ones in `Dst`. This module describes datums **in
//! L1**, which are plain and unswizzled. Converting a host buffer for the unpacker
//! is this module's job; reading a result back out of `Dst` is that table's.

use crate::cfg::generated::thcon;

mod float;
pub use float::*;

/// The format of a datum as it sits in L1.
///
/// The thirteen the packer can emit and the unpacker can consume
/// (`Packers/FormatConversion.md:185-204`). Conversion is implemented for
/// [`L1Format::Fp32`], [`L1Format::Bf16`] and [`L1Format::Fp16`]; the rest are
/// enumerated because the address arithmetic depends only on
/// [`L1Format::datum_bits`] and on whether there is an exponent section, and both
/// are known for all of them.
///
/// The numeric `InDataFormat`/`OutDataFormat` encoding is deliberately absent: it
/// appears in neither the specification tree nor `cfg_defines.h`. The codes this
/// stack uses, as measured, are in [`crate::format`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum L1Format {
    /// IEEE754 FP32.
    Fp32,
    /// FP32 with the mantissa cut to 10 bits; the low 13 bits are always zero.
    /// Still 32 bits per datum in L1.
    Tf32,
    /// FP32 truncated to a 7-bit mantissa.
    Bf16,
    /// IEEE754 FP16 for normal values, but **no bit pattern means NaN** and
    /// infinity is encoded differently (`FloatBitPatterns.md`).
    Fp16,
    /// One byte in either of two layouts, which `THCON_SEC*_REG1_Unp_LF8_4b_exp` picks: FP16's patterns
    /// with the mantissa cut to two bits (e5m2), or four bits of exponent and three of mantissa (e4m3,
    /// a checkpoint's FP8), whose subnormals the unpacker flushes to zero (`step473_eight_bit_formats`).
    Fp8,
    /// Block float: 8-bit sign-magnitude datum, 8-bit exponent per 16 datums.
    Bfp8,
    /// As [`L1Format::Bfp8`], but the shared exponent is FP16-biased and only its
    /// low five bits are used.
    Bfp8a,
    Bfp4,
    Bfp4a,
    Bfp2,
    Bfp2a,
    /// Sign-magnitude, one sign bit and 31 magnitude bits. Not two's complement.
    Int32,
    /// Sign-magnitude, one sign bit and 15 magnitude bits. Often used to carry
    /// opaque 16-bit data instead.
    Int16,
    /// Sign-magnitude, one sign bit and 7 magnitude bits.
    Int8,
    /// Plain `u8`, 0 through 255.
    Uint8,
}

impl L1Format {
    /// The 4-bit `InDataFormat` / `OutDataFormat` code, where it has been measured.
    ///
    /// **`MEASURED`, not documented** — a different status from the `UNVERIFIED`
    /// marker the rest of this crate uses for facts of a document that does not
    /// cover Blackhole. Those are hypotheses; these are measurements taken from the
    /// simulator, because there is no document: the encoding appears in neither the
    /// specification tree nor `cfg_defines.h`.
    ///
    /// # How these three were established
    ///
    /// `crates/tt-tests/tests/probe_unpack.rs::survey_the_data_format_codes` stages
    /// known FP32 datums in L1 and unpacks them to `Dst` once for each of the 256
    /// `(InDataFormat, OutDataFormat)` pairs, each in its own `fork_scope`. ttsim
    /// validates pairs and names its refusals, which separates three cases: a pair
    /// it rejects as `incompatible`/`mismatches`, one it has not modelled
    /// (`unpack_to_dst=1 in_data_format=N`), and one that runs. Exactly three run:
    /// `(0, 0)`, `(0, 4)` and `(8, 8)`, and all three return the staged FP32 bits
    /// unchanged.
    ///
    /// That identifies them, given two independent constraints from the
    /// documentation:
    ///
    /// * `Packers/InputAddressGenerator.md` switches on `In_data_format & 3`, with
    ///   `0` meaning four bytes per datum. Codes 0, 4 and 8 are all four-byte, and
    ///   `UNPACR_Regular.md:108` says the four-byte formats are exactly FP32, TF32
    ///   and INT32.
    /// * `(0, 8)` is refused as `incompatible` while `(0, 4)` runs, so 0 and 4 are
    ///   the same *kind* and 8 is not — float against integer. `UNPACR_Regular.md`
    ///   also notes that "when unpacking to `Dst`, TF32 means FP32", which is why
    ///   `(0, 4)` returns FP32 bits unchanged rather than truncating a mantissa.
    ///
    /// # BF16 and FP16, through the `Src` path
    ///
    /// ttsim declines `UnpackToDst` for every 16-bit input (`UnimplementedFunctionality:
    /// tensix_unpacr: unpack_to_dst=1 in_data_format=1`), but not an unpack into
    /// `SrcA`/`SrcB`. `probe_src.rs::survey_src_out_formats` unpacks FP32 datums
    /// carrying mantissa bits on both sides of every candidate cut into `Src` once
    /// per `OutDataFormat`, and moves the row into `Dst` with `MOVA2D`/`MOVB2D`. Of
    /// the sixteen, exactly three run: 4 keeps the top ten mantissa bits (TF32, as
    /// before), 5 keeps the top seven (BF16), and 1 rebiases the exponent to five
    /// bits (FP16, `FP32ToFP16` in `UNPACR_Regular.md:829`). Code 0 is refused as
    /// `UndefinedBehavior`, which is what `UNPACR_Regular.md:917` says FP32 into
    /// `Src` is. `survey_src_16bit_inputs` then stages BF16 and FP16 datums in L1
    /// under the same two codes as the *input* format and gets them back bit for
    /// bit, so the codes name the L1 formats as well as the `Src` ones.
    ///
    /// BFP8/BFP4/BFP2 codes 6/7/15 are measured by `step92_bfp_formats`
    /// on ttsim and both Blackhole cards (1791297768): independent physical
    /// pack stream and all signed datum patterns through matching Src codes.
    /// BFP `a` variants remain unclaimed. So do FP8 (10), INT8 and UINT8 (14) and
    /// INT16 (9), which `step473_eight_bit_formats` has read on ttsim only.
    ///
    /// New codes require a physical conversion gate before being claimed.
    pub const fn code(self) -> Option<u32> {
        match self {
            L1Format::Fp32 => Some(0),
            L1Format::Fp16 => Some(1),
            L1Format::Tf32 => Some(4),
            L1Format::Bf16 => Some(5),
            L1Format::Bfp8 => Some(6),
            L1Format::Bfp4 => Some(7),
            L1Format::Int32 => Some(8),
            L1Format::Bfp2 => Some(15),
            _ => None,
        }
    }

    /// The format a code names, for the codes [`Self::code`] has measured.
    pub const fn from_code(code: u32) -> Option<L1Format> {
        match code {
            0 => Some(L1Format::Fp32),
            1 => Some(L1Format::Fp16),
            4 => Some(L1Format::Tf32),
            5 => Some(L1Format::Bf16),
            6 => Some(L1Format::Bfp8),
            7 => Some(L1Format::Bfp4),
            8 => Some(L1Format::Int32),
            15 => Some(L1Format::Bfp2),
            _ => None,
        }
    }

    /// Width of one datum **in bits**.
    ///
    /// Bits rather than bytes because BFP4 packs two datums per byte and BFP2 packs
    /// four (`Packers/FormatConversion.md`), so a byte-valued accessor could not
    /// describe them. The unpacker's own model has the same shape, carrying
    /// `DatumSizeBytes` as a fraction (`UNPACR_Regular.md`).
    pub const fn datum_bits(self) -> u32 {
        match self {
            L1Format::Bfp2 | L1Format::Bfp2a => 2,
            L1Format::Bfp4 | L1Format::Bfp4a => 4,
            L1Format::Bfp8 | L1Format::Bfp8a | L1Format::Fp8 | L1Format::Int8 | L1Format::Uint8 => {
                8
            }
            L1Format::Bf16 | L1Format::Fp16 | L1Format::Int16 => 16,
            L1Format::Fp32 | L1Format::Tf32 | L1Format::Int32 => 32,
        }
    }

    /// Is this one of the six block-float formats?
    pub const fn is_bfp(self) -> bool {
        matches!(
            self,
            L1Format::Bfp2
                | L1Format::Bfp2a
                | L1Format::Bfp4
                | L1Format::Bfp4a
                | L1Format::Bfp8
                | L1Format::Bfp8a
        )
    }

    /// Does a tile in this format carry a separate exponent stream in L1?
    ///
    /// "For all BFP formats, there is a separate output stream in L1 for the
    /// exponents, consisting of one byte per 16 datums"
    /// (`Packers/FormatConversion.md:202`).
    pub const fn has_exponent_section(self) -> bool {
        self.is_bfp()
    }

    /// How many datums share one exponent. Meaningless unless
    /// [`L1Format::has_exponent_section`].
    pub const DATUMS_PER_EXPONENT: u32 = 16;
}

/// Bit layout of the 128-bit `TileDescriptor`, from `UNPACR_Regular.md:1069-1088`.
///
/// # Why this is hand-written
///
/// "The various fields of `TileDescriptor` are not described in `cfg_defines.h`"
/// (`UNPACR_Regular.md:1069`), so `cargo xtask gen-cfg` cannot produce it: the header
/// carries only a 128-bit mask with a shift of zero, which the generator renders as
/// an opaque [`crate::cfg::ConfigSpan`]. The field table is in prose on that page
/// and nowhere else, which makes this the same kind of artefact as the hand-written
/// `libttsim` bindings — transcribed, cited, and tested, because there is nothing to
/// generate from.
///
/// Reserved runs are carried as must-be-zero rather than ignored, for the reason
/// [`crate::isa::InstructionDef::fixed`] gives: code that *builds* one of these has
/// to know which bits to leave alone.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Default)]
pub struct TileDescriptor {
    words: [u32; 4],
}

/// The descriptor is exactly the width of the configuration span that holds it.
///
/// If a regenerated `cfg_defines.h` ever disagreed, this would fail the build rather
/// than letting a four-word struct be written into a differently-sized register run.
const _: () = assert!(
    thcon::THCON_SEC0_REG0_TileDescriptor.words() as usize == TileDescriptor::WORDS,
    "TileDescriptor is four Config words"
);

impl TileDescriptor {
    /// Length of the descriptor in 32-bit configuration words.
    pub const WORDS: usize = 4;

    pub const fn zeroed() -> Self {
        TileDescriptor { words: [0; 4] }
    }

    /// The raw words, in ascending configuration-register order.
    pub const fn words(self) -> [u32; 4] {
        self.words
    }

    pub const fn from_words(words: [u32; 4]) -> Self {
        TileDescriptor { words }
    }

    /// Read `width` bits starting at `first_bit` of the 128-bit descriptor.
    ///
    /// Handles a field that straddles a word boundary, because one does:
    /// `BlobsYStart` is 32 bits at bit 80, so it occupies the top half of word 2 and
    /// the bottom half of word 3. Treating the descriptor as four independent words
    /// would silently truncate it.
    const fn get(self, first_bit: u32, width: u32) -> u32 {
        let word = (first_bit / 32) as usize;
        let shift = first_bit % 32;
        let in_this_word = 32 - shift;
        let mask = if width >= 32 {
            u32::MAX
        } else {
            (1u32 << width) - 1
        };
        let low = self.words[word] >> shift;
        if width <= in_this_word {
            low & mask
        } else {
            // Only reachable when `shift > 0`, so `in_this_word < 32` and the shift
            // below is well defined.
            (low | (self.words[word + 1] << in_this_word)) & mask
        }
    }

    const fn set(mut self, first_bit: u32, width: u32, value: u32) -> Self {
        let word = (first_bit / 32) as usize;
        let shift = first_bit % 32;
        let in_this_word = 32 - shift;
        let mask = if width >= 32 {
            u32::MAX
        } else {
            (1u32 << width) - 1
        };
        let value = value & mask;
        if width <= in_this_word {
            self.words[word] = (self.words[word] & !(mask << shift)) | (value << shift);
        } else {
            self.words[word] = (self.words[word] & !(mask << shift)) | (value << shift);
            let high_mask = mask >> in_this_word;
            self.words[word + 1] = (self.words[word + 1] & !high_mask) | (value >> in_this_word);
        }
        self
    }

    /// `InDataFormat`, bits 0..4. Optionally ignored in `MultiContextMode`.
    ///
    /// Returned raw because the symbolic-to-numeric mapping is undocumented; see
    /// [`L1Format`].
    pub const fn in_data_format_raw(self) -> u32 {
        self.get(0, 4)
    }

    pub const fn with_in_data_format_raw(self, value: u32) -> Self {
        self.set(0, 4, value)
    }

    /// `IsUncompressed`, bit 4. `false` when unpacking compressed data.
    pub const fn is_uncompressed(self) -> bool {
        self.get(4, 1) != 0
    }

    pub const fn with_is_uncompressed(self, value: bool) -> Self {
        self.set(4, 1, value as u32)
    }

    /// `NoBFPExpSection`, bit 5. No effect for non-BFP formats.
    pub const fn no_bfp_exp_section(self) -> bool {
        self.get(5, 1) != 0
    }

    pub const fn with_no_bfp_exp_section(self, value: bool) -> Self {
        self.set(5, 1, value as u32)
    }

    /// `BlobsPerXYPlane`, bits 8..11.
    pub const fn blobs_per_xy_plane(self) -> u32 {
        self.get(8, 3)
    }

    pub const fn with_blobs_per_xy_plane(self, value: u32) -> Self {
        self.set(8, 3, value)
    }

    /// `XDim`, bits 16..32. Datums per row.
    pub const fn x_dim(self) -> u32 {
        self.get(16, 16)
    }

    pub const fn with_x_dim(self, value: u32) -> Self {
        self.set(16, 16, value)
    }

    /// `YDim`, bits 32..40. Rows per xy plane.
    ///
    /// Unlike `ZDim` and `WDim`, a zero here is **not** rewritten to one: the
    /// specification gives that rule for `ZDim` and `WDim` only
    /// (`UNPACR_Regular.md:93-94`).
    pub const fn y_dim(self) -> u32 {
        self.get(32, 8)
    }

    pub const fn with_y_dim(self, value: u32) -> Self {
        self.set(32, 8, value)
    }

    /// `ZDim`, bits 48..56, with the documented zero-means-one rule applied
    /// (`UNPACR_Regular.md:93`).
    pub const fn z_dim(self) -> u32 {
        let raw = self.get(48, 8);
        if raw == 0 {
            1
        } else {
            raw
        }
    }

    /// `ZDim` exactly as stored, before the zero-means-one rule.
    pub const fn z_dim_raw(self) -> u32 {
        self.get(48, 8)
    }

    pub const fn with_z_dim(self, value: u32) -> Self {
        self.set(48, 8, value)
    }

    /// `WDim`, bits 64..72, with the documented zero-means-one rule applied
    /// (`UNPACR_Regular.md:94`).
    pub const fn w_dim(self) -> u32 {
        let raw = self.get(64, 8);
        if raw == 0 {
            1
        } else {
            raw
        }
    }

    /// `WDim` exactly as stored.
    pub const fn w_dim_raw(self) -> u32 {
        self.get(64, 8)
    }

    pub const fn with_w_dim(self, value: u32) -> Self {
        self.set(64, 8, value)
    }

    /// `BlobsYStart`, bits 80..112. Used when `BlobsPerXYPlane != 0`.
    pub const fn blobs_y_start(self) -> u32 {
        self.get(80, 32)
    }

    pub const fn with_blobs_y_start(self, value: u32) -> Self {
        self.set(80, 32, value)
    }

    /// `DigestSize`, bits 120..128. The tile header is `(1 + DigestSize) * 16` bytes.
    pub const fn digest_size(self) -> u32 {
        self.get(120, 8)
    }

    pub const fn with_digest_size(self, value: u32) -> Self {
        self.set(120, 8, value)
    }

    /// Bits the table marks Reserved / "Not used for anything": 6..8, 11..16,
    /// 40..48, 56..64, 72..80, 112..120.
    ///
    /// Carried so that a descriptor built field by field can be checked for stray
    /// bits rather than trusted.
    pub const fn reserved_bits_are_zero(self) -> bool {
        self.get(6, 2) == 0
            && self.get(11, 5) == 0
            && self.get(40, 8) == 0
            && self.get(56, 8) == 0
            && self.get(72, 8) == 0
            && self.get(112, 8) == 0
    }
}

/// Where each datum of a tile sits, relative to the start of the tile's L1 image.
///
/// Transcribes the first half of `UNPACR_Regular.md`'s functional model
/// (`:62-212`): the header, then the exponent section for BFP formats, then the
/// datums themselves in `W`/`Z`/`Y`/`X` order.
///
/// Offsets are **relative to the tile's base**. The unpacker computes the absolute
/// address as `(Base + Offset + 1 + DigestSize) * 16`, i.e. the configured base is
/// in 16-byte units and already steps past the header; keeping this type relative
/// means the same arithmetic serves a host buffer that has no configured base yet.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct TileImage {
    descriptor: TileDescriptor,
    format: L1Format,
}

/// Why a tile image could not be described.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum TileImageError {
    /// A dimension is zero where the specification has no zero-means-one rule.
    ZeroDimension { name: &'static str },
    /// The datum count overflows what the address generator can reach. `X` reaches
    /// the input address generator as a 13-bit value scaled into a 14-bit nibble
    /// offset, i.e. 8192 bytes of datums (`UNPACR_Regular.md`).
    RowTooWide { x_dim: u32, limit: u32 },
    /// A sub-byte format whose row does not end on a byte boundary. Nothing in the
    /// specification describes a datum split across the boundary between rows, so
    /// this is refused rather than guessed at.
    RaggedSubByteRow { x_dim: u32, datum_bits: u32 },
}

impl core::fmt::Display for TileImageError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            TileImageError::ZeroDimension { name } => {
                write!(f, "{name} is zero, and has no zero-means-one rule")
            }
            TileImageError::RowTooWide { x_dim, limit } => write!(
                f,
                "XDim = {x_dim} exceeds the {limit} datums the input address \
                 generator can reach"
            ),
            TileImageError::RaggedSubByteRow { x_dim, datum_bits } => write!(
                f,
                "{x_dim} datums of {datum_bits} bits do not fill whole bytes"
            ),
        }
    }
}

impl TileImage {
    /// Bytes the datum region is aligned and padded to, and the unit the tile base
    /// address is expressed in (`UNPACR_Regular.md:126`).
    pub const ALIGNMENT: usize = 16;

    /// Describe the image of a tile with this descriptor and format.
    pub const fn new(descriptor: TileDescriptor, format: L1Format) -> Result<Self, TileImageError> {
        if descriptor.x_dim() == 0 {
            return Err(TileImageError::ZeroDimension { name: "XDim" });
        }
        if descriptor.y_dim() == 0 {
            return Err(TileImageError::ZeroDimension { name: "YDim" });
        }

        // `XLimit = 8192 / max(1, DatumSizeBytes)` (`UNPACR_Regular.md:231`). For
        // sub-byte formats the divisor clamps to 1, so the limit is 8192 datums.
        let bits = format.datum_bits();
        let limit = if bits <= 8 { 8192 } else { 8192 / (bits / 8) };
        if descriptor.x_dim() > limit {
            return Err(TileImageError::RowTooWide {
                x_dim: descriptor.x_dim(),
                limit,
            });
        }

        if bits < 8 && (descriptor.x_dim() * bits) % 8 != 0 {
            return Err(TileImageError::RaggedSubByteRow {
                x_dim: descriptor.x_dim(),
                datum_bits: bits,
            });
        }

        Ok(TileImage { descriptor, format })
    }

    pub const fn descriptor(self) -> TileDescriptor {
        self.descriptor
    }

    pub const fn format(self) -> L1Format {
        self.format
    }

    /// Size of the tile header: `(1 + DigestSize) * 16` bytes
    /// (`UNPACR_Regular.md:1088`).
    pub const fn header_bytes(self) -> usize {
        (1 + self.descriptor.digest_size() as usize) * Self::ALIGNMENT
    }

    /// `XDim * YDim * ZDim * WDim` (`UNPACR_Regular.md`).
    pub const fn datum_count(self) -> usize {
        (self.descriptor.x_dim() as usize)
            * (self.descriptor.y_dim() as usize)
            * (self.descriptor.z_dim() as usize)
            * (self.descriptor.w_dim() as usize)
    }

    /// Bytes the shared-exponent section occupies, zero for non-BFP formats.
    ///
    /// One exponent per 16 datums, then rounded up to the 16-byte alignment:
    /// `ceil(ceil(NumElements / 16) / 16) * 16` (`UNPACR_Regular.md`).
    pub const fn exponent_section_bytes(self) -> usize {
        if !self.format.has_exponent_section() || self.descriptor.no_bfp_exp_section() {
            return 0;
        }
        let exponents = self
            .datum_count()
            .div_ceil(L1Format::DATUMS_PER_EXPONENT as usize);
        exponents.div_ceil(Self::ALIGNMENT) * Self::ALIGNMENT
    }

    /// Flat datum index of the logical coordinate, `X` fastest.
    ///
    /// `FirstDatum = ((W * ZDim + Z) * YDim + Y) * XDim + X` (`UNPACR_Regular.md`).
    /// This single line is what makes a tile a tile; everything else here is sizing
    /// around it.
    pub const fn datum_index(self, w: u32, z: u32, y: u32, x: u32) -> usize {
        let d = &self.descriptor;
        (((w as usize * d.z_dim() as usize) + z as usize) * d.y_dim() as usize + y as usize)
            * d.x_dim() as usize
            + x as usize
    }

    /// Byte offset of where the datum stream begins: past the header, past the
    /// exponent section.
    pub const fn datums_offset(self) -> usize {
        self.header_bytes() + self.exponent_section_bytes()
    }

    /// Bit offset of datum `index` from the start of the image.
    ///
    /// A bit offset rather than a byte one so that BFP4 and BFP2 are expressible:
    /// `InAddr_Datums += FirstDatum * DatumSizeBytes` with a fractional
    /// `DatumSizeBytes` (`UNPACR_Regular.md:251`).
    pub const fn datum_bit_offset(self, index: usize) -> usize {
        self.datums_offset() * 8 + index * self.format.datum_bits() as usize
    }

    /// Byte offset of the exponent shared by datum `index`, or `None` when the
    /// format has no exponent section.
    ///
    /// `InAddr_Exponents += FirstDatum / 16.` (`UNPACR_Regular.md`).
    pub const fn exponent_byte_offset(self, index: usize) -> Option<usize> {
        if self.exponent_section_bytes() == 0 {
            return None;
        }
        Some(self.header_bytes() + index / L1Format::DATUMS_PER_EXPONENT as usize)
    }

    /// Bytes the datum stream occupies, rounded up to [`TileImage::ALIGNMENT`].
    pub const fn datum_section_bytes(self) -> usize {
        let bits = self.datum_count() * self.format.datum_bits() as usize;
        bits.div_ceil(8).div_ceil(Self::ALIGNMENT) * Self::ALIGNMENT
    }

    /// Total size of one tile's image in L1.
    pub const fn total_bytes(self) -> usize {
        self.datums_offset() + self.datum_section_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;

    /// The descriptor the rest of these tests use: one 16x16 face, FP32.
    fn face() -> TileDescriptor {
        TileDescriptor::zeroed()
            .with_x_dim(16)
            .with_y_dim(16)
            .with_is_uncompressed(true)
    }

    #[test]
    fn descriptor_fields_land_where_the_table_says() {
        // Bit positions from `UNPACR_Regular.md`. Each field is set alone to
        // all-ones, so a field written to the wrong offset shows up as a stray word.
        // Whole 4-word images are compared because `BlobsYStart` straddles words 2
        // and 3 -- a per-word expectation could not express it.
        let cases: &[(&str, TileDescriptor, [u32; 4])] = &[
            (
                "InDataFormat 0..4",
                TileDescriptor::zeroed().with_in_data_format_raw(u32::MAX),
                [0x0000_000f, 0, 0, 0],
            ),
            (
                "IsUncompressed 4",
                TileDescriptor::zeroed().with_is_uncompressed(true),
                [0x0000_0010, 0, 0, 0],
            ),
            (
                "NoBFPExpSection 5",
                TileDescriptor::zeroed().with_no_bfp_exp_section(true),
                [0x0000_0020, 0, 0, 0],
            ),
            (
                "BlobsPerXYPlane 8..11",
                TileDescriptor::zeroed().with_blobs_per_xy_plane(u32::MAX),
                [0x0000_0700, 0, 0, 0],
            ),
            (
                "XDim 16..32",
                TileDescriptor::zeroed().with_x_dim(u32::MAX),
                [0xffff_0000, 0, 0, 0],
            ),
            (
                "YDim 32..40",
                TileDescriptor::zeroed().with_y_dim(u32::MAX),
                [0, 0x0000_00ff, 0, 0],
            ),
            (
                "ZDim 48..56",
                TileDescriptor::zeroed().with_z_dim(u32::MAX),
                [0, 0x00ff_0000, 0, 0],
            ),
            (
                "WDim 64..72",
                TileDescriptor::zeroed().with_w_dim(u32::MAX),
                [0, 0, 0x0000_00ff, 0],
            ),
            (
                "BlobsYStart 80..112, straddling words 2 and 3",
                TileDescriptor::zeroed().with_blobs_y_start(u32::MAX),
                [0, 0, 0xffff_0000, 0x0000_ffff],
            ),
            (
                "DigestSize 120..128",
                TileDescriptor::zeroed().with_digest_size(u32::MAX),
                [0, 0, 0, 0xff00_0000],
            ),
        ];
        for (name, d, expected) in cases {
            assert_eq!(&d.words(), expected, "{name}");
        }

        // Each setter is the inverse of its getter, including across the straddle.
        let d = TileDescriptor::zeroed().with_blobs_y_start(0xdead_beef);
        assert_eq!(d.blobs_y_start(), 0xdead_beef, "straddling round trip");
        assert_eq!(TileDescriptor::zeroed().with_x_dim(1234).x_dim(), 1234);
        assert_eq!(
            TileDescriptor::zeroed().with_digest_size(7).digest_size(),
            7
        );
    }

    /// Every bit the table calls Reserved really is reserved by the accessors.
    ///
    /// The complement of the field test above: together they say the 128 bits are
    /// partitioned, with nothing claimed twice and nothing unaccounted for.
    #[test]
    fn reserved_runs_are_not_reachable_through_any_setter() {
        let full = TileDescriptor::zeroed()
            .with_in_data_format_raw(u32::MAX)
            .with_is_uncompressed(true)
            .with_no_bfp_exp_section(true)
            .with_blobs_per_xy_plane(u32::MAX)
            .with_x_dim(u32::MAX)
            .with_y_dim(u32::MAX)
            .with_z_dim(u32::MAX)
            .with_w_dim(u32::MAX)
            .with_blobs_y_start(u32::MAX)
            .with_digest_size(u32::MAX);
        assert!(
            full.reserved_bits_are_zero(),
            "a setter reached a reserved bit: {:08x?}",
            full.words()
        );

        // 4 + 1 + 1 + 3 + 16 + 8 + 8 + 8 + 32 + 8 = 89 documented bits.
        let set: u32 = full.words().iter().map(|w| w.count_ones()).sum();
        assert_eq!(set, 89, "the documented fields cover 89 of the 128 bits");
    }

    #[test]
    fn zero_z_and_w_mean_one_but_zero_y_does_not() {
        // `UNPACR_Regular.md:93-94` gives the rule for ZDim and WDim only.
        let d = face();
        assert_eq!(d.z_dim_raw(), 0);
        assert_eq!(d.z_dim(), 1);
        assert_eq!(d.w_dim_raw(), 0);
        assert_eq!(d.w_dim(), 1);

        let no_y = TileDescriptor::zeroed().with_x_dim(16);
        assert_eq!(
            TileImage::new(no_y, L1Format::Fp32),
            Err(TileImageError::ZeroDimension { name: "YDim" }),
            "YDim has no zero-means-one rule, so zero is an error rather than one row"
        );
    }

    #[test]
    fn the_datum_index_is_x_fastest_then_y_then_z_then_w() {
        // `FirstDatum = ((W * ZDim + Z) * YDim + Y) * XDim + X`.
        let d = face().with_z_dim(4).with_w_dim(2);
        let img = TileImage::new(d, L1Format::Fp32).unwrap();

        assert_eq!(img.datum_index(0, 0, 0, 0), 0);
        assert_eq!(img.datum_index(0, 0, 0, 1), 1, "X is fastest");
        assert_eq!(img.datum_index(0, 0, 1, 0), 16, "Y steps by XDim");
        assert_eq!(img.datum_index(0, 1, 0, 0), 256, "Z steps by XDim * YDim");
        assert_eq!(
            img.datum_index(1, 0, 0, 0),
            1024,
            "W steps by XDim*YDim*ZDim"
        );
        assert_eq!(img.datum_count(), 16 * 16 * 4 * 2);

        // The index is a bijection onto 0..datum_count.
        let mut seen = std::vec![false; img.datum_count()];
        for w in 0..2 {
            for z in 0..4 {
                for y in 0..16 {
                    for x in 0..16 {
                        let i = img.datum_index(w, z, y, x);
                        assert!(!seen[i], "index {i} produced twice");
                        seen[i] = true;
                    }
                }
            }
        }
        assert!(seen.iter().all(|s| *s), "some index was never produced");
    }

    #[test]
    fn the_header_is_sixteen_bytes_per_digest_step() {
        // "Tile header size is `(1 + DigestSize) * 16` bytes."
        for digest in [0u32, 1, 3, 255] {
            let img = TileImage::new(face().with_digest_size(digest), L1Format::Fp32).unwrap();
            assert_eq!(img.header_bytes(), (1 + digest as usize) * 16);
        }
    }

    #[test]
    fn non_bfp_formats_have_no_exponent_section() {
        for f in [
            L1Format::Fp32,
            L1Format::Bf16,
            L1Format::Fp16,
            L1Format::Int32,
        ] {
            let img = TileImage::new(face(), f).unwrap();
            assert_eq!(img.exponent_section_bytes(), 0, "{f:?}");
            assert_eq!(img.exponent_byte_offset(0), None, "{f:?}");
            assert_eq!(img.datums_offset(), img.header_bytes(), "{f:?}");
        }
    }

    /// The exponent section is sized and placed for a format nothing implements yet.
    ///
    /// This is the BFP-readiness claim made checkable: the scope of this phase is
    /// FP32/BF16/FP16, but if the *shape* of the image were wrong for BFP the model
    /// would need redesigning rather than extending.
    #[test]
    fn a_bfp8_tile_reserves_one_exponent_byte_per_sixteen_datums() {
        let d = face().with_z_dim(4); // 1024 datums
        let img = TileImage::new(d, L1Format::Bfp8).unwrap();

        assert_eq!(img.datum_count(), 1024);
        // 1024 / 16 = 64 exponents, already a multiple of 16 bytes.
        assert_eq!(img.exponent_section_bytes(), 64);
        assert_eq!(img.datums_offset(), img.header_bytes() + 64);

        // Exponents sit between the header and the datums, one per 16 datums.
        assert_eq!(img.exponent_byte_offset(0), Some(img.header_bytes()));
        assert_eq!(img.exponent_byte_offset(15), Some(img.header_bytes()));
        assert_eq!(img.exponent_byte_offset(16), Some(img.header_bytes() + 1));
        assert_eq!(
            img.exponent_byte_offset(1023),
            Some(img.header_bytes() + 63)
        );

        // `NoBFPExpSection` removes it.
        let none = TileImage::new(d.with_no_bfp_exp_section(true), L1Format::Bfp8).unwrap();
        assert_eq!(none.exponent_section_bytes(), 0);

        // Rounding up: 17 datums need 2 exponents, padded to the 16-byte alignment.
        let small = TileImage::new(
            TileDescriptor::zeroed().with_x_dim(17).with_y_dim(1),
            L1Format::Bfp8,
        )
        .unwrap();
        assert_eq!(small.datum_count(), 17);
        assert_eq!(small.exponent_section_bytes(), 16);
    }

    /// Sub-byte datums are addressed in bits, so BFP4 and BFP2 need no new API.
    #[test]
    fn sub_byte_formats_pack_several_datums_to_the_byte() {
        let d = TileDescriptor::zeroed().with_x_dim(16).with_y_dim(1);

        let bfp4 = TileImage::new(d, L1Format::Bfp4).unwrap();
        assert_eq!(bfp4.format().datum_bits(), 4);
        let base = bfp4.datums_offset() * 8;
        assert_eq!(bfp4.datum_bit_offset(0), base);
        assert_eq!(bfp4.datum_bit_offset(1), base + 4, "two datums per byte");
        assert_eq!(bfp4.datum_bit_offset(2), base + 8);

        let bfp2 = TileImage::new(d, L1Format::Bfp2).unwrap();
        assert_eq!(bfp2.datum_bit_offset(4) - bfp2.datum_bit_offset(0), 8);

        // A row that does not fill whole bytes is refused rather than guessed at.
        let ragged = TileDescriptor::zeroed().with_x_dim(3).with_y_dim(1);
        assert_eq!(
            TileImage::new(ragged, L1Format::Bfp2),
            Err(TileImageError::RaggedSubByteRow {
                x_dim: 3,
                datum_bits: 2
            })
        );
    }

    #[test]
    fn a_row_wider_than_the_address_generator_can_reach_is_refused() {
        // "X reaches the input address generator as a 13-bit value, which then gets
        // scaled into a nibble offset held in a 14-bit field, i.e. 8192 bytes of
        // datums" -- so the datum limit falls as the datum grows.
        let too_wide = TileDescriptor::zeroed().with_x_dim(2049).with_y_dim(1);
        assert_eq!(
            TileImage::new(too_wide, L1Format::Fp32),
            Err(TileImageError::RowTooWide {
                x_dim: 2049,
                limit: 2048
            })
        );
        assert!(TileImage::new(
            TileDescriptor::zeroed().with_x_dim(2048).with_y_dim(1),
            L1Format::Fp32
        )
        .is_ok());
        // Same XDim is fine at 16 bits per datum.
        assert!(TileImage::new(too_wide, L1Format::Bf16).is_ok());
    }
}

#[cfg(test)]
mod format_code_tests {
    use super::*;

    /// Pins the measured mapping, so a re-run of the probe that disagrees shows up
    /// here rather than as wrong data three phases later.
    #[test]
    fn the_measured_format_codes_are_what_the_probe_found() {
        assert_eq!(L1Format::Fp32.code(), Some(0));
        assert_eq!(L1Format::Tf32.code(), Some(4));
        assert_eq!(L1Format::Int32.code(), Some(8));
        assert_eq!(L1Format::Fp16.code(), Some(1));
        assert_eq!(L1Format::Bf16.code(), Some(5));
    }

    #[test]
    fn tf32_truncates_thirteen_bits_and_keeps_the_fourteenth() {
        assert_eq!(fp32_to_tf32(0x3F80_3FFF), 0x3F80_2000);
        assert_eq!(fp32_to_tf32(0x3F80_1FFF), 0x3F80_0000);
        assert_eq!(fp32_to_tf32(0x8000_0001), 0x8000_0000);
    }

    /// Every code this crate claims must round-trip, and every format it does not
    /// claim must stay unclaimed -- otherwise a half-finished addition reads as a
    /// measurement.
    #[test]
    fn codes_round_trip_and_nothing_else_is_claimed() {
        let claimed = [
            L1Format::Fp32,
            L1Format::Tf32,
            L1Format::Int32,
            L1Format::Bf16,
            L1Format::Fp16,
            L1Format::Bfp8,
            L1Format::Bfp4,
            L1Format::Bfp2,
        ];
        for f in claimed {
            let code = f.code().expect("claimed formats have a code");
            assert_eq!(L1Format::from_code(code), Some(f));
        }
        for f in [
            L1Format::Fp8,
            L1Format::Bfp8a,
            L1Format::Bfp4a,
            L1Format::Bfp2a,
            L1Format::Int16,
            L1Format::Int8,
            L1Format::Uint8,
        ] {
            assert_eq!(
                f.code(),
                None,
                "{f:?} has no measured code; ttsim declines UnpackToDst for the \
                 16-bit and block-float formats, so this path cannot establish one"
            );
        }
    }

    /// The independent cross-check: `Packers/InputAddressGenerator.md` switches on
    /// `In_data_format & 3`, where zero means four bytes per datum. Every code this
    /// crate claims must agree with the datum width the format already reports.
    #[test]
    fn every_measured_code_agrees_with_the_documented_size_rule() {
        for f in [L1Format::Fp32, L1Format::Tf32, L1Format::Int32] {
            let code = f.code().unwrap();
            assert_eq!(
                code & 3,
                0,
                "{f:?} has code {code}, whose low two bits say it is not four bytes"
            );
            assert_eq!(f.datum_bits(), 32, "{f:?} should be a 32-bit datum");
        }
    }
}
