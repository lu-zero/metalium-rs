//! How each operand reaches `Src`: its format in L1, what the unpacker makes of it, and the precision
//! that leaves.

use super::layout::Slots;
use super::prelude::TF32_CODE;
use super::{Fidelity, BF16_CODE};
use tt_isa::format::{SrcType, TileFormat};
use tt_isa::tile::L1Format;

/// How operands reach `Src`, and so the precision the Matrix Unit multiplies
/// at (`UNPACR_Regular.md`; codes measured, divergence rows G and H).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum SrcRoute {
    /// FP32 in L1, truncated to TF32 by the unpacker.
    Tf32FromFp32,
    /// FP32 in L1, converted to BF16 by the unpacker.
    Bf16FromFp32,
    /// BF16 in L1, moved as is.
    Bf16FromBf16,
    /// Packed block-float operands moved directly to Src.
    Bfp(crate::bfp::BfpFormat),
    /// Each operand in its own edge format (`docs/learnings/dataflow-compiler.md` §4, ADR 0004),
    /// at least one of them packed ([`SrcRoute::edges`] gives [`SrcRoute::Tf32FromFp32`] for two
    /// FP32 edges): an FP32 edge as [`SrcRoute::Tf32FromFp32`] takes it, a packed one (BF16, half
    /// the bytes, or BFP8/4/2) moved as is in its own format ([`TileFormat::src_codes`]; a packed
    /// format in with TF32 out is undefined, which ttsim refuses). A BF16 value in `Src` is a TF32
    /// one whose low three mantissa bits are clear, and BFP converts to BF16 losslessly, so the
    /// product is [`SrcRoute::Tf32FromFp32`]'s over the values the operands decode to, bit for bit
    /// (gates `step232` for a BF16 `B`, `step239` for BFP, `step241` for every pair;
    /// `docs/guide/storage-formats.md`).
    Edges { a: TileFormat, b: TileFormat },
}

/// The L1 format and `OutDataFormat` of each operand of a product: `A` (in0, into `SrcB`) and
/// `B` (in1, into `SrcA`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct SrcFormats {
    pub a: L1Format,
    pub a_out: u32,
    pub b: L1Format,
    pub b_out: u32,
}

/// Whether an edge format is FP32 (through TF32 in [`SrcRoute::Edges`]).
const fn is_fp32(format: TileFormat) -> bool {
    matches!(format.l1(), L1Format::Fp32)
}

/// The `OutDataFormat` an edge of `format` is unpacked under in [`SrcRoute::Edges`]: TF32 for
/// FP32, the format itself for a packed one (moved as is into an e8 `Src` type).
const fn edge_code(format: TileFormat) -> u32 {
    if is_fp32(format) {
        return TF32_CODE;
    }
    match format.src_codes(SrcType::Bf16) {
        Some((_, out)) => out,
        None => panic!("a packed edge unpacks into BF16"),
    }
}

impl SrcFormats {
    /// Unpacker 1's base address for `A`'s tile in the slot at `slot`
    /// ([`crate::datapath::slot_base_units`]).
    pub fn a_base(self, slot: u64) -> u32 {
        crate::datapath::slot_base_units(self.a, slot)
    }

    /// Unpacker 0's base address for `B`'s tile in the slot at `slot`, as [`SrcFormats::a_base`].
    pub fn b_base(self, slot: u64) -> u32 {
        crate::datapath::slot_base_units(self.b, slot)
    }

    /// Both operands in `in_fmt`, unpacked under `out`.
    pub const fn same(in_fmt: L1Format, out: u32) -> Self {
        SrcFormats {
            a: in_fmt,
            a_out: out,
            b: in_fmt,
            b_out: out,
        }
    }
}

impl SrcRoute {
    /// The L1 format the operands are staged in, and the `OutDataFormat` code.
    pub const fn formats(self) -> (L1Format, u32) {
        match self {
            SrcRoute::Tf32FromFp32 => (L1Format::Fp32, TF32_CODE),
            SrcRoute::Bf16FromFp32 => (L1Format::Fp32, BF16_CODE),
            SrcRoute::Bf16FromBf16 => (L1Format::Bf16, BF16_CODE),
            SrcRoute::Bfp(format) => (
                format.l1_format(),
                match TileFormat::new(format.l1_format()).src_codes(SrcType::Bf16) {
                    Some((_, out)) => out,
                    None => panic!("every BFP format's code is measured"),
                },
            ),
            SrcRoute::Edges { a, .. } => (a.l1(), edge_code(a)),
        }
    }

    /// Each operand's L1 format and `OutDataFormat`. [`SrcRoute::formats`] is `A`'s, and the
    /// slot size of every L1 plan's `A` and outputs; `B`'s is [`SrcRoute::b_slot`].
    pub const fn src_formats(self) -> SrcFormats {
        match self {
            SrcRoute::Edges { a, b } => SrcFormats {
                a: a.l1(),
                a_out: edge_code(a),
                b: b.l1(),
                b_out: edge_code(b),
            },
            _ => {
                let (in_fmt, out) = self.formats();
                SrcFormats::same(in_fmt, out)
            }
        }
    }

    /// The route of two operands of edge formats `a` and `b` under the default contract: an FP32
    /// edge through TF32, a packed one moved as is ([`SrcRoute::Edges`]), and two FP32 edges
    /// [`SrcRoute::Tf32FromFp32`]. `None` for a format no gather reads or that is not one family
    /// with TF32 (`tt_isa::dm::record::GATHER_FORMATS`: FP32, BF16, BFP8/4/2).
    pub const fn edges(a: TileFormat, b: TileFormat) -> Option<SrcRoute> {
        if tt_isa::dm::record::gather_a_format(a.l1()).is_none()
            || tt_isa::dm::record::gather_b_format(b.l1()).is_none()
        {
            return None;
        }
        if is_fp32(a) && is_fp32(b) {
            Some(SrcRoute::Tf32FromFp32)
        } else {
            Some(SrcRoute::Edges { a, b })
        }
    }

    /// `B`'s format where it is packed ([`SrcRoute::Edges`]).
    pub const fn packed_b(self) -> Option<TileFormat> {
        match self {
            SrcRoute::Edges { b, .. } if !is_fp32(b) => Some(b),
            _ => None,
        }
    }

    /// Whether the kernel's unpacker can transpose this route's `B` as it unpacks it
    /// (`record::GATHER_B_UNPACK_TRANSPOSE`, [`tt_isa::unpacker::stage_transpose`]): an FP32 `B` on
    /// the TF32 route, and a BF16 `B` moved to `SrcA` as is, whose faces `Haloize_mode` transposes
    /// as it does an FP32 one's (roadmap W1; gate `step272_transposed_bf16_b`). A BFP `B` is not.
    pub fn unpacks_transposed_b(self) -> bool {
        self == SrcRoute::Tf32FromFp32 || self.packed_b() == Some(TileFormat::BF16)
    }

    /// `A`'s format where it is packed ([`SrcRoute::Edges`]).
    pub const fn packed_a(self) -> Option<TileFormat> {
        match self {
            SrcRoute::Edges { a, .. } if !is_fp32(a) => Some(a),
            _ => None,
        }
    }

    /// Bytes of a face row of a one-row `A` packed `[K / 32, 32]` in `A`'s format
    /// ([`crate::tensor::pack_row`], [`packed_a_pairs`]): 64 for FP32, 32 for BF16.
    pub const fn packed_row_bytes(self) -> u64 {
        match self.packed_a() {
            Some(format) => crate::tensor::packed_row_bytes(format),
            None => crate::tensor::packed_row_bytes(TileFormat::FP32),
        }
    }

    /// The slots of a product whose `A` is a packed row: `A`'s a [`tt_isa::dm::TILE_SLOT`] apart
    /// whatever its format (`READ_RUN` steps by it), `B`'s its own ([`SrcRoute::b_slot`]).
    pub const fn packed_row_slots(self) -> Slots {
        Slots {
            a: tt_isa::dm::TILE_SLOT,
            b: self.b_slot(),
        }
    }

    /// The route of a weight stored BF16 beside an FP32 `A`.
    pub const TF32_WITH_BF16_B: SrcRoute = SrcRoute::Edges {
        a: TileFormat::FP32,
        b: TileFormat::BF16,
    };

    /// The route of a weight stored in `format` beside an FP32 `A`.
    pub const fn tf32_with_b(format: TileFormat) -> SrcRoute {
        match SrcRoute::edges(TileFormat::FP32, format) {
            Some(route) => route,
            None => panic!("a weight format no gather reads"),
        }
    }

    /// The bytes a `B` tile takes in a GDDR-staged plan's L1: a packed `B`'s own slot (its format's,
    /// [`tt_isa::dm::record::gather_b_format`] reads it there), so a ring holds more tiles
    /// (`docs/guide/storage-formats.md`); [`tt_isa::dm::TILE_SLOT`] otherwise.
    pub const fn b_slot(self) -> u64 {
        match self.packed_b() {
            Some(format) => format.slot_bytes(),
            None => tt_isa::dm::TILE_SLOT,
        }
    }

    /// The bytes an `A` tile takes in a GDDR-staged plan's L1: a packed `A`'s own slot (its
    /// format's, [`tt_isa::dm::record::gather_a_format`] reads it there), as [`SrcRoute::b_slot`] is
    /// `B`'s; [`tt_isa::dm::TILE_SLOT`] otherwise.
    pub const fn a_slot(self) -> u64 {
        match self.packed_a() {
            Some(format) => format.slot_bytes(),
            None => tt_isa::dm::TILE_SLOT,
        }
    }

    /// Each operand's L1 format and `Src` type: `(A, B)`, `A` into `SrcB`, `B` into `SrcA`.
    pub const fn src_types(self) -> ((TileFormat, SrcType), (TileFormat, SrcType)) {
        const fn edge(format: TileFormat) -> (TileFormat, SrcType) {
            if is_fp32(format) {
                (format, SrcType::Tf32)
            } else {
                (format, SrcType::Bf16)
            }
        }
        match self {
            SrcRoute::Tf32FromFp32 => (
                (TileFormat::FP32, SrcType::Tf32),
                (TileFormat::FP32, SrcType::Tf32),
            ),
            SrcRoute::Bf16FromFp32 => (
                (TileFormat::FP32, SrcType::Bf16),
                (TileFormat::FP32, SrcType::Bf16),
            ),
            SrcRoute::Bf16FromBf16 => (
                (TileFormat::BF16, SrcType::Bf16),
                (TileFormat::BF16, SrcType::Bf16),
            ),
            SrcRoute::Bfp(f) => {
                let f = TileFormat::new(f.l1_format());
                ((f, SrcType::Bf16), (f, SrcType::Bf16))
            }
            SrcRoute::Edges { a, b } => (edge(a), edge(b)),
        }
    }

    /// The fidelity that takes every mantissa bit this route's operands bring into `Src`
    /// ([`Fidelity::full_precision`]): fewer phases than [`Fidelity::HiFi4`] where an edge brings
    /// fewer bits (BF16, BFP), the same bits (hypothesis H3, gates `step238`, `step239`,
    /// `step241`). [`Fidelity::HiFi4`] where no count takes every bit (TF32 in `SrcA`).
    pub const fn full_precision(self) -> Fidelity {
        let (a, b) = self.src_types();
        match Fidelity::full_precision(a, b) {
            Some(f) => f,
            None => Fidelity::HiFi4,
        }
    }

    /// Both operands' slots in a GDDR-staged plan's L1.
    pub const fn slots(self) -> Slots {
        Slots {
            a: self.a_slot(),
            b: self.b_slot(),
        }
    }
}
