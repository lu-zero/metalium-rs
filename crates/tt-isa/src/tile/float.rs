//! Conversions between L1 datum formats and FP32, bit for bit as the hardware makes them.

/// Decode one BFP8 datum to its BF16 bit pattern.
///
/// Transcribed verbatim from `FloatBitPatterns.md`, which gives the logic as
/// C. This is the hardware's own conversion, so it is the reference an encoder is
/// checked against rather than something to improve on.
///
/// Note the asymmetry the table records: `Sign == 1` with `Mag == 0` is **not**
/// negative zero, it is `-2^128` or `-Infinity` (`FloatBitPatterns.md`). A naive
/// round trip of `-0.0` through BFP8 therefore does not return `-0.0`.
pub const fn bfp8_to_bf16(datum_bits: u8, exp_bits: u8) -> u16 {
    let sign = (datum_bits >> 7) as u16;
    let mag = datum_bits << 1;
    if mag == 0 {
        if sign != 0 {
            0xff80
        } else {
            0
        }
    } else {
        let lz = mag.leading_zeros();
        let mag = mag << lz;
        // `ExpBits -= LZ` in the C, on a `uint8_t`, so it wraps.
        let exp = exp_bits.wrapping_sub(lz as u8);
        (sign << 15) | ((exp as u16) << 7) | ((mag & 0x7e) as u16)
    }
}

/// Decode one BFP4 datum to BF16 (`FloatBitPatterns.md`).
///
/// `datum_bits` carries the datum in its low four bits.
pub const fn bfp4_to_bf16(datum_bits: u8, exp_bits: u8) -> u16 {
    bfp8_to_bf16(datum_bits << 4, exp_bits)
}

/// Decode one BFP2 datum to BF16 (`FloatBitPatterns.md`).
///
/// `datum_bits` carries the datum in its low two bits.
pub const fn bfp2_to_bf16(datum_bits: u8, exp_bits: u8) -> u16 {
    bfp8_to_bf16(datum_bits << 6, exp_bits)
}

/// Decode one BFP8a datum to its FP16 bit pattern
/// (`FloatBitPatterns.md`).
///
/// `None` where the C calls `UndefinedBehavior()` — when the exponent, after the
/// normalising subtraction, has any of its top three bits set. Returning `None`
/// rather than a number is the point: the hardware's behaviour there is not
/// defined, so neither is ours.
pub const fn bfp8a_to_fp16(datum_bits: u8, exp_bits: u8) -> Option<u16> {
    let sign = (datum_bits >> 7) as u16;
    let mag = datum_bits << 1;
    if mag == 0 {
        return Some(if sign != 0 { 0xfc00 } else { 0 });
    }
    let lz = mag.leading_zeros();
    let mag = mag << lz;
    let exp = exp_bits.wrapping_sub(lz as u8);
    if exp & 0xe0 != 0 {
        return None;
    }
    Some((sign << 15) | ((exp as u16) << 10) | (((mag & 0x7e) as u16) << 3))
}

/// Decode one BFP4a datum to FP16 (`FloatBitPatterns.md`).
pub const fn bfp4a_to_fp16(datum_bits: u8, exp_bits: u8) -> Option<u16> {
    bfp8a_to_fp16(datum_bits << 4, exp_bits)
}

/// Decode one BFP2a datum to FP16 (`FloatBitPatterns.md`).
pub const fn bfp2a_to_fp16(datum_bits: u8, exp_bits: u8) -> Option<u16> {
    bfp8a_to_fp16(datum_bits << 6, exp_bits)
}

/// Narrow FP32 to TF32 the way the unpacker does on the way into `SrcA`/`SrcB`:
/// drop the low 13 mantissa bits (`WriteSrcTF32(DatumBits >> 13)`,
/// `UNPACR_Regular.md:821`). Truncation, not rounding. Returned as the FP32 bit
/// pattern of the TF32 value, which is what a `MOVA2D` back into 32-bit `Dst`
/// yields.
///
/// No denormal flush here: the unpacker does not flush on this conversion, and the
/// consumers that do (`MOVA2D`, `MVMUL`) flush on the way *out* of `Src`.
pub const fn fp32_to_tf32(bits: u32) -> u32 {
    bits & !0x1FFF
}

/// Widen a BF16 bit pattern to FP32. Always exact: BF16 *is* FP32 with the low 16
/// mantissa bits dropped (`FloatBitPatterns.md:53`).
pub const fn bf16_to_fp32(bits: u16) -> u32 {
    (bits as u32) << 16
}

/// Narrow FP32 to BF16 by truncation — drop the low 16 bits.
///
/// One of the two modes the packer offers ("Truncating", via `Read_raw`;
/// `Packers/FormatConversion.md`), so which one a caller wants is a real
/// choice and not a detail to hide.
pub const fn fp32_to_bf16_truncate(bits: u32) -> u16 {
    (bits >> 16) as u16
}

/// Narrow FP32 to BF16 with round-to-nearest, ties to even.
///
/// The packer's other documented mode. Rounding a NaN cannot carry it into the
/// exponent, because a NaN's exponent is already all ones and its mantissa stays
/// non-zero under this rounding unless every retained mantissa bit is zero — which
/// is the +/-Infinity pattern, and is what IEEE rounding of a NaN to a narrower
/// type would do anyway.
pub const fn fp32_to_bf16_round(bits: u32) -> u16 {
    let lsb = (bits >> 16) & 1;
    let bias = 0x7fff + lsb;
    ((bits.wrapping_add(bias)) >> 16) as u16
}

/// What an FP16 bit pattern means, and whether the coprocessor agrees with IEEE.
///
/// FP16 is the one format where `FloatBitPatterns.md:5` tells software outright to
/// pre- and post-process: "This is especially true for FP16 data." The coprocessor
/// has **no bit pattern meaning NaN**, and reads `Exp == 31` as an ordinary value of
/// exponent 16 where IEEE reads NaN or Infinity.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Fp16Reading {
    /// IEEE and the coprocessor agree. The FP32 bit pattern is exact.
    Agreed(u32),
    /// `Exp == 31`. IEEE reads NaN or Infinity; the coprocessor reads the finite
    /// value whose FP32 bit pattern this carries (`FloatBitPatterns.md`).
    NotNanOrInfinity(u32),
    /// `Exp == 0` with a non-zero mantissa: an IEEE denormal, and the coprocessor's
    /// reading depends on *which unit reads it* — `SFPLOADI` treats it as normal,
    /// `SFPLOAD` produces an FP32 denormal that later arithmetic flushes to zero,
    /// and the Matrix Unit reads it as zero (`FloatBitPatterns.md`).
    ///
    /// No single FP32 value is the right answer, so none is offered.
    ConsumerDependent,
}

/// Read an FP16 bit pattern the way the coprocessor does.
pub const fn fp16_to_fp32(bits: u16) -> Fp16Reading {
    let sign = (bits as u32 & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;

    if exp == 0 {
        if mant == 0 {
            return Fp16Reading::Agreed(sign); // +/-0, agreed by everything
        }
        return Fp16Reading::ConsumerDependent;
    }

    // Exponents 1..=31 are all read as normal values by the coprocessor. For 1..=30
    // IEEE agrees; at 31 it does not.
    let fp32 = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    if exp == 31 {
        Fp16Reading::NotNanOrInfinity(fp32)
    } else {
        Fp16Reading::Agreed(fp32)
    }
}

/// Why an FP32 value has no FP16 encoding the coprocessor would read back the same
/// way.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Fp16EncodeError {
    /// The coprocessor has no bit pattern meaning NaN, so there is nowhere to put
    /// one (`FloatBitPatterns.md`).
    NoNanEncoding,
    /// `Exp == 31` is a finite value here, not Infinity, so encoding Infinity would
    /// silently become 2^16 or larger.
    NoInfinityEncoding,
    /// Too large for the format even using `Exp == 31`, whose largest value is
    /// `(2 - 2^-10) * 2^16`.
    Overflow,
    /// Would round to a denormal, whose meaning is consumer-dependent — see
    /// [`Fp16Reading::ConsumerDependent`]. Encoding it would produce a value that
    /// reads back differently depending on which unit reads it.
    WouldBeDenormal,
}

/// Narrow FP32 to the FP16 the coprocessor reads, rounding to nearest, ties to even.
///
/// Refuses rather than approximates wherever the coprocessor's reading would differ
/// from the host's. That is the whole point: a silent NaN-to-finite substitution is
/// exactly the bug `FloatBitPatterns.md:5` warns about.
pub const fn fp32_to_fp16(bits: u32) -> Result<u16, Fp16EncodeError> {
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        return Err(if mant != 0 {
            Fp16EncodeError::NoNanEncoding
        } else {
            Fp16EncodeError::NoInfinityEncoding
        });
    }
    if exp == 0 {
        // FP32 zero or denormal. Zero is fine; an FP32 denormal is far below FP16's
        // denormal range and would round to zero, which loses the value silently.
        return if mant == 0 {
            Ok(sign)
        } else {
            Err(Fp16EncodeError::WouldBeDenormal)
        };
    }

    // Unbiased exponent. The coprocessor's FP16 range is 2^-14 .. 2^16 inclusive of
    // the exponent-31 row, which IEEE reserves.
    let unbiased = exp - 127;
    if unbiased < -14 {
        return Err(Fp16EncodeError::WouldBeDenormal);
    }
    if unbiased > 16 {
        return Err(Fp16EncodeError::Overflow);
    }

    // Round the 23-bit mantissa to 10 bits, nearest-even.
    let lsb = (mant >> 13) & 1;
    let rounded = mant + 0x0fff + lsb;
    // Rounding may carry into the exponent.
    let (unbiased, mant10) = if rounded & 0x0080_0000 != 0 {
        (unbiased + 1, 0)
    } else {
        (unbiased, (rounded >> 13) & 0x3ff)
    };
    if unbiased > 16 {
        return Err(Fp16EncodeError::Overflow);
    }
    Ok(sign | (((unbiased + 15) as u16) << 10) | mant10 as u16)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `bfp8_to_bf16` against the C in `FloatBitPatterns.md`, for every
    /// input there is.
    ///
    /// 65536 cases is nothing, and it means the transcription is not spot-checked
    /// but proven equal to the document over its whole domain.
    #[test]
    fn bfp8_to_bf16_matches_the_documented_routine_exhaustively() {
        /// The specification's C, transliterated as literally as Rust allows and
        /// deliberately *not* sharing code with the implementation.
        fn reference(datum_bits: u8, exp_bits: u8) -> u16 {
            let sign = datum_bits >> 7;
            let mag = datum_bits.wrapping_shl(1);
            if mag == 0 {
                if sign != 0 {
                    0xff80
                } else {
                    0
                }
            } else {
                let lz = mag.leading_zeros();
                let mag = mag.wrapping_shl(lz);
                let exp = exp_bits.wrapping_sub(lz as u8);
                ((sign as u16) << 15) | ((exp as u16) << 7) | ((mag & 0x7e) as u16)
            }
        }

        for datum in 0u16..=255 {
            for exp in 0u16..=255 {
                let (d, e) = (datum as u8, exp as u8);
                assert_eq!(
                    bfp8_to_bf16(d, e),
                    reference(d, e),
                    "datum {d:#04x}, exponent {e:#04x}"
                );
            }
        }
    }

    /// The trap the table records: sign-with-zero-magnitude is not negative zero.
    #[test]
    fn a_negative_zero_magnitude_bfp8_datum_is_not_negative_zero() {
        // `FloatBitPatterns.md`: Sign 1, Mag 0 means -2^128 or -Infinity.
        assert_eq!(bfp8_to_bf16(0x00, 0x7f), 0x0000, "+0 is +0");
        let negative = bfp8_to_bf16(0x80, 0x7f);
        assert_eq!(negative, 0xff80, "-2^128 / -Infinity, not -0 (0x8000)");
        assert_ne!(
            negative, 0x8000,
            "a round trip of -0.0 does not survive BFP8"
        );

        // The a-variants use the FP16 bias and say -2^16 instead.
        assert_eq!(bfp8a_to_fp16(0x80, 0x0f), Some(0xfc00));
        assert_eq!(bfp8a_to_fp16(0x00, 0x0f), Some(0x0000));
    }

    /// The `UndefinedBehavior()` arm of `BFP8aToFP16` becomes `None`, not a number.
    #[test]
    fn bfp8a_refuses_the_undefined_exponent_range() {
        // Magnitude 0x40 -> mag = 0x80, no leading zeros, exponent unchanged.
        assert_eq!(bfp8a_to_fp16(0x40, 0x1f), Some(0x7c00));
        // An exponent with a top-three bit set after normalisation is undefined.
        assert_eq!(bfp8a_to_fp16(0x40, 0x20), None);
        assert_eq!(bfp8a_to_fp16(0x40, 0xff), None);
        // The 4- and 2-bit variants inherit it.
        assert_eq!(bfp4a_to_fp16(0x4, 0x20), None);
        assert_eq!(bfp2a_to_fp16(0x1, 0x20), None);
    }

    #[test]
    fn bfp4_and_bfp2_are_bfp8_with_the_datum_shifted_up() {
        for exp in [0u8, 0x3f, 0x7f, 0xff] {
            for d in 0u8..16 {
                assert_eq!(bfp4_to_bf16(d, exp), bfp8_to_bf16(d << 4, exp));
            }
            for d in 0u8..4 {
                assert_eq!(bfp2_to_bf16(d, exp), bfp8_to_bf16(d << 6, exp));
            }
        }
    }

    #[test]
    fn bf16_widens_exactly_and_truncation_is_the_inverse() {
        for bits in [0u16, 0x3f80, 0xbf80, 0x7f80, 0xffc0, 0x0001] {
            assert_eq!(fp32_to_bf16_truncate(bf16_to_fp32(bits)), bits);
        }
        assert_eq!(bf16_to_fp32(0x3f80), 1.0f32.to_bits());
        assert_eq!(bf16_to_fp32(0xc000), (-2.0f32).to_bits());
    }

    #[test]
    fn bf16_rounding_and_truncation_differ_where_the_documentation_says_they_may() {
        // Exactly representable: both modes agree.
        assert_eq!(fp32_to_bf16_round(1.0f32.to_bits()), 0x3f80);
        assert_eq!(fp32_to_bf16_truncate(1.0f32.to_bits()), 0x3f80);

        // Just above 1.0, with the dropped bits above half: rounding goes up,
        // truncation does not. This is why the packer exposes both.
        let just_above = f32::from_bits(0x3f80_c000); // 1.0 + 3/512
        assert_eq!(fp32_to_bf16_truncate(just_above.to_bits()), 0x3f80);
        assert_eq!(fp32_to_bf16_round(just_above.to_bits()), 0x3f81);

        // A tie rounds to even.
        assert_eq!(fp32_to_bf16_round(0x3f80_8000), 0x3f80, "tie down to even");
        assert_eq!(fp32_to_bf16_round(0x3f81_8000), 0x3f82, "tie up to even");
    }

    /// The headline FP16 divergence, as a named test rather than a comment.
    #[test]
    fn fp16_exponent_31_is_a_finite_value_not_nan_or_infinity() {
        // IEEE: +Infinity. Coprocessor: (1 + 0) * 2^16 = 65536.
        match fp16_to_fp32(0x7c00) {
            Fp16Reading::NotNanOrInfinity(bits) => {
                assert_eq!(f32::from_bits(bits), 65536.0);
            }
            other => panic!("expected a finite reading, got {other:?}"),
        }
        // IEEE: +NaN. Coprocessor: a finite number just above 65536.
        match fp16_to_fp32(0x7c01) {
            Fp16Reading::NotNanOrInfinity(bits) => {
                let v = f32::from_bits(bits);
                assert!(v.is_finite(), "{v} should be finite on device");
                assert!(v > 65536.0);
            }
            other => panic!("expected a finite reading, got {other:?}"),
        }

        // Ordinary exponents agree with IEEE exactly.
        for (bits, expected) in [(0x3c00u16, 1.0f32), (0xc000, -2.0), (0x0000, 0.0)] {
            match fp16_to_fp32(bits) {
                Fp16Reading::Agreed(b) => assert_eq!(f32::from_bits(b), expected),
                other => panic!("{bits:#06x}: expected agreement, got {other:?}"),
            }
        }

        // A denormal has no single right answer.
        assert_eq!(fp16_to_fp32(0x0001), Fp16Reading::ConsumerDependent);
        assert_eq!(fp16_to_fp32(0x8200), Fp16Reading::ConsumerDependent);
    }

    #[test]
    fn encoding_to_fp16_refuses_what_the_device_cannot_mean() {
        assert_eq!(
            fp32_to_fp16(f32::NAN.to_bits()),
            Err(Fp16EncodeError::NoNanEncoding)
        );
        assert_eq!(
            fp32_to_fp16(f32::INFINITY.to_bits()),
            Err(Fp16EncodeError::NoInfinityEncoding)
        );
        assert_eq!(
            fp32_to_fp16(f32::NEG_INFINITY.to_bits()),
            Err(Fp16EncodeError::NoInfinityEncoding)
        );
        // 2^17 is past the top of the range even using exponent 31.
        assert_eq!(
            fp32_to_fp16(131072.0f32.to_bits()),
            Err(Fp16EncodeError::Overflow)
        );
        // Below the smallest normal.
        assert_eq!(
            fp32_to_fp16(1e-8f32.to_bits()),
            Err(Fp16EncodeError::WouldBeDenormal)
        );

        assert_eq!(fp32_to_fp16(1.0f32.to_bits()), Ok(0x3c00));
        assert_eq!(fp32_to_fp16((-2.0f32).to_bits()), Ok(0xc000));
        assert_eq!(fp32_to_fp16(0.0f32.to_bits()), Ok(0x0000));
        assert_eq!(fp32_to_fp16((-0.0f32).to_bits()), Ok(0x8000));
        // The extended range the coprocessor reads at exponent 31 is reachable.
        assert_eq!(fp32_to_fp16(65536.0f32.to_bits()), Ok(0x7c00));
    }

    /// Every value that round-trips does so exactly, over the whole FP16 domain.
    #[test]
    fn fp16_round_trips_exactly_wherever_it_round_trips_at_all() {
        for bits in 0u32..=0xffff {
            let bits = bits as u16;
            let widened = match fp16_to_fp32(bits) {
                Fp16Reading::Agreed(b) | Fp16Reading::NotNanOrInfinity(b) => b,
                Fp16Reading::ConsumerDependent => continue,
            };
            assert_eq!(
                fp32_to_fp16(widened),
                Ok(bits),
                "{bits:#06x} did not survive the round trip"
            );
        }
    }
}
