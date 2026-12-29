//! The bounded exponential on the SFPU.

use crate::code::Code;
use crate::sfpu::{ConfigLReg, Format, LReg, Program};

/// The base-2 exponent the exponential is held above: a masked key's weight is `2^-120`, at most
/// `2^(-120 + 87)` of the smallest seen one's.
pub const EXP_FLOOR: f64 = -120.0;

/// `2^-g` on `[-1/2, 1/2]` as `1 + g (C1 + g (C2 + g C3))`, relative error below [`EXP_ERROR`].
const EXP_C: [u32; 3] = [0xbf31_7afe, 0x3e78_062a, 0xbd61_510d];
/// The polynomial's largest relative error (`exp_is_within_its_bound` measures the program's).
pub const EXP_ERROR: f64 = 1.05e-4;
/// `1.5 * 2^23`: adding it rounds to an integer in the low mantissa bits.
const EXP_MAGIC: u32 = 0x4b40_0000;

/// The registers of the two row groups the exponential takes at once: the score and then its
/// polynomial, the rounded exponent, the fraction.
const GROUPS: [[LReg; 3]; 2] = [
    [LReg::L0, LReg::L1, LReg::L2],
    [LReg::L3, LReg::L4, LReg::L5],
];
const SCALE: LReg = LReg::L6;
const MAGIC: LReg = LReg::L7;
const C1: ConfigLReg = ConfigLReg::L11;
const C2: ConfigLReg = ConfigLReg::L12;
const C3: ConfigLReg = ConfigLReg::L13;
const FLOOR: ConfigLReg = ConfigLReg::L14;

/// The role that exponentiates a block's scores. The results are the same bits.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ExpOn {
    /// The math role, after a subblock's products.
    Math,
    /// The pack role, before it packs them, while the math role multiplies into the other half of
    /// `Dst`; and in fewer instructions ([`Program::interleaved`], the floor in a register).
    Pack,
}

/// Where an op of `items` tile rows of queries, over all heads, exponentiates on `units` units. A row
/// whose keys are cut in pieces for several units is one item.
///
/// `Pack` makes the arithmetic shorter: 960 rows of 16 heads (480 items) over 4,800 to 263,040 keys
/// take 11 to 14% less. But a round's 15 items, whose units each read keys of their own, get slower,
/// by 7% from 66,240 keys (card 0, 120 units, 2026-12-25; `1798209515`..`1798209654`), at every block
/// length tried. Nothing between was timed: only an op with an item a unit or more takes `Pack`.
pub fn exp_on(items: usize, units: usize) -> ExpOn {
    match items >= units {
        true => ExpOn::Pack,
        false => ExpOn::Math,
    }
}

/// The registers [`exp_code`] reads, set once a kernel: nothing between two tiles writes them.
pub(super) fn exp_constants(p: &mut Program, scale: f32, on: ExpOn) {
    p.constant(C1, EXP_C[0]);
    p.constant(C2, EXP_C[1]);
    p.constant(C3, EXP_C[2]);
    if on == ExpOn::Pack {
        p.constant(FLOOR, score_floor(scale).to_bits());
    }
    p.loadi_bits(MAGIC, EXP_MAGIC);
    p.loadi(SCALE, log2_scale(scale));
}

/// The factor a score takes to its base-2 exponent.
fn log2_scale(scale: f32) -> f32 {
    (f64::from(scale) * std::f64::consts::LOG2_E) as f32
}

/// The score [`exp_code`] holds its argument above: `EXP_FLOOR` over the factor, its low 16 bits
/// dropped (towards zero), so one instruction loads it.
pub(super) fn score_floor(scale: f32) -> f32 {
    let x = (EXP_FLOOR / f64::from(log2_scale(scale))) as f32;
    f32::from_bits(x.to_bits() & 0xffff_0000)
}

/// `Dst` rows `at..at + 64`, `e^(x scale)` in place: `y = x scale log2 e`, `n = round(y)`, `g = n - y`,
/// `2^-g` by its cubic and `n` added to the exponent. Two row groups in turn, so that the
/// second's instruction fills the cycle the first's takes to land.
pub(super) fn exp_rows(p: &mut Program, scale: f32, at: u32, on: ExpOn) {
    let floor = score_floor(scale);
    if on == ExpOn::Pack {
        p.interleaved();
    }
    p.for_each_two_row_groups(64, |p, o| {
        let both = |p: &mut Program, step: &dyn Fn(&mut Program, u32, [LReg; 3])| {
            for (o, r) in [at + o, at + o + 2].into_iter().zip(GROUPS) {
                step(p, o, r);
            }
        };
        both(p, &|p, o, [x, t, _]| {
            p.load(x, Format::Fp32, o);
            if on == ExpOn::Math {
                p.loadi(t, floor);
            }
        });
        both(p, &|p, _, [x, t, _]| match on {
            ExpOn::Math => p.min_max(t, x),
            ExpOn::Pack => p.at_least(x, FLOOR),
        });
        both(p, &|p, _, [x, t, _]| p.mad(x, SCALE, MAGIC, t));
        both(p, &|p, _, [_, t, g]| p.sub(t, MAGIC, g));
        // `n` into the exponent field: the magic number's own bits leave at the top.
        both(p, &|p, _, [_, t, _]| p.shl(t, 23, t));
        both(p, &|p, _, [x, _, g]| p.nmad(x, SCALE, g, g));
        both(p, &|p, _, [x, _, g]| p.mad(g, C3.lreg(), C2.lreg(), x));
        both(p, &|p, _, [x, _, g]| p.mad(x, g, C1.lreg(), x));
        both(p, &|p, _, [x, _, g]| p.mad(x, g, LReg::ONE, x));
        both(p, &|p, _, [x, t, _]| p.iadd(t, x));
        both(p, &|p, o, [x, ..]| p.store(x, Format::Fp32, o));
    });
}

/// The exponential of a tile at `Dst` rows 0..64 as one program, constants and rows: what a gate
/// interprets.
pub fn exp_code(scale: f32, on: ExpOn) -> Code {
    let mut p = Program::new();
    exp_constants(&mut p, scale, on);
    exp_rows(&mut p, scale, 0, on);
    p.finish_code()
}
