//! The order a `K`-tile pair's `MVMUL`s take, and the code every pair of a product shares for it.

use super::live_rows::LiveRows;
use super::prelude::{MATH_AM_FI, MATH_AM_GROUP, MATH_AM_HALF, MATH_AM_PHASE};
use super::probes::{half_whole_srcb, PROBE_THROTTLE};
use super::src_route::SrcFormats;
use super::{tile_descriptor, Fidelity, FACE_DATUMS};
use crate::datapath::{config_program, src_thread_config, unpack_src_config, Unpacker};
use crate::loops::Item;
use tt_isa::backend::ConfigWords;
use tt_isa::cfg::generated::{alu, thcon, thread};
use tt_isa::format::{Src, SrcType, TileFormat};
use tt_isa::isa::generated::encode;
use tt_isa::isa::Instruction;
use tt_isa::matrix::{Banks, Loaded};
use tt_isa::tile::L1Format;

/// What every tile pair of a product shares, built once: the unpack role's prelude and the `Src`
/// configuration it writes (`words`, which a reload writes again after unpacking a prior to
/// `Dst`), the pair's face block on the unpack role (`ub`, 24 words: the replay buffer holds it with
/// [`gpr_step`]), and the pair on the math role.
pub(crate) struct PairCode {
    pub(crate) prelude: Vec<Instruction>,
    pub(crate) words: ConfigWords,
    pub(crate) ub: Vec<Instruction>,
    pub(crate) pair_math: Vec<Item>,
    /// The math role's address modifiers the order needs beyond [`math_prelude`]'s, written
    /// after it.
    pub(crate) math_mods: Vec<Instruction>,
    /// The unpackers' `X` ranges (and `Z` where an operand is unpacked whole), in the prelude
    /// and again after a reload's `UnpackToDst`.
    pub(crate) adc: Vec<Instruction>,
}

/// The order a K-tile pair's `MVMUL`s take (`docs/guide/matmul.md`). Every
/// order gives each `Dst` 8x16 block the same terms in the same order -- `k'`, then the phases
/// -- so every order's products are the same bits ([`order`]'s checker holds each to
/// [`order::canonical`]); they differ in how close together the `MVMUL`s on one block come
/// (`Dst.md`: a block written is not read again for four cycles) and in the unpacks.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PairOrder {
    /// A block's phases back to back, a face at a time: twelve face unpacks a pair.
    Faces,
    /// The same unpacks, each `SrcB` half's phases interleaved with the other half's: two
    /// blocks between a block's `MVMUL`s rather than none.
    PhasesOuter,
    /// [`PairOrder::Tiles`] where both operands' unpacks are measured whole on silicon
    /// ([`TileFormat::whole_tile_unpack`]: FP32 through TF32, and BF16 or BFP as it is, in either
    /// `Src`), else [`PairOrder::Faces`]. The tiles kernel is ~1.4-1.9x the faces kernel alone, and
    /// the 1.7B's prefill 7-14% faster (card 1, `docs/guide/matmul.md`).
    Auto,
    /// `B`'s whole tile in `SrcA` rows 0-63 (one 1,024-datum unpack, each face once a pair),
    /// `A`'s faces one at a time in `SrcB`: five unpacks a pair, four `Dst` blocks between a
    /// block's `MVMUL`s, phases outer. A probe until silicon licenses `SrcA` past row 16
    /// (`docs/guide/matmul.md`).
    SrcAWhole,
    /// `A`'s whole tile in `SrcB` rows 0-63 (or its first face row in 0-31), `B`'s faces one at
    /// a time in `SrcA`: five unpacks a pair. A probe, as [`PairOrder::SrcAWhole`].
    SrcBWhole,
    /// Both tiles whole, `B`'s in `SrcA` and `A`'s in `SrcB`: two unpacks a pair, every `Dst`
    /// block of the output between a block's `MVMUL`s. A probe, as [`PairOrder::SrcAWhole`].
    Tiles,
}

impl PairOrder {
    /// Every order, the faces order first.
    pub const ALL: [PairOrder; 6] = [
        PairOrder::Faces,
        PairOrder::PhasesOuter,
        PairOrder::Auto,
        PairOrder::SrcAWhole,
        PairOrder::SrcBWhole,
        PairOrder::Tiles,
    ];

    /// Which operands an order holds whole: `(B in SrcA, A in SrcB)`.
    pub(super) fn whole(self) -> Option<(bool, bool)> {
        match self {
            PairOrder::SrcAWhole => Some((true, false)),
            PairOrder::SrcBWhole => Some((false, true)),
            PairOrder::Tiles => Some((true, true)),
            _ => None,
        }
    }

    /// The order a product of `fmts` takes: [`PairOrder::Auto`] holds both tiles whole where each
    /// operand's format and `Src` type license it ([`TileFormat::whole_tile_unpack`], measured),
    /// else takes the faces order.
    pub(super) fn resolve(self, fmts: SrcFormats) -> PairOrder {
        match self {
            PairOrder::Auto => {
                let whole = |format: L1Format, out: u32, src: Src| {
                    let format = TileFormat::new(format);
                    [SrcType::Tf32, SrcType::Bf16, SrcType::Fp16]
                        .into_iter()
                        .find(|&to| format.src_codes(to).is_some_and(|(_, o)| o == out))
                        .is_some_and(|to| format.whole_tile_unpack(to, src))
                };
                if whole(fmts.a, fmts.a_out, Src::B) && whole(fmts.b, fmts.b_out, Src::A) {
                    PairOrder::Tiles
                } else {
                    PairOrder::Faces
                }
            }
            o => o,
        }
    }
}

static PAIR_ORDER: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(u8::MAX);

/// The pair order products are built with: [`set_pair_order`]'s, else `TT_PAIR_ORDER`
/// (`faces`, `phases`, `auto`, and the probes `srca`, `srcb`, `tiles`), else [`PairOrder::Auto`].
pub fn pair_order() -> PairOrder {
    use std::sync::atomic::Ordering::Relaxed;
    #[cfg(test)]
    if let Some(o) = ORDER_HERE.get() {
        return o;
    }
    let decode = |v: u8| match v {
        0 => Some(PairOrder::Faces),
        1 => Some(PairOrder::PhasesOuter),
        2 => Some(PairOrder::Auto),
        3 => Some(PairOrder::SrcAWhole),
        4 => Some(PairOrder::SrcBWhole),
        5 => Some(PairOrder::Tiles),
        _ => None,
    };
    if let Some(o) = decode(PAIR_ORDER.load(Relaxed)) {
        return o;
    }
    let o = match std::env::var("TT_PAIR_ORDER").as_deref() {
        Ok("faces") => PairOrder::Faces,
        Ok("phases") => PairOrder::PhasesOuter,
        Ok("auto") | Err(_) => PairOrder::Auto,
        Ok("srca") => PairOrder::SrcAWhole,
        Ok("srcb") => PairOrder::SrcBWhole,
        Ok("tiles") => PairOrder::Tiles,
        Ok(other) => panic!("TT_PAIR_ORDER={other}: faces, phases, auto, srca, srcb or tiles"),
    };
    set_pair_order(o);
    o
}

#[cfg(test)]
thread_local! {
    /// A host test's own order, on its own thread: tests run side by side in one process.
    pub(crate) static ORDER_HERE: std::cell::Cell<Option<PairOrder>> = const { std::cell::Cell::new(None) };
}

/// Build every product's pairs in `order`, process-wide. The program caches key on it.
pub fn set_pair_order(order: PairOrder) {
    let v = match order {
        PairOrder::Faces => 0,
        PairOrder::PhasesOuter => 1,
        PairOrder::Auto => 2,
        PairOrder::SrcAWhole => 3,
        PairOrder::SrcBWhole => 4,
        PairOrder::Tiles => 5,
    };
    PAIR_ORDER.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// Address modifiers of [`PairOrder::PhasesOuter`], beside [`math_prelude`]'s: the next `SrcB`
/// half at the same phase, and back to the first half at the next phase.
pub const MATH_AM_NEXT_HALF: u32 = 5;
pub const MATH_AM_NEXT_PHASE: u32 = 6;

fn phases_outer_mods() -> Vec<Instruction> {
    use thread::*;
    vec![
        crate::datapath::thread_entry(ADDR_MOD_AB_SEC5_SrcBIncr, 8),
        crate::datapath::thread_entry(ADDR_MOD_DST_SEC5_DestIncr, 0),
        crate::datapath::thread_entry(ADDR_MOD_AB_SEC6_SrcBClear, 1),
        crate::datapath::thread_entry(ADDR_MOD_DST_SEC6_FidelityIncr, 1),
    ]
}

/// [`PairCode`] for a product whose first pair is in the slots at `(a0, b0)` (the bases its
/// configuration names until a retarget moves them).
pub(crate) fn pair_code(
    (a0, b0): (u64, u64),
    fmts: SrcFormats,
    fidelity: Fidelity,
    b_transposed: bool,
    live: LiveRows,
) -> PairCode {
    let mut prelude = src_thread_config();
    let mut words = ConfigWords::new();
    unpack_src_config(
        &mut words,
        Unpacker::SrcA,
        tile_descriptor(fmts.b),
        TileFormat::new(fmts.b).image_at(b0),
        fmts.b_out,
    );
    if b_transposed {
        tt_isa::unpacker::stage_transpose(&mut words, false).expect("a Src unpack");
    }
    unpack_src_config(
        &mut words,
        Unpacker::SrcB,
        tile_descriptor(fmts.a),
        TileFormat::new(fmts.a).image_at(a0),
        fmts.a_out,
    );
    words.set(alu::ALU_ACC_CTRL_Fp32_enabled, 1).unwrap();
    words
        .set(alu::ALU_ACC_CTRL_Zero_Flag_disabled_src, 0)
        .unwrap();
    let throttle = PROBE_THROTTLE.load(std::sync::atomic::Ordering::Relaxed);
    if throttle != 0 {
        words
            .set(thcon::THCON_SEC0_REG2_Throttle_mode, throttle & 0xff)
            .unwrap()
            .set(thcon::THCON_SEC1_REG2_Throttle_mode, throttle >> 8)
            .unwrap();
    }
    prelude.extend(config_program(&words));
    let order = pair_order().resolve(fmts);
    if let Some(whole) = order.whole() {
        return whole_pair_code(prelude, words, whole, fidelity, b_transposed, live);
    }
    let adc: Vec<Instruction> = [Unpacker::SrcA, Unpacker::SrcB]
        .map(|u| crate::datapath::set_adc_x(u, 0, FACE_DATUMS - 1))
        .to_vec();
    prelude.extend(adc.iter().copied());
    let base = encode::UnpacrRegular::ZERO.multi_context_mode(1);
    let phases = fidelity.phases();
    let (face_rows, halves) = (live.face_rows(), live.halves());
    // Each `MVMUL` names its `Dst` row within its `fi` -- the same for both --
    // and the RWCs' `Dst` holds the `fi`'s base, which only the last `MVMUL`
    // of an `fi` moves ([`math_prelude`], `MATH_AM_*`).
    let mv = |row: u32, am: u32| encode::Mvmul::ZERO.dst_row(row).addr_mod(am);
    // One `MVMUL` group into rows `dst..dst + 8 halves` of the `fi` -- each
    // `SrcB` half it computes, every phase -- all but its last `MVMUL`, which
    // the caller issues at `dst + 8 (halves - 1)` with the group's flips and
    // its end.
    // With the phases outer, a group's `MVMUL`s alternate between its two halves (with one
    // phase or one half there is nothing to interleave).
    let outer = order == PairOrder::PhasesOuter && halves == 2 && phases > 1;
    let group = |out: &mut Vec<Instruction>, dst: u32, mut loaded: Banks<Loaded, Loaded>| {
        if outer {
            for phase in 0..phases {
                let (i, next) = loaded.mvmul(mv(dst, MATH_AM_NEXT_HALF)).unwrap();
                out.push(i);
                loaded = next;
                if phase + 1 < phases {
                    let (i, next) = loaded.mvmul(mv(dst + 8, MATH_AM_NEXT_PHASE)).unwrap();
                    out.push(i);
                    loaded = next;
                }
            }
            return loaded;
        }
        for half in 0..halves {
            let last = if half + 1 < halves {
                phases
            } else {
                phases - 1
            };
            for phase in 0..last {
                let am = if half + 1 < halves && phase + 1 == phases {
                    MATH_AM_HALF
                } else {
                    MATH_AM_PHASE
                };
                let (i, next) = loaded.mvmul(mv(dst + 8 * half, am)).unwrap();
                out.push(i);
                loaded = next;
            }
        }
        loaded
    };
    let zw = |u: Unpacker, face: u32| {
        let z = encode::Setadczw::ZERO.z0(1).z0_val(face);
        match u {
            Unpacker::SrcA => z.u0(1),
            Unpacker::SrcB => z.u1(1),
        }
        .encode()
        .unwrap()
    };
    // One tile pair's face block on the unpack role, and on the math role one
    // `fi` unit -- its two `k` halves, the second ending by moving the `Dst`
    // base on two faces: the same words for every pair and, on the math role,
    // for both `fi` (the banks start and end empty), so built once.
    // `B`'s face `(k, fj)`: the slot's own, or its `(fj, k)` transposed by the unpacker.
    let b_face = |k: u32, fj: u32| if b_transposed { 2 * fj + k } else { 2 * k + fj };
    let mut ub = Vec::new();
    let mut unit: Option<Vec<Instruction>> = None;
    let mut banks = Banks::after_reset();
    let last_row = 8 * (halves - 1);
    for fi in 0..face_rows {
        let mut mb = Vec::new();
        for k in 0..2u32 {
            // `A` is in0 and goes to `SrcB`: its face `(fi, k)`.
            ub.push(zw(Unpacker::SrcB, 2 * fi + k));
            let (u, with_b) = banks.unpack_b(base).unwrap();
            ub.push(u);
            // `B` is in1 and goes to `SrcA`: its faces `(k, fj)`.
            ub.push(zw(Unpacker::SrcA, b_face(k, 0)));
            let (u, both) = with_b.unpack_a(base).unwrap();
            ub.push(u);
            let loaded = group(&mut mb, 0, both);
            let (m, only_b) = loaded.mvmul_release_a(mv(last_row, MATH_AM_GROUP)).unwrap();
            mb.push(m);
            ub.push(zw(Unpacker::SrcA, b_face(k, 1)));
            let (u, both) = only_b.unpack_a(base).unwrap();
            ub.push(u);
            let loaded = group(&mut mb, 16, both);
            let end = if k == 0 { MATH_AM_GROUP } else { MATH_AM_FI };
            let (m, empty) = loaded.mvmul_release_both(mv(16 + last_row, end)).unwrap();
            mb.push(m);
            banks = empty;
        }
        match &unit {
            None => unit = Some(mb),
            Some(u) => debug_assert_eq!(u, &mb, "both `fi` units are the same words"),
        }
    }
    let _ = banks;
    let unit = unit.expect("two units");
    // A pair on the math role: `Dst`, its base, `SrcB` and the phase back to
    // zero, then the unit for each `fi`.
    let pair_math: Vec<Item> = {
        let reset = encode::Setrwc::ZERO
            .src_b(1)
            .src_b_val(0)
            .dst(1)
            .dst_val(0)
            .fidelity(1)
            .encode()
            .unwrap();
        vec![
            Item::I(reset),
            Item::Repeat {
                times: face_rows,
                body: unit.iter().copied().map(Item::I).collect(),
            },
        ]
    };
    PairCode {
        prelude,
        words,
        ub,
        pair_math,
        math_mods: if outer {
            phases_outer_mods()
        } else {
            Vec::new()
        },
        adc,
    }
}

/// One address modifier entry, written whole (`RWCs.md`, `ApplyAddrMod`): each `Src` RWC
/// incremented, or its carry register incremented and copied to it (`cr`), or both cleared; `Dst`
/// likewise; the fidelity phase incremented or cleared.
#[derive(Clone, Copy, Default)]
struct AddrMod {
    a: (u16, bool, bool),
    b: (u16, bool, bool),
    d: (u16, bool),
    f: (u16, bool),
}

impl AddrMod {
    /// Entry `entry`'s two `ThreadConfig` words, every field named.
    fn words(self, entry: u32) -> [Instruction; 2] {
        use tt_isa::backend::ThreadConfigEntry as E;
        let field = |name: String| {
            tt_isa::cfg::generated::ALL_THREAD_CONFIG_FIELDS
                .iter()
                .find(|(n, _)| *n == name)
                .unwrap_or_else(|| panic!("no {name}"))
                .1
        };
        let ab = |f: &str| field(format!("ADDR_MOD_AB_SEC{entry}_{f}"));
        let ds = |f: &str| field(format!("ADDR_MOD_DST_SEC{entry}_{f}"));
        let set = |e: E, f, v: u16| e.set(f, v).expect("the field holds it");
        let mut w = E::zeroed(ab("SrcAIncr").addr32());
        for (f, v) in [
            ("SrcAIncr", self.a.0),
            ("SrcACR", u16::from(self.a.1)),
            ("SrcAClear", u16::from(self.a.2)),
            ("SrcBIncr", self.b.0),
            ("SrcBCR", u16::from(self.b.1)),
            ("SrcBClear", u16::from(self.b.2)),
        ] {
            w = set(w, ab(f), v);
        }
        let mut d = E::zeroed(ds("DestIncr").addr32());
        for (f, v) in [
            ("DestIncr", self.d.0),
            ("DestCR", u16::from(self.d.1)),
            ("FidelityIncr", self.f.0),
            ("FidelityClear", u16::from(self.f.1)),
        ] {
            d = set(d, ds(f), v);
        }
        [w.encode().unwrap(), d.encode().unwrap()]
    }
}

/// [`PairCode`] for an order that holds an operand's tile whole in its `Src` ([`PairOrder::whole`]:
/// `B` in `SrcA`, `A` in `SrcB`), its rows reached through the RWCs: one unpack of the whole tile
/// (1,024 datums; `A`'s first face row alone, 512, where only `fi` 0 is live), and each `MVMUL`'s
/// `Src` rows stepped by address modifiers 1-5 written whole (`math_mods`). Every block takes `k'`,
/// then the phases, as [`order::canonical`] says; the phases are outer to the blocks.
fn whole_pair_code(
    mut prelude: Vec<Instruction>,
    words: ConfigWords,
    (a_whole, b_whole): (bool, bool),
    fidelity: Fidelity,
    b_transposed: bool,
    live: LiveRows,
) -> PairCode {
    let base = encode::UnpacrRegular::ZERO.multi_context_mode(1);
    let phases = fidelity.phases();
    let (n_fi, n_h) = (live.face_rows(), live.halves());
    // `B`'s face `(k, fj)` sits at `SrcA` row 16 z, z its slot's face; `A`'s `(fi, k)` at `SrcB`
    // row 16 (2 fi + k).
    let b_face = |k: u32, fj: u32| if b_transposed { 2 * fj + k } else { 2 * k + fj };
    let (da_fj, da_k) = (16 * b_face(0, 1), 16 * b_face(1, 0));
    let zw = |u: Unpacker, face: u32| {
        let z = encode::Setadczw::ZERO.z0(1).z0_val(face);
        match u {
            Unpacker::SrcA => z.u0(1),
            Unpacker::SrcB => z.u1(1),
        }
        .encode()
        .unwrap()
    };
    let mut adc = Vec::new();
    let a_face_rows = if half_whole_srcb() { 1 } else { n_fi };
    for (u, whole, datums) in [
        (Unpacker::SrcA, a_whole, 4 * FACE_DATUMS),
        (Unpacker::SrcB, b_whole, 2 * a_face_rows * FACE_DATUMS),
    ] {
        if whole {
            adc.push(crate::datapath::set_adc_x(u, 0, datums - 1));
            adc.push(zw(u, 0));
        } else {
            adc.push(crate::datapath::set_adc_x(u, 0, FACE_DATUMS - 1));
        }
    }
    prelude.extend(adc.iter().copied());
    let mv = |row: u32, am: u32| encode::Mvmul::ZERO.dst_row(row).addr_mod(am);
    let none = AddrMod::default();
    // Address modifiers 1-5, by name.
    let (m_h, m_fi, m_fj, m_ph, m_k) = (1, 2, 3, 4, 5);
    let mut mods = [none; 6];
    let mut ub = Vec::new();
    let mut unit = Vec::new();
    let reset = encode::Setrwc::ZERO
        .src_a(1)
        .src_a_val(0)
        .src_b(1)
        .src_b_val(0)
        .dst(1)
        .dst_val(0)
        .fidelity(1)
        .encode()
        .unwrap();
    let (repeats, release) = match (a_whole, b_whole) {
        (true, true) => {
            // Per `k'` (the unit, twice): phase, `fj`, `fi`, half.
            mods[m_h as usize] = AddrMod {
                b: (8, false, false),
                ..none
            };
            mods[m_fi as usize] = AddrMod {
                b: (24, false, false),
                ..none
            };
            mods[m_fj as usize] = AddrMod {
                a: (da_fj as u16, false, false),
                b: (0, true, false),
                ..none
            };
            mods[m_ph as usize] = AddrMod {
                a: (0, true, false),
                b: (0, true, false),
                f: (1, false),
                ..none
            };
            mods[m_k as usize] = AddrMod {
                a: (da_k as u16, true, false),
                b: (16, true, false),
                f: (0, true),
                ..none
            };
            let (u, banks) = Banks::after_reset().unpack_b(base).unwrap();
            ub.push(u);
            let (u, mut loaded) = banks.unpack_a(base).unwrap();
            ub.push(u);
            for p in 0..phases {
                for fj in 0..2 {
                    for fi in 0..n_fi {
                        for h in 0..n_h {
                            let am = if h + 1 < n_h {
                                m_h
                            } else if fi + 1 < n_fi {
                                m_fi
                            } else if fj == 0 {
                                m_fj
                            } else if p + 1 < phases {
                                m_ph
                            } else {
                                m_k
                            };
                            let (i, next) =
                                loaded.mvmul(mv(16 * (2 * fi + fj) + 8 * h, am)).unwrap();
                            unit.push(i);
                            loaded = next;
                        }
                    }
                }
            }
            (2, loaded.release_both().unwrap().0)
        }
        (true, false) => {
            // Per `fi` (the unit): `k'` (a group, `A`'s face), phase, `fj`, half; `Dst` on 32
            // rows an `fi`.
            mods[m_h as usize] = AddrMod {
                b: (8, false, false),
                ..none
            };
            mods[m_fj as usize] = AddrMod {
                a: (da_fj as u16, false, false),
                b: (0, false, true),
                ..none
            };
            mods[m_ph as usize] = AddrMod {
                a: (0, true, false),
                b: (0, false, true),
                f: (1, false),
                ..none
            };
            mods[m_k as usize] = AddrMod {
                a: (da_k as u16, true, false),
                b: (0, false, true),
                f: (0, true),
                ..none
            };
            mods[m_fi as usize] = AddrMod {
                a: (0, false, true),
                b: (0, false, true),
                d: (32, false),
                f: (0, true),
            };
            let (u, mut held) = Banks::after_reset().unpack_a(base).unwrap();
            ub.push(u);
            for fi in 0..n_fi {
                for k in 0..2 {
                    ub.push(zw(Unpacker::SrcB, 2 * fi + k));
                    let (u, mut loaded) = held.unpack_b(base).unwrap();
                    ub.push(u);
                    let mut group = Vec::new();
                    let mut last = None;
                    for p in 0..phases {
                        for fj in 0..2 {
                            for h in 0..n_h {
                                let am = if h + 1 < n_h {
                                    m_h
                                } else if fj == 0 {
                                    m_fj
                                } else if p + 1 < phases {
                                    m_ph
                                } else if k == 0 {
                                    m_k
                                } else {
                                    m_fi
                                };
                                let row = 16 * fj + 8 * h;
                                if p + 1 == phases && fj == 1 && h + 1 == n_h {
                                    last = Some(mv(row, am));
                                } else {
                                    let (i, next) = loaded.mvmul(mv(row, am)).unwrap();
                                    group.push(i);
                                    loaded = next;
                                }
                            }
                        }
                    }
                    let (i, next) = loaded.mvmul_release_b(last.unwrap()).unwrap();
                    group.push(i);
                    held = next;
                    if fi == 0 {
                        unit.extend(group);
                    }
                }
            }
            (n_fi, held.release_a().unwrap().0)
        }
        (false, true) => {
            // Per `k'` (the unit, twice): `fj` (a group, `B`'s face), phase, `fi`, half; `Dst` on
            // 16 rows for `fj` 1.
            mods[m_h as usize] = AddrMod {
                b: (8, false, false),
                ..none
            };
            mods[m_fi as usize] = AddrMod {
                b: (24, false, false),
                ..none
            };
            mods[m_ph as usize] = AddrMod {
                b: (0, true, false),
                f: (1, false),
                ..none
            };
            mods[m_fj as usize] = AddrMod {
                b: (0, true, false),
                d: (16, false),
                f: (0, true),
                ..none
            };
            mods[m_k as usize] = AddrMod {
                b: (16, true, false),
                d: (0, true),
                f: (0, true),
                ..none
            };
            let (u, mut held) = Banks::after_reset().unpack_b(base).unwrap();
            ub.push(u);
            for k in 0..2 {
                for fj in 0..2 {
                    ub.push(zw(Unpacker::SrcA, b_face(k, fj)));
                    let (u, mut loaded) = held.unpack_a(base).unwrap();
                    ub.push(u);
                    let mut group = Vec::new();
                    let mut last = None;
                    for p in 0..phases {
                        for fi in 0..n_fi {
                            for h in 0..n_h {
                                let am = if h + 1 < n_h {
                                    m_h
                                } else if fi + 1 < n_fi {
                                    m_fi
                                } else if p + 1 < phases {
                                    m_ph
                                } else if fj == 0 {
                                    m_fj
                                } else {
                                    m_k
                                };
                                let row = 32 * fi + 8 * h;
                                if p + 1 == phases && fi + 1 == n_fi && h + 1 == n_h {
                                    last = Some(mv(row, am));
                                } else {
                                    let (i, next) = loaded.mvmul(mv(row, am)).unwrap();
                                    group.push(i);
                                    loaded = next;
                                }
                            }
                        }
                    }
                    let (i, next) = loaded.mvmul_release_a(last.unwrap()).unwrap();
                    group.push(i);
                    held = next;
                    if k == 0 {
                        unit.extend(group);
                    }
                }
            }
            (2, held.release_b().unwrap().0)
        }
        (false, false) => unreachable!("an order with nothing whole has its faces"),
    };
    let math_mods = (1..6u32).flat_map(|e| mods[e as usize].words(e)).collect();
    let pair_math = vec![
        Item::I(reset),
        Item::Repeat {
            times: repeats,
            body: unit.into_iter().map(Item::I).collect(),
        },
        Item::I(release),
    ];
    PairCode {
        prelude,
        words,
        ub,
        pair_math,
        math_mods,
        adc,
    }
}
