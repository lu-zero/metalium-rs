//! What one session leaves in the Vector Unit does not reach the next.
//!
//! The unit keeps its lane flags and their stack, `LaneConfig`, constants and macros between programs
//! and processes.
//! Its soft reset (`SOFT_RESET_0` bit 10) would clear them, but on Blackhole nothing may ask for it
//! (`tt_isa::tensix::BACKEND_PULSE_MASK`), so `session::reset_thread_state` runs
//! `datapath::vector_unit_reset` instead. Here:
//!
//! - **The program** puts every register at its reset value from a state in which no store reaches
//!   `Dst`. Without it the same probe reads zeros.
//! - **The flag stack** is emptied from every depth its four-bit count can hold, metered (silicon
//!   only: ttsim refuses `LaneConfig`'s `DISABLE_BACKDOOR_LOAD` and a push onto a full stack).
//! - **A session** opened on a tile left in that state adds as it did before, which the session that
//!   left it does not (silicon only: `reset_thread_state` does nothing on ttsim).
//! - **Nor its open scopes:** with 13 or 14 left on the stack a remainder's nested scopes wrap the
//!   count and every result is wrong; the next session's are right.
//! - **Nor its place in the random stream:** an unseeded stochastic rounding repeats from session to
//!   session.

use tt_isa::isa::generated::encode;
use tt_isa::isa::Instruction;
use tt_isa::sfpu;
#[cfg(not(feature = "silicon"))]
use tt_kernels::datapath::vector_unit_registers as vector_unit_reset;
#[cfg(feature = "silicon")]
use tt_kernels::datapath::vector_unit_reset;
use tt_tests::harness::{self, Run};

/// `MOD1_IMM16_IS_VALUE` (`SFPCONFIG.md`).
const VALUE: u32 = 1;
/// `LaneConfig.BLOCK_DEST_WR_FROM_SFPU`: no `SFPSTORE` writes `Dst`.
const BLOCK_STORES: u32 = 1 << 4;

/// Registers of nonsense, stores blocked, and two scopes left open with every lane off.
fn dirty() -> Vec<Instruction> {
    let config = |imm, target, mod1| [encode::sfpconfig(imm, target, mod1).unwrap(), sfpu::nop()];
    let mut p = Vec::new();
    for l in 0..8 {
        p.extend(sfpu::load_f32(l, 7.5f32.to_bits()).unwrap());
    }
    p.push(sfpu::nop());
    for l in 11..15 {
        p.extend(config(0, l, 0));
    }
    // ttsim refuses the bit; there the lanes left off below block the stores alone. It cannot empty
    // the stack either (divergence row 129), so nothing is left on it.
    if harness::ON_SILICON {
        p.extend(config(BLOCK_STORES, 15, VALUE));
        p.extend([encode::sfppushc(0, 0).unwrap(); 2]);
    }
    p.push(encode::sfpencc(1, 0, 2 | 8).unwrap());
    p
}

/// Each register the reset sets, with its value (`SoftReset.md`).
const RESET: [(u32, u32); 12] = [
    (0, 0),
    (1, 0),
    (2, 0),
    (3, 0),
    (4, 0),
    (5, 0),
    (6, 0),
    (7, 0),
    (11, 0xbf80_0000),
    (12, 0x3b00_0000),
    (13, 0xbf2c_c4c7),
    (14, 0xbeb0_8ff9),
];

/// Four registers to `Dst`, a group of four rows each. By way of `LReg[0]`, stored first where it is
/// one of them: an `SFPSTORE` of `LReg[12]` and up is a write of a macro template.
fn probe(registers: &[(u32, u32)]) -> Vec<Instruction> {
    let mut p = Vec::new();
    for (group, &(l, _)) in registers.iter().enumerate() {
        if l != 0 {
            p.push(encode::sfpmov(l, 0, 0).unwrap());
            p.push(sfpu::nop());
        }
        for c in [0, sfpu::DST_ODD_COLUMNS] {
            let at = (group as u32 * 4) | c;
            p.push(sfpu::store(0, sfpu::store_format::FP32, 0, at).unwrap());
        }
    }
    p.push(tt_isa::backend::wait_for_sfpu(tt_isa::backend::Before::EVERYTHING).unwrap());
    p
}

#[test]
fn the_program_puts_the_vector_unit_at_its_reset_values() {
    for registers in RESET.chunks(4) {
        for reset in [true, false] {
            harness::in_device(|dev| {
                let reset_program = vector_unit_reset();
                let between = if reset {
                    reset_program.clone()
                } else {
                    Vec::new()
                };
                let program = [dirty(), between, probe(registers)].concat();
                let got = harness::run(dev, &Run::new(&program).dump_rows(16)).dst;
                // As found, for the next gate on the tile.
                harness::run(dev, &Run::new(&reset_program));
                // The control: nothing the probe stores arrives, on `Dst` rows cleared before.
                let want: Vec<u32> = registers
                    .iter()
                    .flat_map(|&(_, value)| [if reset { value } else { 0 }; 64])
                    .collect();
                assert_eq!(got, want, "{registers:?}, reset {reset}");
            });
        }
    }
    // A zero register reads as the control's zero: a store of the state left, unblocked, does not.
    harness::in_device(|dev| {
        let mut program = dirty();
        program.push(encode::sfpencc(2, 0, 2 | 8).unwrap());
        program.extend([encode::sfpconfig(0, 15, VALUE).unwrap(), sfpu::nop()]);
        program.extend(probe(&RESET[..4]));
        let got = harness::run(dev, &Run::new(&program).dump_rows(16)).dst;
        harness::run(dev, &Run::new(&vector_unit_reset()));
        assert_eq!(got, [7.5f32.to_bits(); 256]);
    });
}

/// The flag stack's depth plus eight, modulo 16, in every lane's integer of the first four `Dst`
/// rows: the pops [`tt_kernels::datapath::empty_flag_stack`] would make, counted from the 15 steps
/// that find it empty. Leaves the stack empty.
#[cfg(feature = "silicon")]
fn meter() -> Vec<Instruction> {
    let lane_config = |v| [encode::sfpconfig(v, 15, VALUE).unwrap(), sfpu::nop()];
    let every_lane = encode::sfpencc(2, 0, 2 | 8).unwrap();
    let mut p = vec![every_lane];
    p.extend(lane_config(0));
    p.extend(sfpu::load_f32(1, 15).unwrap());
    p.push(encode::sfpencc(1, 0, 2 | 8).unwrap());
    p.extend([encode::sfppushc(0, 0).unwrap(); 8]);
    for _ in 0..15 {
        p.push(every_lane);
        p.extend(lane_config(2));
        p.push(encode::sfppopc(0, 1).unwrap());
        p.extend(lane_config(0));
        p.push(encode::sfppopc(12, 0).unwrap());
        // Lanes that popped are off now: one less where the stack was empty (`-1`, flags kept).
        p.extend([encode::sfpiadd(0xfff, 1, 1, 1 | 4).unwrap(), sfpu::nop()]);
    }
    p.push(every_lane);
    p.extend(lane_config(0));
    p.push(encode::sfpmov(1, 0, 0).unwrap());
    p.push(sfpu::nop());
    for c in [0, sfpu::DST_ODD_COLUMNS] {
        p.push(sfpu::store(0, sfpu::store_format::INT32, 0, c).unwrap());
    }
    p.push(tt_isa::backend::wait_for_sfpu(tt_isa::backend::Before::EVERYTHING).unwrap());
    p
}

#[cfg(feature = "silicon")]
#[test]
fn the_flag_stack_is_emptied_from_every_depth() {
    harness::assert_on_silicon();
    for left in 0..16usize {
        harness::in_device(|dev| {
            for reset in [false, true] {
                let mut program = vector_unit_reset();
                program.extend(vec![encode::sfppushc(0, 0).unwrap(); left]);
                if reset {
                    program.extend(vector_unit_reset());
                }
                program.extend(meter());
                let got = harness::run(dev, &Run::new(&program).dump_rows(4)).dst;
                harness::run(dev, &Run::new(&vector_unit_reset()));
                // The control: without the reset the meter reads what was left.
                let depth = if reset { 0 } else { left as u32 };
                assert_eq!(got, [(depth + 8) % 16; 64], "{left} left, reset {reset}");
            }
        });
    }
}

#[cfg(feature = "silicon")]
fn with_session(f: impl FnOnce(&mut tt_kernels::session::Session<tt_kmd::Kmd>)) {
    use tt_kernels::session::{Session, TileChoice};
    harness::assert_on_silicon();
    tt_ttsim::fork_scope(|| {
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::Exactly(2, 3),
        )
        .unwrap_or_else(|e| panic!("{e}"));
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    })
    .unwrap_or_else(|e| panic!("{e}"));
}

/// Run `program` as the session's math role.
#[cfg(feature = "silicon")]
fn math(s: &mut tt_kernels::session::Session<tt_kmd::Kmd>, program: &[Instruction]) {
    use tt_kernels::runtime::{Kernel, Schedule};
    let kernel = Kernel {
        dump_rows: 0,
        ..Kernel::new([&[], program, &[]], Schedule::InOrder)
    };
    s.run(&kernel, harness::BUDGET).unwrap();
}

/// An integer remainder nests its scopes four deep, so on a stack whose count starts at 13 or 14 its
/// inner ones wrap it: every result is wrong and nothing says so. From 15 its domain flags are wrong
/// too, and the mover refuses them. Glimmer's ring rows came from such a tile (`1798246817`).
#[cfg(feature = "silicon")]
#[test]
fn a_session_does_not_inherit_the_open_scopes_of_the_last() {
    use tt_kernels::sfpu::ops::kind_sfpu;
    const RING: i32 = 1056;
    let (rows, cols) = (32, 64);
    let x: Vec<i32> = (0..rows * cols).map(|i| i as i32 * 37 - 9000).collect();
    let want: Vec<u32> = x.iter().map(|x| x.rem_euclid(RING) as u32).collect();
    let rem = |s: &mut tt_kernels::session::Session<tt_kmd::Kmd>| {
        let bits: Vec<u32> = x.iter().map(|&x| x as u32).collect();
        let a = s
            .upload_bits(&bits, rows, cols, tt_kernels::tensor::Elem::I32)
            .unwrap();
        let op = tt_kernels::tensor::Eltwise {
            kind: kind_sfpu::INT_REM_S,
            scalar: f32::from_bits(RING as u32),
            scalar2: 0.0,
        };
        s.eltwise(op, &a, None).and_then(|r| s.download_bits(&r))
    };
    let open = encode::sfppushc(0, 0).unwrap();
    with_session(|s| {
        assert_eq!(rem(s).unwrap(), want);
        // The control, a scope more each time. The remainder itself leaves the count as it was.
        for left in 1..15 {
            math(s, &[open]);
            assert_eq!(rem(s).unwrap() == want, left < 13, "{left} scopes left");
        }
        math(s, &[open]);
        let refused = rem(s).unwrap_err().to_string();
        assert!(refused.contains("DOMAIN"), "{refused}");
        // The recovery resets the tile, and with it the stack.
        assert_eq!(rem(s).unwrap(), want, "after a recovery");
        math(s, &[open; 14]);
        assert_ne!(rem(s).unwrap(), want);
    });
    with_session(|s| assert_eq!(rem(s).unwrap(), want));
}

/// The first two draws of every lane, `[lane][draw]`, by the session's math role.
#[cfg(feature = "silicon")]
fn draws(s: &mut tt_kernels::session::Session<tt_kmd::Kmd>) -> [[u32; 2]; 32] {
    use tt_kernels::runtime::{Kernel, Schedule};
    let mut p = vec![encode::sfpencc(2, 0, 2 | 8).unwrap()];
    for (l, c) in [(0, 0), (1, sfpu::DST_ODD_COLUMNS)] {
        p.push(encode::sfpmov(9, l, 8).unwrap()); // the lane's next draw
        p.push(sfpu::nop());
        p.push(sfpu::store(l, sfpu::store_format::INT32, 0, c).unwrap());
    }
    p.push(tt_isa::backend::wait_for_sfpu(tt_isa::backend::Before::EVERYTHING).unwrap());
    let kernel = Kernel {
        dump_rows: 4,
        ..Kernel::new([&[], &p, &[]], Schedule::InOrder)
    };
    let dst = s.run(&kernel, harness::BUDGET).unwrap().dst;
    std::array::from_fn(|lane| [0, 1].map(|draw| dst[lane / 8 * 16 + lane % 8 * 2 + draw]))
}

/// Repeating is what a stuck generator does too, so the draws are held to the page's model of the
/// seed, whose one stuck state is all ones: a step of zero sets the top bit.
#[cfg(feature = "silicon")]
#[test]
fn a_session_does_not_inherit_the_random_state_of_the_last() {
    use std::collections::BTreeSet;
    use tt_isa::numerics::stochastic::{advance, Precision, Rounding};
    use tt_kernels::prng::{initial_state, Target};
    // `VectorUnit.md`, `SeedPRNGs`: seed 0 stepped `97 - 2 lane` times; a draw steps, then reads.
    let want: [[u32; 2]; 32] = std::array::from_fn(|lane| {
        let first = initial_state(0, Target::Silicon, lane);
        [first, advance(first)]
    });
    assert_eq!(advance(0), 1 << 31);
    assert_eq!(want.iter().flatten().collect::<BTreeSet<_>>().len(), 64);
    // Halfway between two BF16 values, where each draw decides.
    let x = vec![f32::from_bits(0x3f80_8000); 32 * 32];
    let session = || {
        // Out of the fork through a file: the card is one session's at a time.
        let at = std::env::temp_dir().join(format!("step472-{}", std::process::id()));
        with_session(|s| {
            let mut round = || -> Vec<u32> {
                let a = s.upload(&x, 32, 32).unwrap();
                let r = s
                    .hardware_round(&a, Precision::Bf16, Rounding::Stochastic)
                    .unwrap();
                let r = s.download(&r).unwrap();
                r.iter().map(|x| x.to_bits()).collect()
            };
            let (first, second) = (round(), round());
            // Draws differ: from datum to datum, and from one op to the next.
            let up = first.iter().filter(|&&x| x == 0x3f81_0000).count();
            let down = first.iter().filter(|&&x| x == 0x3f80_0000).count();
            assert_eq!(up + down, 1024);
            assert!(up > 0 && down > 0, "{up} rounded up of 1024");
            assert_ne!(first, second);
            let bytes: Vec<u8> = first.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(&at, bytes).unwrap();
        });
        let bytes = std::fs::read(&at).unwrap();
        std::fs::remove_file(&at).unwrap();
        bytes
    };
    let rounded = session();
    // The state itself, after a session that moved it on.
    with_session(|s| assert_eq!(draws(s), want));
    assert_eq!(session(), rounded);
}

#[cfg(feature = "silicon")]
#[test]
fn a_session_does_not_inherit_the_vector_unit_of_the_last() {
    use tt_kernels::session::Session;
    let (rows, cols) = (32, 64);
    let x: Vec<f32> = (0..rows * cols).map(|i| i as f32 - 700.0).collect();
    let want: Vec<f32> = x.iter().map(|x| x + x).collect();
    let sum = |s: &mut Session<tt_kmd::Kmd>| {
        let a = s.upload(&x, rows, cols).unwrap();
        let add = tt_kernels::tensor::Eltwise {
            kind: tt_kernels::kind::ADD,
            scalar: 0.0,
            scalar2: 0.0,
        };
        let c = s.eltwise(add, &a, Some(&a)).unwrap();
        s.download(&c).unwrap()
    };
    with_session(|s| {
        assert_eq!(sum(s), want);
        math(s, &dirty());
        // The control: this session's next sum is not one.
        assert_ne!(sum(s), want, "vacuous: the state left does no harm");
    });
    with_session(|s| assert_eq!(sum(s), want));
}
