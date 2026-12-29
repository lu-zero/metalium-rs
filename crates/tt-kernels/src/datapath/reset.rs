//! Programs that put a tile's semaphores, `Src` banks, thread state and Vector Unit back to known
//! values: silicon keeps them between programs.

use super::unpack::{
    set_adc_x, src_thread_config, unpack_src_config, unpack_src_instruction, Unpacker,
};
use super::{flat_descriptor, SCRATCH_GPR, STAGE};
use tt_isa::backend::{ConfigWords, ThreadConfigEntry};
use tt_isa::isa::generated::{defs, encode};
use tt_isa::isa::Instruction;
use tt_isa::tile::L1Format;

/// Release every Tensix semaphore: `SEMINIT` each to `Value` 1, `Max` 2.
///
/// A thread blocked in `SEMWAIT` survives the backend soft-reset pulse, and
/// every later program on that thread queues behind it -- `MEASURED` on silicon,
/// where a kernel whose math role waited on a semaphore nothing posted left the
/// tile wedged across processes (divergence row 65). One `SEMWAIT` waits while a
/// semaphore is zero, the other while it is at its max; 1 of 2 satisfies
/// neither, so whatever is blocked runs on. Pushed from thread 0, which the
/// reset runs first. Every kernel initialises the semaphores it uses in its own
/// setup, so nothing depends on these values.
pub fn release_semaphores() -> Vec<Instruction> {
    (0..8)
        .map(|i| {
            let sem = tt_isa::sync::Semaphore::new(i).expect("eight semaphores");
            tt_isa::sync::init(sem, 1, 2).expect("four-bit fields")
        })
        .collect()
}

/// Hand both banks of `SrcA` and of `SrcB` to the Matrix Unit, by four plain
/// `UNPACR`s (the matmul's own encoding, `unpack_src_instruction`) of whatever
/// is at [`STAGE`]: the wedged-tile recovery (`session::unwedge_tile`, X5b).
///
/// A Matrix Unit instruction that reads `Src` waits, by itself, until its bank's
/// `AllowedClient` is the Matrix Unit (`STALLWAIT.md`, C7/C8), and the backend
/// pulse hands every bank back to the unpackers (`SoftReset.md`, bits 15-16):
/// one caught waiting by the pulse waits for good, and its thread takes nothing
/// more. These unpacks give it its banks. Two per unpacker, one into each bank:
/// the pulse leaves both banks the unpackers' and each unpacker on bank 0, so
/// none of them waits, whatever the stuck thread does with what it is given.
/// What lands in `Src` is not data anyone reads. The pulse after it gives the
/// banks back.
pub fn src_feeder() -> Vec<Instruction> {
    const DATUMS: u32 = 16;
    let descriptor = flat_descriptor(DATUMS);
    let tf32 = L1Format::Tf32.code().expect("TF32 has a code");
    let mut p = src_thread_config();
    let mut words = ConfigWords::new();
    unpack_src_config(&mut words, Unpacker::SrcA, descriptor, STAGE, tf32);
    unpack_src_config(&mut words, Unpacker::SrcB, descriptor, STAGE, tf32);
    let mut buf = [Instruction::new(0, &defs::NOP); 96];
    let n = words
        .program(SCRATCH_GPR, &mut buf)
        .expect("two unpackers' configuration fits");
    p.extend_from_slice(&buf[..n]);
    for u in [Unpacker::SrcA, Unpacker::SrcB] {
        for _bank in 0..2 {
            p.push(set_adc_x(u, 0, DATUMS - 1));
            p.push(unpack_src_instruction(u, true));
        }
    }
    p.push(tt_isa::backend::wait_for_unpacker0(tt_isa::backend::Before::EVERYTHING).unwrap());
    p.push(tt_isa::backend::wait_for_unpacker1(tt_isa::backend::Before::EVERYTHING).unwrap());
    p
}

/// Put the tile's configuration and the issuing thread's own Tensix state back to
/// what ttsim starts with: `Config` below the global block zero, every
/// `ThreadConfig` entry zero, every RWC zero, every ADC counter zero.
///
/// None of it is touched by anything the host can do from outside -- the
/// backend soft-reset pulse resets the units, not the per-thread state -- so on
/// silicon one gate inherits the last one's. The first silicon run of the `Src`
/// probes after `step9_matmul` had configured thread 0's address modifiers and
/// RWCs moved nothing into the rows they dumped. ttsim starts every run from
/// zero, which is what every gate is written against.
///
/// **Silicon only.** ttsim refuses `SETC16` to some entries at any value
/// (`SRCB_SET_Base`, divergence row 36), and has nothing to reset.
pub fn thread_state_reset() -> Vec<Instruction> {
    let entries: std::collections::BTreeSet<u16> = tt_isa::cfg::generated::ALL_THREAD_CONFIG_FIELDS
        .iter()
        .map(|(_, f)| f.addr32())
        .collect();
    // `Config` first: it is shared, and tt-metal (or an earlier gate) may have
    // left any of it set (`backend::reset_config`).
    let mut p: Vec<Instruction> = tt_isa::backend::reset_config(SCRATCH_GPR).unwrap().to_vec();
    p.extend(
        entries
            .into_iter()
            .map(|addr32| ThreadConfigEntry::zeroed(addr32).encode().unwrap()),
    );
    // RWCs: set each counter (and its carry register) to zero, and the fidelity
    // phase; no bank flips (`SETRWC.md`).
    p.push(
        encode::Setrwc::ZERO
            .src_a(1)
            .src_b(1)
            .dst(1)
            .fidelity(1)
            .encode()
            .unwrap(),
    );
    // ADCs: X, Y, Z, W of both channels, for both unpackers and the packers.
    p.push(
        encode::Setadcxy::ZERO
            .u0(1)
            .u1(1)
            .pk(1)
            .x0(1)
            .y0(1)
            .x1(1)
            .y1(1)
            .encode()
            .unwrap(),
    );
    p.push(
        encode::Setadczw::ZERO
            .u0(1)
            .u1(1)
            .pk(1)
            .z0(1)
            .w0(1)
            .z1(1)
            .w1(1)
            .encode()
            .unwrap(),
    );
    p
}

/// Put what the Vector Unit keeps between programs at the values its soft reset gives it
/// (`SoftReset.md`, "Vector Unit (SFPU) soft reset"), which nothing may ask for on Blackhole
/// (`tt_isa::tensix::BACKEND_PULSE_MASK`): every lane enabled, `LaneConfig` zero, no macro that
/// schedules anything (`MacroConfig::teardown`), `LReg[11]` to `LReg[14]` their constants,
/// `LReg[0]` to `LReg[7]` zero, and the flag stack empty ([`empty_flag_stack`]).
///
/// Our programs set each of these they read but two, which what ran on the tile before, ours or
/// not, may have left: `LaneConfig`, whose bits redirect `SFPLOAD`, `SFPSTORE`, `SFPSWAP` and the
/// `MOV*2*` of any program, and the flag stack's depth.
///
/// Two things are not set here. The PRNG takes a store by the RISC-V core, not an instruction
/// (`prng::seed_program`, which `session::reset_thread_state` puts before this). `LReg[16]` is
/// written and read by instructions a macro schedules alone, and a macro that reads it wrote it.
pub fn vector_unit_reset() -> Vec<Instruction> {
    [vector_unit_registers(), empty_flag_stack()].concat()
}

/// [`vector_unit_reset`] but for the flag stack: what ttsim runs too.
pub fn vector_unit_registers() -> Vec<Instruction> {
    use tt_isa::sfpu::{self, load_macro};
    const VALUE: u32 = 1; // `MOD1_IMM16_IS_VALUE`
    const LANE_CONFIG: u32 = 15;
    // What an earlier program scheduled, then every lane enabled: `SFPCONFIG` heeds the flags.
    let mut p = load_macro::drain().to_vec();
    p.push(encode::sfpencc(2, 0, 2 | 8).unwrap());
    // `LaneConfig` first, from the instruction's own zero: its `ROW_MASK` could keep a value
    // loaded into `LReg[0]` out of the lanes `SFPCONFIG` reads.
    p.extend([
        encode::sfpconfig(0, LANE_CONFIG, VALUE).unwrap(),
        sfpu::nop(),
    ]);
    p.extend_from_slice(load_macro::MacroConfig::teardown().unwrap().as_slice());
    for (l, bits) in [
        (11, 0xbf80_0000), // -1.0
        (12, 0x3b00_0000), // 1 / 512
        (13, 0xbf2c_c4c7), // -0.67487759
        (14, 0xbeb0_8ff9), // -0.34484843
    ] {
        p.extend(sfpu::load_f32(0, bits).unwrap());
        p.extend([
            sfpu::nop(),
            encode::sfpconfig(0, l, 0).unwrap(),
            sfpu::nop(),
        ]);
    }
    for l in 0..8 {
        p.extend(sfpu::load_f32(l, 0).unwrap());
    }
    p.push(sfpu::nop());
    // From `LReg[0]`'s zero: the macros' instruction templates, which no immediate reaches, and
    // `LaneConfig` whole, whose top two bits an immediate leaves.
    for target in [0, 1, 2, 3, LANE_CONFIG] {
        p.extend([encode::sfpconfig(0, target, 0).unwrap(), sfpu::nop()]);
    }
    p
}

/// Empty the Vector Unit's flag stack from any depth, which no instruction sets or reads
/// (`VectorUnit.md`, `FlagStack`). Needs `LaneConfig` zero; leaves it so, and every lane enabled.
///
/// A program cut short leaves its open scopes on the stack, and the depth is a four-bit count: once
/// enough are left over, a scope's own push brings it to 16, which is 0, an empty stack, and its
/// pop then enables every lane instead of those saved. A remainder's inner scopes failed so, and
/// gave indices past their table (`1798246817`).
///
/// Eight pushes make every entry one that disables its lane, so that a peek leaves a lane enabled
/// only where the stack is empty. There `SFPCONFIG` then takes `DISABLE_BACKDOOR_LOAD` back, without
/// which an `SFPPOPC` to `VD` 12 is a write of a macro template, one no sequence names, and pops
/// nothing. An empty stack
/// never sees a push past its eight entries or a pop too many, which are not contractual; one of
/// `d` scopes left over sees `d` pushes past them, whose effect the page gives.
pub fn empty_flag_stack() -> Vec<Instruction> {
    use tt_isa::sfpu;
    const VALUE: u32 = 1; // `MOD1_IMM16_IS_VALUE`
    const DISABLE_BACKDOOR_LOAD: u32 = 1 << 1;
    let lane_config = |v| [encode::sfpconfig(v, 15, VALUE).unwrap(), sfpu::nop()];
    let every_lane = encode::sfpencc(2, 0, 2 | 8).unwrap();
    // Flags clear and heeded: every lane off.
    let mut p = vec![encode::sfpencc(1, 0, 2 | 8).unwrap()];
    p.extend([encode::sfppushc(0, 0).unwrap(); 8]);
    // At most 15 entries: the count's largest value.
    for _ in 0..15 {
        p.push(every_lane);
        p.extend(lane_config(DISABLE_BACKDOOR_LOAD));
        p.push(encode::sfppopc(0, 1).unwrap()); // the flags of the top entry, which stays
        p.extend(lane_config(0));
        p.push(encode::sfppopc(12, 0).unwrap());
    }
    p.push(every_lane);
    p.extend(lane_config(0));
    p
}
