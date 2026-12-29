//! X6: NIU request-initiator register persistence, the premise of a
//! `noc_async_read_set_state` / `noc_async_read_with_state` read, which writes only
//! the registers that change. The read-loop probe's fast mode issues reads this way
//! (`noc::issue_read`); the mover does not: there it saved 3-4% an entry
//! (`docs/learnings/failed-approaches.md`).
//!
//! What the pinned page says (`BlackholeA0/NoC/MemoryMap.md`, "NIU Request
//! Initiators" and `NOC_CMD_CTRL`):
//!
//! * a request is "the fields of this initiator" at the moment `NOC_CMD_CTRL`'s
//!   low bit is written; the fields are ordinary read/write registers and the
//!   page never says an issue consumes or clears any of them;
//! * coordinate translation is applied to the request, and "Wormhole would also
//!   write the translated coordinates back to the MMIO registers, but Blackhole
//!   does not: the registers retain the original values provided by software";
//! * hardware does write "some of the reserved fields within `NOC_CTRL`"
//!   (bits 10-12 and 18-26, "software should always write 0 to these bits, but
//!   hardware might subsequently change them");
//! * "software must not write to any fields of the initiator" until hardware has
//!   cleared `NOC_CMD_CTRL`'s low bit; "recommended that software always checks
//!   the low bit of `NOC_CMD_CTRL` before writing to any fields".
//!
//! The page therefore does not contradict persistence, and says outright that
//! the address and coordinate words keep their values. It says nothing about
//! `NOC_CTRL`'s reserved bits after an issue, so such a read must not rely on
//! `NOC_CTRL` reading back as written.
//!
//! This file gates the premise on ttsim and on silicon.

mod noc_support;

use tt_isa::noc::niu::{initiator, Command, Endpoint, Niu, TxnId};
use tt_isa::noc::probe;
use tt_tests::harness::{self, Dev};

use noc_support::{partial, read_bytes, run_probe, snapshot, unicast, write_bytes};

/// The neighbour whose L1 is read, claimed through the grid-checked constructor.
const SRC_TILE: (u8, u8) = (4, 4);
/// Source data in the neighbour's L1, then destinations in the gate tile's.
const SRC_A: u32 = 0x3_0000;
const SRC_B: u32 = 0x3_1000;
const DEST: u32 = 0x3_2000;
const LEN: u32 = 2048;
const POISON: u8 = 0xEE;

fn pattern(seed: u8) -> Vec<u8> {
    (0..LEN as usize)
        .map(|i| (i as u8).wrapping_mul(7).wrapping_add(seed))
        .collect()
}

/// Bit `i` of a [`partial`] mask is `probe::REGISTERS[i]`.
const fn bit(register: u64) -> u32 {
    let mut i = 0;
    while probe::REGISTERS[i] != register {
        i += 1;
    }
    1 << i
}
const TARG_LO: u32 = bit(initiator::TARG_ADDR_LO);
const RET_LO: u32 = bit(initiator::RET_ADDR_LO);
const LEN_BE: u32 = bit(initiator::AT_LEN_BE);

/// The ten register values of a read of `len` bytes from the neighbour's `src`
/// into the gate tile's `dest`, as the typed encoder lays them out.
fn read_regs(me: (u8, u8), src: u32, dest: u32, len: u32) -> Vec<(u64, u32)> {
    Command::Read {
        from: Endpoint {
            x: SRC_TILE.0,
            y: SRC_TILE.1,
            addr: src,
        },
        to_local: dest,
        len,
    }
    .registers(me, TxnId::new(1).unwrap(), Niu::Noc0)
    .unwrap()
    .to_vec()
}

/// What the second and later requests leave unwritten.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Skip {
    /// Nothing wrongly skipped: each later request writes exactly the words
    /// that differ from the one before.
    None,
    /// The second request forgets `RET_ADDR_LO`, the destination: the negative
    /// control.
    SecondDestination,
}

/// Four reads on one initiator, each writing only the registers that changed
/// since the previous one:
///
/// 0. everything: `A` into `DEST`;
/// 1. `TARG_ADDR_LO` and `RET_ADDR_LO`: `B` into `DEST + 0x1000`;
/// 2. `RET_ADDR_LO` alone: `A` again into `DEST + 0x2000` (so the source address
///    written by request 1 must also have persisted: it reads `B`);
/// 3. `TARG_ADDR_LO`, `RET_ADDR_LO` and `AT_LEN_BE`: 1024 bytes of `A` into
///    `DEST + 0x3000`, so the length written afterwards is not the length
///    before.
///
/// Every destination is poisoned first and checked afterwards against the
/// expected bytes; a request that went to the wrong place or with the wrong
/// length shows in the data.
fn persistence_case(dev: &mut Dev<'_>, skip: Skip, initiator1: bool) -> Result<(), String> {
    let extra = if initiator1 {
        probe::flag::INITIATOR_1
    } else {
        0
    };
    let me = harness::tensix_tile();
    let src = harness::tile(dev, SRC_TILE.0, SRC_TILE.1);
    let a = pattern(0x11);
    let b = pattern(0x93);
    write_bytes(dev, src, u64::from(SRC_A), &a);
    write_bytes(dev, src, u64::from(SRC_B), &b);
    let dests = [DEST, DEST + 0x1000, DEST + 0x2000, DEST + 0x3000];
    for d in dests {
        write_bytes(dev, me, u64::from(d), &vec![POISON; LEN as usize]);
    }
    let m = (me.x(), me.y());
    let r0 = read_regs(m, SRC_A, dests[0], LEN);
    let r1 = read_regs(m, SRC_B, dests[1], LEN);
    let r2 = read_regs(m, SRC_A, dests[2], LEN);
    let r3 = read_regs(m, SRC_A, dests[3], 1024);
    let second = if skip == Skip::SecondDestination {
        TARG_LO
    } else {
        TARG_LO | RET_LO
    };
    // Each request has its own transaction ID's counter to quiesce on, so the
    // probe's per-request check of "nothing in flight" holds.
    let reqs = [
        unicast(&r0, 1, probe::flag::PARTIAL | extra),
        partial(&r1, second, 1, extra),
        partial(&r2, RET_LO, 1, extra),
        partial(&r3, TARG_LO | RET_LO | LEN_BE, 1, extra),
    ];
    // The first request writes every register: `unicast` sets mask all-ones and
    // the image only masks under `PARTIAL`, which `unicast` above also carries.
    let res = run_probe(dev, me, &reqs, &[])?;
    for (k, r) in res.iter().enumerate() {
        if r.status != probe::status::OK {
            return Err(format!("request {k}: probe status {} ({r:?})", r.status));
        }
    }
    let want = [&a[..], &b[..], &b[..], &a[..1024]];
    for (k, d) in dests.iter().enumerate() {
        let got = read_bytes(dev, me, u64::from(*d), LEN as usize);
        let n = want[k].len();
        if got[..n] != *want[k] {
            return Err(format!(
                "request {k}: destination {d:#x} holds {:02x?}..., expected {:02x?}...",
                &got[..8],
                &want[k][..8]
            ));
        }
        if got[n..].iter().any(|&x| x != POISON) {
            return Err(format!("request {k}: wrote beyond its {n} bytes"));
        }
    }
    // The registers as the probe read them after each request: the words software
    // did not write must read as the previous request left them (all but `CTRL`,
    // whose reserved bits hardware may change).
    let snaps: Vec<[u32; 10]> = (0..reqs.len()).map(|k| snapshot(dev, me, k)).collect();
    eprintln!(
        "initiator snapshots after each request, {:?}:",
        probe::REGISTERS
    );
    for (k, s) in snaps.iter().enumerate() {
        eprintln!("  {k}: {s:#x?}");
    }
    let written = [r0, r1, r2, r3];
    for (k, s) in snaps.iter().enumerate() {
        for (i, &reg) in probe::REGISTERS.iter().take(10).enumerate() {
            if reg == initiator::CTRL {
                continue;
            }
            let expect = if k == 0 || reqs[k].mask & (1 << i) != 0 {
                written[k][i].1
            } else {
                snaps[k - 1][i]
            };
            if s[i] != expect && skip == Skip::None {
                return Err(format!(
                    "request {k}: register {reg:#x} reads {:#x}, expected {expect:#x}",
                    s[i]
                ));
            }
        }
    }
    Ok(())
}

#[test]
fn a_request_in_the_model_writes_only_what_changed() {
    // Host check of the test's own premise: between the requests above, exactly
    // the registers named in each mask differ.
    let m = (3u8, 4u8);
    let r0 = read_regs(m, SRC_A, DEST, LEN);
    let r1 = read_regs(m, SRC_B, DEST + 0x1000, LEN);
    let r2 = read_regs(m, SRC_A, DEST + 0x2000, LEN);
    let r3 = read_regs(m, SRC_A, DEST + 0x3000, 1024);
    let diff = |a: &[(u64, u32)], b: &[(u64, u32)]| -> u32 {
        (0..10)
            .filter(|&i| a[i] != b[i])
            .fold(0, |m, i| m | (1 << i))
    };
    assert_eq!(diff(&r0, &r1), TARG_LO | RET_LO);
    // Request 2 re-reads `A` into a new place: the source differs from request
    // 1's, so a probe writing only `RET_ADDR_LO` really reads `B` again.
    assert_eq!(diff(&r1, &r2), TARG_LO | RET_LO);
    assert_eq!(diff(&r0, &r3), RET_LO | LEN_BE);
}

#[cfg(not(feature = "silicon"))]
mod simulator {
    use super::*;

    /// ttsim: the registers persist between requests. The four requests above
    /// land their bytes exactly where and as long as the changed registers say,
    /// and the unwritten registers read back as they were.
    #[test]
    fn simulator_initiator_registers_persist_between_requests() {
        harness::in_device(|dev| {
            for initiator1 in [false, true] {
                persistence_case(dev, Skip::None, initiator1)
                    .unwrap_or_else(|e| panic!("initiator {}: {e}", u8::from(initiator1)));
            }
        });
    }

    /// The two initiators are separate register files: a request on initiator 1
    /// that writes only the two address words, after a full request on
    /// initiator 0, does not inherit initiator 0's coordinates, length or
    /// control word -- it either never lands its bytes or ttsim refuses it.
    /// Control: the same two requests on one initiator land (the case above).
    #[test]
    fn initiator_1_does_not_inherit_initiator_0s_registers() {
        let lands = harness::survives(|dev| {
            let me = harness::tensix_tile();
            let src = harness::tile(dev, SRC_TILE.0, SRC_TILE.1);
            write_bytes(dev, src, u64::from(SRC_A), &pattern(0x11));
            write_bytes(dev, src, u64::from(SRC_B), &pattern(0x93));
            for d in [DEST, DEST + 0x1000] {
                write_bytes(dev, me, u64::from(d), &vec![POISON; LEN as usize]);
            }
            let m = (me.x(), me.y());
            let r0 = read_regs(m, SRC_A, DEST, LEN);
            let r1 = read_regs(m, SRC_B, DEST + 0x1000, LEN);
            let reqs = [
                unicast(&r0, 1, probe::flag::PARTIAL),
                partial(&r1, TARG_LO | RET_LO, 1, probe::flag::INITIATOR_1),
            ];
            let res = run_probe(dev, me, &reqs, &[]).expect("probe");
            assert!(res.iter().all(|r| r.status == probe::status::OK));
            let got = read_bytes(dev, me, u64::from(DEST + 0x1000), LEN as usize);
            assert_eq!(got, pattern(0x93), "request 1 did not land");
        });
        assert!(
            !lands,
            "a request on initiator 1 landed with only its address words written"
        );
    }

    /// The negative control: a second request that does not write its new
    /// destination reads into the first request's, and the oracle says so.
    #[test]
    fn a_request_that_skips_a_changed_register_is_caught() {
        harness::in_device(|dev| {
            for initiator1 in [false, true] {
                let e = persistence_case(dev, Skip::SecondDestination, initiator1)
                    .expect_err("the oracle accepted a request that skipped RET_ADDR_LO");
                assert!(e.contains("destination"), "{e}");
            }
        });
    }
}

/// Silicon: unicast L1 reads from the surviving neighbour (4, 4), claimed through
/// `harness::tile`, which checks it against the chip's ARC grid; every address is
/// below 1.5 MiB. All four destinations hold the bytes the changed registers named,
/// and the printed snapshots show every address, coordinate, tag and length word
/// keeping the value last written (`NOC_CTRL` excepted).
#[cfg(feature = "silicon")]
mod silicon {
    use super::*;

    /// Initiator 0, the one the mover uses; the first request writes every register, the
    /// later ones only the changed words.
    #[test]
    fn silicon_x6_minimal_persistence_probe() {
        harness::assert_on_silicon();
        assert!(harness::survives(|dev| {
            persistence_case(dev, Skip::None, false).unwrap();
        }));
    }

    /// The same on initiator 1 (`NIU_BASE + 0x800`), which `noc::issue_read` uses.
    #[test]
    fn silicon_x6_initiator1_persistence_probe() {
        harness::assert_on_silicon();
        assert!(harness::survives(|dev| {
            persistence_case(dev, Skip::None, true).unwrap();
        }));
    }

    #[test]
    fn silicon_x6_rejects_a_skipped_destination() {
        harness::assert_on_silicon();
        harness::in_device(|dev| {
            assert!(persistence_case(dev, Skip::SecondDestination, true).is_err());
        });
    }
}
