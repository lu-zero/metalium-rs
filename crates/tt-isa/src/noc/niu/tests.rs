use super::*;

const T: TxnId = match TxnId::new(3) {
    Some(t) => t,
    None => panic!(),
};
fn at(x: u8, y: u8, addr: u32) -> Endpoint {
    Endpoint { x, y, addr }
}
fn reg(r: &[(u64, u32); 10], off: u64) -> u32 {
    r.iter().find(|(o, _)| *o == off).unwrap().1
}

/// An L1 read's values are [`Command::Read`]'s registers, and it is refused where they are.
#[test]
fn an_l1_read_request_is_the_read_command_word_for_word() {
    for (x, y) in [(1, 2), (16, 11), (63, 63)] {
        for (from, to, len) in [
            (0x4_0000, 0x6_0000, 64),
            (0x4_0010, 0x2_0010, 4160),
            (0x1_0000, 0x7_0000, MAX_REQUEST_BYTES),
            (0x4_0004, 0x6_0004, 12),
        ] {
            let cmd = Command::Read {
                from: at(x, y, from),
                to_local: to,
                len,
            };
            let want = cmd.registers((3, 1), T, Niu::Noc0).unwrap();
            let got = DramRequest::l1_read(at(x, y, from), to, len, (3, 1), T).unwrap();
            assert_eq!(
                got.registers(),
                want,
                "({x}, {y}) {from:#x} -> {to:#x}, {len}"
            );
        }
    }
    for (from, to, len) in [
        (0x4_0000, 0x6_0000, 0),
        (0x4_0000, 0x6_0000, MAX_REQUEST_BYTES + 16),
        (0x4_0000, 0x6_0010, 64),
        (MMIO_START, 0x6_0000, 64),
        (0x4_0000, MMIO_START, 64),
    ] {
        let cmd = Command::Read {
            from: at(1, 2, from),
            to_local: to,
            len,
        };
        assert_eq!(
            DramRequest::l1_read(at(1, 2, from), to, len, (3, 1), T).err(),
            cmd.registers((3, 1), T, Niu::Noc0).err()
        );
    }
}

#[test]
fn a_write_names_the_local_source_as_target() {
    // MemoryMap.md: for a non-inline write NOC_TARG_ADDR is the
    // *source* and NOC_RET_ADDR the destination -- the reverse of a read.
    let w = Command::Write {
        from_local: 0x2_0000,
        to: at(4, 5, 0x3_0000),
        len: 64,
    };
    let r = w.registers((3, 1), T, Niu::Noc0).unwrap();
    assert_eq!(reg(&r, initiator::TARG_ADDR_LO), 0x2_0000);
    assert_eq!(reg(&r, initiator::TARG_ADDR_HI), 3 | (1 << 6));
    assert_eq!(reg(&r, initiator::RET_ADDR_LO), 0x3_0000);
    assert_eq!(reg(&r, initiator::RET_ADDR_HI), 4 | (5 << 6));
    assert_eq!(reg(&r, initiator::CTRL), CMD_WR | RESP_MARKED | STATIC_VC_1);
    assert_eq!(reg(&r, initiator::PACKET_TAG), 3 << 10);
}

#[test]
fn a_read_returns_to_the_initiator() {
    let rd = Command::Read {
        from: at(4, 5, 0x3_0010),
        to_local: 0x2_0010,
        len: 16,
    };
    let r = rd.registers((3, 1), T, Niu::Noc0).unwrap();
    assert_eq!(reg(&r, initiator::TARG_ADDR_HI), 4 | (5 << 6));
    assert_eq!(reg(&r, initiator::RET_ADDR_HI), 3 | (1 << 6));
    assert_eq!(reg(&r, initiator::CTRL), CMD_RD | RESP_MARKED | STATIC_VC_1);
}

/// The read-loop probe's `noc::issue_read` writes the return coordinate and tag once,
/// the control word with every request, and the target coordinate and length only when
/// they change: across every request of a read, on any channel and port, the return
/// coordinate, tag and control word must be the same, and `AT_DATA` and both
/// address-middle words zero.
#[test]
fn every_request_of_a_dram_read_shares_its_constant_words() {
    let me = (3, 4);
    let (ret_hi, tag, ctrl) = (3 | (4 << 6), 3 << 10, CMD_RD | RESP_MARKED | STATIC_VC_1);
    for ch in crate::dram::Dram::FULL.channels() {
        for port in 0..crate::dram::PORTS {
            for (off, len) in [(0u64, 64u64), (64, 4096), (4096, 40_000), (128, 16384)] {
                let l1 = (off % 64) as u32 + 0x2_0000;
                let mv = DramMove::new(
                    ch.range(off, len).unwrap(),
                    ch.port_for(Niu::Noc0, port),
                    l1,
                    false,
                    me,
                    T,
                    Niu::Noc0,
                )
                .unwrap();
                for r in mv.words() {
                    assert_eq!((r.ret_hi, r.tag, r.ctrl), (ret_hi, tag, ctrl));
                    let regs = r.registers();
                    assert_eq!(reg(&regs, initiator::AT_DATA), 0);
                    assert_eq!(reg(&regs, initiator::TARG_ADDR_MID), 0);
                    assert_eq!(reg(&regs, initiator::RET_ADDR_MID), 0);
                }
            }
        }
    }
}

#[test]
fn a_dram_read_targets_the_translated_endpoint_and_needs_c64() {
    let ch = crate::dram::Dram::FULL.channel(1).unwrap();
    let rd = |off: u64, to: u32| Command::ReadDram {
        from: ch.range(off, 2048).unwrap(),
        port: 1,
        to_local: to,
    };
    let r = rd(0x10_0060, 0x3_0020)
        .registers((3, 4), T, Niu::Noc1)
        .unwrap();
    // Channel 1, port 1 (NoC #1's): translated (17, 12 + 3 + 1).
    assert_eq!(reg(&r, initiator::TARG_ADDR_HI), 17 | (16 << 6));
    assert_eq!(reg(&r, initiator::TARG_ADDR_LO), 0x10_0060);
    assert_eq!(reg(&r, initiator::TARG_ADDR_MID), 0);
    assert_eq!(reg(&r, initiator::RET_ADDR_LO), 0x3_0020);
    assert_eq!(reg(&r, initiator::AT_LEN_BE), 2048);
    assert_eq!(reg(&r, initiator::CTRL), CMD_RD | RESP_MARKED | STATIC_VC_1);
    // Congruent mod 16, or mod 32, but not mod 64: refused (row 64).
    for off in [0x10_0010, 0x10_0040] {
        assert_eq!(
            rd(off, 0x3_0020).registers((3, 4), T, Niu::Noc1),
            Err(RequestError::Alignment)
        );
    }
    // Port 1 is NoC #1's: through NoC #0 it is refused (SYS-1419).
    assert_eq!(
        rd(0x10_0060, 0x3_0020).registers((3, 4), T, Niu::Noc0),
        Err(RequestError::PortNoc)
    );
}

#[test]
fn a_dram_write_needs_c16_a_port_and_one_request() {
    let ch = crate::dram::Dram::FULL.channel(0).unwrap();
    let wr = |len: u64, port: u8, from: u32| Command::WriteDram {
        from_local: from,
        to: ch.range(0x40, len).unwrap(),
        port,
    };
    let r = wr(64, 0, 0x2_0000).registers((3, 4), T, Niu::Noc0).unwrap();
    assert_eq!(reg(&r, initiator::TARG_ADDR_LO), 0x2_0000);
    assert_eq!(reg(&r, initiator::RET_ADDR_HI), 17 | (12 << 6));
    assert_eq!(reg(&r, initiator::RET_ADDR_LO), 0x40);
    assert_eq!(
        wr(64, 0, 0x2_0008).registers((3, 4), T, Niu::Noc0),
        Err(RequestError::Alignment)
    );
    assert_eq!(
        wr(64, 3, 0x2_0000).registers((3, 4), T, Niu::Noc0),
        Err(RequestError::Port)
    );
    // Ports 0 and 2 are NoC #0's: through NoC #1 they are refused.
    for port in [0, 2] {
        assert_eq!(
            wr(64, port, 0x2_0000).registers((3, 4), T, Niu::Noc1),
            Err(RequestError::PortNoc)
        );
    }
    assert_eq!(
        wr(MAX_REQUEST_BYTES as u64 + 16, 0, 0x2_0000).registers((3, 4), T, Niu::Noc0),
        Err(RequestError::Length)
    );
    assert_eq!(
        wr(0, 0, 0x2_0000).registers((3, 4), T, Niu::Noc0),
        Err(RequestError::Length)
    );
}

/// A move of several requests encodes each exactly as a `Command` of
/// that one request would, in order, the last short.
#[test]
fn a_long_dram_move_is_its_requests() {
    let ch = crate::dram::Dram::FULL.channel(6).unwrap();
    let len = 2 * MAX_REQUEST_BYTES as u64 + 96;
    for write in [false, true] {
        let range = ch.range(0x20_0040, len).unwrap();
        let port = ch.port_for(Niu::Noc0, 0);
        let mv = DramMove::new(range, port, 0x4_0040, write, (3, 4), T, Niu::Noc0).unwrap();
        let got: [[(u64, u32); 10]; 3] = {
            let mut it = mv.requests();
            [it.next().unwrap(), it.next().unwrap(), it.next().unwrap()]
        };
        assert!(mv.requests().nth(3).is_none());
        for (k, regs) in got.iter().enumerate() {
            let done = k as u64 * MAX_REQUEST_BYTES as u64;
            let n = (len - done).min(MAX_REQUEST_BYTES as u64);
            let part = ch.range(range.offset() + done, n).unwrap();
            let l1 = 0x4_0040 + done as u32;
            let cmd = if write {
                Command::WriteDram {
                    from_local: l1,
                    to: part,
                    port,
                }
            } else {
                Command::ReadDram {
                    from: part,
                    port,
                    to_local: l1,
                }
            };
            assert_eq!(
                *regs,
                cmd.registers((3, 4), T, Niu::Noc0).unwrap(),
                "{write} {k}"
            );
        }
    }
    // Refusals are the whole move's.
    let r = ch.range(0x20_0040, len).unwrap();
    assert_eq!(
        DramMove::new(r, ch.cmfw_port(), 0x4_0050, false, (3, 4), T, Niu::Noc0).err(),
        Some(RequestError::Alignment)
    );
    assert_eq!(
        DramMove::new(r, ch.noc1_port(), 0x4_0040, false, (3, 4), T, Niu::Noc0).err(),
        Some(RequestError::PortNoc)
    );
}

#[test]
fn no_request_sets_l1_accumulate() {
    let cmds = [
        Command::Write {
            from_local: 0,
            to: at(1, 2, 0),
            len: 16,
        },
        Command::Read {
            from: at(1, 2, 0),
            to_local: 0,
            len: 16,
        },
        Command::MmioInline {
            to: at(1, 2, 0xFFB2_0100),
            data: 1,
        },
    ];
    for c in cmds {
        assert_eq!(
            reg(&c.registers((0, 0), T, Niu::Noc0).unwrap(), initiator::CTRL) & (1 << 31),
            0
        );
    }
}

#[test]
fn hazards_are_refused() {
    let inline_l1 = Command::MmioInline {
        to: at(1, 2, 0x1000),
        data: 1,
    };
    assert_eq!(
        inline_l1.registers((0, 0), T, Niu::Noc0),
        Err(RequestError::InlineToL1)
    );
    let skew = Command::Write {
        from_local: 0x10,
        to: at(1, 2, 0x18),
        len: 16,
    };
    assert_eq!(
        skew.registers((0, 0), T, Niu::Noc0),
        Err(RequestError::Alignment)
    );
    let big = Command::Read {
        from: at(1, 2, 0),
        to_local: 0,
        len: 16385,
    };
    assert_eq!(
        big.registers((0, 0), T, Niu::Noc0),
        Err(RequestError::Length)
    );
    let mmio_copy = Command::Write {
        from_local: 0,
        to: at(1, 2, 0xFFB0_0000),
        len: 16,
    };
    assert_eq!(
        mmio_copy.registers((0, 0), T, Niu::Noc0),
        Err(RequestError::Alignment)
    );
    assert!(TxnId::new(16).is_none());
}
