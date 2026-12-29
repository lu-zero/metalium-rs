//! Decoding an entry: what is taken, and what each refusal is.

use super::*;

/// Word 4 of a `BARRIER` says whether the unit arrives (0, as every barrier did before
/// the wait-only form) or only waits (1); anything else, or a word past it, is refused.
#[test]
fn a_barrier_arrives_or_only_waits_and_nothing_else() {
    use super::*;
    let decode = |w4: u32, w5: u32| Entry::decode(0xFF, [op::BARRIER, 7, 1, 2, w4, w5, 0, 0]);
    assert_eq!(
        decode(0, 0),
        Ok(Entry::Barrier {
            target: 7,
            x: 1,
            y: 2,
            arrive: true,
            release: false,
        })
    );
    assert_eq!(
        decode(1, 0),
        Ok(Entry::Barrier {
            target: 7,
            x: 1,
            y: 2,
            arrive: false,
            release: false,
        })
    );
    assert_eq!(decode(2, 0), Err(error::OP));
    // A wait may say how many barriers it stands for; an arrival may not.
    assert!(decode(1, 3).is_ok());
    assert_eq!(decode(1, 0x1_0000), Err(error::OP));
    assert_eq!(decode(0, 1), Err(error::OP));
    // Word 6: 1 waits for the coordinator's release; nothing else, and word 7 zero.
    let word = |w6: u32, w7: u32| Entry::decode(0xFF, [op::BARRIER, 7, 1, 2, 0, 0, w6, w7]);
    assert_eq!(
        word(1, 0),
        Ok(Entry::Barrier {
            target: 7,
            x: 1,
            y: 2,
            arrive: true,
            release: true,
        })
    );
    assert_eq!(word(2, 0), Err(error::OP));
    assert_eq!(word(0, 1), Err(error::OP));
}

/// Every entry that names L1 may name the trace arena -- `DATA`, the capture-only arena and
/// the program slots, where a trace's capture plans -- and nothing past it: placed at the
/// capture-only arena's start, the program slots' start and their last slot, each decodes; at
/// the mailboxes' base, none does (`docs/guide/l1-residency.md`).
#[test]
fn entries_name_the_trace_arena_and_not_the_mailboxes() {
    use super::*;
    use crate::l1::{CAPTURE_ONLY, DATA, MAILBOXES, PROGRAMS};
    let local = DATA.base as u32 + 0x2_0000;
    // Each entry kind with `at` in the one place it names L1 the test moves.
    let entries = |at: u32| {
        [
            [op::CHECK_FLAGS, at, 32, 32, 0, 0, 0, 0],
            [op::COMPACT, at, local, local, 1024, 0, 512, 0],
            [op::COMPACT, local, at, local, 1024, 0, 512, 0],
            [op::COMPACT, local, local, at, 1024, 0, 512, 0],
            [op::COPY_WORDS, local, at, 16, 4, 4, 0, 0],
            [op::COPY_WORDS, at, local, 16, 4, 4, 0, 0],
            [op::COPY_HALFWORDS, local, at, 16, 2, 2, 0, 0],
            [op::WRITE_L1, 4, 4, at, local, 64, 0, 0],
            [op::WRITE_L1, 4, 4, local, at, 64, 0, 0],
            [op::READ_L1, 5, 4, at, local, 64, 0, 0],
            [op::READ_L1, 5, 4, local, at, 64, 0, 0],
            [
                op::WRITE_L1_MCAST,
                mcast_corners((1, 2), (2, 3)),
                0,
                at,
                local,
                64,
                0,
                0,
            ],
            [op::INDEX_PICK, at, local, local + 0x1040, 35, 32, 32, 4],
            [op::INDEX_PICK, local, at, local + 0x1040, 35, 32, 32, 4],
            [op::INDEX_PICK, local, local + 0x1040, at, 35, 32, 32, 4],
        ]
    };
    let last = (PROGRAMS.end - TILE_SLOT) as u32;
    for at in [CAPTURE_ONLY.base as u32, PROGRAMS.base as u32, last] {
        for e in entries(at) {
            assert!(Entry::decode(0xFF, e).is_ok(), "{at:#x}: {e:x?}");
        }
    }
    for e in entries(MAILBOXES.base as u32) {
        assert_eq!(Entry::decode(0xFF, e), Err(error::ALIGNMENT), "{e:x?}");
    }
}

#[test]
fn resident_index_selection_checks_every_slot_and_geometry() {
    use super::*;
    let at = crate::l1::DATA.base as u32;
    for bytes in [2, 4] {
        let valid = [
            op::INDEX_PICK,
            at,
            at + 0x1040,
            at + 0x2080,
            35,
            32,
            32,
            bytes,
        ];
        assert!(matches!(
            Entry::decode(0xff, valid),
            Ok(Entry::IndexPick { .. })
        ));
        for (field, value) in [
            (4, 0),
            (4, i32::MAX as u32 + 1),
            (5, 35),
            (5, 1),
            (6, 0),
            (6, 33),
            (7, 1),
            (7, index_pick_flags(bytes, 33, 1)),
            (7, index_pick_flags(bytes, 1, 33)),
            (7, bytes | 1 << 24),
        ] {
            let mut invalid = valid;
            invalid[field] = value;
            assert_eq!(Entry::decode(0xff, invalid), Err(error::LENGTH));
        }
        for field in 1..=3 {
            let mut invalid = valid;
            invalid[field] += 1;
            assert_eq!(Entry::decode(0xff, invalid), Err(error::ALIGNMENT));
            invalid[field] = crate::l1::LISTED.end as u32 - 64;
            assert_eq!(Entry::decode(0xff, invalid), Err(error::ALIGNMENT));
        }
    }
    assert!(Mover::B.permits(op::INDEX_PICK));
    assert!(!Mover::NC.permits(op::INDEX_PICK));
}

#[test]
fn local_word_copies_are_checked_and_reader_owned() {
    use super::*;
    let at = crate::l1::DATA.base as u32;
    let entry = [op::COPY_WORDS, at, at + 4096, 16, 4, 4, 0, 0];
    assert!(matches!(
        Entry::decode(0xff, entry),
        Ok(Entry::CopyWords { count: 16, .. })
    ));
    assert!(Mover::B.permits(op::COPY_WORDS));
    assert!(!Mover::NC.permits(op::COPY_WORDS));
    for (index, value) in [
        (1, at + 1),
        (2, crate::l1::LISTED.end as u32),
        (3, 0),
        (3, 1025),
        (4, 3),
        (5, u32::MAX),
        (6, 1),
        (6, op::COPY_REPS_MAX + 1),
        (7, op::copy_rep_strides(64, 64)),
    ] {
        let mut bad = entry;
        bad[index] = value;
        assert!(Entry::decode(0xff, bad).is_err());
    }
    // Valid 2-D word and halfword copies.
    let rep = [
        op::COPY_WORDS,
        at,
        at + 4096,
        8,
        4,
        4,
        16,
        op::copy_rep_strides(256, 64),
    ];
    assert_eq!(
        Entry::decode(0xff, rep),
        Ok(Entry::CopyWords {
            src: at,
            dst: at + 4096,
            count: 8,
            src_stride: 4,
            dst_stride: 4,
            reps: 16,
            src_rep: 256,
            dst_rep: 64,
            halfwords: false,
        })
    );
    // Misaligned rep step and overflow past LISTED are refused.
    let mut bad_align = rep;
    bad_align[7] = op::copy_rep_strides(258, 64);
    assert_eq!(Entry::decode(0xff, bad_align), Err(error::ALIGNMENT));
    let mut bad_end = rep;
    bad_end[2] = crate::l1::LISTED.end as u32 - 64;
    assert_eq!(Entry::decode(0xff, bad_end), Err(error::ALIGNMENT));
}

#[test]
fn host_moves_decode_only_inside_the_host_windows() {
    use super::*;
    let iatu = 0x1000_0000_0000_0000u64;
    let e = |op, host: u64, l1: u32, len: u32| {
        Entry::decode(
            0xFF,
            [op, host as u32, (host >> 32) as u32, 0, l1, len, 0, 0],
        )
    };
    assert_eq!(
        e(op::HOST_READ, iatu + 0x40, 0x2_0040, 4096),
        Ok(Entry::Host {
            write: false,
            host_lo: 0x40,
            host_hi: 0x1000_0000,
            l1: 0x2_0040,
            len: 4096
        })
    );
    assert!(matches!(
        e(op::HOST_WRITE, 0x1_4000_0000, 0x2_0000, 64),
        Ok(Entry::Host { write: true, .. })
    ));
    // The PCIe controller's DBI, its serdes configuration, an unused
    // window: refused.
    for host in [
        0xF800_0000_0000_0000u64,
        0xFFFF_FFFF_E000_0000,
        0x2000_0000_0000_0000,
    ] {
        assert_eq!(
            e(op::HOST_WRITE, host, 0x2_0000, 64),
            Err(error::OP),
            "{host:#x}"
        );
    }
    assert_eq!(e(op::HOST_READ, iatu, 0x2_0000, 0), Err(error::LENGTH));
    assert_eq!(
        e(op::HOST_READ, iatu + 16, 0x2_0000, 64),
        Err(error::ALIGNMENT)
    );
    assert_eq!(
        e(op::HOST_READ, iatu, crate::tensix::L1_SIZE as u32 - 64, 128),
        Err(error::ALIGNMENT)
    );
    // Across a 4 GiB boundary of the host address.
    assert_eq!(
        e(op::HOST_READ, iatu + 0xFFFF_FFC0, 0x2_0000, 128),
        Err(error::ALIGNMENT)
    );
    let mut extra = [op::HOST_READ, 0, 0x1000_0000, 0, 0x2_0000, 64, 0, 0];
    extra[3] = 1;
    assert_eq!(Entry::decode(0xFF, extra), Err(error::OP));
}

#[test]
fn launch_and_kernel_wait_decode_as_kernel_halves() {
    use super::*;
    let at = crate::l1::PROGRAM_CACHE.base as u32;
    let launch = [op::LAUNCH, 7, at, 4, 0, 0, at + 64, 8];
    assert_eq!(
        Entry::decode(0xFF, launch),
        Ok(Entry::Launch {
            generation: 7,
            programs: [(at, 4), (0, 0), (at + 64, 8)],
        })
    );
    assert_eq!(
        Entry::decode(0xFF, [op::KERNEL_WAIT, 7, 0, 0, 0, 0, 0, 0]),
        Ok(Entry::KernelWait { generation: 7 })
    );
    // Generation 0 is "not resident"; a wait carries nothing else.
    let mut zero = launch;
    zero[1] = 0;
    assert_eq!(Entry::decode(0xFF, zero), Err(error::GENERATION));
    assert_eq!(
        Entry::decode(0xFF, [op::KERNEL_WAIT, 0, 0, 0, 0, 0, 0, 0]),
        Err(error::GENERATION)
    );
    assert_eq!(
        Entry::decode(0xFF, [op::KERNEL_WAIT, 7, 1, 0, 0, 0, 0, 0]),
        Err(error::OP)
    );
    // A launch's programs are checked as a kernel's.
    let mut bad = launch;
    bad[2] = 8;
    assert_eq!(Entry::decode(0xFF, bad), Err(error::PROGRAM));
}

#[test]
fn a_good_read_decodes() {
    let d = Descriptor::decode(ALL, op::READ, 3, 2, 0x40, 0x2_0040, 4096).unwrap();
    assert_eq!(d.range.channel().index(), 3);
    assert_eq!((d.range.offset(), d.range.len(), d.port), (0x40, 4096, 2));
}

/// `CREDIT`: a Tensix coordinate, a word of `LISTED`, a value that adds something, the
/// reserved words zero. `WAIT_CREDIT`: a word of `LISTED`, any target (the count wraps).
#[test]
fn credits_decode_only_whole() {
    let word = crate::l1::DATA.base as u32 + 0x40;
    let good = [op::CREDIT, 4, 4, word, 1, 0, 0, 0];
    assert_eq!(
        Entry::decode(ALL, good),
        Ok(Entry::Credit {
            x: 4,
            y: 4,
            addr: word,
            value: 1
        })
    );
    let with = |k: usize, v: u32| {
        let mut e = good;
        e[k] = v;
        Entry::decode(ALL, e)
    };
    assert_eq!(with(4, 0), Err(error::LENGTH), "a credit of nothing");
    assert!(matches!(with(4, u32::MAX), Ok(Entry::Credit { .. })));
    assert_eq!(with(1, 8), Err(error::RANGE), "the non-memory column");
    assert_eq!(with(1, 0x40), Err(error::RANGE));
    assert_eq!(with(3, word + 2), Err(error::ALIGNMENT));
    assert_eq!(
        with(3, MAILBOX_BASE as u32 + 0x60),
        Err(error::ALIGNMENT),
        "a mover's own mailbox, the barrier's counter"
    );
    assert_eq!(with(3, crate::l1::LISTED.end as u32), Err(error::ALIGNMENT));
    // The op-level credit words, each of them and nothing either side.
    for i in 0..CREDIT_WORDS {
        assert!(matches!(with(3, credit_word(i)), Ok(Entry::Credit { .. })));
        let wait = [op::WAIT_CREDIT, credit_word(i), 1, 0, 0, 0, 0, 0];
        assert!(matches!(
            Entry::decode(ALL, wait),
            Ok(Entry::WaitCredit { .. })
        ));
    }
    assert_eq!(with(3, CREDITS as u32 - 4), Err(error::ALIGNMENT));
    assert_eq!(with(3, CREDITS_END as u32), Err(error::ALIGNMENT));
    assert_eq!(with(3, credit_word(0) + 2), Err(error::ALIGNMENT));
    for k in 5..8 {
        assert_eq!(with(k, 1), Err(error::OP));
    }
    let wait = [op::WAIT_CREDIT, word, u32::MAX, 0, 0, 0, 0, 0];
    assert_eq!(
        Entry::decode(ALL, wait),
        Ok(Entry::WaitCredit {
            addr: word,
            target: u32::MAX
        })
    );
    let mut misaligned = wait;
    misaligned[1] = word + 1;
    assert_eq!(Entry::decode(ALL, misaligned), Err(error::ALIGNMENT));
    let mut mailbox = wait;
    mailbox[1] = crate::dataflow::INPUT as u32;
    assert_eq!(
        Entry::decode(ALL, mailbox),
        Err(error::ALIGNMENT),
        "the streams' counters are not a channel's credit word"
    );
    let mut extra = wait;
    extra[3] = 1;
    assert_eq!(Entry::decode(ALL, extra), Err(error::OP));
}

/// `SKIP_IF` decodes its word and bound, and refuses a word outside the listed arena, a
/// misaligned one, or a trailing word set; `dead` is `>=` unsigned; what a skip may step over
/// is the reads, fills, copies and their records, never a credit, release, barrier, launch,
/// write or call (the negative controls of `skippable`).
#[test]
fn skip_if_decodes_refuses_and_skips_only_data() {
    let at = crate::l1::LISTED.base as u32 + 0x40;
    assert_eq!(
        Entry::decode(ALL, [op::SKIP_IF, at, 7, 0, 0, 0, 0, 0]),
        Ok(Entry::SkipIf { at, bound: 7 })
    );
    for bad in [at + 2, 0x10, crate::l1::LISTED.end as u32] {
        assert_eq!(
            Entry::decode(ALL, [op::SKIP_IF, bad, 7, 0, 0, 0, 0, 0]),
            Err(error::ALIGNMENT),
            "{bad:#x}"
        );
    }
    for k in 3..8 {
        let mut w = [op::SKIP_IF, at, 7, 0, 0, 0, 0, 0];
        w[k] = 1;
        assert_eq!(Entry::decode(ALL, w), Err(error::OP), "word {k}");
    }
    use crate::dataflow::{dead, gate};
    assert!(dead(7, 7) && dead(8, 7) && !dead(6, 7) && dead(u32::MAX, 7) && !dead(7, u32::MAX));
    assert!(dead(0, 0), "a bound of 0 is always dead");
    assert!(gate(0, 0) && gate(at, 3) && !gate(0, 3) && !gate(at + 1, 3) && !gate(0x10, 3));
    for op in [
        op::READ,
        op::READ_TRANSPOSED,
        op::READ_BROADCAST_COL,
        op::FILL,
        op::COPY_WORDS,
        op::INDEX_PICK,
        record::GATHER,
        record::GATHER_INDEXED,
        record::READ_RUN,
        record::SELECT_ROWS,
    ] {
        assert!(skippable(op), "{op:#x}");
    }
    for op in [
        op::CB,
        op::RELEASED,
        op::BARRIER,
        op::KERNEL,
        op::LAUNCH,
        op::KERNEL_WAIT,
        op::CREDIT,
        op::WAIT_CREDIT,
        op::WRITE,
        op::WRITE_L1,
        op::WRITE_L1_MCAST,
        op::CALL,
        op::PAIR,
        op::PAIR_CALL,
        op::SHARED,
        op::SKIP_IF,
        op::POKE,
        op::CHECK_FLAGS,
        op::COMPACT,
        record::SCATTER,
        record::WRITE_RUN,
        record::SCATTER_ROWS,
        record::FILL_PAD,
        record::PAD_WRITE,
        record::POKE_RUN,
    ] {
        assert!(!skippable(op), "{op:#x}");
    }
}

#[test]
fn retired_peer_ops_are_refused() {
    // `SIGNAL` and `WAIT_PEER` (12 and 13) had their own entries once, and
    // `CALL_BODY` (0x4B) called a layer body until layer sub-traces retired.
    for retired in [12, 13, 0x4B] {
        assert!(Entry::decode(ALL, [retired, 0, 1, 0, 0, 0, 0, 0]).is_err());
    }
}

#[test]
fn list_entries_decode_and_refuse() {
    let e = Entry::decode(
        ALL,
        [
            op::READ_TRANSPOSED,
            2,
            0,
            0x1040,
            0x2_0010,
            TILE_SLOT as u32,
            0,
            0,
        ],
    )
    .unwrap();
    let Entry::Move {
        descriptor,
        transform,
    } = e
    else {
        panic!("{e:?}")
    };
    assert_eq!(transform, Transform::Transpose);
    let b = Entry::decode(
        ALL,
        [
            op::READ_BROADCAST_COL,
            2,
            0,
            0x1040,
            0x2_0010,
            TILE_SLOT as u32,
            0,
            0,
        ],
    )
    .unwrap();
    assert!(matches!(
        b,
        Entry::Move {
            transform: Transform::BroadcastCol0,
            ..
        }
    ));
    assert_eq!(
        (descriptor.l1, descriptor.range.offset()),
        (0x2_0010, 0x1040)
    );
    // A transposed read is one whole slot, 64-aligned in DRAM (the scratch is).
    assert!(Entry::decode(
        ALL,
        [op::READ_TRANSPOSED, 2, 0, 0x1040, 0x2_0000, 4096, 0, 0]
    )
    .is_err());
    assert!(Entry::decode(
        ALL,
        [
            op::READ_TRANSPOSED,
            2,
            0,
            0x1010,
            0x2_0000,
            TILE_SLOT as u32,
            0,
            0
        ]
    )
    .is_err());
    // No lists inside lists.
    assert_eq!(
        Entry::decode(ALL, [op::LIST, 0, 0, 0, 0, 1, 0, 0]),
        Err(error::OP)
    );
    let w = Entry::decode(ALL, [op::WRITE, 1, 1, 0x40, 0x2_0040, 64, 0, 0]).unwrap();
    assert!(matches!(
        w,
        Entry::Move {
            transform: Transform::None,
            ..
        }
    ));
    // A fill: a slot inside L1 and a region, nothing else.
    let fill = [
        op::FILL,
        0xff80_0000,
        fill::param(5, 32),
        0x2_0000,
        0,
        0,
        0,
        0,
    ];
    assert_eq!(
        Entry::decode(ALL, fill),
        Ok(Entry::Fill {
            value: 0xff80_0000,
            param: fill::param(5, 32),
            dst: 0x2_0000,
            halfwords: false
        })
    );
    let half = [
        op::FILL_HALFWORDS,
        0x7fc1,
        fill::param(3, 7),
        0x2_0000,
        0,
        0,
        0,
        0,
    ];
    assert!(matches!(
        Entry::decode(ALL, half),
        Ok(Entry::Fill {
            halfwords: true,
            ..
        })
    ));
    let mut bad_half = half;
    bad_half[1] = 0x1_0000;
    assert!(Entry::decode(ALL, bad_half).is_err());
    let mut end_half = half;
    end_half[3] = (crate::tensix::L1_SIZE - BF16_TILE_SLOT) as u32;
    assert!(Entry::decode(ALL, end_half).is_ok());
    end_half[3] += 16;
    assert!(Entry::decode(ALL, end_half).is_err());
    let copy_half = [op::COPY_HALFWORDS, 0x2_0012, 0x2_1052, 1024, 0, 2, 0, 0];
    assert!(matches!(
        Entry::decode(ALL, copy_half),
        Ok(Entry::CopyWords {
            halfwords: true,
            ..
        })
    ));
    for opcode in [op::COPY_HALFWORDS, op::FILL_HALFWORDS] {
        assert!(Mover::B.permits(opcode));
        assert!(!Mover::NC.permits(opcode));
    }
    let mut bad_half = copy_half;
    bad_half[1] += 1;
    assert!(Entry::decode(ALL, bad_half).is_err());
    let mut bad_half = copy_half;
    bad_half[2] = crate::l1::LISTED.end as u32 - 2;
    assert!(Entry::decode(ALL, bad_half).is_err());
    let mut bad = fill;
    bad[2] = 0x2000;
    assert_eq!(Entry::decode(ALL, bad), Err(error::OP), "a region past 32");
    let mut bad = fill;
    bad[3] = crate::tensix::L1_SIZE as u32 - 64;
    assert_eq!(Entry::decode(ALL, bad), Err(error::ALIGNMENT));
    let mut bad = fill;
    bad[5] = 1;
    assert_eq!(Entry::decode(ALL, bad), Err(error::OP), "a stray word");
    // No arithmetic: what was `COMPUTE`'s add is a fill's shape now,
    // and the old kinds' words are refused as one.
    assert_eq!(
        Entry::decode(ALL, [op::FILL, 1, 0, 0x2_0000, 0x2_1040, 0x2_2080, 0, 0]),
        Err(error::OP)
    );
    assert_eq!((fill::extent(0), fill::extent(7)), (32, 7));
    // A kernel entry names a non-zero generation; a wait takes nothing.
    assert_eq!(
        Entry::decode(ALL, [op::KERNEL, 7, 0, 0, 0, 0, 0, 0]),
        Ok(Entry::Kernel {
            generation: 7,
            programs: [(0, 0); 3]
        })
    );
    // Resident programs: inside the cache, aligned, no longer than a slot.
    let at = crate::l1::PROGRAM_CACHE.base as u32;
    assert_eq!(
        Entry::decode(ALL, [op::KERNEL, 7, at, 10, 0, 0, at + 64, 3]),
        Ok(Entry::Kernel {
            generation: 7,
            programs: [(at, 10), (0, 0), (at + 64, 3)]
        })
    );
    // A looped program's length word passes through, flag and all.
    let looped = 10 | crate::mailbox::loops::LOOPED;
    assert_eq!(
        Entry::decode(ALL, [op::KERNEL, 7, at, looped, 0, 0, 0, 0]),
        Ok(Entry::Kernel {
            generation: 7,
            programs: [(at, looped), (0, 0), (0, 0)]
        })
    );
    for bad in [
        [op::KERNEL, 7, 0x2_0000, 10, 0, 0, 0, 0],
        [op::KERNEL, 7, at + 4, 10, 0, 0, 0, 0],
        [
            op::KERNEL,
            7,
            at,
            crate::mailbox::PROGRAM_MAX + 1,
            0,
            0,
            0,
            0,
        ],
        [
            op::KERNEL,
            7,
            crate::tensix::L1_SIZE as u32 - 16,
            8,
            0,
            0,
            0,
            0,
        ],
    ] {
        assert_eq!(Entry::decode(ALL, bad), Err(error::PROGRAM), "{bad:x?}");
    }
    assert_eq!(
        Entry::decode(ALL, [op::KERNEL, 0, 0, 0, 0, 0, 0, 0]),
        Err(error::GENERATION)
    );
    assert_eq!(
        Entry::decode(ALL, [op::WAIT, 0, 0, 0, 0, 0, 0, 0]),
        Ok(Entry::Wait { prefetch: false })
    );
    assert_eq!(
        Entry::decode(ALL, [op::WAIT, WAIT_PREFETCH, 0, 0, 0, 0, 0, 0]),
        Ok(Entry::Wait { prefetch: true })
    );
    assert_eq!(
        Entry::decode(ALL, [op::WAIT, 2, 0, 0, 0, 0, 0, 0]),
        Err(error::RANGE)
    );
}

#[test]
fn every_refusal_has_its_code() {
    let dec = |u, op, ch, p, off, l1, len| Descriptor::decode(u, op, ch, p, off, l1, len);
    assert_eq!(dec(ALL, 3, 0, 0, 0, 0x2_0000, 16), Err(error::OP));
    assert_eq!(dec(ALL, op::READ, 0, 0, 0, 0x2_0000, 0), Err(error::LENGTH));
    assert_eq!(dec(ALL, op::READ, 0, 3, 0, 0x2_0000, 16), Err(error::PORT));
    assert_eq!(dec(ALL, op::READ, 8, 0, 0, 0x2_0000, 16), Err(error::RANGE));
    // A channel the chip did not report cannot be named.
    assert_eq!(
        dec(0xFE, op::READ, 0, 0, 0, 0x2_0000, 16),
        Err(error::RANGE)
    );
    assert_eq!(
        dec(ALL, op::READ, 0, 0, 0xFEFF_FFF0, 0x2_0000, 32),
        Err(error::RANGE)
    );
    // C64 for reads, C16 for writes.
    assert_eq!(
        dec(ALL, op::READ, 0, 0, 0x20, 0x2_0000, 16),
        Err(error::ALIGNMENT)
    );
    assert_eq!(
        dec(ALL, op::READ, 0, 0, 0x10, 0x2_0000, 16),
        Err(error::ALIGNMENT)
    );
    assert!(dec(ALL, op::WRITE, 0, 0, 0x10, 0x2_0010, 16).is_ok());
    assert_eq!(
        dec(ALL, op::WRITE, 0, 0, 0x8, 0x2_0000, 16),
        Err(error::ALIGNMENT)
    );
    // L1 ends at 1.5 MiB.
    assert_eq!(
        dec(
            ALL,
            op::READ,
            0,
            0,
            0,
            crate::tensix::L1_SIZE as u32 - 64,
            128
        ),
        Err(error::ALIGNMENT)
    );
}
