use super::*;

mod entry;
mod loops;
mod read_plan;
mod tile_to_tile;

const ALL: u32 = 0xFF;

/// An entry's own time goes to one entry sum by what it is, and an entry whose time the `OPS`
/// mode stamps, or that stamps waits inside it, to none: a row never holds a stamped span twice.
#[test]
fn an_entry_is_timed_in_one_sum_or_none() {
    use super::b_totals::{of_entry, What, CYCLES, ENTRIES};
    use super::{op, record, trace_mode};
    for o in 0..0x100 {
        match of_entry(o) {
            Some(w) => {
                assert!((ENTRIES..CYCLES).contains(&(w as usize)), "{o:#x}");
                assert!(!trace_mode::ops_stamped(o), "{o:#x}");
            }
            None => assert!(
                trace_mode::ops_stamped(o)
                    || matches!(o, op::PAIR_CALL | op::PAIR | op::WAIT | op::CALL),
                "{o:#x}"
            ),
        }
    }
    assert_eq!(of_entry(record::GATHER), Some(What::Gather));
    assert_eq!(of_entry(record::SELECT_ROWS), Some(What::Select));
    assert_eq!(of_entry(record::GATHER_INDEXED), Some(What::Indexed));
    assert_eq!(of_entry(record::READ_RUN), Some(What::Records));
    assert_eq!(of_entry(record::POKE_RUN), None);
    assert_eq!(of_entry(op::READ), Some(What::Reads));
    assert_eq!(of_entry(op::READ_TRANSPOSED), Some(What::Reads));
    assert_eq!(of_entry(op::READ_L1), Some(What::L1));
    assert_eq!(of_entry(op::FILL), Some(What::Copies));
    assert_eq!(of_entry(op::CREDIT), Some(What::Singles));
    assert_eq!(of_entry(op::BARRIER), None);
    assert_eq!(of_entry(op::KERNEL), None);
}

/// A stream's cap from [`STREAM_CAP`]'s word: the low half for FP32, the high half for BF16
/// unless it is 0, and 0 the tile cap; an older host's plain word is both.
#[test]
fn a_stream_cap_word_holds_an_fp32_cap_and_a_bf16_one() {
    let w = stream_caps(2, 3);
    assert_eq!((stream_cap(w, false), stream_cap(w, true)), (2, 3));
    assert_eq!((stream_cap(2, false), stream_cap(2, true)), (2, 2));
    let w = stream_caps(0, 4);
    assert_eq!(
        (stream_cap(w, false), stream_cap(w, true)),
        (TILE_IN_FLIGHT_CAP, 4)
    );
    assert_eq!(stream_cap(0, true), TILE_IN_FLIGHT_CAP);
}

#[test]
fn the_nc_stub_jumps_to_the_image() {
    // `lui t0, 0x170` and `jr t0`, as llvm-objdump decodes these words.
    assert_eq!(nc::stub(0x17_0000), [0x0017_02B7, 0x0002_8067]);
    assert_eq!(nc::stub(nc::IMAGE_BASE), [0x0001_A2B7, 0x0002_8067]);
}

#[test]
fn face_index_matches_the_four_face_order() {
    assert_eq!(face_index(0, 0), 0);
    assert_eq!(face_index(0, 16), 256);
    assert_eq!(face_index(16, 0), 512);
    assert_eq!(face_index(31, 31), 1023);
    assert_eq!(face_index(1, 2), 18);
}

#[test]
fn b_reads_and_nc_writes() {
    use record::{GATHER, PAD_WRITE, READ_RUN, SCATTER, WRITE_RUN};
    let writes = [op::WRITE, SCATTER, WRITE_RUN, PAD_WRITE];
    let reads = [
        op::READ,
        op::READ_TRANSPOSED,
        op::READ_BROADCAST_COL,
        GATHER,
        READ_RUN,
        record::FILL_PAD,
    ];
    let control = [
        op::FILL,
        op::KERNEL,
        op::LAUNCH,
        op::KERNEL_WAIT,
        op::BARRIER,
        op::POKE,
        op::CALL,
        op::HOST_READ,
        op::HOST_WRITE,
        op::TILIZE,
        op::UNTILIZE,
        op::PAIR,
        op::PAIR_CALL,
        op::RELEASED,
    ];
    let shared = [op::WAIT, op::CB, op::CREDIT, op::WAIT_CREDIT];
    for o in writes {
        assert!(!Mover::B.permits(o) && Mover::NC.permits(o), "{o:#x}");
    }
    for o in reads.into_iter().chain(control) {
        assert!(Mover::B.permits(o) && !Mover::NC.permits(o), "{o:#x}");
    }
    for o in shared {
        assert!(Mover::B.permits(o) && Mover::NC.permits(o), "{o:#x}");
    }
}

#[test]
fn a_window_word_keeps_its_bounds_beside_its_flags() {
    // Without flags, as the word always read.
    assert_eq!(trace_window(7 | 300 << 16), (7, 300, 0));
    assert_eq!(
        trace_window(7 | 300 << 16 | TRACE_WINDOW_LEAD_BARE),
        (7, 300, TRACE_WINDOW_LEAD_BARE)
    );
    assert_eq!(
        trace_window(1 << 16 | TRACE_WINDOW_BARE),
        (0, 1, TRACE_WINDOW_BARE)
    );
    let max = TRACE_WINDOW_OPS - 1;
    let all = max | max << 16 | TRACE_WINDOW_LEAD_BARE | TRACE_WINDOW_BARE;
    assert_eq!(
        trace_window(all),
        (max, max, TRACE_WINDOW_LEAD_BARE | TRACE_WINDOW_BARE)
    );
}
