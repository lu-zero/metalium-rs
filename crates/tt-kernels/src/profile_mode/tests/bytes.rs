//! Bytes and addresses counted from entries.

use super::*;
use tt_isa::dm::record;

use crate::profile_mode::bytes::{CHANNELS, PORTS};

/// A product's `B` reads land by channel and NoC #0 endpoint as its tensor and the mover's
/// port rotation place them: a `[4, 16]`-tile weight over eight channels puts its column `j`
/// on channel `j % 8`, two columns a channel, each read on the port its rotation names, or
/// CMFW's where that is NoC #1's (the rule written out here, not `port_for`).
/// What an op reads back is counted once a read, however often the place was written.
#[test]
fn an_address_written_twice_is_read_back_once() {
    let mut t = Touched {
        read: vec![(100, 164)],
        write: vec![(100, 164), (64, 132), (100, 164), (0, 500)],
        ..Touched::default()
    };
    assert_eq!(t.reuse().read_back, 64);
}

#[test]
fn a_gathers_reads_are_counted_by_channel_and_endpoint() {
    let (kt, ct) = (4u32, 16u32);
    let b = record::TensorRef {
        n: 8,
        channels: [0, 1, 2, 3, 4, 5, 6, 7],
        base: [0x10_0000; 8],
        first: 0,
        ct,
        col_tiles: 0,
        slot: 0,
    };
    let [a0, a1] = record::TensorRef::default().encode();
    let [b0, b1] = b.encode();
    let head = [
        record::GATHER,
        record::GATHER_A_RESIDENT | kt << 8,
        0x2_0000,
        0x6_0000,
        0,
        1,
        0,
        ct,
    ];
    let mut got = OpBytes::default();
    got.count(&[head, a0, a1, b0, b1]);
    let tile = tt_isa::dm::TILE_SLOT;
    let mut want = [[0u64; PORTS]; CHANNELS];
    for kk in 0..kt as usize {
        for j in 0..ct as usize {
            let ch = j % 8;
            let (noc1, cmfw) = (
                if ch < 4 { 1 } else { 0 },
                if (1..=3).contains(&ch) { 0 } else { 2 },
            );
            let port = match (kk + j) % 3 {
                p if p == noc1 => cmfw,
                p => p,
            };
            want[ch][port] += tile;
        }
    }
    assert_eq!(got.endpoint, want);
    for (c, ports) in got.endpoint.iter().enumerate() {
        assert_eq!(
            ports.iter().sum::<u64>(),
            2 * kt as u64 * tile,
            "channel {c}"
        );
        assert_eq!(
            ports[if c < 4 { 1 } else { 0 }],
            0,
            "NoC #1's endpoint, channel {c}"
        );
    }
    assert_eq!(got.read, got.endpoint.iter().flatten().sum::<u64>());
    // Read ahead, the same bytes are the op's own and none in its span.
    let mut op = OpBytes::default();
    op.add(&got);
    op.ahead_endpoint = got.endpoint;
    assert_eq!(op.span_endpoint(), [[0; PORTS]; CHANNELS]);
}
