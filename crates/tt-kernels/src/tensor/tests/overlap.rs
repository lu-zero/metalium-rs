//! When an op's runs are dealt two a unit, to overlap.

use crate::tile_op::distribute::{pipeline_share, pipelined_runs, Overlap};

/// `len` one-tile items on `units`, in runs of at most 64 tiles.
fn runs(len: usize, units: usize, overlap: Overlap) -> bool {
    pipelined_runs(len, 1, units, 64, overlap).is_some()
}

#[test]
fn a_serialized_op_never_overlaps() {
    for units in [1, 8, 32] {
        assert!(!runs(1 << 20, units, Overlap::Off), "{units} units");
    }
}

/// Where card 0 measured fresh ops: on one tile overlap gained from 49
/// tiles; on eight it lost to 1152 tiles a unit and gained from 1568
/// (`PIPELINE_SHARE_PER_UNIT`); on 32 it lost at every size measured.
#[test]
fn a_fresh_op_asks_more_of_each_unit_the_more_units_there_are() {
    assert_eq!(pipeline_share(Overlap::Fresh, 1), 48);
    assert!(runs(48, 1, Overlap::Fresh) && !runs(47, 1, Overlap::Fresh));
    let eight = pipeline_share(Overlap::Fresh, 8);
    assert!((1152..=1568).contains(&eight), "{eight}");
    // 2048 x 2048 is 4096 tiles: 512 a unit, which lost.
    assert!(!runs(4096, 8, Overlap::Fresh));
    assert!(runs(8 * eight, 8, Overlap::Fresh) && !runs(8 * eight - 1, 8, Overlap::Fresh));
    // 4096 x 4096 is 16384 tiles: 2048 a unit, which gained.
    assert!(runs(16384, 8, Overlap::Fresh));
    // 6144 x 6144 is 36864 tiles: 1152 a unit on 32, which lost 1.38.
    assert!(!runs(36864, 32, Overlap::Fresh));
}

/// A replay pays no host time for its runs: a capture overlaps from 32
/// tiles a unit, whatever the units (8 tiles a unit lost 1.6% on 32).
#[test]
fn a_captured_op_asks_the_same_of_every_unit() {
    for units in [1, 2, 8, 32] {
        let share = pipeline_share(Overlap::Captured, units);
        assert_eq!(share, 32);
        assert!(runs(share * units, units, Overlap::Captured), "{units}");
        assert!(
            !runs(share * units - 1, units, Overlap::Captured),
            "{units}"
        );
    }
    // 512 x 512 on 8 units, 32 on 32 units.
    assert!(runs(256, 8, Overlap::Captured) && !runs(256, 32, Overlap::Captured));
    assert!(runs(1024, 32, Overlap::Captured));
    // A capture never asks less than a fresh op's one-unit share.
    assert!(pipeline_share(Overlap::Fresh, 1) > pipeline_share(Overlap::Captured, 1));
}
