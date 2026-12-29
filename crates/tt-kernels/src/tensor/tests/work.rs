//! How work is dealt out over units.

use crate::tensor::work::{blocks, runs};

/// A row view's records name its first tile, so they expand as the
/// view's own lists did.

#[test]
fn runs_cover_every_item_once_evenly_and_within_the_limit() {
    for len in 0..60 {
        for units in 1..12 {
            for max in [1, 5, 96] {
                let r = runs(len, units, max);
                let items: Vec<usize> = r.iter().cloned().flatten().collect();
                assert_eq!(items, (0..len).collect::<Vec<_>>(), "{len} {units} {max}");
                let sizes: Vec<usize> = r.iter().map(|x| x.len()).collect();
                assert!(sizes.iter().all(|&n| n <= max), "{sizes:?}");
                let (lo, hi) = (sizes.iter().min(), sizes.iter().max());
                if let (Some(lo), Some(hi)) = (lo, hi) {
                    assert!(hi - lo <= 1, "{len} {units} {max}: {sizes:?}");
                }
                // One run per unit whenever there are items enough.
                if len >= units && len <= units * max {
                    assert_eq!(r.len(), units, "{len} {units} {max}");
                }
            }
        }
    }
}

#[test]
fn blocks_shrink_until_every_unit_has_one_and_never_grow() {
    for (mt, nt) in [(1, 1), (2, 4), (2, 1), (3, 9), (8, 16), (25, 4)] {
        for (mc, nc) in [(mt, nt), (1, nt), (mt.min(2), 1)] {
            for units in [1, 2, 3, 8, 120] {
                let [bm, bn] = blocks([mt, nt], [mc, nc], units);
                assert!(bm >= 1 && bm <= mc && bn >= 1 && bn <= nc);
                let count = mt.div_ceil(bm) * nt.div_ceil(bn);
                assert!(
                    count >= units.min(mt * nt) || (bm, bn) == (1, 1),
                    "[{mt}, {nt}] from [{mc}, {nc}] for {units}: [{bm}, {bn}] -> {count}"
                );
                if units == 1 {
                    assert_eq!([bm, bn], [mc, nc], "one unit keeps the plan's block");
                }
            }
        }
    }
}
