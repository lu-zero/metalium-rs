//! How a row that many units read reaches them: its holders and its rectangles.

use std::collections::{BTreeMap, BTreeSet};

use super::{Graph, Held, Place};

/// Rectangles covering exactly `tiles`: each row's runs of adjacent columns, runs of the same
/// columns on adjacent rows merged. Deterministic.
pub fn rectangles(tiles: &[(u8, u8)]) -> Vec<((u8, u8), (u8, u8))> {
    let mut rows: BTreeMap<u8, BTreeSet<u8>> = BTreeMap::new();
    for &(x, y) in tiles {
        rows.entry(y).or_default().insert(x);
    }
    let mut runs: Vec<(u8, u8, u8)> = Vec::new();
    for (&y, xs) in &rows {
        let mut it = xs.iter().copied();
        let Some(mut a) = it.next() else { continue };
        let mut b = a;
        for x in it {
            if x == b + 1 {
                b = x;
            } else {
                runs.push((a, b, y));
                a = x;
                b = x;
            }
        }
        runs.push((a, b, y));
    }
    runs.sort_by_key(|&(a, b, y)| (a, b, y));
    let mut out: Vec<((u8, u8), (u8, u8))> = Vec::new();
    for (a, b, y) in runs {
        match out.last_mut() {
            Some((s, e)) if s.0 == a && e.0 == b && e.1 + 1 == y => e.1 = y,
            _ => out.push(((a, y), (b, y))),
        }
    }
    out
}

/// How a row that many units read whole reaches them (`docs/guide/l1-residency.md`):
/// a product's packed `A`, RMSNorm's twin. Its producers each hold a few of its face rows; every
/// reader needs all of them. [`crate::session::Session::probe_row_delivery`] measures each.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowScheme {
    /// Through GDDR, as without residency: each producer writes its face rows into the twin, each
    /// reader reads the twin whole.
    Gddr,
    /// Phase 2's: each producer writes each face row into its own region if it reads the row, and
    /// multicasts it to every rectangle of the other readers (2e: ~250 us a multiply, the
    /// rectangles' multicasts serialized).
    Multicast,
    /// [`RowScheme::Multicast`], its multicasts marked as runs
    /// ([`tt_isa::dm::MCAST_RUN_ACKS`]): each one's acknowledgements waited for by the next.
    MulticastRunAcks,
    /// Each producer writes each face row to `h` holders among the readers ([`holders`]);
    /// each reader pulls the row whole from its holder, one `READ_L1` a request.
    Held(usize),
    /// Each producer writes each face row to one gatherer (the middle reader); an op of its
    /// own then multicasts the row whole from there, a request at a time, to every rectangle of the
    /// other readers, which read their own copy.
    Relay,
}

/// The rows of `g` a plan of `place` holds on `h` readers of each group that reads them alike
/// ([`Rows::Held`]): a row every reader reads whole (one group), and [`Tensor::grouped_rows`].
///
/// [`Rows::Held`]: super::Rows::Held
/// [`Tensor::grouped_rows`]: super::Tensor::grouped_rows
pub(super) fn held_rows(g: &Graph, place: &[Place], h: usize) -> BTreeMap<usize, Held> {
    let held = |(t, p): (usize, &Place)| {
        let tensor = &g.tensors[t];
        let resident = matches!(p, Place::Resident { .. });
        if !(resident && (tensor.replicated() || tensor.grouped_rows())) {
            return None;
        }
        let (mut all, mut of) = (Vec::new(), BTreeMap::new());
        for readers in tensor.reader_groups().values() {
            let (holders, theirs) = holders(readers, h);
            all.extend(holders);
            of.extend(theirs);
        }
        all.sort_unstable();
        Some((t, Held { holders: all, of }))
    };
    place.iter().enumerate().filter_map(held).collect()
}

/// The holders of a row read whole by `readers` (ascending unit indices) when `h` of them hold it
/// ([`RowScheme::Held`]): the readers split into `h` contiguous runs ([`crate::tensor::runs`]),
/// each held by its middle reader. Returns the holders, ascending, and each reader's holder. Pure
/// in `readers`, so every repeat of a layer, whose readers are the same units, picks the same.
pub fn holders(readers: &[usize], h: usize) -> (Vec<usize>, BTreeMap<usize, usize>) {
    let h = h.clamp(1, readers.len().max(1));
    let mut held = Vec::with_capacity(h);
    let mut of = BTreeMap::new();
    for run in crate::tensor::runs(readers.len(), h, usize::MAX) {
        let holder = readers[run.start + run.len() / 2];
        held.push(holder);
        for &r in &readers[run] {
            of.insert(r, holder);
        }
    }
    (held, of)
}
