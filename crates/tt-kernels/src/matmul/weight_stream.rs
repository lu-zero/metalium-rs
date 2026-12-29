//! A dense product whose partials never leave `Dst` (`docs/learnings/performance-log.md`, "Weight
//! streaming"): for each subblock of at most `2 x 4` result tiles a unit runs all of its `K`, and
//! packs once. `A`'s strip (one or two tile rows by the unit's `K`) stays in its L1 for the whole
//! product; `B`'s columns pass by in chunks of `kq` `K` tiles, each read by one unit of a group
//! and multicast to the rest.
//!
//! **`K` in parts.** Where a strip of all of `K` does not fit L1, `K` is cut over units: the unit of
//! one part packs a subblock's FP32 partial and writes it into the L1 of the unit of the next, which
//! loads it into `Dst` before its first chunk. So every result takes its `K` tiles in
//! ascending order, on the FP32 accumulator, whichever units run it: the bits are the blocked
//! product's at the same fidelity (ADR 0005).
//!
//! **A subblock is all of `Dst`** (full sync, eight FP32 tiles): the packer has it for one pack a
//! subblock, once in `K` tiles, so a second half would hide nothing worth its tiles, while two
//! rows halve the `B` tiles a pair the stream must bring. A `K` step holds `A`'s first tile in
//! `SrcB` while `B`'s `w` tiles pass through `SrcA`, then `A`'s second while they pass back: the tile
//! at the turn is unpacked once for both.

mod jobs;
mod roles;

use crate::matmul::{Fidelity, Slots, SrcRoute};
use crate::tensor::{self, DramTensor};
use jobs::place;
use tt_isa::format::TileFormat;

pub(crate) use jobs::jobs;
pub use jobs::RING;

/// The most result columns of a subblock.
pub const WIDTH: usize = 4;
/// The most result rows of a subblock, and so of a unit's strip of `A`.
pub const ROWS: usize = 2;
/// The most units a strip's `K` is cut over.
pub const PARTS: usize = 4;
/// The fewest strips [`choose`] streams for, a unit each: fewer share a read too little.
const STRIPS: usize = 8;
/// The most chunks a subblock [`choose`] takes: all of one subblock's lists go in one.
const CHUNKS: usize = 12;

/// Products this process has built as streams: what a gate reads to know one was.
static BUILT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many products [`jobs`] has built in this process.
pub fn built() -> u64 {
    BUILT.load(std::sync::atomic::Ordering::Relaxed)
}

/// A gate's negative control: each multicast of a chunk lands one `B` tile past its slot.
static MISROUTE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a stream's chunks land one tile past their slots (a gate's negative control: the
/// product must then differ). Read as an op is built.
#[doc(hidden)]
pub fn probe_misroute(on: bool) {
    MISROUTE.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// What a stream leaves out or does twice, for a timing bound. Without its reads or its multicasts the
/// product is **wrong** and only its time means anything; the rest keep its bits. Every credit and
/// handshake stays. Read as an op is built (`silicon_probe_weight_stream`).
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Probe {
    /// A sender's chunks (with [`Feed::Own`], every unit's) not read from GDDR.
    pub no_read: bool,
    /// A sender's chunks not multicast; the word that says they are there still is.
    pub no_data: bool,
    /// Only every other chunk treated so: a sender's cost a chunk halved, with both of the above.
    pub alternate: bool,
    /// Batches that do nothing after each chunk's: what a launch and the roles' meeting cost.
    pub empty: u8,
    /// Each chunk's kernel in two, over the same slot: a boundary without a sender's part.
    pub cut: bool,
    /// The unpack and math roles' setup only at a subblock's first kernel.
    pub no_setup: bool,
}

impl Probe {
    fn skips(self, what: bool, chunk: usize) -> bool {
        what && !(self.alternate && chunk % 2 == 0)
    }
}

static PROBE: std::sync::Mutex<Probe> = std::sync::Mutex::new(Probe {
    no_read: false,
    no_data: false,
    alternate: false,
    empty: 0,
    cut: false,
    no_setup: false,
});

/// Build the streams from now on with `p` left out, process-wide.
#[doc(hidden)]
pub fn probe(p: Probe) {
    *PROBE.lock().unwrap() = p;
}

/// How a product is cut: what [`jobs`] builds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    /// Result rows a unit's strip holds, at most [`ROWS`].
    pub rows: usize,
    /// `K` tiles a chunk of the stream, at most.
    pub kq: usize,
    /// Parts of `K`, a unit each.
    pub parts: usize,
    /// Groups of result columns.
    pub groups: usize,
    /// Chunks of `B` a unit's ring holds.
    pub ring: usize,
}

/// Where a unit's `B` comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Feed {
    /// Each unit reads all of its own.
    Own,
    /// Read by one unit of each rectangle of a group and multicast to its rest.
    Stream,
}

/// What `[m, k, n]` tiles cut as `s` take on a card, us: a fit to cuts of Muse Glimmer 1.5's four
/// chunk products (BF16 by BFP8, HiFi2; runs `1798327860` and `1798328108`,
/// `docs/learnings/performance-log.md`, "A weight stream's sender"). Within 5% of fourteen cuts of
/// three of them, and from 14% under to 7% over five of the smallest (`[30, 64, 208]`).
fn estimate([mt, kt, nt]: [usize; 3], s: Shape, slots: Slots) -> f64 {
    let k_part = kt.div_ceil(s.parts);
    let chunks = k_part.div_ceil(s.kq);
    let subblocks = nt.div_ceil(s.groups).div_ceil(WIDTH);
    let units = mt.div_ceil(s.rows) * s.parts * s.groups;
    // Every unit reads its strip before its first subblock ends: GDDR's rate.
    let load = (units * s.rows * k_part) as f64 * slots.a as f64 / 450e3;
    // A chunk: its kernel, or its sender's part, whichever is longer.
    let kernel = 0.27 * s.kq as f64;
    let send = 2.7 + 0.17 * s.kq as f64 * slots.b as f64 / 1152.0;
    // A subblock whose partial is both loaded and handed on.
    let handed = if s.parts > 2 { 1.0 } else { 0.0 };
    load + (subblocks + s.parts - 1) as f64 * (chunks as f64 * (kernel.max(send) + 0.1) + handed)
}

/// Whether a product of `rows` rows may be a stream by its shape ([`choose`]), whole tile rows and
/// strips enough: one whose BFP8 result is packed as it is made, not made in F32 and converted.
pub fn takes_rows(rows: usize) -> bool {
    rows % 32 == 0 && (rows / 32).div_ceil(ROWS) >= STRIPS
}

/// How to cut `a @ b` as a weight stream on `units` units: a BF16 `A`, a block-float `B` stored by
/// column, HiFi2, strips enough to share a read, and a time modelled at least 10% under the blocked
/// product's at 110 TFLOPS on 120 units, its best on the four products timed (90-97 on the narrower
/// two). A BFP4 or BFP2 `B` makes the blocked product faster than that, by up to 150 TFLOPS, and the
/// stream too: it took 10-30% less on all four (`docs/learnings/performance-log.md`, "Muse Glimmer
/// 1.5 in fewer bits"). `None`, as it was, for anything else: nothing else was timed.
pub(crate) fn choose(
    a: &DramTensor,
    b: &DramTensor,
    fidelity: Fidelity,
    units: usize,
) -> Option<Shape> {
    let ([mt, kt], [_, nt]) = (a.grid(), b.grid());
    let route = SrcRoute::edges(a.format(), b.format())?;
    let narrow = [TileFormat::BFP8, TileFormat::BFP4, TileFormat::BFP2];
    if route.packed_a() != Some(TileFormat::BF16)
        || !route.packed_b().is_some_and(|b| narrow.contains(&b))
        || b.placement.layout() != tensor::Layout::ByColumn
        || fidelity != Fidelity::HiFi2
        || mt.div_ceil(ROWS) < STRIPS
    {
        return None;
    }
    let (slots, strips) = (route.slots(), mt.div_ceil(ROWS));
    let mut best: Option<(f64, Shape)> = None;
    for parts in 1..=PARTS {
        let k_part = kt.div_ceil(parts);
        let most = units / (strips * parts);
        // As many groups as there are units for, if each has as many subblocks as the rest.
        let Some(groups) = (1..=most.min(nt)).rev().find(|&g| even(nt, g)) else {
            continue;
        };
        let least = match parts {
            1 if nt.div_ceil(groups) <= WIDTH => 1,
            1 => 2,
            _ => 3,
        };
        for chunks in least..=CHUNKS.min(k_part) {
            let s = Shape {
                rows: ROWS,
                kq: k_part.div_ceil(chunks),
                parts,
                groups,
                ring: 3,
            };
            let whole = (0..parts).all(|p| {
                let k = (k_part * (p + 1)).min(kt).saturating_sub(k_part * p);
                k.div_ceil(s.kq) == chunks
            });
            let us = estimate([mt, kt, nt], s, slots);
            if whole
                && best.is_none_or(|(b, _)| us < b)
                && crate::l1::unnoted(|| place(s, k_part, slots)).is_ok()
            {
                best = Some((us, s));
            }
        }
    }
    let flops = 2.0 * (mt * kt * nt) as f64 * 32768.0;
    let blocked = flops / (110e6 * units as f64 / 120.0);
    best.filter(|&(us, _)| us < 0.9 * blocked).map(|(_, s)| s)
}

/// Whether `nt` columns in `groups` give each as many subblocks.
fn even(nt: usize, groups: usize) -> bool {
    let of = |g: usize| ((g + 1) * nt / groups - g * nt / groups).div_ceil(WIDTH);
    (1..groups).all(|g| of(g) == of(0))
}

/// The gather list of a subblock's later chunks: an op is not cut between lists there, since a
/// unit's `Dst` and what its partner waits for span them.
pub const HELD: &str = "weight-stream chunk";

#[cfg(test)]
mod tests;
