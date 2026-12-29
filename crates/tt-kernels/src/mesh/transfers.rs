//! Tensors' slots packed into a sender's list of transfers.

use tt_isa::noc::{Noc0, NocCoord};

use super::exchange::arrived_at;
use crate::link::{Dest, Entry, Piece, Source};
use crate::tensor::DramTensor;

#[cfg(doc)]
use super::ARRIVED;

/// The window of a mesh's links (`queue::WINDOW`): transfers of 64 KiB, four under way.
pub(super) const LINK_WINDOW: u32 = 4;

/// The transfers by which card `sender` copies each pair's first tensor's tile slots into the
/// second's, on the other card: each slot merged into an earlier range that it extends on both sides
/// (interleaved tensors of one layout: a channel's slots, one range), the ranges cut to whole
/// transfers dealt over the channels ([`deal`]), and what is left gathered as pieces into vectored
/// entries ([`pack`]). Each entry signals the receiving card's [`ARRIVED`] word once.
pub(super) fn transfers_many(
    pairs: &[(&DramTensor, &DramTensor)],
    words: NocCoord<Noc0>,
    max: u32,
    sender: usize,
) -> Vec<Entry> {
    let mut ranges = Vec::new();
    for (t, o) in pairs {
        ranges.extend(slot_ranges(t, o));
    }
    packed(ranges, words, max, sender)
}

/// `ranges` as entries: whole transfers first ([`deal`]), then what is left, in even shares.
fn packed(ranges: Ranges, words: NocCoord<Noc0>, max: u32, sender: usize) -> Vec<Entry> {
    let (whole, rest) = deal(ranges, max, sender);
    let share = even_share(&rest, max);
    let mut entries = pack(whole, words, max.into());
    entries.extend(pack(rest, words, share));
    entries
}

type Ranges = Vec<(tt_isa::dram::DramRange, tt_isa::dram::DramRange)>;

/// `ranges` cut to whole transfers of `max` bytes, taken from each range in turn, and what is left of
/// each. A range is one channel's, on both cards, and a link has the next transfer's reads and the
/// last one's writes under way at once (`queue::WINDOW`): in the ranges' own order those would all be
/// one channel's. Every other card begins half the ranges on, for its reads are at the memory that a
/// neighbour's transfers are written to.
fn deal(mut ranges: Ranges, max: u32, sender: usize) -> (Ranges, Ranges) {
    // Room for the piece, and for data that begins off a 64-byte line.
    let whole = u64::from(max) / 64 * 64 - 64;
    let half = ranges.len() / 2;
    ranges.rotate_left(if sender % 2 == 0 { 0 } else { half });
    let part = |(src, dst): &(tt_isa::dram::DramRange, tt_isa::dram::DramRange), at, len| {
        let of = |r: &tt_isa::dram::DramRange| r.channel().range(r.offset() + at, len);
        (of(src).expect("inside"), of(dst).expect("inside"))
    };
    let (mut out, mut rest) = (Vec::new(), Vec::new());
    for k in 0..ranges
        .iter()
        .map(|(s, _)| s.len() / whole)
        .max()
        .unwrap_or(0)
    {
        let long = ranges.iter().filter(|(s, _)| s.len() / whole > k);
        out.extend(long.map(|r| part(r, k * whole, whole)));
    }
    for r in &ranges {
        let (len, done) = (r.0.len(), r.0.len() / whole * whole);
        if len > done {
            rest.push(part(r, done, len - done));
        }
    }
    (out, rest)
}

/// The bytes of `tensors`' tile slots.
pub(super) fn slot_bytes<'a>(tensors: impl IntoIterator<Item = &'a DramTensor>) -> u64 {
    tensors
        .into_iter()
        .map(|t| {
            let [rt, ct] = t.grid();
            (0..rt)
                .flat_map(|r| (0..ct).map(move |c| (r, c)))
                .map(|(r, c)| t.tile(r, c).len())
                .sum::<u64>()
        })
        .sum()
}

/// `t`'s slots and `o`'s, merged into ranges each slot extends on both sides
/// (of any length: [`pack`] cuts them to its transfers).
fn slot_ranges(
    t: &DramTensor,
    o: &DramTensor,
) -> Vec<(tt_isa::dram::DramRange, tt_isa::dram::DramRange)> {
    let mut ranges: Vec<(tt_isa::dram::DramRange, tt_isa::dram::DramRange)> = Vec::new();
    let [rt, ct] = t.grid();
    for r in 0..rt {
        for c in 0..ct {
            let (src, dst) = (t.tile(r, c), o.tile(r, c));
            if let Some((a, b)) = ranges.iter_mut().rev().find(|(a, b)| {
                a.channel() == src.channel()
                    && b.channel() == dst.channel()
                    && a.offset() + a.len() == src.offset()
                    && b.offset() + b.len() == dst.offset()
            }) {
                *a = a
                    .channel()
                    .range(a.offset(), a.len() + src.len())
                    .expect("adjacent source slots");
                *b = b
                    .channel()
                    .range(b.offset(), b.len() + dst.len())
                    .expect("adjacent destination slots");
            } else {
                ranges.push((src, dst));
            }
        }
    }
    ranges
}

/// A list's entries and the pieces its vectored entries name.
pub(super) fn list_size<'a>(list: impl Iterator<Item = &'a Entry>) -> (u32, u32) {
    list.fold((0, 0), |(e, p), x| match x {
        Entry::One(_) => (e + 1, p),
        Entry::Pieces { pieces, .. } => (e + 1, p + pieces.len() as u32),
    })
}

/// The descriptor bytes a sender's list of `(entries, pieces)` takes ([`list_size`]).
pub(super) fn list_bytes((entries, pieces): (u32, u32)) -> u64 {
    u64::from(entries) * tt_isa::eth::mover::queue::ENTRY_BYTES
        + u64::from(pieces) * tt_isa::eth::mover::queue::PIECE_BYTES
}

/// The most pieces a mesh trace's sender list may hold, for gates of a capture refused by its
/// exchanges ([`probe_list_pieces`]); `u32::MAX`: only the descriptors' room.
pub(super) static PROBE_LIST_PIECES: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(u32::MAX);

/// A probe: refuse a capture's exchange once a sender's list would hold more than `max` pieces,
/// as the descriptors' room refuses it (`None`: the room alone). Process-wide; for gates of the
/// refusal's path on the simulator, whose captures are too small to meet the room.
#[doc(hidden)]
pub fn probe_list_pieces(max: Option<u32>) {
    PROBE_LIST_PIECES.store(
        max.unwrap_or(u32::MAX),
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// The least a range is cut to fill the rest of a transfer: a shorter tail
/// starts the next transfer instead (a piece costs a descriptor and a request).
const CUT_MIN: u64 = 2048;

/// What to fill each transfer of `ranges` to: at most `max`, and where they take several, an even
/// share of the whole, so that they pass one another under way (`queue::WINDOW`) instead of the last
/// one following with a few bytes. A share leaves room for a cut's piece and what a cut rounds off.
fn even_share(ranges: &[(tt_isa::dram::DramRange, tt_isa::dram::DramRange)], max: u32) -> u64 {
    let max = u64::from(max);
    let piece = tt_isa::eth::mover::queue::PIECE_BYTES;
    let bytes: u64 = ranges.iter().map(|(src, _)| src.len() + piece).sum();
    let share = |n: u64| bytes.div_ceil(n) + piece + CUT_MIN + 64;
    // Nothing left to send (a one-way hop's receiver, ranges of whole transfers) is one share.
    let n = (bytes.div_ceil(max).max(1)..).find(|&n| n == 1 || share(n) <= max);
    match n {
        Some(n) if n > 1 => share(n),
        _ => max,
    }
}

/// Ranges as pieces of vectored entries, each filled to one transfer
/// (`max` bytes, its data and its pieces), a range cut at a multiple of
/// 64 bytes where it does not fit whole; each entry signals the receiving
/// card's [`ARRIVED`] word once. Full transfers: fewer of them, each one fixed
/// cost, and pieces only where a range crosses one.
fn pack(
    ranges: Vec<(tt_isa::dram::DramRange, tt_isa::dram::DramRange)>,
    words: NocCoord<Noc0>,
    max: u64,
) -> Vec<Entry> {
    use crate::link::vectored_bytes;
    let signal = arrived_at(words);
    let piece =
        |src: tt_isa::dram::DramRange, dst: tt_isa::dram::DramRange, at: u64, len: u64| Piece {
            src: Source::Dram(src.channel().range(src.offset() + at, len).expect("inside")),
            dst: Dest::Dram(dst.channel().range(dst.offset() + at, len).expect("inside")),
            len: len as u32,
        };
    let mut entries = Vec::new();
    let mut pieces: Vec<Piece> = Vec::new();
    for (src, dst) in ranges {
        let mut at = 0u64;
        while at < src.len() {
            let rest = src.len() - at;
            // The most of the rest this entry takes: all of it, or a cut.
            let room = max
                .saturating_sub(vectored_bytes(&pieces) + tt_isa::eth::mover::queue::PIECE_BYTES);
            let mut take = if rest <= room { rest } else { room / 64 * 64 };
            loop {
                pieces.push(piece(src, dst, at, take));
                let fits = vectored_bytes(&pieces) <= max;
                pieces.pop();
                if fits || take < 64 {
                    break;
                }
                take = (take - 64) / 64 * 64;
            }
            let fits = take > 0 && {
                pieces.push(piece(src, dst, at, take));
                let ok = vectored_bytes(&pieces) <= max;
                pieces.pop();
                ok
            };
            if fits && (take == rest || take >= CUT_MIN || pieces.is_empty()) {
                pieces.push(piece(src, dst, at, take));
                at += take;
                if take == rest {
                    continue;
                }
            }
            assert!(!pieces.is_empty(), "a piece always fits an empty transfer");
            entries.push(Entry::Pieces {
                pieces: std::mem::take(&mut pieces),
                signal,
            });
        }
    }
    if !pieces.is_empty() {
        entries.push(Entry::Pieces { pieces, signal });
    }
    entries
}

#[cfg(test)]
mod packing {
    use super::{list_size, packed, Entry, Source};
    use tt_isa::dram::{Dram, DramRange};
    use tt_isa::eth::mover::{queue, MAX_LEN};
    use tt_isa::noc::{Noc0, NocCoord};

    /// Each of the eight channels' run of `per` bytes, source and destination alike.
    fn runs(per: u64) -> Vec<(DramRange, DramRange)> {
        let dram = Dram::from_usable_mask(0xFF);
        dram.channels()
            .map(|c| {
                (
                    c.range(0x1000, per).unwrap(),
                    c.range(0x80_0000, per).unwrap(),
                )
            })
            .collect()
    }

    /// A piece's channel and offset on the sending card, those on the receiving one, and its bytes.
    type Moved = (u8, u64, u8, u64, u64);

    /// Every piece, by transfer.
    fn moved(entries: &[Entry]) -> Vec<Vec<Moved>> {
        let piece = |p: &crate::link::Piece| {
            let (Source::Dram(s), crate::link::Dest::Dram(d)) = (p.src, p.dst) else {
                panic!("GDDR to GDDR")
            };
            assert_eq!(s.len(), d.len());
            let (from, to) = (s.channel().index(), d.channel().index());
            (from, s.offset(), to, d.offset(), s.len())
        };
        let pieces = |e: &Entry| match e {
            Entry::Pieces { pieces, .. } => pieces.iter().map(piece).collect(),
            Entry::One(_) => panic!("vectored entries only"),
        };
        entries.iter().map(pieces).collect()
    }

    /// Every byte of `want` goes once to its place, each transfer within `max`.
    fn check(entries: &[Entry], want: &[(DramRange, DramRange)], max: u32) {
        assert!(sizes(entries).iter().all(|&b| b <= u64::from(max)));
        let mut got: Vec<_> = moved(entries).concat();
        got.sort();
        for (s, d) in want {
            let (from, to) = (s.channel().index(), d.channel().index());
            let mut at = 0;
            while at < s.len() {
                let next = (from, s.offset() + at, to, d.offset() + at);
                let i = got.iter().position(|g| (g.0, g.1, g.2, g.3) == next);
                at += got
                    .remove(i.expect("the range's next byte in some piece"))
                    .4;
            }
            assert_eq!(at, s.len());
        }
        assert!(got.is_empty(), "{got:?} beside the ranges");
    }

    #[test]
    fn transfers_are_filled_and_ranges_cut_only_across_them() {
        let words = NocCoord::<Noc0>::new(1, 2).unwrap();
        // A decode row's half of a gate|up product: 8 runs of 16 BF16 tiles (32 KiB).
        let small = runs(16 * 2048);
        let e = packed(small.clone(), words, MAX_LEN, 0);
        check(&e, &small, MAX_LEN);
        assert_eq!(e.len(), 3, "256 KiB in three transfers");
        assert!(list_size(e.iter()).1 <= 8 + 2, "a cut a transfer at most");
        // The 1.7B's F32 logits half: 8 runs of 96 tiles (384 KiB), past one transfer each, 3 MiB
        // in transfers of 128 KiB and of a window's slot.
        let big = runs(96 * 4096);
        for (max, transfers) in [(MAX_LEN, 25), (queue::window_slot_bytes(4), 49)] {
            let e = packed(big.clone(), words, max, 0);
            check(&e, &big, max);
            let (entries, pieces) = list_size(e.iter());
            assert_eq!(entries, transfers, "3 MiB in transfers of {max} bytes");
            assert!(pieces <= 8 + entries, "{pieces} pieces");
        }
        // 64 KiB of tiles, with their pieces a little past one slot: two halves, not one and a rest.
        let tiles = runs(8192);
        let e = packed(tiles.clone(), words, queue::window_slot_bytes(4), 0);
        check(&e, &tiles, queue::window_slot_bytes(4));
        let halves = sizes(&e);
        assert_eq!(halves.len(), 2);
        assert!(halves.iter().all(|&b| b > 28 * 1024), "{halves:?}");
    }

    #[test]
    fn a_card_with_nothing_left_to_send_has_no_transfer_for_it() {
        let words = NocCoord::<Noc0>::new(1, 2).unwrap();
        let max = queue::window_slot_bytes(4);
        // A one-way hop, either way: the receiving card's side of the exchange.
        for sender in 0..2 {
            assert!(packed(Vec::new(), words, max, sender).is_empty());
        }
        // Ranges of exactly two whole transfers each (`deal`), with nothing over.
        let whole = runs(2 * (u64::from(max) - 64));
        let e = packed(whole.clone(), words, max, 0);
        check(&e, &whole, max);
        assert_eq!(e.len(), 16);
    }

    #[test]
    fn transfers_under_way_together_are_on_different_channels() {
        let words = NocCoord::<Noc0>::new(1, 2).unwrap();
        // A chunk's exchange: 960 rows by 3,328, F32, 1.6 MB a channel.
        let ranges = runs(390 * 4096);
        let cards = [0, 1].map(|s| packed(ranges.clone(), words, MAX_LEN, s));
        let first = |e: &[Entry]| -> Vec<u8> {
            let whole = moved(e).into_iter().filter(|p| p.len() == 1);
            whole.map(|p| p[0].0).collect()
        };
        for e in &cards {
            check(e, &ranges, MAX_LEN);
            assert_eq!(e.len(), 98, "a transfer more than the bytes need at most");
        }
        let [a, b] = cards.each_ref().map(|e| first(e.as_slice()));
        assert!(a.len() >= 96);
        for n in 0..96 {
            // Three in a row of one card, and the other card's at the same place.
            assert_eq!(a[n], n as u8 % 8);
            assert_eq!(b[n], (n as u8 + 4) % 8);
        }
    }

    fn sizes(entries: &[Entry]) -> Vec<u64> {
        entries
            .iter()
            .map(|e| match e {
                Entry::Pieces { pieces, .. } => crate::link::vectored_bytes(pieces),
                Entry::One(_) => panic!("vectored entries only"),
            })
            .collect()
    }
}
