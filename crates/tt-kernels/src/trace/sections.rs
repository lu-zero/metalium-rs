//! Where a unit's stored sections lie: a long one that equals another of its trace's, or one a live
//! trace of the unit has stored, is not written again.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hasher};

use tt_isa::dm;

/// What a section is known by among those stored on its unit: two hashes of its entries, each begun
/// with a word of its own, and their count. Equal keys are taken for equal bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct SectionKey {
    pub(crate) hashes: [u64; 2],
    pub(crate) entries: u32,
}

impl SectionKey {
    fn of(section: &[[u32; 8]]) -> Self {
        let words = section.as_flattened();
        // SAFETY: the pointer and length are of a live `[u32]`, which has no padding or uninitialized
        // bytes, and `u8` has alignment 1. The keys are only compared on this host, so its byte order
        // is of no matter.
        let bytes = unsafe {
            std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(words))
        };
        let hash = |first: u64| {
            let mut h = DefaultHasher::new();
            h.write_u64(first);
            h.write(bytes);
            h.finish()
        };
        Self {
            hashes: [hash(1), hash(2)],
            entries: section.len() as u32,
        }
    }
}

/// A long section in GDDR that a trace's replays read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct KeptSection {
    pub(crate) key: SectionKey,
    pub(crate) channel: u32,
    pub(crate) at: u64,
}

/// Where a stored section lies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SectionAt {
    /// At this offset of its unit's region, written there.
    New(u64),
    /// At this offset, where an equal section of the same trace is written.
    Again(u64),
    /// In another live trace's region.
    Held { channel: u32, at: u64 },
}

impl SectionAt {
    /// Its channel and address, `place` giving those of an offset of its unit's region.
    pub(crate) fn placed(self, place: impl Fn(u64) -> (u32, u64)) -> (u32, u64) {
        match self {
            Self::New(at) | Self::Again(at) => place(at),
            Self::Held { channel, at } => (channel, at),
        }
    }
}

/// A unit's region laid out ([`lay_sections`]).
pub(crate) struct LaidSections {
    /// Where each section lies.
    pub(crate) at: Vec<SectionAt>,
    /// Each distinct long section, never [`SectionAt::Again`].
    distinct: Vec<(SectionKey, SectionAt)>,
    /// The region's bytes.
    pub(crate) end: u64,
}

impl LaidSections {
    /// The region offsets the new sections are written at, ascending.
    pub(crate) fn new_at(&self) -> impl Iterator<Item = u64> + '_ {
        self.at.iter().filter_map(|&at| match at {
            SectionAt::New(at) => Some(at),
            _ => None,
        })
    }

    /// The distinct long sections where they lie, `place` as [`SectionAt::placed`] takes it.
    pub(crate) fn kept(&self, place: impl Fn(u64) -> (u32, u64)) -> Vec<KeptSection> {
        let kept = self.distinct.iter().map(|&(key, at)| {
            let (channel, at) = at.placed(&place);
            KeptSection { key, channel, at }
        });
        kept.collect()
    }
}

/// Whether a section is worth reading from where an equal one lies: those longer than half a fetch
/// ([`dm::TRACE_CHUNK_ENTRIES`]). The short ones are many and hold little, and a unit's movers fetch
/// them sooner one behind another in its own region: shared too, they made a round of eight tokens 0.9%
/// slower for a fifth of the GDDR (`docs/learnings/performance-log.md`, "Equal lists are stored once").
fn is_shared(section: &[[u32; 8]]) -> bool {
    section.len() > dm::TRACE_CHUNK_ENTRIES as usize / 2
}

/// A unit's region laid out: its stream of `top` entries, then `sections`, each from a 64-byte boundary
/// (what a mover's chunk read needs, `tt_isa::dram::ALIGN`), but for the long ones ([`is_shared`]) that
/// are among `held` (those live traces of the unit read) or equal to one before them.
pub(crate) fn lay_sections<'a>(
    top: usize,
    sections: &[Vec<[u32; 8]>],
    held: impl Iterator<Item = &'a KeptSection>,
) -> LaidSections {
    let mut known: HashMap<SectionKey, SectionAt> = held
        .map(|&KeptSection { key, channel, at }| (key, SectionAt::Held { channel, at }))
        .collect();
    let mut seen = std::collections::HashSet::new();
    let align = |bytes: u64| bytes.next_multiple_of(tt_isa::dram::ALIGN);
    let mut end = align(top as u64 * dm::ENTRY_BYTES);
    let mut distinct = Vec::new();
    let mut at = Vec::with_capacity(sections.len());
    for section in sections {
        let key = is_shared(section).then(|| SectionKey::of(section));
        let found = key.and_then(|key| known.get(&key).copied());
        let lies = found.unwrap_or_else(|| {
            let new = SectionAt::New(end);
            end = align(end + section.len() as u64 * dm::ENTRY_BYTES);
            new
        });
        if let Some(key) = key.filter(|&key| seen.insert(key)) {
            distinct.push((key, lies));
            if let SectionAt::New(at) = lies {
                known.insert(key, SectionAt::Again(at));
            }
        }
        at.push(lies);
    }
    LaidSections { at, distinct, end }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trace::{encode::put_entries, encode_region, UnitCapture};
    use tt_isa::dm::op;

    /// Every `PAIR_CALL` of a region laid out beside held sections names bytes that are its section's,
    /// whether they lie in this region, once for equal ones, or in another trace's; and sections that
    /// differ in one word anywhere, or only in length, are never one.
    #[test]
    fn equal_sections_are_stored_once_and_every_call_finds_its_own() {
        let section = |n: usize, seed: u32| -> Vec<[u32; 8]> {
            (0..n as u32).map(|j| [seed, j, 0, 0, 0, 0, 0, 0]).collect()
        };
        let first = [section(40, 1), section(64, 2), section(40, 3)];
        // Two of the first trace's, one twice of its own, one longer, one a word away, and a short one twice.
        let mut off_by_a_word = section(64, 2);
        off_by_a_word[63][7] = 1;
        let second = vec![
            section(40, 1),
            section(70, 7),
            section(64, 2),
            section(70, 7),
            section(41, 1),
            off_by_a_word,
            // Short: written each time.
            section(32, 9),
            section(32, 9),
        ];
        let region = |sections: &[Vec<[u32; 8]>], held: &[KeptSection], channel: u32, base: u64| {
            let calls = sections.len() / 2;
            let uc = UnitCapture {
                stream: vec![[op::PAIR_CALL, 0, 0, 0, 0, 0, 0, 0]; calls],
                pair_calls: (0..calls).collect(),
                pending_sections: sections.to_vec(),
                ..Default::default()
            };
            let laid = lay_sections(calls, sections, held.iter());
            let mut out = vec![0xa5u8; laid.end as usize];
            encode_region(&uc, &|off| (channel, base + off), &laid.at, &mut out);
            (laid, out)
        };
        let (laid, a) = region(&[&first[..], &[section(40, 1)]].concat(), &[], 3, 4096);
        let new: Vec<_> = laid.new_at().collect();
        assert_eq!(new.len(), 3, "an equal section is written once");
        assert_eq!(laid.at[3], SectionAt::Again(new[0]));
        let held = laid.kept(|off| (3, 4096 + off));
        assert_eq!(held.len(), 3);
        let (laid, b) = region(&second, &held, 5, 1 << 20);
        // The longer one, the one a word away, the first of the twice and both short ones.
        assert_eq!(laid.new_at().count(), 5, "{:?}", laid.at);
        // Those the first trace stored are kept too: a third may find them once the first has gone.
        let kept = laid.kept(|off| (5, (1 << 20) + off));
        assert_eq!(kept.iter().filter(|s| held.contains(s)).count(), 2);
        assert_eq!(kept.len(), 5);
        for (k, section) in second.iter().enumerate() {
            let entry = &b[32 * (k / 2)..];
            let word = |w: usize| u32::from_le_bytes(entry[4 * w..4 * w + 4].try_into().unwrap());
            let (channel, addr) = (word(1 + 3 * (k % 2)), word(2 + 3 * (k % 2)) as usize);
            let (from, base) = if channel == 3 {
                (&a, 4096)
            } else {
                (&b, 1 << 20)
            };
            assert_eq!(channel == 3, k == 0 || k == 2, "section {k}");
            let mut want = vec![0u8; 32 * section.len()];
            put_entries(&mut want, section);
            assert!(from[addr - base..][..want.len()] == want[..], "section {k}");
        }
    }
}
