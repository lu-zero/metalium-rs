//! A repack's folded copies, and the tiles it reads whole.

use tt_isa::dm::TILE_DATA;

use super::whole_source_tile;

/// A tile of a map is one source tile only where every datum of it is, each at its own place.
#[test]
fn a_whole_source_tile_is_every_datum_at_its_own_place() {
    // Two inputs of `[70, 64]` side by side.
    let dims = [70, 128];
    let joined = |at: usize| Some((at / 64 % 2, [at / 128, at % 64]));
    assert_eq!(whole_source_tile(joined, dims, [1, 3]), Some((1, [1, 1])));
    assert_eq!(whole_source_tile(joined, dims, [0, 0]), Some((0, [0, 0])));
    assert_eq!(whole_source_tile(joined, dims, [2, 0]), None, "ragged");
    // Controls: one datum of another row, another input or none; a source off the grid.
    let last = 63 * 128 + 127;
    for other in [Some((1, [62, 63])), Some((0, [63, 63])), None] {
        let forged = |at| if at == last { other } else { joined(at) };
        assert_eq!(whole_source_tile(forged, dims, [1, 3]), None, "{other:?}");
        assert_eq!(whole_source_tile(forged, dims, [1, 2]), Some((1, [1, 0])));
    }
    let off = |at: usize| Some((0, [at / 128 + 1, at % 128]));
    assert_eq!(whole_source_tile(off, dims, [0, 0]), None);
}

/// A repack's folded copies move the words its runs name, in their order; each folded copy
/// is an entry B decodes; and the shapes a repack meets fold: a column of a tile picked
/// (single words a face row apart), a transpose. A fold that drops, adds or reorders a word
/// fails the first check: a strided copy extended at any step fails it (2026-12-18).
#[test]
fn folded_repack_copies_move_the_same_words_in_order() {
    use tt_isa::dm::{face_index, Entry, TILE_SLOT};
    let runs_of = |pairs: &[(usize, usize)]| {
        let mut runs = Vec::<(usize, usize, usize)>::new();
        for &(s, d) in pairs {
            match runs.last_mut() {
                Some((rs, rd, n)) if (*rs + *n, *rd + *n) == (s, d) => *n += 1,
                _ => runs.push((s, d, 1)),
            }
        }
        runs
    };
    let words = |runs: &[(usize, usize, usize)]| -> Vec<(u32, u32)> {
        runs.iter()
            .flat_map(|&(s, d, n)| (0..n).map(move |k| ((s + k) as u32, (d + k) as u32)))
            .collect()
    };
    let sorted = |mut p: Vec<(usize, usize)>| {
        p.sort_unstable();
        p
    };
    // (name, pairs, copies expected)
    type Case = (&'static str, Vec<(usize, usize)>, usize);
    let cases: Vec<Case> = vec![
        (
            "column 5 of a tile to column 0",
            sorted(
                (0..32)
                    .map(|r| (face_index(r, 5), face_index(r, 0)))
                    .collect(),
            ),
            1,
        ),
        (
            "rows 0..16, columns 0..8 to rows 16..32",
            sorted(
                (0..16)
                    .flat_map(|r| (0..8).map(move |c| (face_index(r, c), face_index(r + 16, c))))
                    .collect(),
            ),
            1,
        ),
        (
            "a whole row's 32 columns, row 3 to row 0",
            sorted(
                (0..32)
                    .map(|c| (face_index(3, c), face_index(0, c)))
                    .collect(),
            ),
            1,
        ),
        (
            "a transpose",
            sorted(
                (0..32)
                    .flat_map(|r| (0..32).map(move |c| (face_index(r, c), face_index(c, r))))
                    .collect(),
            ),
            4,
        ),
        ("a lone word", vec![(7, 9)], 1),
        (
            "two strided copies alike but for the destination's stride",
            (0..4)
                .map(|k| (16 * k, 16 * k))
                .chain((0..4).map(|k| (100 + 16 * k, 200 + 32 * k)))
                .collect(),
            2,
        ),
    ];
    let slot = crate::l1::arena().base as u32;
    let out = slot + TILE_SLOT as u32;
    for (name, pairs, expect) in cases {
        let runs = runs_of(&pairs);
        for width in [4, 2] {
            let copies = super::fold_copies(&runs, width);
            let moved: Vec<_> = copies
                .iter()
                .flat_map(|c| c.words().collect::<Vec<_>>())
                .collect();
            assert_eq!(
                moved,
                words(&runs),
                "{name}, {width}-byte datums: the datums and their order"
            );
            assert_eq!(
                copies.len(),
                expect,
                "{name}, {width}-byte datums: {copies:?}"
            );
            for c in &copies {
                let e = c.entry(slot + TILE_DATA as u32, out + TILE_DATA as u32);
                assert!(Entry::decode(0xff, e).is_ok(), "{name}: {e:x?} decodes");
                assert!(
                    c.src_span()[1] <= TILE_SLOT - TILE_DATA,
                    "{name}: inside the slot"
                );
            }
        }
    }
}
