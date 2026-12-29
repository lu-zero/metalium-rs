use super::boundary::{
    deal, half_words, linked, ready_word, squares_word, Stream, HALVES, ROWS_A_UNIT,
};
use super::*;

#[test]
fn parts_cover_a_row_and_share_a_chunk_evenly() {
    for (rows, cols) in [(960, 6656), (128, 6656), (4, 6656), (1, 2048), (33, 64)] {
        let (runs, parts) = runs(rows, cols);
        assert_eq!(runs.len(), rows.div_ceil(32) * parts);
        let mut next = 0;
        for [row, first, tiles] in runs {
            assert_eq!(row * cols / 32 + first, next);
            assert!((1..=norm::PART_TILES).contains(&tiles));
            next += tiles;
        }
        assert_eq!(next, rows.div_ceil(32) * cols / 32);
    }
    // Thirty tile rows of fifteen parts: eight groups of four rows at most, a whole card.
    assert_eq!(part_tiles(960, 6656), 14);
}

#[test]
fn a_deal_gives_every_row_to_one_group_and_no_unit_too_many() {
    for units in [2, 8, 40, 110, 120] {
        for parts in 1..=20 {
            for rows in 1..=64 {
                let Some(groups) = deal(rows, parts, units) else {
                    let groups = (units / parts).min(rows);
                    let most = rows.checked_div(groups).map(|_| rows.div_ceil(groups));
                    assert!(parts < 2 || most.is_none_or(|m| m > ROWS_A_UNIT.min(parts)));
                    continue;
                };
                assert!(groups.len() * parts <= units);
                assert!(groups.iter().all(|g| (1..=ROWS_A_UNIT).contains(&g.len())));
                let dealt: Vec<usize> = groups.into_iter().flatten().collect();
                assert_eq!(dealt, (0..rows).collect::<Vec<_>>());
            }
        }
    }
    // A chunk's rows on a whole card: three or four a unit.
    let chunk = deal(30, 15, 120).unwrap();
    assert_eq!(chunk.iter().map(|g| g.len()).max(), Some(4));
    assert_eq!(chunk.len(), 8);
}

/// A step's rows leave the L1 their next product reads its weights ahead into alone: two halves
/// of `[1, 64, 4]` BFP8 tiles against `DATA`'s end (`tile_op::lower`).
#[test]
fn a_step_s_stream_stays_below_the_next_product_s_weights() {
    let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
    let cols = 6656;
    let mut of = |rows, elem| DramTensor::alloc_elem(&mut alloc, rows, cols, elem).unwrap();
    let (a, b) = (of(4, Elem::BF16), of(4, Elem::BF16));
    let (x, g, h) = (of(4, Elem::F32), of(32, Elem::F32), of(32, Elem::F32));
    let stream = Stream {
        parts: [&a, &b],
        scale: (&g, 1e-6),
        x: &x,
        then: Some((&h, 1e-6, Elem::BF16)),
        stack: None,
    };
    let tiles: Vec<(u8, u8)> = (0..120).map(|u| (1 + u % 12, 2 + u / 12)).collect();
    let _ = crate::l1::take_planned();
    assert!(linked(&mut alloc, &stream, &tiles).unwrap().is_some());
    let top = crate::l1::take_planned().top;
    let weights = 2 * 64 * 4 * tt_isa::format::TileFormat::BFP8.slot_bytes();
    assert!(top > 0 && top + weights <= tt_isa::l1::DATA.end, "{top:#x}");
}

#[test]
fn a_linked_op_s_credit_words_are_distinct() {
    let distinct = |mut words: Vec<u32>| {
        let n = words.len();
        words.sort_unstable();
        words.dedup();
        assert_eq!(words.len(), n, "{words:?}");
    };
    let sums = [0, 1].map(squares_word);
    distinct((0..ROWS_A_UNIT).map(ready_word).chain(sums).collect());
    distinct((0..HALVES).flat_map(half_words).chain(sums).collect());
}
