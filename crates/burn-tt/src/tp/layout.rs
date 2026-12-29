//! How a weight's columns or rows are dealt over the two cards: whole units, whole tiles, each
//! segment on its own.

use super::probes::HEADS_AT_START;
use crate::error::TtError;

/// Where a card's block at column `c0` of a tensor placed by heads lies in its part (`col0` its
/// first column): `c0 - col0`, or `0` under [`probe_heads_at_part_start`].
pub(super) fn rebased(c0: usize, col0: usize) -> usize {
    match HEADS_AT_START.load(std::sync::atomic::Ordering::Relaxed) {
        true => 0,
        false => c0 - col0,
    }
}

/// 0: the environment says; 1: one chain (the default); 2: the halves.
static ROW_PARALLEL: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The one-card oracle of the Megatron layout, on any topology: with `on`, a weight
/// placed along its rows (`Llama::place_split`'s `o` and `down`, `Engine::place_split` with `dim`
/// 0) is held on one card as two `K` row blocks split where two cards would split it, and every
/// product over it is the two halves' partials, each from zero in the product's own order, added
/// in F32 (the first half first) and rounded once at the pack to the product's element
/// (`Session::matmul_dram_halves_as`): the arithmetic two cards run in the Megatron layout, bit
/// for bit. Off (the default), one card's products are one `K` chain, as always. Overrides
/// `TT_ROW_PARALLEL` (`halves`, or `chain`, the default). Process-wide; read when a weight is
/// placed (a model's load), so set it before.
pub fn set_row_parallel_halves(on: bool) {
    ROW_PARALLEL.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
}

/// Whether row-parallel weights run as two `K` halves ([`set_row_parallel_halves`], else
/// `TT_ROW_PARALLEL`). Any other value of the variable is refused by name.
pub fn row_parallel_halves() -> Result<bool, TtError> {
    match ROW_PARALLEL.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return Ok(false),
        2 => return Ok(true),
        _ => {}
    }
    match std::env::var("TT_ROW_PARALLEL").as_deref() {
        Err(_) | Ok("chain") => Ok(false),
        Ok("halves") => Ok(true),
        Ok(other) => Err(TtError::unsupported(format!(
            "TT_ROW_PARALLEL={other}: `chain` (the default: one `K` chain a product) or `halves` \
             (the Megatron layout's two `K` halves, added in F32 and rounded once)"
        ))),
    }
}

/// Where a row-parallel weight of `K` rows (`segments`, one `(K, unit)`: `o`'s by a key/value
/// head's query heads, `down`'s by tile columns) splits: card 0's rows `0..h`, card 1's `h..K`,
/// `h` = [`deal_units`]'s first half, a whole number of units (so of tiles). `None` where one card
/// would hold nothing (one unit: the weight stays whole, its products one chain). Refused by name:
/// more than one segment, a unit not whole tiles ([`check_units`]).
pub fn row_split(segments: &[(usize, usize)]) -> Result<Option<usize>, TtError> {
    check_units(segments)?;
    if segments.len() != 1 {
        return Err(TtError::unsupported(format!(
            "tensor parallelism: a weight split along its rows (`K`) in {} segments \
             {segments:?} (one: a row-parallel projection's `K` is one matrix's)",
            segments.len()
        )));
    }
    let (first, second) = (deal_units(segments, 0), deal_units(segments, 1));
    match (first.first(), second.first()) {
        (Some(&(0, h)), Some(_)) if h % 32 == 0 => Ok(Some(h)),
        (Some(&(0, h)), Some(_)) => Err(TtError::unsupported(format!(
            "tensor parallelism: a `K` split at row {h}, not on a tile boundary"
        ))),
        _ => Ok(None),
    }
}

/// Card `c`'s columns of a split of `widths` (segments side by side): `(first column, width)` a
/// segment. Card 0 takes each segment's first half, rounded up to a tile column; card 1 the rest.
pub fn deal(widths: &[usize], c: usize) -> Vec<(usize, usize)> {
    let units: Vec<(usize, usize)> = widths.iter().map(|&w| (w, 32)).collect();
    deal_units(&units, c)
}

/// [`deal`] of `(width, unit)` segments: card 0 takes each segment's first half rounded up to a
/// whole `unit` (a tile column, 32; a head's width, so a head stays on one card), card 1 the rest.
/// Units are checked by [`check_units`].
pub fn deal_units(segments: &[(usize, usize)], c: usize) -> Vec<(usize, usize)> {
    let mut at = 0;
    let mut out = Vec::new();
    for &(w, unit) in segments {
        let h = (w / 2).div_ceil(unit) * unit;
        let h = h.min(w);
        let (first, width) = if c == 0 { (at, h) } else { (at + h, w - h) };
        if width > 0 {
            out.push((first, width));
        }
        at += w;
    }
    out
}

/// Segments a split deals: each a whole number of its unit, the unit whole tile columns (a
/// multiple of 32: a tile column, or a head of a multiple of 32 columns). Anything else is refused
/// by name: a head narrower than a tile, or not a whole number of tiles, would put two cards'
/// columns in one tile.
pub fn check_units(segments: &[(usize, usize)]) -> Result<(), TtError> {
    for &(w, unit) in segments {
        if unit == 0 || unit % 32 != 0 {
            return Err(TtError::unsupported(format!(
                "tensor parallelism: columns dealt in units of {unit} (a unit is whole tile \
                 columns, a multiple of 32: a head of {unit} columns cannot be split by heads)"
            )));
        }
        if w == 0 || (unit != 32 && w % unit != 0) {
            return Err(TtError::unsupported(format!(
                "tensor parallelism: a segment of {w} columns is not a whole number of its units \
                 of {unit}"
            )));
        }
    }
    Ok(())
}

/// Whether the column (or row) ranges `ranges` cover `lo..lo + w`.
pub(super) fn covers(ranges: &[(usize, usize)], lo: usize, w: usize) -> bool {
    let mut r = ranges.to_vec();
    r.sort_unstable();
    let (mut at, end) = (lo, lo + w);
    for (s, n) in r {
        if s <= at && s + n > at {
            at = s + n;
        }
    }
    at >= end
}

/// Ranges sorted and adjacent or overlapping ones made one.
pub(super) fn merged(mut v: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    v.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (s, n) in v {
        match out.last_mut() {
            Some((ls, ln)) if *ls + *ln >= s => *ln = (*ln).max(s + n - *ls),
            _ => out.push((s, n)),
        }
    }
    out
}

/// Whether any range of `a` meets one of `b`.
pub(super) fn meet(a: &[(usize, usize)], b: &[(usize, usize)]) -> bool {
    a.iter()
        .any(|&(s, n)| b.iter().any(|&(t, m)| s < t + m && t < s + n))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_are_dealt_whole_tile_columns_first() {
        // `q | k | v` of 2048 each: card 0 the first half of each.
        assert_eq!(
            deal(&[2048, 2048, 2048], 0),
            [(0, 1024), (2048, 1024), (4096, 1024)]
        );
        assert_eq!(
            deal(&[2048, 2048, 2048], 1),
            [(1024, 1024), (3072, 1024), (5120, 1024)]
        );
        // A ragged segment: card 0 rounds up to a tile column.
        assert_eq!(deal(&[100], 0), [(0, 64)]);
        assert_eq!(deal(&[100], 1), [(64, 36)]);
        // Too narrow to share: card 0 alone.
        assert_eq!(deal(&[20], 0), [(0, 20)]);
        assert!(deal(&[20], 1).is_empty());
    }

    #[test]
    fn segments_are_dealt_whole_units_first() {
        // `q | k | v` by heads: 3 key/value heads of 64, 2 query heads each.
        let by_heads = [(384, 128), (192, 64), (192, 64)];
        check_units(&by_heads).unwrap();
        assert_eq!(deal_units(&by_heads, 0), [(0, 256), (384, 128), (576, 128)]);
        assert_eq!(deal_units(&by_heads, 1), [(256, 128), (512, 64), (704, 64)]);
        // Units of 32 are `deal`'s.
        assert_eq!(deal_units(&[(100, 32)], 0), deal(&[100], 0));
        // A head narrower than a tile, or a segment not a whole number of heads: refused.
        assert!(check_units(&[(96, 48)]).is_err());
        assert!(check_units(&[(96, 64)]).is_err());
        assert!(check_units(&[(0, 32)]).is_err());
        // Ranges.
        assert!(covers(&[(0, 64), (64, 32)], 32, 64));
        assert!(!covers(&[(0, 64), (96, 32)], 32, 96));
        assert_eq!(
            merged(vec![(64, 32), (0, 64), (128, 32)]),
            [(0, 96), (128, 32)]
        );
        assert!(meet(&[(0, 64)], &[(32, 64)]));
        assert!(!meet(&[(0, 64)], &[(64, 64)]));
    }
}
