//! A short list that holds each row's largest elements, and says whether it does: the first stage of
//! a sampler's top-k over a vocabulary, whose draw the host makes.
//!
//! A row's tiles are dealt to runs, every run-th tile to one ([`tile_of`]), and a job takes a run of a
//! whole tile row, its 32 rows at once. Every lane keeps the [`KEEP`] best pairs `(key, place)` it
//! meets, best first, the key [`super::topk`]'s (every NaN the one above `+inf`, `-0` as `+0`), and
//! the largest key it left out. Of equal keys the first column is first where they are a list's
//! largest; further down, or past its end, any may be ([`accumulate`] compares keys alone). The lists
//! are the result, with no merge: a row's part of a run is [`WIDTH`] words, its 32 keys, then for each
//! lane its keys' places in the run and the key left out ([`column`], [`largest`]).
//!
//! **Whether it is enough.** Where every key left out is below the `k`-th largest candidate, the
//! candidates at or above that one are the row's, ties too ([`largest`]). Neighbouring tokens are often
//! likely together, so a run takes tiles apart, and a lane has room for its whole share of a tile:
//! over 200 rows of a 202,048-token vocabulary, 99 runs a half held the 100 largest of every one, and
//! runs of neighbouring tiles of 79.
//!
//! The state is the output: `Dst` holds the lists where the packer reads them.

use tt_isa::isa::Instruction;

use super::kernel::{A_ROW, C_ROW, OUT_ROW, SPILL_ROW};
use super::topk::{canonical, column_base, groups, NONE};
use super::{Cond, Format, LReg, LoopPolicy, Program};

/// The entries of a lane's list: the row groups of a tile's four rows are as many vectors.
pub const KEEP: usize = 4;
/// Lanes a row has.
pub const LANES: usize = 8;
/// Words a run makes of a row: its keys, then the lanes' places and keys left out.
pub const WIDTH: usize = 2 * LANES * KEEP;

/// The keys' tile and the other, side by side, for the packer.
pub const OUT_ROWS: [u32; 2] = [OUT_ROW, C_ROW];
/// Each entry's place, until [`finish`] puts a lane's into one word.
const PLACES: u32 = SPILL_ROW;
/// The tile's first place, and its first column less each lane's own: in row group 0 of the second
/// tile, whose last two vectors a row group leaves empty.
const BASE: u32 = C_ROW + groups(0)[2];
const COLUMN: u32 = C_ROW + groups(0)[3];

/// Where entry `s` of lane `l` is in a run's 32 keys; its places and the key left out are in the words of
/// entries 0 and 1 of the 32 after them.
pub const fn place(l: usize, s: usize) -> usize {
    2 * l + s % 2 + 16 * (s / 2)
}

/// The row's column that lane `l` of run `j` of `runs` met at `place`: a tile of the run's, then one of
/// the lane's four columns in it.
fn column(place: u32, l: usize, j: usize, runs: usize) -> usize {
    let (tile, of) = (place as usize / 4, place as usize % 4);
    32 * tile_of(j, tile, runs) + 2 * l + [0, 1, 16, 17][of]
}

/// Lane `l`'s places in a run's second 32 words.
fn places(rest: &[f32], l: usize) -> [u32; KEEP] {
    rest[place(l, 0)].to_bits().to_le_bytes().map(u32::from)
}

/// The runs a row of `tiles` tiles is dealt to, of at most `most` tiles each: at least 64 of them
/// where it has as many, and an odd number, so that a run's tiles lie on every GDDR channel.
pub fn runs(tiles: usize, most: usize) -> usize {
    (tiles.div_ceil(most).max(64) | 1).min(tiles)
}

/// Tile `n` of run `j` of `runs`.
pub const fn tile_of(j: usize, n: usize, runs: usize) -> usize {
    j + n * runs
}

/// Before the first tile: every entry empty, and the run's first tile `first`.
pub fn prologue(first: usize) -> Vec<Instruction> {
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    p.loadi_bits(LReg::L0, NONE);
    p.loadi_bits(LReg::L1, 0);
    for g in 0..8 {
        for (i, o) in groups(g).into_iter().enumerate() {
            p.store(LReg::L0, Format::Int32, OUT_ROW + o);
            p.store(LReg::L1, Format::Int32, PLACES + o);
            let empty = if i == 1 { LReg::L0 } else { LReg::L1 };
            p.store(empty, Format::Int32, C_ROW + o);
        }
    }
    p.loadi_bits(LReg::L2, 14);
    p.and(LReg::LANE_X2, LReg::L2, LReg::L2);
    p.loadi_bits(LReg::L1, 32 * first as u32);
    p.iadd(LReg::L1, LReg::L2);
    p.store(LReg::L2, Format::Int32, COLUMN);
    p.finish()
}

/// Each tile: its rows inserted into their lanes' lists; of a row whose last column is `last`, where
/// the row does not end with a tile. The same for every tile of every run of `runs`.
pub fn accumulate(last: Option<usize>, runs: usize) -> Vec<Instruction> {
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    p.load(LReg::L7, Format::Int32, BASE);
    for g in 0..8 {
        let list = groups(g);
        for (i, o) in list.into_iter().enumerate() {
            p.load(LReg::L0, Format::Int32, A_ROW + o);
            canonical(&mut p);
            if let Some(last) = last {
                p.load(LReg::L6, Format::Int32, COLUMN);
                p.iadd_imm(LReg::L6, column_base(o), LReg::L6);
                p.loadi_bits(LReg::L5, last as u32);
                p.if_(Cond::Less(LReg::L5, LReg::L6), |p| {
                    p.loadi_bits(LReg::L0, NONE)
                });
            }
            p.iadd_imm(LReg::L7, i as i32, LReg::L6);
            // Down the list the pair `(L0, L6)` trades with a smaller one. Columns come in order, so of
            // equal largest keys the first stays first.
            for s in list {
                p.load(LReg::L2, Format::Int32, OUT_ROW + s);
                p.load(LReg::L3, Format::Int32, PLACES + s);
                p.if_(Cond::Less(LReg::L2, LReg::L0), |p| {
                    p.mov(LReg::L2, LReg::L4);
                    p.mov(LReg::L3, LReg::L5);
                    p.mov(LReg::L0, LReg::L2);
                    p.mov(LReg::L6, LReg::L3);
                    p.mov(LReg::L4, LReg::L0);
                    p.mov(LReg::L5, LReg::L6);
                });
                p.store(LReg::L2, Format::Int32, OUT_ROW + s);
                p.store(LReg::L3, Format::Int32, PLACES + s);
            }
            // What came out at its end was left out.
            p.load(LReg::L2, Format::Int32, C_ROW + list[1]);
            p.if_(Cond::Less(LReg::L2, LReg::L0), |p| {
                p.store(LReg::L0, Format::Int32, C_ROW + list[1])
            });
        }
    }
    p.iadd_imm(LReg::L7, 4, LReg::L7);
    p.store(LReg::L7, Format::Int32, BASE);
    if last.is_some() {
        p.load(LReg::L6, Format::Int32, COLUMN);
        p.loadi_bits(LReg::L5, 32 * runs as u32);
        p.iadd(LReg::L5, LReg::L6);
        p.store(LReg::L6, Format::Int32, COLUMN);
    }
    p.finish()
}

/// After the last tile: each lane's places in a word, the first entry's in its low byte.
pub fn finish() -> Vec<Instruction> {
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    for list in (0..8).map(groups) {
        p.load(LReg::L0, Format::Int32, PLACES + list[KEEP - 1]);
        for s in (0..KEEP - 1).rev() {
            p.shl(LReg::L0, 8, LReg::L0);
            p.load(LReg::L1, Format::Int32, PLACES + list[s]);
            p.or(LReg::L1, LReg::L0, LReg::L0);
        }
        p.store(LReg::L0, Format::Int32, C_ROW + list[0]);
    }
    p.loadi_bits(LReg::L0, 0);
    p.store(LReg::L0, Format::Int32, BASE);
    p.store(LReg::L0, Format::Int32, COLUMN);
    p.finish()
}

/// The host's lists for `row`: what the card's op makes of it, `runs` of [`WIDTH`] words.
pub fn host(row: &[f32], runs: usize) -> Vec<f32> {
    let none = f32::from_bits(NONE);
    let canonical = |x: f32| match x {
        x if x.is_nan() => f32::from_bits(0x7fc0_0000),
        0.0 => 0.0,
        x => x,
    };
    let mut out = Vec::with_capacity(runs * WIDTH);
    for j in 0..runs {
        let mut run = [0.0; WIDTH];
        for l in 0..LANES {
            let (mut keys, mut at, mut left) = ([none; KEEP], [0; KEEP], none);
            for n in 0u32.. {
                let c = column(n, l, j, runs);
                if c >= row.len().next_multiple_of(32) {
                    break;
                }
                let Some(&x) = row.get(c) else { continue };
                let mut carried = (canonical(x), n as u8);
                for (key, at) in keys.iter_mut().zip(&mut at) {
                    if carried.0.total_cmp(key).is_gt() {
                        std::mem::swap(&mut carried.0, key);
                        std::mem::swap(&mut carried.1, at);
                    }
                }
                if carried.0.total_cmp(&left).is_gt() {
                    left = carried.0;
                }
            }
            (0..KEEP).for_each(|s| run[place(l, s)] = keys[s]);
            run[WIDTH / 2 + place(l, 0)] = f32::from_bits(u32::from_le_bytes(at));
            run[WIDTH / 2 + place(l, 1)] = left;
        }
        out.extend(run);
    }
    out
}

/// What the lists of one row hold of its largest elements. `parts` is the row's lists, from each card
/// with the row's first token there: the `(token, value)` pairs of the elements at or above the `k`-th
/// largest, by token, the `k` largest and those equal to the last of them. `None` where the lists may
/// have left one out, or hold a NaN.
pub fn largest(parts: &[(usize, &[f32])], k: usize) -> Option<Vec<(usize, f32)>> {
    let runs = || parts.iter().flat_map(|(_, part)| part.chunks_exact(WIDTH));
    let mut keys: Vec<f32> = Vec::with_capacity(runs().count() * WIDTH / 2);
    for run in runs() {
        // The empty entries are left.
        let of = run[..WIDTH / 2].iter().copied();
        keys.extend(of.filter(|x| x.to_bits() != NONE));
    }
    if k == 0 || keys.len() < k || keys.iter().any(|x| x.is_nan()) {
        return None;
    }
    let edge = *keys.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a)).1;
    // Of a lane that left nothing out the word is a NaN.
    let left = |run: &[f32]| (0..LANES).any(|l| run[WIDTH / 2 + place(l, 1)] >= edge);
    if runs().any(left) {
        return None;
    }
    let mut kept = Vec::with_capacity(2 * k);
    for &(from, part) in parts {
        let count = part.len() / WIDTH;
        for (j, run) in part.chunks_exact(WIDTH).enumerate() {
            let (keys, rest) = run.split_at(WIDTH / 2);
            for l in 0..LANES {
                let at = places(rest, l);
                let held = (0..KEEP).map(|s| (keys[place(l, s)], at[s]));
                let held = held.take_while(|&(x, _)| x >= edge);
                kept.extend(held.map(|(x, at)| (from + column(at, l, j, count), x)));
            }
        }
    }
    kept.sort_unstable_by_key(|&(token, _)| token);
    Some(kept)
}

/// The first largest element the lists of one row hold ([`largest`]'s `parts`): [`super::select`]'s, any
/// NaN above every number, the first of equals. Always the row's.
pub fn first_largest(parts: &[(usize, &[f32])]) -> usize {
    let mut best = (f32::from_bits(NONE), usize::MAX);
    for &(from, part) in parts {
        let count = part.len() / WIDTH;
        for (j, run) in part.chunks_exact(WIDTH).enumerate() {
            for l in 0..LANES {
                let at = places(&run[WIDTH / 2..], l)[0];
                let (x, token) = (run[place(l, 0)], from + column(at, l, j, count));
                let order = x.total_cmp(&best.0);
                if order.is_gt() || (order.is_eq() && token < best.1) {
                    best = (x, token);
                }
            }
        }
    }
    best.1
}

#[cfg(test)]
mod tests {
    use super::super::interp::Vector;
    use super::super::topk;
    use super::*;
    use tt_isa::dm::face_index;

    fn row(seed: u64, n: usize) -> Vec<f32> {
        let mut s = seed | 1;
        let next = |_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 40.0 - 20.0
        };
        (0..n).map(next).collect()
    }

    /// Rows of ties, NaNs of both signs, zeros of both signs, infinities and subnormals.
    fn hard(n: usize) -> Vec<Vec<f32>> {
        let mut nan = row(3, n);
        nan[n / 2] = -f32::NAN;
        nan[n - 1] = f32::INFINITY;
        let mut small = vec![-1.0; n];
        for (i, x) in [-0.0, 0.0, f32::from_bits(1), -f32::from_bits(1)]
            .iter()
            .enumerate()
        {
            small[i * (n / 5)] = *x;
        }
        let ties = (0..n).map(|i| (i % 3) as f32).collect();
        let falling = (0..n).map(|i| -(i as f32)).collect();
        vec![
            nan,
            small,
            ties,
            falling,
            vec![7.5; n],
            vec![f32::NEG_INFINITY; n],
        ]
    }

    /// Run `j`'s two tiles for `rows` on the interpreter.
    fn job(rows: &[Vec<f32>], j: usize, runs: usize) -> [Vec<u32>; 2] {
        let n = rows[0].len();
        let mut v = Vector::new();
        v.run(&prologue(j)).unwrap();
        let body = accumulate((n % 32 != 0).then_some(n - 1), runs);
        for t in (0..)
            .map(|n| tile_of(j, n, runs))
            .take_while(|t| *t < n.div_ceil(32))
        {
            let mut tile = vec![0x7fc0_dead; 1024];
            for (r, row) in rows.iter().enumerate() {
                for (c, x) in row[32 * t..].iter().take(32).enumerate() {
                    tile[face_index(r, c)] = x.to_bits();
                }
            }
            v.put_tile(A_ROW as usize, &tile);
            v.run(&body).unwrap();
        }
        v.run(&finish()).unwrap();
        OUT_ROWS.map(|r| v.tile(r as usize))
    }

    #[test]
    fn a_job_keeps_each_lanes_best_as_the_host_does() {
        for (n, runs) in [(32, 1), (320, 3), (1000, 5), (2080, 65)] {
            let mut rows: Vec<Vec<f32>> = (0..26).map(|r| row(r + n as u64, n)).collect();
            rows.extend(hard(n));
            assert_eq!(rows.len(), 32);
            let want: Vec<Vec<f32>> = rows.iter().map(|r| host(r, runs)).collect();
            for j in 0..runs.min(6) {
                let tiles = job(&rows, j, runs);
                for (r, want) in want.iter().enumerate() {
                    let bits = |half: usize| (0..32).map(move |c| (half, c));
                    for (half, c) in bits(0).chain(bits(1)) {
                        let w = want[j * WIDTH + 32 * half + c].to_bits();
                        let got = tiles[half][face_index(r, c)];
                        assert_eq!(got, w, "[{n}] run {j} of {runs}, row {r}, half {half}, {c}");
                    }
                }
            }
        }
    }

    /// The largest by the row itself, ties of the last kept.
    fn of_row(row: &[f32], k: usize) -> Vec<(usize, f32)> {
        let mut all = row.to_vec();
        all.sort_by(|a, b| b.total_cmp(a));
        let kept = row
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, x)| x >= all[k - 1]);
        kept.collect()
    }

    #[test]
    fn lists_that_say_they_hold_the_largest_do() {
        let (n, cut) = (20_000, 32 * 320);
        let (mut held, mut missed) = (0, 0);
        for seed in 0..40 {
            let mut row = row(seed, n);
            // More and more of the largest in the same lanes of a run, until a list is too short.
            for i in 0..seed as usize {
                row[6_400 + 2_016 * (i % 5) + 16 * (i / 5)] = 100.0 + (i % 7) as f32;
            }
            let runs = [320usize, 305].map(|t| runs(t, 32));
            let lists = [host(&row[..cut], runs[0]), host(&row[cut..], runs[1])];
            let parts = [(0, &lists[0][..]), (cut, &lists[1][..])];
            assert_eq!(first_largest(&parts), topk::host(&row, 1)[0]);
            for k in [1, 20, 64] {
                match largest(&parts, k) {
                    Some(got) => {
                        assert_eq!(got, of_row(&row, k), "seed {seed}, top {k}");
                        held += 1;
                    }
                    None => missed += 1,
                }
            }
        }
        assert!(held > 60 && missed > 0, "{held} held, {missed} missed");
    }

    #[test]
    fn lists_with_a_nan_or_too_few_say_nothing() {
        let mut row = row(5, 640);
        let lists = host(&row, 20);
        assert!(largest(&[(0, &lists)], 16).is_some());
        // All of the row is in its lists, one tile a run.
        assert!(largest(&[(0, &lists)], 641).is_none());
        // A tile whose every element is among the largest is no crowd.
        row[96..128].fill(90.0);
        let lists = host(&row, 3);
        assert!(largest(&[(0, &lists)], 20).is_some_and(|kept| kept.len() == 32));
        row[33] = f32::NAN;
        let lists = host(&row, 20);
        assert!(largest(&[(0, &lists)], 16).is_none());
        assert_eq!(first_largest(&[(0, &lists)]), 33);
    }

    #[test]
    fn a_tiles_body_fits_one_loop() {
        let body = accumulate(Some(99), 65).len();
        assert!(body < 4096, "{body} words");
    }
}
