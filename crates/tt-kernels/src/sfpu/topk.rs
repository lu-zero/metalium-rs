//! The indices of each row's `k` largest elements, in ascending index order, as I32: a
//! mixture-of-experts router's choice (`docs/guide/mixture-of-experts.md`), and sampling's top-k.
//!
//! The order is [`super::select`]'s (argmax's): a total order on `(key, index)` pairs, the key the
//! value with every NaN the one positive quiet NaN (above `+inf`) and `-0` read as `+0`, and of
//! equal keys the smaller index first. The `k` chosen are the first `k` of a stable descending sort
//! ([`super::sort`]'s contract); `k = 1` is argmax.
//!
//! One job is four rows of a tile row (`4 g..4 g + 4`, the rows one `SFPLOAD` carries in its lane
//! rows) over a run of that tile row's tiles: a reduction kernel's roles, one body a tile, stored
//! once and repeated ([`roles`]).
//!
//! - **Accumulate** (each tile): every lane keeps a list of the `k` best pairs it has met, best
//!   first, in `Dst` from [`SPILL_ROW`]; each of the tile's four column groups of the job's rows
//!   is inserted in turn (a compare-exchange down the list, the displaced pair carried on).
//! - **Rounds by key** (`k` of them, one program looped): round `r` takes, over every lane's list,
//!   the best pair worse than round `r - 1`'s, folded across the eight lanes of a lane row (one
//!   row of the job), so the `k`-th round leaves the `k`-th best, `T`. The order is total: no pair
//!   is taken twice, and a round needs only the last pair.
//! - **Rounds by index** (`k`, looped): round `r` takes the smallest index among the pairs at or
//!   above `T` past round `r - 1`'s, and each lane whose column is `r` writes it (an I32) to its
//!   place in the output tile, against a counter in `Dst`, so every round is the same code.
//!
//! Only the job's four rows of the output tile are written; its other datums are left as `Dst`
//! held them, and the job's writer writes back only its rows (`tensor::top_k_ids`).

use tt_isa::isa::Instruction;

use super::kernel::{A_ROW, C_ROW, OUT_ROW, SPILL_ROW};
use super::{Cond, Format, LReg, LoopPolicy, Program};
use crate::code::{Code, Loop};

/// The largest `k`: each lane's list takes two `Dst` vectors an entry, four rows, from
/// [`SPILL_ROW`] (`16 x 4 = 64` rows), and the chosen indices fit one face's columns.
pub const MAX_K: usize = 16;

/// The smallest key in sign-magnitude order: a column past the row's end, and an empty entry.
pub(super) const NONE: u32 = 0xffff_ffff;
/// A key above every canonical key (whose largest is the quiet NaN `0x7fc0_0000`): the round
/// before the first.
const ABOVE: u32 = 0x7fff_ffff;
/// An index above every column (an exact float): the smallest-index round's start.
const BEYOND: f32 = 1_073_741_824.0;

/// The tile's next first column, as a float.
const BASE: u32 = C_ROW;
/// The last round's pair: its key, then its index.
const PREV_KEY: u32 = C_ROW + 4;
const PREV_INDEX: u32 = C_ROW + 6;
/// The last index written, as a float, and the next output column, as a float.
const LAST: u32 = C_ROW + 8;
const NEXT: u32 = C_ROW + 10;

/// List entry `s`'s key and index.
const fn key_at(s: usize) -> u32 {
    SPILL_ROW + 4 * s as u32
}
const fn index_at(s: usize) -> u32 {
    SPILL_ROW + 4 * s as u32 + 2
}

/// The `Dst` addresses of the four column groups of tile rows `4 g..4 g + 4`: the even and odd
/// columns of its face-rows in the left face, then the right.
pub const fn groups(g: usize) -> [u32; 4] {
    assert!(g < 8, "a row group of a tile's eight");
    let base = (g % 4) as u32 * 4 + (g / 4) as u32 * 32;
    [base, base + 2, base + 16, base + 18]
}

/// The column a lane of the group at `o` holds, past its `2 (lane & 7)`: the odd columns' one and
/// the right face's sixteen.
pub(super) fn column_base(o: u32) -> i32 {
    i32::from(o & 2 != 0) + if o % 32 >= 16 { 16 } else { 0 }
}

/// `L6` = the column of each lane of the group at `o`, as a float, within its tile. Uses `L6` only.
fn lane_column(p: &mut Program, o: u32) {
    lane_column_in(p, o, LReg::L6);
}

/// `r` = the column of each lane of the group at `o`, as a float, within its tile. Uses `r` only.
fn lane_column_in(p: &mut Program, o: u32, r: LReg) {
    p.loadi_bits(r, 14);
    p.and(LReg::LANE_X2, r, r);
    let base = column_base(o);
    if base != 0 {
        p.iadd_imm(r, base, r);
    }
    p.sm32_to_float(r, r);
}

/// `x` in `L0` as its key: NaN the positive quiet NaN, `-0` `+0`. Uses `L4`, `L5`.
pub(super) fn canonical(p: &mut Program) {
    p.loadi_bits(LReg::L4, 0x7fff_ffff);
    p.and(LReg::L0, LReg::L4, LReg::L5);
    p.loadi_bits(LReg::L4, 0x7f80_0000);
    p.if_(Cond::Less(LReg::L4, LReg::L5), |p| {
        p.loadi_bits(LReg::L0, 0x7fc0_0000)
    });
    p.if_(Cond::Eq0(LReg::L5), |p| p.loadi_bits(LReg::L0, 0));
}

/// Run `then` where `(ka, ia)` is better than `(kb, ib)`: a larger key, or an equal key at a
/// smaller index.
fn if_better(
    p: &mut Program,
    [ka, ia]: [LReg; 2],
    [kb, ib]: [LReg; 2],
    then: impl Fn(&mut Program),
) {
    p.if_else(Cond::Less(kb, ka), &then, |p| {
        // Here `ka <= kb`: equal where also `kb <= ka`.
        p.if_(Cond::LessEq(kb, ka), |p| p.if_(Cond::Less(ia, ib), &then));
    });
}

/// `(ka, ia) = (kb, ib)` where `(kb, ib)` is the better.
fn take_better(p: &mut Program, a: [LReg; 2], b: [LReg; 2]) {
    if_better(p, b, a, |p| {
        p.mov(b[0], a[0]);
        p.mov(b[1], a[1]);
    });
}

/// Before the first tile: every list entry empty, and the run's first column `start`.
pub fn prologue(start: usize, k: usize) -> Vec<Instruction> {
    check_k(k);
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    p.loadi_bits(LReg::L0, NONE);
    p.loadi_bits(LReg::L1, 0);
    for s in 0..k {
        p.store(LReg::L0, Format::Int32, key_at(s));
        p.store(LReg::L1, Format::Int32, index_at(s));
    }
    p.loadi(LReg::L1, start as f32);
    p.store(LReg::L1, Format::Int32, BASE);
    p.finish()
}

/// Each tile: row group `g`'s values inserted into the lanes' lists, over a row whose last column
/// is `last`. The same for every tile of every run.
pub fn accumulate(g: usize, last: usize, k: usize) -> Vec<Instruction> {
    check_k(k);
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    for o in groups(g) {
        p.load(LReg::L0, Format::Int32, A_ROW + o);
        canonical(&mut p);
        lane_column(&mut p, o);
        p.load(LReg::L7, Format::Int32, BASE);
        p.add(LReg::L6, LReg::L7, LReg::L6);
        // Past the row's end: the smallest key, below every column's.
        p.loadi(LReg::L7, last as f32);
        p.if_(Cond::Less(LReg::L7, LReg::L6), |p| {
            p.loadi_bits(LReg::L0, NONE)
        });
        // Down the list: where the carried pair `(L0, L6)` is better than the entry, they trade.
        for s in 0..k {
            p.load(LReg::L2, Format::Int32, key_at(s));
            p.load(LReg::L3, Format::Int32, index_at(s));
            if_better(&mut p, [LReg::L0, LReg::L6], [LReg::L2, LReg::L3], |p| {
                p.mov(LReg::L2, LReg::L4);
                p.mov(LReg::L3, LReg::L5);
                p.mov(LReg::L0, LReg::L2);
                p.mov(LReg::L6, LReg::L3);
                p.mov(LReg::L4, LReg::L0);
                p.mov(LReg::L5, LReg::L6);
            });
            p.store(LReg::L2, Format::Int32, key_at(s));
            p.store(LReg::L3, Format::Int32, index_at(s));
        }
    }
    p.load(LReg::L7, Format::Int32, BASE);
    p.loadi(LReg::L6, 32.0);
    p.add(LReg::L7, LReg::L6, LReg::L7);
    p.store(LReg::L7, Format::Int32, BASE);
    p.finish()
}

/// Each tile of a later level ([`partial_finish`]'s tiles: a row's `k` best keys in columns `0..k`,
/// their indices, as floats, in `16..16 + k`): row group `g`'s pairs inserted into the lanes' lists,
/// as [`accumulate`] inserts a row's values. The same for every tile.
pub fn accumulate_pairs(g: usize, k: usize) -> Vec<Instruction> {
    check_k(k);
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    for o in groups(g).into_iter().take(2) {
        p.load(LReg::L0, Format::Int32, A_ROW + o);
        p.load(LReg::L6, Format::Int32, A_ROW + o + 16);
        // Columns past the `k`th hold no pair: the smallest key.
        lane_column_in(&mut p, o, LReg::L7);
        p.loadi(LReg::L5, (k - 1) as f32);
        p.if_(Cond::Less(LReg::L5, LReg::L7), |p| {
            p.loadi_bits(LReg::L0, NONE)
        });
        for s in 0..k {
            p.load(LReg::L2, Format::Int32, key_at(s));
            p.load(LReg::L3, Format::Int32, index_at(s));
            if_better(&mut p, [LReg::L0, LReg::L6], [LReg::L2, LReg::L3], |p| {
                p.mov(LReg::L2, LReg::L4);
                p.mov(LReg::L3, LReg::L5);
                p.mov(LReg::L0, LReg::L2);
                p.mov(LReg::L6, LReg::L3);
                p.mov(LReg::L4, LReg::L0);
                p.mov(LReg::L5, LReg::L6);
            });
            p.store(LReg::L2, Format::Int32, key_at(s));
            p.store(LReg::L3, Format::Int32, index_at(s));
        }
    }
    p.finish()
}

/// Before the rounds of a partial: a last pair above every pair, the first column next.
fn partial_rounds_prologue() -> Vec<Instruction> {
    let mut v = key_rounds_prologue();
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    p.loadi(LReg::L1, 0.0);
    p.store(LReg::L1, Format::Int32, NEXT);
    v.extend(p.finish());
    v
}

/// One round of a partial: a round by key ([`key_round`]), its pair then written by row group
/// `g`'s lanes whose column is the next: the key in the left face (columns `0..16`), the index, as
/// a float, in the right (`16..32`).
fn partial_round(g: usize, k: usize) -> Vec<Instruction> {
    let mut v = key_round(k);
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    p.load(LReg::L0, Format::Int32, PREV_KEY);
    p.load(LReg::L2, Format::Int32, PREV_INDEX);
    p.load(LReg::L1, Format::Int32, NEXT);
    p.loadi(LReg::L5, 16.0);
    for (n, o) in groups(g).into_iter().enumerate() {
        lane_column(&mut p, o);
        if n >= 2 {
            p.sub(LReg::L6, LReg::L5, LReg::L6);
        }
        p.sub(LReg::L6, LReg::L1, LReg::L7);
        let value = if n < 2 { LReg::L0 } else { LReg::L2 };
        p.if_(Cond::Eq0(LReg::L7), |p| {
            p.store(value, Format::Int32, OUT_ROW + o)
        });
    }
    p.loadi(LReg::L3, 1.0);
    p.add(LReg::L1, LReg::L3, LReg::L1);
    p.store(LReg::L1, Format::Int32, NEXT);
    v.extend(p.finish());
    v
}

/// The math role's finish of a partial (a run of a wide row, or a level over partials) for row
/// group `g`: `k` rounds by key, each writing its pair ([`partial_round`]), so the output tile holds
/// the rows' `k` best keys in columns `0..k` and their indices in `16..16 + k`, best first, for a
/// later level's [`accumulate_pairs`].
pub fn partial_finish(g: usize, k: usize) -> Code {
    check_k(k);
    let ins = partial_round(g, k);
    let len = ins.len() as u32;
    Code::plain(partial_rounds_prologue()).then(Code {
        ins,
        loops: vec![Loop {
            start: 0,
            len,
            count: k as u32,
        }],
    })
}

/// Before the rounds by key: a last pair above every pair.
fn key_rounds_prologue() -> Vec<Instruction> {
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    p.loadi_bits(LReg::L0, ABOVE);
    p.loadi_bits(LReg::L1, 0);
    p.store(LReg::L0, Format::Int32, PREV_KEY);
    p.store(LReg::L1, Format::Int32, PREV_INDEX);
    p.finish()
}

/// One round by key: the best pair of the lanes' lists worse than the last round's, across the
/// lane row, as the last round's.
fn key_round(k: usize) -> Vec<Instruction> {
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    p.loadi_bits(LReg::L0, NONE);
    p.loadi_bits(LReg::L1, 0);
    p.load(LReg::L2, Format::Int32, PREV_KEY);
    p.load(LReg::L3, Format::Int32, PREV_INDEX);
    for s in 0..k {
        p.load(LReg::L4, Format::Int32, key_at(s));
        p.load(LReg::L5, Format::Int32, index_at(s));
        // Worse than the last round's: the last is better than it.
        if_better(&mut p, [LReg::L2, LReg::L3], [LReg::L4, LReg::L5], |p| {
            take_better(p, [LReg::L0, LReg::L1], [LReg::L4, LReg::L5])
        });
    }
    // Across the eight lanes of the lane row: each lane meets the other seven.
    p.mov(LReg::L0, LReg::L4);
    p.mov(LReg::L1, LReg::L5);
    for _ in 0..7 {
        p.rotate_row(LReg::L4, LReg::L4);
        p.rotate_row(LReg::L5, LReg::L5);
        take_better(&mut p, [LReg::L0, LReg::L1], [LReg::L4, LReg::L5]);
    }
    p.store(LReg::L0, Format::Int32, PREV_KEY);
    p.store(LReg::L1, Format::Int32, PREV_INDEX);
    p.finish()
}

/// Before the rounds by index: no index written yet, the first column next.
fn index_rounds_prologue() -> Vec<Instruction> {
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    p.loadi(LReg::L0, -1.0);
    p.loadi(LReg::L1, 0.0);
    p.store(LReg::L0, Format::Int32, LAST);
    p.store(LReg::L1, Format::Int32, NEXT);
    p.finish()
}

/// One round by index: the smallest index of the chosen pairs (at or above `T`, the last round by
/// key's) past the last written, across the lane row, written as an I32 by each lane of row group
/// `g` whose column is the next.
fn index_round(g: usize, k: usize) -> Vec<Instruction> {
    let mut p = Program::with_policy(LoopPolicy::Unrolled);
    p.loadi(LReg::L0, BEYOND);
    p.load(LReg::L1, Format::Int32, LAST);
    p.load(LReg::L2, Format::Int32, PREV_KEY);
    p.load(LReg::L3, Format::Int32, PREV_INDEX);
    for s in 0..k {
        p.load(LReg::L4, Format::Int32, key_at(s));
        p.load(LReg::L5, Format::Int32, index_at(s));
        let past_last_and_smaller = |p: &mut Program| {
            p.if_(Cond::Less(LReg::L1, LReg::L5), |p| {
                p.if_(Cond::Less(LReg::L5, LReg::L0), |p| {
                    p.mov(LReg::L5, LReg::L0)
                })
            })
        };
        // Chosen: `T` is not better than it, so it is `T` or better: a larger key, or an equal
        // key at an index no larger.
        p.if_else(Cond::Less(LReg::L2, LReg::L4), past_last_and_smaller, |p| {
            p.if_(Cond::LessEq(LReg::L2, LReg::L4), |p| {
                p.if_(Cond::LessEq(LReg::L5, LReg::L3), past_last_and_smaller)
            });
        });
    }
    p.mov(LReg::L0, LReg::L4);
    for _ in 0..7 {
        p.rotate_row(LReg::L4, LReg::L4);
        p.if_(Cond::Less(LReg::L4, LReg::L0), |p| {
            p.mov(LReg::L4, LReg::L0)
        });
    }
    p.store(LReg::L0, Format::Int32, LAST);
    // As an I32 (`INDEX_TO_I32`: `x + 2^23`, whose low mantissa bits are `x`) in `L2`.
    p.loadi(LReg::L3, 8_388_608.0);
    p.add(LReg::L0, LReg::L3, LReg::L4);
    p.loadi_bits(LReg::L2, 0x4b00_0000);
    p.isub_from(LReg::L4, LReg::L2);
    p.load(LReg::L1, Format::Int32, NEXT);
    for o in groups(g) {
        lane_column(&mut p, o);
        p.sub(LReg::L6, LReg::L1, LReg::L7);
        p.if_(Cond::Eq0(LReg::L7), |p| {
            p.store(LReg::L2, Format::Int32, OUT_ROW + o)
        });
    }
    p.loadi(LReg::L3, 1.0);
    p.add(LReg::L1, LReg::L3, LReg::L1);
    p.store(LReg::L1, Format::Int32, NEXT);
    p.finish()
}

fn check_k(k: usize) {
    assert!(
        (1..=MAX_K).contains(&k),
        "a top-k of {k}: 1 to {MAX_K} indices"
    );
}

/// The math role's finish for row group `g`: the rounds by key, then by index, each round's
/// program stored once and looped `k` times.
pub fn finish(g: usize, k: usize) -> Code {
    check_k(k);
    let looped = |ins: Vec<Instruction>| {
        let len = ins.len() as u32;
        Code {
            ins,
            loops: vec![Loop {
                start: 0,
                len,
                count: k as u32,
            }],
        }
    };
    Code::plain(key_rounds_prologue())
        .then(looped(key_round(k)))
        .then(Code::plain(index_rounds_prologue()))
        .then(looped(index_round(g, k)))
}

/// A top-k kernel's three roles over `tiles` input tiles at `layout`, an output tile from each of the
/// `Dst` rows `outs`, in the slots from `layout.out_at`: the math role `prologue`, `body` once a tile (stored once and repeated), then `finish` with its loops.
pub fn roles(
    layout: &super::reduce::Layout,
    tiles: usize,
    prologue: &[Instruction],
    body: &[Instruction],
    finish: &Code,
    outs: &[u32],
) -> ([Vec<Instruction>; 3], [Vec<Loop>; 3]) {
    use crate::datapath::{
        clear_unpacker0_adcs, config_program, pack_tile_from_dst, state_id, thread_config,
        tile_unpack_config, unpack_tile_to_dst,
    };
    use tt_isa::backend::{self, Before, ConfigWords};
    use tt_isa::sync::{self, Unit};
    let s = layout.sems;
    let mut unpack = thread_config();
    unpack.extend(clear_unpacker0_adcs());
    let mut words = ConfigWords::new();
    tile_unpack_config(&mut words, layout.in_at);
    unpack.extend(config_program(&words));
    for n in 0..tiles {
        unpack.extend(sync::take(s.consumed, Before::UNPACKER));
        unpack.extend(unpack_tile_to_dst(
            layout.in_at + n as u64 * tt_isa::dm::TILE_SLOT,
            A_ROW,
        ));
        unpack.extend(sync::post_after(Unit::Unpacker0, s.unpacked));
    }
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());
    let mut math = Code::plain(vec![state_id()]);
    math.ins.extend(sync::take(s.packed, Before::SFPU));
    math.ins.extend_from_slice(prologue);
    let mut each: Vec<Instruction> = sync::take(s.unpacked, Before::SFPU).to_vec();
    each.extend_from_slice(body);
    each.extend(sync::post_after(Unit::Sfpu, s.consumed));
    let each = match tiles {
        1 => Code::plain(each),
        _ => {
            let len = each.len() as u32;
            Code {
                ins: each,
                loops: vec![Loop {
                    start: 0,
                    len,
                    count: tiles as u32,
                }],
            }
        }
    };
    let mut math = math.then(each).then(finish.clone());
    math.ins.extend(sync::post_after(Unit::Sfpu, s.computed));
    let mut pack = vec![state_id()];
    pack.extend(sync::take(s.computed, Before::PACKER));
    for (i, &row) in outs.iter().enumerate() {
        let at = layout.out_at + i as u64 * tt_isa::dm::TILE_SLOT;
        pack.extend(pack_tile_from_dst(at + tt_isa::dm::TILE_DATA, row));
    }
    pack.extend(sync::post_after(Unit::Packer, s.packed));
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());
    (
        [unpack, math.ins, pack],
        [Vec::new(), math.loops, Vec::new()],
    )
}

/// The host's choice: `row`'s `k` best by the order above, their indices ascending.
pub fn host(row: &[f32], k: usize) -> Vec<usize> {
    let key = |x: f32| -> i64 {
        // Sign-magnitude order of the canonical bits, as a signed integer.
        let b = if x.is_nan() {
            0x7fc0_0000u32
        } else if x == 0.0 {
            0
        } else {
            x.to_bits()
        };
        if b & 0x8000_0000 != 0 {
            -i64::from(b & 0x7fff_ffff)
        } else {
            i64::from(b)
        }
    };
    let mut order: Vec<usize> = (0..row.len()).collect();
    order.sort_by(|&a, &b| key(row[b]).cmp(&key(row[a])).then(a.cmp(&b)));
    let mut chosen = order[..k].to_vec();
    chosen.sort_unstable();
    chosen
}

/// What the device computes for `rows` (each `n` long, at most 32 rows: one tile row) dealt in runs
/// of `run` tiles, on the interpreter: one job a row group, over the whole row. `rows[r]`'s indices.
pub fn reference(rows: &[Vec<f32>], k: usize) -> Vec<Vec<usize>> {
    use super::interp::Vector;
    use tt_isa::dm::face_index;
    let n = rows[0].len();
    assert!(rows.len() <= 32 && rows.iter().all(|r| r.len() == n));
    let ct = n.div_ceil(32);
    let tile = |j: usize| -> Vec<u32> {
        // Padding rows and columns hold NaN: past the end, or rows never written.
        let mut t = vec![0x7fc0_dead; 1024];
        for (r, row) in rows.iter().enumerate() {
            for c in 0..32 {
                if let Some(&x) = row.get(32 * j + c) {
                    t[face_index(r, c)] = x.to_bits();
                }
            }
        }
        t
    };
    let mut out = vec![Vec::new(); rows.len()];
    for g in 0..rows.len().div_ceil(4) {
        let mut v = Vector::new();
        v.run(&prologue(0, k)).unwrap();
        let body = accumulate(g, n - 1, k);
        for j in 0..ct {
            v.put_tile(A_ROW as usize, &tile(j));
            v.run(&body).unwrap_or_else(|e| panic!("accumulate: {e}"));
        }
        v.run(&finish(g, k).expand())
            .unwrap_or_else(|e| panic!("finish: {e}"));
        let t = v.tile(OUT_ROW as usize);
        for (r, ids) in out.iter_mut().enumerate().skip(4 * g).take(4) {
            *ids = (0..k).map(|c| t[face_index(r, c)] as usize).collect();
        }
    }
    out
}

/// What the device computes for `rows` (each `n` long, at most 32 rows) dealt in runs of `run`
/// tiles, as a wide row's jobs run it: each run's partial ([`partial_finish`]); while more than
/// `fan_in` partials remain, levels that fold them in runs of `fan_in`; then the choice over the
/// partials ([`accumulate_pairs`], [`finish`]). `rows[r]`'s indices.
pub fn reference_wide(rows: &[Vec<f32>], k: usize, run: usize, fan_in: usize) -> Vec<Vec<usize>> {
    use super::interp::Vector;
    use tt_isa::dm::face_index;
    let n = rows[0].len();
    assert!(rows.len() <= 32 && rows.iter().all(|r| r.len() == n));
    let ct = n.div_ceil(32);
    let tile = |j: usize| -> Vec<u32> {
        let mut t = vec![0x7fc0_dead; 1024];
        for (r, row) in rows.iter().enumerate() {
            for c in 0..32 {
                if let Some(&x) = row.get(32 * j + c) {
                    t[face_index(r, c)] = x.to_bits();
                }
            }
        }
        t
    };
    let mut out = vec![Vec::new(); rows.len()];
    for g in 0..rows.len().div_ceil(4) {
        let body = accumulate(g, n - 1, k);
        let mut partials: Vec<Vec<u32>> = (0..ct)
            .step_by(run.max(1))
            .map(|first| {
                let mut v = Vector::new();
                v.run(&prologue(32 * first, k)).unwrap();
                for j in first..(first + run).min(ct) {
                    v.put_tile(A_ROW as usize, &tile(j));
                    v.run(&body).unwrap_or_else(|e| panic!("accumulate: {e}"));
                }
                v.run(&partial_finish(g, k).expand())
                    .unwrap_or_else(|e| panic!("partial: {e}"));
                v.tile(OUT_ROW as usize)
            })
            .collect();
        let pairs = accumulate_pairs(g, k);
        let combined = |tiles: &[Vec<u32>], finish: &Code| {
            let mut v = Vector::new();
            v.run(&prologue(0, k)).unwrap();
            for t in tiles {
                v.put_tile(A_ROW as usize, t);
                v.run(&pairs).unwrap_or_else(|e| panic!("pairs: {e}"));
            }
            v.run(&finish.expand())
                .unwrap_or_else(|e| panic!("finish: {e}"));
            v.tile(OUT_ROW as usize)
        };
        while partials.len() > fan_in.max(2) {
            partials = partials
                .chunks(fan_in.max(2))
                .map(|level| combined(level, &partial_finish(g, k)))
                .collect();
        }
        let t = combined(&partials, &finish(g, k));
        for (r, ids) in out.iter_mut().enumerate().skip(4 * g).take(4) {
            *ids = (0..k).map(|c| t[face_index(r, c)] as usize).collect();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(seed: u64, n: usize) -> Vec<f32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 40.0 - 20.0
            })
            .collect()
    }

    /// Rows that test the order: ties, NaN, infinities, signed zeros, subnormals, extremes.
    fn cases(n: usize) -> Vec<Vec<f32>> {
        let mut cases = vec![row(n as u64, n), row(3 * n as u64 + 1, n)];
        // Ties at the boundary: eight equal maxima, the first chosen.
        let mut tie = row(7, n);
        for i in (0..n).step_by((n / 9).max(1)).take(9) {
            tie[i] = 25.0;
        }
        cases.push(tie);
        // A NaN beats infinity; every NaN equal (the first ones win); -0 and +0 equal.
        let mut nan = row(9, n);
        nan[n / 4] = f32::INFINITY;
        nan[n / 2] = -f32::NAN;
        nan[n - 1] = f32::NAN;
        nan[n / 3] = f32::NEG_INFINITY;
        cases.push(nan);
        let mut zeros = vec![-1.0f32; n];
        zeros[n / 3] = -0.0;
        zeros[n / 2] = 0.0;
        zeros[n - 1] = -0.0;
        cases.push(zeros);
        // Every value equal: the first `k`.
        cases.push(vec![-3.5; n]);
        // Subnormals and extremes ordered as numbers.
        let mut small = vec![-f32::MAX; n];
        small[n / 5] = f32::from_bits(1);
        small[n / 7] = f32::from_bits(0x8000_0001);
        small[n.saturating_sub(2)] = f32::MAX;
        small[0] = f32::MIN_POSITIVE;
        cases.push(small);
        // Ascending and descending runs: the last and the first `k`.
        cases.push((0..n).map(|i| i as f32).collect());
        cases.push((0..n).map(|i| -(i as f32)).collect());
        cases
    }

    #[test]
    fn the_programs_choose_the_host_s_indices() {
        for n in [1usize, 7, 32, 33, 100, 128, 200] {
            for k in [1usize, 2, 3, 8, 13, 16].into_iter().filter(|&k| k <= n) {
                let all = cases(n);
                // One tile row at a time: up to 32 rows, every row group.
                for rows in all.chunks(5) {
                    let got = reference(rows, k);
                    for (r, row) in rows.iter().enumerate() {
                        assert_eq!(got[r], host(row, k), "n {n}, k {k}, row {r}: {row:?}");
                    }
                }
                let many: Vec<Vec<f32>> =
                    (0..32).map(|i| row(i as u64 * 31 + n as u64, n)).collect();
                let got = reference(&many, k);
                for (r, row) in many.iter().enumerate() {
                    assert_eq!(got[r], host(row, k), "n {n}, k {k}, row {r} of 32");
                }
            }
        }
    }

    /// Wide rows: partials of runs, levels of folds, the choice: the host's indices, with equal
    /// values on both sides of a run's and a level's boundary.
    #[test]
    fn partials_and_levels_choose_the_host_s_indices() {
        for (n, run, fan_in) in [
            (1000usize, 4usize, 64usize),
            (3000, 7, 3),
            (4097, 2, 4),
            (300, 1, 2),
        ] {
            for k in [1usize, 5, 16] {
                let mut all = vec![row(n as u64 + k as u64, n), row(2 * n as u64 + 7, n)];
                // Equal maxima across the first run's boundary and a level's.
                let mut across = row(11, n);
                for &i in &[
                    32 * run - 1,
                    32 * run,
                    (32 * run * fan_in).min(n - 1),
                    n - 1,
                ] {
                    across[i] = 30.0;
                }
                all.push(across);
                all.extend(cases(n).into_iter().take(5));
                for rows in all.chunks(5) {
                    let got = reference_wide(rows, k, run, fan_in);
                    for (r, v) in rows.iter().enumerate() {
                        assert_eq!(
                            got[r],
                            host(v, k),
                            "n {n}, k {k}, runs of {run}, fan-in {fan_in}, row {r}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_host_rule_is_a_stable_descending_sort_s_first_k() {
        assert_eq!(host(&[1.0, 3.0, 3.0, 2.0], 2), vec![1, 2]);
        assert_eq!(host(&[1.0, 3.0, 3.0, 2.0], 1), vec![1]);
        assert_eq!(
            host(&[1.0, f32::NAN, f32::INFINITY, f32::NAN], 2),
            vec![1, 3]
        );
        assert_eq!(host(&[-0.0, 0.0, -1.0], 1), vec![0]);
        assert_eq!(host(&[0.0, -0.0, -1.0], 2), vec![0, 1]);
        assert_eq!(host(&[5.0, 4.0, 3.0, 2.0], 3), vec![0, 1, 2]);
    }

    #[test]
    fn the_rounds_are_one_program_each_looped() {
        let code = finish(0, 8);
        assert_eq!(code.loops.len(), 2);
        assert!(code.loops.iter().all(|l| l.count == 8));
        assert!(code.ins.len() < 1200, "{} words", code.ins.len());
    }
}
