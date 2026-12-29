//! The roles of a sum of products: a matrix by a column, accumulated in order.

use tt_isa::backend::{self, Before, ConfigWords};
use tt_isa::dm::TILE_SLOT;
use tt_isa::isa::Instruction;
use tt_isa::sync::{self, Unit};

use crate::datapath::{
    clear_unpacker0_adcs, config_program, state_id, thread_config, tile_unpack_config,
};
use crate::l1::Requirements;
use crate::runtime::SemaphoreInit;

use super::super::kernel::{A_ROW, OUT_ROW};
use super::super::{Format, LReg, Program};
use super::math::{accumulate_products_counted, lane_counter_set, lane_counter_step};
use super::{declare_semaphores, ReduceSemaphores, OUT_GPR, PACK_SLOT_GPR, SLOT_GPR};

/// A run of a job's columns of `x` one program takes ([`roles_products_lanes`]): `count`
/// columns of face `face`'s even (`odd` false) or odd columns, from lane `lane`, a lane apart
/// (two columns apart).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LaneRun {
    pub face: u32,
    pub odd: bool,
    pub lane: u32,
    pub count: u32,
}

/// Consecutive tile columns `cols` (`0..32`, within one face) as [`roles_products_lanes`] runs
/// them: the even ones, then the odd ones. Column `order[i]` is the `i`th it takes, and packs to
/// the `i`th slot.
pub fn lane_runs(cols: &[u32]) -> (Vec<LaneRun>, Vec<u32>) {
    assert!(
        !cols.is_empty() && cols.windows(2).all(|w| w[1] == w[0] + 1) && cols[cols.len() - 1] < 32,
        "consecutive columns of a tile: {cols:?}"
    );
    let face = cols[0] / 16;
    assert!(cols.iter().all(|c| c / 16 == face), "one face: {cols:?}");
    let mut runs = Vec::new();
    let mut order = Vec::new();
    for odd in [false, true] {
        let run: Vec<u32> = cols
            .iter()
            .copied()
            .filter(|c| (c % 2 == 1) == odd)
            .collect();
        if let Some(&c) = run.first() {
            runs.push(LaneRun {
                face,
                odd,
                lane: c % 16 / 2,
                count: run.len() as u32,
            });
            order.extend(run);
        }
    }
    (runs, order)
}

/// GPR [`roles_products_lanes`]' unpacker steps its prior slots by.
const PRODUCT_STEP_GPR: u32 = SLOT_GPR;

/// [`roles_products`] for several columns of `x` in one kernel: each of `runs`' columns in turn
/// takes the chunk's tile pairs (rows `rows` of the matrix's `rt`, the last of which holds
/// `valid` rows) and, with `prior`, first the accumulator its last chunk packed. Column `i` (in
/// the runs' order) reads its prior from, and packs to, slot `i` from `slots`. A role's work for
/// one column is stored once and repeated (`code::Loop`), its addresses stepped from registers and
/// its lane from `math::LANE_COUNTER`, so a job's kernels are a few programs whatever its columns:
/// a program a column, as [`roles_products`] makes them, filled the program cache (Qwen4's
/// router, 158 programs on a unit an op at 512 rows).
/// Each column's products, adds and roundings are [`accumulate_products_of_column`](super::accumulate_products_of_column)'s, in its
/// order: bit for bit `roles_products` a column at a time.
#[allow(clippy::too_many_arguments)]
pub fn roles_products_lanes(
    layout: &ProductsLayout,
    h: usize,
    prior: bool,
    tiles: &[[u64; 2]],
    rows: std::ops::Range<usize>,
    rt: usize,
    valid: u32,
    runs: &[LaneRun],
    slots: u64,
    finish: &[Instruction],
) -> crate::code::LoopedRoles {
    use super::kernel::B_ROW;
    use crate::code::Loop;
    use crate::datapath::{
        pack_dest_units, pack_tile_from_dst_gpr, tile_base_units, unpack_datums_to_dst_gpr,
        TILE_DATUMS,
    };
    use tt_isa::backend::set_gpr;
    assert_eq!(tiles.len(), rows.len(), "a tile pair a row");
    assert!(!runs.is_empty() && runs.len() <= 2);
    let per = rows.len() + prior as usize;
    assert!(per >= 3, "a first input, a repeated middle, a last");
    assert!(layout.w_at[h] % 16 == 0 && layout.x_at[h] % 16 == 0);
    let columns: u32 = runs.iter().map(|r| r.count).sum();
    let slot = tile_base_units(TILE_SLOT);
    let set = |p: &mut Vec<Instruction>, gpr: u32, v: u32| p.extend(set_gpr(gpr, v).unwrap());
    let s = layout.sems;

    // Unpack: a column's prior (stepped a slot each column) and the chunk's tiles, repeated.
    let mut unpack = thread_config();
    unpack.extend(clear_unpacker0_adcs());
    let mut words = ConfigWords::new();
    tile_unpack_config(&mut words, layout.w_at[h]);
    unpack.extend(config_program(&words));
    if prior {
        set(&mut unpack, PRODUCT_STEP_GPR, slot);
        set(
            &mut unpack,
            PRODUCT_PRIOR_GPR,
            tile_base_units(slots) - slot,
        );
    }
    let read = |p: &mut Vec<Instruction>, gpr: u32, at: u64, row: u32| {
        p.push(backend::wait_for_unpacker0(Before::CONFIG).unwrap());
        p.extend(set_gpr(gpr, tile_base_units(at)).unwrap());
        p.extend(unpack_datums_to_dst_gpr(gpr, None, TILE_DATUMS, row));
    };
    let column = unpack.len() as u32;
    if prior {
        unpack.extend(sync::take(s.consumed, Before::UNPACKER));
        unpack.extend(unpack_datums_to_dst_gpr(
            PRODUCT_PRIOR_GPR,
            Some(PRODUCT_STEP_GPR),
            TILE_DATUMS,
            A_ROW,
        ));
        unpack.extend(sync::post_after(Unit::Unpacker0, s.unpacked));
    }
    for &[w, x] in tiles {
        unpack.extend(sync::take(s.consumed, Before::UNPACKER));
        read(&mut unpack, PRODUCT_W_GPR, w, A_ROW);
        read(&mut unpack, PRODUCT_X_GPR, x, B_ROW);
        unpack.extend(sync::post_after(Unit::Unpacker0, s.unpacked));
    }
    let unpack_loops = vec![Loop {
        start: column,
        len: unpack.len() as u32 - column,
        count: columns,
    }];
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());

    // Math: each run's columns, its lane counter stepped after each.
    let mut math = vec![state_id()];
    let mut math_loops = Vec::new();
    for run in runs {
        let input = |r: usize| {
            let v = if r + 1 == rt { valid } else { 32 };
            accumulate_products_counted(r == 0, r + 1 == rt, v, run.face, run.odd)
        };
        let mut inputs: Vec<Vec<Instruction>> = Vec::with_capacity(per);
        if prior {
            inputs.push(products_prior());
        }
        inputs.extend(rows.clone().map(input));
        assert!(
            inputs[1..per - 1].iter().all(|p| *p == inputs[1]),
            "a first input, a repeated middle, a last"
        );
        math.extend(lane_counter_set(run.lane));
        let column = math.len() as u32;
        let compute = |m: &mut Vec<Instruction>, n: usize| {
            m.extend(sync::take(s.unpacked, Before::SFPU));
            if n == 0 {
                m.extend(sync::take(s.packed, Before::SFPU));
            }
            m.extend_from_slice(&inputs[n]);
            m.extend(sync::post_after(Unit::Sfpu, s.consumed));
        };
        compute(&mut math, 0);
        for count in middle_counts(per) {
            let middle = math.len() as u32;
            compute(&mut math, 1);
            math_loops.push(Loop {
                start: middle,
                len: math.len() as u32 - middle,
                count,
            });
        }
        compute(&mut math, per - 1);
        math.extend_from_slice(finish);
        math.extend(sync::post_after(Unit::Sfpu, s.computed));
        math.extend(lane_counter_step());
        math_loops.push(Loop {
            start: column,
            len: math.len() as u32 - column,
            count: run.count,
        });
    }

    // Pack: each column's accumulator to its slot, stepped a slot each column.
    let mut pack = vec![state_id()];
    set(&mut pack, PACK_SLOT_GPR, slot);
    set(
        &mut pack,
        OUT_GPR,
        pack_dest_units(slots + tt_isa::dm::TILE_DATA) - slot,
    );
    let column = pack.len() as u32;
    pack.extend(sync::take(s.computed, Before::PACKER));
    pack.extend(pack_tile_from_dst_gpr(
        OUT_GPR,
        Some(PACK_SLOT_GPR),
        OUT_ROW,
    ));
    pack.extend(sync::post_after(Unit::Packer, s.packed));
    let pack_loops = vec![Loop {
        start: column,
        len: pack.len() as u32 - column,
        count: columns,
    }];
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());

    let code = [unpack, math, pack];
    let loops = [unpack_loops, math_loops, pack_loops];
    for t in 0..3 {
        if let Err(e) = crate::code::check(&loops[t], code[t].len() as u32) {
            panic!("role {t} of a products kernel of {columns} columns: {e:?}");
        }
    }
    (code, loops)
}

/// The middle inputs of [`roles_looped`](super::roles_looped)'s output, `per - 2` (none for one or two), as the
/// counts of sibling loops each within what one loop counts (`mailbox::loops`).
pub(super) fn middle_counts(per: usize) -> Vec<u32> {
    let most = 1 << tt_isa::mailbox::loops::COUNT_BITS;
    let mut left = (per as u32).saturating_sub(2);
    let mut counts = Vec::new();
    while left > 0 {
        let n = left.min(most);
        counts.push(n);
        left -= n;
    }
    counts
}

/// What a chunked column sum of products needs ([`roles_products`]): two halves of `kq` slots
/// each for the matrix's tiles and for the column `x`'s, a slot a half for the accumulator the
/// last chunk packed, and the output's slot. A chunk reads into one half while the last one's
/// kernel works on the other (`Step::Kernel::half`).
pub fn products_requirements(kq: usize) -> Requirements {
    let mut req = Requirements::new(1);
    let align = tt_isa::dram::ALIGN;
    req.scratch("products matrix", 2 * kq as u64 * TILE_SLOT, align, 0..1);
    req.scratch("products column", 2 * kq as u64 * TILE_SLOT, align, 0..1);
    req.scratch("products prior", 2 * TILE_SLOT, align, 0..1);
    req.scratch("reduce outputs", TILE_SLOT, align, 0..1);
    declare_semaphores(&mut req);
    req
}

/// [`products_requirements`] with a running-sum slot for each of `lanes` columns of `x` a job
/// carries between its chunks ([`crate::tensor::sum_products_columns`] at many columns): the
/// matrix's and column's halves as there, `lanes` accumulator slots in place of the two.
pub fn products_lanes_requirements(kq: usize, lanes: usize) -> Requirements {
    let mut req = Requirements::new(1);
    let align = tt_isa::dram::ALIGN;
    req.scratch("products matrix", 2 * kq as u64 * TILE_SLOT, align, 0..1);
    req.scratch("products column", 2 * kq as u64 * TILE_SLOT, align, 0..1);
    req.scratch(
        "products prior",
        lanes.max(2) as u64 * TILE_SLOT,
        align,
        0..1,
    );
    req.scratch("reduce outputs", TILE_SLOT, align, 0..1);
    declare_semaphores(&mut req);
    req
}

/// Where [`products_requirements`] were placed: half `h`'s matrix and column slots and its prior
/// accumulator, the output's slot, the semaphores.
#[derive(Clone, Debug)]
pub struct ProductsLayout {
    pub kq: usize,
    pub w_at: [u64; 2],
    pub x_at: [u64; 2],
    pub prior_at: [u64; 2],
    pub out_at: u64,
    pub sems: ReduceSemaphores,
    pub init: Vec<SemaphoreInit>,
}

impl ProductsLayout {
    pub fn placed(kq: usize, l1: &crate::l1::Placed) -> ProductsLayout {
        let half = kq as u64 * TILE_SLOT;
        let (w, x, prior) = (
            l1.addr("products matrix"),
            l1.addr("products column"),
            l1.addr("products prior"),
        );
        ProductsLayout {
            kq,
            w_at: [w, w + half],
            x_at: [x, x + half],
            prior_at: [prior, prior + TILE_SLOT],
            out_at: l1.addr("reduce outputs"),
            sems: ReduceSemaphores {
                unpacked: l1.semaphore("reduce unpacked"),
                consumed: l1.semaphore("reduce consumed"),
                computed: l1.semaphore("reduce computed"),
                packed: l1.semaphore("reduce packed"),
            },
            init: l1.semaphore_init(),
        }
    }
}

/// The program of a chunk's first input when it continues a sum: the accumulator the last chunk
/// packed raw, unpacked to `A_ROW`, copied to `OUT_ROW` as it lies (`continuation_roles`'s).
pub fn products_prior() -> Vec<Instruction> {
    let mut p = Program::new();
    p.for_each_row_group(64, |p, o| {
        p.load(LReg::L0, Format::Int32, A_ROW + o);
        p.store(LReg::L0, Format::Int32, OUT_ROW + o);
    });
    p.finish()
}

/// GPRs [`roles_products`] keeps its addresses in, clear of [`roles_looped`](super::roles_looped)'s.
const PRODUCT_W_GPR: u32 = 40;
const PRODUCT_X_GPR: u32 = 41;
const PRODUCT_PRIOR_GPR: u32 = 42;

/// The three role programs, and their block repeats, of one chunk of a column sum of products
/// ([`accumulate_products_in_order`](super::accumulate_products_in_order)) staged in half `h` of `layout`: input `n` is the matrix's
/// tile at slot `n` of the half (unpacked to `A_ROW`) and the column's tile `n` (to `B_ROW`),
/// both unpacked before the math takes it; with `prior`, a first input before them, the
/// accumulator at that address ([`products_prior`]'s program, which is `inputs[0]`). The
/// accumulator goes to `pack_at`: the output's slot after the last chunk (`finish` run first),
/// the next chunk's prior slot after any other (`finish` empty: the accumulator as it lies),
/// which may be the prior's own slot (the prior is unpacked before the math packs).
/// `inputs` as [`roles_code`](super::roles_code)'s: a first, a middle repeated, a last.
pub fn roles_products(
    layout: &ProductsLayout,
    h: usize,
    prior: Option<u64>,
    tiles: &[[u64; 2]],
    pack_at: u64,
    inputs: &[Vec<Instruction>],
    finish: &[Instruction],
) -> ([Vec<Instruction>; 3], [Vec<crate::code::Loop>; 3]) {
    use super::kernel::B_ROW;
    use crate::code::Loop;
    use crate::datapath::{
        pack_dest_units, pack_tile_from_dst_gpr, tile_base_units, unpack_datums_to_dst_gpr,
        TILE_DATUMS,
    };
    use tt_isa::backend::set_gpr;
    let per = inputs.len();
    assert!(
        per >= 3 && inputs[1..per - 1].iter().all(|p| *p == inputs[1]),
        "a first input, a repeated middle, a last"
    );
    assert!(layout.w_at[h] % 16 == 0 && layout.x_at[h] % 16 == 0);
    let slot = tile_base_units(TILE_SLOT);
    let set = |p: &mut Vec<Instruction>, gpr: u32, v: u32| p.extend(set_gpr(gpr, v).unwrap());
    let s = layout.sems;

    let mut unpack = thread_config();
    unpack.extend(clear_unpacker0_adcs());
    let mut words = ConfigWords::new();
    tile_unpack_config(&mut words, layout.w_at[h]);
    unpack.extend(config_program(&words));
    assert_eq!(
        tiles.len() + prior.is_some() as usize,
        per,
        "an input a tile pair"
    );
    // Each input's two tiles where its chunk's reads landed them (`tensor::sum_products_rows`
    // groups a chunk's reads by channel, so a tile's slot is not its row's): one absolute address
    // a tile, the role unrolled (a few instructions an input).
    let read = |p: &mut Vec<Instruction>, gpr: u32, at: u64, row: u32| {
        // The last unpack done with the register before it moves (as a stepped base waits).
        p.push(backend::wait_for_unpacker0(Before::CONFIG).unwrap());
        p.extend(set_gpr(gpr, tile_base_units(at)).unwrap());
        p.extend(unpack_datums_to_dst_gpr(gpr, None, TILE_DATUMS, row));
    };
    if let Some(prior_at) = prior {
        unpack.extend(sync::take(s.consumed, Before::UNPACKER));
        read(&mut unpack, PRODUCT_PRIOR_GPR, prior_at, A_ROW);
        unpack.extend(sync::post_after(Unit::Unpacker0, s.unpacked));
    }
    for &[w, x] in tiles {
        unpack.extend(sync::take(s.consumed, Before::UNPACKER));
        read(&mut unpack, PRODUCT_W_GPR, w, A_ROW);
        read(&mut unpack, PRODUCT_X_GPR, x, B_ROW);
        unpack.extend(sync::post_after(Unit::Unpacker0, s.unpacked));
    }
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());

    let mut math = vec![state_id()];
    let mut math_loops = Vec::new();
    let compute = |m: &mut Vec<Instruction>, n: usize| {
        m.extend(sync::take(s.unpacked, Before::SFPU));
        if n == 0 {
            m.extend(sync::take(s.packed, Before::SFPU));
        }
        m.extend_from_slice(&inputs[n]);
        m.extend(sync::post_after(Unit::Sfpu, s.consumed));
    };
    compute(&mut math, 0);
    for count in middle_counts(per) {
        let middle = math.len() as u32;
        compute(&mut math, 1);
        math_loops.push(Loop {
            start: middle,
            len: math.len() as u32 - middle,
            count,
        });
    }
    compute(&mut math, per - 1);
    math.extend_from_slice(finish);
    math.extend(sync::post_after(Unit::Sfpu, s.computed));

    let mut pack = vec![state_id()];
    set(&mut pack, PACK_SLOT_GPR, slot);
    set(
        &mut pack,
        OUT_GPR,
        pack_dest_units(pack_at + tt_isa::dm::TILE_DATA) - slot,
    );
    pack.extend(sync::take(s.computed, Before::PACKER));
    pack.extend(pack_tile_from_dst_gpr(
        OUT_GPR,
        Some(PACK_SLOT_GPR),
        OUT_ROW,
    ));
    pack.extend(sync::post_after(Unit::Packer, s.packed));
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());
    let code = [unpack, math, pack];
    let loops = [Vec::new(), math_loops, Vec::new()];
    for t in 0..3 {
        crate::code::check(&loops[t], code[t].len() as u32)
            .unwrap_or_else(|e| panic!("role {t} of a product chunk: {e:?}"));
    }
    (code, loops)
}
