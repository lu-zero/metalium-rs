//! The blocked kernel that holds its outputs in `Dst` subblocks under half-sync, its negative
//! controls, and the switch that turns it on.

use super::block_stream::{
    BlockStreamLayout, A_ROW_GPR, A_ROW_STEP_GPR, B_COL_GPR, B_SLOT_GPR, OUT_GPR, PRIOR_GPR,
    SLOT_GPR, ZERO_GPR,
};
use super::items::{finish_output, out_format};
use super::live_rows::LiveRows;
use super::pair_order::{pair_code, pair_order, PairCode, PairOrder};
use super::prelude::math_prelude;
use super::probes::{one_b_column, skip_reload, with_throttle_override};
use super::retarget::{write_bases, A_BASE_GPR, A_STRIDE_GPR, B_BASE_GPR};
use super::src_route::SrcRoute;
use super::{Fidelity, MatmulSemaphores, Out, TILE_DST_ROWS};
use crate::datapath::config_program;
use crate::loops::Item;
use tt_isa::backend::{self, Before, ConfigWords};
use tt_isa::cfg::generated::{thcon, thread};
use tt_isa::isa::generated::encode;
use tt_isa::isa::Instruction;
use tt_isa::sync::{self, Unit};

/// GPRs the subblocked kernel ([`block_stream_kernel_subblocked`]) adds: column 0 of `B`'s rows,
/// and for each of a row plan's (at most two) subblock widths `w`, `w` slots of `B` (one subblock
/// to the next) and the step from a subblock's last `B` tile of one `K` step to its first of the
/// next. The pack role's `Dst` rows, one a tile of a section.
const B_COL0_GPR: u32 = 44;
const B_WIDTH_GPR: [u32; 2] = [45, 46];
const B_KSTEP_GPR: [u32; 2] = [47, 48];
/// A `B` by column ([`BlockStreamLayout::b_by_column`]): the subblock's first column at the
/// current `K` tile, which the next `K` tile's base is a slot past. Its other columns are a column
/// further each, so no step from the last back to the first is negative.
const B_KROW_GPR: u32 = 49;
const PACK_ROW_GPR: u32 = 50;
/// The unpack role's steps over a stacked `A` ([`BlockStreamLayout::a_offset`]) beside
/// [`A_STRIDE_GPR`], one tile to the next in a face: to the tile's other pair of faces, and to the
/// next tile of the stack.
const A_FACES_GPR: u32 = 51;
const A_TILE_GPR: u32 = 52;

/// A negative control of the subblocked kernel (`step246_dst_subblocks`), process-wide and set
/// before any product's programs are built: the program caches key on it. Each makes the products
/// wrong; the gates watch them fail.
#[doc(hidden)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DstMutation {
    /// The kernel as built.
    None,
    /// Each subblock clears all of `Dst` (`ZEROACC` mode 3), the half the packer drains too.
    ClearBoth,
    /// Section 1's tiles start one tile into section 0's, so consecutive subblocks overlap.
    Overlap,
}

static DST_MUTATION: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[doc(hidden)]
pub fn probe_dst_mutation(m: DstMutation) {
    let v = match m {
        DstMutation::None => 0,
        DstMutation::ClearBoth => 1,
        DstMutation::Overlap => 2,
    };
    DST_MUTATION.store(v, std::sync::atomic::Ordering::Relaxed);
}

pub(super) fn dst_mutation() -> DstMutation {
    #[cfg(test)]
    if let Some(m) = MUTATION_HERE.get() {
        return m;
    }
    match DST_MUTATION.load(std::sync::atomic::Ordering::Relaxed) {
        1 => DstMutation::ClearBoth,
        2 => DstMutation::Overlap,
        _ => DstMutation::None,
    }
}

#[cfg(test)]
thread_local! {
    /// A host test's own [`probe_dst_mutation`], on its own thread.
    pub(crate) static MUTATION_HERE: std::cell::Cell<Option<DstMutation>> = const { std::cell::Cell::new(None) };
}

/// [`block_stream_kernel_looped`] with its outputs held in `Dst` subblocks under half-sync
/// (`docs/learnings/dataflow-compiler.md`, H2; [`crate::tile_op::dst`]): each block row is cut into
/// `plan`'s subblocks of `w` <= 4 output tiles; the math role accumulates a subblock in one half of
/// `Dst` while the pack role drains the one before from the other (`ready`/`free` start at `(0,
/// 2)`, the run's `init` says so: [`subblock_init`]); each `K` step unpacks `A`'s tile into `SrcB`
/// once and holds it across the subblock's `w` tiles of `B`, which pass through `SrcA`. Each
/// output takes its pairs in ascending `K`, each pair's `MVMUL`s the tiles order's, at its tile's
/// rows (`DEST_TARGET_REG_CFG_MATH_Offset`), so its bits are [`block_stream_kernel_looped`]'s.
///
/// A first chunk's half is cleared tile by tile in sixteen-row blocks (`ZEROACC` mode 1, as
/// `matrix_eltwise` clears an FP32 half; never one-row, divergence rows 51-52). A continuing chunk
/// reloads each tile's prior at its rows instead, every row of them, once the math role has handed
/// the half over (`cleared`; never under running `MVMUL`s, which silicon refuses:
/// `silicon-operating-notes.md`), switching only the `Config` words the reload changes
/// ([`reload_switch`]). The pack role packs each tile from its rows
/// (`DEST_TARGET_REG_CFG_PACK_SEC0_Offset`). The roles' programs repeat one period of block rows
/// ([`crate::tile_op::dst::RowPlan::rows_a_period`]). `None` for a pair order that is not the tiles
/// order, or where the loops do not fit the runner's header.
#[allow(clippy::too_many_arguments)]
pub(crate) fn block_stream_kernel_subblocked(
    layout: &BlockStreamLayout,
    c: usize,
    [rows, count, cols]: [usize; 3],
    route: SrcRoute,
    fidelity: Fidelity,
    b_transposed: bool,
    live: LiveRows,
    plan: &crate::tile_op::dst::RowPlan,
    out: Out,
) -> Option<crate::code::LoopedRoles> {
    use crate::code::Loop;
    use crate::datapath::{pack_dest_units, tile_base_units as units};
    use tt_isa::dm::{TILE_DATA, TILE_SLOT};
    assert_eq!(plan.cols(), cols, "a row plan of the block's columns");
    let fmts = route.src_formats();
    if pair_order().resolve(fmts) != PairOrder::Tiles {
        return None;
    }
    let mutation = dst_mutation();
    let dst = plan.plan;
    // A tile's first `Dst` row in a section.
    let row_of = |section: usize, t: usize| match (mutation, section) {
        (DstMutation::Overlap, 1) => dst.row(0, t) + crate::tile_op::dst::TILE_ROWS,
        _ => dst.row(section, t),
    };
    let h = c % 2;
    let continuing = c > 0;
    let (a_at, b_at) = (layout.a_at[h], layout.b_at[h]);
    let slot = units(TILE_SLOT);
    let set =
        |p: &mut Vec<Instruction>, gpr: u32, v: u32| p.extend(backend::set_gpr(gpr, v).unwrap());
    let lowered = |items: Vec<Item>| crate::loops::lower_with(&items, false).words;
    let PairCode {
        prelude,
        words,
        ub,
        pair_math,
        math_mods,
        adc,
    } = pair_code((a_at, b_at), fmts, fidelity, b_transposed, live);
    // The tiles order's two unpacks: `A` (in0) into `SrcB` by unpacker 1, `B` into `SrcA`.
    let by = |u: u32| {
        let found: Vec<Instruction> = ub
            .iter()
            .copied()
            .filter(|i| i.operand("WhichUnpacker") == Some(u))
            .collect();
        assert_eq!(
            found.len(),
            1,
            "the tiles order unpacks each operand once a pair"
        );
        found[0]
    };
    let (unpack_a_tile, unpack_b_tile) = (by(1), by(0));
    assert_eq!(ub.len(), 2, "the tiles order's pair is its two unpacks");
    // The pair on the math role: the reset, the unit for each `k'`, the release. A subblock's
    // tiles but its last hand back `SrcA` only: `A`'s tile stays for the next.
    let [Item::I(reset), unit @ Item::Repeat { .. }, Item::I(release_both)] = pair_math.as_slice()
    else {
        panic!("the tiles order's pair is a reset, its unit and a release")
    };
    let (release_a, _) = tt_isa::matrix::Banks::after_reset()
        .unpack_a(encode::UnpacrRegular::ZERO)
        .and_then(|(_, b)| b.release_a())
        .unwrap();
    let widths: Vec<usize> = {
        let mut w: Vec<usize> = plan.subblocks.iter().map(|s| s.w).collect();
        w.sort_unstable_by(|a, b| b.cmp(a));
        w.dedup();
        w
    };
    assert!(
        widths.len() <= 2,
        "a balanced row plan has at most two widths"
    );
    let width_index = |w: usize| widths.iter().position(|&x| x == w).unwrap();
    let period = plan.rows_a_period();
    let periods = rows / period;
    let tail = rows % period;

    // Unpack.
    let mut unpack = prelude;
    // `A`'s step past each of a chunk's tiles: its GPR.
    let a_step = |q: usize| match layout.a_stacked {
        Some([rows, before]) if (before + q + 1) * rows % 32 == 0 => A_TILE_GPR,
        Some([rows, before]) if (before + q + 1) * rows % 16 == 0 => A_FACES_GPR,
        _ => A_STRIDE_GPR,
    };
    let a_steps: std::collections::BTreeMap<u32, u64> = (0..count)
        .map(|q| (a_step(q), layout.a_offset(q + 1) - layout.a_offset(q)))
        .collect();
    for (&gpr, &bytes) in &a_steps {
        set(&mut unpack, gpr, units(bytes));
    }
    // `B`'s column step, in slots ([`BlockStreamLayout::b_index`]): a subblock's columns are
    // that far apart, a subblock `w` of them; its next `K` tile is a slot past the current one's
    // first column (by column, from [`B_KROW_GPR`]) or a row less its `w - 1` columns past its
    // last (by row).
    let by_column = layout.b_by_column;
    let col = if by_column { count as u64 } else { 1 };
    set(&mut unpack, SLOT_GPR, slot);
    set(&mut unpack, B_SLOT_GPR, units(col * layout.slots.b));
    set(&mut unpack, ZERO_GPR, 0);
    set(&mut unpack, B_COL0_GPR, fmts.b_base(b_at));
    for (x, &w) in widths.iter().enumerate() {
        set(
            &mut unpack,
            B_WIDTH_GPR[x],
            units(w as u64 * col * layout.slots.b),
        );
        let kstep = if by_column { 1 } else { (cols - w + 1) as u64 };
        set(&mut unpack, B_KSTEP_GPR[x], units(kstep * layout.slots.b));
    }
    let a_row_step = units(count as u64 * layout.slots.a);
    set(&mut unpack, A_ROW_STEP_GPR, a_row_step);
    let a_first = a_at + layout.a_offset(0);
    // `ADDDMAREG` adds modulo 2^32, so a step longer than `A`'s own address comes out right.
    let a_row = fmts.a_base(a_first).wrapping_sub(a_row_step);
    set(&mut unpack, A_ROW_GPR, a_row);
    let prior0 = layout.out_slot(1 - h, cols, 0, 0);
    if continuing {
        set(&mut unpack, PRIOR_GPR, units(prior0) - slot);
    }
    let (to_dst, to_src) = reload_switch(&words, prior0);
    let unpack_row = |r: usize| -> Vec<Instruction> {
        let mut p = vec![
            encode::adddmareg(A_ROW_GPR, A_ROW_STEP_GPR, A_ROW_GPR).unwrap(),
            encode::adddmareg(B_COL_GPR, ZERO_GPR, B_COL0_GPR).unwrap(),
        ];
        for (_, sb, section) in plan.row(r) {
            let (w, x) = (sb.w, width_index(sb.w));
            if continuing && skip_reload() {
                p.extend(sync::take(layout.cleared, Before::UNPACKER));
                p.extend(sync::post_after(Unit::Unpacker0, layout.loaded));
            } else if continuing {
                p.extend(sync::take(layout.cleared, Before::UNPACKER));
                // Only what differs between the `Src` path and the `Dst` one is written, each way
                // ([`reload_switch`]).
                p.push(src_set_ovrd(false));
                p.extend(crate::datapath::clear_unpacker0_adcs());
                p.extend(config_program(&to_dst));
                for t in 0..w {
                    p.extend(crate::datapath::unpack_datums_to_dst_gpr(
                        PRIOR_GPR,
                        Some(SLOT_GPR),
                        crate::datapath::TILE_DATUMS,
                        row_of(section, t),
                    ));
                }
                p.extend(sync::post_after(Unit::Unpacker0, layout.loaded));
                p.push(src_set_ovrd(true));
                p.extend(crate::datapath::clear_unpacker0_adcs());
                p.extend(config_program(&to_src));
                p.extend(adc.iter().copied());
            }
            // The subblock's first pair: `A`'s row, `B`'s first column; then the next subblock's.
            p.push(backend::wait_for_unpacker0(Before::CONFIG).unwrap());
            p.push(backend::wait_for_unpacker1(Before::CONFIG).unwrap());
            p.push(encode::adddmareg(A_BASE_GPR, ZERO_GPR, A_ROW_GPR).unwrap());
            p.push(encode::adddmareg(B_BASE_GPR, ZERO_GPR, B_COL_GPR).unwrap());
            if by_column {
                p.push(encode::adddmareg(B_KROW_GPR, ZERO_GPR, B_COL_GPR).unwrap());
            }
            p.push(crate::datapath::gpr_settled());
            p.extend(write_bases());
            p.push(encode::adddmareg(B_COL_GPR, B_WIDTH_GPR[x], B_COL_GPR).unwrap());
            // One `K` step: `A`'s tile, then `B`'s `w`, `B`'s base a slot on between them; then
            // both bases on to the next step.
            let mut step = vec![Item::I(unpack_a_tile)];
            for t in 0..w {
                step.push(Item::I(unpack_b_tile));
                if t + 1 < w && !one_b_column() {
                    step.extend(
                        [
                            backend::wait_for_unpacker0(Before::CONFIG).unwrap(),
                            encode::adddmareg(B_BASE_GPR, B_SLOT_GPR, B_BASE_GPR).unwrap(),
                            // The `WRCFG` reads the sum, not the GPR's old value (card 0,
                            // `step246`, 1793338787: the next tile unpacked from this one's base).
                            crate::datapath::gpr_settled(),
                            backend::write_word(
                                B_BASE_GPR,
                                thcon::THCON_SEC0_REG3_Base_address.addr32(),
                            )
                            .unwrap(),
                            tt_isa::sfpu::nop(),
                            backend::stallwait(
                                backend::block::UNPACKER | backend::block::CONFIG,
                                backend::cond::CONFIG_BUSY,
                            )
                            .unwrap(),
                        ]
                        .map(Item::I),
                    );
                }
            }
            step.extend(
                [
                    backend::wait_for_unpacker0(Before::CONFIG).unwrap(),
                    backend::wait_for_unpacker1(Before::CONFIG).unwrap(),
                ]
                .map(Item::I),
            );
            // Where `A`'s step goes.
            let a_at = step.len();
            // By column, both read the `K` row's first column: neither waits on the other's sum.
            step.extend(
                match by_column {
                    true => vec![
                        encode::adddmareg(B_BASE_GPR, B_KSTEP_GPR[x], B_KROW_GPR).unwrap(),
                        encode::adddmareg(B_KROW_GPR, B_KSTEP_GPR[x], B_KROW_GPR).unwrap(),
                    ],
                    false => {
                        vec![encode::adddmareg(B_BASE_GPR, B_KSTEP_GPR[x], B_BASE_GPR).unwrap()]
                    }
                }
                .into_iter()
                .map(Item::I),
            );
            step.push(Item::I(crate::datapath::gpr_settled()));
            step.extend(write_bases().map(Item::I));
            let by = |q: usize| encode::adddmareg(A_BASE_GPR, a_step(q), A_BASE_GPR).unwrap();
            p.extend(lowered(match layout.a_stacked {
                // The step that differs right after `A`'s own unpack, which has waited for the
                // last write of its base: the rest is one body, recorded once.
                Some(_) => {
                    let rest = Item::unrolled(&step[1..]);
                    (0..count)
                        .flat_map(|q| {
                            let rest = Item::Shared {
                                key: 0,
                                body: rest.clone(),
                            };
                            [step[0].clone(), Item::I(by(q)), rest]
                        })
                        .collect()
                }
                None => {
                    step.insert(a_at, Item::I(by(0)));
                    vec![Item::Repeat {
                        times: count as u32,
                        body: step,
                    }]
                }
            }));
        }
        p
    };
    let mut unpack_loops = Vec::new();
    let start = unpack.len() as u32;
    for r in 0..period {
        unpack.extend(unpack_row(r));
    }
    if periods > 1 {
        unpack_loops.push(Loop {
            start,
            len: unpack.len() as u32 - start,
            count: periods as u32,
        });
    }
    if periods == 0 {
        unpack.truncate(start as usize);
    }
    for r in 0..tail {
        unpack.extend(unpack_row(r));
    }
    unpack.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());
    unpack.push(backend::wait_for_unpacker1(Before::EVERYTHING).unwrap());

    // Math.
    let offset = |row: u32| {
        crate::datapath::thread_entry(
            tt_isa::cfg::generated::thread::DEST_TARGET_REG_CFG_MATH_Offset,
            row as u16,
        )
    };
    let mut math = math_prelude();
    math.extend(math_mods);
    // A period's subblocks lowered together: the tiles order's unit is recorded once a period and
    // replayed for every pair after.
    let math_rows = |rows: std::ops::Range<usize>| -> Vec<Instruction> {
        let mut p: Vec<Item> = Vec::new();
        let i = |v: &mut Vec<Item>, ins: &[Instruction]| v.extend(ins.iter().copied().map(Item::I));
        for r in rows {
            for (_, sb, section) in plan.row(r) {
                let w = sb.w;
                i(&mut p, &sync::take(layout.sems.free, Before::MATRIX));
                if mutation == DstMutation::ClearBoth {
                    i(&mut p, &[encode::zeroacc(3, 0, 0, 0).unwrap()]);
                } else if !continuing {
                    // Each tile's 64 FP32 rows, eight at a time: sixteen 16-bit rows a `ZEROACC`.
                    // A continuing chunk's reload writes every row of its tiles instead.
                    for t in 0..w {
                        let first = row_of(section, t);
                        for q in 0..dst_tile_blocks() {
                            i(&mut p, &[encode::zeroacc(1, 0, 0, first / 8 + q).unwrap()]);
                        }
                    }
                }
                // A continuing chunk's priors: the unpack role reloads the cleared section, and
                // the math role waits for them.
                // A continuing chunk's priors: the unpack role reloads the section the math role
                // cleared, while no `MVMUL` runs: an `UnpackToDst` under another subblock's
                // `MVMUL`s gave wrong products on silicon (`silicon-operating-notes.md`).
                if continuing {
                    i(&mut p, &sync::post_after(Unit::Matrix, layout.cleared));
                    i(&mut p, &sync::take(layout.loaded, Before::MATRIX));
                }
                let mut step = Vec::new();
                for t in 0..w {
                    step.push(Item::I(offset(row_of(section, t))));
                    step.push(Item::I(*reset));
                    step.push(unit.clone());
                    step.push(Item::I(if t + 1 < w { release_a } else { *release_both }));
                }
                p.push(Item::Repeat {
                    times: count as u32,
                    body: step,
                });
                if out.quantized() {
                    // From row 0 of `Dst`: the tiles' rows are the quantize's own addresses.
                    i(
                        &mut p,
                        &[
                            backend::wait_for_matrix(Before::EVERYTHING).unwrap(),
                            offset(0),
                        ],
                    );
                }
                let rows: Vec<u32> = (0..w).map(|t| row_of(section, t)).collect();
                p.extend(finish_output(out, &rows, live, layout.sems.ready));
            }
        }
        lowered(p)
    };
    let mut math_loops = Vec::new();
    let start = math.len() as u32;
    if periods > 0 {
        math.extend(math_rows(0..period));
    }
    if periods > 1 {
        math_loops.push(Loop {
            start,
            len: math.len() as u32 - start,
            count: periods as u32,
        });
    }
    math.extend(math_rows(0..tail));
    // Later programs on this thread take `Dst` from row 0.
    math.push(backend::wait_for_matrix(Before::EVERYTHING).unwrap());
    math.push(offset(0));

    // Pack: the whole configuration once, then each output's destination and `Dst` rows.
    let out0 = layout.out_slot(h, cols, 0, 0) + TILE_DATA;
    let mut pw = ConfigWords::new();
    crate::datapath::pack_config(&mut pw, out0);
    with_throttle_override(&mut pw);
    pw.set(thcon::THCON_SEC0_REG1_Out_data_format, out_format(out))
        .unwrap();
    let mut pack = config_program(&pw);
    set(&mut pack, SLOT_GPR, slot);
    set(&mut pack, OUT_GPR, pack_dest_units(out0) - slot);
    let offset_word = tt_isa::cfg::generated::global::DEST_TARGET_REG_CFG_PACK_SEC0_Offset;
    let row_word = |row: u32| {
        let mut w = pw;
        w.set(offset_word, row).unwrap();
        w.words()
            .iter()
            .find(|&&(a, _)| a == offset_word.addr32())
            .expect("pack_config writes the offset's word")
            .1
    };
    let mut pack_rows = Vec::new();
    for section in 0..dst.sections() as usize {
        for t in 0..dst.capacity() {
            pack_rows.push(row_of(section, t));
        }
    }
    pack_rows.sort_unstable();
    pack_rows.dedup();
    assert!(pack_rows.len() <= 8);
    for (k, &row) in pack_rows.iter().enumerate() {
        set(&mut pack, PACK_ROW_GPR + k as u32, row_word(row));
    }
    let row_gpr =
        |row: u32| PACK_ROW_GPR + pack_rows.iter().position(|&r| r == row).unwrap() as u32;
    let pack_row = |r: usize| -> Vec<Instruction> {
        let mut p = Vec::new();
        for (_, sb, section) in plan.row(r) {
            p.extend(sync::take(layout.sems.ready, Before::PACKER));
            for t in 0..sb.w {
                p.push(backend::wait_for_packer(Before::CONFIG).unwrap());
                p.push(encode::adddmareg(OUT_GPR, SLOT_GPR, OUT_GPR).unwrap());
                p.push(crate::datapath::gpr_settled());
                p.push(
                    backend::write_word(
                        OUT_GPR,
                        tt_isa::cfg::generated::thcon::THCON_SEC0_REG1_L1_Dest_addr.addr32(),
                    )
                    .unwrap(),
                );
                p.push(
                    backend::write_word(row_gpr(row_of(section, t)), offset_word.addr32()).unwrap(),
                );
                p.push(tt_isa::sfpu::nop());
                p.push(
                    backend::stallwait(
                        backend::block::PACKER | backend::block::CONFIG,
                        backend::cond::CONFIG_BUSY,
                    )
                    .unwrap(),
                );
                p.extend(lowered(crate::datapath::pack_rows_items(TILE_DST_ROWS)));
            }
            p.extend(sync::post_after(Unit::Packer, layout.sems.free));
        }
        p
    };
    let mut pack_loops = Vec::new();
    let start = pack.len() as u32;
    for r in 0..period {
        pack.extend(pack_row(r));
    }
    if periods > 1 {
        pack_loops.push(Loop {
            start,
            len: pack.len() as u32 - start,
            count: periods as u32,
        });
    }
    if periods == 0 {
        pack.truncate(start as usize);
    }
    for r in 0..tail {
        pack.extend(pack_row(r));
    }
    // Later packs read `Dst` from row 0 (as `pack_config` writes it).
    pack.push(backend::wait_for_packer(Before::CONFIG).unwrap());
    set(&mut pack, PACK_ROW_GPR, row_word(0));
    pack.push(crate::datapath::gpr_settled());
    pack.push(backend::write_word(PACK_ROW_GPR, offset_word.addr32()).unwrap());
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());

    let code = [unpack, math, pack];
    let loops = [unpack_loops, math_loops, pack_loops];
    // Where a role's program does not fit its slot or the program cache, the looped kernel runs.
    let fits = (0..3).all(|t| {
        crate::code::Code {
            ins: code[t].clone(),
            loops: loops[t].clone(),
        }
        .stored()
        .is_ok_and(|(words, _)| {
            words.len() <= tt_isa::mailbox::PROGRAM_MAX as usize
                && crate::program_cache::admitted(words.len())
        })
    });
    fits.then_some((code, loops))
}

/// The `Config` words a reload changes and changes back, as two minimal programs' words: `to_dst`,
/// [`datapath::tile_unpack_config`]'s words for a prior at `prior` that the `Src` path's `words`
/// do not already hold; `to_src`, `words`' own values of every word the reload touched (those,
/// unpacker 0's base and its `Dst` context address) where they differ. Every other word keeps the
/// `Src` path's value throughout, so the unpacker sees what a whole rewrite each way gave it, at a
/// fraction of the words.
///
/// [`datapath::tile_unpack_config`]: crate::datapath::tile_unpack_config
pub(crate) fn reload_switch(words: &ConfigWords, prior: u64) -> (ConfigWords, ConfigWords) {
    let mut prior_words = ConfigWords::new();
    crate::datapath::tile_unpack_config(&mut prior_words, prior);
    let value = |w: &ConfigWords, a: u16| w.words().iter().find(|&&(x, _)| x == a).map(|&(_, v)| v);
    let mut to_dst = ConfigWords::new();
    for &(a, v) in prior_words.words() {
        if value(words, a) != Some(v) {
            to_dst.seed(a, v).expect("as many words as the prior's");
        }
    }
    // Written past `to_dst` by each tile's reload (`datapath::unpack_datums_to_dst_gpr`).
    let rewritten = [
        thcon::THCON_SEC0_REG3_Base_address.addr32(),
        thcon::THCON_SEC0_REG5_Dest_cntx0_address.addr32(),
    ];
    let mut to_src = ConfigWords::new();
    for &(a, v) in words.words() {
        let prior_v = value(&prior_words, a);
        if rewritten.contains(&a) || prior_v.is_some_and(|p| p != v) {
            to_src.seed(a, v).expect("as many words as the Src path's");
        }
    }
    (to_dst, to_src)
}

/// The one `ThreadConfig` entry the `Src` path and the `Dst` path set differently
/// ([`datapath::src_thread_config`], [`datapath::thread_config`]): `SRCA_SET_SetOvrdWithAddr`, set
/// for `Src` and clear for `UnpackToDst`.
///
/// [`datapath::src_thread_config`]: crate::datapath::src_thread_config
/// [`datapath::thread_config`]: crate::datapath::thread_config
pub(crate) fn src_set_ovrd(on: bool) -> Instruction {
    crate::datapath::thread_entry(thread::SRCA_SET_SetOvrdWithAddr, u16::from(on))
}

/// `ZEROACC` sixteen-row blocks an FP32 tile's 64 rows take (eight FP32 rows each).
pub(crate) const fn dst_tile_blocks() -> u32 {
    TILE_DST_ROWS / 8
}

/// The semaphores' starting values for a run of the subblocked kernel: `init` with `free` at the
/// plan's sections (two, half-sync) instead of one.
pub(crate) fn subblock_init(
    init: &[crate::runtime::SemaphoreInit],
    sems: MatmulSemaphores,
    plan: crate::tile_op::dst::DstPlan,
) -> Vec<crate::runtime::SemaphoreInit> {
    let mut found = false;
    let out = init
        .iter()
        .map(|&(s, v, m)| {
            if s == sems.free {
                found = true;
                (s, plan.sections(), m)
            } else {
                (s, v, m)
            }
        })
        .collect();
    assert!(found, "the run initialises its free semaphore");
    out
}

/// Chunk programs handed out subblocked in this process ([`block_stream_programs`], built or
/// cached), so a gate can tell the subblocked kernel ran rather than the one-tile kernel it falls
/// back to.
pub(super) static SUBBLOCKED_BUILT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[doc(hidden)]
pub fn subblocked_built() -> usize {
    SUBBLOCKED_BUILT.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether blocked products hold their outputs in `Dst` subblocks under half-sync
/// ([`block_stream_kernel_subblocked`]): `TT_DST_SUBBLOCKS` (`0` off), else [`set_dst_subblocks`].
static DST_SUBBLOCKS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(u8::MAX);

/// Turn the subblocked kernel on or off, process-wide. The program caches key on it.
pub fn set_dst_subblocks(on: bool) {
    DST_SUBBLOCKS.store(u8::from(on), std::sync::atomic::Ordering::Relaxed);
}

/// Whether blocked products are built subblocked ([`set_dst_subblocks`], else `TT_DST_SUBBLOCKS`,
/// on when unset).
pub fn dst_subblocks() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    #[cfg(test)]
    if let Some(on) = SUBBLOCKS_HERE.get() {
        return on;
    }
    match DST_SUBBLOCKS.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = !matches!(std::env::var("TT_DST_SUBBLOCKS").as_deref(), Ok("0"));
            DST_SUBBLOCKS.store(u8::from(on), Relaxed);
            on
        }
    }
}

#[cfg(test)]
thread_local! {
    /// A host test's own [`set_dst_subblocks`], on its own thread.
    pub(crate) static SUBBLOCKS_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The row plan a blocked product of `cols` output tiles a block row runs, when
/// [`dst_subblocks`] has them on: half-sync, the fewest even subblocks.
pub(crate) fn dst_row_plan(cols: usize) -> Option<crate::tile_op::dst::RowPlan> {
    dst_subblocks()
        .then(|| crate::tile_op::dst::RowPlan::choose(cols, crate::tile_op::dst::DstPlan::HALF))
}
