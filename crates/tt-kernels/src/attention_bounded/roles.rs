//! The roles of one block's kernel, and the element-wise kernels between them.

use std::sync::Arc;

use tt_isa::backend::{self, Before, ConfigWords};
use tt_isa::cfg::generated::thcon;
use tt_isa::dm::{TILE_DATA, TILE_SLOT};
use tt_isa::isa::generated::encode;
use tt_isa::isa::Instruction;
use tt_isa::sync::{self, Unit};

use super::exp::{exp_constants, exp_rows, ExpOn};
use super::shape::Slots;
use super::{error, Bias};
use crate::code::{Loop, LoopedRoles};
use crate::datapath::{pack_dest_units, tile_base_units as units};
use crate::loops::Item;
use crate::matmul::{self, Fidelity, LiveRows, SrcRoute};
use crate::sfpu::ops::{code_for_rows, Broadcast};
use crate::sfpu::{kernel as sk, Program};
use crate::tensor::{Result, Step};
use crate::tile_op::dst::DstPlan;

const SLOT: u32 = 28;
const A_ROW: u32 = 29;
const A_ROW_STEP: u32 = 30;
const O_PRIOR: u32 = 40;
const L_PRIOR: u32 = 42;
const FIXED: u32 = 44;
/// The pack role's.
const OUT: u32 = 40;
const OUT_L: u32 = 41;
const PACK_ROW: u32 = 50;

/// `n` tiles cut into subblocks of as many as a `Dst` section holds, the last the rest.
fn subblocks(n: usize) -> Vec<usize> {
    let most = DstPlan::HALF.capacity();
    (0..n).step_by(most).map(|at| most.min(n - at)).collect()
}

/// `body(item, section of its first subblock)` for `g` items of `each` subblocks, the sections in turn:
/// one item's words repeated, or two's where an item's subblocks are odd.
fn items(
    g: usize,
    each: usize,
    code: &mut Vec<Instruction>,
    loops: &mut Vec<Loop>,
    mut body: impl FnMut(&mut Vec<Instruction>, usize),
) {
    let period = 1 + each % 2;
    let start = code.len();
    if g >= period {
        (0..period).for_each(|i| body(code, i * each % 2));
        if g / period > 1 {
            loops.push(Loop {
                start: start as u32,
                len: (code.len() - start) as u32,
                count: (g / period) as u32,
            });
        }
    }
    (0..g % period).for_each(|i| body(code, i * each % 2));
}

/// The roles of one block whose keys and values lie in half `half`: see [`super`]'s documentation.
/// `first` starts `O` and `L`; a later block continues them.
///
/// `Dst` is handed over by halves (`tile_op::dst`): a subblock of up to four tiles of `P`, or of
/// `O`, accumulates in one while the pack role drains the other, and each step of its products
/// holds the left operand's tile in `SrcB` while the right's pass.
#[allow(clippy::too_many_arguments)]
pub(super) fn block_roles(
    at: &Slots,
    half: usize,
    [g, kt, nt, dvt]: [usize; 4],
    route: SrcRoute,
    fidelity: Fidelity,
    scale: f32,
    first: bool,
    bias: Bias,
    on: ExpOn,
) -> Result<LoopedRoles> {
    let slots = route.slots();
    let fmts = route.src_formats();
    let slot = units(TILE_SLOT);
    let (at_k, at_v) = (at.k[half], at.v[half]);
    let dst = DstPlan::HALF;
    let add = |d: u32, a: u32, b: u32| encode::adddmareg(d, a, b).unwrap();
    let set =
        |p: &mut Vec<Instruction>, gpr: u32, v: u32| p.extend(backend::set_gpr(gpr, v).unwrap());
    let lowered = |items: Vec<Item>| crate::loops::lower_with(&items, false).words;
    let scores = matmul::pair_code((at.q, at_k), fmts, fidelity, true, LiveRows::All);
    let values = matmul::pair_code((at.p, at.ones_b), fmts, fidelity, false, LiveRows::All);
    // Ones have no low bits: one phase is their whole product, on the same address modifiers.
    let ones = matmul::pair_code((at.p, at.ones_b), fmts, Fidelity::Lo, false, LiveRows::All);
    assert_eq!(ones.math_mods, values.math_mods);
    let (keys, columns) = (subblocks(nt), subblocks(dvt));

    // Unpack. Both unpackers' `X` steps a slot, so their counters name the tile:
    // `FirstDatum = (Z YDim + Y) XDim + X`. An unpack latches them as it issues, so the next is aimed
    // with nothing drained and no configuration written. `A`'s row is its base's, its tile `Y`;
    // `B`'s row is `Z`, its tile in the row `Y`, `row` tiles a row.
    let aimed = |from: &tt_isa::backend::ConfigWords, row: usize| {
        let mut words = *from;
        let datums = |slot: u64| (slot / ((slot - TILE_DATA) / 1024)) as u32;
        let of = |x: u32, y: usize, format| {
            tt_isa::tile::TileDescriptor::zeroed()
                .with_x_dim(x)
                .with_y_dim(y as u32)
                .with_is_uncompressed(true)
                .with_in_data_format_raw(format)
        };
        let code = |f: tt_isa::tile::L1Format| f.code().expect("a measured format");
        words
            .set(thcon::THCON_SEC0_REG5_Tile_x_dim_cntx0, datums(slots.b))
            .unwrap();
        for (at, d) in [
            (
                thcon::THCON_SEC0_REG0_TileDescriptor,
                of(datums(slots.b), row, code(fmts.b)),
            ),
            (
                thcon::THCON_SEC1_REG0_TileDescriptor,
                of(datums(slots.a), 1, code(fmts.a)),
            ),
        ] {
            for (i, w) in d.words().iter().enumerate().take(2) {
                words.seed(at.addr32() + i as u16, *w).unwrap();
            }
        }
        let mut changed = tt_isa::backend::ConfigWords::new();
        for (&(a, new), &(b, old)) in words.words().iter().zip(from.words()) {
            assert_eq!(a, b, "a word `pair_code` writes");
            if new != old {
                changed.seed(a, new).unwrap();
            }
        }
        (words, crate::datapath::config_program(&changed))
    };
    let configured = || {
        backend::stallwait(
            backend::block::UNPACKER | backend::block::CONFIG,
            backend::cond::CONFIG_BUSY,
        )
        .unwrap()
    };
    const Y: u32 = 1;
    const Z: u32 = 2;
    // `B`'s next tile: row `z`, tile `y`.
    let aim_b = |p: &mut Vec<Instruction>, z: usize, y: usize| {
        assert!(z < 256 && y < 256, "the input address takes eight bits");
        for (which, v) in [(Z, z), (Y, y)] {
            let to = encode::Setadc::ZERO.u0(1).xyzw(which).new_value(v as u32);
            p.push(to.encode().unwrap());
        }
    };
    let first_a = encode::Setadcxy::ZERO.u1(1).y0(1).encode().unwrap();
    // `A`'s row at the base in `gpr`, once unpacker 1 has read the one before.
    let row_a = |p: &mut Vec<Instruction>, gpr: u32| {
        p.push(backend::wait_for_unpacker1(Before::CONFIG).unwrap());
        p.push(crate::datapath::gpr_settled());
        let base = thcon::THCON_SEC1_REG3_Base_address.addr32();
        p.push(backend::write_word(gpr, base).unwrap());
        p.push(tt_isa::sfpu::nop());
        p.push(configured());
        p.push(first_a);
    };
    let one = encode::UnpacrRegular::ZERO.multi_context_mode(1);
    let (a, _) = tt_isa::matrix::Banks::after_reset()
        .unpack_b(one.ch0_y_inc(1))
        .unwrap();
    let b =
        |by: encode::UnpacrRegular| tt_isa::matrix::Banks::after_reset().unpack_a(by).unwrap().0;
    let (next_row, next_tile) = (b(one.ch0_z_inc(1)), b(one.ch0_y_inc(1)));
    let both = b(one.ch0_z_inc(1).ch0_y_inc(1));
    let back = |rows: bool| {
        use tt_isa::adc::{self, Coordinates, Targets, Xy, Zw, ZwCoordinates};
        let u = Targets::UNPACKER0;
        match rows {
            true => adc::advance_cursor_zw(
                u,
                ZwCoordinates {
                    z0: true,
                    w0: false,
                    z1: false,
                    w1: false,
                },
                Zw::default(),
            ),
            false => adc::advance_cursor(
                u,
                Coordinates {
                    x0: false,
                    y0: true,
                    x1: false,
                    y1: false,
                },
                Xy::default(),
            ),
        }
        .unwrap()
    };
    // `n` steps: `A`'s next tile, then `B`'s `w` from where its counters are, down its rows or along
    // one; the next step's `w` one tile, or one row, on.
    let run = |n: usize, w: usize, down: bool| {
        let within = if down { next_row } else { next_tile };
        let mut body = vec![a];
        body.extend(vec![within; w - 1]);
        body.push(both);
        body.push(back(down));
        lowered(vec![Item::Repeat {
            times: n as u32,
            body: body.into_iter().map(Item::I).collect(),
        }])
    };
    let drained = |p: &mut Vec<Instruction>, before: Before| {
        p.push(backend::wait_for_unpacker0(before).unwrap());
        p.push(backend::wait_for_unpacker1(before).unwrap());
    };
    let mut unpack = scores.prelude;
    let mut unpack_loops = Vec::new();
    unpack.extend(aimed(&scores.words, kt).1);
    set(&mut unpack, SLOT, slot);
    set(&mut unpack, A_ROW_STEP, units(kt as u64 * slots.a));
    set(&mut unpack, A_ROW, units(at.q) - units(kt as u64 * slots.a));
    let e = if bias == Bias::Each { at.eye } else { at.first };
    set(&mut unpack, FIXED, units(e));
    // Key `n`'s `kt` tiles lie together, its unpack transposing each: a strip crosses keys. The
    // bias's tiles follow the last key's.
    items(g, keys.len(), &mut unpack, &mut unpack_loops, |p, _| {
        p.push(add(A_ROW, A_ROW_STEP, A_ROW));
        let mut n = 0;
        for &w in &keys {
            row_a(p, A_ROW);
            aim_b(p, n, 0);
            p.extend(run(kt, w, true));
            if bias != Bias::None {
                row_a(p, FIXED);
                aim_b(p, nt, n);
                p.push(a);
                p.extend(vec![next_tile; w]);
            }
            n += w;
        }
    });
    drained(&mut unpack, Before::EVERYTHING);
    // All of `P` is in L1.
    unpack.extend(sync::take(at.stored, Before::UNPACKER));
    unpack.extend(values.prelude);
    let (value_words, to_values) = aimed(&values.words, dvt);
    unpack.extend(to_values);
    set(&mut unpack, A_ROW_STEP, units(nt as u64 * slots.a));
    set(&mut unpack, A_ROW, units(at.p) - units(nt as u64 * slots.a));
    set(&mut unpack, O_PRIOR, units(at.o) - slot);
    set(&mut unpack, L_PRIOR, units(at.l) - slot);
    // The block's values, in rows from the tile of ones.
    let rows = ((at_v - at.ones_b) / slots.b - 1) as usize / dvt;
    let (to_dst, to_src) = matmul::reload_switch(&value_words, at.o);
    // A later block's partials into the section the math role cleared, while no `MVMUL` runs.
    let reload = |p: &mut Vec<Instruction>, prior: u32, section: usize, w: usize| {
        if first {
            return;
        }
        p.push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());
        p.extend(sync::take(at.cleared, Before::UNPACKER));
        p.push(matmul::src_set_ovrd(false));
        p.extend(crate::datapath::clear_unpacker0_adcs());
        p.extend(crate::datapath::config_program(&to_dst));
        for t in 0..w {
            p.extend(crate::datapath::unpack_datums_to_dst_gpr(
                prior,
                Some(SLOT),
                crate::datapath::TILE_DATUMS,
                dst.row(section, t),
            ));
        }
        p.extend(sync::post_after(Unit::Unpacker0, at.loaded));
        p.push(matmul::src_set_ovrd(true));
        p.extend(crate::datapath::clear_unpacker0_adcs());
        p.extend(crate::datapath::config_program(&to_src));
        p.extend(values.adc.iter().copied());
        p.push(configured());
    };
    let each = columns.len() + 1;
    items(g, each, &mut unpack, &mut unpack_loops, |p, from| {
        p.push(add(A_ROW, A_ROW_STEP, A_ROW));
        row_a(p, A_ROW);
        let mut m = 0;
        for (s, &w) in columns.iter().enumerate() {
            reload(p, O_PRIOR, (from + s) % 2, w);
            aim_b(p, rows, 1 + m);
            p.push(first_a);
            p.extend(run(nt, w, false));
            m += w;
        }
        // The tile of ones, held for every key tile.
        reload(p, L_PRIOR, (from + columns.len()) % 2, 1);
        aim_b(p, 0, 0);
        p.push(first_a);
        p.push(next_tile);
        p.extend(lowered(vec![Item::Repeat {
            times: nt as u32,
            body: vec![Item::I(a)],
        }]));
    });
    drained(&mut unpack, Before::EVERYTHING);
    // Later programs on this thread take their counters from zero.
    for i in [
        encode::Setadcxy::ZERO.u0(1).u1(1).y0(1).encode(),
        encode::Setadczw::ZERO.u0(1).u1(1).z0(1).w0(1).encode(),
    ] {
        unpack.push(i.unwrap());
    }

    // Math.
    let offset = |row: u32| {
        crate::datapath::thread_entry(
            tt_isa::cfg::generated::thread::DEST_TARGET_REG_CFG_MATH_Offset,
            row as u16,
        )
    };
    // `n` steps of a subblock's products: `A`'s tile stays in `SrcB` until its last.
    let (release_a, _) = tt_isa::matrix::Banks::after_reset()
        .unpack_a(encode::UnpacrRegular::ZERO)
        .and_then(|(_, b)| b.release_a())
        .unwrap();
    let steps = |pair: &[Item], section: usize, w: usize, n: usize| {
        let [Item::I(reset), unit @ Item::Repeat { .. }, Item::I(release_both)] = pair else {
            panic!("a pair of whole tiles is a reset, its unit and a release")
        };
        let body = (0..w).flat_map(|t| {
            let last = if t + 1 < w { release_a } else { *release_both };
            [
                Item::I(offset(dst.row(section, t))),
                Item::I(*reset),
                unit.clone(),
                Item::I(last),
            ]
        });
        lowered(vec![Item::Repeat {
            times: n as u32,
            body: body.collect(),
        }])
    };
    // The sums' products: `B`'s tile of ones stays in `SrcA` for every step.
    let (release_b, _) = tt_isa::matrix::Banks::after_reset()
        .unpack_b(encode::UnpacrRegular::ZERO)
        .and_then(|(_, b)| b.release_b())
        .unwrap();
    let sums = |pair: &[Item], section: usize| {
        let [Item::I(reset), unit @ Item::Repeat { .. }, Item::I(release_both)] = pair else {
            panic!("a pair of whole tiles is a reset, its unit and a release")
        };
        let step = |last| [Item::I(*reset), unit.clone(), Item::I(last)];
        let mut all = vec![Item::I(offset(dst.row(section, 0)))];
        if nt > 1 {
            all.push(Item::Repeat {
                times: nt as u32 - 1,
                body: step(release_b).to_vec(),
            });
        }
        all.extend(step(*release_both));
        lowered(all)
    };
    let clear = |p: &mut Vec<Instruction>, section: usize, w: usize| {
        for t in 0..w {
            let block = dst.row(section, t) / 8;
            let blocks = block..block + matmul::dst_tile_blocks();
            p.extend(blocks.map(|b| encode::zeroacc(1, 0, 0, b).unwrap()));
        }
    };
    let mut math_loops = Vec::new();
    let mut math = matmul::math_prelude();
    math.extend(scores.math_mods);
    let constants = {
        let mut p = Program::new();
        exp_constants(&mut p, scale, on);
        p.finish()
    };
    // The exponential of a section's first `w` tiles, in whichever role: its rows are `Dst`'s own.
    let exponential = |p: &mut Vec<Instruction>, section: usize, w: usize| {
        p.push(offset(0));
        for t in 0..w {
            let mut rows = Program::new();
            exp_rows(&mut rows, scale, dst.row(section, t), on);
            let rows = rows.finish_code();
            assert!(rows.loops.is_empty(), "the exponential's rows are replayed");
            p.extend(rows.ins);
        }
    };
    if on == ExpOn::Math {
        math.extend(constants.iter().copied());
    }
    let terms = kt + usize::from(bias != Bias::None);
    items(g, keys.len(), &mut math, &mut math_loops, |p, from| {
        for (s, &w) in keys.iter().enumerate() {
            let section = (from + s) % 2;
            p.extend(sync::take(at.sems.free, Before::MATRIX));
            clear(p, section, w);
            p.extend(steps(&scores.pair_math, section, w, terms));
            if on == ExpOn::Pack {
                p.extend(sync::post_after(Unit::Matrix, at.sems.ready));
                continue;
            }
            p.push(backend::wait_for_matrix(Before::EVERYTHING).unwrap());
            exponential(p, section, w);
            p.extend(sync::post_after(Unit::Sfpu, at.sems.ready));
        }
    });
    // Phase 2's prelude clears `Dst`: only once the last of `P` has left both halves.
    for _ in 0..dst.sections() {
        math.extend(sync::take(at.sems.free, Before::MATRIX));
    }
    math.extend(matmul::math_prelude());
    math.extend(values.math_mods);
    for _ in 0..dst.sections() {
        math.extend(sync::post_after(Unit::Matrix, at.sems.free));
    }
    items(g, each, &mut math, &mut math_loops, |p, from| {
        for (s, w) in columns.iter().copied().chain([1]).enumerate() {
            let section = (from + s) % 2;
            p.extend(sync::take(at.sems.free, Before::MATRIX));
            if first {
                clear(p, section, w);
            } else {
                p.extend(sync::post_after(Unit::Matrix, at.cleared));
                p.extend(sync::take(at.loaded, Before::MATRIX));
            }
            if s < columns.len() {
                p.extend(steps(&values.pair_math, section, w, nt));
            } else {
                p.extend(sums(&ones.pair_math, section));
            }
            p.extend(sync::post_after(Unit::Matrix, at.sems.ready));
        }
    });
    // Later programs on this thread take `Dst` from row 0.
    math.push(backend::wait_for_matrix(Before::EVERYTHING).unwrap());
    math.push(offset(0));

    // Pack: the configuration once, then each tile's destination and `Dst` rows from their GPRs.
    let mut words = ConfigWords::new();
    crate::datapath::pack_config(&mut words, at.p + TILE_DATA);
    let mut pack = crate::datapath::config_program(&words);
    set(&mut pack, SLOT, slot);
    let offset_word = tt_isa::cfg::generated::global::DEST_TARGET_REG_CFG_PACK_SEC0_Offset;
    let row_word = |row: u32| {
        let mut w = words;
        w.set(offset_word, row).unwrap();
        let mut found = w.words().iter().filter(|w| w.0 == offset_word.addr32());
        found
            .next()
            .expect("pack_config writes the offset's word")
            .1
    };
    let row_gpr = |section: usize, t: usize| PACK_ROW + (section * dst.capacity() + t) as u32;
    for section in 0..dst.sections() as usize {
        for t in 0..dst.capacity() {
            let row = dst.row(section, t);
            set(&mut pack, row_gpr(section, t), row_word(row));
        }
    }
    let drain = |p: &mut Vec<Instruction>, out: u32, section: usize, w: usize| {
        for t in 0..w {
            p.push(backend::wait_for_packer(Before::CONFIG).unwrap());
            p.push(add(out, SLOT, out));
            p.push(crate::datapath::gpr_settled());
            let dest = thcon::THCON_SEC0_REG1_L1_Dest_addr.addr32();
            p.push(backend::write_word(out, dest).unwrap());
            p.push(backend::write_word(row_gpr(section, t), offset_word.addr32()).unwrap());
            p.push(tt_isa::sfpu::nop());
            p.push(
                backend::stallwait(
                    backend::block::PACKER | backend::block::CONFIG,
                    backend::cond::CONFIG_BUSY,
                )
                .unwrap(),
            );
            p.extend(lowered(crate::datapath::pack_rows_items(
                crate::datapath::TILE_DST_ROWS,
            )));
        }
        p.extend(sync::post_after(Unit::Packer, at.sems.free));
    };
    let dest = |slot0: u64| pack_dest_units(slot0 + TILE_DATA) - slot;
    if on == ExpOn::Pack {
        pack.extend(constants);
    }
    let mut pack_loops = Vec::new();
    set(&mut pack, OUT, dest(at.p));
    items(g, keys.len(), &mut pack, &mut pack_loops, |p, from| {
        for (s, &w) in keys.iter().enumerate() {
            let section = (from + s) % 2;
            match on {
                ExpOn::Math => p.extend(sync::take(at.sems.ready, Before::PACKER)),
                ExpOn::Pack => {
                    p.extend(sync::take(at.sems.ready, Before::EVERYTHING));
                    exponential(p, section, w);
                    p.push(backend::wait_for_sfpu(Before::EVERYTHING).unwrap());
                }
            }
            drain(p, OUT, section, w);
        }
    });
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());
    pack.extend(sync::post_after(Unit::Packer, at.stored));
    set(&mut pack, OUT, dest(at.o));
    set(&mut pack, OUT_L, dest(at.l));
    items(g, each, &mut pack, &mut pack_loops, |p, from| {
        for (s, w) in columns.iter().copied().chain([1]).enumerate() {
            let out = if s < columns.len() { OUT } else { OUT_L };
            p.extend(sync::take(at.sems.ready, Before::PACKER));
            drain(p, out, (from + s) % 2, w);
        }
    });
    // Later packs read `Dst` from row 0, as does this thread's Vector Unit.
    pack.push(offset(0));
    pack.push(backend::wait_for_packer(Before::CONFIG).unwrap());
    set(&mut pack, PACK_ROW, row_word(0));
    pack.push(crate::datapath::gpr_settled());
    pack.push(backend::write_word(PACK_ROW, offset_word.addr32()).unwrap());
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());

    let code = [unpack, math, pack];
    let loops = [unpack_loops, math_loops, pack_loops];
    for t in 0..3 {
        crate::code::check(&loops[t], code[t].len() as u32).map_err(|e| error(e.to_string()))?;
    }
    Ok((code, loops))
}

/// `out = a (kind) b` over `tiles` tiles, `b` a tile each or, with `per`, one a run of `per`.
pub(super) fn binary(kind: u32, tiles: usize, slots: [u64; 3], per: Option<usize>) -> Result<Step> {
    binary_with(kind, tiles, slots, per, None)
}

/// [`binary`] on `sems`, whose starting values the caller sets, or its own.
pub(super) fn binary_with(
    kind: u32,
    tiles: usize,
    [a, b, out]: [u64; 3],
    per: Option<usize>,
    sems: Option<sk::SfpuSemaphores>,
) -> Result<Step> {
    let (operands, code) = code_for_rows(kind, [0.0; 2], Broadcast::None, 32)
        .ok_or_else(|| error(format!("no program for kind {kind:#x}")))?;
    let planned = sk::plan_layout(tiles, operands).map_err(error)?;
    let layout = sk::Layout {
        tiles,
        a_at: a,
        b_at: Some(b),
        b_once: per.is_some(),
        b_per: per,
        c_at: None,
        out_at: out,
        sems: sems.unwrap_or(planned.sems),
        init: planned.init,
    };
    let (roles, loops) = sk::roles_code(&layout, operands, &code);
    Ok(Step::Kernel {
        roles: Arc::new(roles),
        init: layout.init,
        mop: Box::new([None; 3]),
        loops: Arc::new(loops),
        half: None,
    })
}
