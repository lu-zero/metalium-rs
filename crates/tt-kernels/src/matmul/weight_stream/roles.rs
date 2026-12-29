//! The three role programs of one chunk of a streamed product.

use super::{ROWS, WIDTH};
use crate::code::Loop;
use crate::datapath::{config_program, thread_entry};
use crate::loops::Item;
use crate::matmul::items::{finish_output, out_format, out_tile};
use crate::matmul::pair_order::pair_code;
use crate::matmul::subblocked::{reload_switch, src_set_ovrd};
use crate::matmul::{
    math_prelude, Fidelity, LiveRows, MatmulSemaphores, Out, SrcRoute, TILE_DST_ROWS,
};
use tt_isa::backend::{self, Before, ConfigWords};
use tt_isa::cfg::generated::{alu, thcon, thread};
use tt_isa::dm::TILE_SLOT;
use tt_isa::format::TileFormat;
use tt_isa::isa::generated::encode;
use tt_isa::isa::Instruction;
use tt_isa::sync::{self, Semaphore, Unit};

/// Unpack role: each strip row's `A` tile, each column's `B` tile (bases), and their `K` steps.
const A_GPR: [u32; ROWS] = [28, 29];
const B_GPR: [u32; WIDTH] = [30, 31, 32, 33];
const A_STEP: u32 = 34;
const B_STEP: u32 = 35;
const PARTIAL: u32 = 36;
const SLOT: u32 = 37;
/// Pack role.
const OUT: u32 = 28;
const OUT_STEP: u32 = 29;
const DST: u32 = 30;

/// One chunk of a subblock, as its programs need it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct ChunkCode {
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) count: usize,
    /// The chunk's `A` tile `(0, 0)`: row-major, `laid` tiles a row.
    pub(super) a_at: u64,
    pub(super) b_at: u64,
    /// The `K` tiles the chunk's operands are laid with: `count`, unless [`Probe::cut`].
    pub(super) laid: usize,
    /// `B`'s tiles in the chunk by column (`laid` a column), else by row.
    pub(super) b_by_column: bool,
    /// The roles' setup written: not where [`Probe::no_setup`] leaves the last kernel's.
    pub(super) setup: bool,
    /// The subblock's first chunk: `Dst` cleared, or loaded with the partial at this address.
    pub(super) first: Option<Option<u64>>,
    /// Its last: packed as this at this address.
    pub(super) last: Option<(Out, u64)>,
}

pub(super) struct Sems {
    pub(super) pack: MatmulSemaphores,
    pub(super) cleared: Semaphore,
    pub(super) loaded: Semaphore,
}

/// `Dst`'s first row of a subblock's tile `(r, t)`.
fn row_of(r: usize, t: usize) -> u32 {
    ((r * WIDTH + t) as u32) * TILE_DST_ROWS
}

/// The columns of a strip row in the order a `K` step takes them: there, then back.
pub(super) fn columns(r: usize, cols: usize) -> Vec<usize> {
    if r % 2 == 0 {
        (0..cols).collect()
    } else {
        (0..cols).rev().collect()
    }
}

/// `step` `times` over, its own loops lowered: a step written out first (which records what it
/// replays) and the rest one loop of the runner's.
fn repeated(code: &mut crate::code::Code, step: Vec<Item>, times: usize) {
    let words = |n: usize| {
        let items: Vec<Item> = (0..n).flat_map(|_| step.iter().cloned()).collect();
        crate::loops::lower_with(&items, false).words
    };
    let one = words(1);
    if times <= 2 {
        code.ins.extend(words(times));
        return;
    }
    let two = words(2);
    let rest = two
        .strip_prefix(&one[..])
        .expect("a step's own words first");
    code.ins.extend(&one);
    let start = code.ins.len() as u32;
    code.ins.extend(rest);
    code.loops.push(Loop {
        start,
        len: rest.len() as u32,
        count: times as u32 - 1,
    });
}

pub(super) fn chunk_roles(
    c: &ChunkCode,
    sems: &Sems,
    route: SrcRoute,
    fidelity: Fidelity,
) -> crate::code::LoopedRoles {
    use crate::datapath::{pack_dest_units, tile_base_units as units};
    let slots = route.slots();
    let live = LiveRows::All;
    let fmts = route.src_formats();
    let pair = pair_code((c.a_at, c.b_at), fmts, fidelity, false, live);
    let by = |u: u32| {
        *pair
            .ub
            .iter()
            .find(|i| i.operand("WhichUnpacker") == Some(u))
            .expect("the tiles order's pair is its two unpacks")
    };
    assert_eq!(
        pair.ub.len(),
        2,
        "the tiles order's pair is its two unpacks"
    );
    let (unpack_a, unpack_b) = (by(1), by(0));
    let set =
        |p: &mut Vec<Instruction>, gpr: u32, v: u32| p.extend(backend::set_gpr(gpr, v).unwrap());
    let (sec_a, sec_b) = (
        thcon::THCON_SEC1_REG3_Base_address.addr32(),
        thcon::THCON_SEC0_REG3_Base_address.addr32(),
    );
    let stall = || {
        [
            tt_isa::sfpu::nop(),
            backend::stallwait(
                backend::block::UNPACKER | backend::block::CONFIG,
                backend::cond::CONFIG_BUSY,
            )
            .unwrap(),
        ]
    };

    // Unpack.
    let setup = |words: Vec<Instruction>| if c.setup { words } else { Vec::new() };
    let mut unpack = crate::code::Code::plain(setup(pair.prelude));
    let p = &mut unpack.ins;
    for (r, &gpr) in A_GPR[..c.rows].iter().enumerate() {
        set(p, gpr, fmts.a_base(c.a_at + (r * c.laid) as u64 * slots.a));
    }
    let (across, down) = if c.b_by_column {
        (c.laid, 1)
    } else {
        (1, c.cols)
    };
    for (t, &gpr) in B_GPR[..c.cols].iter().enumerate() {
        set(p, gpr, fmts.b_base(c.b_at + (t * across) as u64 * slots.b));
    }
    set(p, A_STEP, units(slots.a));
    set(p, B_STEP, units(down as u64 * slots.b));
    if let Some(Some(partial)) = c.first {
        // As `block_stream_kernel_subblocked`'s reload, once a subblock.
        let (to_dst, to_src) = reload_switch(&pair.words, partial);
        set(p, SLOT, units(TILE_SLOT));
        set(p, PARTIAL, units(partial) - units(TILE_SLOT));
        p.extend(sync::take(sems.cleared, Before::UNPACKER));
        p.push(src_set_ovrd(false));
        p.extend(crate::datapath::clear_unpacker0_adcs());
        p.extend(config_program(&to_dst));
        for r in 0..c.rows {
            for t in 0..c.cols {
                p.extend(crate::datapath::unpack_datums_to_dst_gpr(
                    PARTIAL,
                    Some(SLOT),
                    crate::datapath::TILE_DATUMS,
                    row_of(r, t),
                ));
            }
        }
        p.extend(sync::post_after(Unit::Unpacker0, sems.loaded));
        p.push(src_set_ovrd(true));
        p.extend(crate::datapath::clear_unpacker0_adcs());
        p.extend(config_program(&to_src));
        p.extend(pair.adc.iter().copied());
    }
    let mut step = vec![
        backend::wait_for_unpacker0(Before::CONFIG).unwrap(),
        backend::wait_for_unpacker1(Before::CONFIG).unwrap(),
        crate::datapath::gpr_settled(),
        backend::write_word(A_GPR[0], sec_a).unwrap(),
        backend::write_word(B_GPR[0], sec_b).unwrap(),
    ];
    step.extend(stall());
    for (r, &gpr) in A_GPR[..c.rows].iter().enumerate() {
        if r > 0 {
            step.push(backend::wait_for_unpacker1(Before::CONFIG).unwrap());
            step.push(backend::write_word(gpr, sec_a).unwrap());
            step.extend(stall());
        }
        step.push(unpack_a);
        for (n, t) in columns(r, c.cols).into_iter().enumerate() {
            // The turn: the last row's last tile is still in `SrcA`.
            if n == 0 && r > 0 {
                continue;
            }
            if n > 0 {
                step.push(backend::wait_for_unpacker0(Before::CONFIG).unwrap());
                step.push(backend::write_word(B_GPR[t], sec_b).unwrap());
                step.extend(stall());
            }
            step.push(unpack_b);
        }
    }
    for t in (0..c.cols).rev() {
        step.push(encode::adddmareg(B_GPR[t], B_STEP, B_GPR[t]).unwrap());
    }
    for &gpr in &A_GPR[..c.rows] {
        step.push(encode::adddmareg(gpr, A_STEP, gpr).unwrap());
    }
    let start = unpack.ins.len() as u32;
    unpack.loops.push(Loop {
        start,
        len: step.len() as u32,
        count: c.count as u32,
    });
    unpack.ins.extend(step);
    unpack
        .ins
        .push(backend::wait_for_unpacker0(Before::EVERYTHING).unwrap());
    unpack
        .ins
        .push(backend::wait_for_unpacker1(Before::EVERYTHING).unwrap());

    // Math.
    let offset = |row: u32| thread_entry(thread::DEST_TARGET_REG_CFG_MATH_Offset, row as u16);
    let [Item::I(reset), unit @ Item::Repeat { .. }, Item::I(release_both)] = &pair.pair_math[..]
    else {
        panic!("the tiles order's pair is a reset, its unit and a release")
    };
    let loaded = || {
        let base = encode::UnpacrRegular::ZERO;
        let (_, b) = tt_isa::matrix::Banks::after_reset().unpack_a(base).unwrap();
        b.unpack_b(base).unwrap().1
    };
    let (release_a, _) = loaded().release_a().unwrap();
    let (release_b, _) = loaded().release_b().unwrap();
    let mut math = crate::code::Code::plain(math_prelude());
    // The prelude's last word clears `Dst`, which here holds the subblock from its first chunk to
    // its last.
    let clear = math.ins.pop().expect("the clear");
    assert_eq!(clear, encode::zeroacc(3, 0, 0, 0).unwrap());
    math.ins.extend(pair.math_mods);
    math.ins = setup(math.ins);
    if let Some(partial) = c.first {
        math.ins.extend(sync::take(sems.pack.free, Before::MATRIX));
        math.ins.push(clear);
        if partial.is_some() {
            math.ins
                .extend(sync::post_after(Unit::Matrix, sems.cleared));
            math.ins.extend(sync::take(sems.loaded, Before::MATRIX));
        }
    }
    let mut step = Vec::new();
    for r in 0..c.rows {
        for (n, t) in columns(r, c.cols).into_iter().enumerate() {
            step.push(Item::I(offset(row_of(r, t))));
            step.push(Item::I(*reset));
            step.push(unit.clone());
            step.push(Item::I(match (n + 1 == c.cols, r + 1 == c.rows) {
                (false, _) => release_a,
                (true, false) => release_b,
                (true, true) => *release_both,
            }));
        }
    }
    repeated(&mut math, step, c.count);
    math.ins
        .push(backend::wait_for_matrix(Before::EVERYTHING).unwrap());
    math.ins.push(offset(0));
    if let Some((out, _)) = c.last {
        let rows: Vec<u32> = (0..c.rows)
            .flat_map(|r| (0..c.cols).map(move |t| row_of(r, t)))
            .collect();
        let end = finish_output(out, &rows, live, sems.pack.ready);
        math = math.then(crate::code::Code::plain(
            crate::loops::lower_with(&end, false).words,
        ));
    }

    // Pack.
    let mut pack = Vec::new();
    if let Some((out, at)) = c.last {
        let out0 = at + out_tile(out).data_offset();
        let mut pw = ConfigWords::new();
        crate::datapath::pack_config(&mut pw, out0);
        pw.set(thcon::THCON_SEC0_REG1_Out_data_format, out_format(out))
            .unwrap();
        if out == Out::Bfp8 {
            // As `bfp::compress` packs a tile.
            let exponents = TileFormat::BFP8.image().exponent_section_bytes();
            pw.set(
                thcon::THCON_SEC0_REG1_Exp_section_size,
                exponents as u32 / 16,
            )
            .unwrap();
            pw.set(alu::ALU_ROUNDING_MODE_Packer_srnd_en, 0).unwrap();
        }
        pack.extend(config_program(&pw));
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
        set(
            &mut pack,
            OUT_STEP,
            pack_dest_units(out0 + TILE_SLOT) - pack_dest_units(out0),
        );
        set(&mut pack, OUT, pack_dest_units(out0));
        pack.extend(sync::take(sems.pack.ready, Before::PACKER));
        let mut tiles = Vec::new();
        for r in 0..c.rows {
            for t in 0..c.cols {
                let mut head = vec![backend::wait_for_packer(Before::CONFIG).unwrap()];
                set(&mut head, DST, row_word(row_of(r, t)));
                head.extend([
                    crate::datapath::gpr_settled(),
                    backend::write_word(OUT, thcon::THCON_SEC0_REG1_L1_Dest_addr.addr32()).unwrap(),
                    backend::write_word(DST, offset_word.addr32()).unwrap(),
                    tt_isa::sfpu::nop(),
                    backend::stallwait(
                        backend::block::PACKER | backend::block::CONFIG,
                        backend::cond::CONFIG_BUSY,
                    )
                    .unwrap(),
                    encode::adddmareg(OUT, OUT_STEP, OUT).unwrap(),
                ]);
                tiles.extend(head.into_iter().map(Item::I));
                tiles.extend(crate::datapath::pack_rows_items(TILE_DST_ROWS));
            }
        }
        pack.extend(crate::loops::lower_with(&tiles, false).words);
        pack.extend(sync::post_after(Unit::Packer, sems.pack.free));
        // Later packs read `Dst` from row 0.
        pack.push(backend::wait_for_packer(Before::CONFIG).unwrap());
        set(&mut pack, DST, row_word(0));
        pack.push(crate::datapath::gpr_settled());
        pack.push(backend::write_word(DST, offset_word.addr32()).unwrap());
    }
    pack.push(backend::wait_for_packer(Before::EVERYTHING).unwrap());
    (
        [unpack.ins, math.ins, pack],
        [unpack.loops, math.loops, Vec::new()],
    )
}
