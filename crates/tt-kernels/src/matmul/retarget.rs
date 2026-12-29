//! How the unpack role moves both unpackers on to the next tile pair: a whole retarget, or bases
//! stepped in GPRs where the pairs are evenly spaced.

use super::src_route::SrcFormats;
use crate::datapath::config_program;
use tt_isa::backend::{self, Before, ConfigWords};
use tt_isa::cfg::generated::thcon;
use tt_isa::isa::generated::encode;
use tt_isa::isa::Instruction;
use tt_isa::tile::TileImage;

/// GPRs the matmul's unpack role steps its tiles with: each operand's base
/// address (in `tile_base_units`) and its stride from one pair to the next.
/// Clear of `datapath::SCRATCH_GPR`, the only other GPR a kernel uses.
pub(crate) const A_BASE_GPR: u32 = 24;
pub(crate) const B_BASE_GPR: u32 = 25;
pub(crate) const A_STRIDE_GPR: u32 = 26;
pub(crate) const B_STRIDE_GPR: u32 = 27;

/// The constant step from each tile pair to the next, in bytes, if there is
/// one: `(da, db)`, both non-negative multiples of the tile alignment. One
/// pair has none to need.
pub(super) fn even_strides(pairs: &[(u64, u64)]) -> Option<(u64, u64)> {
    if pairs.len() < 2 {
        return None;
    }
    let step = |i: usize| {
        let (a0, b0) = pairs[i];
        let (a1, b1) = pairs[i + 1];
        Some((a1.checked_sub(a0)?, b1.checked_sub(b0)?))
    };
    let first = step(0)?;
    let align = TileImage::ALIGNMENT as u64;
    if first.0 % align != 0 || first.1 % align != 0 {
        return None;
    }
    (1..pairs.len() - 1)
        .all(|i| step(i) == Some(first))
        .then_some(first)
}

/// Fewest pairs a run of [`even_runs`] may hold for a kernel to step by runs rather than
/// retarget every pair.
pub(super) const MIN_EVEN_RUN: usize = 4;

/// `pairs` cut into maximal runs each evenly spaced as [`even_strides`] needs: `(first, length,
/// (da, db))`, a run of one taking a zero step.
pub(super) fn even_runs(pairs: &[(u64, u64)]) -> Vec<(usize, usize, (u64, u64))> {
    let mut runs = Vec::new();
    let mut start = 0;
    while start < pairs.len() {
        let mut end = start + 1;
        let mut stride = (0, 0);
        if end < pairs.len() {
            if let Some(s) = even_strides(&pairs[start..=end]) {
                stride = s;
                while end + 1 < pairs.len() && even_strides(&pairs[end..=end + 1]) == Some(s) {
                    end += 1;
                }
                end += 1;
            }
        }
        runs.push((start, end - start, stride));
        start = end;
    }
    runs
}

/// [`retarget`] to the pair in the slots at `(a_tile, b_tile)`, with each base and its stride
/// left in the GPRs [`gpr_step`] adds: `SETDMAREG`s, then the bases written
/// to the unpackers.
pub(super) fn gpr_retarget(
    fmts: SrcFormats,
    (a_tile, b_tile): (u64, u64),
    (da, db): (u64, u64),
) -> Vec<Instruction> {
    let units = |x: u64| crate::datapath::tile_base_units(x);
    let mut p = vec![
        backend::wait_for_unpacker0(Before::CONFIG).unwrap(),
        backend::wait_for_unpacker1(Before::CONFIG).unwrap(),
    ];
    for (gpr, v) in [
        (A_BASE_GPR, fmts.a_base(a_tile)),
        (B_BASE_GPR, fmts.b_base(b_tile)),
        (A_STRIDE_GPR, units(da)),
        (B_STRIDE_GPR, units(db)),
    ] {
        p.extend(backend::set_gpr(gpr, v).unwrap());
    }
    p.extend(write_bases());
    p
}

/// Both bases from their GPRs into the unpackers' configuration, and the
/// separation `WRCFG.md` asks for before an unpack reads it. `A` is in0 and
/// goes to `SrcB` (unpacker 1, `THCON_SEC1`); `B` to `SrcA` (`THCON_SEC0`).
pub(crate) fn write_bases() -> [Instruction; 4] {
    [
        backend::write_word(A_BASE_GPR, thcon::THCON_SEC1_REG3_Base_address.addr32()).unwrap(),
        backend::write_word(B_BASE_GPR, thcon::THCON_SEC0_REG3_Base_address.addr32()).unwrap(),
        tt_isa::sfpu::nop(),
        backend::stallwait(
            backend::block::UNPACKER | backend::block::CONFIG,
            backend::cond::CONFIG_BUSY,
        )
        .unwrap(),
    ]
}

/// On to the next tile pair: once both unpackers have drained, each base
/// plus its stride (`ADDDMAREG`, `step38_gpr_add`), settled and written back. The same
/// nine words every pair.
pub(crate) fn gpr_step() -> Vec<Instruction> {
    let mut p = vec![
        backend::wait_for_unpacker0(Before::CONFIG).unwrap(),
        backend::wait_for_unpacker1(Before::CONFIG).unwrap(),
        encode::adddmareg(A_BASE_GPR, A_STRIDE_GPR, A_BASE_GPR).unwrap(),
        encode::adddmareg(B_BASE_GPR, B_STRIDE_GPR, B_BASE_GPR).unwrap(),
        // A `WRCFG` may read a GPR's old value while the sum is still being made (`ScalarUnit.md`).
        crate::datapath::gpr_settled(),
    ];
    p.extend(write_bases());
    p
}

/// Point both unpackers at a new pair of tiles, in the slots at `a_tile` and `b_tile`, between `UNPACR`s.
///
/// `REG3_Base_address` is sampled by the unpacker, so the previous unpack on
/// each must have drained first, and the next must not start before the write
/// has landed (`WRCFG` is not visible for two cycles, `ConfigurationUnit.md`).
pub(super) fn retarget(fmts: SrcFormats, a_tile: u64, b_tile: u64) -> Vec<Instruction> {
    let mut p = vec![
        backend::wait_for_unpacker0(Before::CONFIG).unwrap(),
        backend::wait_for_unpacker1(Before::CONFIG).unwrap(),
    ];
    let mut words = ConfigWords::new();
    // `A` is in0 and goes to `SrcB`; `B` is in1 and goes to `SrcA`, as in LLK.
    words
        .set(thcon::THCON_SEC1_REG3_Base_address, fmts.a_base(a_tile))
        .unwrap()
        .set(thcon::THCON_SEC0_REG3_Base_address, fmts.b_base(b_tile))
        .unwrap();
    p.extend(config_program(&words));
    p.push(
        backend::stallwait(
            backend::block::UNPACKER | backend::block::CONFIG,
            backend::cond::CONFIG_BUSY,
        )
        .unwrap(),
    );
    p
}
