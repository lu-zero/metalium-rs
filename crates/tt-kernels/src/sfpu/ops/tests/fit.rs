//! Every op's longest run fits a program slot.

use super::super::*;
use crate::sfpu::kernel::{plan_layout, roles_code};

/// Every op's longest run (`tensor::sfpu_eltwise`'s group) has role
/// programs that fit a program slot, as the slots hold them (block
/// repeats stored once), and is no shorter than it must be.
#[test]
fn every_op_s_longest_run_fits_a_program_slot() {
    for k in [
        kind::ADD,
        kind_sfpu::ADD_RELU,
        kind_sfpu::SUB_EXP,
        kind_sfpu::SILU,
        kind_sfpu::SILU_MUL,
        super::super::approx::kind::SILU_MUL,
        kind::SUB,
        kind::MUL,
        kind::MUL_SCALAR,
        kind::ADD_SCALAR,
        kind::RELU,
        kind::RELU_BACKWARD,
        kind::ADD_ROW,
    ]
    .into_iter()
    .chain(kind_sfpu::INT_ADD..=kind_sfpu::INT_NOT)
    .chain(kind_sfpu::INT_ADD_S..=kind_sfpu::INT_LE_S)
    .chain(kind_sfpu::ROUND..=kind_sfpu::POW2_FLOOR_INV)
    .chain([
        kind_sfpu::INT_MASK_FILL,
        kind_sfpu::BOOL_MASK_FILL,
        kind_sfpu::INT_ABS,
    ]) {
        let bcast = if k == kind::ADD_ROW {
            Broadcast::Row
        } else {
            Broadcast::None
        };
        let kk = if k == kind::ADD_ROW { kind::ADD } else { k };
        let (operands, math) = code_for(kk, [0.5, 0.0], bcast).unwrap();
        let n = crate::tensor::sfpu_group_for_tests(k, 0.5, operands);
        let fits = |n: usize| {
            let layout = plan_layout(n, operands).unwrap();
            roles_code(&layout, operands, &math)
                .0
                .iter()
                .all(|p| p.len() <= tt_isa::mailbox::PROGRAM_MAX as usize)
        };
        assert!(fits(n), "kind {k}: {n} tiles");
        assert!(
            n == 64 || !fits(n + 1),
            "kind {k}: {n} tiles, but {} would fit",
            n + 1
        );
    }
}
