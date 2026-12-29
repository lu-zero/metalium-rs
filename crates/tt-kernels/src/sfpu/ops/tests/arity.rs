//! `operands` against the programs.

use super::super::*;

/// `operands` says what `program` builds, for every kind there is: the
/// shape check and the kernel cannot disagree.
#[test]
fn operands_agrees_with_program() {
    for k in (1..=kind::LAST)
        .chain(0x100..=kind_sfpu::LAST)
        .chain([kind_sfpu::INDEX_TO_I32])
        .chain(0x170..=0x17e)
        .chain(0x180..=0x18d)
        .chain(0x190..=0x196)
        .chain(0x161..=0x165)
    {
        // Scalars any kind takes: `CLAMP`'s bounds uncrossed.
        let got = program2(k, [-0.5, 0.5]).map(|(o, _)| o);
        assert_eq!(operands(k), got, "kind {k:#x}");
    }
}
