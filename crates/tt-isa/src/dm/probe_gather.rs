//! [`super::PROBE_GATHER`]'s word.

/// The word's high half when it means anything: a stale word does not.
pub const MAGIC: u32 = 0x9A7E_0000;
/// Build each tile's request without [`super::ReadPlan::read`]'s checks.
pub const SKIP_CHECKS: u32 = 1;
/// Make each tile's request but do not issue it.
pub const SKIP_ISSUE: u32 = 2;
/// Make no request at all: the record's expansion and the sink's call alone.
pub const SKIP_REQUEST: u32 = 4;
/// The probe's modes, if `word` names them.
pub const fn modes(word: u32) -> u32 {
    if word & 0xFFFF_0000 == MAGIC {
        word & (SKIP_CHECKS | SKIP_ISSUE | SKIP_REQUEST)
    } else {
        0
    }
}
