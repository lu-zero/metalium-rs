// What an entry's op says of it, by table in a profile image.

/// What a profile image looks up of an entry's op ([`op_kind`]), a half-word an op, made from the
/// `tt_isa` functions each bit names as the image is built. Compiled as those functions' `match`es,
/// each was a jump table of 250 to 500 bytes, in an image with no room for them.
static OP_KINDS: [u16; OP_KINDS_LEN as usize + 1] = {
    let mut kinds = [0; OP_KINDS_LEN as usize + 1];
    let mut op = 0;
    while op <= OP_KINDS_LEN {
        kinds[op as usize] = kind_of(op);
        op += 1;
    }
    // An op past the table is looked up as its last entry, which is no op.
    while op < 0x400 {
        assert!(kind_of(op) == kind_of(OP_KINDS_LEN));
        op += 1;
    }
    kinds
};
/// The ops [`OP_KINDS`] tells apart.
const OP_KINDS_LEN: u32 = 0x52;
/// For B, the op's sum in its rows plus 1, or 0 (`dm::b_totals::of_entry`); for NC, its kind in the
/// entry log (`dm::nc_log::tag_for`).
const KIND_USE: u16 = 0x1f;
/// `dm::skippable`.
const KIND_SKIPPABLE: u16 = 1 << 5;
/// `dm::trace_mode::ops_stamped_with` the `CREDITS` flag only, and `dm::trace_mode::ops_stamped`.
const KIND_CREDIT: u16 = 1 << 6;
const KIND_STAMPED: u16 = 1 << 7;
/// `record::len`, from this bit, and its bits there.
const KIND_LEN_SHIFT: u32 = 8;
const KIND_LEN: u16 = 7;
/// `dm::loop_forbidden_in_body`.
const KIND_NOT_LOOPED: u16 = 1 << 11;
/// `dm::Mover::permits`, of this image's mover.
const KIND_PERMITTED: u16 = 1 << 12;

const fn kind_of(op: u32) -> u16 {
    let of = if IS_NC {
        dm::nc_log::kind(dm::nc_log::tag_for(&[op, 0, 0, 0, 0, 0, 0, 0])) as u16
    } else {
        match dm::b_totals::of_entry(op) {
            Some(what) => what as u16 + 1,
            None => 0,
        }
    };
    let len = record::len(op) as u16;
    assert!(of <= KIND_USE && len <= KIND_LEN);
    let stamped = dm::trace_mode::ops_stamped(op);
    of | len << KIND_LEN_SHIFT
        | if dm::skippable(op) { KIND_SKIPPABLE } else { 0 }
        | if stamped { KIND_STAMPED } else { 0 }
        | if !stamped && dm::trace_mode::ops_stamped_with(op, true) { KIND_CREDIT } else { 0 }
        | if dm::loop_forbidden_in_body(op) { KIND_NOT_LOOPED } else { 0 }
        | if M.permits(op) { KIND_PERMITTED } else { 0 }
}

/// `op`'s entry of [`OP_KINDS`].
#[inline(always)]
fn op_kind(op: u32) -> u16 {
    OP_KINDS[op.min(OP_KINDS_LEN) as usize]
}

/// `record::len` ([`OP_KINDS`]).
#[inline(always)]
fn record_len(op: u32) -> u32 {
    if STAMPS {
        u32::from(op_kind(op) >> KIND_LEN_SHIFT & KIND_LEN)
    } else {
        record::len(op) as u32
    }
}

/// `dm::skippable` ([`OP_KINDS`]).
#[inline(always)]
fn skippable(op: u32) -> bool {
    if STAMPS {
        op_kind(op) & KIND_SKIPPABLE != 0
    } else {
        dm::skippable(op)
    }
}

/// `dm::loop_forbidden_in_body` ([`OP_KINDS`]).
#[inline(always)]
fn loop_forbidden_in_body(op: u32) -> bool {
    if STAMPS {
        op_kind(op) & KIND_NOT_LOOPED != 0
    } else {
        dm::loop_forbidden_in_body(op)
    }
}

/// `dm::Mover::permits`, of this image's mover ([`OP_KINDS`]).
#[inline(always)]
fn permits(op: u32) -> bool {
    if STAMPS {
        op_kind(op) & KIND_PERMITTED != 0
    } else {
        M.permits(op)
    }
}
