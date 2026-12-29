//! RISCV NC's mover: its image, stub, list ring, scratch and mailbox.

/// Where NC starts on leaving reset: the stub.
pub const STUB_AT: u64 = crate::tensix::Core::NC.default_reset_pc() as u64;
/// Where the image is linked and loaded: the first 4 KiB boundary past
/// B's mover area (the stub's jump needs one), up to the data arena.
pub const IMAGE_BASE: u64 = 0x1_A000;
pub const IMAGE_MAX: u64 = 0x2_0000 - IMAGE_BASE;
const _: () = assert!(
    IMAGE_BASE >= super::TRACE_CHUNK + super::TRACE_CHUNK_ENTRIES as u64 * super::ENTRY_BYTES
);
/// NC's list ring, as [`super::LIST`] is B's: last in the mailboxes, past
/// both movers' mailboxes and the probes' scratch.
pub const LIST: u64 = crate::mailbox::MAILBOX_BASE + 0x3A00;
const _: () = assert!(
    LIST >= crate::mailbox::DUMP
        + (crate::mailbox::DUMP_MAX_ROWS * crate::mailbox::DUMP_ROW_WORDS * 4) as u64
);
/// NC's transpose scratch slot, as [`super::SCRATCH`] is B's.
pub const SCRATCH: u64 = LIST + super::LIST_MAX as u64 * super::ENTRY_BYTES;
/// Where NC's `CALL`s stream their entries, as [`super::TRACE_CHUNK`].
pub const TRACE_CHUNK: u64 = SCRATCH + super::TILE_SLOT.next_multiple_of(256);
/// The end of what NC's mover uses.
pub const END: u64 = TRACE_CHUNK + super::TRACE_CHUNK_ENTRIES as u64 * super::ENTRY_BYTES;
/// NC's entry log ([`super::nc_log`]), in a `profile` image: NC's scratch slot, which NC
/// never uses (a transform, the slot's one use, is B's alone: `Mover::permits`).
pub const LOG: u64 = SCRATCH;
/// Words of [`LOG`], its two header words included.
pub const LOG_WORDS: u32 = (super::TILE_SLOT.next_multiple_of(256) / 4) as u32;
const _: () = assert!(LOG + LOG_WORDS as u64 * 4 <= TRACE_CHUNK);
/// NC's mover mailbox: B's layout ([`super::SEQ`] and on, offset by
/// `MAILBOX_BASE - super::MAILBOX_BASE`), one page after B's.
pub const MAILBOX_BASE: u64 = super::MAILBOX_BASE + 0x1000;
const _: () = assert!(END <= crate::mailbox::MAILBOX_REGION_END);
const _: () = assert!(STUB_AT + 8 <= super::LIST);

/// The two instructions at [`STUB_AT`]: `lui t0, %hi(target)` and
/// `jalr x0, %lo(target)(t0)`, for a `target` that is a multiple of 4 KiB
/// (so the low part is 0).
pub const fn stub(target: u64) -> [u32; 2] {
    assert!(target % 0x1000 == 0 && target < 1 << 31);
    let lui_t0 = (target as u32) | (5 << 7) | 0x37;
    let jalr_x0_t0 = (5 << 15) | 0x67;
    [lui_t0, jalr_x0_t0]
}
