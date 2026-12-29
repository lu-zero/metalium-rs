//! The data mover on RISCV B: GDDR <-> Tensix L1, driven by descriptors.
//!
//! Phase 9 keeps tensors in DRAM, and a Tensix kernel can only read L1 (the
//! unpackers take their operands from L1, `UNPACR_Regular.md:1`), so something
//! on the tile has to pull tiles in and push results out. That is RISCV B's job
//! here, as it is tt-metal's: the three T cores drive the coprocessor, and B is
//! free. B's image is resident -- loaded once and left running -- and the host
//! (later, the compute roles) hands it one descriptor at a time.
//!
//! The protocol, host side:
//! 1. wait until [`DONE`] equals the last sequence number submitted;
//! 2. write the descriptor words;
//! 3. write the next sequence number to [`SEQ`].
//!
//! The mover sees `SEQ` change, performs the copy in [`crate::noc::niu`] requests
//! of at most 16 KiB, waits for them all to complete, and writes `SEQ` to
//! [`DONE`]. On a refused descriptor it writes the reason to [`ERROR`] and
//! `SEQ` to `DONE` without moving anything, so the host never waits forever.

mod descriptor;
mod entry;
pub mod error;
mod loops;
mod mailbox;
pub mod nc_counters;
pub mod nc_log;
pub mod op;
pub mod probe_gather;
mod read_plan;
pub mod record;
mod stamp;
pub mod trace_mode;

/// RISCV NC's mover: where its image, list ring, scratch and mailbox live.
///
/// NC's own slot, from its default reset PC (`0x1_2000`) to the mover's list
/// (`0x1_4000`), is 8 KiB, and the mover image is twice that. So the image
/// lives in the free L1 between B's mover area and the data arena
/// ([`crate::l1::NC_IMAGE`]), its list ring, scratch and trace chunk last in
/// the mailboxes, past both movers' mailboxes -- the program
/// cache keeps all of the top of L1, which a long column sum needs
/// (`step21_one_launch`) -- and NC's reset PC holds a two-instruction jump to
/// the image ([`nc::stub`]). Its reset PC is never moved:
/// ttsim refuses NC's reset-PC override (divergence row 43), and the default
/// is the same on silicon. NC fetches only from L1 on Blackhole -- no
/// instruction RAM (`BabyRISCV/README.md`) -- so the image runs in place.
pub mod nc;

/// What RISCV B did between its barriers, in a `profile` image ([`trace_mode::TOTALS`]): one row a
/// barrier in [`BATCH_LOG`], of sums it kept in its own RAM. Sums do not outrun a buffer as stamps do.
/// A record pays two clock reads for its own sum, and with [`trace_mode::ENTRIES`] every entry the sums
/// time by what it is ([`b_totals::of_entry`]) does; what B does to add them up falls between
/// entries, in no sum. Word 0 counts the rows and word 1 the
/// rows that did not fit; the host zeroes both when it reads them.
pub mod b_totals;

#[cfg(test)]
mod tests;

pub use descriptor::Descriptor;
pub use entry::{index_pick_flags, Entry, Transform};
pub use loops::{
    entry_span, expand_loop, loop_delta_pos, loop_delta_unpack, loop_forbidden_in_body,
    loop_header, loop_span, validate_loop, LOOP_DELTAS_PER_ENTRY, LOOP_DELTA_ENTRIES_MAX,
};
pub use mailbox::*;
pub use read_plan::{ReadPlan, ReadTable};
pub use stamp::*;

/// Where the image is linked and loaded: RISCV B has no reset-PC override and
/// always starts at L1 offset 0 (`tensix::Core::B`).
pub const IMAGE_BASE: u64 = crate::tensix::Core::B.default_reset_pc() as u64;
/// The image may not reach the first role image ([`crate::l1::roles`]): the
/// three role images are packed against NC's slot with reset-PC overrides, so
/// B's slot is everything below them rather than only what lies under T0's
/// default reset PC.
pub const IMAGE_MAX: u64 = crate::l1::roles::BASE[0] - IMAGE_BASE;
/// The NoC transaction ID RISCV B's requests carry (`PACKET_TAG` bits 10..14),
/// and NC's: the mover's `TXN`.
pub const TXN_B: u8 = 2;
pub const TXN_NC: u8 = 4;
/// The NoC transaction ID of RISCV B's prefetch reads ([`record::GATHER_PREFETCH`]): apart from
/// [`TXN_B`], so the entries that drain B's moves -- a kernel's launch, a barrier, a chunk's end
/// -- leave them in flight. Only an [`op::WAIT`] with [`WAIT_PREFETCH`] drains them, which the
/// op that reads what they bring puts before its kernel (`docs/guide/matmul.md`).
/// Its cap is [`TILE_IN_FLIGHT_CAP`], set once when the mover starts.
pub const TXN_PREFETCH: u8 = 6;
/// The NoC transaction ID of RISCV NC's multicasts ([`op::WRITE_L1_MCAST`]): apart from
/// [`TXN_NC`], whose counter a broadcast would leave meaningless. Nothing waits on it: a multicast
/// is counted by its acknowledgements.
pub const TXN_NC_MCAST: u8 = 7;
/// The NoC transaction ID of RISCV B's trace fetches read ahead: the next [`op::PAIR_CALL`]'s first
/// reader chunk, into [`crate::dataflow::AHEAD_CHUNK`] while B runs the entries before the pair.
/// Apart from [`TXN_B`], whose drain at every chunk's end would wait for it. Only B waits on it,
/// before it runs that chunk and at a list's end: an ID's outstanding count is the tile's NIU's,
/// so NC waiting on it would wait for B's reads (`docs/learnings/silicon-operating-notes.md`,
/// "A transaction ID's outstanding count is the tile's"). Its cap is [`TILE_IN_FLIGHT_CAP`], set
/// once when the mover starts.
pub const TXN_FETCH: u8 = 8;
/// The NoC transaction IDs of a mover's credits ([`op::CREDIT`]): B's and NC's, apart from every
/// other ID and from each other, since an ID's outstanding count is the tile's NIU's and each mover
/// waits for its own credit's response.
pub const TXN_CREDIT_B: u8 = 9;
pub const TXN_CREDIT_NC: u8 = 10;
/// Word 6 of an [`op::WRITE_L1_MCAST`]: its acknowledgements are waited for by the entry after it.
pub const MCAST_RUN_ACKS: u32 = 1;
/// The most bytes one [`op::WRITE_L1_MCAST`] moves: NC issues it as requests of at most
/// `crate::noc::niu::MAX_REQUEST_BYTES` (a multicast product's strip, up to 16 of them).
pub const MCAST_LEN_MAX: u32 = 16 * crate::noc::niu::MAX_REQUEST_BYTES;

/// [`op::WRITE_L1_MCAST`]'s word 1 for the rectangle `start..=end`.
pub const fn mcast_corners(start: (u8, u8), end: (u8, u8)) -> u32 {
    u32::from_le_bytes([start.0, start.1, end.0, end.1])
}
/// [`op::WAIT`]'s word 1 for a wait that also drains the prefetch reads ([`TXN_PREFETCH`]).
pub const WAIT_PREFETCH: u32 = 1;

// Entry ops and record ops (`record`, from 0x10) share one numbering.
const _: () = {
    let ops = [
        op::HOST_READ,
        op::HOST_WRITE,
        op::TILIZE,
        op::UNTILIZE,
        op::WRITE_L1,
        op::WRITE_L1_MCAST,
        op::READ_L1,
        op::CREDIT,
        op::WAIT_CREDIT,
    ];
    let mut i = 0;
    while i < ops.len() {
        assert!(!record::is_record(ops[i]));
        assert!(ops[i] < record::GATHER || ops[i] > record::SCATTER_ROWS);
        i += 1;
    }
};

/// Whether `host` is in one of the PCIe tile's two windows a mover may use
/// (`PCIExpressTile/README.md`, "NoC to Host"): `0x0...` (to the host's
/// IOMMU) and `0x1000_0000_0000_0000` (through the outbound iATU, where the
/// driver's pins land). Its other windows reach the PCIe controller's own
/// configuration and serdeses, which a stray write would corrupt.
pub const fn host_window(host: u64) -> bool {
    let window = host >> 58;
    window == 0 || window == 4
}

/// [`op::FILL`]'s parameter.
pub mod fill {
    /// The parameter for a tile whose first `rows` rows and `cols` columns
    /// are data, each 1..=32.
    pub const fn param(rows: u32, cols: u32) -> u32 {
        (rows % 32) | (cols % 32) << 8
    }

    /// The valid rows (or columns) a parameter field names: `0` is 32.
    pub const fn extent(field: u32) -> u32 {
        if field == 0 {
            32
        } else {
            field
        }
    }
}

/// Where a descriptor list lives, and how many entries it may hold.
///
/// Between NC's default reset PC region (NC is not used) and the matmul
/// staging area (`tt_kernels::matmul::MATMUL_STAGE`, `0x2_0000`).
pub const LIST: u64 = 0x1_4700;
pub const LIST_MAX: u32 = 512;
/// Bytes per list entry: eight words, `[op, channel, port, offset, l1, len, 0, 0]`.
pub const ENTRY_BYTES: u64 = 32;
/// The transpose scratch slot, after the list.
pub const SCRATCH: u64 = LIST + LIST_MAX as u64 * ENTRY_BYTES;
/// Where an [`op::CALL`] streams its entries, a chunk at a time: in the free
/// L1 between the scratch slot and the data arena.
pub const TRACE_CHUNK: u64 = 0x1_9800;
/// Entries one chunk holds.
pub const TRACE_CHUNK_ENTRIES: u32 = 64;
const _: () = assert!(SCRATCH + TILE_SLOT <= 0x2_0000);

/// One tile's data mover, by core: where its image, mailbox, list ring,
/// scratch and trace chunk live. B's are this module's constants; NC's are
/// [`nc`]'s. Both speak the same protocol, so NC's mailbox is B's layout
/// moved ([`Mover::at`]).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Mover {
    pub core: crate::tensix::Core,
    pub image_base: u64,
    pub image_max: u64,
    pub mailbox: u64,
    pub list: u64,
    pub scratch: u64,
    pub trace_chunk: u64,
}

/// A word a mover may write with [`op::POKE`] or [`record::POKE_RUN`]: aligned, and
/// inside one of the three role mailboxes. Shared so the host's check, the entry decode
/// and the firmware's run of a record agree on what is pokeable.
pub const fn is_role_mailbox_word(address: u32) -> bool {
    let base = crate::mailbox::role::BASE;
    let end = base + 3 * crate::mailbox::role::STRIDE;
    address % 4 == 0
        && (address as u64) >= base
        && (address as u64) < end
        && (address as u64 - base) % crate::mailbox::role::STRIDE < crate::mailbox::MAILBOX_SIZE
}

impl Mover {
    /// Whether this mover runs the entry or record whose first word is `op`.
    /// The direction table both sides use: the host refuses what the firmware
    /// would, and each image compiles in only what it runs.
    ///
    /// RISCV B is the reader: it never writes GDDR -- [`op::WRITE`] and the
    /// writing records ([`record::Direction::Write`]) are its
    /// [`error::DIRECTION`], as is [`op::WRITE_L1`] -- and it keeps everything else: the control
    /// entries, the roles' launches, barriers, PCIe moves ([`op::HOST_WRITE`]
    /// included), and the reading records. RISCV NC is the writer: only
    /// [`op::WRITE`], [`op::WRITE_L1`], the writing records, [`op::WAIT`] and the credits
    /// ([`op::CB`], [`op::CREDIT`], [`op::WAIT_CREDIT`]). The packet entries ([`op::PAIR`], [`op::PAIR_CALL`],
    /// [`op::RELEASED`]) and [`op::CALL`] are B's; NC is started by B's
    /// packet, through its `SHARED` and `CALL` words, which are not entries.
    pub const fn permits(self, op: u32) -> bool {
        match self.core {
            crate::tensix::Core::B => {
                op != op::WRITE
                    && op != op::WRITE_L1
                    && op != op::WRITE_L1_MCAST
                    && op != op::CHECK_FLAGS
                    && op != op::COMPACT
                    && !matches!(record::direction(op), Some(record::Direction::Write))
            }
            _ => {
                op == op::WRITE
                    || op == op::WRITE_L1
                    || op == op::WRITE_L1_MCAST
                    || op == op::CHECK_FLAGS
                    || op == op::COMPACT
                    || op == op::WAIT
                    || op == op::CB
                    || op == op::CREDIT
                    || op == op::WAIT_CREDIT
                    || matches!(record::direction(op), Some(record::Direction::Write))
            }
        }
    }

    /// RISCV B's mover: the image at its hardwired reset PC.
    pub const B: Mover = Mover {
        core: crate::tensix::Core::B,
        image_base: IMAGE_BASE,
        image_max: IMAGE_MAX,
        mailbox: MAILBOX_BASE,
        list: LIST,
        scratch: SCRATCH,
        trace_chunk: TRACE_CHUNK,
    };
    /// RISCV NC's mover: the image at the top of L1, reached by the stub at
    /// NC's reset PC ([`nc::stub`]).
    pub const NC: Mover = Mover {
        core: crate::tensix::Core::NC,
        image_base: nc::IMAGE_BASE,
        image_max: nc::IMAGE_MAX,
        mailbox: nc::MAILBOX_BASE,
        list: nc::LIST,
        scratch: nc::SCRATCH,
        trace_chunk: nc::TRACE_CHUNK,
    };

    /// This mover's copy of mailbox word `b_word`, given as B's (one of
    /// [`SEQ`], [`DONE`], [`QUEUE_HEAD`], ...).
    pub const fn at(self, b_word: u64) -> u64 {
        b_word - MAILBOX_BASE + self.mailbox
    }
}

/// One FP32 32x32 tile as it is stored on the device: the 16-byte header
/// (zero, as `tt_layout` writes it), 1024 datums in face order, and padding to
/// a multiple of [`crate::dram::ALIGN`] -- so every slot is 64-byte aligned
/// wherever it sits, and any slot may be copied to any other under the C64
/// read rule (divergence row 64). [`crate::format::TileFormat::slot_bytes`] of FP32: 4,160.
pub const TILE_SLOT: u64 = crate::format::TileFormat::FP32.slot_bytes();
/// BF16's 1024 two-byte datums plus header, rounded to 64-byte slot alignment: 2,112.
pub const BF16_TILE_SLOT: u64 = crate::format::TileFormat::BF16.slot_bytes();
const _: () = assert!(TILE_SLOT == 4160 && BF16_TILE_SLOT == 2112);
/// Where a tile's datums start within its slot.
pub const TILE_DATA: u64 = 16;
const _: () = assert!(TILE_SLOT % crate::dram::ALIGN == 0);
const _: () = assert!(TILE_DATA + 4096 <= TILE_SLOT);

/// Whether B may step over an entry headed `op` while an [`op::SKIP_IF`] holds: a move into its
/// own L1 or a copy inside it (no credit, release, barrier, launch, write or call), or such a
/// record, skipped whole by [`record::len`]. Everything else under a skip is refused.
pub const fn skippable(op: u32) -> bool {
    matches!(
        op,
        op::READ
            | op::READ_TRANSPOSED
            | op::READ_BROADCAST_COL
            | op::READ_L1
            | op::FILL
            | op::FILL_HALFWORDS
            | op::COPY_WORDS
            | op::COPY_HALFWORDS
            | op::INDEX_PICK
            | record::GATHER
            | record::GATHER_INDEXED
            | record::READ_RUN
            | record::SELECT_ROWS
    )
}

/// The datum index of tile position `(row, col)` in the face order `tt_layout`
/// and the packer use: four 16x16 faces, `[0 1; 2 3]`, each row-major.
pub const fn face_index(row: usize, col: usize) -> usize {
    ((row / 16) * 2 + col / 16) * 256 + (row % 16) * 16 + (col % 16)
}
