//! The words of a mover's mailbox, given at B's addresses ([`Mover::at`] moves one to NC's), and what each may hold.

use super::*;

/// The mover's mailbox: the page after the three role mailboxes
/// ([`crate::mailbox::role`]).
pub const MAILBOX_BASE: u64 = crate::mailbox::role::BASE + 3 * crate::mailbox::role::STRIDE;
// Its extent, mailbox and endpoints, is checked with every fixed block (`crate::l1::FIXED`).
const _: () = assert!(MAILBOX_BASE % 16 == 0);

// The runtime's own words (status, heartbeat, panic code) sit at the start of
// the mailbox, as in every image (`crate::mailbox::offset`); the descriptor
// follows them.

/// Host -> mover: the sequence number of the descriptor to run. Never 0.
pub const SEQ: u64 = MAILBOX_BASE + 0x20;
/// Mover -> host: the last sequence number finished (or refused).
pub const DONE: u64 = MAILBOX_BASE + 0x24;
/// Mover -> host: why the last descriptor was refused, or [`error::NONE`].
pub const ERROR: u64 = MAILBOX_BASE + 0x28;
/// [`op::READ`] or [`op::WRITE`].
pub const OP: u64 = MAILBOX_BASE + 0x2C;
/// DRAM channel index.
pub const CHANNEL: u64 = MAILBOX_BASE + 0x30;
/// Which of the channel's three endpoints to use.
pub const PORT: u64 = MAILBOX_BASE + 0x34;
/// Byte offset within the channel.
pub const DRAM_OFFSET: u64 = MAILBOX_BASE + 0x38;
/// Byte address in this tile's L1.
pub const L1_ADDR: u64 = MAILBOX_BASE + 0x3C;
/// Bytes to move.
pub const LEN: u64 = MAILBOX_BASE + 0x40;
/// This tile's own NoC #0 coordinate, as the host addresses it (translated on
/// silicon): the return address of every read. Written once, before start.
pub const MY_X: u64 = MAILBOX_BASE + 0x44;
pub const MY_Y: u64 = MAILBOX_BASE + 0x48;
/// The chip's usable-channel mask, as the host read it from the ARC
/// ([`crate::dram::Dram::usable_mask`]). Written once, before start: the mover can only
/// name channels the chip said it has.
pub const USABLE: u64 = MAILBOX_BASE + 0x4C;
/// Host -> mover: non-zero, record each list's entries and records through
/// the tile's timestamper (`crate::mailbox::trace`), which the host has
/// configured. Read at the start of every list, so the host may turn it on or
/// off between lists. Zero on the simulator, which does not model the event
/// stream (divergence row 54).
pub const TRACE: u64 = MAILBOX_BASE + 0x50;
/// Mover -> host: how many of the mover's NoC requests had to wait for room
/// under the in-flight cap (`crate::noc::niu::InFlight`), since the host last
/// zeroed it. Written only when one did, so the normal path never touches it.
pub const THROTTLE_STALLS: u64 = MAILBOX_BASE + 0x54;
/// Mover -> host: the tile-counter cycles those requests waited, in total
/// (wrapping).
pub const THROTTLE_CYCLES: u64 = MAILBOX_BASE + 0x58;
/// Host -> mover: the in-flight cap to use, 0 for
/// `crate::noc::niu::MAX_IN_FLIGHT`. Read at the start of every list. Lower
/// caps are for the gates that force the throttle.
pub const IN_FLIGHT_CAP: u64 = MAILBOX_BASE + 0x5C;
/// The in-flight cap a tile's mover starts with (`tt_kernels::dm::DataMover::
/// start`), against `MAX_IN_FLIGHT` (128) for 0: with every tile reading, eight
/// requests in flight each spread the NoC's service evenly between tiles, and
/// the card's reads rise from 425 to 467 GB/s at 64 KiB entries and to 496 at
/// 16 KiB, against 3-4% off one tile's small reads
/// (`docs/learnings/performance-log.md`, "What holds card reads").
pub const TILE_IN_FLIGHT_CAP: u32 = 8;
const _: () = assert!(IN_FLIGHT_CAP + 4 <= BARRIER_COUNTER);
/// The barrier counter [`op::BARRIER`] increments, in the coordinating tile's
/// mover mailbox; zeroed by the host before the session's first barrier.
pub const BARRIER_COUNTER: u64 = MAILBOX_BASE + 0x60;
/// Where a mover's barrier polls land in its own L1: the same offset modulo
/// 16 as the counter, as a NoC read between L1s requires.
pub const BARRIER_POLL: u64 = MAILBOX_BASE + 0x70;
/// Where the atomic increment's old value lands.
pub const BARRIER_RET: u64 = MAILBOX_BASE + 0x80;
/// Where a credit's atomic increment ([`op::CREDIT`]) returns the word's old value, in the issuing
/// mover's mailbox ([`Mover::at`]). Nothing reads it.
pub const CREDIT_RET: u64 = MAILBOX_BASE + 0x84;

/// Host -> RISCV B, `dm_b_probe`'s only (a `profile` image; compiled out of every other): what a gather's tile
/// reads skip, as [`probe_gather::MAGIC`] with [`probe_gather::SKIP_CHECKS`] and / or
/// [`probe_gather::SKIP_ISSUE`]; anything else is ignored. Read at each record's start. A timing
/// probe of a gather's per-tile cost (`silicon_bench_memory::mover_gather_rate`): with the
/// issue skipped nothing is read, so a product run under it is wrong.
pub const PROBE_GATHER: u64 = MAILBOX_BASE + 0x88;
const _: () = assert!(CREDIT_RET + 4 <= PROBE_GATHER && PROBE_GATHER + 4 <= MAILBOX_BASE + 0x90);
const _: () = assert!(CREDIT_RET + 4 <= QUEUE_HEAD);
/// The word of a wait-only `op::BARRIER` that says how many barriers it stands for: the
/// profile mode's window counts it as that many arrivals.
pub const BARRIER_STANDS_FOR: usize = 5;
const _: () = assert!(BARRIER_COUNTER % 16 == BARRIER_POLL % 16);
/// The word of an `op::BARRIER` that asks for the coordinator's release (1) rather than polling
/// its counter (0).
pub const BARRIER_RELEASE_MODE: usize = 6;
/// The last barrier target the coordinator released to this tile (`op::BARRIER` word 6): written
/// by the coordinator's NoC multicast, read by this tile's B in its own L1. Zeroed by the host
/// with the counter.
pub const BARRIER_RELEASE: u64 = MAILBOX_BASE + 0x100;
/// The coordinator's copy of the target it multicasts, the same offset modulo 16 as
/// [`BARRIER_RELEASE`], as a NoC write between L1s requires.
pub const BARRIER_RELEASE_STAGE: u64 = MAILBOX_BASE + 0x110;
const _: () = assert!(BARRIER_RELEASE % 16 == BARRIER_RELEASE_STAGE % 16);
/// Host -> the coordinator: the rectangles its release reaches, `[count, (hi, acks) x count]`,
/// `hi` a rectangle's `NOC_RET_ADDR_HI` on NoC #0 (`noc::multicast::Rect::hi`) and `acks` its
/// tile count. Every tile of every rectangle is a surviving Tensix tile (`Rect::new`), and none
/// is the coordinator's.
pub const BARRIER_RECTS: u64 = MAILBOX_BASE + 0x120;
/// Most rectangles at [`BARRIER_RECTS`]: `noc::multicast::full_grid_except`'s.
pub const BARRIER_RECTS_MAX: u32 = 8;
const _: () = assert!(BARRIER_RECTS + 4 + BARRIER_RECTS_MAX as u64 * 8 <= RESERVED_ENDPOINTS);
/// Reserved: 512 bytes of B's mailbox page that held the endpoint bitmap of the host-encoded reads'
/// card-side guard, retired on 2026-11-28 with the fast read mode (`fast-reads`,
/// `docs/learnings/failed-approaches.md`). Left in place so that nothing after it moves; its first
/// word is [`SPLIT_EARLY`], the rest free for a new use.
pub const RESERVED_ENDPOINTS: u64 = MAILBOX_BASE + 0x200;
/// The end of [`RESERVED_ENDPOINTS`].
pub const RESERVED_ENDPOINTS_END: u64 = RESERVED_ENDPOINTS + 0x200;
/// The tile's op-level credit words ([`op::CREDIT`], [`op::WAIT_CREDIT`]): [`CREDIT_WORDS`] words,
/// each alone in its 16 bytes ([`credit_word`]), past B's mover mailbox and its reserved bytes, in
/// L1 no arena or capture plans into. An op's own L1 is overwritten by other ops' tiles between
/// two ops that hand data across tiles, so a count kept there would have to be zeroed as the op
/// starts, which races with a peer that credits early. These words stay put: the host zeroes them
/// when the tile's movers start, and an op that counts in one returns it to zero after its last
/// wait on it (a credit of minus its total), so the next op finds them at zero. The barrier
/// between the two orders that return before any peer's next credit
/// (`docs/learnings/dataflow-compiler.md` §7).
pub const CREDITS: u64 = MAILBOX_BASE + 0x400;
/// How many words [`CREDITS`] holds.
pub const CREDIT_WORDS: u32 = 8;
/// The end of [`CREDITS`].
pub const CREDITS_END: u64 = CREDITS + CREDIT_WORDS as u64 * 16;
/// RISCV B's batch log, in a `profile` image: T0's and T2's batch tables
/// (`crate::mailbox::BATCH_TIMES`) copied after each kernel that kept them, one record each,
/// for the host to read with the stamps (`crate::mailbox::trace::BATCH_BASE` names a record).
/// Word 0 is the words used after it, which the host zeroes when it reads the log; a record
/// is a header (its batches, with `trace::BATCH_TRUNCATED` and `trace::BATCH_MISMATCHED`), then
/// each batch's three T0 clock reads and three T2 reads, then each role's run totals
/// (`crate::mailbox::ROLE_TOTAL_WORDS` a role, T0, T1, T2).
pub const BATCH_LOG: u64 = CREDITS_END;
/// The end of [`BATCH_LOG`]: NC's mailbox.
pub const BATCH_LOG_END: u64 = nc::MAILBOX_BASE;
/// Words of [`BATCH_LOG`], its count word included.
pub const BATCH_LOG_WORDS: u32 = ((BATCH_LOG_END - BATCH_LOG) / 4) as u32;
const _: () = assert!(
    BATCH_LOG_WORDS
        >= 1 + 1 + 6 * crate::mailbox::BATCH_TIMES_MAX + 3 * crate::mailbox::ROLE_TOTAL_WORDS
);

/// Credit word `i` of [`CREDITS`], alone in its 16 bytes.
pub const fn credit_word(i: u32) -> u32 {
    assert!(i < CREDIT_WORDS);
    (CREDITS + i as u64 * 16) as u32
}
const _: () = assert!(RESERVED_ENDPOINTS_END <= CREDITS);
const _: () = assert!(CREDITS_END <= nc::MAILBOX_BASE);
/// Whether a credit's or a credit wait's word may be at `addr`: a word of
/// [`crate::l1::LISTED`] (a channel's, in its op's L1) or of [`CREDITS`].
pub const fn credit_addr(addr: u32) -> bool {
    addr % 4 == 0
        && (crate::l1::LISTED.contains(addr as u64, 4)
            || (addr as u64 >= CREDITS && addr as u64 + 4 <= CREDITS_END))
}

/// The mover's list queue (`isa-coverage.md` X4a): the host writes a
/// list into the ring of entries at [`LIST`] (never across its end), a slot
/// `(first entry, entries)` into [`QUEUE_SLOTS`], and then bumps
/// [`QUEUE_HEAD`]; the mover runs queued lists in order, bumping
/// [`QUEUE_DONE`] after each. So the host enqueues and goes on, and waits only
/// when it needs a result. A list that fails stops the queue:
/// [`QUEUE_ERROR`] says why and [`QUEUE_ERROR_AT`] which list, and nothing
/// more runs until the host restarts the mover.
pub const QUEUE_HEAD: u64 = MAILBOX_BASE + 0x90;
/// Lists run so far (wrapping).
pub const QUEUE_DONE: u64 = MAILBOX_BASE + 0x94;
/// The first failed list's `tt_isa::dm::error` code, or [`error::NONE`].
pub const QUEUE_ERROR: u64 = MAILBOX_BASE + 0x98;
/// The failed list's number: `QUEUE_DONE + 1` when it failed.
pub const QUEUE_ERROR_AT: u64 = MAILBOX_BASE + 0x9C;
/// The slots: list `n` is in slot `n % QUEUE_LEN`, as `first | entries << 16`.
pub const QUEUE_SLOTS: u64 = MAILBOX_BASE + 0xA0;
/// Slots in the queue.
pub const QUEUE_LEN: u32 = 16;
const _: () = assert!(QUEUE_SLOTS + QUEUE_LEN as u64 * 4 <= WRITE_NOC);

/// Host -> mover: which NIU the mover's GDDR writes go out on, [`write_noc`].
/// Read at the start of every list, by NC's image only: B writes on NoC #0. Reads always go out on NoC #0: on NoC #1
/// their data climbs the DRAM columns and shares one row's link, a single
/// link's bandwidth for the whole row (`silicon_bench_memory::
/// gddr_aggregate_nocs`, 4 tiles: 86 GB/s against 320). Barriers stay on
/// NoC #0. Each request's port is the entry's mapped onto the ports its NIU
/// owns (`crate::dram::DramChannel::port_for`), so no endpoint ever sees both
/// NoCs.
pub const WRITE_NOC: u64 = MAILBOX_BASE + 0xE0;
/// Completed trace chunks (wrapping), including nested retained streams.
/// Unlike queue completion, this advances during a long `CALL`. Only completed
/// work counts: a stalled read or kernel must not refresh the host watchdog.
pub const TRACE_PROGRESS: u64 = MAILBOX_BASE + 0xE4;
/// Mover -> host: what this image was built to do ([`caps`]), written once as the
/// mover starts. Zero until it has: the host waits for [`caps::VALID`]. The host
/// reads it instead of assuming which firmware it loaded.
pub const CAPS: u64 = MAILBOX_BASE + 0xEC;
const _: () = assert!(TRACE_PROGRESS + 4 <= CAPS);

/// Host -> RISCV B: 1 splits each barrier in two (on by default;
/// `docs/learnings/streaming-dataflow-architecture.md`): B arrives at an `op::BARRIER` at once and waits for it only
/// before the first later entry that is not its own control ([`split_early`]), so the next op's
/// start (a pair's start, its reader chunk's fetch and patch, the roles' descriptors and launch)
/// runs under the barrier's release. The coordinator checks its counter between those entries and
/// releases as soon as it can. Anything else is off. Read at the start of every list; NC and the
/// gather probe ignore it; a `profile` image stamps the deferred wait ([`SPLIT_WAIT`]). (Until
/// 2026-11-28 the word was the key of the host-encoded reads' checksum.)
pub const SPLIT_BARRIERS: u64 = MAILBOX_BASE + 0xF0;
const _: () = assert!(CAPS + 4 <= SPLIT_BARRIERS);

/// Mover -> host, RISCV B with [`SPLIT_BARRIERS`] on: how many entries it ran between arriving at
/// a barrier and waiting for it (wrapping; the host zeroes it as the mover starts). For gates.
pub const SPLIT_EARLY: u64 = RESERVED_ENDPOINTS;
/// What a mover waits for while its wait reason is [`crate::dataflow::ACK_WAIT`]: `[before,
/// expected]`, the NIU's `NIU_MST_WR_ACK_RECEIVED` when the multicasts began and how many
/// acknowledgements they are owed (NoC #1's on NC, NoC #0's on B). Written as such a wait starts, so
/// a mover that stalls or is cancelled in one names it; the counter itself the host reads from the
/// NIU. In [`RESERVED_ENDPOINTS`]' free words.
pub const ACK_WAIT: u64 = RESERVED_ENDPOINTS + 0x10;
const _: () = assert!(ACK_WAIT > SPLIT_EARLY && ACK_WAIT + 8 <= RESERVED_ENDPOINTS_END);

/// Whether an entry headed by `w` may run on RISCV B between its arrival at a barrier and its wait
/// for it ([`SPLIT_BARRIERS`]): it touches nothing another unit can see or still uses. A role
/// mailbox word (`POKE`, `POKE_RUN`), the roles' generation (`LAUNCH`: a kernel reads only what B
/// moved before the barrier or pushes after the wait, and writes L1 only once an input pushed after
/// the wait has reached it: every kernel has one), a pad (`WAIT` without the prefetch), and a
/// pair's start (`PAIR_CALL`: its dataflow words, its reader chunk fetched from the stream and
/// patched, NC told only once B has waited). Everything else waits first.
pub const fn split_early(w: &[u32; 8]) -> bool {
    matches!(
        w[0],
        op::LAUNCH | op::POKE | op::PAIR_CALL | record::POKE_RUN
    ) || (w[0] == op::WAIT && w[1] == 0)
}

/// Host -> mover: which ops of a list are stamped while [`TRACE`] is on, `lo | hi << 16`: only the entries
/// run while `lo <= barriers < hi`, `barriers` counting the `BARRIER` entries the outermost list has run
/// so far (each op of a multi-unit list ends in one, so it is the op's index). `hi == 0` stamps every
/// entry. A replay too long for the stamp buffer is profiled a window at a time over successive replays
/// (`tt_kernels::profile`). Read at the start of each outermost list.
pub const TRACE_WINDOW: u64 = MAILBOX_BASE + 0xF4;
const _: () = assert!(MAILBOX_BASE + 0xF0 + 4 <= TRACE_WINDOW);
/// Host -> RISCV B: [`TXN_PREFETCH`]'s in-flight cap, applied as each list starts (nothing is then
/// in flight on it: the last list's end drained it); 0 is [`TILE_IN_FLIGHT_CAP`]. Prefetch reads
/// share GDDR with the ops they run under, whose latency-bound reads queue behind them
/// (`docs/guide/matmul.md`).
pub const PREFETCH_CAP: u64 = MAILBOX_BASE + 0xF8;
/// The [`PREFETCH_CAP`] a host sets unless told otherwise (`tt_kernels::dm::DataMover::start`,
/// `TT_PREFETCH_CAP`): two reads in flight, where busy-unit prefetch measured best on a 1.7B decode
/// step (18.40 ms against 18.73 at 4 and 19.08 at 8, `docs/learnings/performance-log.md`).
pub const PREFETCH_CAP_DEFAULT: u32 = 2;
/// Host -> RISCV B: the in-flight cap of a weight stream's reads (`record::GATHER_STREAM`),
/// read as each such record starts; 0 is [`TILE_IN_FLIGHT_CAP`]. The low 16 bits are an FP32
/// stream's, the high 16 a stream of packed weights' (`record::gather_b_packed`: BF16, half the
/// bytes a read, or BFP; 0 there is the low half's) ([`stream_caps`]). One cap serves every packed
/// format until a measurement asks for one by slot size (`docs/learnings/dataflow-compiler.md` §8).
pub const STREAM_CAP: u64 = MAILBOX_BASE + 0xFC;
/// [`STREAM_CAP`]'s word for an FP32 stream's cap and a BF16 stream's.
pub const fn stream_caps(f32_cap: u32, bf16_cap: u32) -> u32 {
    (f32_cap & 0xffff) | (bf16_cap & 0xffff) << 16
}
/// The cap [`STREAM_CAP`]'s `word` gives a stream record, BF16 (`bf16`) or not.
pub const fn stream_cap(word: u32, bf16: bool) -> u32 {
    let cap = if bf16 && word >> 16 != 0 {
        word >> 16
    } else {
        word & 0xffff
    };
    if cap == 0 {
        TILE_IN_FLIGHT_CAP
    } else {
        cap
    }
}
const _: () = assert!(PREFETCH_CAP + 4 <= STREAM_CAP);
const _: () = assert!(STREAM_CAP + 4 <= MAILBOX_BASE + 0x100);
/// The [`STREAM_CAP`] a host sets unless told otherwise (`tt_kernels::dm::DataMover::start`,
/// `TT_STREAM_CAP`): two reads in flight. With every B read at 2, a 1.7B decode step measured
/// 17.27 / 18.91 ms against 18.28 / 19.84 at the tile cap of 8 (4: 17.80 / 19.32, 1: 18.13 /
/// 19.99), its products' units served evenly (`docs/learnings/performance-log.md`).
pub const STREAM_CAP_DEFAULT: u32 = 2;
/// [`STREAM_CAP_DEFAULT`] for a stream of BF16 weights (`TT_STREAM_CAP_BF16`): three in flight, half
/// the bytes each. SmolLM2-1.7B with its weights stored BF16, 96 stream units (card 0, 2026-10-26):
/// 11.91 / 13.14 ms at 2, 11.77 / 12.99 at 3, 11.70 / 12.93 at 4 (32 / 256-token prompts), where an
/// FP32 stream at 3 is slower (16.82 -> 17.15 ms).
pub const STREAM_CAP_BF16_DEFAULT: u32 = 3;
const _: () = assert!(TRACE_WINDOW + 4 <= PREFETCH_CAP);
const _: () = assert!(PREFETCH_CAP + 4 <= MAILBOX_BASE + 0x100);

/// [`CAPS`]'s bits.
pub mod caps {
    /// The word has been written (every image sets it, so zero means "not yet").
    pub const VALID: u32 = 1 << 31;
    // Bits 0 and 1 are retired, never to be reused: the fast read mode (`fast-reads`, host-encoded
    // reads) and its card-side guard (`encoded-guard`), deleted on 2026-11-28.
    /// The image stamps its work through the tile's timestamper when [`super::TRACE`] asks (the
    /// `profile` feature). Without it the stamping code is not in the image at all, so a run that
    /// does not profile pays nothing for it, and the host refuses to profile.
    pub const STAMPS: u32 = 1 << 2;
}

/// [`WRITE_NOC`]'s values. Anything else is [`write_noc::NOC0`].
pub mod write_noc {
    /// Writes through NoC #0's NIU, with the reads: what the mover always did.
    pub const NOC0: u32 = 0;
    /// Writes through NoC #1's NIU, on GDDR port 1 of every channel. Both
    /// NIUs translate coordinates the same way (`NoC/Coordinates.md`,
    /// "Coordinate Translation"), so the entries are unchanged.
    pub const NOC1: u32 = 1;
    /// Write entries alternate between the two NIUs, NoC #0 first in each
    /// list, each through a port its NIU owns. The two NoCs' write paths into
    /// GDDR share no links -- NoC #0's run down the two DRAM columns, NoC
    /// #1's along port 1's rows into them -- so their bandwidths can add.
    pub const ALTERNATE: u32 = 2;
}

/// A queue slot's word: a list of `entries` from ring entry `first`.
pub const fn queue_slot(first: u32, entries: u32) -> u32 {
    first | (entries << 16)
}
