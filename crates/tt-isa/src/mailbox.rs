//! The L1 contract between host and firmware.
//!
//! Both sides compile against this module — the host to poll, the firmware to
//! publish — so the layout cannot drift between them. That is the whole reason
//! `tt-isa` is `no_std` with no dependencies: it is the one crate both targets
//! can share.
//!
//! The mailboxes sit together above the data arena and the program slots
//! (`crate::l1`): the single-core one, the three roles', the two movers', the
//! probes' scratch and RISCV NC's list ring, 40 KiB up to the trace buffer.

pub mod guard;

/// Byte offset of the single-core mailbox within a tile's L1: the first of the
/// mailboxes, right after the program slots ([`PROGRAM_REGION_END`]).
pub const MAILBOX_BASE: u64 = 0x0013_6000;
/// The end of the mailboxes: everything [`MAILBOX_BASE`] begins, up to the trace buffer.
pub const MAILBOX_REGION_END: u64 = 0x0014_0000;

/// Offsets of the words the firmware runtime itself writes, from whichever base
/// the image was linked with: [`MAILBOX_BASE`] for Tensix images,
/// [`crate::eth::MAILBOX_BASE`] for the Ethernet one.
pub mod offset {
    pub const STATUS: u64 = 0x00;
    pub const HEARTBEAT: u64 = 0x04;
    pub const PANIC_CODE: u64 = 0x08;
    pub const RESULT: u64 = 0x0C;
}

/// Firmware liveness and status. See [`status`].
pub const STATUS: u64 = MAILBOX_BASE + offset::STATUS;
/// Monotonically incrementing counter, the heartbeat proper.
pub const HEARTBEAT: u64 = MAILBOX_BASE + offset::HEARTBEAT;
/// Set alongside [`status::PANICKED`] to say where.
pub const PANIC_CODE: u64 = MAILBOX_BASE + offset::PANIC_CODE;
/// Where a computation leaves its answer.
pub const RESULT: u64 = MAILBOX_BASE + offset::RESULT;
/// Second result word, for results wider than 32 bits.
pub const RESULT_HI: u64 = MAILBOX_BASE + 0x10;
/// First operand, written by the host before the core is released.
pub const OPERAND_A: u64 = MAILBOX_BASE + 0x14;
/// Second operand.
pub const OPERAND_B: u64 = MAILBOX_BASE + 0x18;
/// Which Tensix thread the running core drives: 0 for T0, 1 for T1, 2 for T2.
///
/// Written by the host because the core cannot work it out: `mhartid` reads zero
/// on every core and `misa` lies, so identity comes from outside or from the
/// build, never from a CSR.
pub const THREAD_INDEX: u64 = MAILBOX_BASE + 0x1C;
/// Requested `RISC_DEST_ACCESS_CTRL_SEC*.fmt`, so a test can vary it.
pub const DST_ACCESS_FMT: u64 = MAILBOX_BASE + 0x20;

/// How many instruction words the host has staged at [`PROGRAM`].
pub const PROGRAM_LEN: u64 = MAILBOX_BASE + 0x24;
/// How many `Dst` rows the firmware should copy to [`DUMP`] afterwards.
pub const DUMP_ROW_COUNT: u64 = MAILBOX_BASE + 0x28;
/// First `Dst` row to copy.
pub const DUMP_ROW_FIRST: u64 = MAILBOX_BASE + 0x2C;

/// What the firmware records, a set of [`trace_word`] bits. [`trace_word::RUNS`]: its
/// progress through the tile's timestamper (`tensix::timestamper`), which the host
/// has configured. Zero on the simulator, whose timestamper support is probed
/// separately.
pub const TRACE: u64 = MAILBOX_BASE + 0x30;

/// The bits of [`TRACE`]. Both are acted on only by an image built with the
/// `profile` feature.
pub mod trace_word {
    /// Stamp each run's `START`, `PUSHED` and `RETIRED` (`super::trace`).
    pub const RUNS: u32 = 1;
    /// Total the run's pushing and its waits for the coprocessor into
    /// [`super::PUSH_CYCLES`] and [`super::DRAIN_CYCLES`], for the data mover to
    /// stamp at the kernel's end (`super::trace::ROLE_PUSH`), and a streamed run's waits on its
    /// stream and its batches' retirement ([`super::WAIT_CYCLES`], [`super::RETIRE_CYCLES`]).
    /// Set for the math role by the profile mode, and for all three where they keep batch tables
    /// ([`BATCHES`]), whose log record carries every role's totals.
    pub const PUSH: u32 = 2;
    /// Record each batch of a streamed run in [`super::BATCH_TIMES`], for the data mover
    /// to log at the kernel's end (`super::trace::BATCH_BASE`). Acted on by T0 and T2;
    /// set for them by the profile mode's pipeline detail.
    pub const BATCHES: u32 = 4;
}

/// Non-zero `n`: after every `n` instruction words pushed, the firmware waits
/// for the coprocessor to retire everything it has pushed so far. Zero: it
/// never does.
///
/// Silicon needs no flow control -- a push into a full FIFO stalls the pushing
/// core until there is room (`PushTensixInstruction.md:15`). ttsim does not
/// model that stall: the push is fatal (`tensix_push_inst_fifo: pipe N inst
/// fifo full`, divergence row 55), and a thread blocked on another -- an
/// unpacker waiting for the Matrix Unit to hand a bank back -- reaches it as
/// soon as it gets more than a FIFO's depth ahead. The register the page offers
/// for watching the FIFO, `RISCV_DEBUG_REG_INSTRN_BUF_STATUS`, is refused by
/// ttsim too, so the window uses Manual TTSync, which it does model. The host
/// sets [`SIM_PUSH_WINDOW`] on the simulator and zero on silicon.
///
/// Waiting for the thread's own pushes to retire cannot deadlock a correct
/// schedule: every instruction already pushed depends only on instructions the
/// other threads push before theirs, in program order.
pub const PUSH_WINDOW: u64 = MAILBOX_BASE + 0x34;

/// Non-zero: the runner is **resident**. It runs the staged program, writes
/// this value to [`ACK`], and then, instead of stopping, waits for the host to
/// write a different non-zero value here, re-reads its descriptor, and runs
/// again. Zero at start: one run, then `DONE` and a spin, as before.
///
/// Phase 9: loading three images and releasing three cores per run cost more
/// than most runs. A resident runner is loaded once per session.
pub const GENERATION: u64 = MAILBOX_BASE + 0x38;
/// The last [`GENERATION`] the resident runner finished. The host waits on this
/// rather than on [`STATUS`], which a resident runner leaves at `DONE` between
/// runs.
pub const ACK: u64 = MAILBOX_BASE + 0x3C;

/// Zero: the runner pushes its program from its fixed slot ([`PROGRAM`], or
/// its role's). Non-zero: from this address -- a resident program in the
/// program cache (`crate::l1::PROGRAM_CACHE`), placed there by the host and
/// named, with [`PROGRAM_LEN`], by whoever starts the run: the host, or the
/// data mover's `KERNEL` entry (`crate::dm::op::KERNEL`). The runner refuses an
/// address outside the cache region.
pub const PROGRAM_ADDR: u64 = MAILBOX_BASE + 0x40;

/// The [`PUSH_WINDOW`] the host uses on the simulator: well under the 28
/// instructions the first frontend FIFO holds (`PushTensixInstruction.md`).
pub const SIM_PUSH_WINDOW: u32 = 16;

/// Non-zero: before pushing, the runner releases every Tensix semaphore a
/// thread may be blocked on, from the RISC-V side
/// (`crate::tensix::SEMAPHORE_ACCESS`): posting each that reads zero, round
/// after round. A thread left in `SEMWAIT` by a failed kernel survives the
/// backend reset (divergence row 65), and a reset program pushed behind it
/// would queue forever; a semaphore post by the RISC-V core does not queue
/// behind anything. Set by the host's tile reset on silicon only.
pub const UNWEDGE: u64 = MAILBOX_BASE + 0x44;

/// Non-zero: [`MOP_CFG`] holds this role's MOP Expander configuration, which
/// the runner loads before pushing (`crate::frontend::mop`). Zero: the
/// expander is left as it is.
pub const MOP_CFG_VALID: u64 = MAILBOX_BASE + 0x48;

/// The nine `MopCfg` words ([`crate::frontend::mop::MopConfig::config_words`]),
/// written to the thread's `TENSIX_MOP_CFG_BASE` once its expander is idle.
pub const MOP_CFG: u64 = MAILBOX_BASE + 0x4C;

/// Four runtime `u32` argument words poked per run (`mailbox::params::PARAMED`, or passed in
/// `a0..a3` to `FUSED` `.ttinsn` code on T1). Placed in the `0x70..0x80` gap right before
/// [`PUSH_CYCLES`]. Not part of static `Descriptor::writes` so existing `POKE_RUN` descriptors
/// stay [`DESCRIPTOR_WORDS`] (19) words.
pub const ARG_COUNT: u32 = 4;
pub const ARG: u64 = MAILBOX_BASE + 0x70;

/// Total size the firmware may assume is its own.
pub const MAILBOX_SIZE: u64 = 0x80;
const _: () = assert!(ARG + 4 * ARG_COUNT as u64 == MAILBOX_BASE + MAILBOX_SIZE);

/// Wall-clock cycles the last run spent pushing instruction words, written by a
/// `profile` image's runner before it acknowledges, 0 unless its [`TRACE`] has
/// [`trace_word::PUSH`]. Past [`MAILBOX_SIZE`], so no `POKE` reaches it: only the
/// runner writes it, and the data mover reads it.
pub const PUSH_CYCLES: u64 = MAILBOX_BASE + 0x80;
/// Wall-clock cycles the last run waited, after pushing, for the coprocessor to
/// retire what it pushed: as [`PUSH_CYCLES`]. A run whose pushes are the
/// bottleneck waits little here.
pub const DRAIN_CYCLES: u64 = MAILBOX_BASE + 0x84;
/// Instruction words the last run's runner read and pushed, as [`PUSH_CYCLES`]: with it, whether
/// the pushing ran at the runner's rate (~3.3 cycles a word on silicon, push-bound) or stalled on
/// a full instruction FIFO (the backend, or a semaphore it waits on, set the pace). Fused code's
/// words are not counted.
pub const PUSH_WORDS: u64 = MAILBOX_BASE + 0x88;
/// Wall-clock cycles the last streamed run waited on its stream before each batch's push (T0's
/// input wait, T2's output reserve; 0 for the math role), as [`PUSH_CYCLES`].
pub const WAIT_CYCLES: u64 = MAILBOX_BASE + 0x8C;
/// Wall-clock cycles the last streamed run spent retiring its batches with the other two roles
/// (the runner's `Turns::meet`), as [`PUSH_CYCLES`]: what a batch costs for the roles
/// sharing configuration and semaphores.
pub const RETIRE_CYCLES: u64 = MAILBOX_BASE + 0x90;
/// A role's run totals, in order from [`PUSH_CYCLES`]: push, drain, words, wait, retire
/// (`role::Mailbox::role_total`). RISCV B appends each role's to a batch log record
/// (`crate::dm::BATCH_LOG`).
pub const ROLE_TOTAL_WORDS: u32 = 5;
const _: () = assert!(PUSH_CYCLES >= MAILBOX_BASE + MAILBOX_SIZE);
const _: () = assert!(DRAIN_CYCLES == PUSH_CYCLES + 4 && PUSH_WORDS == PUSH_CYCLES + 8);
const _: () = assert!(WAIT_CYCLES == PUSH_CYCLES + 12 && RETIRE_CYCLES == PUSH_CYCLES + 16);
const _: () = assert!(PUSH_CYCLES + 4 * ROLE_TOTAL_WORDS as u64 <= MAILBOX_BASE + guard::OFFSET);

/// A streamed run's batch table, written by a `profile` image's T0 and T2 runners when their
/// [`TRACE`] has [`trace_word::BATCHES`], before they acknowledge; the data mover copies it into
/// its batch log after the kernel's `ROLES_DONE` (`trace::BATCH_BASE`) and then clears its count.
///
/// Word 0 is the run's batch count (all of them, even past [`BATCH_TIMES_MAX`]); then, for each
/// of the first [`BATCH_TIMES_MAX`] batches, [`BATCH_TIME_WORDS`] reads of the timestamper's
/// counter (`tensix::timestamper::WALL_CLOCK_L`, the low word of the counter the timestamper
/// stamps events with):
/// - T0: entering its input wait, the wait returning (the batch's data is in L1), and its pop
///   (the batch unpacked);
/// - T2: entering its output reserve, the reserve returning (NC freed a slot), and its push (the
///   batch packed).
///
/// Between the guard block and the dump, so neither `POKE`s nor a descriptor reach it.
pub const BATCH_TIMES: u64 = MAILBOX_BASE + 0x180;
/// Batches a [`BATCH_TIMES`] table holds: a pair's most (`tt_kernels`'s `GROUP_MAX`).
pub const BATCH_TIMES_MAX: u32 = 40;
/// Clock reads a batch in [`BATCH_TIMES`].
pub const BATCH_TIME_WORDS: u32 = 3;
/// Bytes of [`BATCH_TIMES`].
pub const BATCH_TIMES_BYTES: u64 = 4 * (1 + BATCH_TIMES_MAX * BATCH_TIME_WORDS) as u64;
const _: () = assert!(BATCH_TIMES >= MAILBOX_BASE + guard::OFFSET + guard::Guard::BYTES);
const _: () = assert!(BATCH_TIMES + BATCH_TIMES_BYTES <= DUMP);

/// A program's block repeats: with [`loops::LOOPED`] set in its length
/// ([`PROGRAM_LEN`], a `KERNEL` entry's), the program's first word is how
/// many entries follow ([`loops::entry`], at most [`loops::MAX`]), and the
/// code after them; the runner pushes each `[start, start + len)` of the code
/// `count` times where it is stored once -- how an SFPU row loop too long for
/// the replay buffer (`frontend::REPLAY_BUFFER`) runs without being unrolled
/// into the program slot. Metadata stored with the program, not instructions,
/// and not a descriptor word: it travels with the program through the
/// program cache and a `KERNEL` entry, so kernels with different loops queue
/// back to back under one descriptor.
pub mod loops {
    /// Set in a program length: a loop header leads the program.
    pub const LOOPED: u32 = 1 << 31;
    /// Entries a program may have.
    pub const MAX: usize = 4;
    /// Bits of each field: `start` in 0..13, `len` in 13..25, `count - 1` in
    /// 25..32.
    pub const START_BITS: u32 = 13;
    pub const LEN_BITS: u32 = 12;
    pub const COUNT_BITS: u32 = 7;

    /// `[start, start + len)` pushed `count` times: `None` if a field does not
    /// fit (`start < 8192`, `1 <= len < 4096`, `1 <= count <= 128`).
    pub const fn entry(start: u32, len: u32, count: u32) -> Option<u32> {
        if start >= 1 << START_BITS
            || len == 0
            || len >= 1 << LEN_BITS
            || count == 0
            || count > 1 << COUNT_BITS
        {
            return None;
        }
        Some(start | (len << START_BITS) | ((count - 1) << (START_BITS + LEN_BITS)))
    }

    /// `(start, len, count)` of an [`entry`].
    pub const fn decode(e: u32) -> (u32, u32, u32) {
        (
            e & ((1 << START_BITS) - 1),
            (e >> START_BITS) & ((1 << LEN_BITS) - 1),
            (e >> (START_BITS + LEN_BITS)) + 1,
        )
    }
}

/// Runtime parameter descriptor table for a cached role program: with [`params::PARAMED`] set in
/// its length (`PROGRAM_LEN`, a `KERNEL`/`LAUNCH` entry's), the program starts with
/// `[count, entry_0, ..., entry_{count-1}]` (`1 <= count <= params::MAX`), ahead of any
/// [`loops`] header and the code. The runner reads [`ARG`]`[0..4]` from its mailbox and applies
/// each entry on the fly (never writing to `PROGRAM_CACHE`):
/// - [`params::Kind::ReplaceWord`]: replaces `code[target]` with `ARG[arg_idx]`;
/// - [`params::Kind::ReplaceLo16`]: replaces low 16 bits of `code[target]` with
///   `ARG[arg_idx] & 0xffff` (or `>> 16` when `shift16` is true — e.g. `SFPLOADI` hi/lo);
/// - [`params::Kind::LoopCount`]: overrides `loops[target].count` with `ARG[arg_idx]`
///   (`1..=LOOP_COUNT_MAX`).
pub mod params {
    /// Set in a program length: a parameter header leads the program.
    pub const PARAMED: u32 = 1 << 28;
    /// Most parameter entries a program header may hold.
    pub const MAX: usize = 8;
    /// Largest runtime loop count accepted for [`Kind::LoopCount`].
    pub const LOOP_COUNT_MAX: u32 = 4096;

    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    #[repr(u32)]
    pub enum Kind {
        ReplaceWord = 0,
        ReplaceLo16 = 1,
        LoopCount = 2,
    }

    /// Encode one parameter header word: `target` in bits `0..16`, reserved bits `16..25` zero,
    /// `shift16` in bit `25` (only for [`Kind::ReplaceLo16`]), `arg_idx` (`0..4`) in bits `26..28`,
    /// `kind` (`0..=2`) in bits `28..31`, bit `31` zero.
    pub const fn entry(kind: Kind, arg_idx: u32, shift16: bool, target: u32) -> Option<u32> {
        if arg_idx >= super::ARG_COUNT || target >= (1 << 16) {
            return None;
        }
        if shift16 && !matches!(kind, Kind::ReplaceLo16) {
            return None;
        }
        Some(target | ((shift16 as u32) << 25) | (arg_idx << 26) | ((kind as u32) << 28))
    }

    /// Decode a parameter header word into `(kind, arg_idx, shift16, target)`.
    pub const fn decode(e: u32) -> Option<(Kind, u32, bool, u32)> {
        if (e & (1 << 31)) != 0 || ((e >> 16) & 0x1ff) != 0 {
            return None;
        }
        let target = e & 0xffff;
        let shift16 = ((e >> 25) & 1) != 0;
        let arg_idx = (e >> 26) & 3;
        let kind = match (e >> 28) & 7 {
            0 => Kind::ReplaceWord,
            1 => Kind::ReplaceLo16,
            2 => Kind::LoopCount,
            _ => return None,
        };
        if shift16 && !matches!(kind, Kind::ReplaceLo16) {
            return None;
        }
        Some((kind, arg_idx, shift16, target))
    }
}

/// Where the host points the timestamper's event buffer: after the mailboxes,
/// 1024 events. Sized for a profiled list (`trace`): the mover records
/// two events per list entry or record, never per expanded move, and each
/// role three per run, so a full list of records with a kernel apiece fits.
pub const TRACE_BUFFER: u64 = MAILBOX_REGION_END;
/// Bytes in [`TRACE_BUFFER`].
pub const TRACE_BUFFER_BYTES: u64 = 1024 * crate::tensix::timestamper::EVENT_BYTES;

/// What the firmware traces. A token is 29 bits: the event in bits 0..8, its
/// source in bits 8..12 (a Tensix thread's role runner, or the data mover),
/// and a detail in bits 12..29 (for the mover, the entry's op or record
/// kind). A role's tokens have no detail, so `token >> 8` is still its thread.
pub mod trace {
    /// The firmware has read its mailbox and is about to push.
    pub const START: u32 = 1;
    /// The last instruction word has been pushed.
    pub const PUSHED: u32 = 2;
    /// The coprocessor has retired the program.
    pub const RETIRED: u32 = 3;
    /// A resident runner saw a new generation, before reading its
    /// descriptor. Only on a resident run after the first.
    pub const WOKE: u32 = 4;
    /// A resident runner acknowledged its generation (`Dst` dumped, `DONE`
    /// about to be stored).
    pub const ACKED: u32 = 5;

    /// The data mover (`crate::dm`) began a list.
    pub const LIST_BEGIN: u32 = 16;
    /// The data mover finished a list, every move in it landed.
    pub const LIST_END: u32 = 17;
    /// The mover began a list entry or op record; the detail is its op
    /// (`crate::dm::op`) or record kind (`crate::dm::record`) in bits 0..8, and what tells
    /// entries of one op apart in bits 8..12 (`crate::dm::entry_detail`).
    pub const ENTRY_BEGIN: u32 = 18;
    /// The mover finished the entry or record it last began. Moves it issued
    /// may still be in flight: only a `KERNEL`, `WAIT` or `COMPUTE` entry, and
    /// the list's end, wait for them.
    pub const ENTRY_END: u32 = 19;
    /// The mover posted a `KERNEL`'s generation to the three roles; the
    /// detail is the generation.
    pub const KICK: u32 = 20;
    /// The mover saw all three roles acknowledge the generation it last
    /// posted.
    pub const ROLES_DONE: u32 = 21;
    /// Requests of the list just ended waited for room under the in-flight
    /// cap (`crate::noc::niu::InFlight`); the detail is the cycles they
    /// waited in all, saturated at [`DETAIL_MAX`]. One per list, after its
    /// `LIST_END`, and only when something waited.
    pub const THROTTLE: u32 = 22;
    /// After a stamped `ROLES_DONE`: the math role's [`super::PUSH_CYCLES`] for
    /// the kernel, in units of `1 << PUSH_UNIT_SHIFT` cycles, saturated at [`DETAIL_MAX`].
    /// Only when the role measured them (`super::trace_word::PUSH`).
    pub const ROLE_PUSH: u32 = 23;
    /// The math role's [`super::DRAIN_CYCLES`], as [`ROLE_PUSH`].
    pub const ROLE_DRAIN: u32 = 24;
    /// The math role's [`super::PUSH_WORDS`], in units of `1 << PUSH_UNIT_SHIFT` words.
    pub const ROLE_WORDS: u32 = 25;
    /// Cycles a [`ROLE_PUSH`] or [`ROLE_DRAIN`] detail counts: 64, so a detail
    /// holds ~8.4 million (about 6 ms at 1.35 GHz).
    pub const PUSH_UNIT_SHIFT: u32 = 6;
    /// RISCV B's GDDR read bytes issued since its last `READ_BYTES` mark (or since the mark
    /// before, unstamped, outside the window), in units of `1 << READ_UNIT_SHIFT` bytes, at
    /// most [`DETAIL_MAX`]; what does not fit (under a unit, or past the most) carries to the
    /// next mark. B marks at
    /// each `BARRIER`'s begin and end whose barriers meet the window, at a traced list's
    /// begin, and when a queued prefetch starts and when its last read is issued: with each
    /// mark's time, a unit's issue curve, which the profile mode sums into the card's read
    /// rate over a replay (`tt_kernels::profile_mode`).
    pub const READ_BYTES: u32 = 26;
    /// Bytes a [`READ_BYTES`] detail counts: 64, so a detail holds ~8.4 MB.
    pub const READ_UNIT_SHIFT: u32 = 6;
    /// After a stamped `ROLES_DONE` whose kernel was a streamed run with batch tables
    /// (`super::BATCH_TIMES`, `super::trace_word::BATCHES`): RISCV B copied T0's and T2's
    /// tables into its batch log (`crate::dm::BATCH_LOG`) as one record, and the detail is
    /// the record's word offset there, or [`BATCH_LOG_FULL`] if it did not fit. The stamp's
    /// counter anchors the record's clock reads, which are the same counter's low word.
    ///
    /// Only this one stamp goes through the timestamper: stamped back to back after a
    /// kernel, the tables' times came out repeated and lost on card 0 and card 1 (the same
    /// event four times 64 cycles apart, later ones missing; `1793636433` and the pipeline
    /// gate's debugging runs), while plain stores to L1 are not.
    pub const BATCH_BASE: u32 = 27;
    /// The host's, never stamped: in place of a [`BATCH_BASE`], its record from the batch log
    /// (`tt_kernels::profile_mode::splice_batch_log`). The detail is the record's header: its
    /// batches, with [`BATCH_TRUNCATED`] and [`BATCH_MISMATCHED`]. [`BATCH_TIME`]s follow.
    pub const BATCH_TABLE: u32 = 28;
    /// The host's, never stamped: one clock read of a [`BATCH_TABLE`], whose counter is the
    /// read itself; in order, each batch's three T0 reads, then its three T2 reads.
    pub const BATCH_TIME: u32 = 29;
    /// The host's, never stamped: in place of a [`BATCH_BASE`] naming a record an earlier base
    /// of the same drain already named, a copy the timestamper repeated (a record is named once).
    pub const BATCH_REPEAT: u32 = 30;
    /// The host's, never stamped: one record of RISCV NC's entry log (`crate::dm::nc_log`), placed
    /// on the tile's counter (`tt_kernels::profile_mode::splice_nc_log`); the detail is its tag.
    pub const NC_RECORD: u32 = 31;
    /// The host's, never stamped: NC's entry log lost this many records (it was full), after its
    /// last [`NC_RECORD`].
    pub const NC_LOST: u32 = 32;
    /// The host's, never stamped: one role's run total from a batch log record's tail, after its
    /// [`BATCH_TIME`]s: T0's [`super::ROLE_TOTAL_WORDS`], then T1's, then T2's, each in units of
    /// `1 << PUSH_UNIT_SHIFT`, rounded, saturated at [`DETAIL_MAX`].
    pub const BATCH_TOTAL: u32 = 33;
    /// RISCV B, inside a stamped `BARRIER` entry with `crate::dm::trace_mode::RELEASE`: one phase
    /// of the barrier, the detail `phase | cycles << RELEASE_CYCLES_SHIFT` (`cycles` saturated at
    /// [`RELEASE_CYCLES_MAX`]): [`release::ISSUE`], [`release::LANDED`], [`release::DETECT`],
    /// [`release::ACKS`], [`release::RELEASED`], [`release::SEEN`].
    pub const RELEASE: u32 = 34;
    /// Where a [`RELEASE`] detail's cycles start.
    pub const RELEASE_CYCLES_SHIFT: u32 = 3;
    /// The most cycles a [`RELEASE`] detail holds.
    pub const RELEASE_CYCLES_MAX: u32 = DETAIL_MAX >> RELEASE_CYCLES_SHIFT;

    /// A [`RELEASE`] stamp's phase (its detail's low bits). Each is stamped as it happens, on the
    /// stamping unit's own clock.
    pub mod release {
        /// The unit's arrival is about to be issued (its moves have landed); cycles 0.
        pub const ISSUE: u32 = 0;
        /// The arrival's atomic increment has been acknowledged; cycles 0.
        pub const LANDED: u32 = 1;
        /// Unit 0 has seen its counter reach the target; cycles: since its check before, which
        /// had not (0 at the first check): the most its sight lagged the last arrival's landing.
        pub const DETECT: u32 = 2;
        /// Unit 0's last release's acknowledgements are in, before its multicast; cycles 0.
        pub const ACKS: u32 = 3;
        /// Unit 0's multicast of the release has been issued; cycles 0.
        pub const RELEASED: u32 = 4;
        /// Another unit has seen its release word (or, polling, unit 0's counter) reach the
        /// target; cycles: since its check before, which had not (0 at the first).
        pub const SEEN: u32 = 5;
        /// The bits a phase takes.
        pub const MASK: u32 = 7;
    }
    /// A batch log record's header flag: the run had more batches than the record holds.
    pub const BATCH_TRUNCATED: u32 = 1 << 15;
    /// A batch log record's header flag: T0's and T2's batch counts differ.
    pub const BATCH_MISMATCHED: u32 = 1 << 16;
    /// [`BATCH_BASE`]'s flag: the record did not fit the batch log, so it was not kept.
    pub const BATCH_LOG_FULL: u32 = 1 << 16;

    /// The source of the data mover's events. Role runners use their Tensix
    /// thread, 0..3.
    pub const MOVER: u32 = 3;

    /// Bits a detail may use.
    pub const DETAIL_MAX: u32 = (1 << 17) - 1;

    /// The token for `event` on `thread`.
    pub const fn token(thread: u32, event: u32) -> u32 {
        (thread << 8) | event
    }

    /// The token for `event` from `source` with `detail` (masked to
    /// [`DETAIL_MAX`]).
    pub const fn token_with(source: u32, event: u32, detail: u32) -> u32 {
        ((detail & DETAIL_MAX) << 12) | ((source & 0xf) << 8) | (event & 0xff)
    }

    /// `(source, event)` from a token.
    pub const fn split(token: u32) -> (u32, u32) {
        ((token >> 8) & 0xf, token & 0xff)
    }

    /// The detail of a token.
    pub const fn detail(token: u32) -> u32 {
        token >> 12
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn tokens_round_trip_and_fit_29_bits() {
            let t = token_with(MOVER, ENTRY_BEGIN, 0x12);
            assert_eq!(split(t), (MOVER, ENTRY_BEGIN));
            assert_eq!(detail(t), 0x12);
            assert!(token_with(0xf, 0xff, DETAIL_MAX) < 1 << 29);
            // A role's token is what it always was.
            assert_eq!(token(2, RETIRED), token_with(2, RETIRED, 0));
            assert_eq!(split(token(2, RETIRED)), (2, RETIRED));
        }
    }
}

/// Where Tensix instruction streams are staged by the host: one fixed slot per
/// mailbox, the single-core one first and then one per role.
///
/// The descriptor lives in the mailbox; the program itself does not, because it is
/// unbounded in a way the mailbox is not. Putting it here is what makes the corpus
/// firmware generic: the host encodes a program with `tt_isa::isa`, writes the
/// words, and the same image runs it. Adding an instruction to the corpus is then a
/// host-side test case rather than a firmware change.
///
/// The slots are fixed rather than named by an address the host writes, so the
/// firmware never pushes from wherever a stale or corrupt pointer says. They were
/// once 256 words inside each mailbox, which a 32x32 matmul outgrows several times
/// over: its flushed configuration alone is a hundred-odd.
///
/// They sit right after the data arena (`crate::l1::DATA`) and before the
/// mailboxes, so a trace -- which runs every kernel from the program cache and
/// leaves the slots idle -- can plan into them as one arena with `DATA`
/// (`crate::l1::TRACE_ARENA`).
pub const PROGRAM_REGION: u64 = 0x0011_6000;
/// Bytes in one program slot.
pub const PROGRAM_SLOT: u64 = 0x8000;
/// Slots: the single-core mailbox's, then one per Tensix thread.
pub const PROGRAM_SLOTS: u64 = 4;
/// End of the program region.
pub const PROGRAM_REGION_END: u64 = PROGRAM_REGION + PROGRAM_SLOTS * PROGRAM_SLOT;
/// The single-core mailbox's program.
pub const PROGRAM: u64 = PROGRAM_REGION;
/// Most instructions a program may hold.
pub const PROGRAM_MAX: u32 = (PROGRAM_SLOT / 4) as u32;

/// Where the firmware copies `Dst` rows for the host to read.
///
/// `Dst` is not reachable over the NoC, so this is the only way a host sees a
/// compute result. Sixteen 32-bit datums per row.
pub const DUMP: u64 = MAILBOX_BASE + 0x400;
/// Most `Dst` rows a run may copy out.
pub const DUMP_MAX_ROWS: u32 = 16;
/// Datums in one `Dst` row.
pub const DUMP_ROW_WORDS: u32 = 16;

/// Byte offset of `Dst` row `row`, datum `column`, within [`DUMP`].
pub const fn dump_offset(row: u32, column: u32) -> u64 {
    DUMP + ((row * DUMP_ROW_WORDS + column) as u64) * 4
}

/// L1 the development probes own, which no shipped image touches: the instruction-cache probes'
/// timings ([`icache_results`]) and the `.ttinsn` experiment's block ([`TTINSN_SCRATCH`]).
pub const PROBE_SCRATCH: u64 = MAILBOX_BASE + 0x3400;
/// [`PROBE_SCRATCH`]'s length.
pub const PROBE_SCRATCH_BYTES: u64 = 0x600;
/// Where instruction-cache probe `i` (B, NC, T0, T1, T2) writes its timings: 0x100 bytes each.
pub const fn icache_results(i: u64) -> u64 {
    PROBE_SCRATCH + i * 0x100
}
/// The `.ttinsn` experiment's block (`tt-firmware` `bin/ttinsn_t1.rs`).
pub const TTINSN_SCRATCH: u64 = PROBE_SCRATCH + 0x500;
const _: () = assert!(icache_results(5) <= TTINSN_SCRATCH);
/// Where the instruction-cache geometry probe (`icache_alias_b`, `icache_alias_nc`) writes its
/// rows: over [`icache_results`]' slots, since the probes run one at a time.
pub const ICACHE_ALIAS_RESULTS: u64 = PROBE_SCRATCH;
/// [`ICACHE_ALIAS_RESULTS`]' length.
pub const ICACHE_ALIAS_BYTES: u64 = TTINSN_SCRATCH - PROBE_SCRATCH;
const _: () = assert!(TTINSN_SCRATCH + 0x100 <= PROBE_SCRATCH + PROBE_SCRATCH_BYTES);

// Compile-time rather than a test: if the mailbox ever moved past the end of L1,
// every access to it would be out of bounds, and that should stop the build rather
// than fail a test run.
const _: () = assert!(MAILBOX_BASE + MAILBOX_SIZE <= crate::tensix::L1_SIZE);
const _: () = assert!(PROGRAM_REGION_END <= crate::tensix::L1_SIZE);
const _: () = assert!(PROGRAM_REGION % 16 == 0 && PROGRAM_SLOT % 16 == 0);
const _: () =
    assert!(dump_offset(DUMP_MAX_ROWS - 1, DUMP_ROW_WORDS - 1) + 4 <= crate::tensix::L1_SIZE);
// The descriptor words have to stay inside the mailbox the firmware owns.
const _: () = assert!(DUMP_ROW_FIRST + 4 <= MAILBOX_BASE + MAILBOX_SIZE);
const _: () = assert!(TRACE + 4 <= MAILBOX_BASE + MAILBOX_SIZE);
const _: () = assert!(PUSH_WINDOW + 4 <= MAILBOX_BASE + MAILBOX_SIZE);
const _: () = assert!(ACK + 4 <= MAILBOX_BASE + MAILBOX_SIZE);
const _: () = assert!(PROGRAM_ADDR + 4 <= MAILBOX_BASE + MAILBOX_SIZE);
const _: () = assert!(UNWEDGE + 4 <= MOP_CFG_VALID);
const _: () = assert!(MOP_CFG + 9 * 4 <= MAILBOX_BASE + MAILBOX_SIZE);
const _: () = assert!(TRACE_BUFFER + TRACE_BUFFER_BYTES <= crate::tensix::L1_SIZE);
const _: () = assert!(TRACE_BUFFER % 16 == 0);
const _: () = assert!(PROGRAM_REGION_END == MAILBOX_BASE && MAILBOX_BASE % 0x1000 == 0);

/// One mailbox per Tensix thread, for the three-role datapath.
///
/// tt-metal's LLK splits a kernel across the three Tensix threads -- thread 0
/// unpacks, thread 1 does math, thread 2 packs -- and so does the role harness,
/// because much of the coprocessor's state is per thread and some of it is tied
/// to a role by the hardware (`UNPACR` counts with thread 0's ADCs; see
/// `docs/learnings/ttsim-divergence.md` row 45). Each role image runs its own program and
/// reports through its own mailbox, laid out like the single-core one above:
/// the same offsets, from a per-thread base.
pub mod role {
    /// First role mailbox, after the single-core mailbox and its dump.
    pub const BASE: u64 = super::MAILBOX_BASE + STRIDE;
    /// Distance between mailboxes: the words, the guard block (`super::guard`) and the dump.
    pub const STRIDE: u64 = 0x800;

    /// The mailbox of the role that runs on Tensix thread `thread` (0, 1 or 2).
    #[derive(Copy, Clone, Debug, Eq, PartialEq)]
    pub struct Mailbox {
        base: u64,
        program: u64,
    }

    impl Mailbox {
        /// The single-core mailbox at [`super::MAILBOX_BASE`], which has the
        /// same layout.
        pub const fn single_core() -> Mailbox {
            Mailbox {
                base: super::MAILBOX_BASE,
                program: super::PROGRAM,
            }
        }
        pub const fn of(thread: u32) -> Mailbox {
            assert!(thread < 3, "there are three Tensix threads");
            Mailbox {
                base: BASE + thread as u64 * STRIDE,
                program: super::PROGRAM_REGION + (1 + thread as u64) * super::PROGRAM_SLOT,
            }
        }
        pub const fn base(self) -> u64 {
            self.base
        }
        pub const fn status(self) -> u64 {
            self.base + (super::STATUS - super::MAILBOX_BASE)
        }
        pub const fn panic_code(self) -> u64 {
            self.base + (super::PANIC_CODE - super::MAILBOX_BASE)
        }
        pub const fn unwedge(self) -> u64 {
            self.base + (super::UNWEDGE - super::MAILBOX_BASE)
        }
        pub const fn mop_cfg_valid(self) -> u64 {
            self.base + (super::MOP_CFG_VALID - super::MAILBOX_BASE)
        }
        /// Word `k` (0..9) of [`super::MOP_CFG`].
        pub const fn mop_cfg(self, k: u32) -> u64 {
            assert!(k < 9, "MopCfg is nine words");
            self.base + (super::MOP_CFG - super::MAILBOX_BASE) + 4 * k as u64
        }
        pub const fn thread_index(self) -> u64 {
            self.base + (super::THREAD_INDEX - super::MAILBOX_BASE)
        }
        pub const fn dst_access_fmt(self) -> u64 {
            self.base + (super::DST_ACCESS_FMT - super::MAILBOX_BASE)
        }
        pub const fn program_len(self) -> u64 {
            self.base + (super::PROGRAM_LEN - super::MAILBOX_BASE)
        }
        pub const fn dump_row_count(self) -> u64 {
            self.base + (super::DUMP_ROW_COUNT - super::MAILBOX_BASE)
        }
        pub const fn dump_row_first(self) -> u64 {
            self.base + (super::DUMP_ROW_FIRST - super::MAILBOX_BASE)
        }
        pub const fn trace(self) -> u64 {
            self.base + (super::TRACE - super::MAILBOX_BASE)
        }
        pub const fn push_window(self) -> u64 {
            self.base + (super::PUSH_WINDOW - super::MAILBOX_BASE)
        }
        pub const fn generation(self) -> u64 {
            self.base + (super::GENERATION - super::MAILBOX_BASE)
        }
        pub const fn ack(self) -> u64 {
            self.base + (super::ACK - super::MAILBOX_BASE)
        }
        pub const fn program_addr(self) -> u64 {
            self.base + (super::PROGRAM_ADDR - super::MAILBOX_BASE)
        }
        /// Runtime argument word `k` (`0..ARG_COUNT`) in [`super::ARG`].
        pub const fn arg(self, k: u32) -> u64 {
            assert!(k < super::ARG_COUNT, "four runtime argument words");
            self.base + (super::ARG - super::MAILBOX_BASE) + 4 * k as u64
        }
        pub const fn push_cycles(self) -> u64 {
            self.base + (super::PUSH_CYCLES - super::MAILBOX_BASE)
        }
        pub const fn drain_cycles(self) -> u64 {
            self.base + (super::DRAIN_CYCLES - super::MAILBOX_BASE)
        }
        pub const fn push_words(self) -> u64 {
            self.base + (super::PUSH_WORDS - super::MAILBOX_BASE)
        }
        /// Run total `k` (0..[`super::ROLE_TOTAL_WORDS`]): push, drain, words, wait, retire.
        pub const fn role_total(self, k: u32) -> u64 {
            assert!(k < super::ROLE_TOTAL_WORDS);
            self.push_cycles() + 4 * k as u64
        }
        /// [`super::BATCH_TIMES`]'s count word.
        pub const fn batch_count(self) -> u64 {
            self.base + (super::BATCH_TIMES - super::MAILBOX_BASE)
        }
        /// [`super::BATCH_TIMES`]'s clock read `k` (0..3) of batch `batch`.
        pub const fn batch_time(self, batch: u32, k: u32) -> u64 {
            assert!(k < super::BATCH_TIME_WORDS);
            self.batch_count() + 4 * (1 + batch * super::BATCH_TIME_WORDS + k) as u64
        }
        /// This mailbox's program slot in [`super::PROGRAM_REGION`].
        pub const fn program(self) -> u64 {
            self.program
        }
        pub const fn dump_offset(self, row: u32, column: u32) -> u64 {
            self.base + (super::dump_offset(row, column) - super::MAILBOX_BASE)
        }
    }

    // The last role's dump must stay inside L1.
    const _: () = assert!(
        Mailbox::of(2).dump_offset(super::DUMP_MAX_ROWS - 1, super::DUMP_ROW_WORDS - 1) + 4
            <= crate::tensix::L1_SIZE
    );
    // The role mailboxes end inside the mailboxes, and the last role's slot is
    // the program region's last.
    const _: () = assert!(BASE + 3 * STRIDE <= super::MAILBOX_REGION_END);
    const _: () =
        assert!(Mailbox::of(2).program() + super::PROGRAM_SLOT == super::PROGRAM_REGION_END);
    const _: () =
        assert!(super::dump_offset(super::DUMP_MAX_ROWS, 0) - super::MAILBOX_BASE <= STRIDE);
}

/// Everything a runner reads from its mailbox at the start of a run, written
/// whole ([`Descriptor::writes`]) so no field is left as an earlier run left
/// it. L1 survives between processes on silicon, so a field one writer forgets
/// is whatever the last process put there: a stale [`PROGRAM_ADDR`] once
/// pointed a tile reset's runner into the program cache, and it hung. ttsim
/// starts every process from zeroed L1, which is why it hid there.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct Descriptor {
    pub thread_index: u32,
    pub dst_access_fmt: u32,
    pub program_len: u32,
    pub dump_row_first: u32,
    pub dump_row_count: u32,
    pub trace: u32,
    pub push_window: u32,
    /// Zero: the fixed slot ([`PROGRAM_ADDR`]).
    pub program_addr: u32,
    /// [`UNWEDGE`].
    pub unwedge: u32,
    /// [`MOP_CFG`], if this run loads a MOP Expander configuration.
    pub mop_cfg: Option<[u32; 9]>,
}

/// Words a [`Descriptor`] writes.
pub const DESCRIPTOR_WORDS: usize = 19;

impl Descriptor {
    /// `(address, value)` for every field, in `mb`. The MOP words are written
    /// whether or not the run loads them, so two descriptors compare word by
    /// word (a queued kernel's configuration must not change under it).
    pub const fn writes(&self, mb: role::Mailbox) -> [(u64, u32); DESCRIPTOR_WORDS] {
        let (valid, cfg) = match self.mop_cfg {
            Some(c) => (1, c),
            None => (0, [0; 9]),
        };
        [
            (mb.thread_index(), self.thread_index),
            (mb.dst_access_fmt(), self.dst_access_fmt),
            (mb.program_len(), self.program_len),
            (mb.dump_row_first(), self.dump_row_first),
            (mb.dump_row_count(), self.dump_row_count),
            (mb.trace(), self.trace),
            (mb.push_window(), self.push_window),
            (mb.program_addr(), self.program_addr),
            (mb.unwedge(), self.unwedge),
            (mb.mop_cfg_valid(), valid),
            (mb.mop_cfg(0), cfg[0]),
            (mb.mop_cfg(1), cfg[1]),
            (mb.mop_cfg(2), cfg[2]),
            (mb.mop_cfg(3), cfg[3]),
            (mb.mop_cfg(4), cfg[4]),
            (mb.mop_cfg(5), cfg[5]),
            (mb.mop_cfg(6), cfg[6]),
            (mb.mop_cfg(7), cfg[7]),
            (mb.mop_cfg(8), cfg[8]),
        ]
    }
}

/// Values written to [`STATUS`].
///
/// Distinctive constants rather than small integers, so that a zero, a stale
/// value, or a misaddressed read is never mistaken for a real status. L1 contents
/// are undefined before firmware runs.
pub mod status {
    /// Firmware reached `_start` and finished its prologue.
    pub const RUNNING: u32 = 0x5747_0001;
    /// Firmware completed its work; [`super::RESULT`] is valid.
    pub const DONE: u32 = 0x5747_0002;
    /// Firmware panicked; [`super::PANIC_CODE`] says where.
    ///
    /// `ebreak` halts the core and needs an external agent to resume it, so it
    /// cannot back Rust's panic path. Publishing a status word and spinning is what
    /// replaces it.
    pub const PANICKED: u32 = 0x5747_DEAD;
}

/// Identifies the panic site. Kept small and hand-assigned: formatting a message
/// on a core with no allocator and 4 KiB of stack is not worth the code size.
pub mod panic_code {
    /// `panic!` was reached in firmware code.
    pub const EXPLICIT: u32 = 1;
    /// A checked arithmetic operation or bounds check failed.
    pub const ARITHMETIC: u32 = 2;
    /// Instruction gathering was still on after the firmware turned it off:
    /// reading `cfg0` back showed `DisTriscCache` clear
    /// (`tt_firmware::disable_gathering`).
    pub const GATHERING_STILL_ON: u32 = 3;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mailbox_clears_every_default_reset_pc() {
        for core in crate::tensix::Core::ALL {
            assert!(
                (core.default_reset_pc() as u64) < MAILBOX_BASE,
                "{} starts at {:#x}, which collides with the mailbox",
                core.name(),
                core.default_reset_pc()
            );
        }
    }

    #[test]
    fn every_mailbox_has_its_own_program_slot() {
        let all = [
            role::Mailbox::single_core(),
            role::Mailbox::of(0),
            role::Mailbox::of(1),
            role::Mailbox::of(2),
        ];
        for (i, a) in all.iter().enumerate() {
            let a_end = a.program() + PROGRAM_SLOT;
            assert!(a.program() >= PROGRAM_REGION && a_end <= PROGRAM_REGION_END);
            for b in &all[i + 1..] {
                assert!(a_end <= b.program() || b.program() + PROGRAM_SLOT <= a.program());
            }
            // Nothing else the host stages lands in a slot.
            assert!(a.dump_offset(0, 0) >= PROGRAM_REGION_END);
        }
    }

    /// A descriptor names every word the runner reads before pushing: the
    /// ones from [`THREAD_INDEX`] to [`PUSH_WINDOW`], [`PROGRAM_ADDR`],
    /// [`UNWEDGE`] and the MOP configuration.
    #[test]
    fn a_descriptor_writes_every_word_the_runner_reads() {
        let mb = role::Mailbox::single_core();
        let mut at = Descriptor::default().writes(mb).map(|w| w.0);
        at.sort_unstable();
        let mut want = [
            THREAD_INDEX,
            DST_ACCESS_FMT,
            PROGRAM_LEN,
            DUMP_ROW_COUNT,
            DUMP_ROW_FIRST,
            TRACE,
            PUSH_WINDOW,
            PROGRAM_ADDR,
            UNWEDGE,
            MOP_CFG_VALID,
            MOP_CFG,
            MOP_CFG + 4,
            MOP_CFG + 8,
            MOP_CFG + 12,
            MOP_CFG + 16,
            MOP_CFG + 20,
            MOP_CFG + 24,
            MOP_CFG + 28,
            MOP_CFG + 32,
        ];
        want.sort_unstable();
        assert_eq!(at, want);
    }

    #[test]
    fn loop_entries_round_trip_and_refuse_what_does_not_fit() {
        for (s, l, c) in [(0, 1, 1), (8191, 4095, 128), (17, 295, 32), (3, 300, 64)] {
            assert_eq!(loops::decode(loops::entry(s, l, c).unwrap()), (s, l, c));
        }
        for (s, l, c) in [
            (8192, 1, 1),
            (0, 0, 1),
            (0, 4096, 1),
            (0, 1, 0),
            (0, 1, 129),
        ] {
            assert_eq!(loops::entry(s, l, c), None, "{s} {l} {c}");
        }
    }

    #[test]
    fn status_values_are_distinct_and_not_plausible_garbage() {
        let all = [status::RUNNING, status::DONE, status::PANICKED];
        for (i, a) in all.iter().enumerate() {
            assert_ne!(*a, 0, "zero is what uninitialised L1 may read as");
            assert_ne!(*a, u32::MAX, "all-ones is what an absent device reads as");
            for b in &all[i + 1..] {
                assert_ne!(a, b);
            }
        }
    }
}
