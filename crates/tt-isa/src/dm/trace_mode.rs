//! [`super::TRACE`]'s non-zero values.

/// Every list, entry and record, as the host has always asked for: two timestamper stores around each
/// entry, which also keep a run of reads out of the tight loop (the cost of tracing: ~94 cycles an
/// encoded read, `docs/learnings/performance-log.md`, "What bounds one tile's read rate").
pub const FULL: u32 = 1;
/// The list's own begin and end and every entry but a plain or encoded read (a barrier's release, a
/// kernel, a wait): what a benchmark that times lists needs, with the reads running as they do untraced.
pub const LISTS: u32 = 2;
/// The outermost list's begin and end and only the entries that bound an op's phases: its control
/// (`LAUNCH`, `KERNEL`, `CB`, `POKE`), its kernels' wait (`KERNEL_WAIT`) and its barrier (`BARRIER`).
/// Data entries are not stamped (the span less the rest is their time), so an op costs ~8 events, not
/// ~25, and reads keep their untraced fast path: the profile mode's default
/// (`tt_kernels::profile`).
pub const OPS: u32 = 3;

/// What B stamps, in `OPS` mode, as an entry headed by this op around each of a
/// trace's fetches from GDDR: a chunk of its stream, or of a `PAIR_CALL`'s reader section (the
/// read and the wait for it). No entry is headed by `CALL` (a stream's `CALL` is refused), so
/// the stamp is never a real entry's.
pub const FETCH: u32 = super::op::CALL;
/// What B stamps, in `OPS` mode, as an entry headed by this op around its wait for
/// NC to finish a pair's writer section (its fetch and its writes). A `PAIR_CALL` entry itself
/// is never stamped, so the stamp is never a real entry's.
pub const WRITER_WAIT: u32 = super::op::PAIR_CALL;
/// What B stamps, in `OPS` mode, as an entry headed by this op around a prefetch `WAIT`
/// ([`super::WAIT_PREFETCH`]): issuing the queued prefetch's last reads and waiting for them to
/// land. `OPS` stamps no `WAIT` as itself, so there the stamp is the prefetch's; `FULL` stamps
/// every `WAIT`, and the host counts those as data.
pub const PREFETCH_WAIT: u32 = super::op::WAIT;
/// What B stamps, in `OPS` mode, as an entry headed by `PAIR_CALL` with argument 1
/// ([`super::entry_arg`]) around a pair's start: its checks of NC's state, the pair's
/// dataflow initialized, and the writer section posted to NC. [`WRITER_WAIT`] is the same op
/// with argument 0; no `PAIR_CALL` entry is stamped as itself.
pub const PAIR_START: u32 = super::op::PAIR_CALL | 1 << 8;
/// What B stamped, in `OPS` mode, as an entry headed by `CALL` with argument 1 around a trace
/// chunk's patch pass (a replay's generation and barrier bases written into the chunk).
/// No firmware stamps it since 2026-12-18: the mover adds the bases to each entry as it runs
/// it, and the pass is gone. Kept so the profile mode still reads older dumps.
pub const PATCH: u32 = super::op::CALL | 1 << 8;
/// What B stamps, in `OPS` mode, as an entry headed by `CALL` with argument 2 around issuing
/// the next pair's first reader chunk ahead of it (the mover's `fetch_ahead`): once an outer
/// chunk has landed, and after a pair's reader section, before its wait for its writer.
pub const READ_AHEAD: u32 = super::op::CALL | 2 << 8;

/// The bits of [`super::TRACE`] that hold the mode (`FULL`, `LISTS`, `OPS`); the bits above
/// are flags, read by B alone.
pub const MODE: u32 = 0xff;
/// Flag, with `OPS`: B also stamps its `WAIT_CREDIT` and `CREDIT` entries
/// ([`ops_stamped_with`]), each with the credit word it names
/// ([`super::entry_detail`]): the profile mode's pipeline detail, which times a reader's
/// wait for a multicast strip and its frees.
pub const CREDITS: u32 = 1 << 8;
/// Flag: B arms RISCV NC's entry log ([`super::nc_log`]) for each pair whose reader section it
/// runs inside the window, and disarms it for the others, through NC's own [`super::TRACE`]
/// word (`Mover::NC.at(TRACE)`), whose mode bits stay zero: NC never stamps.
pub const NC_LOG: u32 = 1 << 9;
/// Flag, with `OPS`: B also stamps each stamped barrier's phases
/// (`crate::mailbox::trace::RELEASE`): its arrival issued and landed, and the release, from
/// unit 0's sight of the count through its multicast to each unit's sight of the release.
/// The profile mode's release detail (`tt_kernels::profile_mode::Detail::Release`).
pub const RELEASE: u32 = 1 << 10;
/// Flag: B keeps its totals ([`super::b_totals`]), one row a barrier inside the window. Not with
/// [`NC_LOG`] or the batch tables, whose log the rows lie in.
pub const TOTALS: u32 = 1 << 11;
/// Flag, with [`TOTALS`]: B also times every list entry by what it is
/// ([`super::b_totals::of_entry`]), not only its records. Two clock reads and a sum an entry,
/// ~94 cycles on card 0 (`step403_mover_totals`), so ops bound by their entries run slower:
/// asked for alone (`TT_PROFILE_ENTRIES=1`), never by a plain profile.
pub const ENTRIES: u32 = 1 << 12;

/// Is an entry headed by `op` stamped in `OPS` mode?
pub const fn ops_stamped(op: u32) -> bool {
    matches!(
        op,
        super::op::BARRIER
            | super::op::KERNEL_WAIT
            | super::op::LAUNCH
            | super::op::KERNEL
            | super::op::CB
            | super::op::POKE
            | super::record::POKE_RUN
    )
}

/// Is an entry headed by `op` stamped in `OPS` mode, with the [`CREDITS`] flag if `credits`?
pub const fn ops_stamped_with(op: u32, credits: bool) -> bool {
    ops_stamped(op) || (credits && matches!(op, super::op::WAIT_CREDIT | super::op::CREDIT))
}
