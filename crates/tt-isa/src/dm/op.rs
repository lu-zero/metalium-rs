//! The ops of a list's plain entries: word 0 of each ([`super::Entry`] is one decoded).

/// Shared packet: `[PAIR, reader_entries, writer_entries, capacity,
/// barrier_trailers, 0, 0, 0]`, then reader, writer and optional barrier.
pub const PAIR: u32 = 0x40;
/// Retained region: `[PAIR_CALL, read_ch, read_off, read_count,
/// write_ch, write_off, write_count, capacity]`. Only B starts the pair.
pub const PAIR_CALL: u32 = 0x41;
/// Buffer action: `[CB, stream, action, capacity, 0, 0, 0, 0]`, `stream`
/// 0 for the input credits, 1 for the output's, 2 for a transfer's
/// ([`crate::dataflow::Stream`]).
pub const CB: u32 = 0x42;
/// NC descriptor: run immutable writer entries from B's list ring.
pub const SHARED: u32 = 0x43;
/// B waits on a counter: `[RELEASED, target_u16, which, 0, ...]`
/// ([`crate::dataflow::Release`]). `which` 0 waits for `target` output
/// batches written out and released by NC; 1 for `target` output batches
/// packed by T2 (their pack retired, whatever NC is still writing); 2 for
/// `target` transfer batches written out and released by NC.
pub const RELEASED: u32 = 0x44;
/// DRAM -> L1.
pub const READ: u32 = 1;
/// Copy aligned words inside the data arena: [COPY_WORDS, src, dst,
/// count, src_stride, dst_stride, reps, rep_strides]. Strides are in bytes. B waits
/// for preceding reads before copying; this performs no arithmetic.
///
/// `reps` 0 copies once (then `rep_strides` is 0); 2 to [`COPY_REPS_MAX`] repeats the
/// `count` copies that many times, the `r`th from `src + r * src_rep` to
/// `dst + r * dst_rep`, `rep_strides` holding the two unsigned 16-bit byte steps
/// ([`copy_rep_strides`]). 1 is refused: one form a copy.
pub const COPY_WORDS: u32 = 0x45;
/// Copy aligned 16-bit datums in the data arena, with byte strides.
/// Same descriptor as COPY_WORDS. Used for bit-preserving BF16 views.
pub const COPY_HALFWORDS: u32 = 0x46;
/// The most repetitions one [`COPY_WORDS`] or [`COPY_HALFWORDS`] runs.
pub const COPY_REPS_MAX: u32 = 1024;

/// A copy's word 7: the source's and the destination's byte steps between repetitions.
pub const fn copy_rep_strides(src_rep: u16, dst_rep: u16) -> u32 {
    src_rep as u32 | (dst_rep as u32) << 16
}
/// BF16 tile padding fill, same descriptor/region convention as FILL.
pub const FILL_HALFWORDS: u32 = 0x47;
/// Validate a packed tile of canonical device status flags before NC
/// writes a result: `[CHECK_FLAGS, slot, rows, cols, 0, ...]`.
/// Only valid logical lanes are checked; zero reports DOMAIN.
pub const CHECK_FLAGS: u32 = 0x48;
/// NC slides a dense row's chosen datums together, in L1, before it writes them:
/// `[COMPACT, flags, keys, ids, count, first, keep, fill]` ([`crate::compact`]). Of the first
/// `count` places those whose flag is 1 are kept, in order: their keys to the front of `keys`
/// (0: no keys), their ids over `flags` from its front, an id being `ids`' datum at the place
/// or, where `ids` is 0, `first` plus the place. The rest of the first `keep` places is `fill`
/// among the ids and [`crate::compact::NONE`] among the keys. More kept than `keep` is DOMAIN.
pub const COMPACT: u32 = 0x51;
/// B selects one datum per row using resident I32 indices. All three slots
/// are in L1: `[INDEX_PICK, indices, source, output, bound, first, rows,
/// flags]`, `flags` built by [`index_pick_flags`]: the datum's bytes (2 or 4),
/// the index columns `n` (column `c` of the indices picks into column `c` of
/// the output; 0 is 1) and the source's tiles `t` (0 is 1), consecutive slots
/// of the datum's tile holding columns `first..first + 32 t`. Indices outside
/// `0..bound` report DOMAIN before any indexed access; an index outside the
/// source's columns picks nothing.
pub const INDEX_PICK: u32 = 0x49;
/// Retired: `READ_ENCODED`, a GDDR read the host encoded and the card trusted on a checksum,
/// deleted on 2026-11-28 with the fast read mode (`fast-reads`,
/// `docs/learnings/failed-approaches.md`). Never reused: every image refuses it as an unknown
/// op, which `step172_encoded_reads` holds.
pub const RETIRED_READ_ENCODED: u32 = 0x4A;
/// L1 -> DRAM.
pub const WRITE: u32 = 2;
/// L1 -> another Tensix tile's L1: `[WRITE_L1, x, y, to, from, len, 0, 0]`, [`WRITE`]'s
/// shape with a tile for a channel and port. RISCV NC writes `len` bytes of its own tile's L1
/// at `from` to `to` in the L1 of the tile at `(x, y)`, through the NIU its writes go out on
/// ([`super::WRITE_NOC`]). `(x, y)` is the tile's coordinate as the session names it, which
/// with translation on is the same on both NoCs (`step50_noc1`). Both ranges inside
/// `crate::l1::LISTED`, congruent mod 16; `len` at most `crate::noc::niu::MAX_REQUEST_BYTES`;
/// `(x, y)` a coordinate a Tensix tile could have (`crate::noc::grid::is_tensix_geometry`),
/// which is all the card can check: the host narrows it to the tiles of its session that read
/// what is written, and every one of them exists (`docs/guide/l1-residency.md`).
/// **Or an Ethernet tile's translated coordinate** (`crate::noc::grid::is_ethernet_translated`),
/// writing into its E1 ring's TX slots (`crate::eth::tensix_may_write`), which NC runs only on
/// NoC #1 with its writes not alternating (else [`super::error::DIRECTION`]): E1 is on NoC #1,
/// and base firmware on E0 uses NoC #0 (`docs/guide/multi-card.md`).
/// Response-marked, so the drain at a list's end waits for it: a unit's writes have landed
/// before it reports done and arrives at its barrier. NC's only. Only in a list entry.
pub const WRITE_L1: u32 = 0x24;
/// L1 -> the L1 of every tile of a rectangle: `[WRITE_L1_MCAST, corners, 0, to, from, len, 0,
/// 0]`, [`WRITE_L1`] to each of the tiles `x0..=x1` by `y0..=y1`, `corners` `x0 | y0 << 8 |
/// x1 << 16 | y1 << 24` ([`super::mcast_corners`]). One response-marked, path-reserved
/// multicast (`crate::noc::multicast::registers_to`) through NoC #1, which NC's writes must go
/// out on ([`super::WRITE_NOC`]; NoC #0 is [`super::error::DIRECTION`]): RISCV NC counts the
/// rectangle's acknowledgements on that NIU's write-ack counter before it runs the next
/// entry, having first waited for its earlier writes. A multicast's ID counter proves nothing
/// (one up, one down a recipient), nothing else NC sends is then in flight to add to the
/// count, and B, which shares the tile's NIUs, never writes through NoC #1 (NoC #0's counter
/// is B's barrier release's). So its writes too have landed before NC reports done. Every tile of the
/// rectangle must be one a Tensix tile could have (`crate::noc::grid::is_tensix_geometry`):
/// no non-memory or DRAM column inside it, which a broadcast would otherwise rely on masks to
/// skip; the tile running it may be one of several, and gets nothing (the NIU leaves the sender
/// out, and one acknowledgement fewer comes back), never the only one; the ranges as
/// [`WRITE_L1`]'s, or, with `len` 16, one op-level credit word ([`super::CREDITS`]) to another
/// (a count set in other tiles' credit words: `tt_kernels::tile_op::multicast`'s ready
/// words). The host narrows the rectangle to its session's tiles. NC's only. Only in a list
/// entry.
///
/// `len` may be up to [`super::MCAST_LEN_MAX`]: NC issues it as requests of at most
/// `crate::noc::niu::MAX_REQUEST_BYTES`, back to back, each counted with the rest, the range
/// checked whole here. A request costs NC ~0.47 us as an entry of its own and far less in the
/// loop (`silicon-operating-notes.md`, "Moving L1 between tiles"), so a strip is one entry a rectangle.
///
/// Word 6 may be [`super::MCAST_RUN_ACKS`]: a multicast so marked does not wait for its own
/// acknowledgements; the next entry does, or the list's end (`docs/guide/l1-residency.md`).
/// The next multicast waits too, one of the same run or not: two in flight from one tile can
/// jam the NoC (`crate::noc::multicast`, `PATH_RESERVE`).
pub const WRITE_L1_MCAST: u32 = 0x25;
/// Another (or this) Tensix tile's L1 -> this tile's L1: `[READ_L1, x, y, from, to, len, 0,
/// 0]`, [`WRITE_L1`]'s mirror on the reader. RISCV B reads `len` bytes at `from` in the L1 of
/// the tile at `(x, y)` -- this tile's own, a loopback -- into its own L1 at `to`, one request
/// through NoC #0 under its read ID, so what drains its reads (a kernel's launch, a list's
/// end) drains it. The checks are [`WRITE_L1`]'s; the host narrows `(x, y)` to its session's
/// tiles and `from` to the window it keeps (`docs/guide/l1-residency.md`). B's only.
/// Only in a list entry.
pub const READ_L1: u32 = 0x26;
/// A channel's credit to a peer (`tt_kernels::channel`): `[CREDIT, x, y, addr, value, 0, 0,
/// 0]`. Once every request this mover has issued under its own ID has completed -- a write's
/// acknowledgement, a read's data -- one full-width NoC atomic increment adds `value` to the
/// word at `addr` in the L1 of the tile at `(x, y)` (this tile's own included), and the mover
/// waits for its response before the next entry. A write followed by an atomic is not ordered
/// on the NoC (`docs/learnings/dataflow-compiler.md`, T7), so the wait for the acknowledgements
/// is what puts the credit after the data it grants; a multicast run is counted before any entry
/// not of it, so a credit after one is after its writes too. RISCV B's goes out on NoC #0, NC's on
/// the NIU its writes do ([`super::WRITE_NOC`]); each under its own ID ([`super::TXN_CREDIT_B`],
/// [`super::TXN_CREDIT_NC`]), returning the old value to its [`super::CREDIT_RET`]. `addr` a
/// word inside `crate::l1::LISTED` or [`super::CREDITS`] ([`super::credit_addr`]); `(x, y)` a coordinate a Tensix tile could have
/// (`crate::noc::grid::is_tensix_geometry`), narrowed by the host to its session's tiles; `value`
/// not zero. Or an Ethernet tile's translated coordinate and its ring's doorbell
/// (`crate::eth::tensix_may_credit`), NC's on NoC #1 only, as [`WRITE_L1`]'s. Prefetch reads ([`super::TXN_PREFETCH`]) are not waited for. Both movers. Only in a
/// list entry.
pub const CREDIT: u32 = 0x4D;
/// Wait for credits: `[WAIT_CREDIT, addr, target, 0, ...]`. Polls the word at `addr` in this
/// tile's L1, through a fence (the NoC writes L1 without invalidating the L0 cache), until it
/// has reached `target`, signed modulo 2^32 as a barrier's counter, so a channel's counts may
/// wrap. Every poll reads the streams' abort word ([`crate::dataflow::ABORT`]) as a credit wait
/// does, so a wait that will never end is cancelled, never left running; while it waits, the
/// mover's wait reason ([`crate::dataflow::WAIT_REASON`]) is [`crate::dataflow::CREDIT_WAIT`].
/// `addr` a word inside `crate::l1::LISTED` or [`super::CREDITS`] ([`super::credit_addr`]).
/// Both movers. Only in a list entry.
pub const WAIT_CREDIT: u32 = 0x4E;
/// The rest of a batch's data work skipped on a word in L1: `[SKIP_IF, at, bound, 0, 0, 0, 0,
/// 0]`. B reads the word at `at` (4-aligned, inside `crate::l1::LISTED`) and, if
/// [`crate::dataflow::dead`]`(word, bound)`, steps over every following data entry
/// ([`super::skippable`]: a record whole, by its length, undecoded) until the next [`CB`],
/// which runs and ends the skip, or the pair's end; any other entry under the skip is refused
/// ([`super::error::OP`]), so a credit, a release, a barrier or a launch is never left out.
/// The word must have landed before: the host places it in an earlier batch's gather (whose
/// `CB` push waited for its reads), so the entry waits for nothing. A gated batch's kernels
/// read the same word ([`crate::dataflow::gate`]) and skip their bodies, their credits kept.
/// B's only. Only in a list entry.
pub const SKIP_IF: u32 = 0x4C;
/// Chunk-local inline loop: `[LOOP, reps, body_len, delta_entries, gen_step, 0, 0, 0]`,
/// followed by `delta_entries` entries (each holding four `(packed_pos, step_i32)` pairs where
/// `packed_pos = (entry_idx << 3) | word_idx`, `word_idx` in `1..=7`, unused slots `(0, 0)`),
/// then `body_len` body entries, all inside one [`super::TRACE_CHUNK_ENTRIES`]-entry chunk.
///
/// B runs the body `reps` times (`2..=record::MAX_EXTENT`). Before each iteration `iter > 0`,
/// B adds `step` (wrapping) to each specified word of the body in L1 and advances top-level
/// `KERNEL`/`LAUNCH`/`KERNEL_WAIT` generations by `gen_step`. Every iteration runs full
/// card-side decode and bounds checks. B's only; refused inside `LOOP`, `CALL`, `PAIR_CALL`,
/// `PAIR`, `BARRIER`, or `SKIP_IF`.
pub const LOOP: u32 = 0x50;
/// Run [`super::LEN`] list entries ([`super::Entry`]) from [`super::LIST`],
/// in order. The other descriptor words are unused.
pub const LIST: u32 = 3;
/// As [`READ`], of exactly one tile slot ([`super::TILE_SLOT`]), transposing
/// the tile on the way: the slot lands in [`super::SCRATCH`] and the mover
/// writes its transpose to the destination. Only in a list entry.
pub const READ_TRANSPOSED: u32 = 4;
/// Set a tile's padding in L1: `[FILL, value, param, dst, 0, 0, 0, 0]` --
/// `value` stored at every datum of the slot `dst` outside its first
/// `param & 0xff` rows and `param >> 8` columns (each `0` meaning 32;
/// [`super::fill::param`]). Stores only: the mover moves data and does no
/// arithmetic -- that is the SFPU's and the Matrix Unit's. Only in a list
/// entry.
pub const FILL: u32 = 5;
/// Run the tile's resident roles once: `[KERNEL, generation, a0, l0, a1,
/// l1, a2, l2]`. The mover waits for every move before it; then, for each
/// role `t` whose `at` is non-zero, writes `at` and `lt` to its mailbox's
/// `PROGRAM_ADDR` and `PROGRAM_LEN` -- a program resident in the program
/// cache (`crate::l1::PROGRAM_CACHE`) -- and then `generation` to all three
/// `GENERATION`s (`crate::mailbox::role`), and waits until each has
/// acknowledged it, or reports [`super::error::ROLE`] if one panics. With
/// every `at` zero the roles run what the host staged. So a whole op, of
/// any number of block shapes, is one list and one host round trip. Only in
/// a list entry.
pub const KERNEL: u32 = 6;
/// Wait for every move before it to complete: the boundary between what
/// were separate lists, whose entries may reuse each other's L1 slots.
/// `[WAIT, prefetch, 0, ...]`: `prefetch` [`super::WAIT_PREFETCH`] also waits for the
/// prefetch reads ([`super::TXN_PREFETCH`]), 0 does not; anything else is refused.
/// Only in a list entry.
pub const WAIT: u32 = 7;
/// As [`READ_TRANSPOSED`], but the mover writes the tile with its column
/// 0 copied into every column: datum `(r, c)` from `(r, 0)`. A `[rows, 1]`
/// tensor so read is a whole tile to broadcast across a `[rows, cols]`
/// one, element for element. Only in a list entry.
pub const READ_BROADCAST_COL: u32 = 8;
/// Wait until the units an op ran on have reached this point:
/// `[BARRIER, target, x, y, wait_only, 0, 0, 0]`. The mover waits for its
/// own moves, adds one to the counter at [`super::BARRIER_COUNTER`] in the
/// L1 of the coordinating tile `(x, y)` by a NoC atomic increment, and
/// polls that counter over the NoC until it reaches `target` (compared
/// modulo 2^32, so the counter may wrap). The counter counts arrivals, so
/// a barrier's target is every arrival before it plus its own units'.
///
/// `wait_only` 1: poll without adding one. A unit that ran none of the
/// ops since it last passed a barrier waits this way for the latest
/// target before its next list, which orders it after those ops' writes
/// without making it arrive at barriers it had no part in
/// (`tt_kernels::session`). Only 0 or 1. Only in a list entry.
///
/// Word 5 ([`super::BARRIER_STANDS_FOR`]): for a wait, the barriers it stands for -- in a
/// trace, the captured ops' barriers the unit sat out -- which the profile mode's window
/// (`TRACE_WINDOW`) counts as an arrival counts one, so every unit's count is the op's index.
/// Zero for an arrival, at most `0xffff`.
///
/// Word 6 ([`super::BARRIER_RELEASE_MODE`]), 0 or 1: 1 waits for the coordinator's release,
/// not by polling its counter. The coordinator (the mover whose tile is `(x, y)`) waits on
/// its own counter, then writes `target` into [`super::BARRIER_RELEASE`] of every tile of the
/// rectangles at [`super::BARRIER_RECTS`] by NoC multicast; every other mover waits on its own
/// [`super::BARRIER_RELEASE`], in its own L1, with no NoC traffic. The host sets it only where
/// the coordinator reaches the target too (it arrives at that barrier, or at a later one).
pub const BARRIER: u32 = 9;
/// Run a list held in GDDR -- a trace (`tt_kernels::trace`):
/// `[CALL, channel, offset, count, generation_base, barrier_base, 0, 0]`.
/// The mover reads the `count` entries from `offset` of `channel` in
/// chunks of [`super::TRACE_CHUNK_ENTRIES`] into [`super::TRACE_CHUNK`]
/// and runs them as a list's, except that each `KERNEL`'s generation is
/// offset by `generation_base` and each `BARRIER`'s target by
/// `barrier_base`, the values a replay's run gives them. A record never
/// spans a chunk (the capture pads with `WAIT`s), and a `CALL` inside a
/// call is refused. Only in a list entry.
pub const CALL: u32 = 10;
// 0x4B was `CALL_BODY` (a layer body called from a trace's stream, layer
// sub-traces, opt-in and slower; retired 2026-11-06 for B's image room).
// Nothing emits it, and the decode refuses it as an unknown op.
/// Write one word of a role's mailbox: `[POKE, address, value, 0, ...]`,
/// the address a word of `crate::mailbox::role`'s three mailboxes. A
/// trace's role descriptors, which the host writes for an ordinary list
/// and cannot write during a replay. Only in a list entry.
pub const POKE: u32 = 11;
// 12 and 13 were `SIGNAL` and `WAIT_PEER`, the two movers' direct
// handshake. Nothing emits them since a shared packet's credits carry
// that ordering, and the decode refuses them.
/// The first half of [`KERNEL`]: `[LAUNCH, generation, a0, l0, a1, l1,
/// a2, l2]`. The mover waits for every move before it, points the roles
/// at their programs and posts `generation`, as `KERNEL` does, and goes on
/// to the next entry without waiting for the roles -- so it can move the
/// next block in and the last one out while they compute (checklist
/// 9.15). A [`KERNEL_WAIT`] collects it. Only in a list entry.
pub const LAUNCH: u32 = 14;
/// The second half of [`KERNEL`]: `[KERNEL_WAIT, generation, 0, ...]`.
/// Waits until each role has acknowledged `generation`, or reports
/// [`super::error::ROLE`] if one panics. `generation` must be the last one
/// the mover launched: anything else is [`super::error::GENERATION`], not
/// a wait that could never end. Only in a list entry.
pub const KERNEL_WAIT: u32 = 15;
/// Host memory -> L1, the card's own DMA: `[HOST_READ, host_lo,
/// host_hi, 0, l1, len, 0, 0]`. `host` is a NoC address at the
/// host-connected PCIe tile ([`crate::noc::niu::PCIE_HOST`]): the driver's
/// for memory it pinned for the card (`PIN_PAGES` with `NOC_DMA`). Only
/// the PCIe tile's two plain windows to the host are accepted
/// ([`super::host_window`]); `host` and `l1` congruent mod 64, as a GDDR
/// read's, and a move never crosses a 4 GiB boundary of `host`. Through
/// NoC #0. Only in a list entry.
pub const HOST_READ: u32 = 0x20;
/// L1 -> host memory: `[HOST_WRITE, host_lo, host_hi, 0, l1, len, 0, 0]`,
/// as [`HOST_READ`].
pub const HOST_WRITE: u32 = 0x21;
/// A row-major block into a tile slot, in L1: `[TILIZE, src, stride,
/// dst, valid, 0, 0, 0]`, `stride` at least the valid columns' bytes. Datum `(r, c)` of the 32x32 block whose first
/// datum is at `src`, its rows `stride` bytes apart, goes to its place in
/// the tile's faces at `dst` (a slot's datums, past its header); datums
/// outside the block's first `valid & 0xff` rows and `valid >> 8` columns
/// ([`super::fill::param`], `0` meaning 32) are zero, as a host tilize
/// pads. Waits for every move before it. Only in a list entry.
pub const TILIZE: u32 = 0x22;
/// A tile slot's datums into a row-major block, in L1: `[UNTILIZE, src,
/// stride, dst, valid, 0, 0, 0]`, [`TILIZE`]'s inverse -- only the valid
/// rows and columns are written, so a band of blocks side by side keeps
/// its neighbours'. Waits for every move before it. Only in a list entry.
pub const UNTILIZE: u32 = 0x23;
