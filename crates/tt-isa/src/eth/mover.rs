//! The E1 data mover's contract, shared by `tt-firmware`'s `eth_e1` and the
//! host (`tt_kernels::link`), so the layout cannot drift between them.
//!
//! One transfer per link direction at a time. Both ends run the same image,
//! and each is a sender and a receiver:
//!
//! 1. The host writes a send descriptor into the sending E1's mailbox, `SEQ`
//!    last.
//! 2. The sender pulls the data from a Tensix tile into [`TX_STAGE`] (or takes
//!    it as the host staged it), TT-link-writes it to the partner's
//!    [`RX_LAND`], and then TT-link-writes an [`INBOX`] record: sequence number,
//!    length and destination.
//! 3. The receiver sees a new record, waits until its RX queue has no writes
//!    outstanding, NoC-writes [`RX_LAND`] into the destination Tensix tile (or
//!    leaves it), and TT-link-writes an [`ACK`] back into the sender's mailbox.
//!
//! The wait is what makes step 3 safe. TT-link delivers one queue's packets in
//! order -- the receiver discards anything out of sequence -- so every data
//! packet was *accepted* before the record was. Nothing documented says it was
//! *committed to L1* before the record was, but `ETH_RXQ_OUTSTANDING_WR_CNT`
//! counts exactly the accepted-but-uncommitted writes (`EthernetTxRx.md`). Once
//! the record is visible and that count is zero, everything before it is in L1.
//! An earlier version checksummed the whole buffer on both ends instead, which
//! cost ~3.75 us per KiB and held the mover to ~195 MB/s. The host, on the
//! sending chip, learns of delivery from [`ACKED`], and never has to talk to the
//! other chip.

use super::MAILBOX_BASE as M;

/// This tile's raw NoC #0 coordinate, written by the host before release:
/// core identity is not discoverable at run time.
pub const MY_X: u64 = M + 0x10;
pub const MY_Y: u64 = M + 0x14;
/// Nonzero: wait for the RX queue's outstanding writes to drain before
/// forwarding. Set by the host on silicon; zero on ttsim, which commits RX
/// writes synchronously and does not decode the counter (row 62).
pub const LANDING_WAIT: u64 = M + 0x18;
/// Nonzero: record each step of a send and a receive in [`TRACE_RING`],
/// stamped by E1's own cycle counter (an Ethernet tile has no
/// timestamper). Zeroed at start with the rest of the mailbox.
pub const TRACE: u64 = M + 0x1C;
/// Events recorded so far. The host zeroes it to empty the ring; the
/// mover stops recording when the ring is full rather than wrapping.
pub const TRACE_COUNT: u64 = M + 0x20;
/// Where an anomaly ([`error::RECORD_SEQ`], [`error::ACK_SEQ`]) cancels its
/// card's waits: [`signal_word`] of a Tensix tile on this chip, whose
/// `dataflow::ABORT` word E1 writes [`ANOMALY_ABORT`] into, once, before it
/// stops; zero, none (the mailbox's state at start, so before the host
/// names one -- a mesh's bring-up proof -- an anomaly only stops E1, and
/// the proof names its code). Set by the host while E1 runs; read by E1
/// on the anomaly's path only.
pub const ABORT_TILE: u64 = M + 0x24;
/// Nonzero (a negative control's only): an anomaly is taken as the image
/// before the receiver's checks took it -- any whole record not the last
/// is forwarded, any acknowledgement not the last is copied -- and not
/// counted. Read on the anomaly's path only, so it costs a checked run
/// nothing.
#[doc(hidden)]
pub const PROBE_LEGACY_ACCEPT: u64 = M + 0x28;
/// The code E1 writes into [`ABORT_TILE`]'s `dataflow::ABORT` word: a
/// credit wait there fails with it as its error.
pub const ANOMALY_ABORT: u32 = 0x5E_E1_A0;

/// Send descriptor. `SEND_SEQ` is written last and is nonzero.
pub const SEND_SEQ: u64 = M + 0x40;
pub const SEND_SRC_X: u64 = M + 0x44;
pub const SEND_SRC_Y: u64 = M + 0x48;
pub const SEND_SRC_ADDR: u64 = M + 0x4C;
pub const SEND_LEN: u64 = M + 0x50;
pub const SEND_DST_X: u64 = M + 0x54;
pub const SEND_DST_Y: u64 = M + 0x58;
pub const SEND_DST_ADDR: u64 = M + 0x5C;

/// The last `SEND_SEQ` whose data and record were handed to the link.
pub const SENT: u64 = M + 0x80;
/// The last sequence number the partner acknowledged, after forwarding.
pub const ACKED: u64 = M + 0x84;
/// Nonzero if the mover gave up; see [`error`].
pub const ERROR: u64 = M + 0x88;
/// The last inbox sequence number this tile forwarded.
pub const RECEIVED: u64 = M + 0x8C;

/// Where the partner's record lands: eight words, `seq` in word 0 *and*
/// word 7, so a record whose two 16-byte halves have not both arrived is
/// not mistaken for a whole one.
///
/// **Which records are taken** (queue mode and host-posted sends): only
/// once words 0 and 7 agree. Then `0` is empty, [`RECEIVED`] is idle (the
/// last one, seen again: ignored, not counted), and only
/// [`next_seq`]`(RECEIVED)` is forwarded. Anything else -- an earlier
/// session's record (every session starts at a random number,
/// `tt_kernels::link::Mover::start`), a duplicate of an older one, one
/// that skips ahead -- is an anomaly ([`error::RECORD_SEQ`]).
pub const INBOX: u64 = M + 0x100;
/// Where the partner's acknowledgement lands: `seq` in word 0. `0` is
/// empty, [`ACKED`] idle, and only [`SENT`] (the send outstanding) is
/// taken; anything else is an anomaly ([`error::ACK_SEQ`]).
pub const ACK: u64 = M + 0x140;
/// Local staging for the outgoing record and acknowledgement. The TX queue
/// may re-read them for resends, so each is only rewritten after the next
/// handshake has proved the last one arrived.
pub const RECORD_STAGE: u64 = M + 0x180;
pub const ACK_STAGE: u64 = M + 0x1C0;
/// The 16-byte unit [`ANOMALY_ABORT`] is written from, at the abort
/// word's offset in its unit (a NoC write's addresses are congruent mod
/// 16).
pub const ABORT_STAGE: u64 = M + 0x1D0;

/// The sequence number after `s`: one more, skipping 0 (0 is an empty
/// [`INBOX`] or [`ACK`]). Every send of a mover numbers on from the last
/// this way, host-posted and queued alike.
pub const fn next_seq(s: u32) -> u32 {
    match s.wrapping_add(1) {
        0 => 1,
        n => n,
    }
}

/// `s` advanced by `n` sends ([`next_seq`] `n` times). `s` is never 0
/// once a mover has started, but 0 advances as 1 would be reached from it.
pub const fn seq_advance(s: u32, n: u32) -> u32 {
    let t = s.wrapping_add(n);
    // Passing 0 (`t < s`, or landing on it) skips it.
    if n != 0 && (t < s || t == 0) {
        t.wrapping_add(1)
    } else {
        t
    }
}

/// The sends from after `from` up to and including `to` ([`next_seq`]
/// steps): what `SENT` advanced by. Fewer than 2^32 - 1 of them.
pub const fn seq_count(from: u32, to: u32) -> u32 {
    let d = to.wrapping_sub(from);
    // A range that wrapped stepped over 0, which no send is numbered.
    if to < from && from != 0 {
        d - 1
    } else {
        d
    }
}

pub const RECORD_BYTES: usize = 32;
/// Words of a record: seq, len, dst x, dst y, dst addr, signal (word 5,
/// [`SIGNAL_VALID`]; zero for a host-posted send), signal address, seq.
pub const RECORD_WORDS: usize = 8;

/// "No tile": in `SEND_SRC_X`, the data is already in [`TX_STAGE`]; in
/// `SEND_DST_X`, leave it in [`RX_LAND`].
pub const NO_TILE: u32 = 0xFF;

/// Outgoing data, and the landing zone for the partner's.
pub const TX_STAGE: u64 = 0x2_0000;
pub const RX_LAND: u64 = 0x4_0000;
/// Largest single transfer.
pub const MAX_LEN: u32 = 0x2_0000;
/// Largest single TT-link command the mover issues. Conservative: 4 KiB
/// is what the host-driven gates measured, and nothing documents a limit.
pub const TT_LINK_CHUNK: u32 = 0x4000;

/// The trace ring: [`TRACE_EVENTS`] records of [`TRACE_RECORD_BYTES`],
/// each `[event, seq, cycles, 0]`: E1's 32-bit
/// `cycle`, which wraps (every ~3.2 s), so compare with `wrapping_sub`. Below E1's image, in L1
/// that base firmware leaves alone ([`super::FIRMWARE_L1`]): the transfer buffers have no room
/// to spare for it.
pub const TRACE_RING: u64 = 0x8000;
pub const TRACE_EVENTS: u32 = 1024;
pub const TRACE_RECORD_BYTES: u64 = 16;

/// What the mover records ([`TRACE`]), in the order a send and its
/// receive pass through them.
pub mod event {
    /// The sender saw a new send descriptor.
    pub const SEND_PICKUP: u32 = 1;
    /// The sender's NoC read of the Tensix source into `TX_STAGE` landed
    /// (only for a Tensix source).
    pub const NOC_IN_DONE: u32 = 2;
    /// The data's TT-link commands have all been latched by the TX queue.
    pub const DATA_SENT: u32 = 3;
    /// The record's TT-link command has been latched; `SENT` follows.
    pub const RECORD_SENT: u32 = 4;
    /// The receiver saw a whole new record.
    pub const RECORD_SEEN: u32 = 5;
    /// The receiver's RX queue had no writes outstanding: the data is in
    /// its L1.
    pub const LANDED: u32 = 6;
    /// The receiver's NoC write into the Tensix destination completed
    /// (only for a Tensix destination).
    pub const NOC_OUT_DONE: u32 = 7;
    /// The receiver's acknowledgement has been latched by its TX queue.
    pub const ACK_SENT: u32 = 8;
    /// The sender saw the acknowledgement arrive.
    pub const ACK_SEEN: u32 = 9;
    /// Not traced, a [`super::queue::PHASE`] only: reading a remote
    /// doorbell over the NoC.
    pub const DOORBELL: u32 = 10;
}

/// `ERROR` codes.
pub mod error {
    /// A descriptor with a length that is zero, not a multiple of 16, or
    /// over [`super::MAX_LEN`].
    pub const LENGTH: u32 = 1;
    /// A Tensix address not 16-byte aligned (the NoC copy needs it
    /// congruent with the 16-aligned staging buffers).
    pub const ALIGNMENT: u32 = 2;
    /// The RX queue never reported its writes committed.
    pub const LANDING: u32 = 3;
    /// A record's [`super::SIGNAL_SELF`] signal named a word other than
    /// [`super::queue::READY`].
    pub const SIGNAL: u32 = 4;
    /// A NoC wait outlasted its bound ([`super::queue::NOC_STUCK`] holds
    /// what was still outstanding, [`super::queue::PHASE`] the step).
    pub const NOC: u32 = 5;
    /// The NoC request initiator stayed busy (`NOC_CMD_CTRL` bit 0) past
    /// its bound: a request never taken.
    pub const NOC_CMD: u32 = 6;
    /// The TX queue stayed busy (`STATUS.cmd_ongoing`) past its bound: the
    /// link not taking a command (a retrain, a link down).
    pub const LINK: u32 = 7;
    /// At start, E1's transaction ID already had requests outstanding on
    /// its NIU, left by an earlier image held in reset mid-request
    /// ([`super::queue::NOC_STUCK`] holds the count).
    pub const NOC_INHERITED: u32 = 8;
    /// Ring mode: a record that is not the page its slot expects (a
    /// record for another page whole in the slot, or one naming another
    /// RX slot or TX entry than the receiver's own): a page reordered,
    /// misplaced, or lists that do not match.
    pub const RING_ORDER: u32 = 9;
    /// Ring mode: a configuration or descriptor out of range (depth,
    /// slot size, list length, a page or piece past its slot).
    pub const RING: u32 = 10;
    /// A whole record ([`super::INBOX`]) neither empty, the last one
    /// ([`super::RECEIVED`]), nor the next ([`super::next_seq`]): an
    /// earlier session's, an older one's, or one ahead. In a window
    /// ([`super::queue::WINDOW`]), a whole record in the next transfer's
    /// place that is neither its own nor the one a lap before. Counted in
    /// [`super::queue::ANOMALIES`] (its `[expected, got]` in
    /// `ANOMALY_PREV` / `ANOMALY_OLD`), and [`super::ABORT_TILE`] aborted.
    pub const RECORD_SEQ: u32 = 11;
    /// An acknowledgement ([`super::ACK`]) neither empty, the last one
    /// ([`super::ACKED`]), nor the send outstanding ([`super::SENT`]): a
    /// stale one, one of no send, or one ahead. In a window, a count that
    /// falls, passes what was sent, or has more written out than landed
    /// (the numbers kept: the last landed and what came). Counted and aborted as
    /// [`RECORD_SEQ`].
    pub const ACK_SEQ: u32 = 12;

    /// An `ERROR` code's name, for reports (`mover::event` codes share
    /// some numbers: this names `ERROR` words only).
    pub const fn name(code: u32) -> &'static str {
        match code {
            0 => "none",
            LENGTH => "LENGTH",
            ALIGNMENT => "ALIGNMENT",
            LANDING => "LANDING",
            SIGNAL => "SIGNAL",
            NOC => "NOC",
            NOC_CMD => "NOC_CMD",
            LINK => "LINK",
            NOC_INHERITED => "NOC_INHERITED",
            RING_ORDER => "RING_ORDER",
            RING => "RING",
            RECORD_SEQ => "RECORD_SEQ",
            ACK_SEQ => "ACK_SEQ",
            _ => "unknown",
        }
    }
}

/// Record word 5: the receiver's signal once the data is written
/// ([`queue`]). Zero (every host-posted send): none.
pub const SIGNAL_VALID: u32 = 1 << 31;
/// With [`SIGNAL_VALID`]: add one to the word at record word 6 in the
/// receiving E1's own mailbox page, not over the NoC (an E1's own
/// doorbell, [`queue::READY`]).
pub const SIGNAL_SELF: u32 = 1 << 30;

/// Pack a signal's target for record word 5: a NoC #0 coordinate on the
/// receiving chip.
pub const fn signal_word(x: u8, y: u8) -> u32 {
    SIGNAL_VALID | x as u32 | (y as u32) << 8
}

/// Queue mode: transfers the *device* starts, with no host write per
/// transfer (`docs/guide/multi-card.md`).
///
/// The host loads a list of transfers into [`queue::LIST`] and sets
/// [`queue::LEN`]. Transfer `n` (counting from 1, entry
/// `(n - 1 - BASE) % LEN`)
/// is sent once the **doorbell** has reached `n`, compared modulo 2^32 as
/// a barrier's counter, and once every earlier send this E1 made has been
/// acknowledged (the partner has one landing buffer). The doorbell is
/// [`queue::READY`] in this mailbox when [`queue::DOORBELL_X`] is
/// [`NO_TILE`], otherwise the word at that coordinate and
/// [`queue::DOORBELL_ADDR`] in another tile's L1 on this chip, read over
/// the NoC: a Tensix credit word the producing card's movers add to
/// (`dm::op::CREDIT`).
///
/// The receiver, once the data is written and the NoC has acknowledged
/// it, adds one to the entry's signal word: a word in a tile's L1 on its
/// chip by a NoC atomic increment (a consumer's `dm::op::WAIT_CREDIT` waits
/// on it), or with [`SIGNAL_SELF`] a word of its own queue (its own
/// [`queue::READY`], for a chain of E1s with nothing else in the loop).
///
/// [`queue::LIMIT`], when nonzero, is the last transfer this E1 may send: a
/// host's bound on a run. Queue mode and host-posted sends do not mix in
/// one start of the mover (their sequence numbers would collide).
pub mod queue {
    use super::M;

    /// Entries in [`LIST`]; zero is queue mode off.
    pub const LEN: u64 = M + 0x200;
    /// The local doorbell.
    pub const READY: u64 = M + 0x204;
    /// A remote doorbell's NoC #0 coordinate and L1 address, or
    /// [`super::NO_TILE`] in `DOORBELL_X` for [`READY`].
    pub const DOORBELL_X: u64 = M + 0x208;
    pub const DOORBELL_Y: u64 = M + 0x20C;
    pub const DOORBELL_ADDR: u64 = M + 0x210;
    /// Transfers sent so far (written by E1).
    pub const ISSUED: u64 = M + 0x214;
    /// See the module; zero: no bound.
    pub const LIMIT: u64 = M + 0x218;
    /// Signals this E1 has made as a receiver (written by E1).
    pub const SIGNALLED: u64 = M + 0x21C;
    /// [`ISSUED`] when the list was loaded: transfer `n` is entry
    /// `(n - 1 - BASE) % LEN`, so a list reloaded while the queue is idle
    /// starts at its first entry and the doorbell's count runs on.
    pub const BASE: u64 = M + 0x224;
    /// Where an atomic increment's old value lands (a 16-byte unit).
    pub const ATOMIC_RETURN: u64 = M + 0x230;
    /// Where a remote doorbell's 16-byte unit lands when read.
    pub const POLL: u64 = M + 0x240;
    /// Diagnostics of an E1 that stopped,
    /// written by E1, read by `Mover::state`. The step the loop is in: a
    /// [`super::event`] code, 0 between steps.
    pub const PHASE: u64 = M + 0x250;
    /// Requests still outstanding when a NoC wait gave up
    /// ([`super::error::NOC`]).
    pub const NOC_STUCK: u64 = M + 0x254;
    /// The old value the last signal's atomic increment returned.
    pub const LAST_OLD: u64 = M + 0x258;
    /// Signals whose returned old value was not the previous one plus
    /// one: where this E1 is a word's only incrementer, an increment lost
    /// (the old value repeats) or a write over the word by someone else.
    /// Also a record or acknowledgement out of sequence
    /// ([`super::error::RECORD_SEQ`], [`super::error::ACK_SEQ`]), which
    /// stops E1 as well (its `ERROR` says which). A mesh's exchange op
    /// takes its arrivals back off the word it is signalled on, so there a
    /// receiver's signal anomalies are routine: only `ERROR` tells a
    /// sequence anomaly.
    pub const ANOMALIES: u64 = M + 0x25C;
    /// The first signal anomaly: the previous old value and the one
    /// returned; once a sequence anomaly stopped E1 (`ERROR`), the number
    /// it expected and the one that came, written over them.
    pub const ANOMALY_PREV: u64 = M + 0x260;
    pub const ANOMALY_OLD: u64 = M + 0x264;
    /// Which NoC E1 issues every request on, set by the host before E1
    /// starts: 0 NoC #0, 1 NoC #1. Base firmware on E0 uses NoC #0
    /// concurrently on Blackhole (tt-metal `active_erisc.cc:239-244`,
    /// `erisc_datamover_builder.hpp:250-253`), so a user E1 belongs on
    /// NoC #1 (`docs/learnings/tt-metal-ethernet-review.md`).
    pub const NOC: u64 = M + 0x268;
    /// Nonzero: finish the step in hand, issue no more requests, set
    /// [`QUIESCED`] and keep only the heartbeat. The host asks before it
    /// holds E1 in reset, so no request is ever in flight across a reset
    /// (the NIU's outstanding count is the NIU's, not the core's).
    pub const QUIESCE: u64 = M + 0x26C;
    pub const QUIESCED: u64 = M + 0x270;
    /// The end of the words the host zeroes at start.
    pub const END: u64 = M + 0x280;

    /// Where the host placed piece 0 of the loaded list ([`PIECES_MAX`]).
    pub const PIECES_AT: u64 = M + 0x274;

    /// **Window mode** (`docs/guide/multi-card.md`), set by the host before E1 starts:
    /// slots each end of a link that carries data one way only gives to it, or zero, one
    /// transfer at a time. A power of two up to [`WINDOW_MAX`].
    ///
    /// The link's idle direction leaves half of each end's buffers unused, so both halves are
    /// one run of slots ([`window_slot`]), the sender's stages and the receiver's landing
    /// buffers alike: transfer `n` takes slot `(n - 1) % WINDOW` at both ends, and the sender
    /// reads transfer `n + 1` from memory while `n` is on the wire and the receiver writes it
    /// out. Only vectored entries go ([`VECTORED`]); transfer `n`'s number is its record's
    /// sequence ([`super::ring::TX_RECORDS`], [`super::ring::RX_RECORDS`]: slot by slot).
    ///
    /// Order is one transfer at a time's: the receiver finishes transfers in order, each
    /// signalled only once its writes and every earlier transfer's are acknowledged (one
    /// addition for those that finish together). It tells the sender two counts, at
    /// [`super::ring::TX_ACKED`]: the transfers written out, whose landing slots are free, and
    /// 4 bytes on those landed, whose stages are.
    /// [`ISSUED`] counts a transfer once it is on the wire: its entry, its pieces and its
    /// source are read no more.
    pub const WINDOW: u64 = M + 0x278;
    pub const WINDOW_MAX: u32 = 8;
    /// The slots: every byte of both transfer buffers.
    pub const WINDOW_SLOTS: u64 = super::TX_STAGE;
    pub const WINDOW_BYTES: u64 = 2 * super::MAX_LEN as u64;

    /// Whether `depth` is a window (or 0, none).
    pub const fn is_window(depth: u32) -> bool {
        depth == 0 || (depth >= 2 && depth <= WINDOW_MAX && depth.is_power_of_two())
    }

    /// Bytes a slot of a window of `depth`: the most a transfer's data and pieces take.
    pub const fn window_slot_bytes(depth: u32) -> u32 {
        WINDOW_BYTES as u32 / depth
    }

    /// Where transfer `n` (from 1) lies in a window of `depth`, at both ends.
    pub const fn window_slot(depth: u32, n: u32) -> u64 {
        WINDOW_SLOTS + (n.wrapping_sub(1) & (depth - 1)) as u64 * window_slot_bytes(depth) as u64
    }

    /// The list's descriptors, after the transfer buffers: [`LIST`] holds the
    /// entries, [`ENTRY_BYTES`] each, and the pieces their vectored
    /// entries name follow them, from [`PIECES_AT`] ([`PIECE_BYTES`]
    /// each), to the end of the region. One region for both, so a list
    /// of few large transfers and one of many small ones each use all of
    /// it ([`fits`]).
    pub const LIST: u64 = 0x6_0000;
    pub const DESCRIPTORS_END: u64 = crate::eth::BUFFERS.end;
    pub const ENTRY_BYTES: u64 = 32;
    /// The most entries a list holds (with no pieces).
    pub const MAX: u32 = ((DESCRIPTORS_END - LIST) / ENTRY_BYTES) as u32;

    /// A **vectored** entry (`src_xy` and `dst_xy` both [`VECTORED`]):
    /// `src_addr` is its first piece (counted from [`PIECES_AT`]),
    /// `dst_addr` its piece count, `len` the bytes of the stage its data
    /// takes. The sender NoC-reads every piece into its stage offset, all
    /// in flight at once, appends the pieces themselves after the data,
    /// and sends the whole stage as one transfer; the receiver writes each
    /// piece from its offset in the landing buffer to its destination, all
    /// in flight at once, then signals. One transfer, one acknowledgement,
    /// for a tensor whose tiles lie in many channels.
    pub const VECTORED: u32 = 0xFE;
    /// A piece, 16 bytes: `[src_xy | dst_xy << 16, src_addr, dst_addr,
    /// stage_off / 16 | (len / 16) << 16]`. `stage_off` is the piece's
    /// offset in the stage (and in the partner's landing buffer), which
    /// the host sets congruent with `src_addr` mod 64 (a GDDR read's rule)
    /// and 16-aligned; `len` a nonzero multiple of 16, at most
    /// [`super::MAX_LEN`] (so both fit 16 bits in units of 16).
    pub const PIECE_BYTES: u64 = 16;
    /// The most pieces a list holds (with one entry).
    pub const PIECES_MAX: u32 = ((DESCRIPTORS_END - LIST - ENTRY_BYTES) / PIECE_BYTES) as u32;
    /// Byte offsets of a piece's words.
    pub const PIECE_XY: u64 = 0;
    pub const PIECE_SRC_ADDR: u64 = 4;
    pub const PIECE_DST_ADDR: u64 = 8;
    pub const PIECE_SPAN: u64 = 12;

    /// A piece's words.
    pub const fn piece_words(
        src_xy: u32,
        src_addr: u32,
        dst_xy: u32,
        dst_addr: u32,
        stage_off: u32,
        len: u32,
    ) -> [u32; 4] {
        [
            (src_xy & 0xFFFF) | (dst_xy & 0xFFFF) << 16,
            src_addr,
            dst_addr,
            (stage_off / 16) | (len / 16) << 16,
        ]
    }

    /// A piece's `(src_xy, src_addr, stage_off, len, dst_xy, dst_addr)`
    /// from its words ([`piece_words`]).
    pub const fn piece_of(w: [u32; 4]) -> (u32, u32, u32, u32, u32, u32) {
        (
            w[0] & 0xFFFF,
            w[1],
            (w[3] & 0xFFFF) * 16,
            (w[3] >> 16) * 16,
            w[0] >> 16,
            w[2],
        )
    }

    /// Where a list of `entries` entries puts its pieces: right after
    /// them, 16-aligned.
    pub const fn pieces_at(entries: u32) -> u64 {
        LIST + entries as u64 * ENTRY_BYTES
    }

    /// Whether a list of `entries` entries and `pieces` pieces fits the
    /// region.
    pub const fn fits(entries: u32, pieces: u32) -> bool {
        entries >= 1 && pieces_at(entries) + pieces as u64 * PIECE_BYTES <= DESCRIPTORS_END
    }

    /// Byte offsets of an entry's words: `[src_xy, src_addr, dst_xy,
    /// dst_addr, len, signal, signal_addr, 0]`. An `xy` is [`xy`];
    /// [`super::NO_TILE`] as `x` is the staging buffer (a source) or the
    /// landing buffer (a destination); `signal` is record word 5 (zero,
    /// [`super::signal_word`], or [`super::SIGNAL_VALID`] `|`
    /// [`super::SIGNAL_SELF`]).
    pub const SRC_XY: u64 = 0;
    pub const SRC_ADDR: u64 = 4;
    pub const DST_XY: u64 = 8;
    pub const DST_ADDR: u64 = 12;
    pub const LENGTH: u64 = 16;
    pub const SIGNAL: u64 = 20;
    pub const SIGNAL_ADDR: u64 = 24;

    pub const fn xy(x: u8, y: u8) -> u32 {
        x as u32 | (y as u32) << 8
    }

    /// Whether `addr` is a word an E1 may signal in its own mailbox
    /// ([`super::SIGNAL_SELF`]): [`READY`] only, never the handshake's.
    pub const fn is_self_signal_word(addr: u64) -> bool {
        addr == READY
    }
}

/// Ring mode (`docs/guide/multi-card.md`): `channel::Ring`'s slots
/// in E1's L1, pipelined. A **TX ring** sends pages `k = 0, 1, ...` from
/// [`ring::TX_SLOTS`] slot `k % depth`; its partner's **RX ring** lands
/// them in [`ring::RX_SLOTS`] slot `k % depth` and writes each out to its
/// destinations. Several slots are in flight each way: the sender fills
/// slot `k + 1` (its own NoC #1 reads, or a producer's pushed writes)
/// while slot `k` is on the wire, and the receiver writes slot `k` out
/// under its own transaction ID while slot `k + 1` arrives.
///
/// - **Page `k` may go** once [`ring::READY`] has reached `k + 1`
///   (modulo 2^32): a producer's `dm::op::CREDIT` after it wrote the
///   slot (push), or a doorbell for pages E1 reads itself (pull).
/// - **Its descriptor** is TX entry `(k - TX_BASE) % TX_LEN` on the
///   sender and RX entry `(k - RX_BASE) % RX_LEN` on the receiver, both
///   loaded by the host while the ring is idle, once a trace.
/// - **The record** ([`ring::RECORD_BYTES`]) follows the data on the same
///   TX queue into [`ring::RX_RECORDS`] slot `k % depth`: `[seq = k + 1,
///   last page's len, TX entry, RX slot address, pages, 0, 0, seq]`. One
///   record (and one data range) covers `pages` consecutive pages in
///   contiguous slots, every one but the last whole: a batch. The
///   receiver checks that the slot address and its own entry are the
///   ones it expects, and takes a whole record older than the one it
///   waits for as stale and a newer one as out of order
///   ([`error::RING_ORDER`]).
/// - **Acks** are one count, the pages the receiver has written out,
///   TT-link-written into the sender's [`ring::TX_ACKED`]: it frees TX
///   slot and RX slot `k % depth` together once it passes `k`. A count
///   cannot go stale under the TX queue's re-sends, which may re-read the
///   stage after it changed: any value it carries is true.
/// - **Signals:** an RX entry may name a Tensix credit word that E1
///   increments once the page's writes are acknowledged and every
///   earlier page's are (pages complete in order); the TX ring may name
///   its producer's `freed` word, incremented as slots free.
pub mod ring {
    use super::M;

    /// The sender's doorbell: pages that may go. The only word a Tensix
    /// may credit in an Ethernet tile ([`super::super::tensix_may_credit`]).
    pub const READY: u64 = M + 0x280;
    /// The partner's pages written out, TT-link-written by it.
    pub const TX_ACKED: u64 = M + 0x290;
    /// Host-set configuration, read by E1 every loop pass while
    /// [`TX_LEN`] (or [`RX_LEN`]) is zero, and once it is not.
    pub const DEPTH: u64 = M + 0x2A0;
    /// Bytes a slot: a multiple of 16, at most [`SLOT_MAX`], and `DEPTH *
    /// SLOT_BYTES` at most [`SLOTS_BYTES`]. The same on both ends.
    pub const SLOT_BYTES: u64 = M + 0x2A4;
    /// TX entries loaded; zero, no TX ring.
    pub const TX_LEN: u64 = M + 0x2A8;
    pub const TX_BASE: u64 = M + 0x2AC;
    /// The producer's `freed` credit word, `xy` ([`super::queue::xy`]) or
    /// [`super::NO_TILE`], and its address.
    pub const TX_FREED_XY: u64 = M + 0x2B0;
    pub const TX_FREED_ADDR: u64 = M + 0x2B4;
    pub const RX_LEN: u64 = M + 0x2B8;
    pub const RX_BASE: u64 = M + 0x2BC;
    /// Progress, written by E1: pages whose fill began, pages sent
    /// (record included), records seen, pages written out.
    pub const TX_FILLED: u64 = M + 0x2C0;
    pub const TX_SENT: u64 = M + 0x2C4;
    pub const RX_SEEN: u64 = M + 0x2C8;
    pub const RX_DONE: u64 = M + 0x2CC;
    /// The acknowledgement's stage (16 bytes).
    pub const ACK_STAGE: u64 = M + 0x2D0;
    /// Nonzero: ring mode. Read once at start.
    pub const MODE: u64 = M + 0x2E0;
    /// Where the host placed each side's tables in [`DESCRIPTORS`] (the
    /// TX side from its start, the RX side down from its end), and each
    /// side's pieces: read with the entries, bounds-checked by E1.
    pub const TX_ENTRY_AT: u64 = M + 0x2E4;
    pub const TX_PIECE_AT: u64 = M + 0x2E8;
    pub const TX_PIECE_N: u64 = M + 0x2EC;
    pub const RX_ENTRY_AT: u64 = M + 0x2F0;
    pub const RX_PIECE_AT: u64 = M + 0x2F4;
    pub const RX_PIECE_N: u64 = M + 0x2F8;
    /// The ring meter (`silicon_bench_eth_ring`),
    /// counted by E1 from its start: loop passes in which the receiver
    /// had records seen but not landed because the RX queue still had
    /// writes outstanding (`mover::LANDING_WAIT`), and passes in which
    /// the sender had a command to give the TX queue and found it busy.
    pub const RX_LAND_STALLS: u64 = M + 0x300;
    pub const TX_QUEUE_BUSY: u64 = M + 0x304;
    /// A span on E1's own counter with no stamps (the trace ring's cost
    /// would be in what it measures): the host sets `SPAN_FROM`, the
    /// sequence (page + 1) whose pickup starts it, and `SPAN_TO`, the
    /// acknowledgement count that ends it, while the ring is idle; E1
    /// writes the cycle counter at each into `SPAN_START` / `SPAN_END`.
    pub const SPAN_FROM: u64 = M + 0x308;
    pub const SPAN_TO: u64 = M + 0x30C;
    pub const SPAN_START: u64 = M + 0x310;
    pub const SPAN_END: u64 = M + 0x314;
    /// A probe: 1, the sender sends data only, no record, its slots
    /// free at once, `SPAN_TO` ending at the last data sent; 2, it only
    /// reads (a pull's fills), each page's slot free once its reads have
    /// landed, `SPAN_TO` ending at the last page read: E1's NoC #1 read
    /// rate with up to `READ_TXNS` pages in flight.
    /// The wire-and-loop floor beside which records and acks are timed
    /// (`silicon_bench_eth_ring::ring_l1_to_l1`); never with a receiver
    /// that must see the pages.
    pub const PROBE_DATA_ONLY: u64 = M + 0x318;
    /// Each slot's outgoing record, [`MAX_DEPTH`] of [`RECORD_BYTES`],
    /// rewritten only once the slot is free (the record arrived).
    pub const TX_RECORDS: u64 = M + 0x400;
    /// Each slot's incoming record.
    pub const RX_RECORDS: u64 = M + 0x800;
    /// The end of the words the host zeroes before E1 starts.
    pub const END: u64 = M + 0xC00;
    pub const RECORD_BYTES: u64 = 32;
    /// Slots each way: 32, so small pages keep ~128 KiB in flight across
    /// an acknowledgement's round trip (`1795976350`: 8 x 4 KiB held
    /// 32 KiB, ~0.7 us of wire against a ~1.5-us round trip).
    pub const MAX_DEPTH: u32 = 32;
    /// Write-out IDs `WRITE_TXN_BASE + k % WRITE_TXNS`, shared by slots
    /// `WRITE_TXNS` apart (pages complete in order, so a page waits at
    /// most for a later one's writes too); fill reads `READ_TXN_BASE + k
    /// % READ_TXNS` (ID 1 is the image's other work).
    pub const WRITE_TXN_BASE: u8 = 2;
    pub const WRITE_TXNS: u32 = 8;
    pub const READ_TXN_BASE: u8 = 10;
    pub const READ_TXNS: u32 = 4;
    /// The largest slot: a quarter of the slots' room. A slot past one
    /// TT-link command (`TT_LINK_CHUNK`) goes as several, one a loop pass.
    pub const SLOT_MAX: u32 = 0x8000;
    /// NoC requests a page's pieces may take each side: they share one
    /// ID, whose outstanding counter is 8 bits.
    pub const MAX_PAGE_REQUESTS: u32 = 128;
    /// The TX slots, the region a Tensix may write
    /// ([`super::super::tensix_may_write`]), and the RX slots.
    pub const TX_SLOTS: u64 = 0x2_0000;
    pub const RX_SLOTS: u64 = 0x4_0000;
    pub const SLOTS_BYTES: u64 = 0x2_0000;
    /// Descriptors, where queue mode keeps its list and pieces (the
    /// modes do not mix in one start), placed by the host
    /// ([`TX_ENTRY_AT`]..): entries of [`ENTRY_BYTES`], `[first piece,
    /// pieces, len, signal xy | SIGNAL_VALID (RX only), signal address
    /// (RX only), 0, 0, 0]`; pieces of [`PIECE_BYTES`], TX `[src xy, src
    /// addr, slot offset, len]` (no pieces: a pushed page), RX `[slot
    /// offset, len, dst xy, dst addr]`. 48 KiB: one side alone holds
    /// e.g. 384 pages and 2,304 pieces (a 96-exchange trace).
    pub const DESCRIPTORS: core::ops::Range<u64> = 0x6_4000..0x7_0000;
    pub const ENTRY_BYTES: u64 = 32;
    pub const PIECE_BYTES: u64 = 16;
    /// The most entries one side's list may hold.
    pub const MAX_ENTRIES: u32 = ((DESCRIPTORS.end - DESCRIPTORS.start) / ENTRY_BYTES) as u32;
    /// Pieces a page: its requests share one ID, whose counter is 8 bits.
    pub const MAX_PAGE_PIECES: u32 = 64;
}

// The layout stays inside the mailbox page and the customer buffers, and
// every TT-link address is 16-byte aligned -- checked at compile time.
const _: () = {
    assert!(ring::READY >= queue::END && ring::END <= super::BUFFERS.start);
    assert!(ring::TX_ACKED % 16 == 0 && ring::ACK_STAGE % 16 == 0 && ring::READY % 16 == 0);
    assert!(ring::TX_RECORDS % 16 == 0 && ring::RX_RECORDS % 16 == 0);
    assert!(ring::TX_RECORDS >= ring::MODE + 4);
    assert!(ring::TX_RECORDS + ring::MAX_DEPTH as u64 * ring::RECORD_BYTES <= ring::RX_RECORDS);
    assert!(ring::RX_RECORDS + ring::MAX_DEPTH as u64 * ring::RECORD_BYTES <= ring::END);
    assert!(ring::TX_SLOTS + ring::SLOTS_BYTES <= ring::RX_SLOTS);
    assert!(super::is_customer_l1(
        TRACE_RING,
        TRACE_EVENTS as u64 * TRACE_RECORD_BYTES
    ));
    assert!(TRACE_RING + TRACE_EVENTS as u64 * TRACE_RECORD_BYTES <= super::E1_IMAGE);
    assert!(ring::RX_SLOTS + ring::SLOTS_BYTES <= ring::DESCRIPTORS.start);
    assert!(ring::DESCRIPTORS.end <= super::BUFFERS.end);
    assert!(ring::PROBE_DATA_ONLY + 4 <= ring::TX_RECORDS);
    assert!(ring::WRITE_TXN_BASE as u32 + ring::WRITE_TXNS <= ring::READ_TXN_BASE as u32);
    assert!(ring::READ_TXN_BASE as u32 + ring::READ_TXNS <= 16);
    assert!(queue::LEN >= ACK_STAGE + 16);
    assert!(queue::END <= super::BUFFERS.start);
    assert!(queue::ATOMIC_RETURN % 16 == 0 && queue::POLL % 16 == 0);
    assert!(queue::LIST >= RX_LAND + MAX_LEN as u64);
    assert!(queue::LIST + queue::MAX as u64 * queue::ENTRY_BYTES <= queue::DESCRIPTORS_END);
    assert!(queue::DESCRIPTORS_END <= super::BUFFERS.end);
    assert!(queue::fits(1, queue::PIECES_MAX) && !queue::fits(1, queue::PIECES_MAX + 1));
    assert!(queue::LIST % 16 == 0 && queue::ENTRY_BYTES % 16 == 0);
    assert!(queue::PIECES_AT + 4 <= queue::END && queue::PIECES_AT >= queue::QUIESCED + 4);
    assert!(queue::WINDOW + 4 <= queue::END && queue::WINDOW >= queue::PIECES_AT + 4);
    // A window's slots are the two transfer buffers, one after the other.
    assert!(TX_STAGE + MAX_LEN as u64 == RX_LAND);
    assert!(queue::WINDOW_SLOTS + queue::WINDOW_BYTES <= queue::LIST);
    assert!(queue::WINDOW_MAX <= ring::MAX_DEPTH);
    // A piece's span fits its 16-bit fields in units of 16 bytes.
    assert!(MAX_LEN / 16 <= 0xFFFF);
    assert!(ACK_STAGE + 16 <= super::BUFFERS.start);
    assert!(RX_LAND + MAX_LEN as u64 <= super::BUFFERS.end);
    assert!(TX_STAGE + MAX_LEN as u64 <= RX_LAND);
    assert!(TRACE_COUNT + 4 <= ABORT_TILE && PROBE_LEGACY_ACCEPT + 4 <= SEND_SEQ);
    assert!(ABORT_STAGE % 16 == 0 && ABORT_STAGE >= ACK_STAGE + 16);
    assert!(ABORT_STAGE + 16 <= queue::LEN);
    assert!(INBOX % 16 == 0 && ACK % 16 == 0 && RECORD_STAGE % 16 == 0);
    assert!(ACK_STAGE % 16 == 0 && TX_STAGE % 16 == 0 && RX_LAND % 16 == 0);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sequence_numbers_skip_zero_across_the_wrap() {
        assert_eq!(next_seq(1), 2);
        assert_eq!(next_seq(u32::MAX - 1), u32::MAX);
        assert_eq!(next_seq(u32::MAX), 1);
        assert_eq!(next_seq(0), 1);
        for s in [1, 7, u32::MAX - 3, u32::MAX - 1, u32::MAX] {
            let mut t = s;
            for n in 0..6 {
                assert_eq!(seq_advance(s, n), t, "{s:#x} + {n}");
                assert_eq!(seq_count(s, t), n, "{s:#x}..={t:#x}");
                assert_ne!(t, 0);
                t = next_seq(t);
            }
        }
        assert_eq!(seq_advance(0, 3), 3);
        assert_eq!(seq_count(0, 3), 3);
    }
}
