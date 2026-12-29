//! RISCV B's sums of what it did between its barriers.

/// One of a row's sums, in the order they lie in it. All but the last are tile cycles of which
/// none is in two sums, nor in an entry the `OPS` mode stamps.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum What {
    /// Waiting for its reads to land, before an entry that needs them.
    Land = 0,
    /// Waiting for room under its cap of reads in flight: the memory is behind.
    Room = 1,
    /// Crediting other tiles, and waiting for their credits (with the prefetch it issues
    /// meanwhile).
    Credits = 2,
    /// Copying words within its L1.
    Copy = 3,
    /// Rearranging tiles value by value as it reads them.
    Rearrange = 4,
    /// Its other loops over a tile: fills, picks, tilizing.
    Loops = 5,
    /// Finding the NoC's command register still busy with its last request, before it could
    /// issue the next: the network is behind, under the cap of reads in flight. Not the
    /// read-back after a request, which only a clock around every one would tell.
    Register = 6,
    /// In a [`super::op::RELEASED`], for results NC has not written out yet: it, or the memory it
    /// writes to, is behind.
    Written = 7,
    /// In a [`super::op::RELEASED`], for results the compute cores have not packed yet
    /// (`crate::dataflow::Release::Packed`): they are behind. Right after [`What::Written`]: the
    /// mover adds one for it.
    Packed = 8,
    /// From here to [`What::Singles`], each entry's own time by what it is ([`of_entry`]), less
    /// what the sums above count inside it. A record's always, from its header read to its end;
    /// the others' only with [`super::trace_mode::ENTRIES`], from reading the entry out of the
    /// list to its end. A [`super::record::GATHER`]: expanding it and issuing its moves.
    Gather = 9,
    /// A [`super::record::SELECT_ROWS`].
    Select = 10,
    /// A [`super::record::GATHER_INDEXED`].
    Indexed = 11,
    /// Any other record B expands (`READ_RUN`, `FILL_PAD`).
    Records = 12,
    /// A GDDR read of its own (`READ`, and the tile rearranged as it is read, less
    /// [`What::Rearrange`]).
    Reads = 13,
    /// A move between L1s of its own (`READ_L1`).
    L1 = 14,
    /// A copy, fill, pick or tilizing of its own, less [`What::Copy`] and [`What::Loops`]: its
    /// decode, checks and fences.
    Copies = 15,
    /// Every other entry neither stamped nor in the sums above: credits, releases, and the
    /// like, less [`What::Credits`], [`What::Written`] and [`What::Packed`].
    Singles = 16,
    /// Not cycles: the words [`What::Copy`] copied.
    Words = 17,
}
/// How many sums a row has, and how many of them are cycles.
pub const COUNT: usize = 18;
pub const CYCLES: usize = 17;
/// The first of the sums an entry's own time goes to ([`of_entry`]); they run to [`CYCLES`].
pub const ENTRIES: usize = What::Gather as usize;

/// The sum an entry headed by `op` adds its own time to, or `None` for one whose time is told
/// otherwise: the entries the `OPS` mode stamps ([`super::trace_mode::ops_stamped`]), a
/// `PAIR_CALL` and a `WAIT` (which stamp their waits inside them), and a `CALL` or `PAIR`.
pub const fn of_entry(op: u32) -> Option<What> {
    use super::{op, record};
    if super::trace_mode::ops_stamped(op) {
        return None;
    }
    Some(match op {
        record::GATHER => What::Gather,
        record::SELECT_ROWS => What::Select,
        record::GATHER_INDEXED => What::Indexed,
        op::PAIR_CALL | op::PAIR | op::WAIT | op::CALL => return None,
        op::READ | op::READ_TRANSPOSED | op::READ_BROADCAST_COL => What::Reads,
        op::READ_L1 | op::WRITE_L1 | op::WRITE_L1_MCAST => What::L1,
        op::COPY_WORDS
        | op::COPY_HALFWORDS
        | op::FILL_HALFWORDS
        | op::FILL
        | op::INDEX_PICK
        | op::TILIZE
        | op::UNTILIZE => What::Copies,
        o if record::is_record(o) => What::Records,
        _ => What::Singles,
    })
}
pub const HEADER_WORDS: u32 = 2;
/// The barriers the replay had passed (with [`SAT_OUT`]), the clock when the row began (the last
/// barrier's entry done: its release, or under split barriers B's arrival there), the clock
/// when B reached this one, the sums, then [`WAITED`].
pub const ROW_WORDS: u32 = 3 + COUNT as u32 + 2;
/// Under split barriers, the row's words from this one: the clocks when B began and ended its
/// deferred wait for the last barrier ([`super::SPLIT_WAIT`]), each read before its stamp;
/// both 0 where it made none. What the row's op ran before the wait, it ran under that
/// barrier. The sums go on through the wait: the row holds all its op's work.
pub const WAITED: u32 = 3 + COUNT as u32;
pub const ROWS: u32 = (super::BATCH_LOG_WORDS - HEADER_WORDS) / ROW_WORDS;
/// In a row's first word: B only waited here, for barriers of ops it had no share of.
pub const SAT_OUT: u32 = 1 << 31;

pub const fn row(k: u32) -> u64 {
    super::BATCH_LOG + 4 * (HEADER_WORDS + k * ROW_WORDS) as u64
}
