//! Negative controls and meters of the tensor-parallel engine, for gates: each a process-wide switch
//! that makes one rule wrong, or a count of what ran.
//!
//! A comment here that names the module docs means [`super`]'s.

use crate::error::TtError;

pub(super) static WHOLE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(super) static REUSE_AT_ONCE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Run every product on both cards whole, a split weight's too (its parts gathered first is not
/// built: a split weight is then refused): the single card's step on each card, the reference a
/// split product is compared with. Process-wide; for gates.
#[doc(hidden)]
pub fn probe_whole_products(on: bool) {
    WHOLE.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// A negative control: a freed gather destination is free again at once, not two exchanges on
/// (module docs). **The results can be wrong.** Process-wide; never for real work.
#[doc(hidden)]
pub fn probe_reuse_at_once(on: bool) {
    REUSE_AT_ONCE.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub(super) static NO_EXCHANGES: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A meter (`docs/guide/multi-card.md`): every gather from here on is the
/// exchange's op alone, its entries met at once (`Mesh::null_exchange`): no E1 transfer and no
/// wait for the other card, the op and its barrier kept. Captured that way, a trace replays the
/// step's compute with the exchanges taken out in place, so `step - step(no exchanges)` is what
/// they cost. Every gather but the greedy pick's partials (one tile a card, kept so the next
/// token is an id the embedding's bound check takes). **Results wrong, never for real work:**
/// each card keeps whatever its destinations held in the other card's columns. Process-wide.
#[doc(hidden)]
pub fn probe_no_exchanges(on: bool) {
    NO_EXCHANGES.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub(super) static PERTURB: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
pub(super) static PARK_AT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A negative control: the next weight dealt over the cards has card 1's first part doubled --
/// one card's half of it corrupted. A power of two, so the corruption survives whatever format the
/// part is stored in after it is dealt (a BFP8 block's shared exponent moves by one, its
/// mantissas unchanged): `1 + 2^-8` rounded away in BFP8's 7-bit mantissas, and silicon's
/// control saw nothing (run `1795986110`). Once; process-wide; never for real work.
#[doc(hidden)]
pub fn probe_perturb_next_split() {
    PERTURB.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// A negative control: card 1's receiving E1 parked just before exchange `n` (counted from the
/// engine's start; 0 off), so that gather never arrives: the wait must be reported, not hung.
/// Process-wide; never for real work.
#[doc(hidden)]
pub fn probe_park_receiver_at(n: u64) {
    PARK_AT.store(n, std::sync::atomic::Ordering::Relaxed);
    *PARKED.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

pub(super) static PARKED: std::sync::Mutex<Option<std::time::Instant>> =
    std::sync::Mutex::new(None);

/// When [`probe_park_receiver_at`]'s receiver was parked, if it has been: how long the withheld
/// gather took to be reported is measured from here, not from the model's load.
#[doc(hidden)]
pub fn probe_parked_at() -> Option<std::time::Instant> {
    *PARKED.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) static ONE_TILE_OFF: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A negative control for one product a card over a fused weight's parts: each
/// card's second part written one tile column on from its place in the result.
/// **The results are wrong** wherever a card holds more than one part. Process-wide; never for
/// real work.
#[doc(hidden)]
pub fn probe_parts_one_tile_off(on: bool) {
    ONE_TILE_OFF.store(on, std::sync::atomic::Ordering::Relaxed);
}
pub(super) static PICK_LOCAL: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A negative control for the greedy pick on a split row ([`TpEngine`]'s `argmax_row`): each
/// card's argmax counts its indices from its own first column, not the row's. **The ids are
/// wrong** wherever card 1's best wins, and a tie across the halves can go to card 1.
/// Process-wide; never for real work.
#[doc(hidden)]
pub fn probe_split_pick_local(on: bool) {
    PICK_LOCAL.store(on, std::sync::atomic::Ordering::Relaxed);
}
pub(super) static HEADS_AT_START: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A negative control for attention by head: every card's heads rebased to its part's first
/// column (each card's items all read its first head's keys and values, in decode attention and a
/// chunk's batched products). **The results are wrong** wherever a card holds more than one
/// head. Process-wide; never for real work.
#[doc(hidden)]
pub fn probe_heads_at_part_start(on: bool) {
    HEADS_AT_START.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub(super) static NO_ROW_OPS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A negative control for the row-local forms ([`TpEngine`]'s `row_op`): off, an element-wise op
/// or a row reduction on a chunk's rows of attention by head is refused by name, as before they
/// were built (silicon run `1795995621`: the composed softmax's `SCALE_MASK_FILL`). Process-wide;
/// for gates.
#[doc(hidden)]
pub fn probe_no_row_ops(on: bool) {
    NO_ROW_OPS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub(super) static K_HALF_OFF: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
pub(super) static SUM_ONE_BLOCK: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
pub(super) static FUSED_ADDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many residual adds took a held sum ([`TpEngine`]'s `ADD_ADD`) in this
/// process: what a gate reads to see a model's route fuse them. For gates.
#[doc(hidden)]
pub fn probe_fused_adds() -> u64 {
    FUSED_ADDS.load(std::sync::atomic::Ordering::Relaxed)
}

/// A negative control for the fused sum: the residual's add reads card 0's half
/// twice (`x + (p0 + p0)`). **Results wrong.** Process-wide; never for real work.
#[doc(hidden)]
pub fn probe_fused_sum_one_block(on: bool) {
    SUM_ONE_BLOCK.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub(super) static HALVES_SWAPPED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

pub(super) static EXPERT_IDS_OFF: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Negative control: card 1's local expert ids one expert off (each of its experts read as
/// the next one down: `id - held + 1`), so a routed product over experts dealt by expert reads
/// the wrong blocks on card 1.
#[doc(hidden)]
pub fn probe_expert_ids_one_off(on: bool) {
    EXPERT_IDS_OFF.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// A negative control for the Megatron layout's products: card 1 reads its `K` half of `A` one
/// tile column early (its rows of `B` against `A`'s columns one tile off). **The results are
/// wrong.** Process-wide; never for real work.
#[doc(hidden)]
pub fn probe_k_half_one_tile_off(on: bool) {
    K_HALF_OFF.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The Megatron layout's halves added card 1's first. Two F32 terms: IEEE addition is
/// commutative (`round(p0 + p1)` is `round(p1 + p0)`, signed zeros and infinities alike), so the
/// order of two halves cannot change a bit, and this probe is a check that the device's add is
/// that, not a control (the fixed order binds from three parts on). Process-wide; for gates.
#[doc(hidden)]
pub fn probe_halves_card1_first(on: bool) {
    HALVES_SWAPPED.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// One trace's replays under the exchange meter ([`probe_exchange_meter`]).
#[derive(Clone, Debug)]
pub struct TraceMeter {
    /// Its name (`Step(512)`, `Chunk { .. }`: `SharedStateTraces`' keys), or `#<number>`.
    pub trace: String,
    /// Its replays while the meter was armed.
    pub replays: u32,
    /// The last of them: each exchange's record and, on silicon, every E1's ring.
    pub last: tt_kernels::mesh::MeteredReplay,
}

/// Arm (`on`) the exchange meter on `device`'s tensor-parallel engine, or disarm it and return
/// what it recorded (`docs/guide/multi-card.md`): while armed, every replay
/// of a trace runs once with every E1's trace ring on ([`Mesh::replay_metered`]), and the last
/// replay of each trace is kept with its exchanges' records (transfers, pieces and bytes a
/// sender, labelled `tp gather: <what made the result>`). Each replay then pays the rings'
/// reads: arm it around a generation that is not timed. Refused by a device that is not
/// tensor-parallel.
#[doc(hidden)]
pub fn probe_exchange_meter(device: crate::TtDevice, on: bool) -> Result<Vec<TraceMeter>, TtError> {
    crate::server::run(device, move |e, _| e.probe_exchange_meter(on))
}
