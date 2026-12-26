//! Tensor parallelism: one Burn device computing on two cards
//! (`docs/guide/multi-card.md`), an [`Engine`] over a [`Mesh`] of two sessions.
//!
//! **What a buffer is.** Every buffer the engine names is either *replicated* -- the same bits on
//! both cards, each card's copy in its own [`DramBuffers`] -- or a weight's *parts*: the columns of
//! a `[K, N]` matrix dealt over the cards by [`Engine::place_split`], each segment of a fused
//! matrix (`q | k | v`, `gate | up`) split on its own, so each card holds its share of every
//! segment and nothing whole: its shares side by side as one tensor (`[q_c | k_c | v_c]`).
//!
//! **What runs where.** Every op runs on both cards on the same replicated inputs: the same
//! ops on the same bits make the same bits, so a replicated buffer stays one value. A product of
//! a replicated `A` (at most 32 rows: a decode row, or a chunk's) and a split `B` runs as one
//! product a card, as one card runs it, each of its output columns written where it lies in one
//! whole-width tensor on that card (`Session::matmul_dram_into_runs`: `q_c`'s, `k_c`'s and
//! `v_c`'s columns are three runs of it), and one exchange sends each card's columns
//! into the same columns on the other ([`Mesh::exchange_many_into`]): the product, whole and
//! replicated, with no join op, bit for bit one card's (each output column's `K` sum whole on
//! one unit in its single-card order). A large transposed replicated `B` (a tied table read as
//! the head) is dealt the same way by row views of it: no weight moves. Any other op that reads a
//! split buffer is refused by name.
//!
//! **The Megatron layout** (the only layout): `o` and `down` are
//! row-parallel, each card its `K` half's rows of the weight over every column ([`RowParts`]); a
//! product over one is each card's half summed into an F32 partial, one exchange of the
//! partials, and on both cards the halves added (card 0's first) and rounded once at the pack.
//! Its `A` (attention's context by head, `silu * up`) is split by those same halves, so it is
//! read where it lies: two exchanges a layer. The arithmetic is not one card's default (one `K`
//! chain) but its oracle's, `TT_ROW_PARALLEL=halves` ([`set_row_parallel_halves`]), bit for bit:
//! a tensor-parallel step keeps its own deterministic order under either contract.
//!
//! **What stays split.** A split product's result is held split (each card's columns of a
//! whole-width tensor) and gathered only where an op reads it whole. Element-wise ops on alike
//! splits (`silu(gate) * up`) stay split. **Attention by head** (part 2): `q`, `k` and `v` dealt
//! by heads (`place_split`'s units: a key/value head's query heads, a head) and the KV cache
//! placed by heads when it is made ([`place_heads`]: each card holds its heads' columns only, a
//! narrow tensor, half the GDDR), RoPE (`Session::rope_into`), the cast of `v` to the cache's type
//! (`Session::cast_block_into`), a block copy of a split result, the cache's row writes (in place
//! and copying, each card its part's columns of the row) and decode attention
//! (`Session::attention_rows_into`: each card its heads, the context held split) run on each
//! card's heads with no exchange: a decode layer's first gather is the context, as `o`'s `A`. A
//! prompt chunk's composed attention runs each batched product over the cache on both cards with
//! every item (an item whose cache block is the other card's pointed at this card's part, its
//! rows garbage here), the scores and probabilities held as each card's valid rows ([`Rows`],
//! never gathered), `softmax_rows` row by row, and the context's block copy a column split again.
//! Operands not split alike run whole, gathered first, bit for bit either way; a cache placed by
//! heads read by any other op is refused by name. **The greedy pick on a split row** (part 3, a
//! tied head's logits): each card's argmax over its columns as one partial (the row's own
//! indices), one small exchange of those, and the argmax's own choice over both on both cards,
//! the single card's id bit for bit; a trace's split results stay split past its capture, split
//! again after each replay, so a greedy step gathers no logits. Another capture that reads one
//! whole (a sampler's choice over a step's logits) joins it itself, each of its replays again.
//!
//! **Where gathers land: the cross-card rules.** A card passes exchange `i` once the other card's
//! half has arrived; the other card sends `i + 1` as soon as it has passed `i`, while this card
//! may still run ops issued after `i`. So:
//! - a gather's destination never takes slots another tensor used: destinations are runs of tiles
//!   of chunks of one tensor a card and element, never handed back to the session's allocator
//!   (whose own temporaries are freed inside ops, out of the engine's sight), grown as the work
//!   needs them with both cards idle first (no reader of the new slots outstanding) and from the
//!   allocator's free space, never a capture's pool;
//! - a destination freed (by Burn) after exchange `f` is a destination again only from exchange
//!   `f + 2`: by then its readers, issued before the free, ran before this card reached `f + 1`,
//!   and its own columns, sent at or before `f`, were read before the other card reached `f + 1`;
//! - a trace's destinations are its own until it is released (its outputs are held past its
//!   replays, so another trace may not reuse their slots), and a replay starts and ends with both
//!   cards idle, so no replay meets another's or an eager op's exchange.
//!
//! So the reserve is the eager work's runs plus each kept trace's, each bounded by its gathers in
//! flight and its held outputs: it scales with the model and the traces kept, not a fixed size. A
//! reserve that cannot grow (GDDR full) is refused by name.

// `c` names a card: it indexes the mesh and each card's buffers alike.
#![allow(clippy::needless_range_loop)]

use std::collections::HashMap;

use tt_device::Transport;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::mesh::{Mesh, MeshTrace};
use tt_kernels::session::{BatchedLayout, Session};
use tt_kernels::tensor::{Block, BlockMove, BlockOperand, DramTensor, Elem, Layout};

use crate::error::TtError;
use crate::server::{
    BlockArg, BufferId, DramBuffers, Engine, GenericTraceRun, InputPayload, OutputKind,
    OutputPayload, PowArg, SortedBuffers, TraceRun,
};
use crate::{ElementwiseMode, MatmulMode};

/// Tiles a card's gather reserve grows by at least, of each element (F32, BF16), unless
/// `TT_TP_RESERVE_TILES` says otherwise: 1,024 F32 tiles are ~4 MB a card. It grows by a gather's
/// own size where that is more.
pub const RESERVE_TILES: usize = 1024;

/// The narrowest transposed replicated `B` a product deals over the cards by row views (a tied
/// table read as the head): narrower ones run on both cards whole.
pub const TRANSPOSED_SPLIT_MIN: usize = 4096;

static WHOLE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static REUSE_AT_ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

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

static NO_EXCHANGES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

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

static PERTURB: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static PARK_AT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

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

static PARKED: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);

/// When [`probe_park_receiver_at`]'s receiver was parked, if it has been: how long the withheld
/// gather took to be reported is measured from here, not from the model's load.
#[doc(hidden)]
pub fn probe_parked_at() -> Option<std::time::Instant> {
    *PARKED.lock().unwrap_or_else(|e| e.into_inner())
}

/// `(first column, columns, [rows, cols] of its own tensor)` of a part ([`TpEngine::probe_parts`]).
pub type PartDims = (usize, usize, [usize; 2]);

/// Column (or row) ranges, `(first, count)`.
type Ranges = Vec<(usize, usize)>;

/// Each card's column (or row) ranges.
type CardCols = [Ranges; 2];

/// One of a split weight's parts on one card: its columns `col0..col0 + cols` of the whole. A
/// card's parts share one tensor `id`, side by side in the whole's order (`[q_c | k_c | v_c]`),
/// so a product over them is one product a card; a KV cache placed by heads has
/// one part a card, the whole tensor.
#[derive(Clone, Copy, Debug)]
struct Part {
    id: BufferId,
    col0: usize,
    cols: usize,
}

/// A weight dealt over the cards ([`Engine::place_split`]): each card's parts, of one tensor.
#[derive(Clone, Debug)]
struct Parts {
    rows: usize,
    cols: usize,
    cards: [Vec<Part>; 2],
}

/// A result held split (`docs/guide/multi-card.md`): card `c`'s buffer is a
/// whole-width tensor of which only its columns `cols[c]` hold the result yet. One exchange of
/// those columns ([`TpEngine::gather`]) makes it replicated, done when an op reads it whole; an
/// element-wise op on alike splits runs on each card's columns and stays split.
#[derive(Clone, Debug)]
struct Pending {
    ids: [BufferId; 2],
    cols: [Vec<(usize, usize)>; 2],
    /// What made it (`product 1x2048x6144`, `attention by head`, ...): its gather's exchange
    /// is labelled `tp gather: <made>` (the profile mode's op label and the exchange meter's).
    made: &'static str,
}

/// What made the greedy pick's partials ([`TpEngine::split_argmax`]).
const PICK: &str = "the greedy pick's partials";

/// Whether `kind` is an element-wise chain with a row sum (`tt_kernels::sfpu::chain::Chain::reduces`):
/// its result is one row of its operands' columns, so it is not run on each card's columns by
/// [`TpEngine::split_eltwise`].
fn reduces(kind: u32) -> bool {
    tt_kernels::sfpu::chain::get(kind).is_some_and(|c| c.reduces().is_some())
}

/// `s` as a `&'static str`, each distinct string leaked once: the labels of what made a split
/// result (a few dozen kinds in a model).
fn intern(s: String) -> &'static str {
    static NAMES: std::sync::Mutex<std::collections::BTreeSet<&'static str>> =
        std::sync::Mutex::new(std::collections::BTreeSet::new());
    let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&n) = names.get(s.as_str()) {
        return n;
    }
    let n: &'static str = Box::leak(s.into_boxed_str());
    names.insert(n);
    n
}

/// A result valid in some of its rows a card (attention by head): a prompt chunk's
/// batched products over a KV cache placed by heads run every item on both cards, an item whose
/// block is the other card's pointed at a block of its own part, so card `c`'s buffer (the whole
/// tensor) holds the result in its rows `rows[c]` alone (its own items'), the rest garbage. Never
/// gathered: read only by `softmax_rows` (row by row), a batched product and the context's copy
/// (`copy_blocks`), which makes it a column split again; anything else is refused by name.
#[derive(Clone, Debug)]
struct Rows {
    ids: [BufferId; 2],
    rows: [Vec<(usize, usize)>; 2],
}

/// A row-parallel weight dealt over the cards by its rows (the Megatron layout):
/// card `c` holds rows `k[c]` (`(first, count)`) of `[rows, cols]`, every column, as a tensor of
/// its own `ids[c]`. Read only as a product's `B` ([`TpEngine::row_product`]).
#[derive(Clone, Debug)]
struct RowParts {
    rows: usize,
    cols: usize,
    k: [(usize, usize); 2],
    ids: [BufferId; 2],
}

/// A mixture-of-experts layer's expert matrix dealt over the cards by expert
/// ([`Engine::place_experts`]): card `c` holds experts `c held..(c + 1) held` and after them one
/// zero block, `held + 1` blocks along `dim` (1: column blocks, `gate`/`up`; 0: row blocks,
/// `down`), as a tensor of its own `ids[c]`. Read only by a routed product
/// ([`TpEngine::routed_by_expert`]).
#[derive(Clone, Debug)]
struct Experts {
    dim: usize,
    rows: usize,
    cols: usize,
    held: usize,
    ids: [BufferId; 2],
}

/// Each card's own values of one shape: a routed product over experts dealt by
/// expert reads only the card's experts (the other card's as its zero block), so the cards'
/// results differ. Element-wise ops and repacks run on each card and keep it ([`TpEngine::local_op`]);
/// a routed `down` over experts dealt alike makes it the halves of a sum; anything else refuses it
/// by name.
#[derive(Clone, Debug)]
struct Local {
    ids: [BufferId; 2],
    made: &'static str,
}

#[derive(Clone, Debug)]
enum Placed {
    /// The same bits on both cards: card `c`'s buffer.
    Rep([BufferId; 2]),
    /// Columns dealt over the cards: a weight's (`place_split`), or a KV cache's by heads
    /// (`place_heads`, one part a card).
    Parts(Parts),
    /// Rows dealt over the cards: a row-parallel weight's (`place_split` along `dim` 0, Megatron).
    RowParts(RowParts),
    Pending(Pending),
    Rows(Rows),
    /// A row-parallel product's result held as its two halves' partials, not yet summed:
    /// summed into the residual by the next add (`ADD_ADD`), or summed on its own when any
    /// other op reads it.
    Halves(HalvesSum),
    /// An expert matrix dealt by expert.
    Experts(Experts),
    /// Each card's own values: a routed product's over experts dealt by expert.
    Local(Local),
}

/// A row-parallel product's partials on each card, both halves in its own `[m, 2 np]` F32 tensor
/// (`ids[c]`; the other card's half already put back in its rows), their sum `[m, n]` of `out` not
/// yet made: [`TpEngine::gather_for`] makes it (`Session::halves_sum_as`) for any reader but an
/// add, which takes the partials as they lie (`kind_sfpu::ADD_ADD`, bit for bit the sum then the
/// add: both F32 roundings kept).
#[derive(Clone, Debug)]
struct HalvesSum {
    ids: [BufferId; 2],
    m: usize,
    n: usize,
    at: [usize; 2],
    out: Elem,
}

static ONE_TILE_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A negative control for one product a card over a fused weight's parts: each
/// card's second part written one tile column on from its place in the result.
/// **The results are wrong** wherever a card holds more than one part. Process-wide; never for
/// real work.
#[doc(hidden)]
pub fn probe_parts_one_tile_off(on: bool) {
    ONE_TILE_OFF.store(on, std::sync::atomic::Ordering::Relaxed);
}
static PICK_LOCAL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A negative control for the greedy pick on a split row ([`TpEngine`]'s `argmax_row`): each
/// card's argmax counts its indices from its own first column, not the row's. **The ids are
/// wrong** wherever card 1's best wins, and a tie across the halves can go to card 1.
/// Process-wide; never for real work.
#[doc(hidden)]
pub fn probe_split_pick_local(on: bool) {
    PICK_LOCAL.store(on, std::sync::atomic::Ordering::Relaxed);
}
static HEADS_AT_START: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A negative control for attention by head: every card's heads rebased to its part's first
/// column (each card's items all read its first head's keys and values, in decode attention and a
/// chunk's batched products). **The results are wrong** wherever a card holds more than one
/// head. Process-wide; never for real work.
#[doc(hidden)]
pub fn probe_heads_at_part_start(on: bool) {
    HEADS_AT_START.store(on, std::sync::atomic::Ordering::Relaxed);
}

static NO_ROW_OPS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A negative control for the row-local forms ([`TpEngine`]'s `row_op`): off, an element-wise op
/// or a row reduction on a chunk's rows of attention by head is refused by name, as before they
/// were built (silicon run `1795995621`: the composed softmax's `SCALE_MASK_FILL`). Process-wide;
/// for gates.
#[doc(hidden)]
pub fn probe_no_row_ops(on: bool) {
    NO_ROW_OPS.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Where a card's block at column `c0` of a tensor placed by heads lies in its part (`col0` its
/// first column): `c0 - col0`, or `0` under [`probe_heads_at_part_start`].
fn rebased(c0: usize, col0: usize) -> usize {
    match HEADS_AT_START.load(std::sync::atomic::Ordering::Relaxed) {
        true => 0,
        false => c0 - col0,
    }
}

static K_HALF_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static SUM_ONE_BLOCK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static FUSED_ADDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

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

static HALVES_SWAPPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

static EXPERT_IDS_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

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

/// 0: the environment says; 1: one chain (the default); 2: the halves.
static ROW_PARALLEL: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The one-card oracle of the Megatron layout, on any topology: with `on`, a weight
/// placed along its rows (`Llama::place_split`'s `o` and `down`, `Engine::place_split` with `dim`
/// 0) is held on one card as two `K` row blocks split where two cards would split it, and every
/// product over it is the two halves' partials, each from zero in the product's own order, added
/// in F32 (the first half first) and rounded once at the pack to the product's element
/// (`Session::matmul_dram_halves_as`): the arithmetic two cards run in the Megatron layout, bit
/// for bit. Off (the default), one card's products are one `K` chain, as always. Overrides
/// `TT_ROW_PARALLEL` (`halves`, or `chain`, the default). Process-wide; read when a weight is
/// placed (a model's load), so set it before.
pub fn set_row_parallel_halves(on: bool) {
    ROW_PARALLEL.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
}

/// Whether row-parallel weights run as two `K` halves ([`set_row_parallel_halves`], else
/// `TT_ROW_PARALLEL`). Any other value of the variable is refused by name.
pub fn row_parallel_halves() -> Result<bool, TtError> {
    match ROW_PARALLEL.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return Ok(false),
        2 => return Ok(true),
        _ => {}
    }
    match std::env::var("TT_ROW_PARALLEL").as_deref() {
        Err(_) | Ok("chain") => Ok(false),
        Ok("halves") => Ok(true),
        Ok(other) => Err(TtError::unsupported(format!(
            "TT_ROW_PARALLEL={other}: `chain` (the default: one `K` chain a product) or `halves` \
             (the Megatron layout's two `K` halves, added in F32 and rounded once)"
        ))),
    }
}

/// Where a row-parallel weight of `K` rows (`segments`, one `(K, unit)`: `o`'s by a key/value
/// head's query heads, `down`'s by tile columns) splits: card 0's rows `0..h`, card 1's `h..K`,
/// `h` = [`deal_units`]'s first half, a whole number of units (so of tiles). `None` where one card
/// would hold nothing (one unit: the weight stays whole, its products one chain). Refused by name:
/// more than one segment, a unit not whole tiles ([`check_units`]).
pub fn row_split(segments: &[(usize, usize)]) -> Result<Option<usize>, TtError> {
    check_units(segments)?;
    if segments.len() != 1 {
        return Err(TtError::unsupported(format!(
            "tensor parallelism: a weight split along its rows (`K`) in {} segments \
             {segments:?} (one: a row-parallel projection's `K` is one matrix's)",
            segments.len()
        )));
    }
    let (first, second) = (deal_units(segments, 0), deal_units(segments, 1));
    match (first.first(), second.first()) {
        (Some(&(0, h)), Some(_)) if h % 32 == 0 => Ok(Some(h)),
        (Some(&(0, h)), Some(_)) => Err(TtError::unsupported(format!(
            "tensor parallelism: a `K` split at row {h}, not on a tile boundary"
        ))),
        _ => Ok(None),
    }
}

/// Card `c`'s columns of a split of `widths` (segments side by side): `(first column, width)` a
/// segment. Card 0 takes each segment's first half, rounded up to a tile column; card 1 the rest.
pub fn deal(widths: &[usize], c: usize) -> Vec<(usize, usize)> {
    let units: Vec<(usize, usize)> = widths.iter().map(|&w| (w, 32)).collect();
    deal_units(&units, c)
}

/// [`deal`] of `(width, unit)` segments: card 0 takes each segment's first half rounded up to a
/// whole `unit` (a tile column, 32; a head's width, so a head stays on one card), card 1 the rest.
/// Units are checked by [`check_units`].
pub fn deal_units(segments: &[(usize, usize)], c: usize) -> Vec<(usize, usize)> {
    let mut at = 0;
    let mut out = Vec::new();
    for &(w, unit) in segments {
        let h = (w / 2).div_ceil(unit) * unit;
        let h = h.min(w);
        let (first, width) = if c == 0 { (at, h) } else { (at + h, w - h) };
        if width > 0 {
            out.push((first, width));
        }
        at += w;
    }
    out
}

/// Segments a split deals: each a whole number of its unit, the unit whole tile columns (a
/// multiple of 32: a tile column, or a head of a multiple of 32 columns). Anything else is refused
/// by name: a head narrower than a tile, or not a whole number of tiles, would put two cards'
/// columns in one tile.
pub fn check_units(segments: &[(usize, usize)]) -> Result<(), TtError> {
    for &(w, unit) in segments {
        if unit == 0 || unit % 32 != 0 {
            return Err(TtError::unsupported(format!(
                "tensor parallelism: columns dealt in units of {unit} (a unit is whole tile \
                 columns, a multiple of 32: a head of {unit} columns cannot be split by heads)"
            )));
        }
        if w == 0 || (unit != 32 && w % unit != 0) {
            return Err(TtError::unsupported(format!(
                "tensor parallelism: a segment of {w} columns is not a whole number of its units \
                 of {unit}"
            )));
        }
    }
    Ok(())
}

/// Whether the column (or row) ranges `ranges` cover `lo..lo + w`.
fn covers(ranges: &[(usize, usize)], lo: usize, w: usize) -> bool {
    let mut r = ranges.to_vec();
    r.sort_unstable();
    let (mut at, end) = (lo, lo + w);
    for (s, n) in r {
        if s <= at && s + n > at {
            at = s + n;
        }
    }
    at >= end
}

/// Ranges sorted and adjacent or overlapping ones made one.
fn merged(mut v: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    v.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (s, n) in v {
        match out.last_mut() {
            Some((ls, ln)) if *ls + *ln >= s => *ln = (*ln).max(s + n - *ls),
            _ => out.push((s, n)),
        }
    }
    out
}

/// Whether any range of `a` meets one of `b`.
fn meet(a: &[(usize, usize)], b: &[(usize, usize)]) -> bool {
    a.iter()
        .any(|&(s, n)| b.iter().any(|&(t, m)| s < t + m && t < s + n))
}

/// Who may take a free run of a reserve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Owner {
    /// Eager work, or a capture (which then keeps it).
    Eager,
    /// Capture (then trace) `k` alone, until it is released: its replays write it. Not shared
    /// between traces: a trace's outputs are held past its replays, and another trace's replay
    /// reusing their slots as a temporary would overwrite them. So the reserve is the eager
    /// work's plus each kept trace's own, each bounded by its gathers in flight (a run is free
    /// again two exchanges on) and its outputs.
    Trace(u64),
}

/// A free run of tiles of a reserve, `t0` counted over its chunks end to end.
#[derive(Clone, Copy, Debug)]
struct Run {
    t0: usize,
    n: usize,
    /// The first exchange count at which it may be a destination again.
    ready: u64,
    owner: Owner,
}

/// One element's gather destinations: chunks of `[1, tiles * 32]` a card, never freed, grown as
/// the work needs them (a full sync of both cards first: the new slots have no reader on
/// either), whose runs of tiles are handed out by the cross-card rules (module docs).
struct Reserve {
    elem: Elem,
    /// Each chunk's first tile and tiles.
    chunks: Vec<(usize, usize)>,
    free: Vec<Run>,
}

impl Reserve {
    fn new(elem: Elem) -> Self {
        Reserve {
            elem,
            chunks: Vec::new(),
            free: Vec::new(),
        }
    }

    fn tiles(&self) -> usize {
        self.chunks.iter().map(|c| c.1).sum()
    }

    /// The chunk tile `t` is in, and its place there.
    fn chunk_of(&self, t: usize) -> (usize, usize) {
        let i = self
            .chunks
            .iter()
            .position(|&(s, n)| (s..s + n).contains(&t))
            .expect("a tile of the reserve");
        (i, t - self.chunks[i].0)
    }

    fn grow(&mut self, tiles: usize) -> usize {
        let start = self.tiles();
        self.chunks.push((start, tiles));
        self.free.push(Run {
            t0: start,
            n: tiles,
            ready: 0,
            owner: Owner::Eager,
        });
        self.merge();
        self.chunks.len() - 1
    }

    /// A run of `n` tiles at exchange count `now`, for eager work or capture `capture`.
    fn take(&mut self, n: usize, now: u64, capture: Option<u64>) -> Option<usize> {
        let i = self.free.iter().position(|r| {
            r.n >= n
                && r.ready <= now
                && (r.owner == Owner::Eager || capture.is_some_and(|k| r.owner == Owner::Trace(k)))
        })?;
        let r = self.free[i];
        if r.n == n {
            self.free.remove(i);
        } else {
            self.free[i].t0 += n;
            self.free[i].n -= n;
        }
        Some(r.t0)
    }

    fn give(&mut self, t0: usize, n: usize, ready: u64, owner: Owner) {
        self.free.push(Run {
            t0,
            n,
            ready,
            owner,
        });
        self.merge();
    }

    /// Adjacent free runs of one chunk, one owner and one readiness made one (a run's readiness is
    /// never raised to its neighbour's: the whole reserve would wait for its last freed run).
    fn merge(&mut self) {
        self.free.sort_by_key(|r| r.t0);
        let mut merged: Vec<Run> = Vec::new();
        for r in std::mem::take(&mut self.free) {
            match merged.last_mut() {
                Some(m)
                    if m.t0 + m.n == r.t0
                        && m.owner == r.owner
                        && m.ready == r.ready
                        && self.chunk_of(m.t0).0 == self.chunk_of(r.t0).0 =>
                {
                    m.n += r.n;
                }
                _ => merged.push(r),
            }
        }
        self.free = merged;
    }
}

/// A gather's destination: a run of a reserve.
#[derive(Clone, Copy, Debug)]
struct Gather {
    reserve: usize,
    t0: usize,
    n: usize,
    /// Made in capture `k`: trace `k`'s, which its replays write.
    trace: Option<u64>,
}

/// A row-parallel weight read by anything but a product with it as `B`: refused by name.
fn row_parts_refused(p: &RowParts, op: &str) -> TtError {
    TtError::unsupported(format!(
        "tensor parallelism: a weight split over the cards by its rows ([{}, {}], the Megatron \
         layout's `o` or `down`: `place_split` along `K`, card 0 rows {}..{}) is read only as a \
         product's `B`, untransposed, by at most 32 rows of `A`, not by {op}",
        p.rows,
        p.cols,
        p.k[0].0,
        p.k[0].0 + p.k[0].1
    ))
}

fn experts_refused(x: &Experts, op: &str) -> TtError {
    TtError::unsupported(format!(
        "tensor parallelism: an expert matrix dealt by expert ([{}, {}], {} experts a card along \
         dimension {}: `place_experts`, read only by a routed product over its experts), not by {op}",
        x.rows, x.cols, x.held, x.dim
    ))
}

fn local_refused(l: &Local, op: &str) -> TtError {
    TtError::unsupported(format!(
        "tensor parallelism: a result whose values differ per card ({}: each card's own experts; \
         read only by element-wise ops, repacks and a routed `down` over experts dealt alike), \
         not by {op}",
        l.made
    ))
}

/// Each buffer id of one card, for an op's arguments.
struct Map<'a> {
    placed: &'a HashMap<BufferId, Placed>,
    card: usize,
    op: &'static str,
    /// Split results the op asked for whole: gathered, and the op run again ([`TpEngine::each`]).
    missing: &'a std::cell::RefCell<Vec<BufferId>>,
    /// A row-local op ([`TpEngine::row_op`]): [`Rows`] operands are read as each card's own
    /// buffer, and noted here; else they are refused.
    rows: Option<&'a std::cell::RefCell<Vec<Rows>>>,
    /// An op run on each card's own values ([`TpEngine::local_op`]): a [`Local`] operand is read
    /// as the card's own buffer; else it is refused.
    local: bool,
}

impl Map<'_> {
    fn id(&self, id: BufferId) -> Result<BufferId, TtError> {
        match self.placed.get(&id) {
            Some(Placed::Rep(ids)) => Ok(ids[self.card]),
            Some(Placed::Pending(_)) => {
                self.missing.borrow_mut().push(id);
                Err(TtError::Device(format!(
                    "tensor parallelism: buffer {id} is split (gathered before {})",
                    self.op
                )))
            }
            Some(Placed::Parts(p)) => Err(TtError::unsupported(format!(
                "{}: a tensor split over the cards by columns ([{}, {}]: a weight by \
                 `place_split`, read only by a product of a replicated row of at most 32 rows; \
                 a KV cache by `place_heads`, read only by its writes, attention and a prompt \
                 chunk's batched products), not by {}",
                "tensor parallelism", p.rows, p.cols, self.op
            ))),
            Some(Placed::RowParts(p)) => Err(row_parts_refused(p, self.op)),
            Some(Placed::Experts(x)) => Err(experts_refused(x, self.op)),
            Some(Placed::Local(l)) => match self.local {
                true => Ok(l.ids[self.card]),
                false => Err(local_refused(l, self.op)),
            },
            Some(Placed::Halves(_)) => {
                self.missing.borrow_mut().push(id);
                Err(TtError::Device(format!(
                    "tensor parallelism: buffer {id} is a sum not yet made (made before {})",
                    self.op
                )))
            }
            Some(Placed::Rows(r)) => match self.rows {
                Some(seen) => {
                    seen.borrow_mut().push(r.clone());
                    Ok(r.ids[self.card])
                }
                None => Err(TtError::unsupported(format!(
                    "tensor parallelism: buffer {id} holds each card's rows of attention by head \
                     over a KV cache placed by heads (read only by row-local ops: element-wise \
                     ops on whole rows, reductions along a row, `softmax_rows`; a batched \
                     product over the cache and the context's block copy), not by {}",
                    self.op
                ))),
            },
            None => Err(TtError::Device(format!("no device buffer {id}"))),
        }
    }
    fn opt(&self, id: Option<BufferId>) -> Result<Option<BufferId>, TtError> {
        id.map(|i| self.id(i)).transpose()
    }
    fn blk(&self, a: BlockArg) -> Result<BlockArg, TtError> {
        Ok(BlockArg {
            id: self.id(a.id)?,
            ..a
        })
    }
    fn oblk(&self, a: Option<BlockArg>) -> Result<Option<BlockArg>, TtError> {
        a.map(|b| self.blk(b)).transpose()
    }
    fn ids(&self, ids: &[BufferId]) -> Result<Vec<BufferId>, TtError> {
        ids.iter().map(|&i| self.id(i)).collect()
    }
    fn pow(&self, p: PowArg) -> Result<PowArg, TtError> {
        Ok(match p {
            PowArg::Tensor(i) => PowArg::Tensor(self.id(i)?),
            PowArg::Int(i) => PowArg::Int(self.id(i)?),
            PowArg::Scalar(s) => PowArg::Scalar(s),
        })
    }
}

/// The engine (module docs).
pub struct TpEngine<T: Transport> {
    mesh: Mesh<T>,
    bufs: [DramBuffers; 2],
    route: SrcRoute,
    fidelity: Fidelity,
    budget: u64,
    placed: HashMap<BufferId, Placed>,
    next: BufferId,
    reserves: Vec<Reserve>,
    /// Each reserve's chunks on each card, never freed.
    parents: Vec<Vec<[DramTensor; 2]>>,
    /// Tiles a reserve grows by at least.
    step: usize,
    gathers: HashMap<BufferId, Gather>,
    /// The math mode both sessions run in.
    mode: tt_kernels::sfpu::approx::MathMode,
    /// Exchanges enqueued so far, eager and captured.
    exchanges: u64,
    /// The capture open, by its number.
    capturing: Option<u64>,
    next_capture: u64,
    traces: HashMap<u64, MeshTrace>,
    /// Each trace's results left split at its capture's end: each replay rewrites each card's
    /// columns of them, so they are split again after it.
    split_outputs: HashMap<u64, Vec<(BufferId, Pending)>>,
    /// While a capture is open: other traces' split results its start left split
    /// ([`Engine::begin_trace`]), joined inside it if an op of it reads them.
    left_split: Vec<(BufferId, Pending)>,
    /// Each trace's joins of other traces' split results: whole after each replay of it.
    joins: HashMap<u64, Vec<(BufferId, [BufferId; 2])>>,
    /// Traces' names (`Engine::set_trace_name`), by the engine's number and by each card's
    /// session trace (the profile mode's key), kept past a release.
    trace_names: HashMap<u64, String>,
    card_names: [std::collections::BTreeMap<u64, String>; 2],
    /// While the profile mode is on: each card's replays' input write, replay and output read,
    /// by its session trace.
    replay_times: Option<[std::collections::BTreeMap<u64, Vec<[std::time::Duration; 4]>>; 2]>,
    /// While the exchange meter is armed ([`probe_exchange_meter`]): each trace's replays so
    /// far and its last one metered, by name.
    metered: Option<std::collections::BTreeMap<String, (u32, tt_kernels::mesh::MeteredReplay)>>,
    /// Each card's local expert ids of a routed product's ids buffer ([`TpEngine::local_ids`]),
    /// by the ids' buffer and the experts a card holds; freed with the ids.
    local_ids: HashMap<(BufferId, usize), [BufferId; 2]>,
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

/// How [`TpEngine::begin_mesh_trace`] opens a capture on both cards (`Mesh::begin_trace` and its
/// residency forms).
#[derive(Copy, Clone)]
enum Begin {
    Plain,
    Planning,
    Planned(u64),
    Cached(u64),
}

impl<T: Transport> TpEngine<T>
where
    Session<T>: Send,
{
    /// Over `mesh` (both sessions with GDDR enabled), its gather reserve growing by
    /// `reserve_tiles` tiles at least.
    pub fn new(
        mut mesh: Mesh<T>,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        reserve_tiles: usize,
    ) -> Result<Self, TtError> {
        let reserves = vec![Reserve::new(Elem::F32), Reserve::new(Elem::BF16)];
        match std::env::var("TT_TP_EXCHANGES").as_deref() {
            Ok("none") => probe_no_exchanges(true),
            Ok("all") => probe_no_exchanges(false),
            Ok(other) => {
                return Err(TtError::Device(format!(
                    "TT_TP_EXCHANGES={other}: `all` (the default) or `none` (a meter: every \
                     gather but the pick's the exchange op alone, results wrong)"
                )))
            }
            Err(_) => {}
        }
        // Retired 2026-11-30 (failed-approaches): v1's gathers at the product and the columns
        // layout; the Megatron layout is the only one.
        for retired in [
            "TT_TP_LAYOUT",
            "TT_TP_GATHER",
            "TT_TP_PARTIALS",
            "TT_TP_DENSE",
            "TT_TP_SUM",
        ] {
            if let Ok(v) = std::env::var(retired) {
                return Err(TtError::Device(format!(
                    "{retired}={v}: retired 2026-11-30 (the Megatron layout is tensor \
                     parallelism's only layout, its partials dense up to 16 rows; \
                     docs/learnings/failed-approaches.md)"
                )));
            }
        }
        row_parallel_halves()?;
        mesh.sync()?;
        Ok(TpEngine {
            mesh,
            bufs: [DramBuffers::default(), DramBuffers::default()],
            route,
            fidelity,
            budget,
            placed: HashMap::new(),
            next: 0,
            reserves,
            parents: vec![Vec::new(), Vec::new()],
            step: reserve_tiles,
            gathers: HashMap::new(),
            mode: Default::default(),
            exchanges: 0,
            capturing: None,
            next_capture: 0,
            traces: HashMap::new(),
            split_outputs: HashMap::new(),
            left_split: Vec::new(),
            joins: HashMap::new(),
            trace_names: HashMap::new(),
            card_names: Default::default(),
            replay_times: None,
            metered: None,
            local_ids: HashMap::new(),
        })
    }

    /// Card `c`'s profile from its session's report: the traces' names and replays under its
    /// session's trace numbers.
    fn card_profile(
        &mut self,
        c: usize,
        device: tt_kernels::profile_mode::ProfileReport,
    ) -> crate::profile::Profile {
        crate::profile::Profile {
            device,
            names: self.card_names[c].clone(),
            replays: self
                .replay_times
                .as_ref()
                .map(|r| r[c].clone())
                .unwrap_or_default(),
            host: crate::profile::session_text(self.mesh.card(c)),
        }
    }

    /// The mesh underneath: its cards' sessions.
    pub fn mesh(&mut self) -> &mut Mesh<T> {
        &mut self.mesh
    }

    /// Exchanges enqueued so far.
    pub fn exchanges(&self) -> u64 {
        self.exchanges
    }

    /// A tensor split over the cards by columns (`place_split`, `place_heads`): each card's parts,
    /// `(first column, columns, [rows, cols] of the part's own tensor)`. `None` for any other.
    /// What a gate reads to see a cache placed by heads hold half the columns a card.
    #[doc(hidden)]
    pub fn probe_parts(&self, id: BufferId) -> Option<[Vec<PartDims>; 2]> {
        let Some(Placed::Parts(p)) = self.placed.get(&id) else {
            return None;
        };
        let mut out: [Vec<PartDims>; 2] = Default::default();
        for c in 0..2 {
            for part in &p.cards[c] {
                let t = self.bufs[c].operand(part.id).ok()?;
                out[c].push((part.col0, part.cols, [t.rows, t.cols]));
            }
        }
        Some(out)
    }

    /// `values` (`[rows, cols]` F32) held split as a tied head's product leaves its logits:
    /// each card its [`deal`] columns, the other card's columns of its tensor a NaN (which every
    /// argmax ranks first), so an op that reads past its card's columns is seen. For gates of
    /// the split forms' readers; the result is gathered when read whole, as any other.
    #[doc(hidden)]
    pub fn probe_split_row(
        &mut self,
        values: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<BufferId, TtError> {
        assert_eq!(values.len(), rows * cols, "a [{rows}, {cols}] row");
        let (id, _) = self.destination(rows, cols, Elem::F32)?;
        let ids = self.rep_ids(id)?;
        let split = [deal(&[cols], 0), deal(&[cols], 1)];
        for c in 0..2 {
            let mut bits = vec![f32::NAN.to_bits(); rows * cols];
            for r in 0..rows {
                for &(c0, w) in &split[c] {
                    for j in c0..c0 + w {
                        bits[r * cols + j] = values[r * cols + j].to_bits();
                    }
                }
            }
            let card = self.mesh.card(c);
            let src = self.bufs[c].upload_bits(card, &bits, rows, cols, Elem::F32)?;
            let copied = self.bufs[c].copy_into(self.mesh.card(c), src, ids[c]);
            self.bufs[c].free(self.mesh.card(c), src);
            copied?;
        }
        self.placed.insert(
            id,
            Placed::Pending(Pending {
                ids,
                cols: split,
                made: "a probe's split row",
            }),
        );
        Ok(id)
    }

    fn name(&mut self, p: Placed) -> BufferId {
        self.next += 1;
        self.placed.insert(self.next, p);
        self.next
    }

    /// `f` on both cards, each with its own ids (refusing a split buffer by `op`'s name).
    fn each<R>(
        &mut self,
        op: &'static str,
        f: impl FnMut(&mut DramBuffers, &mut Session<T>, &Map<'_>) -> Result<R, TtError>,
    ) -> Result<[R; 2], TtError> {
        self.each_with(op, None, false, f)
    }

    /// [`TpEngine::each`], with [`Rows`] operands read as each card's own buffer where `rows` is
    /// given (noted there).
    fn each_with<R>(
        &mut self,
        op: &'static str,
        rows: Option<&std::cell::RefCell<Vec<Rows>>>,
        local: bool,
        mut f: impl FnMut(&mut DramBuffers, &mut Session<T>, &Map<'_>) -> Result<R, TtError>,
    ) -> Result<[R; 2], TtError> {
        // A split result read whole is gathered first, and the op run again: ids are mapped as
        // arguments, before an op does any work.
        loop {
            let missing = std::cell::RefCell::new(Vec::new());
            let Self {
                placed, bufs, mesh, ..
            } = self;
            let m0 = Map {
                placed,
                card: 0,
                op,
                missing: &missing,
                rows,
                local,
            };
            let r0 = f(&mut bufs[0], mesh.card(0), &m0);
            let missing = missing.into_inner();
            if !missing.is_empty() {
                for id in missing {
                    self.gather_for(id, op)?;
                }
                continue;
            }
            let r0 = r0?;
            let none = std::cell::RefCell::new(Vec::new());
            let m1 = Map {
                placed,
                card: 1,
                op,
                missing: &none,
                rows,
                local,
            };
            let r1 = f(&mut bufs[1], mesh.card(1), &m1)?;
            return Ok([r0, r1]);
        }
    }

    /// [`TpEngine::gather_for`] by no op in particular (a capture's start, a weight dealt,
    /// attention's own inputs).
    fn gather(&mut self, id: BufferId) -> Result<(), TtError> {
        self.gather_for(id, "")
    }

    /// A split result made whole on both cards: each card's columns sent into the same columns
    /// of the other's tensor, one exchange, labelled by what made it and the op that read it
    /// whole (`reader`, if named). Nothing for any other buffer.
    fn gather_for(&mut self, id: BufferId, reader: &'static str) -> Result<(), TtError> {
        if let Some(Placed::Halves(h)) = self.placed.get(&id).cloned() {
            // A sum not yet made: made on both cards, the same bits, then replicated.
            let mut ids = [BufferId::MAX; 2];
            for c in 0..2 {
                let t = self.bufs[c].operand(h.ids[c])?;
                let made = self.mesh.card(c).halves_sum_as(&t, h.at, h.n, h.out);
                match made {
                    Ok(sum) => ids[c] = self.bufs[c].insert_any(sum).0,
                    Err(e) => {
                        if c == 1 {
                            self.bufs[0].free(self.mesh.card(0), ids[0]);
                        }
                        return Err(e.into());
                    }
                }
            }
            for c in 0..2 {
                self.bufs[c].free(self.mesh.card(c), h.ids[c]);
            }
            self.placed.insert(id, Placed::Rep(ids));
            return Ok(());
        }
        let Some(Placed::Pending(p)) = self.placed.get(&id).cloned() else {
            return Ok(());
        };
        let whole = [
            self.bufs[0].operand(p.ids[0])?,
            self.bufs[1].operand(p.ids[1])?,
        ];
        // Card `c`'s columns from its tensor into the same columns of the other's.
        let views = |c: usize, of: usize| -> Result<Vec<DramTensor>, TtError> {
            p.cols[of]
                .iter()
                .map(|&(col0, w)| whole[c].cols_view(col0, w).map_err(TtError::from))
                .collect()
        };
        let (sent0, sent1) = (views(0, 0)?, views(1, 1)?);
        let (into0, into1) = (views(0, 1)?, views(1, 0)?);
        let s0: Vec<&DramTensor> = sent0.iter().collect();
        let s1: Vec<&DramTensor> = sent1.iter().collect();
        let i0: Vec<&DramTensor> = into0.iter().collect();
        let i1: Vec<&DramTensor> = into1.iter().collect();
        if PARK_AT.load(std::sync::atomic::Ordering::Relaxed) == self.exchanges + 1 {
            self.mesh.park_receiver(1)?;
            *PARKED.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::time::Instant::now());
        }
        // The exchange op labelled by what made the result, on both cards: the profile mode
        // times it apart from the op that read the result, and the meter names it.
        let label = intern(match reader {
            "" => format!("tp gather: {}", p.made),
            r => format!("tp gather: {}, read by {r}", p.made),
        });
        let was = [0, 1].map(|c| self.mesh.card(c).op_label());
        for c in 0..2 {
            self.mesh.card(c).set_op_label(label);
        }
        // The pick's stays: its ids index the embedding on the next step (a stale one would
        // be refused there by its bound check).
        let exchanged =
            match NO_EXCHANGES.load(std::sync::atomic::Ordering::Relaxed) && p.made != PICK {
                true => self.mesh.null_exchange(),
                false => self.mesh.exchange_many_into([&s0, &s1], [&i0, &i1]),
            };
        for c in 0..2 {
            self.mesh.card(c).set_op_label(was[c]);
        }
        exchanged?;
        self.exchanges += 1;
        self.placed.insert(id, Placed::Rep(p.ids));
        Ok(())
    }

    /// Open a capture on both cards as `begin` says: `false`, opening nothing, where a planned
    /// or cached capture finds no plan on either card.
    fn begin_mesh_trace(&mut self, begin: Begin) -> Result<bool, TtError> {
        if self.capturing.is_some() {
            return Err(TtError::Device(
                "tensor parallelism: a capture is open".into(),
            ));
        }
        // Another trace's split result stays split: each replay of that trace rewrites each
        // card's own columns alone, so a join made now would be stale at this capture's next
        // replay. An op of the capture that reads it whole joins it inside the capture
        // (`gather_for`), and each replay joins it again. Every other split result is joined
        // now: nothing rewrites it.
        let left: Vec<(BufferId, Pending)> = self
            .split_outputs
            .values()
            .flatten()
            .filter(
                |(id, p)| matches!(self.placed.get(id), Some(Placed::Pending(q)) if q.ids == p.ids),
            )
            .cloned()
            .collect();
        let kept: Vec<BufferId> = left.iter().map(|(id, _)| *id).collect();
        self.gather_all_but(&kept)?;
        self.idle()?;
        let begun = match begin {
            Begin::Plain => self.mesh.begin_trace().map(|()| true),
            Begin::Planning => self.mesh.begin_trace_planning().map(|()| true),
            Begin::Planned(key) => self.mesh.begin_trace_planned(key),
            Begin::Cached(key) => self.mesh.begin_trace_cached(key),
        }?;
        if !begun {
            return Ok(false);
        }
        self.left_split = left;
        self.next_capture += 1;
        self.capturing = Some(self.next_capture);
        Ok(true)
    }

    /// Every split result but `kept` gathered (in the order they were made): before a capture
    /// opens, so that no trace reads a result its replays do not complete. `kept` are other
    /// traces' split results, which their replays rewrite: a capture that reads one joins it
    /// itself (`begin_trace`). A capture's own split results stay split past its end, split
    /// again after each replay (`end_trace`).
    fn gather_all_but(&mut self, kept: &[BufferId]) -> Result<(), TtError> {
        let mut pending: Vec<BufferId> = self
            .placed
            .iter()
            .filter(|(_, p)| matches!(p, Placed::Pending(_) | Placed::Halves(_)))
            .map(|(&id, _)| id)
            .filter(|id| !kept.contains(id))
            .collect();
        pending.sort_unstable();
        for id in pending {
            self.gather(id)?;
        }
        Ok(())
    }

    /// [`TpEngine::rep_ids`], a split result gathered first.
    fn whole_ids(&mut self, id: BufferId) -> Result<[BufferId; 2], TtError> {
        self.gather_for(id, "a read back")?;
        self.rep_ids(id)
    }

    /// Both cards' results of one op, one replicated buffer.
    fn rep(&mut self, r: [(BufferId, [usize; 2]); 2]) -> Result<(BufferId, [usize; 2]), TtError> {
        if r[0].1 != r[1].1 {
            return Err(TtError::Device(format!(
                "tensor parallelism: the cards made [{}, {}] and [{}, {}] of one op",
                r[0].1[0], r[0].1[1], r[1].1[0], r[1].1[1]
            )));
        }
        let id = self.name(Placed::Rep([r[0].0, r[1].0]));
        Ok((id, r[0].1))
    }

    /// An op replicated on both cards.
    fn rep_op(
        &mut self,
        op: &'static str,
        f: impl FnMut(
            &mut DramBuffers,
            &mut Session<T>,
            &Map<'_>,
        ) -> Result<(BufferId, [usize; 2]), TtError>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let r = self.each(op, f)?;
        self.rep(r)
    }

    /// An op each of whose output rows reads only the same row of each operand (an element-wise
    /// op on whole rows, a reduction along a row) on both cards. Where an operand holds each
    /// card's rows of attention by head ([`Rows`], a prompt chunk's scores: the composed softmax's
    /// scale and mask, maximum, `SUB_EXP`, sum and `DIV` when `softmax_rows` does not take them),
    /// each card runs it on its own buffer and the result holds the same rows: every such operand
    /// must hold the same rows and be as tall as the result (no row of one broadcast down the
    /// others). Else a replicated op ([`TpEngine::rep_op`]).
    fn row_op(
        &mut self,
        op: &'static str,
        f: impl FnMut(
            &mut DramBuffers,
            &mut Session<T>,
            &Map<'_>,
        ) -> Result<(BufferId, [usize; 2]), TtError>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if NO_ROW_OPS.load(std::sync::atomic::Ordering::Relaxed) {
            return self.rep_op(op, f);
        }
        let seen = std::cell::RefCell::new(Vec::new());
        let r = self.each_with(op, Some(&seen), false, f)?;
        let seen = seen.into_inner();
        let Some(first) = seen.first().cloned() else {
            return self.rep(r);
        };
        let tall = |e: &Self, x: &Rows| -> bool {
            (0..2).all(|c| {
                e.bufs[c]
                    .operand(x.ids[c])
                    .is_ok_and(|t| t.rows == r[c].1[0])
            })
        };
        if r[0].1 != r[1].1 || !seen.iter().all(|x| x.rows == first.rows && tall(self, x)) {
            for c in 0..2 {
                self.bufs[c].free(self.mesh.card(c), r[c].0);
            }
            return Err(TtError::unsupported(format!(
                "tensor parallelism: {op} of attention by head's rows a card whose operands hold \
                 different rows, or broadcast one row down the others"
            )));
        }
        let id = self.name(Placed::Rows(Rows {
            ids: [r[0].0, r[1].0],
            rows: first.rows,
        }));
        Ok((id, r[0].1))
    }

    /// Whether every block of a [`Rows`] buffer among `blocks` covers its rows whole from row 0
    /// (so the op is row-local on it): else such a block is refused by name.
    fn rows_whole(&self, blocks: &[Option<BlockArg>]) -> bool {
        blocks
            .iter()
            .flatten()
            .all(|x| match self.placed.get(&x.id) {
                Some(Placed::Rows(r)) => {
                    x.at[0] == 0
                        && self.bufs[0]
                            .operand(r.ids[0])
                            .is_ok_and(|t| t.rows == x.dims[0])
                }
                _ => true,
            })
    }

    fn rep_ids(&self, id: BufferId) -> Result<[BufferId; 2], TtError> {
        match self.placed.get(&id) {
            Some(Placed::Rep(ids)) => Ok(*ids),
            Some(Placed::Pending(_)) => Err(TtError::Device(format!(
                "tensor parallelism: buffer {id} is split (gather it first)"
            ))),
            Some(Placed::Parts(_)) => Err(TtError::unsupported(
                "tensor parallelism: a tensor split over the cards by columns (a weight by \
                 `place_split`, a KV cache by `place_heads`) cannot be read back whole",
            )),
            Some(Placed::RowParts(p)) => Err(row_parts_refused(p, "a read back")),
            Some(Placed::Experts(x)) => Err(experts_refused(x, "a read back")),
            Some(Placed::Local(l)) => Err(local_refused(l, "a read back")),
            Some(Placed::Halves(_)) => Err(TtError::Device(format!(
                "tensor parallelism: buffer {id} is a sum not yet made (gather it first)"
            ))),
            Some(Placed::Rows(_)) => Err(TtError::unsupported(format!(
                "tensor parallelism: buffer {id} holds each card's rows of attention by head \
                 (never gathered) and cannot be read back whole"
            ))),
            None => Err(TtError::Device(format!("no device buffer {id}"))),
        }
    }

    /// A unary op on a buffer that may be split: each part on its card (a split weight cast to
    /// its stored format), else replicated.
    fn per_part(
        &mut self,
        op: &'static str,
        id: BufferId,
        mut f: impl FnMut(
            &mut DramBuffers,
            &mut Session<T>,
            BufferId,
        ) -> Result<(BufferId, [usize; 2]), TtError>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Some(Placed::Experts(x)) = self.placed.get(&id).cloned() {
            // Each card's experts (a cast to their stored format), the op once on them.
            let mut ids = [BufferId::MAX; 2];
            for c in 0..2 {
                let (pid, dims) = f(&mut self.bufs[c], self.mesh.card(c), x.ids[c])?;
                ids[c] = pid;
                let own = self.bufs[c].operand(x.ids[c]).map(|t| [t.rows, t.cols]);
                if own.as_ref().ok() != Some(&dims) {
                    for (i, &b) in ids.iter().enumerate().take(c + 1) {
                        self.bufs[i].free(self.mesh.card(i), b);
                    }
                    return Err(TtError::Device(format!(
                        "tensor parallelism: {op} of a card's experts made [{}, {}]",
                        dims[0], dims[1]
                    )));
                }
            }
            let dims = [x.rows, x.cols];
            return Ok((self.name(Placed::Experts(Experts { ids, ..x })), dims));
        }
        if self.any_local(&[Some(id)]) {
            return self.local_op(op, |b, s, m| f(b, s, m.id(id)?));
        }
        if let Some(Placed::RowParts(r)) = self.placed.get(&id).cloned() {
            // Each card's rows, the op once on them.
            let mut ids = [0; 2];
            for c in 0..2 {
                let (pid, dims) = f(&mut self.bufs[c], self.mesh.card(c), r.ids[c])?;
                ids[c] = pid;
                if dims != [r.k[c].1, r.cols] {
                    for i in 0..=c {
                        self.bufs[i].free(self.mesh.card(i), ids[i]);
                    }
                    return Err(TtError::Device(format!(
                        "tensor parallelism: {op} of a card's [{}, {}] rows made [{}, {}]",
                        r.k[c].1, r.cols, dims[0], dims[1]
                    )));
                }
            }
            let dims = [r.rows, r.cols];
            return Ok((self.name(Placed::RowParts(RowParts { ids, ..r })), dims));
        }
        let Some(Placed::Parts(p)) = self.placed.get(&id).cloned() else {
            return self.rep_op(op, |b, s, m| f(b, s, m.id(id)?));
        };
        let mut cards: [Vec<Part>; 2] = Default::default();
        for c in 0..2 {
            // A card's parts are one tensor: the op once on it.
            let Some(first) = p.cards[c].first() else {
                continue;
            };
            let width: usize = p.cards[c].iter().map(|part| part.cols).sum();
            let (pid, dims) = f(&mut self.bufs[c], self.mesh.card(c), first.id)?;
            if dims != [p.rows, width] {
                return Err(TtError::Device(format!(
                    "tensor parallelism: {op} of a card's [{}, {width}] parts made [{}, {}]",
                    p.rows, dims[0], dims[1]
                )));
            }
            cards[c] = p.cards[c]
                .iter()
                .map(|part| Part { id: pid, ..*part })
                .collect();
        }
        let dims = [p.rows, p.cols];
        let id = self.name(Placed::Parts(Parts {
            rows: p.rows,
            cols: p.cols,
            cards,
        }));
        Ok((id, dims))
    }

    /// A gather destination `[rows, cols]` of `elem` on both cards (module docs' rules), named.
    fn destination(
        &mut self,
        rows: usize,
        cols: usize,
        elem: Elem,
    ) -> Result<(BufferId, [DramTensor; 2]), TtError> {
        let Some(r) = self.reserves.iter().position(|r| r.elem == elem) else {
            return Err(TtError::unsupported(format!(
                "tensor parallelism: a {elem:?} product split over the cards (F32 and BF16 only)"
            )));
        };
        let n = cols.div_ceil(32);
        let capture = self.capturing;
        let now = self.exchanges;
        let t0 = match self.reserves[r].take(n, now, capture) {
            Some(t0) => t0,
            None => {
                // Grown: both cards idle first, so no reader of the new slots is outstanding on
                // either, and from the allocator's free space, never a capture's pool.
                self.mesh.sync()?;
                let tiles = n.max(self.step);
                let mut chunk = Vec::new();
                for c in 0..2 {
                    let t = self
                        .mesh
                        .card(c)
                        .empty_outside_pool(1, tiles * 32, elem)
                        .map_err(|e| {
                            TtError::Device(format!(
                                "tensor parallelism: the gather reserve could not grow by {tiles} \
                                 {elem:?} tiles ({} now, a destination free again two exchanges \
                                 after it is freed): {e}",
                                self.reserves[r].tiles()
                            ))
                        })?;
                    chunk.push(t);
                }
                self.reserves[r].grow(tiles);
                self.parents[r].push(chunk.try_into().map_err(|_| unreachable!()).unwrap());
                self.reserves[r]
                    .take(n, now, capture)
                    .expect("a chunk of at least the run")
            }
        };
        let (chunk, at) = self.reserves[r].chunk_of(t0);
        let mut views = Vec::new();
        let mut ids = [0; 2];
        for c in 0..2 {
            let v = self.parents[r][chunk][c]
                .run_view(at * 32, rows, cols)
                .map_err(TtError::from)?;
            ids[c] = self.bufs[c].insert_any(v.clone()).0;
            views.push(v);
        }
        let id = self.name(Placed::Rep(ids));
        self.gathers.insert(
            id,
            Gather {
                reserve: r,
                t0,
                n,
                trace: capture,
            },
        );
        Ok((id, views.try_into().map_err(|_| unreachable!()).unwrap()))
    }

    /// Both cards idle: every reserve run freed so far may be a destination again (outside a
    /// capture, whose replays will not sync where its own run did).
    fn idle(&mut self) -> Result<(), TtError> {
        self.mesh.sync()?;
        if self.capturing.is_none() {
            for r in &mut self.reserves {
                for run in &mut r.free {
                    run.ready = 0;
                }
                r.merge();
            }
        }
        Ok(())
    }

    /// [`Engine::place_experts`]: the matrix dealt as two halves of `held + 1`
    /// blocks, each card its own (its experts, then its zero block), by [`TpEngine::place_parts`]
    /// (`gate`/`up`, dimension 1) or [`TpEngine::place_rows`] (`down`, dimension 0).
    fn place_by_expert(&mut self, id: BufferId, dim: usize, experts: usize) -> Result<(), TtError> {
        let _span = crate::startup::span(crate::startup::Stage::Deal);
        // Dealt already, alike (a model's experts dealt as they are stored, then by the model).
        if let Some(Placed::Experts(x)) = self.placed.get(&id) {
            if x.dim == dim && x.held * 2 == experts {
                return Ok(());
            }
        }
        self.gather(id)?;
        let [rows, cols] = match self.placed.get(&id) {
            Some(Placed::Rep(ids)) => {
                let t = self.bufs[0].operand(ids[0])?;
                if t.placement.layout() == Layout::ByColumn {
                    return Err(TtError::unsupported(
                        "tensor parallelism: an expert matrix already stored for the products \
                         (laid by column) cannot be dealt by expert: deal it before its stored \
                         format, each card's half then stored on its own",
                    ));
                }
                [t.rows, t.cols]
            }
            Some(_) => {
                return Err(TtError::Device(format!(
                    "tensor parallelism: buffer {id} is split already"
                )))
            }
            None => return Err(TtError::Device(format!("no device buffer {id}"))),
        };
        let extent = expert_extent([rows, cols], dim, experts)?;
        let half = extent / 2;
        match dim {
            0 => self.place_rows(id, &[(extent, half)], false)?,
            _ => self.place_parts(id, &[(extent, half)], false)?,
        }
        let ids = match self.placed.get(&id) {
            Some(Placed::RowParts(r)) => r.ids,
            Some(Placed::Parts(p)) => [p.cards[0][0].id, p.cards[1][0].id],
            _ => unreachable!("placed by halves above"),
        };
        self.placed.insert(
            id,
            Placed::Experts(Experts {
                dim,
                rows,
                cols,
                held: experts / 2,
                ids,
            }),
        );
        Ok(())
    }

    /// Each card's local expert ids for a routed product over experts dealt by expert:
    /// card 0 `fill(id, id >= held, held)`, card 1 `fill(id - held, id < held, held)` (an id
    /// the card does not hold names its zero block, `held`), on the card, made once for an ids
    /// buffer (its `gate`, `up` and `down` share them) and freed with it.
    fn local_ids(&mut self, ids: BufferId, held: usize) -> Result<[BufferId; 2], TtError> {
        if let Some(l) = self.local_ids.get(&(ids, held)) {
            return Ok(*l);
        }
        use tt_kernels::sfpu::ops::kind_sfpu;
        let src = self.rep_ids_mapped(ids, "a routed product's ids")?;
        let int = |v: usize| f32::from_bits(v as i32 as u32);
        let off = usize::from(EXPERT_IDS_OFF.load(std::sync::atomic::Ordering::Relaxed));
        let mut out = [BufferId::MAX; 2];
        for c in 0..2 {
            let made = (|| -> Result<BufferId, TtError> {
                let s = self.mesh.card(c);
                let bf = &mut self.bufs[c];
                let test = match c {
                    0 => kind_sfpu::INT_GE_S,
                    _ => kind_sfpu::INT_LT_S,
                };
                let (oob, _) = bf.eltwise(s, test, int(held), src[c], None)?;
                let shifted = match c {
                    0 => Ok(src[c]),
                    _ => bf
                        .eltwise(s, kind_sfpu::INT_SUB_S, int(held - off), src[c], None)
                        .map(|r| r.0),
                };
                let local = shifted.as_ref().map_err(Clone::clone).and_then(|&x| {
                    bf.eltwise(s, kind_sfpu::INT_MASK_FILL, int(held), x, Some(oob))
                });
                if let Ok(x) = shifted {
                    if x != src[c] {
                        bf.free(s, x);
                    }
                }
                bf.free(s, oob);
                Ok(local?.0)
            })();
            match made {
                Ok(l) => out[c] = l,
                Err(e) => {
                    if c == 1 {
                        self.bufs[0].free(self.mesh.card(0), out[0]);
                    }
                    return Err(e);
                }
            }
        }
        self.local_ids.insert((ids, held), out);
        Ok(out)
    }

    /// A routed product whose `B` is dealt by expert: each card's product over its
    /// own experts (its local ids, [`TpEngine::local_ids`]). `gate`/`up` (`Columns`) give each
    /// card's own values ([`Local`]); `down` (`Rows`) gives each card's `K` half over its experts,
    /// held as the halves of their sum (card 0's first), as a row-parallel product's. Several rows
    /// at once (`A` of `t` rows, ids rows `row..row + t`): each card's product of the `t` rows is one
    /// op, and `down`'s `[t, N]` halves cross as one exchange (at most 16 rows,
    /// [`TpEngine::partials_as_halves`]), not one a row.
    #[allow(clippy::too_many_arguments)]
    fn routed_by_expert(
        &mut self,
        a: BufferId,
        x: Experts,
        ids: BufferId,
        row_k: [usize; 2],
        block: usize,
        mode: tt_kernels::tensor::Routed,
        fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        use tt_kernels::tensor::Routed;
        let dim = match mode {
            Routed::Columns => 1,
            Routed::Rows => 0,
        };
        let extent = if x.dim == 1 { x.cols } else { x.rows };
        if x.dim != dim || extent != 2 * (x.held + 1) * block * 32 {
            return Err(TtError::unsupported(format!(
                "tensor parallelism: a routed product ({mode:?}, blocks of {block} tiles) over \
                 experts dealt by expert along dimension {} ({} a card and a zero block, {extent} \
                 in all)",
                x.dim, x.held
            )));
        }
        let local = self.local_ids(ids, x.held)?;
        let a_ids = match self.placed.get(&a) {
            Some(Placed::Local(l)) => l.ids,
            _ => self.rep_ids_mapped(a, "a routed product's A")?,
        };
        let mut r = [(BufferId::MAX, [0usize; 2]); 2];
        for c in 0..2 {
            let s = self.mesh.card(c);
            match self.bufs[c].matmul_routed(
                s, a_ids[c], x.ids[c], local[c], row_k, block, mode, fidelity,
            ) {
                Ok(p) => r[c] = p,
                Err(e) => {
                    if c == 1 {
                        self.bufs[0].free(self.mesh.card(0), r[0].0);
                    }
                    return Err(e);
                }
            }
        }
        if r[0].1 != r[1].1 {
            for (c, (i, _)) in r.into_iter().enumerate() {
                self.bufs[c].free(self.mesh.card(c), i);
            }
            return Err(TtError::Device(format!(
                "tensor parallelism: the cards' routed products made {:?} and {:?}",
                r[0].1, r[1].1
            )));
        }
        let dims = r[0].1;
        match mode {
            Routed::Columns => {
                let made = intern(format!(
                    "routed product of {} experts, [{}, {}]",
                    row_k[1], dims[0], dims[1]
                ));
                let id = self.name(Placed::Local(Local {
                    ids: [r[0].0, r[1].0],
                    made,
                }));
                Ok((id, dims))
            }
            Routed::Rows => {
                let made = intern(format!(
                    "routed product {}x{}x{}'s dense partials by expert",
                    dims[0],
                    row_k[1] * block * 32,
                    dims[1]
                ));
                self.partials_as_halves([r[0].0, r[1].0], dims, made)
            }
        }
    }

    /// [`TpEngine::routed_by_expert`] of several matrices dealt alike (a layer's `gate` and
    /// `up`) as one joined op on each card (`Session::matmul_routed_many`): the card-local ids
    /// once, each product's result each card's own, as each alone would make it.
    #[allow(clippy::too_many_arguments)]
    fn routed_by_expert_many(
        &mut self,
        a: BufferId,
        xs: &[Experts],
        ids: BufferId,
        row_k: [usize; 2],
        block: usize,
        mode: tt_kernels::tensor::Routed,
        fidelity: Fidelity,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        use tt_kernels::tensor::Routed;
        let dim = match mode {
            Routed::Columns => 1,
            Routed::Rows => 0,
        };
        let held = xs.first().map_or(0, |x| x.held);
        for x in xs {
            let extent = if x.dim == 1 { x.cols } else { x.rows };
            if x.dim != dim || x.held != held || extent != 2 * (x.held + 1) * block * 32 {
                return Err(TtError::unsupported(format!(
                    "tensor parallelism: routed products ({mode:?}, blocks of {block} tiles) as one \
                     op over experts dealt by expert along dimension {} ({} a card and a zero \
                     block, {extent} in all)",
                    x.dim, x.held
                )));
            }
        }
        let local = self.local_ids(ids, held)?;
        let a_ids = match self.placed.get(&a) {
            Some(Placed::Local(l)) => l.ids,
            _ => self.rep_ids_mapped(a, "a routed product's A")?,
        };
        let mut r: [Vec<(BufferId, [usize; 2])>; 2] = [Vec::new(), Vec::new()];
        for c in 0..2 {
            let s = self.mesh.card(c);
            let bs: Vec<BufferId> = xs.iter().map(|x| x.ids[c]).collect();
            match self.bufs[c]
                .matmul_routed_many(s, a_ids[c], &bs, local[c], row_k, block, mode, fidelity)
            {
                Ok(p) => r[c] = p,
                Err(e) => {
                    if c == 1 {
                        for &(i, _) in &r[0] {
                            self.bufs[0].free(self.mesh.card(0), i);
                        }
                    }
                    return Err(e);
                }
            }
        }
        let shapes = |v: &[(BufferId, [usize; 2])]| v.iter().map(|p| p.1).collect::<Vec<_>>();
        if shapes(&r[0]) != shapes(&r[1]) || r[0].len() != xs.len() {
            for (c, made) in r.iter().enumerate() {
                for &(i, _) in made {
                    self.bufs[c].free(self.mesh.card(c), i);
                }
            }
            return Err(TtError::Device(format!(
                "tensor parallelism: the cards' joined routed products made {:?} and {:?}",
                shapes(&r[0]),
                shapes(&r[1])
            )));
        }
        let [r0, r1] = r;
        let mut out = Vec::with_capacity(xs.len());
        for ((i0, dims), (i1, _)) in r0.into_iter().zip(r1) {
            let made = match mode {
                Routed::Columns => {
                    let made = intern(format!(
                        "routed product of {} experts, [{}, {}]",
                        row_k[1], dims[0], dims[1]
                    ));
                    let id = self.name(Placed::Local(Local {
                        ids: [i0, i1],
                        made,
                    }));
                    Ok((id, dims))
                }
                Routed::Rows => {
                    let made = intern(format!(
                        "routed product {}x{}x{}'s dense partials by expert",
                        dims[0],
                        row_k[1] * block * 32,
                        dims[1]
                    ));
                    self.partials_as_halves([i0, i1], dims, made)
                }
            };
            match made {
                Ok(m) => out.push(m),
                Err(e) => {
                    for (i, _) in out {
                        self.free(i);
                    }
                    return Err(e);
                }
            }
        }
        Ok(out)
    }

    /// Each card's `[m, n]` F32 partial (`p`, freed here) held as the halves of their sum, card
    /// 0's first ([`Placed::Halves`]), as [`TpEngine::row_product`]'s dense form holds a
    /// row-parallel product's: each card's own in its block of a row-form tensor, sent dense,
    /// the other card's received and put back in its rows. At most 16 rows (a decode row's).
    fn partials_as_halves(
        &mut self,
        p: [BufferId; 2],
        [m, n]: [usize; 2],
        made: &'static str,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let free_p = |e: &mut Self| {
            for (c, i) in p.into_iter().enumerate() {
                e.bufs[c].free(e.mesh.card(c), i);
            }
        };
        let np = n.div_ceil(32) * 32;
        let Some(t) = tt_kernels::tensor::dense_slots(m, n) else {
            free_p(self);
            return Err(TtError::unsupported(format!(
                "tensor parallelism: {made} of {m} rows (at most 16: a decode row's)"
            )));
        };
        let at = match HALVES_SWAPPED.load(std::sync::atomic::Ordering::Relaxed) {
            true => [np, 0],
            false => [0, np],
        };
        let mut parts = Vec::new();
        for c in 0..2 {
            match self.mesh.card(c).empty(m, 2 * np, Elem::F32) {
                Ok(x) => parts.push(x),
                Err(e) => {
                    for x in parts {
                        let _ = self.mesh.card(0).free(x);
                    }
                    free_p(self);
                    return Err(e.into());
                }
            }
        }
        let dest = self.destination(1, 2 * 32 * t, Elem::F32);
        let result = (|| -> Result<(), TtError> {
            let (id, whole) = dest.as_ref().map_err(Clone::clone)?;
            let block = |w: &DramTensor, c: usize| w.cols_view(c * 32 * t, 32 * t);
            for c in 0..2 {
                let own = parts[c].run_view(c * np, m, n).map_err(TtError::from)?;
                let sent = block(&whole[c], c).map_err(TtError::from)?;
                let src = self.bufs[c].operand(p[c])?;
                let s = self.mesh.card(c);
                s.copy_into(&src, &own).map_err(TtError::from)?;
                s.rows_to_dense(&own, &sent).map_err(TtError::from)?;
            }
            let ids = self.rep_ids(*id)?;
            self.placed.insert(
                *id,
                Placed::Pending(Pending {
                    ids,
                    cols: [vec![(0, 32 * t)], vec![(32 * t, 32 * t)]],
                    made,
                }),
            );
            self.gather_for(*id, "the halves' sum")?;
            for c in 0..2 {
                let o = 1 - c;
                let got = block(&whole[c], o).map_err(TtError::from)?;
                let into = parts[c].run_view(o * np, m, n).map_err(TtError::from)?;
                self.mesh
                    .card(c)
                    .rows_from_dense(&got, &into)
                    .map_err(TtError::from)?;
            }
            Ok(())
        })();
        // Its readers are issued; free again two exchanges on (module docs).
        if let Ok((id, _)) = dest {
            self.free(id);
        }
        free_p(self);
        if let Err(e) = result {
            for (c, x) in parts.into_iter().enumerate() {
                let _ = self.mesh.card(c).free(x);
            }
            return Err(e);
        }
        let mut held = [BufferId::MAX; 2];
        for (c, x) in parts.into_iter().enumerate() {
            held[c] = self.bufs[c].insert(x).0;
        }
        let id = self.name(Placed::Halves(HalvesSum {
            ids: held,
            m,
            n,
            at,
            out: Elem::F32,
        }));
        if n % 32 != 0 {
            if let Err(e) = self.gather_for(id, "") {
                self.free(id);
                return Err(e);
            }
        }
        Ok((id, [m, n]))
    }

    /// Whether any of `ids` holds each card's own values ([`Local`]).
    fn any_local(&self, ids: &[Option<BufferId>]) -> bool {
        ids.iter()
            .flatten()
            .any(|id| matches!(self.placed.get(id), Some(Placed::Local(_))))
    }

    /// An op on each card's own values ([`Local`]; replicated operands read as they are, split
    /// ones gathered first): run on each card, its result each card's own again.
    fn local_op(
        &mut self,
        op: &'static str,
        f: impl FnMut(
            &mut DramBuffers,
            &mut Session<T>,
            &Map<'_>,
        ) -> Result<(BufferId, [usize; 2]), TtError>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let r = self.each_with(op, None, true, f)?;
        if r[0].1 != r[1].1 {
            for (c, (i, _)) in r.into_iter().enumerate() {
                self.bufs[c].free(self.mesh.card(c), i);
            }
            return Err(TtError::Device(format!(
                "tensor parallelism: the cards made [{}, {}] and [{}, {}] of one op",
                r[0].1[0], r[0].1[1], r[1].1[0], r[1].1[1]
            )));
        }
        let id = self.name(Placed::Local(Local {
            ids: [r[0].0, r[1].0],
            made: intern(format!("{op} of each card's experts")),
        }));
        Ok((id, r[0].1))
    }

    /// An element-wise op on blocks of split results held alike (each card's columns at the same
    /// places in each block, the blocks of one shape): run on each card's columns into a new split
    /// result, no exchange (`silu(gate) * up` on a split `gate|up`). `None` where the operands
    /// are not split alike: the op then runs whole (each gathers first). Up to three operands: an
    /// element-wise chain (`tt_kernels::sfpu::chain`, burn-fusion's graphs) is one op of them; a
    /// chain with a row sum ([`reduces`]) is not column-local in its rows' shape and runs whole.
    fn split_eltwise(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BlockArg,
        b: Option<BlockArg>,
        c: Option<BlockArg>,
        bf16: bool,
    ) -> Result<Option<(BufferId, [usize; 2])>, TtError> {
        if reduces(op.kind) || (b.is_none() && c.is_some()) {
            return Ok(None);
        }
        let pending = |id: BufferId| match self.placed.get(&id) {
            Some(Placed::Pending(p)) => Some(p.clone()),
            _ => None,
        };
        let Some(pa) = pending(a.id) else {
            return Ok(None);
        };
        let mut others: Vec<(BlockArg, Pending)> = Vec::new();
        for x in [b, c].into_iter().flatten() {
            match pending(x.id) {
                Some(p) if x.dims == a.dims && x.at[0] == a.at[0] => others.push((x, p)),
                _ => return Ok(None),
            }
        }
        // Each card's columns inside a block, relative to its first column; `None` unless every
        // one lies wholly inside it.
        let inside = |p: &Pending, x: BlockArg, c: usize| -> Option<Vec<(usize, usize)>> {
            let (lo, hi) = (x.at[1], x.at[1] + x.dims[1]);
            let mut out = Vec::new();
            for &(c0, w) in &p.cols[c] {
                if c0 + w <= lo || c0 >= hi {
                    continue;
                }
                if c0 < lo || c0 + w > hi {
                    return None;
                }
                out.push((c0 - lo, w));
            }
            Some(out)
        };
        let mut cols: [Vec<(usize, usize)>; 2] = Default::default();
        for c in 0..2 {
            let Some(ca) = inside(&pa, a, c) else {
                return Ok(None);
            };
            if others
                .iter()
                .any(|(x, p)| inside(p, *x, c).as_ref() != Some(&ca))
            {
                return Ok(None);
            }
            cols[c] = ca;
        }
        let covered: usize = cols.iter().flatten().map(|&(_, w)| w).sum();
        if covered != a.dims[1] {
            return Ok(None);
        }
        let elem_of = |id: BufferId| self.bufs[0].operand(id).map(|t| t.elem);
        let mut f32_in = elem_of(pa.ids[0])? == Elem::F32;
        for (_, p) in &others {
            f32_in &= elem_of(p.ids[0])? == Elem::F32;
        }
        let out = match (bf16, f32_in) {
            (true, _) => Elem::BF16,
            (false, true) => Elem::F32,
            (false, false) => return Ok(None),
        };
        let [rows, width] = a.dims;
        let (id, whole) = self.destination(rows, width, out)?;
        let result = (|| -> Result<(), TtError> {
            use tt_kernels::tensor::BlockOperand;
            for c in 0..2 {
                let ta = self.bufs[c].operand(pa.ids[c])?;
                let ts = others
                    .iter()
                    .map(|(_, p)| self.bufs[c].operand(p.ids[c]))
                    .collect::<Result<Vec<_>, _>>()?;
                for &(o, w) in &cols[c] {
                    let view = whole[c].cols_view(o, w).map_err(TtError::from)?;
                    fn block(
                        t: &DramTensor,
                        x: BlockArg,
                        o: usize,
                        dims: [usize; 2],
                    ) -> BlockOperand<'_> {
                        BlockOperand {
                            tensor: t,
                            at: [x.at[0], x.at[1] + o],
                            dims,
                        }
                    }
                    let block = |t, x| block(t, x, o, [rows, w]);
                    let operand = |k: usize| ts.get(k).map(|t| block(t, others[k].0));
                    self.mesh
                        .card(c)
                        .eltwise_blocks_into(op, block(&ta, a), operand(0), operand(1), &view)
                        .map_err(TtError::from)?;
                }
            }
            let ids = self.rep_ids(id)?;
            self.placed.insert(
                id,
                Placed::Pending(Pending {
                    ids,
                    cols,
                    made: intern(format!("element-wise of {}", pa.made)),
                }),
            );
            Ok(())
        })();
        if let Err(e) = result {
            self.free(id);
            return Err(e);
        }
        Ok(Some((id, [rows, width])))
    }

    /// [`TpEngine::split_eltwise`] of whole buffers: each operand split (`Pending`), read whole
    /// as a block. `None` where one is not, or they are not split alike.
    fn split_whole(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
        bf16: bool,
    ) -> Result<Option<(BufferId, [usize; 2])>, TtError> {
        let whole = |id: BufferId| -> Result<Option<BlockArg>, TtError> {
            match self.placed.get(&id) {
                Some(Placed::Pending(p)) => {
                    let t = self.bufs[0].operand(p.ids[0])?;
                    Ok(Some(BlockArg {
                        id,
                        at: [0, 0],
                        dims: [t.rows, t.cols],
                    }))
                }
                _ => Ok(None),
            }
        };
        let Some(ba) = whole(a)? else {
            return Ok(None);
        };
        let mut rest = [None; 2];
        for (k, x) in [b, c].into_iter().enumerate() {
            if let Some(x) = x {
                match whole(x)? {
                    Some(bx) => rest[k] = Some(bx),
                    None => return Ok(None),
                }
            }
        }
        self.split_eltwise(op, ba, rest[0], rest[1], bf16)
    }

    /// Refuses an element-wise chain with a row sum ([`reduces`]) over a [`Rows`] operand by
    /// name: each card holds different rows of attention by head, so a sum down them is not
    /// row-local ([`TpEngine::row_op`]).
    fn rows_sum_refused(&self, kind: u32, ids: &[Option<BufferId>]) -> Result<(), TtError> {
        let rows = |id: &BufferId| matches!(self.placed.get(id), Some(Placed::Rows(_)));
        if reduces(kind) && ids.iter().flatten().any(rows) {
            return Err(TtError::unsupported(
                "tensor parallelism: an element-wise chain with a row sum over attention by \
                 head's rows (each card holds different rows: the sum is not row-local)",
            ));
        }
        Ok(())
    }

    /// The one part a card of a tensor placed by columns in one segment (a KV cache placed by
    /// heads, `place_heads`): `None` for anything else.
    fn one_part(&self, id: BufferId) -> Option<[Part; 2]> {
        match self.placed.get(&id) {
            Some(Placed::Parts(p)) if p.cards.iter().all(|c| c.len() == 1) => {
                Some([p.cards[0][0], p.cards[1][0]])
            }
            _ => None,
        }
    }

    /// Each card's columns of a split result inside block `x` of it, relative to the block's
    /// first column, each starting on a whole `unit` of the block and a whole number of them (or
    /// ending at the block's edge), the two cards' together the whole block. `None` otherwise.
    fn block_cols(&self, x: BlockArg, unit: usize) -> Option<(Pending, CardCols)> {
        let Some(Placed::Pending(p)) = self.placed.get(&x.id) else {
            return None;
        };
        let (lo, hi) = (x.at[1], x.at[1] + x.dims[1]);
        if x.at[1] % 32 != 0 {
            return None;
        }
        let mut cols: [Vec<(usize, usize)>; 2] = Default::default();
        for c in 0..2 {
            for &(c0, w) in &p.cols[c] {
                if c0 + w <= lo || c0 >= hi {
                    continue;
                }
                if c0 < lo || c0 + w > hi {
                    return None;
                }
                let o = c0 - lo;
                if o % unit != 0 || !(w % unit == 0 || o + w == x.dims[1]) {
                    return None;
                }
                cols[c].push((o, w));
            }
        }
        let covered: usize = cols.iter().flatten().map(|&(_, w)| w).sum();
        (covered == x.dims[1]).then(|| (p.clone(), cols))
    }

    /// A split result made from block `x` of a split result, each card's columns into its
    /// columns of a new destination of `out` (`f` writes one card's columns `(o, w)` of the block
    /// into the view it is given), with no exchange: the result is held split. `None` where `x` is
    /// not split by whole `unit`s ([`TpEngine::block_cols`]): the op then runs whole.
    fn split_block(
        &mut self,
        x: BlockArg,
        unit: usize,
        out: Elem,
        mut f: impl FnMut(
            &mut Session<T>,
            &DramBuffers,
            usize,
            &DramTensor,
            (usize, usize),
            &DramTensor,
        ) -> Result<(), TtError>,
    ) -> Result<Option<(BufferId, [usize; 2])>, TtError> {
        let Some((px, cols)) = self.block_cols(x, unit) else {
            return Ok(None);
        };
        let [rows, width] = x.dims;
        let (id, whole) = self.destination(rows, width, out)?;
        let result = (|| -> Result<(), TtError> {
            for c in 0..2 {
                let tx = self.bufs[c].operand(px.ids[c])?;
                for &(o, w) in &cols[c] {
                    let view = whole[c].cols_view(o, w).map_err(TtError::from)?;
                    f(self.mesh.card(c), &self.bufs[c], c, &tx, (o, w), &view)?;
                }
            }
            let ids = self.rep_ids(id)?;
            self.placed.insert(
                id,
                Placed::Pending(Pending {
                    ids,
                    cols,
                    made: intern(format!("a block op of {}", px.made)),
                }),
            );
            Ok(())
        })();
        if let Err(e) = result {
            self.free(id);
            return Err(e);
        }
        Ok(Some((id, [rows, width])))
    }

    /// RoPE on a block of a split result whose cards' columns are whole heads: each card's heads
    /// into its columns of a new split result (`Session::rope_into`), no exchange.
    fn split_rope(
        &mut self,
        x: BlockArg,
        cos: BlockArg,
        sin: BlockArg,
        head: usize,
        bf16: bool,
    ) -> Result<Option<(BufferId, [usize; 2])>, TtError> {
        let tables = match (self.placed.get(&cos.id), self.placed.get(&sin.id)) {
            (Some(Placed::Rep(a)), Some(Placed::Rep(b))) => [*a, *b],
            _ => return Ok(None),
        };
        let out = if bf16 { Elem::BF16 } else { Elem::F32 };
        let rows = x.dims[0];
        self.split_block(x, head, out, |s, bufs, c, tx, (o, w), view| {
            let (tc, ts) = (bufs.operand(tables[0][c])?, bufs.operand(tables[1][c])?);
            let blk = |t, b: BlockArg| BlockOperand {
                tensor: t,
                at: [b.at[0], b.at[1] + o],
                dims: [rows, w],
            };
            s.rope_into(blk(tx, x), blk(&tc, cos), blk(&ts, sin), head, view)
                .map_err(TtError::from)
        })
    }

    /// A block of a split result cast (a value head's columns to a BF16 cache's type): each
    /// card's columns into its columns of a new split result (`Session::cast_block_into`).
    fn split_cast(
        &mut self,
        a: BlockArg,
        bf16: bool,
    ) -> Result<Option<(BufferId, [usize; 2])>, TtError> {
        let out = if bf16 { Elem::BF16 } else { Elem::F32 };
        let rows = a.dims[0];
        self.split_block(a, 32, out, |s, _, _, ta, (o, w), view| {
            let block = BlockOperand {
                tensor: ta,
                at: [a.at[0], a.at[1] + o],
                dims: [rows, w],
            };
            s.cast_block_into(block, view).map_err(TtError::from)
        })
    }

    /// Card `c`'s block of the values a write of a state placed by heads reads: its part's
    /// columns of `values`. A split `values` whose cards do not hold their parts' columns is
    /// gathered first; a weight's parts or a chunk's rows are refused by name.
    fn write_values(
        &mut self,
        values: BlockArg,
        parts: &[Part; 2],
        cols: usize,
    ) -> Result<[(DramTensor, BlockArg); 2], TtError> {
        if values.dims[1] != cols {
            return Err(TtError::Device(format!(
                "tensor parallelism: [{}, {}] values for a state of {cols} columns",
                values.dims[0], values.dims[1]
            )));
        }
        if let Some(Placed::Pending(p)) = self.placed.get(&values.id) {
            let held = (0..2).all(|c| {
                let lo = values.at[1];
                let rel: Vec<(usize, usize)> = p.cols[c]
                    .iter()
                    .filter(|&&(c0, w)| c0 + w > lo)
                    .map(|&(c0, w)| {
                        let s = c0.max(lo);
                        (s - lo, c0 + w - s)
                    })
                    .collect();
                covers(&rel, parts[c].col0, parts[c].cols)
            });
            if !held {
                self.gather(values.id)?;
            }
        }
        let ids = match self.placed.get(&values.id) {
            Some(Placed::Rep(ids)) | Some(Placed::Pending(Pending { ids, .. })) => *ids,
            _ => self.rep_ids_mapped(values.id, "a write of a state placed by heads")?,
        };
        let mut out = Vec::new();
        for c in 0..2 {
            let t = self.bufs[c].operand(ids[c])?;
            out.push((
                t,
                BlockArg {
                    id: ids[c],
                    at: [values.at[0], values.at[1] + parts[c].col0],
                    dims: [values.dims[0], parts[c].cols],
                },
            ));
        }
        Ok(out.try_into().map_err(|_| unreachable!()).unwrap())
    }

    /// A row write of a state placed by heads (a KV cache's), each card its part's columns of
    /// `values`: in place (`into`), or into a copy of each part, a new state placed alike.
    fn write_heads(
        &mut self,
        table: BufferId,
        parts: [Part; 2],
        indices: BufferId,
        values: BlockArg,
        column: bool,
        into: bool,
    ) -> Result<Option<(BufferId, [usize; 2])>, TtError> {
        let Some(Placed::Parts(p)) = self.placed.get(&table).cloned() else {
            unreachable!("a state placed by heads")
        };
        let idx = self.rep_ids_mapped(indices, "a write of a state placed by heads")?;
        let blocks = self.write_values(values, &parts, p.cols)?;
        let mut made: [Vec<Part>; 2] = Default::default();
        let result = (|| -> Result<(), TtError> {
            for c in 0..2 {
                let (tv, b) = &blocks[c];
                let ti = self.bufs[c].get(idx[c])?.clone();
                let part = self.bufs[c].operand(parts[c].id)?;
                let block = BlockOperand {
                    tensor: tv,
                    at: b.at,
                    dims: b.dims,
                };
                let s = self.mesh.card(c);
                if into {
                    s.scatter_rows_into_block(&part, &ti, block, column)
                        .map_err(TtError::from)?;
                } else {
                    let copy = s.copy(&part).map_err(TtError::from)?;
                    if let Err(e) = s.scatter_rows_into_block(&copy, &ti, block, column) {
                        let _ = s.free(copy);
                        return Err(e.into());
                    }
                    let (id, _) = self.bufs[c].insert_any(copy);
                    made[c].push(Part { id, ..parts[c] });
                }
            }
            Ok(())
        })();
        if let Err(e) = result {
            for c in 0..2 {
                for part in &made[c] {
                    self.bufs[c].free(self.mesh.card(c), part.id);
                }
            }
            return Err(e);
        }
        if into {
            return Ok(None);
        }
        let dims = [p.rows, p.cols];
        let id = self.name(Placed::Parts(Parts {
            rows: p.rows,
            cols: p.cols,
            cards: made,
        }));
        Ok(Some((id, dims)))
    }

    /// `id` replicated on both cards (a split result gathered first), else refused by `op`'s name.
    fn rep_ids_mapped(&mut self, id: BufferId, op: &'static str) -> Result<[BufferId; 2], TtError> {
        self.gather_for(id, op)?;
        let m = std::cell::RefCell::new(Vec::new());
        let map = |c| Map {
            placed: &self.placed,
            card: c,
            op,
            missing: &m,
            rows: None,
            local: false,
        };
        Ok([map(0).id(id)?, map(1).id(id)?])
    }

    /// Decode attention over keys and values placed by heads: each card runs the items
    /// whose keys and values lie in its parts (their columns rebased to the parts), its query rows
    /// from its own columns of a split query (else the query gathered first) or a replicated one,
    /// into its columns of one destination of `place.out` (at most 32 rows): the context held
    /// split, gathered when read whole (the `o` product's `A`). An item whose keys and values are
    /// on different cards, or whose block straddles them, two cards' output columns meeting, a
    /// result of more than 32 rows and sinks are refused by name.
    #[allow(clippy::too_many_arguments)]
    fn attention_heads(
        &mut self,
        [q, _, _, mask]: [BufferId; 4],
        kp: [Part; 2],
        vp: [Part; 2],
        items: &[tt_kernels::attention::Item],
        place: tt_kernels::attention::Placement,
        dims: [usize; 4],
        scale: f32,
        sinks: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        use tt_kernels::attention::Item;
        let refuse = |why: String| {
            Err(TtError::unsupported(format!(
                "tensor parallelism: attention over keys and values placed by heads: {why}"
            )))
        };
        if sinks {
            return refuse("with a bias and sinks (not built)".into());
        }
        let [m, d, _, dv] = dims;
        let [out_rows, out_cols] = place.out;
        if out_rows > 32 {
            return refuse(format!(
                "a result of {out_rows} rows (at most 32: a column split is one tile row)"
            ));
        }
        let inside = |p: &Part, c0: usize, w: usize| c0 >= p.col0 && c0 + w <= p.col0 + p.cols;
        let mut mine: [Vec<Item>; 2] = Default::default();
        let mut outs: [Vec<(usize, usize)>; 2] = Default::default();
        let row =
            |at: [usize; 2], step: [usize; 2], r: usize| [at[0] + r * step[0], at[1] + r * step[1]];
        for it in items {
            let Some(c) = (0..2).find(|&c| inside(&kp[c], it.k[1], d)) else {
                return refuse(format!(
                    "a head's keys at column {} straddle the cards",
                    it.k[1]
                ));
            };
            if !inside(&vp[c], it.v[1], dv) {
                return refuse(format!(
                    "a head's keys (column {}) and values (column {}) on different cards",
                    it.k[1], it.v[1]
                ));
            }
            mine[c].push(Item {
                k: [it.k[0], rebased(it.k[1], kp[c].col0)],
                v: [it.v[0], rebased(it.v[1], vp[c].col0)],
                ..*it
            });
            for r in 0..m {
                outs[c].push((row(it.o, place.o_step, r)[1], dv));
            }
        }
        let outs = outs.map(merged);
        if meet(&outs[0], &outs[1]) {
            return refuse("the two cards' heads write the same output columns".into());
        }
        // The query: replicated, or split with each card's items' rows in its own columns.
        if let Some(Placed::Pending(p)) = self.placed.get(&q) {
            let held = (0..2).all(|c| {
                mine[c]
                    .iter()
                    .all(|it| (0..m).all(|r| covers(&p.cols[c], row(it.q, place.q_step, r)[1], d)))
            });
            if !held {
                self.gather(q)?;
            }
        }
        let qs = match self.placed.get(&q) {
            Some(Placed::Rep(ids)) | Some(Placed::Pending(Pending { ids, .. })) => *ids,
            _ => self.rep_ids_mapped(q, "attention's queries")?,
        };
        let masks = self.rep_ids_mapped(mask, "attention's mask")?;
        let (route, fidelity, budget) = (self.route, self.fidelity, self.budget);
        let (id, whole) = self.destination(out_rows, out_cols, Elem::F32)?;
        let result = (|| -> Result<(), TtError> {
            for c in 0..2 {
                if mine[c].is_empty() {
                    continue;
                }
                let b = &self.bufs[c];
                let (tq, tm) = (b.get(qs[c])?.clone(), b.get(masks[c])?.clone());
                let (tk, tv) = (b.operand(kp[c].id)?, b.operand(vp[c].id)?);
                self.mesh
                    .card(c)
                    .attention_rows_into(
                        &tq, &tk, &tv, &tm, &mine[c], place, dims, scale, route, fidelity, budget,
                        &whole[c],
                    )
                    .map_err(TtError::from)?;
            }
            let ids = self.rep_ids(id)?;
            self.placed.insert(
                id,
                Placed::Pending(Pending {
                    ids,
                    cols: outs,
                    made: "attention by head",
                }),
            );
            Ok(())
        })();
        if let Err(e) = result {
            self.free(id);
            return Err(e);
        }
        Ok((id, place.out))
    }

    /// A batched product whose `B` is placed by heads (a prompt chunk's `Q K^T` or `P V` over a
    /// KV cache): every item on both cards, so every output keeps its rows, an item whose
    /// `B` block is the other card's pointed at the same rows of this card's part (its output
    /// rows garbage here); each card's own items' rows valid. `A` replicated, held split with
    /// each item's block in its card's columns (else gathered first), or valid rows a card with
    /// each item's block in its card's rows. The result is never gathered ([`Rows`]).
    #[allow(clippy::too_many_arguments)]
    fn batched_heads(
        &mut self,
        a: BufferId,
        bp: [Part; 2],
        items: &[(Block, Block)],
        mkn: [usize; 3],
        fidelity: Fidelity,
        layout: BatchedLayout,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let refuse = |why: String| {
            Err(TtError::unsupported(format!(
                "tensor parallelism: a batched product over a tensor placed by heads: {why}"
            )))
        };
        let [m, k, n] = mkn;
        let inside = |p: &Part, c0: usize, w: usize| c0 >= p.col0 && c0 + w <= p.col0 + p.cols;
        let a_extent = |x: &Block| if x.transposed { [k, m] } else { [m, k] };
        let mut card_of = Vec::with_capacity(items.len());
        for (_, bb) in items {
            let w = if bb.transposed { k } else { n };
            let Some(c) = (0..2).find(|&c| inside(&bp[c], bb.at[1], w)) else {
                return refuse(format!(
                    "a block at column {} straddles the cards",
                    bb.at[1]
                ));
            };
            if (0..2).any(|o| bp[o].cols < w) {
                return refuse(format!(
                    "a block of {w} columns is wider than a card's part"
                ));
            }
            card_of.push(c);
        }
        // `A`'s blocks where their items run.
        if let Some(Placed::Pending(p)) = self.placed.get(&a) {
            let held = items.iter().zip(&card_of).all(|((ba, _), &c)| {
                let [_, w] = a_extent(ba);
                covers(&p.cols[c], ba.at[1], w)
            });
            if !held {
                self.gather(a)?;
            }
        }
        let a_ids = match self.placed.get(&a) {
            Some(Placed::Rep(ids)) | Some(Placed::Pending(Pending { ids, .. })) => *ids,
            Some(Placed::Rows(r)) => {
                for ((ba, _), &c) in items.iter().zip(&card_of) {
                    let [h, _] = a_extent(ba);
                    if !covers(&r.rows[c], ba.at[0], h) {
                        return refuse(format!(
                            "a left block at row {} is not among its card's rows",
                            ba.at[0]
                        ));
                    }
                }
                r.ids
            }
            _ => self.rep_ids_mapped(a, "a batched product over a cache placed by heads")?,
        };
        let mt = m.div_ceil(32);
        let rows_of = |i: usize| match layout.stacked {
            true => (i * m, m),
            false => (i * mt * 32, mt * 32),
        };
        let (route, budget) = (self.route, self.budget);
        let mut made: [Option<(BufferId, [usize; 2])>; 2] = [None, None];
        let result = (|| -> Result<(), TtError> {
            for c in 0..2 {
                let mine: Vec<(Block, Block)> = items
                    .iter()
                    .zip(&card_of)
                    .map(|(&(ba, bb), &o)| {
                        let at = match o == c {
                            true => [bb.at[0], rebased(bb.at[1], bp[c].col0)],
                            false => [bb.at[0], 0],
                        };
                        (ba, Block { at, ..bb })
                    })
                    .collect();
                made[c] = Some(self.bufs[c].matmul_batched(
                    self.mesh.card(c),
                    a_ids[c],
                    bp[c].id,
                    &mine,
                    mkn,
                    route,
                    fidelity,
                    budget,
                    layout,
                )?);
            }
            Ok(())
        })();
        if let Err(e) = result {
            for c in 0..2 {
                if let Some((id, _)) = made[c] {
                    self.bufs[c].free(self.mesh.card(c), id);
                }
            }
            return Err(e);
        }
        let [(i0, d0), (i1, d1)] = made.map(|x| x.expect("made above"));
        if d0 != d1 {
            return Err(TtError::Device(format!(
                "tensor parallelism: the cards made {d0:?} and {d1:?} of one batched product"
            )));
        }
        let mut rows: [Vec<(usize, usize)>; 2] = Default::default();
        for (i, &c) in card_of.iter().enumerate() {
            rows[c].push(rows_of(i));
        }
        let id = self.name(Placed::Rows(Rows {
            ids: [i0, i1],
            rows: rows.map(merged),
        }));
        Ok((id, d0))
    }

    /// The scale, mask and softmax of each row of a chunk's rows a card ([`Rows`]): each card
    /// runs the whole tensor (row by row, so its rows are its own), the result valid in the same
    /// rows.
    fn softmax_heads(
        &mut self,
        x: BufferId,
        mask: BufferId,
        scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let Some(Placed::Rows(r)) = self.placed.get(&x).cloned() else {
            unreachable!("rows a card")
        };
        let masks = self.rep_ids_mapped(mask, "softmax's mask")?;
        let mut made = Vec::new();
        for c in 0..2 {
            match self.bufs[c].softmax_rows(self.mesh.card(c), r.ids[c], masks[c], scale) {
                Ok(m) => made.push(m),
                Err(e) => {
                    for (c, (id, _)) in made.into_iter().enumerate() {
                        self.bufs[c].free(self.mesh.card(c), id);
                    }
                    return Err(e);
                }
            }
        }
        let dims = made[0].1;
        let id = self.name(Placed::Rows(Rows {
            ids: [made[0].0, made[1].0],
            rows: r.rows,
        }));
        Ok((id, dims))
    }

    /// A block copy of a tensor whose cards hold different parts of it into a tensor of at most
    /// 32 rows, each card the moves whose source it holds, into its columns of one destination,
    /// held split (`Session::copy_blocks_partial`), no exchange: the context's copy out of a
    /// prompt chunk's rows a card ([`Rows`]), which makes it a column split again, and a block
    /// of a split result (a value head's columns, a decode step's cache write). `None` where a
    /// split result's move is not wholly one card's columns, the result is more than 32 rows, or
    /// the two cards would write the same columns: it is then gathered first. For rows a card,
    /// which are never gathered, those are refused by name.
    fn split_copy(
        &mut self,
        a: BufferId,
        moves: &[BlockMove],
        dims: [usize; 2],
    ) -> Result<Option<(BufferId, [usize; 2])>, TtError> {
        // Each card's valid ranges of the source, along its rows (rows a card) or its columns
        // (a split result).
        let (ids, held, axis, made) = match self.placed.get(&a).cloned() {
            Some(Placed::Rows(r)) => (r.ids, r.rows, 0, "attention's rows by head"),
            Some(Placed::Pending(p)) => (p.ids, p.cols, 1, p.made),
            _ => return Ok(None),
        };
        let rows_a_card = axis == 0;
        let refuse = |why: String| -> Result<Option<(BufferId, [usize; 2])>, TtError> {
            match rows_a_card {
                true => Err(TtError::unsupported(format!(
                    "tensor parallelism: a block copy of attention's rows by head: {why}"
                ))),
                false => Ok(None),
            }
        };
        if dims[0] > 32 {
            return refuse(format!(
                "a result of {} rows (at most 32: a column split is one tile row)",
                dims[0]
            ));
        }
        let mut mine: [Vec<BlockMove>; 2] = Default::default();
        let mut cols: [Vec<(usize, usize)>; 2] = Default::default();
        for mv in moves {
            // A move's source span along the axis, cut where the cards' ranges meet: each piece
            // whole tiles of one card's (a block of a split result over both cards' columns).
            let src_extent = if mv.transposed {
                [mv.extent[1], mv.extent[0]]
            } else {
                mv.extent
            };
            let (start, end) = (mv.from[axis], mv.from[axis] + src_extent[axis]);
            let mut at = start;
            while at < end {
                let Some((c, stop)) = (0..2).find_map(|c| {
                    held[c]
                        .iter()
                        .find(|&&(s0, n)| s0 <= at && at < s0 + n)
                        .map(|&(s0, n)| (c, (s0 + n).min(end)))
                }) else {
                    return refuse(format!(
                        "a block from [{}, {}] reaches what neither card holds",
                        mv.from[0], mv.from[1]
                    ));
                };
                let whole_move = at == start && stop == end;
                if !whole_move
                    && (mv.transposed || at % 32 != 0 || !((stop - at) % 32 == 0 || stop == end))
                {
                    return refuse(format!(
                        "a block from [{}, {}] is not whole tiles of one card's",
                        mv.from[0], mv.from[1]
                    ));
                }
                let mut piece = *mv;
                if !whole_move {
                    piece.from[axis] = at;
                    piece.to[axis] += at - start;
                    piece.extent[axis] = stop - at;
                }
                mine[c].push(piece);
                cols[c].push((piece.to[1], piece.extent[1]));
                at = stop;
            }
        }
        let cols = cols.map(merged);
        if meet(&cols[0], &cols[1]) {
            return refuse("the two cards' blocks write the same columns".into());
        }
        let elem = self.bufs[0].operand(ids[0])?.elem;
        let (id, whole) = self.destination(dims[0], dims[1], elem)?;
        let result = (|| -> Result<(), TtError> {
            for c in 0..2 {
                if mine[c].is_empty() {
                    continue;
                }
                let t = self.bufs[c].operand(ids[c])?;
                self.mesh
                    .card(c)
                    .copy_blocks_partial(&t, &mine[c], dims, Some(&whole[c]))
                    .map_err(TtError::from)?;
            }
            let ids = self.rep_ids(id)?;
            self.placed.insert(
                id,
                Placed::Pending(Pending {
                    ids,
                    cols,
                    made: intern(format!("a block copy of {made}")),
                }),
            );
            Ok(())
        })();
        if let Err(e) = result {
            self.free(id);
            return Err(e);
        }
        Ok(Some((id, dims)))
    }

    /// `id`'s columns dealt over the cards by `segments` (`(width, unit)`, checked), each card's
    /// parts copied side by side into one tensor out of its replicated buffer, which is freed.
    /// `perturb`: [`probe_perturb_next_split`]'s control.
    fn place_parts(
        &mut self,
        id: BufferId,
        segments: &[(usize, usize)],
        perturb: bool,
    ) -> Result<(), TtError> {
        self.gather(id)?;
        let ids = match self.placed.get(&id) {
            Some(Placed::Rep(ids)) => *ids,
            Some(_) => {
                return Err(TtError::Device(format!(
                    "tensor parallelism: buffer {id} is split already"
                )))
            }
            None => return Err(TtError::Device(format!("no device buffer {id}"))),
        };
        let [rows, cols] = {
            let t = self.bufs[0].operand(ids[0])?;
            [t.rows, t.cols]
        };
        if segments.iter().map(|s| s.0).sum::<usize>() != cols {
            return Err(TtError::Device(format!(
                "tensor parallelism: segments {segments:?} do not make the tensor's {cols} columns"
            )));
        }
        // Each card's parts side by side in one tensor: one product a card. A part
        // starts a tile column of the whole, and a ragged one ends it (it is then its card's last).
        let dealt = [0, 1].map(|c| deal_units(segments, c));
        for &(col0, w) in dealt.iter().flatten() {
            if col0 % 32 != 0 || (w % 32 != 0 && col0 + w != cols) {
                return Err(TtError::unsupported(format!(
                    "tensor parallelism: segments {segments:?} put a card's columns {col0}..{} \
                     off whole tile columns (only the tensor's last segment may be ragged)",
                    col0 + w
                )));
            }
        }
        let mut cards: [Vec<Part>; 2] = Default::default();
        let made = (|| -> Result<(), TtError> {
            for c in 0..2 {
                let mut moves = Vec::new();
                let mut at = 0;
                for &(col0, w) in &dealt[c] {
                    moves.push(BlockMove {
                        from: [0, col0],
                        to: [0, at],
                        extent: [rows, w],
                        transposed: false,
                    });
                    cards[c].push(Part {
                        id: BufferId::MAX,
                        col0,
                        cols: w,
                    });
                    at += w;
                }
                if moves.is_empty() {
                    continue;
                }
                let (pid, _) =
                    self.bufs[c].copy_blocks(self.mesh.card(c), ids[c], &moves, [rows, at])?;
                cards[c].iter_mut().for_each(|part| part.id = pid);
                // The negative control: card 1's first part doubled, a power of two, which every
                // stored format keeps (`probe_perturb_next_split`).
                if perturb && c == 1 {
                    let s = self.mesh.card(1);
                    let (scaled, _) =
                        self.bufs[1].eltwise(s, tt_kernels::kind::MUL_SCALAR, 2.0, ids[1], None)?;
                    let (src, dst) = (self.bufs[1].operand(scaled)?, self.bufs[1].operand(pid)?);
                    let r = s.copy_blocks_partial(&src, &moves[..1], [rows, at], Some(&dst));
                    self.bufs[1].free(self.mesh.card(1), scaled);
                    r.map_err(TtError::from)?;
                }
            }
            Ok(())
        })();
        for c in 0..2 {
            if let (Err(_), Some(part)) = (&made, cards[c].first()) {
                if part.id != BufferId::MAX {
                    self.bufs[c].free(self.mesh.card(c), part.id);
                }
            }
            self.bufs[c].free(self.mesh.card(c), ids[c]);
        }
        made?;
        self.placed
            .insert(id, Placed::Parts(Parts { rows, cols, cards }));
        Ok(())
    }

    /// `id`'s rows dealt over the cards (the Megatron layout): card 0 its rows
    /// `0..h`, card 1 `h..K` ([`row_split`] of `segments`), each a tensor of its own copied out of
    /// its replicated buffer, which is freed. A weight one card would hold all of stays
    /// replicated. `perturb`: [`probe_perturb_next_split`]'s control (card 1's rows doubled).
    fn place_rows(
        &mut self,
        id: BufferId,
        segments: &[(usize, usize)],
        perturb: bool,
    ) -> Result<(), TtError> {
        self.gather(id)?;
        let ids = match self.placed.get(&id) {
            Some(Placed::Rep(ids)) => *ids,
            Some(_) => {
                return Err(TtError::Device(format!(
                    "tensor parallelism: buffer {id} is split already"
                )))
            }
            None => return Err(TtError::Device(format!("no device buffer {id}"))),
        };
        let [rows, cols] = {
            let t = self.bufs[0].operand(ids[0])?;
            [t.rows, t.cols]
        };
        if segments.iter().map(|s| s.0).sum::<usize>() != rows {
            return Err(TtError::Device(format!(
                "tensor parallelism: segments {segments:?} do not make the weight's {rows} rows"
            )));
        }
        let Some(h) = row_split(segments)? else {
            return Ok(());
        };
        let k = [(0, h), (h, rows - h)];
        let mut parts = [BufferId::MAX; 2];
        let made = (|| -> Result<(), TtError> {
            for c in 0..2 {
                let (k0, kc) = k[c];
                let moves = [BlockMove {
                    from: [k0, 0],
                    to: [0, 0],
                    extent: [kc, cols],
                    transposed: false,
                }];
                let (pid, _) =
                    self.bufs[c].copy_blocks(self.mesh.card(c), ids[c], &moves, [kc, cols])?;
                parts[c] = pid;
                if perturb && c == 1 {
                    let s = self.mesh.card(1);
                    let (scaled, _) =
                        self.bufs[1].eltwise(s, tt_kernels::kind::MUL_SCALAR, 2.0, pid, None)?;
                    self.bufs[1].free(self.mesh.card(1), pid);
                    parts[1] = scaled;
                }
            }
            Ok(())
        })();
        for c in 0..2 {
            if made.is_err() && parts[c] != BufferId::MAX {
                self.bufs[c].free(self.mesh.card(c), parts[c]);
            }
            self.bufs[c].free(self.mesh.card(c), ids[c]);
        }
        made?;
        self.placed.insert(
            id,
            Placed::RowParts(RowParts {
                rows,
                cols,
                k,
                ids: parts,
            }),
        );
        Ok(())
    }

    /// `A @ B` over a row-parallel `B` (the Megatron layout): each card its `K` half,
    /// `A`'s columns `k[c]` times its rows of `B`, into its block of an F32 partials destination
    /// (`Session::matmul_dram_half_into`: `[m, 2 np]`, card 0's at column 0, card 1's at `np`);
    /// one exchange of the partials (each card's block into the same block on the other); then on
    /// both cards the halves added, card 0's first, rounded once at the pack to `out`
    /// (`Session::halves_sum_as`): replicated, the same bits on both cards, and one card's
    /// `TT_ROW_PARALLEL=halves` product bit for bit. `A` held split by those same `K` halves (the
    /// context by head, `silu * up`) is read where it lies, no gather; any other `A` is gathered
    /// first and each card reads its columns of the whole: the same halves either way.
    #[allow(clippy::too_many_arguments)]
    fn row_product(
        &mut self,
        a: BufferId,
        ta: bool,
        r: RowParts,
        tb: bool,
        fidelity: Fidelity,
        out: Elem,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if ta || tb {
            return Err(row_parts_refused(&r, "a transposed product"));
        }
        let (route, budget) = (self.route, self.budget);
        let local = match self.placed.get(&a) {
            Some(Placed::Pending(p))
                if (0..2).all(|c| merged(p.cols[c].clone()) == vec![r.k[c]]) =>
            {
                Some(p.ids)
            }
            _ => None,
        };
        let a_ids =
            match local {
                Some(ids) => ids,
                None => {
                    self.gather_for(a, "a row-parallel product's A")?;
                    match self.placed.get(&a) {
                        Some(Placed::Rep(ids)) => *ids,
                        _ => return Err(TtError::unsupported(
                            "tensor parallelism: a row-parallel product's `A` neither replicated \
                             nor split by its `K` halves",
                        )),
                    }
                }
            };
        let ta0 = self.bufs[0].operand(a_ids[0])?;
        let (m, k, n) = (ta0.rows, ta0.cols, r.cols);
        if k != r.rows {
            return Err(TtError::Device(format!(
                "tensor parallelism: a product of [{m}, {k}] by [{}, {n}]",
                r.rows
            )));
        }
        if !(1..=32).contains(&m) {
            return Err(row_parts_refused(&r, &format!("a product of {m} rows")));
        }
        let np = n.div_ceil(32) * 32;
        let off = K_HALF_OFF.load(std::sync::atomic::Ordering::Relaxed);
        let at = match HALVES_SWAPPED.load(std::sync::atomic::Ordering::Relaxed) {
            true => [np, 0],
            false => [0, np],
        };
        // Card `c`'s `K` half into its block of `into` (`[m, 2 np]`, row form).
        let partial = |e: &mut Self, c: usize, into: &DramTensor| -> Result<(), TtError> {
            let a_c = e.bufs[c].operand(a_ids[c])?;
            let half = e.bufs[c].operand(r.ids[c])?;
            // The negative control: card 1's half of `A` one tile column early.
            let k0 = r.k[c].0 - if off && c == 1 { 32 } else { 0 };
            let into = into.run_view(c * np, m, n).map_err(TtError::from)?;
            e.mesh
                .card(c)
                .matmul_dram_half_into(&a_c, k0, &half, route, fidelity, budget, &into)
                .map_err(TtError::from)
        };
        let Some(t) = tt_kernels::tensor::dense_slots(m, n) else {
            // More than 16 rows (a prompt chunk's): the partials crossed as whole tiles, the
            // destination their row form.
            let made = intern(format!("row-parallel product {m}x{k}x{n}'s partials"));
            let (id, whole) = self.destination(m, 2 * np, Elem::F32)?;
            let result = (|| -> Result<(BufferId, [usize; 2]), TtError> {
                for c in 0..2 {
                    partial(self, c, &whole[c])?;
                }
                let ids = self.rep_ids(id)?;
                self.placed.insert(
                    id,
                    Placed::Pending(Pending {
                        ids,
                        cols: [vec![(0, np)], vec![(np, np)]],
                        made,
                    }),
                );
                self.gather_for(id, "the halves' sum")?;
                let sums = self.each("the halves' sum", |bf, s, mp| {
                    let t = bf.operand(mp.id(id)?)?;
                    let sum = s.halves_sum_as(&t, at, n, out).map_err(TtError::from)?;
                    Ok(bf.insert_any(sum))
                })?;
                self.rep(sums)
            })();
            // Its readers are issued; free again two exchanges on (module docs).
            self.free(id);
            return result;
        };
        // At most 16 rows (a decode row's): each card's partials in a row-form temporary of its
        // own (nothing crosses into it), its own half sent dense (`Session::rows_to_dense`: a
        // `[1, 2048]` FP32 partial's 8 KiB in 2 slots, not 256 KiB of whole tiles) from its block
        // of a reserve destination (`[1, 64 t]`: card 0's at slot 0, card 1's at `t`), the other
        // card's received there and put back in its rows (`Session::rows_from_dense`) before the
        // same sum: the same values, so the same bits as one card's oracle.
        let made = intern(format!("row-parallel product {m}x{k}x{n}'s dense partials"));
        let mut parts = Vec::new();
        for c in 0..2 {
            match self.mesh.card(c).empty(m, 2 * np, Elem::F32) {
                Ok(p) => parts.push(p),
                Err(e) => {
                    for p in parts {
                        let _ = self.mesh.card(0).free(p);
                    }
                    return Err(e.into());
                }
            }
        }
        let fused = out == Elem::F32 && n % 32 == 0;
        let dest = self.destination(1, 2 * 32 * t, Elem::F32);
        let result = (|| -> Result<(), TtError> {
            let (id, whole) = dest.as_ref().map_err(Clone::clone)?;
            let block = |w: &DramTensor, c: usize| w.cols_view(c * 32 * t, 32 * t);
            for c in 0..2 {
                // The product, then its rows packed by the units that wrote them
                // (in a trace no barrier between, so the product in effect writes them dense).
                let a_c = self.bufs[c].operand(a_ids[c])?;
                let half = self.bufs[c].operand(r.ids[c])?;
                let k0 = r.k[c].0 - if off && c == 1 { 32 } else { 0 };
                let own = parts[c].run_view(c * np, m, n).map_err(TtError::from)?;
                let sent = block(&whole[c], c).map_err(TtError::from)?;
                self.mesh
                    .card(c)
                    .matmul_dram_half_dense(&a_c, k0, &half, route, fidelity, budget, &own, &sent)
                    .map_err(TtError::from)?;
            }
            let ids = self.rep_ids(*id)?;
            self.placed.insert(
                *id,
                Placed::Pending(Pending {
                    ids,
                    cols: [vec![(0, 32 * t)], vec![(32 * t, 32 * t)]],
                    made,
                }),
            );
            self.gather_for(*id, "the halves' sum")?;
            for c in 0..2 {
                let o = 1 - c;
                let got = block(&whole[c], o).map_err(TtError::from)?;
                let into = parts[c].run_view(o * np, m, n).map_err(TtError::from)?;
                self.mesh
                    .card(c)
                    .rows_from_dense(&got, &into)
                    .map_err(TtError::from)?;
            }
            Ok(())
        })();
        // Its readers are issued; free again two exchanges on (module docs).
        if let Ok((id, _)) = dest {
            self.free(id);
        }
        if let Err(e) = result {
            for (c, p) in parts.into_iter().enumerate() {
                let _ = self.mesh.card(c).free(p);
            }
            return Err(e);
        }
        // The sum held, not made: the next add takes the partials as they lie
        // (`ADD_ADD`); any other reader makes it first ([`TpEngine::gather_for`]). Where the sum is
        // not F32 or `n` not whole tiles (no whole-tile blocks to add), made now.
        let mut held = [BufferId::MAX; 2];
        for (c, p) in parts.into_iter().enumerate() {
            held[c] = self.bufs[c].insert(p).0;
        }
        let id = self.name(Placed::Halves(HalvesSum {
            ids: held,
            m,
            n,
            at,
            out,
        }));
        if !fused {
            if let Err(e) = self.gather_for(id, "") {
                self.free(id);
                return Err(e);
            }
        }
        Ok((id, [m, n]))
    }

    /// `op(A) @ op(B)` with a result of `out`: split over the cards where `B` is (module docs),
    /// else on both cards whole.
    fn product(
        &mut self,
        a: BufferId,
        ta: bool,
        b: BufferId,
        tb: bool,
        fidelity: Fidelity,
        out: Elem,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Some(Placed::RowParts(r)) = self.placed.get(&b).cloned() {
            return self.row_product(a, ta, r, tb, fidelity, out);
        }
        if let Some(Placed::RowParts(r)) = self.placed.get(&a) {
            return Err(row_parts_refused(r, "a product's `A`"));
        }
        match self.placed.get(&a) {
            Some(Placed::Local(l)) => return Err(local_refused(l, "a product's `A`")),
            Some(Placed::Experts(x)) => return Err(experts_refused(x, "a product's `A`")),
            _ => {}
        }
        let (route, budget) = (self.route, self.budget);
        let a_ids = self
            .gather_for(a, "a product's A")
            .and_then(|()| self.rep_ids(a))
            .map_err(|_| {
                TtError::unsupported(
                    "tensor parallelism: a product's `A` split over the cards (only `B` is dealt)",
                )
            })?;
        let ta0 = self.bufs[0].operand(a_ids[0])?;
        let m = if ta { ta0.cols } else { ta0.rows };
        // Each card's `B` (one tensor of its parts side by side) and the whole's columns its
        // product's columns go to, in order: one product a card.
        let mut dealt: [Option<(DramTensor, Ranges)>; 2] = Default::default();
        let n;
        self.gather_for(b, "a product's B")?;
        match self.placed.get(&b).cloned() {
            Some(Placed::Parts(p)) => {
                if tb {
                    return Err(TtError::unsupported(
                        "tensor parallelism: a split weight read transposed",
                    ));
                }
                if m > 32 {
                    return Err(TtError::unsupported(format!(
                        "tensor parallelism: a split weight's product of {m} rows (at most 32: a \
                         decode row or a chunk's)"
                    )));
                }
                n = p.cols;
                for c in 0..2 {
                    if let Some(first) = p.cards[c].first() {
                        let runs = match ONE_TILE_OFF.load(std::sync::atomic::Ordering::Relaxed) {
                            // The negative control: a card's second part one tile column on.
                            true => p.cards[c]
                                .iter()
                                .enumerate()
                                .map(|(i, x)| (x.col0 + 32 * usize::from(i == 1), x.cols))
                                .collect(),
                            false => p.cards[c].iter().map(|x| (x.col0, x.cols)).collect(),
                        };
                        dealt[c] = Some((self.bufs[c].operand(first.id)?, runs));
                    }
                }
            }
            Some(Placed::Rep(b_ids)) => {
                let tb0 = self.bufs[0].operand(b_ids[0])?;
                let (rows_b, cols_b) = (tb0.rows, tb0.cols);
                let wide = tb
                    && rows_b >= TRANSPOSED_SPLIT_MIN
                    && !WHOLE.load(std::sync::atomic::Ordering::Relaxed);
                if !(wide && m <= 32 && tb0.placement.layout() == Layout::Interleaved) {
                    let r = self.each("float_matmul", |bf, s, mp| {
                        bf.matmul_as(
                            s,
                            mp.id(a)?,
                            ta,
                            mp.id(b)?,
                            tb,
                            route,
                            fidelity,
                            budget,
                            out,
                        )
                    })?;
                    return self.rep(r);
                }
                // The transposed table's rows are the product's columns: each card's rows as a
                // view, no weight moved.
                n = rows_b;
                let _ = cols_b;
                for c in 0..2 {
                    let whole = self.bufs[c].operand(b_ids[c])?;
                    if let Some(&(r0, w)) = deal(&[rows_b], c).first() {
                        let view = whole.rows_view(r0, w).map_err(TtError::from)?;
                        dealt[c] = Some((view, vec![(r0, w)]));
                    }
                }
            }
            Some(Placed::Pending(_)) => unreachable!("gathered above"),
            Some(Placed::RowParts(_)) => unreachable!("a row-parallel product above"),
            Some(Placed::Halves(_)) => unreachable!("summed above"),
            Some(Placed::Experts(x)) => return Err(experts_refused(&x, "a product")),
            Some(Placed::Local(l)) => return Err(local_refused(&l, "a product's B")),
            Some(Placed::Rows(_)) => {
                return Err(TtError::unsupported(format!(
                    "tensor parallelism: buffer {b} holds each card's rows of attention by head, \
                     not a product's `B`"
                )))
            }
            None => return Err(TtError::Device(format!("no device buffer {b}"))),
        }
        let k = if ta { ta0.rows } else { ta0.cols };
        let made = intern(format!("product {m}x{k}x{n}"));
        let (id, whole) = self.destination(m, n, out)?;
        let result = (|| -> Result<(), TtError> {
            for c in 0..2 {
                let a_c = self.bufs[c].operand(a_ids[c])?;
                let Some((bt, runs)) = &dealt[c] else {
                    continue;
                };
                let route = match (a_c.elem, bt.elem) {
                    (Elem::Packed(_), _) | (_, Elem::Packed(_)) => SrcRoute::Tf32FromFp32,
                    _ => route,
                };
                self.mesh
                    .card(c)
                    .matmul_dram_into_runs(
                        &a_c, ta, bt, tb, route, fidelity, budget, &whole[c], runs,
                    )
                    .map_err(TtError::from)?;
            }
            // Held split: gathered when an op reads it whole.
            let ids = self.rep_ids(id)?;
            let cols = [0, 1].map(|c| dealt[c].as_ref().map_or(Vec::new(), |d| d.1.clone()));
            self.placed
                .insert(id, Placed::Pending(Pending { ids, cols, made }));
            Ok(())
        })();
        if let Err(e) = result {
            self.free(id);
            return Err(e);
        }
        Ok((id, [m, n]))
    }

    /// `a + b` where one of them is a row-parallel product's sum not yet made ([`HalvesSum`]) and
    /// the other a replicated F32 tensor of its shape (the residual): one SFPU pass a card,
    /// `kind_sfpu::ADD_ADD` (`x + (p0 + p1)`, the partials' blocks read where they lie), bit for
    /// bit the sum then the add (two F32 roundings; IEEE addition commutes, so `x + s` and `s + x`
    /// are one value), its result rounded at the pack to BF16 where asked, as the add's would be.
    /// The sum stays held for any other reader. `None` for anything else.
    fn halves_add(
        &mut self,
        a: BufferId,
        b: BufferId,
        bf16: bool,
    ) -> Result<Option<(BufferId, [usize; 2])>, TtError> {
        let (h, x) = match (self.placed.get(&a), self.placed.get(&b)) {
            (Some(Placed::Halves(h)), Some(Placed::Rep(x))) => (h.clone(), *x),
            (Some(Placed::Rep(x)), Some(Placed::Halves(h))) => (h.clone(), *x),
            _ => return Ok(None),
        };
        let t = self.bufs[0].operand(x[0])?;
        if [t.rows, t.cols] != [h.m, h.n] || t.elem != Elem::F32 {
            return Ok(None);
        }
        let dims = [h.m, h.n];
        let add = tt_kernels::tensor::Eltwise {
            kind: tt_kernels::sfpu::ops::kind_sfpu::ADD_ADD,
            scalar: 0.0,
            scalar2: 0.0,
        };
        let mut out = Vec::new();
        for c in 0..2 {
            let block = |at: usize| BlockArg {
                id: h.ids[c],
                at: [0, at],
                dims,
            };
            let made = self.bufs[c].eltwise_blocks_as(
                self.mesh.card(c),
                add,
                block(h.at[0]),
                Some(block(
                    match SUM_ONE_BLOCK.load(std::sync::atomic::Ordering::Relaxed) {
                        true => h.at[0],
                        false => h.at[1],
                    },
                )),
                Some(BlockArg {
                    id: x[c],
                    at: [0, 0],
                    dims,
                }),
                bf16.then_some(Elem::BF16),
            );
            match made {
                Ok(r) => out.push(r),
                Err(e) => {
                    for (i, (id, _)) in out.into_iter().enumerate() {
                        self.bufs[i].free(self.mesh.card(i), id);
                    }
                    return Err(e);
                }
            }
        }
        FUSED_ADDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.rep([out[0], out[1]]).map(Some)
    }

    /// [`TpEngine::halves_add`] for blocks: each the whole of its tensor.
    fn halves_add_blocks(
        &mut self,
        a: BlockArg,
        b: BlockArg,
        bf16: bool,
    ) -> Result<Option<(BufferId, [usize; 2])>, TtError> {
        let whole = |e: &Self, x: BlockArg| -> bool {
            x.at == [0, 0]
                && match e.placed.get(&x.id) {
                    Some(Placed::Halves(h)) => x.dims == [h.m, h.n],
                    Some(Placed::Rep(ids)) => e.bufs[0]
                        .operand(ids[0])
                        .is_ok_and(|t| x.dims == [t.rows, t.cols]),
                    _ => false,
                }
        };
        if !(whole(self, a) && whole(self, b)) {
            return Ok(None);
        }
        self.halves_add(a.id, b.id, bf16)
    }

    /// The greedy pick on a row held split (a tied head's logits): each card's
    /// argmax over its own columns as one partial of `tt_kernels::sfpu::select` (its best key
    /// and that key's index, counted as the row's own column), in its tile of a reserve
    /// destination; one exchange of those tiles; then on both cards the argmax's own choice over
    /// every part's partial. The order is total (the key, then the smaller index), so the id is
    /// the single card's `argmax_row` bit for bit (the first maximum, the first NaN, `-0` and
    /// `+0` equal) and the same on both cards: replicated, I32 `[rows, 1]`. `None` for a row not
    /// held split, not F32, of more than 32 rows or with a card holding none of it: it then runs
    /// whole, gathered first.
    fn split_argmax(&mut self, a: BufferId) -> Result<Option<(BufferId, [usize; 2])>, TtError> {
        let Some(Placed::Pending(p)) = self.placed.get(&a).cloned() else {
            return Ok(None);
        };
        let whole = [
            self.bufs[0].operand(p.ids[0])?,
            self.bufs[1].operand(p.ids[1])?,
        ];
        let rows = whole[0].rows;
        if whole[0].elem != Elem::F32
            || !(1..=32).contains(&rows)
            || p.cols.iter().any(|c| c.is_empty())
        {
            return Ok(None);
        }
        // A tile a part: card 0's parts' partials first, then card 1's.
        let n = [p.cols[0].len(), p.cols[1].len()];
        let (id, into) = self.destination(rows, 32 * (n[0] + n[1]), Elem::F32)?;
        let local = PICK_LOCAL.load(std::sync::atomic::Ordering::Relaxed);
        let result = (|| -> Result<(BufferId, [usize; 2]), TtError> {
            for c in 0..2 {
                let at0 = if c == 0 { 0 } else { n[0] };
                for (k, &(col0, w)) in p.cols[c].iter().enumerate() {
                    let view = whole[c].cols_view(col0, w).map_err(TtError::from)?;
                    let first = if local { 0 } else { col0 };
                    self.mesh
                        .card(c)
                        .argmax_partial_into(&view, first, &into[c], at0 + k)
                        .map_err(TtError::from)?;
                }
            }
            let ids = self.rep_ids(id)?;
            let cols = [vec![(0, 32 * n[0])], vec![(32 * n[0], 32 * n[1])]];
            self.placed.insert(
                id,
                Placed::Pending(Pending {
                    ids,
                    cols,
                    made: PICK,
                }),
            );
            self.gather_for(id, "the pick's choice")?;
            let r = self.each("argmax", |bf, s, m| bf.argmax_of_partials(s, m.id(id)?))?;
            self.rep(r)
        })();
        // Its readers are issued; free again two exchanges on (module docs).
        self.free(id);
        result.map(Some)
    }
}

impl<T: Transport> Engine for TpEngine<T>
where
    Session<T>: Send,
{
    /// Both cards' exchange state when an op first fails ([`Mesh::diagnose`]).
    fn failure_context(&mut self) -> Option<String> {
        Some(self.mesh.diagnose())
    }

    fn usable(&mut self) -> Result<(), TtError> {
        for c in 0..2 {
            if let Some(why) = self.mesh.card(c).broken() {
                return Err(TtError::Device(format!("card {c}: {why}")));
            }
        }
        Ok(self.mesh.usable()?)
    }

    fn matmul_mode(&self) -> MatmulMode {
        MatmulMode::Fast
    }
    fn elementwise_mode(&self) -> ElementwiseMode {
        ElementwiseMode::Sfpu
    }
    fn supports_dram(&self) -> bool {
        true
    }
    fn cards(&self) -> usize {
        2
    }
    fn supports_batched_layout(&self) -> bool {
        true
    }
    fn math_mode(&self) -> tt_kernels::sfpu::approx::MathMode {
        self.mode
    }
    fn set_math_mode(&mut self, mode: tt_kernels::sfpu::approx::MathMode) -> Result<(), TtError> {
        self.mode = mode;
        for c in 0..2 {
            self.mesh.card(c).set_math_mode(mode);
        }
        Ok(())
    }
    fn matmul(&mut self, a: &[f32], b: &[f32], mkn: [usize; 3]) -> Result<Vec<f32>, TtError> {
        let (route, fidelity, budget) = (self.route, self.fidelity, self.budget);
        Ok(self
            .mesh
            .card(0)
            .matmul(a, b, mkn, route, fidelity, budget)?)
    }

    fn place_split(
        &mut self,
        id: BufferId,
        dim: usize,
        segments: &[(usize, usize)],
    ) -> Result<(), TtError> {
        let perturb = PERTURB.swap(false, std::sync::atomic::Ordering::Relaxed);
        match dim {
            // A row-parallel projection (`o`, `down`): dealt by its `K` rows (the Megatron
            // layout).
            0 => self.place_rows(id, segments, perturb),
            1 => {
                check_units(segments)?;
                self.place_parts(id, segments, perturb)
            }
            _ => Err(TtError::unsupported(format!(
                "tensor parallelism: a weight split along dimension {dim} (its rows, 0, or its \
                 columns, 1)"
            ))),
        }
    }

    fn place_experts(&mut self, id: BufferId, dim: usize, experts: usize) -> Result<(), TtError> {
        self.place_by_expert(id, dim, experts)
    }
    fn place_heads(&mut self, id: BufferId, unit: usize) -> Result<(), TtError> {
        let cols = match self.placed.get(&id) {
            Some(Placed::Rep(ids)) => self.bufs[0].operand(ids[0])?.cols,
            Some(_) => {
                return Err(TtError::Device(format!(
                    "tensor parallelism: buffer {id} is split already"
                )))
            }
            None => return Err(TtError::Device(format!("no device buffer {id}"))),
        };
        let segment = [(cols, unit)];
        check_units(&segment)?;
        // One head: nothing to share, the state stays on both cards whole.
        if (0..2).any(|c| deal_units(&segment, c).is_empty()) {
            return Ok(());
        }
        self.place_parts(id, &segment, false)
    }

    fn upload(&mut self, v: &[f32], rows: usize, cols: usize) -> Result<BufferId, TtError> {
        let r = self.each("upload", |b, s, _| {
            b.upload(s, v, rows, cols).map(|i| (i, [rows, cols]))
        })?;
        Ok(self.rep(r)?.0)
    }
    fn store_experts(
        &mut self,
        v: &[f32],
        [rows, cols]: [usize; 2],
        dim: usize,
        experts: usize,
        format: Option<tt_kernels::bfp::BfpFormat>,
    ) -> Result<BufferId, TtError> {
        let _span = crate::startup::span(crate::startup::Stage::Deal);
        let extent = expert_extent([rows, cols], dim, experts)?;
        let half = extent / 2;
        let mut ids = [BufferId::MAX; 2];
        for c in 0..2 {
            // Card `c`'s half: rows `c half..` (dimension 0) or columns `c half..` of each row,
            // packed where it lies; only an F32 column half is copied out first.
            let s = self.mesh.card(c);
            let made = match (dim, format) {
                (0, Some(f)) => {
                    self.bufs[c].upload_bfp(s, &v[c * half * cols..][..half * cols], half, cols, f)
                }
                (0, None) => {
                    self.bufs[c].upload(s, &v[c * half * cols..][..half * cols], half, cols)
                }
                (_, Some(f)) => self.bufs[c].upload_bfp_part(s, v, [cols, c * half], rows, half, f),
                (_, None) => {
                    let part: Vec<f32> = {
                        let _copy = crate::startup::span(crate::startup::Stage::HostCopy);
                        (0..rows)
                            .flat_map(|r| v[r * cols + c * half..][..half].iter().copied())
                            .collect()
                    };
                    self.bufs[c].upload(s, &part, rows, half)
                }
            };
            match made {
                Ok(id) => ids[c] = id,
                Err(e) => {
                    if c == 1 {
                        self.bufs[0].free(self.mesh.card(0), ids[0]);
                    }
                    return Err(e);
                }
            }
        }
        Ok(self.name(Placed::Experts(Experts {
            dim,
            rows,
            cols,
            held: experts / 2,
            ids,
        })))
    }
    fn upload_bfp(
        &mut self,
        v: &[f32],
        rows: usize,
        cols: usize,
        format: tt_kernels::bfp::BfpFormat,
    ) -> Result<BufferId, TtError> {
        let r = self.each("upload", |b, s, _| {
            b.upload_bfp(s, v, rows, cols, format)
                .map(|i| (i, [rows, cols]))
        })?;
        Ok(self.rep(r)?.0)
    }
    fn metadata(
        &mut self,
        bits: &[u32],
        dims: [usize; 2],
        elem: Elem,
    ) -> Result<BufferId, TtError> {
        let r = self.each("upload", |b, s, _| {
            b.metadata(s, bits, dims, elem).map(|i| (i, dims))
        })?;
        Ok(self.rep(r)?.0)
    }
    fn upload_bf16(&mut self, bits: &[u16], rows: usize, cols: usize) -> Result<BufferId, TtError> {
        let r = self.each("upload", |b, s, _| {
            b.upload_bf16(s, bits, rows, cols)
                .map(|i| (i, [rows, cols]))
        })?;
        Ok(self.rep(r)?.0)
    }
    fn upload_bits(
        &mut self,
        v: &[u32],
        rows: usize,
        cols: usize,
        elem: Elem,
    ) -> Result<BufferId, TtError> {
        let r = self.each("upload", |b, s, _| {
            b.upload_bits(s, v, rows, cols, elem)
                .map(|i| (i, [rows, cols]))
        })?;
        Ok(self.rep(r)?.0)
    }
    fn download(&mut self, id: BufferId) -> Result<Vec<f32>, TtError> {
        let ids = self.whole_ids(id)?;
        self.bufs[0].download(self.mesh.card(0), ids[0])
    }
    fn download_bits(&mut self, id: BufferId) -> Result<Vec<u32>, TtError> {
        let ids = self.whole_ids(id)?;
        self.bufs[0].download_bits(self.mesh.card(0), ids[0])
    }
    fn download_bf16(&mut self, id: BufferId) -> Result<Vec<u16>, TtError> {
        let ids = self.whole_ids(id)?;
        self.bufs[0].download_bf16(self.mesh.card(0), ids[0])
    }
    fn free(&mut self, id: BufferId) {
        let Some(p) = self.placed.remove(&id) else {
            return;
        };
        let card_ids: Vec<(usize, BufferId)> = match &p {
            Placed::Rep(ids)
            | Placed::Pending(Pending { ids, .. })
            | Placed::Rows(Rows { ids, .. }) => {
                vec![(0, ids[0]), (1, ids[1])]
            }
            // A card's parts share its one tensor.
            Placed::Parts(parts) => (0..2)
                .filter_map(|c| parts.cards[c].first().map(|part| (c, part.id)))
                .collect(),
            Placed::RowParts(r) => vec![(0, r.ids[0]), (1, r.ids[1])],
            Placed::Halves(h) => vec![(0, h.ids[0]), (1, h.ids[1])],
            Placed::Experts(x) => vec![(0, x.ids[0]), (1, x.ids[1])],
            Placed::Local(l) => vec![(0, l.ids[0]), (1, l.ids[1])],
        };
        for (c, i) in card_ids {
            self.bufs[c].free(self.mesh.card(c), i);
        }
        // The ids' local forms go with them.
        let keys: Vec<_> = self
            .local_ids
            .keys()
            .filter(|k| k.0 == id)
            .copied()
            .collect();
        for k in keys {
            if let Some(local) = self.local_ids.remove(&k) {
                for (c, i) in local.into_iter().enumerate() {
                    self.bufs[c].free(self.mesh.card(c), i);
                }
            }
        }
        if let Some(g) = self.gathers.remove(&id) {
            // Free for exchange `exchanges + 2` on (module docs); a kept trace's stays its own.
            let owner = match g.trace {
                Some(k) if self.traces.contains_key(&k) || self.capturing == Some(k) => {
                    Owner::Trace(k)
                }
                _ => Owner::Eager,
            };
            let ready = match REUSE_AT_ONCE.load(std::sync::atomic::Ordering::Relaxed) {
                true => self.exchanges,
                false => self.exchanges + 1,
            };
            self.reserves[g.reserve].give(g.t0, g.n, ready, owner);
        }
    }

    fn pool_bf16(
        &mut self,
        a: BufferId,
        windows: &[Vec<[usize; 2]>],
        divisors: &[usize],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("pool", |b, s, m| {
            b.pool_bf16(s, m.id(a)?, windows, divisors, dims)
        })
    }
    fn cast_float(&mut self, id: BufferId, bf16: bool) -> Result<(BufferId, [usize; 2]), TtError> {
        self.per_part("cast", id, |b, s, i| b.cast_float(s, i, bf16))
    }
    fn cast_block(&mut self, a: BlockArg, bf16: bool) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a.id)]) {
            return self.local_op("cast", |b, s, m| b.cast_block(s, m.blk(a)?, bf16));
        }
        if let Some(r) = self.split_cast(a, bf16)? {
            return Ok(r);
        }
        self.rep_op("cast", |b, s, m| b.cast_block(s, m.blk(a)?, bf16))
    }
    fn cast_bfp(
        &mut self,
        id: BufferId,
        format: Option<tt_kernels::bfp::BfpFormat>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.per_part("cast", id, |b, s, i| b.cast_bfp(s, i, format))
    }
    fn cast_bf16_storage(
        &mut self,
        id: BufferId,
        store: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.per_part("cast", id, |b, s, i| b.cast_bf16_storage(s, i, store))
    }
    fn cast_f16(&mut self, id: BufferId, to_f16: bool) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("cast", |b, s, m| b.cast_f16(s, m.id(id)?, to_f16))
    }

    fn matmul_dram(
        &mut self,
        a: BufferId,
        ta: bool,
        b: BufferId,
        tb: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.product(a, ta, b, tb, self.fidelity, Elem::F32)
    }
    fn matmul_dram_bf16(
        &mut self,
        a: BufferId,
        ta: bool,
        b: BufferId,
        tb: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.product(a, ta, b, tb, self.fidelity, Elem::BF16)
    }
    fn matmul_dram_at(
        &mut self,
        a: BufferId,
        ta: bool,
        b: BufferId,
        tb: bool,
        fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.product(a, ta, b, tb, fidelity, Elem::F32)
    }
    fn matmul_dram_batched_at(
        &mut self,
        a: BufferId,
        b: BufferId,
        items: &[(Block, Block)],
        mkn: [usize; 3],
        fidelity: Fidelity,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Some(bp) = self.one_part(b) {
            return self.batched_heads(a, bp, items, mkn, fidelity, BatchedLayout::STACKED);
        }
        let (route, budget) = (self.route, self.budget);
        self.rep_op("float_matmul", |bf, s, m| {
            bf.matmul_batched(
                s,
                m.id(a)?,
                m.id(b)?,
                items,
                mkn,
                route,
                fidelity,
                budget,
                BatchedLayout::STACKED,
            )
        })
    }
    fn matmul_dram_batched(
        &mut self,
        a: BufferId,
        b: BufferId,
        items: &[(Block, Block)],
        mkn: [usize; 3],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let fidelity = self.fidelity;
        self.matmul_dram_batched_at(a, b, items, mkn, fidelity)
    }
    fn matmul_dram_batched_layout(
        &mut self,
        a: BufferId,
        b: BufferId,
        items: &[(Block, Block)],
        mkn: [usize; 3],
        layout: BatchedLayout,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (route, fidelity, budget) = (self.route, self.fidelity, self.budget);
        if let Some(bp) = self.one_part(b) {
            return self.batched_heads(a, bp, items, mkn, fidelity, layout);
        }
        self.rep_op("float_matmul", |bf, s, m| {
            bf.matmul_batched(
                s,
                m.id(a)?,
                m.id(b)?,
                items,
                mkn,
                route,
                fidelity,
                budget,
                layout,
            )
        })
    }
    fn matmul_routed(
        &mut self,
        a: BufferId,
        b: BufferId,
        ids: BufferId,
        row_k: [usize; 2],
        block: usize,
        mode: tt_kernels::tensor::Routed,
        fidelity: Option<Fidelity>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let f = fidelity.unwrap_or(self.fidelity);
        if let Some(Placed::Experts(x)) = self.placed.get(&b).cloned() {
            return self.routed_by_expert(a, x, ids, row_k, block, mode, f);
        }
        self.rep_op("matmul_routed", |bf, s, m| {
            bf.matmul_routed(s, m.id(a)?, m.id(b)?, m.id(ids)?, row_k, block, mode, f)
        })
    }
    fn matmul_routed_many(
        &mut self,
        a: BufferId,
        bs: &[BufferId],
        ids: BufferId,
        row_k: [usize; 2],
        block: usize,
        mode: tt_kernels::tensor::Routed,
        fidelity: Option<Fidelity>,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let f = fidelity.unwrap_or(self.fidelity);
        let experts: Vec<Experts> = bs
            .iter()
            .filter_map(|b| match self.placed.get(b) {
                Some(Placed::Experts(x)) => Some(x.clone()),
                _ => None,
            })
            .collect();
        if experts.len() == bs.len() {
            return self.routed_by_expert_many(a, &experts, ids, row_k, block, mode, f);
        }
        // Weights not dealt by expert: each product its own op, as one alone.
        let mut out = Vec::with_capacity(bs.len());
        for &b in bs {
            match self.matmul_routed(a, b, ids, row_k, block, mode, Some(f)) {
                Ok(r) => out.push(r),
                Err(e) => {
                    for (i, _) in out {
                        self.free(i);
                    }
                    return Err(e);
                }
            }
        }
        Ok(out)
    }
    fn route_pages(
        &mut self,
        ids: BufferId,
        experts: usize,
        zeros: crate::Zeros,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        if zeros != crate::Zeros::Halves || experts % 2 != 0 {
            return Err(TtError::unsupported(format!(
                "tensor parallelism: a route table over {experts} experts not dealt by expert \
                 (their halves layout)"
            )));
        }
        // Each card's table of its own experts: ids local to its half (`E` = `held` a pick on
        // the other card), unused pages naming its zero block.
        let held = experts / 2;
        let local = self.local_ids(ids, held)?;
        let mut r: [Vec<(BufferId, [usize; 2])>; 2] = [Vec::new(), Vec::new()];
        for c in 0..2 {
            let s = self.mesh.card(c);
            match self.bufs[c].route_pages(
                s,
                local[c],
                held,
                tt_kernels::route::Unused::ZeroBlock,
                None,
            ) {
                Ok(p) => r[c] = p,
                Err(e) => {
                    if c == 1 {
                        for &(i, _) in &r[0] {
                            self.bufs[0].free(self.mesh.card(0), i);
                        }
                    }
                    return Err(e);
                }
            }
        }
        let made = intern(format!("the route table of each card's {held} experts"));
        let mut out = Vec::with_capacity(4);
        for (a, b) in r[0].iter().zip(&r[1]) {
            let id = self.name(Placed::Local(Local {
                ids: [a.0, b.0],
                made,
            }));
            out.push((id, a.1));
        }
        Ok(out)
    }
    fn sum_cards(&mut self, a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        let Some(Placed::Local(l)) = self.placed.get(&a).cloned() else {
            return Err(TtError::unsupported(
                "tensor parallelism: the cards' sum of a tensor that is not each card's own",
            ));
        };
        let t0 = self.bufs[0].operand(l.ids[0])?;
        let (m, n) = (t0.rows, t0.cols);
        if t0.elem != Elem::F32 {
            return Err(TtError::unsupported(format!(
                "tensor parallelism: the cards' sum of {:?} partials (F32 only)",
                t0.elem
            )));
        }
        // Each card's partial crosses as one run of its tiles: viewed as `[32, w]`
        // (`DramTensor::tiles_view`), copied into its block of a one-row destination the exchange
        // completes, then each card adds the two blocks, card 0's first
        // (`Session::halves_sum_as`: F32 on the SFPU, correctly rounded, so element by element
        // wherever a tile sits), the sum seen again as `[m, n]`. One exchange whatever `m`, its
        // descriptors the run's bytes'.
        let w = m.div_ceil(32) * n.div_ceil(32) * 32;
        let made = intern(format!("the cards' {m}x{n} partials"));
        let (id, whole) = self.destination(32, 2 * w, Elem::F32)?;
        let result = (|| -> Result<(BufferId, [usize; 2]), TtError> {
            for c in 0..2 {
                let src = self.bufs[c]
                    .operand(l.ids[c])?
                    .tiles_view(32, w)
                    .map_err(TtError::from)?;
                let into = whole[c].run_view(c * w, 32, w).map_err(TtError::from)?;
                self.mesh
                    .card(c)
                    .copy_into(&src, &into)
                    .map_err(TtError::from)?;
            }
            let ids = self.rep_ids(id)?;
            self.placed.insert(
                id,
                Placed::Pending(Pending {
                    ids,
                    cols: [vec![(0, w)], vec![(w, w)]],
                    made,
                }),
            );
            self.gather_for(id, "the cards' sum")?;
            let sums = self.each("the cards' sum", |bf, s, mp| {
                let t = bf.operand(mp.id(id)?)?;
                let sum = s
                    .halves_sum_as(&t, [0, w], w, Elem::F32)
                    .and_then(|sum| sum.into_tiles(m, n))
                    .map_err(TtError::from)?;
                Ok(bf.insert_any(sum))
            })?;
            self.rep(sums)
        })();
        // Its readers are issued; free again two exchanges on (module docs).
        self.free(id);
        result
    }
    fn matmul_grouped(
        &mut self,
        a: BufferId,
        b: BufferId,
        pid: BufferId,
        block: usize,
        mode: tt_kernels::tensor::Routed,
        fidelity: Option<Fidelity>,
        skip: Option<usize>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let f = fidelity.unwrap_or(self.fidelity);
        // Experts dealt by expert: each card's pages (and their ids, local to its
        // experts and its zero block) against its own half, a result local to each card; the
        // combine after the products sums the cards' halves.
        if let Some(Placed::Experts(x)) = self.placed.get(&b).cloned() {
            let dim = match mode {
                tt_kernels::tensor::Routed::Columns => 1,
                tt_kernels::tensor::Routed::Rows => 0,
            };
            let extent = if x.dim == 1 { x.cols } else { x.rows };
            if x.dim != dim || extent != 2 * (x.held + 1) * block * 32 {
                return Err(TtError::unsupported(format!(
                    "tensor parallelism: a grouped product ({mode:?}, blocks of {block} tiles) \
                     over experts dealt by expert along dimension {} ({} a card and a zero \
                     block, {extent} in all)",
                    x.dim, x.held
                )));
            }
            return self.local_op("matmul_grouped", |bf, s, m| {
                bf.matmul_grouped(s, m.id(a)?, x.ids[m.card], m.id(pid)?, block, mode, f, skip)
            });
        }
        if self.any_local(&[Some(a), Some(pid)]) {
            return self.local_op("matmul_grouped", |bf, s, m| {
                bf.matmul_grouped(s, m.id(a)?, m.id(b)?, m.id(pid)?, block, mode, f, skip)
            });
        }
        self.rep_op("matmul_grouped", |bf, s, m| {
            bf.matmul_grouped(s, m.id(a)?, m.id(b)?, m.id(pid)?, block, mode, f, skip)
        })
    }
    fn matmul_grouped_dense(
        &mut self,
        a: BufferId,
        b: BufferId,
        pid: BufferId,
        block: usize,
        mode: tt_kernels::tensor::Routed,
        fidelity: Option<Fidelity>,
        skip: Option<usize>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let f = fidelity.unwrap_or(self.fidelity);
        // Experts dealt by expert combine over the cards from tiles (`Engine::sum_cards`).
        if let Some(Placed::Experts(_)) = self.placed.get(&b) {
            return Err(TtError::unsupported(
                "tensor parallelism: a grouped product written as dense rows over experts dealt \
                 by expert (their combine sums the cards' tiles)"
                    .to_string(),
            ));
        }
        if self.any_local(&[Some(a), Some(pid)]) {
            return self.local_op("matmul_grouped_dense", |bf, s, m| {
                bf.matmul_grouped_dense(s, m.id(a)?, m.id(b)?, m.id(pid)?, block, mode, f, skip)
            });
        }
        self.rep_op("matmul_grouped_dense", |bf, s, m| {
            bf.matmul_grouped_dense(s, m.id(a)?, m.id(b)?, m.id(pid)?, block, mode, f, skip)
        })
    }
    fn moe_grouped_fused(
        &mut self,
        x: BufferId,
        page_rows: BufferId,
        wp: BufferId,
        gate: BufferId,
        up: BufferId,
        down: BufferId,
        pid: BufferId,
        block: usize,
        fidelity: Option<Fidelity>,
        h_bf16: bool,
        skip: Option<usize>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let f = fidelity.unwrap_or(self.fidelity);
        if matches!(self.placed.get(&gate), Some(Placed::Experts(_)))
            || matches!(self.placed.get(&up), Some(Placed::Experts(_)))
            || matches!(self.placed.get(&down), Some(Placed::Experts(_)))
        {
            return Err(TtError::unsupported(
                "tensor parallelism: fused grouped MoE over experts dealt by expert".to_string(),
            ));
        }
        if self.any_local(&[Some(x), Some(page_rows), Some(wp), Some(pid)]) {
            return self.local_op("moe_grouped_fused", |bf, s, m| {
                bf.moe_grouped_fused(
                    s,
                    m.id(x)?,
                    m.id(page_rows)?,
                    m.id(wp)?,
                    m.id(gate)?,
                    m.id(up)?,
                    m.id(down)?,
                    m.id(pid)?,
                    block,
                    f,
                    h_bf16,
                    skip,
                )
            });
        }
        self.rep_op("moe_grouped_fused", |bf, s, m| {
            bf.moe_grouped_fused(
                s,
                m.id(x)?,
                m.id(page_rows)?,
                m.id(wp)?,
                m.id(gate)?,
                m.id(up)?,
                m.id(down)?,
                m.id(pid)?,
                block,
                f,
                h_bf16,
                skip,
            )
        })
    }
    fn sum_norm_add(
        &mut self,
        ids: &[BufferId],
        eps: [f32; 2],
        then: Option<Elem>,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let local = self.any_local(&ids.iter().map(|&i| Some(i)).collect::<Vec<_>>());
        let r = self.each_with("sum_norm_add", None, local, |bf, s, m| {
            let ids: Vec<_> = ids.iter().map(|&i| m.id(i)).collect::<Result<_, _>>()?;
            bf.sum_norm_add(s, &ids, eps, then)
        })?;
        if r[0].len() != r[1].len() || r[0].iter().zip(&r[1]).any(|(a, b)| a.1 != b.1) {
            for (c, list) in r.into_iter().enumerate() {
                for (i, _) in list {
                    self.bufs[c].free(self.mesh.card(c), i);
                }
            }
            return Err(TtError::Device(
                "tensor parallelism: the cards made mismatched sum_norm_add outputs".into(),
            ));
        }
        let mut out = Vec::with_capacity(r[0].len());
        for (a, b) in r[0].iter().zip(&r[1]) {
            let id = if local {
                self.name(Placed::Local(Local {
                    ids: [a.0, b.0],
                    made: intern("sum_norm_add of each card's own".to_string()),
                }))
            } else {
                self.rep([*a, *b])?.0
            };
            out.push((id, a.1));
        }
        Ok(out)
    }
    fn hyper_write_norm(
        &mut self,
        x: BufferId,
        y: BufferId,
        w: BufferId,
        scale: BufferId,
        streams: usize,
        eps: f32,
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        let local = self.any_local(&[Some(x), Some(y), Some(w), Some(scale)]);
        let r = self.each_with("hyper_write_norm", None, local, |bf, s, m| {
            bf.hyper_write_norm(s, m.id(x)?, m.id(y)?, m.id(w)?, m.id(scale)?, streams, eps)
        })?;
        if r[0].len() != r[1].len() || r[0].iter().zip(&r[1]).any(|(a, b)| a.1 != b.1) {
            for (c, list) in r.into_iter().enumerate() {
                for (i, _) in list {
                    self.bufs[c].free(self.mesh.card(c), i);
                }
            }
            return Err(TtError::Device(
                "tensor parallelism: the cards made mismatched hyper_write_norm outputs".into(),
            ));
        }
        let mut out = Vec::with_capacity(r[0].len());
        for (a, b) in r[0].iter().zip(&r[1]) {
            let id = if local {
                self.name(Placed::Local(Local {
                    ids: [a.0, b.0],
                    made: intern("hyper_write_norm of each card's experts".to_string()),
                }))
            } else {
                self.rep([*a, *b])?.0
            };
            out.push((id, a.1));
        }
        Ok(out)
    }
    fn hyper_read_mix(
        &mut self,
        m_low: BufferId,
        w_up: BufferId,
        xn: BufferId,
        streams: usize,
        fidelity: Option<Fidelity>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let f = fidelity.unwrap_or(self.fidelity);
        if self.any_local(&[Some(m_low), Some(w_up), Some(xn)]) {
            return self.local_op("hyper_read_mix", |bf, s, m| {
                bf.hyper_read_mix(s, m.id(m_low)?, m.id(w_up)?, m.id(xn)?, streams, f)
            });
        }
        self.rep_op("hyper_read_mix", |bf, s, m| {
            bf.hyper_read_mix(s, m.id(m_low)?, m.id(w_up)?, m.id(xn)?, streams, f)
        })
    }
    fn select_dense(
        &mut self,
        slots: BufferId,
        table: [usize; 2],
        indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(slots), Some(indices)]) {
            return self.local_op("select_dense", |bf, s, m| {
                bf.select_dense(s, m.id(slots)?, table, m.id(indices)?)
            });
        }
        self.rep_op("select_dense", |bf, s, m| {
            bf.select_dense(s, m.id(slots)?, table, m.id(indices)?)
        })
    }
    fn combine_dense(
        &mut self,
        slots: BufferId,
        table: [usize; 2],
        picks: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(slots), Some(picks)]) {
            return self.local_op("combine_dense", |bf, s, m| {
                bf.combine_dense(s, m.id(slots)?, table, m.id(picks)?)
            });
        }
        self.rep_op("combine_dense", |bf, s, m| {
            bf.combine_dense(s, m.id(slots)?, table, m.id(picks)?)
        })
    }

    fn eltwise(
        &mut self,
        kind: u32,
        scalar: f32,
        a: BufferId,
        b: Option<BufferId>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a), b]) {
            return self.local_op("eltwise", |bf, s, m| {
                bf.eltwise(s, kind, scalar, m.id(a)?, m.opt(b)?)
            });
        }
        if let (tt_kernels::kind::ADD, Some(b)) = (kind, b) {
            if let Some(r) = self.halves_add(a, b, false)? {
                return Ok(r);
            }
        }
        self.row_op("eltwise", |bf, s, m| {
            bf.eltwise(s, kind, scalar, m.id(a)?, m.opt(b)?)
        })
    }
    fn eltwise_op(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a), b, c]) {
            return self.local_op("eltwise", |bf, s, m| {
                bf.eltwise_op(s, op, m.id(a)?, m.opt(b)?, m.opt(c)?)
            });
        }
        if let (tt_kernels::kind::ADD, Some(b), None) = (op.kind, b, c) {
            if let Some(r) = self.halves_add(a, b, false)? {
                return Ok(r);
            }
        }
        if let Some(r) = self.split_whole(op, a, b, c, false)? {
            return Ok(r);
        }
        self.rows_sum_refused(op.kind, &[Some(a), b, c])?;
        self.row_op("eltwise", |bf, s, m| {
            bf.eltwise_op(s, op, m.id(a)?, m.opt(b)?, m.opt(c)?)
        })
    }
    fn eltwise_blocks(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BlockArg,
        b: Option<BlockArg>,
        c: Option<BlockArg>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a.id), b.map(|x| x.id), c.map(|x| x.id)]) {
            return self.local_op("eltwise", |bf, s, m| {
                bf.eltwise_blocks(s, op, m.blk(a)?, m.oblk(b)?, m.oblk(c)?)
            });
        }
        if let (tt_kernels::kind::ADD, Some(b), None) = (op.kind, b, c) {
            if let Some(r) = self.halves_add_blocks(a, b, false)? {
                return Ok(r);
            }
        }
        // F32 operands split alike stay split (the reference route's `silu * up`, `down`'s `K`
        // halves in the Megatron layout), as `eltwise_blocks_as`'s do.
        if let Some(r) = self.split_eltwise(op, a, b, c, false)? {
            return Ok(r);
        }
        self.rows_sum_refused(op.kind, &[Some(a.id), b.map(|x| x.id), c.map(|x| x.id)])?;
        let whole_rows = self.rows_whole(&[Some(a), b, c]);
        let run = |bf: &mut DramBuffers, s: &mut Session<T>, m: &Map<'_>| {
            bf.eltwise_blocks(s, op, m.blk(a)?, m.oblk(b)?, m.oblk(c)?)
        };
        match whole_rows {
            true => self.row_op("eltwise", run),
            false => self.rep_op("eltwise", run),
        }
    }
    fn eltwise_op_as(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a), b, c]) {
            return self.local_op("eltwise", |bf, s, m| {
                bf.eltwise_op_as(
                    s,
                    op,
                    m.id(a)?,
                    m.opt(b)?,
                    m.opt(c)?,
                    bf16.then_some(Elem::BF16),
                )
            });
        }
        if let (tt_kernels::kind::ADD, Some(b), None) = (op.kind, b, c) {
            if let Some(r) = self.halves_add(a, b, bf16)? {
                return Ok(r);
            }
        }
        if let Some(r) = self.split_whole(op, a, b, c, bf16)? {
            return Ok(r);
        }
        self.rows_sum_refused(op.kind, &[Some(a), b, c])?;
        self.row_op("eltwise", |bf, s, m| {
            bf.eltwise_op_as(
                s,
                op,
                m.id(a)?,
                m.opt(b)?,
                m.opt(c)?,
                bf16.then_some(Elem::BF16),
            )
        })
    }
    fn eltwise_blocks_as(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BlockArg,
        b: Option<BlockArg>,
        c: Option<BlockArg>,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a.id), b.map(|x| x.id), c.map(|x| x.id)]) {
            return self.local_op("eltwise", |bf, s, m| {
                bf.eltwise_blocks_as(
                    s,
                    op,
                    m.blk(a)?,
                    m.oblk(b)?,
                    m.oblk(c)?,
                    bf16.then_some(Elem::BF16),
                )
            });
        }
        if let (tt_kernels::kind::ADD, Some(b), None) = (op.kind, b, c) {
            if let Some(r) = self.halves_add_blocks(a, b, bf16)? {
                return Ok(r);
            }
        }
        if let Some(r) = self.split_eltwise(op, a, b, c, bf16)? {
            return Ok(r);
        }
        self.rows_sum_refused(op.kind, &[Some(a.id), b.map(|x| x.id), c.map(|x| x.id)])?;
        let whole_rows = self.rows_whole(&[Some(a), b, c]);
        let run = |bf: &mut DramBuffers, s: &mut Session<T>, m: &Map<'_>| {
            bf.eltwise_blocks_as(
                s,
                op,
                m.blk(a)?,
                m.oblk(b)?,
                m.oblk(c)?,
                bf16.then_some(Elem::BF16),
            )
        };
        match whole_rows {
            true => self.row_op("eltwise", run),
            false => self.rep_op("eltwise", run),
        }
    }
    fn rope_blocks(
        &mut self,
        x: BlockArg,
        cos: BlockArg,
        sin: BlockArg,
        head: usize,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Some(r) = self.split_rope(x, cos, sin, head, bf16)? {
            return Ok(r);
        }
        self.rep_op("rope", |bf, s, m| {
            bf.rope_blocks(s, m.blk(x)?, m.blk(cos)?, m.blk(sin)?, head, bf16)
        })
    }
    fn pow(&mut self, x: BufferId, y: PowArg) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("pow", |bf, s, m| bf.pow(s, m.id(x)?, m.pow(y)?))
    }
    fn sum_rows(&mut self, a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("sum", |bf, s, m| bf.sum_rows(s, m.id(a)?))
    }
    fn reduce(
        &mut self,
        a: BufferId,
        op: tt_kernels::sfpu::reduce::ReduceOp,
        axis: tt_kernels::sfpu::reduce::Axis,
        then: tt_kernels::tensor::ReduceThen,
        reorder: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let run = |bf: &mut DramBuffers, s: &mut Session<T>, m: &Map<'_>| {
            bf.reduce(s, m.id(a)?, op, axis, then, reorder)
        };
        // Along a row only: a reduction over rows would mix the cards' rows.
        match axis {
            tt_kernels::sfpu::reduce::Axis::Cols => self.row_op("reduce", run),
            tt_kernels::sfpu::reduce::Axis::Rows => self.rep_op("reduce", run),
        }
    }
    fn rms(&mut self, a: BufferId, eps: f32) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("rms", |bf, s, m| bf.rms(s, m.id(a)?, eps))
    }
    fn l2_clip(
        &mut self,
        a: BufferId,
        eps: f32,
        scale: f32,
        cap: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("l2_clip", |bf, s, m| {
            bf.l2_clip(s, m.id(a)?, eps, scale, cap)
        })
    }
    fn causal_conv(
        &mut self,
        x: BufferId,
        x_cols: Option<tt_kernels::causal_conv::Cols>,
        state: BufferId,
        taps: BufferId,
        dilation: usize,
        epilogue: tt_kernels::causal_conv::Epilogue,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("causal_conv", |bf, s, m| {
            bf.causal_conv(
                s,
                m.id(x)?,
                x_cols,
                m.id(state)?,
                m.id(taps)?,
                dilation,
                epilogue,
            )
        })
    }
    fn conv_carry(
        &mut self,
        x: BufferId,
        x_cols: Option<tt_kernels::causal_conv::Cols>,
        state: BufferId,
        index: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("conv_carry", |bf, s, m| {
            bf.conv_carry(s, m.id(x)?, x_cols, m.id(state)?, m.id(index)?)
        })
    }
    fn softmax_rows(
        &mut self,
        x: BufferId,
        mask: BufferId,
        scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if matches!(self.placed.get(&x), Some(Placed::Rows(_))) {
            return self.softmax_heads(x, mask, scale);
        }
        self.rep_op("softmax", |bf, s, m| {
            bf.softmax_rows(s, m.id(x)?, m.id(mask)?, scale)
        })
    }
    fn softmax_short(
        &mut self,
        x: BufferId,
        scale: Option<f32>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // Row by row, as the reductions over columns it is made of: each card its rows, or the
        // whole tensor on every card.
        self.row_op("softmax_short", |bf, s, m| {
            bf.softmax_short(s, m.id(x)?, scale)
        })
    }
    fn pick_normalize(
        &mut self,
        x: BufferId,
        ids: BufferId,
        eps: Option<f32>,
        scale: Option<f32>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // Replicated, as the pick it begins with.
        self.rep_op("pick_normalize", |bf, s, m| {
            bf.pick_normalize(s, m.id(x)?, m.id(ids)?, eps, scale)
        })
    }
    fn top_k_pick_normalize(
        &mut self,
        select: BufferId,
        source: BufferId,
        k: usize,
        eps: Option<f32>,
        scale: Option<f32>,
    ) -> Result<[(BufferId, [usize; 2]); 2], TtError> {
        // Replicated, as the top-k and the pick it joins.
        let [a, b] = self.each("top_k_pick_normalize", |bf, s, m| {
            bf.top_k_pick_normalize(s, m.id(select)?, m.id(source)?, k, eps, scale)
        })?;
        Ok([self.rep([a[0], b[0]])?, self.rep([a[1], b[1]])?])
    }
    fn sum_products(
        &mut self,
        w: BufferId,
        x: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // Replicated, as a router's matrix and its token are.
        self.rep_op("sum_products", |bf, s, m| {
            bf.sum_products(s, m.id(w)?, m.id(x)?)
        })
    }
    fn rms_norm(
        &mut self,
        a: BufferId,
        gamma: Option<BufferId>,
        eps: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("rms_norm", |bf, s, m| {
            bf.rms_norm(s, m.id(a)?, m.opt(gamma)?, eps)
        })
    }
    fn rms_norm_as(
        &mut self,
        a: BufferId,
        gamma: Option<BufferId>,
        eps: f32,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let out = if bf16 { Elem::BF16 } else { Elem::F32 };
        self.rep_op("rms_norm", |bf, s, m| {
            bf.rms_norm_as(s, m.id(a)?, m.opt(gamma)?, eps, out)
        })
    }
    fn rms_norm_grouped(
        &mut self,
        a: BufferId,
        gamma: Option<BufferId>,
        group: usize,
        eps: f32,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let out = if bf16 { Elem::BF16 } else { Elem::F32 };
        self.rep_op("rms_norm_grouped", |bf, s, m| {
            bf.rms_norm_grouped(s, m.id(a)?, m.opt(gamma)?, group, eps, out)
        })
    }
    fn rms_norm_blocks(
        &mut self,
        src: BufferId,
        rows: usize,
        width: usize,
        at: Vec<[usize; 2]>,
        gamma: Option<BufferId>,
        eps: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("rms_norm_blocks", |bf, s, m| {
            bf.rms_norm_blocks(s, m.id(src)?, rows, width, &at, m.opt(gamma)?, eps)
        })
    }
    fn argmax_row(&mut self, a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Some(r) = self.split_argmax(a)? {
            return Ok(r);
        }
        self.rep_op("argmax", |bf, s, m| bf.argmax_row(s, m.id(a)?))
    }
    fn top_k_ids(&mut self, a: BufferId, k: usize) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("top_k", |bf, s, m| bf.top_k_ids(s, m.id(a)?, k))
    }
    fn top_k_pairs(
        &mut self,
        a: BufferId,
        of_pairs: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("top_k", |bf, s, m| bf.top_k_pairs(s, m.id(a)?, of_pairs))
    }
    fn leave_out(
        &mut self,
        a: BufferId,
        limits: BufferId,
        k: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("leave_out", |bf, s, m| {
            bf.leave_out(s, m.id(a)?, m.id(limits)?, k)
        })
    }
    fn wide_top_k_ids(
        &mut self,
        a: BufferId,
        limits: BufferId,
        k: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("wide_top_k_ids", |bf, s, m| {
            bf.wide_top_k_ids(s, m.id(a)?, m.id(limits)?, k)
        })
    }
    fn scan(
        &mut self,
        a: BufferId,
        op: tt_kernels::sfpu::scan::ScanOp,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("scan", |bf, s, m| bf.scan(s, m.id(a)?, op))
    }
    fn slice_rows(
        &mut self,
        a: BufferId,
        first: usize,
        rows: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("slice", |bf, _, m| bf.slice_rows(m.id(a)?, first, rows))
    }
    fn delta_blocks(
        &mut self,
        operands: [BufferId; 8],
        in_place: bool,
        items: &[tt_kernels::delta_blocks::Item],
        out: [usize; 2],
        dims: [usize; 2],
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        // Replicated, as the delta rule's token op: each card its own copy of every head.
        if in_place && !matches!(self.placed.get(&operands[0]), Some(Placed::Rep(_))) {
            return Err(TtError::unsupported(
                "tensor parallelism: a delta rule's state written in place that is not replicated",
            ));
        }
        let (route, fidelity, budget) = (self.route, self.fidelity, self.budget);
        let [a, b] = self.each("delta_blocks", |bf, s, m| {
            let ops = [
                m.id(operands[0])?,
                m.id(operands[1])?,
                m.id(operands[2])?,
                m.id(operands[3])?,
                m.id(operands[4])?,
                m.id(operands[5])?,
                m.id(operands[6])?,
                m.id(operands[7])?,
            ];
            bf.delta_blocks(s, ops, in_place, items, out, dims, route, fidelity, budget)
        })?;
        let mut made = vec![self.rep([a[0], b[0]])?];
        if !in_place {
            made.push(self.rep([a[1], b[1]])?);
        }
        Ok(made)
    }
    fn delta_blocks_raw(
        &mut self,
        operands: [BufferId; 6],
        in_place: bool,
        dims: [usize; 4],
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        if in_place && !matches!(self.placed.get(&operands[0]), Some(Placed::Rep(_))) {
            return Err(TtError::unsupported(
                "tensor parallelism: a raw delta rule's state written in place that is not replicated",
            ));
        }
        let (route, fidelity, budget) = (self.route, self.fidelity, self.budget);
        let [a, b] = self.each("delta_blocks_raw", |bf, s, m| {
            let ops = [
                m.id(operands[0])?,
                m.id(operands[1])?,
                m.id(operands[2])?,
                m.id(operands[3])?,
                m.id(operands[4])?,
                m.id(operands[5])?,
            ];
            bf.delta_blocks_raw(s, ops, in_place, dims, route, fidelity, budget)
        })?;
        let mut made = vec![self.rep([a[0], b[0]])?];
        if !in_place {
            made.push(self.rep([a[1], b[1]])?);
        }
        Ok(made)
    }
    fn delta_rule(
        &mut self,
        operands: [BufferId; 6],
        in_place: bool,
        items: &[tt_kernels::delta_rule::Item],
        out: [usize; 2],
        dims: [usize; 2],
    ) -> Result<Vec<(BufferId, [usize; 2])>, TtError> {
        // Replicated, as the recurrent layers are: each card its own copy of every head. A state
        // written in place must be replicated too; one placed in parts is refused.
        if in_place && !matches!(self.placed.get(&operands[0]), Some(Placed::Rep(_))) {
            return Err(TtError::unsupported(
                "tensor parallelism: a delta rule's state written in place that is not replicated",
            ));
        }
        let (route, fidelity, budget) = (self.route, self.fidelity, self.budget);
        let [a, b] = self.each("delta_rule", |bf, s, m| {
            let ops = [
                m.id(operands[0])?,
                m.id(operands[1])?,
                m.id(operands[2])?,
                m.id(operands[3])?,
                m.id(operands[4])?,
                m.id(operands[5])?,
            ];
            bf.delta_rule(s, ops, in_place, items, out, dims, route, fidelity, budget)
        })?;
        let mut made = vec![self.rep([a[0], b[0]])?];
        if !in_place {
            made.push(self.rep([a[1], b[1]])?);
        }
        Ok(made)
    }
    fn attention_rows(
        &mut self,
        buffers: [BufferId; 4],
        items: &[tt_kernels::attention::Item],
        place: tt_kernels::attention::Placement,
        dims: [usize; 4],
        scale: f32,
        sinks: Option<[BufferId; 2]>,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let (route, fidelity, budget) = (self.route, self.fidelity, self.budget);
        if let (Some(kp), Some(vp)) = (self.one_part(buffers[1]), self.one_part(buffers[2])) {
            return self.attention_heads(
                buffers,
                kp,
                vp,
                items,
                place,
                dims,
                scale,
                sinks.is_some(),
            );
        }
        self.rep_op("attention", |bf, s, m| {
            let b = [
                m.id(buffers[0])?,
                m.id(buffers[1])?,
                m.id(buffers[2])?,
                m.id(buffers[3])?,
            ];
            let k = match sinks {
                Some([x, y]) => Some([m.id(x)?, m.id(y)?]),
                None => None,
            };
            bf.attention_rows(s, b, items, place, dims, scale, route, fidelity, budget, k)
        })
    }
    fn attention_chosen(
        &mut self,
        buffers: [BufferId; 5],
        shape: tt_kernels::chosen_attention::Shape,
        t: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // Replicated, as the online attention is.
        let (fidelity, budget) = (self.fidelity, self.budget);
        self.rep_op("chosen attention", |bf, s, m| {
            let mut b = buffers;
            for x in &mut b {
                *x = m.id(*x)?;
            }
            bf.attention_chosen(s, b, shape, t, fidelity, budget)
        })
    }
    fn write_blocks(
        &mut self,
        buffers: [BufferId; 3],
        heads: &[[usize; 2]],
        d: usize,
        into: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let mut write = |bf: &mut DramBuffers, s: &mut Session<T>, m: &Map<'_>| {
            let mut b = buffers;
            for x in &mut b {
                *x = m.id(*x)?;
            }
            bf.write_blocks(s, b, heads, d, into)
        };
        if into {
            let [(_, dims), _] = self.each("a cache's write", &mut write)?;
            return Ok((buffers[0], dims));
        }
        self.rep_op("a cache's write", write)
    }
    fn take_blocks(
        &mut self,
        cache: BufferId,
        ids: BufferId,
        d: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("a cache's blocks", |bf, s, m| {
            bf.take_blocks(s, m.id(cache)?, m.id(ids)?, d)
        })
    }
    fn attention_bounded(
        &mut self,
        q: BufferId,
        segments: &[crate::server::BoundedSegment],
        chains: &[tt_kernels::attention_bounded::Chain],
        dims: [usize; 3],
        out: [usize; 2],
        scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // Replicated, as the attention it is (each card holds the whole cache).
        let (fidelity, budget) = (self.fidelity, self.budget);
        self.rep_op("bounded attention", |bf, s, m| {
            let q = m.id(q)?;
            let segments = segments
                .iter()
                .map(|&(k, v, bias)| {
                    let bias = bias
                        .map(|(b, by)| Ok::<_, TtError>((m.id(b)?, by)))
                        .transpose()?;
                    Ok((m.id(k)?, m.id(v)?, bias))
                })
                .collect::<Result<Vec<_>, TtError>>()?;
            bf.attention_bounded(s, q, &segments, chains, dims, out, scale, fidelity, budget)
        })
    }
    fn attention_online(
        &mut self,
        buffers: [BufferId; 4],
        chains: &[tt_kernels::attention::OnlineChain],
        dims: [usize; 3],
        rows: usize,
        scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // Replicated, as the attention it is (each card holds the whole cache).
        let (fidelity, budget) = (self.fidelity, self.budget);
        self.rep_op("online attention", |bf, s, m| {
            let mut b = [buffers[0]; 4];
            for (x, &id) in b.iter_mut().zip(&buffers) {
                *x = m.id(id)?;
            }
            bf.attention_online(s, b, chains, dims, rows, scale, fidelity, budget)
        })
    }
    fn attention_partials(
        &mut self,
        buffers: [BufferId; 5],
        items: &[tt_kernels::attention::BlockItem],
        index: Option<(BufferId, usize)>,
        dims: [usize; 4],
        layout: [usize; 2],
        rows: usize,
        scale: f32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // Replicated, as the attention it is part of (each card holds the whole cache).
        let (fidelity, budget) = (self.fidelity, self.budget);
        self.rep_op("attention partials", |bf, s, m| {
            let mut b = [buffers[0]; 5];
            for (x, &id) in b.iter_mut().zip(&buffers) {
                *x = m.id(id)?;
            }
            let ix = match index {
                Some((id, bound)) => Some((m.id(id)?, bound)),
                None => None,
            };
            bf.attention_partials(s, b, items, ix, dims, layout, rows, scale, fidelity, budget)
        })
    }
    fn copy_blocks(
        &mut self,
        a: BufferId,
        moves: &[BlockMove],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a)]) {
            return self.local_op("copy", |bf, s, m| bf.copy_blocks(s, m.id(a)?, moves, dims));
        }
        if let Some(r) = self.split_copy(a, moves, dims)? {
            return Ok(r);
        }
        self.rep_op("copy", |bf, s, m| bf.copy_blocks(s, m.id(a)?, moves, dims))
    }
    fn repack(
        &mut self,
        a: BufferId,
        sources: &[[usize; 2]],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a)]) {
            return self.local_op("repack", |bf, s, m| bf.repack(s, m.id(a)?, sources, dims));
        }
        self.rep_op("repack", |bf, s, m| bf.repack(s, m.id(a)?, sources, dims))
    }
    fn zeros_dram(
        &mut self,
        dims: [usize; 2],
        elem: Elem,
        bf16: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("zeros", |bf, s, _| bf.zeros(s, dims, elem, bf16))
    }
    fn gather_indexed(
        &mut self,
        input: BufferId,
        indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("gather", |bf, s, m| {
            bf.gather_indexed(s, m.id(input)?, m.id(indices)?)
        })
    }
    fn select_rows(
        &mut self,
        table: BufferId,
        indices: BufferId,
        block: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        // Indices local to each card (grouped pages, each card's own experts' tokens): each
        // card's rows of the table, a result local to each card.
        if self.any_local(&[Some(table), Some(indices)]) {
            return self.local_op("select", |bf, s, m| {
                bf.select_rows(s, m.id(table)?, m.id(indices)?, block)
            });
        }
        self.rep_op("select", |bf, s, m| {
            bf.select_rows(s, m.id(table)?, m.id(indices)?, block)
        })
    }
    fn select_taps(
        &mut self,
        table: BufferId,
        indices: BufferId,
        zero_row: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("select", |bf, s, m| {
            bf.select_taps(s, m.id(table)?, m.id(indices)?, zero_row)
        })
    }
    fn repack_many(
        &mut self,
        inputs: &[BufferId],
        sources: &[(usize, [usize; 2])],
        dims: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&inputs.iter().copied().map(Some).collect::<Vec<_>>()) {
            return self.local_op("repack", |bf, s, m| {
                bf.repack_many(s, &m.ids(inputs)?, sources, dims)
            });
        }
        self.rep_op("repack", |bf, s, m| {
            bf.repack_many(s, &m.ids(inputs)?, sources, dims)
        })
    }
    fn fold_row(
        &mut self,
        a: BufferId,
        dims: [usize; 2],
        fill: u32,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a)]) {
            return self.local_op("fold_row", |bf, s, m| bf.fold_row(s, m.id(a)?, dims, fill));
        }
        self.rep_op("fold_row", |bf, s, m| bf.fold_row(s, m.id(a)?, dims, fill))
    }
    fn spread_cols(&mut self, a: BufferId) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a)]) {
            return self.local_op("spread_cols", |bf, s, m| bf.spread_cols(s, m.id(a)?));
        }
        self.rep_op("spread_cols", |bf, s, m| bf.spread_cols(s, m.id(a)?))
    }
    fn eltwise_spread(
        &mut self,
        op: tt_kernels::tensor::Eltwise,
        a: BufferId,
        b: Option<BufferId>,
        c: Option<BufferId>,
        spread: [usize; 2],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        let run = move |bf: &mut DramBuffers, s: &mut Session<T>, m: &Map<'_>| {
            bf.eltwise_spread(s, op, m.id(a)?, m.opt(b)?, m.opt(c)?, spread)
        };
        match self.any_local(&[Some(a), b, c]) {
            true => self.local_op("eltwise", run),
            false => self.rep_op("eltwise", run),
        }
    }
    fn split_row(
        &mut self,
        a: BufferId,
        split: tt_kernels::tensor::RowSplit,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a)]) {
            return self.local_op("split_row", |bf, s, m| bf.split_row(s, m.id(a)?, split));
        }
        self.rep_op("split_row", |bf, s, m| bf.split_row(s, m.id(a)?, split))
    }
    fn read_view(
        &mut self,
        a: BufferId,
        first_col: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if self.any_local(&[Some(a)]) {
            return self.local_op("read_view", |bf, _, m| {
                bf.read_view(m.id(a)?, first_col, rows, cols)
            });
        }
        self.rep_op("read_view", |bf, _, m| {
            bf.read_view(m.id(a)?, first_col, rows, cols)
        })
    }
    fn gather_rows(
        &mut self,
        sources: &[BufferId],
        rows: &[(usize, usize)],
        cols: usize,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("gather", |bf, s, m| {
            bf.gather_rows(s, &m.ids(sources)?, rows, cols)
        })
    }
    fn rows_add(
        &mut self,
        t: BufferId,
        indices: &[usize],
        value: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("rows_add", |bf, s, m| {
            bf.rows_add(s, m.id(t)?, indices, m.id(value)?)
        })
    }
    fn select_add_rows(
        &mut self,
        t: BufferId,
        indices: BufferId,
        value: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("select_add", |bf, s, m| {
            bf.select_add_rows(s, m.id(t)?, m.id(indices)?, m.id(value)?)
        })
    }
    fn pick_columns(
        &mut self,
        input: BufferId,
        indices: BufferId,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("pick", |bf, s, m| {
            bf.pick_columns(s, m.id(input)?, m.id(indices)?)
        })
    }
    fn assign_rows(
        &mut self,
        t: BufferId,
        value: BufferId,
        rows: &[(usize, usize)],
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("assign", |bf, s, m| {
            bf.assign_rows(s, m.id(t)?, m.id(value)?, rows)
        })
    }
    fn scatter_rows(
        &mut self,
        table: BufferId,
        indices: BufferId,
        values: BufferId,
        column: bool,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        if let Some(parts) = self.one_part(table) {
            let whole = match self.placed.get(&values) {
                Some(Placed::Rep(ids)) | Some(Placed::Pending(Pending { ids, .. })) => {
                    let t = self.bufs[0].operand(ids[0])?;
                    [t.rows, t.cols]
                }
                _ => {
                    let ids = self.rep_ids_mapped(values, "scatter")?;
                    let t = self.bufs[0].operand(ids[0])?;
                    [t.rows, t.cols]
                }
            };
            let block = BlockArg {
                id: values,
                at: [0, 0],
                dims: whole,
            };
            let made = self.write_heads(table, parts, indices, block, column, false)?;
            return Ok(made.expect("a copy"));
        }
        self.rep_op("scatter", |bf, s, m| {
            bf.scatter_rows(s, m.id(table)?, m.id(indices)?, m.id(values)?, column)
        })
    }
    fn capture_failed(&mut self) -> bool {
        (0..2).any(|c| self.mesh.card(c).capture_failed())
    }
    fn scatter_rows_into(
        &mut self,
        table: BufferId,
        indices: BufferId,
        values: BlockArg,
        column: bool,
    ) -> Result<(), TtError> {
        if let Some(parts) = self.one_part(table) {
            self.write_heads(table, parts, indices, values, column, true)?;
            return Ok(());
        }
        self.each("scatter", |bf, s, m| {
            bf.scatter_rows_into(s, m.id(table)?, m.id(indices)?, m.blk(values)?, column)
        })?;
        Ok(())
    }
    fn scatter_row_segments_into(
        &mut self,
        table: BufferId,
        indices: BufferId,
        values: BlockArg,
    ) -> Result<(), TtError> {
        // A state placed by heads: each card its part's segments (whole ones), from values held
        // whole on both cards.
        if let Some(parts) = self.one_part(table) {
            let what = "a segment write of a state placed by heads";
            let [g, width] = values.dims;
            let idx = self.rep_ids_mapped(indices, what)?;
            let ids = self.rep_ids_mapped(values.id, what)?;
            for (c, p) in parts.iter().enumerate() {
                if width == 0
                    || p.col0 % width != 0
                    || p.cols % width != 0
                    || p.col0 + p.cols > g * width
                {
                    return Err(TtError::unsupported(format!(
                        "tensor parallelism: a part of columns {}..{} is not whole segments of {width}",
                        p.col0,
                        p.col0 + p.cols
                    )));
                }
                if p.cols == 0 {
                    continue;
                }
                let tv = self.bufs[c].operand(ids[c])?;
                let ti = self.bufs[c].get(idx[c])?.clone();
                let part = self.bufs[c].operand(p.id)?;
                let block = BlockOperand {
                    tensor: &tv,
                    at: [values.at[0] + p.col0 / width, values.at[1]],
                    dims: [p.cols / width, width],
                };
                self.mesh
                    .card(c)
                    .scatter_row_segments_into(&part, &ti, block)
                    .map_err(TtError::from)?;
            }
            return Ok(());
        }
        self.each("scatter", |bf, s, m| {
            bf.scatter_row_segments_into(s, m.id(table)?, m.id(indices)?, m.blk(values)?)
        })?;
        Ok(())
    }
    fn write_row_runs(
        &mut self,
        table: BufferId,
        src: BufferId,
        runs: &[(usize, usize, usize)],
    ) -> Result<(), TtError> {
        // A replicated state only (a short convolution's): each card writes its own copy. One
        // placed in parts is refused before anything runs, and its caller composes.
        if !matches!(self.placed.get(&table), Some(Placed::Rep(_))) {
            return Err(TtError::unsupported(
                "tensor parallelism: row runs written into a state that is not replicated",
            ));
        }
        self.each("row runs", |bf, s, m| {
            bf.write_row_runs(s, m.id(table)?, m.id(src)?, runs)
        })?;
        Ok(())
    }
    fn copy_into(&mut self, src: BufferId, dst: BufferId) -> Result<(), TtError> {
        // A state placed by heads written back over one placed alike: each card its part.
        if let (Some(sp), Some(dp)) = (self.one_part(src), self.one_part(dst)) {
            if (0..2).any(|c| (sp[c].col0, sp[c].cols) != (dp[c].col0, dp[c].cols)) {
                return Err(TtError::unsupported(
                    "tensor parallelism: a copy between tensors placed by heads differently",
                ));
            }
            for c in 0..2 {
                self.bufs[c].copy_into(self.mesh.card(c), sp[c].id, dp[c].id)?;
            }
            return Ok(());
        }
        self.each("copy", |bf, s, m| bf.copy_into(s, m.id(src)?, m.id(dst)?))?;
        Ok(())
    }
    fn sort_planes(
        &mut self,
        a: BufferId,
        spec: tt_kernels::sfpu::sort::Spec,
    ) -> Result<SortedBuffers, TtError> {
        let [r0, r1] = self.each("sort", |bf, s, m| bf.sort_planes(s, m.id(a)?, spec))?;
        let keys = self.rep([r0.keys, r1.keys])?;
        let indices = match (r0.indices, r1.indices) {
            (Some(x), Some(y)) => Some(self.rep([x, y])?),
            _ => None,
        };
        Ok(SortedBuffers { keys, indices })
    }
    fn random_dram(
        &mut self,
        dims: [usize; 2],
        draw: crate::random::Draw,
        base: u64,
    ) -> Result<(BufferId, [usize; 2]), TtError> {
        self.rep_op("random", |bf, s, _| bf.random(s, dims, draw, base))
    }

    fn device_traffic(&mut self) -> Option<tt_device::Traffic> {
        Some(self.mesh.card(0).device().traffic())
    }
    fn set_op_label(&mut self, label: &'static str) {
        for c in 0..2 {
            self.mesh.card(c).set_op_label(label);
        }
    }
    fn set_op_section(&mut self, section: &'static str) {
        for c in 0..2 {
            self.mesh.card(c).set_op_section(section);
        }
    }
    fn gddr_free_bytes(&mut self) -> Result<(u64, u64), TtError> {
        self.mesh.card(0).sync().map_err(TtError::from)?;
        self.mesh
            .card(0)
            .dram_free_bytes_by_channel()
            .ok_or_else(|| TtError::Device("no GDDR attached".into()))
    }
    fn set_capture_reuse(&mut self, on: bool) -> Result<bool, TtError> {
        let was = self.mesh.card(0).capture_reuse();
        for c in 0..2 {
            self.mesh.card(c).set_capture_reuse(on);
        }
        Ok(was)
    }

    fn set_count_trace_bytes(&mut self, on: bool) -> Result<(), TtError> {
        for c in 0..2 {
            self.mesh.card(c).set_count_trace_bytes(on);
        }
        Ok(())
    }
    /// Each card plans its own captures (`Mesh::begin_trace_planning`): a plan per card, the
    /// tensors the exchanges move kept in GDDR.
    fn set_residency(&mut self, bytes: u64) -> Result<(), TtError> {
        for c in 0..2 {
            self.mesh.card(c).set_residency(bytes);
        }
        Ok(())
    }
    fn set_l1_region(&mut self, bytes: u64) -> Result<(), TtError> {
        for c in 0..2 {
            self.mesh.card(c).set_l1_region(bytes);
        }
        Ok(())
    }
    fn clear_unprotected_programs(&mut self) -> Result<(), TtError> {
        for c in 0..2 {
            self.mesh.card(c).clear_unprotected_programs()?;
        }
        Ok(())
    }
    fn clear_scattered_programs(&mut self) -> Result<bool, TtError> {
        let mut any = false;
        for c in 0..2 {
            any |= self.mesh.card(c).clear_scattered_programs()?;
        }
        Ok(any)
    }
    fn set_scratch_sharing(&mut self, on: bool) {
        for c in 0..2 {
            self.mesh.card(c).set_scratch_sharing(on);
        }
    }
    fn keep_past_capture(&mut self, on: bool) {
        for c in 0..2 {
            self.mesh.card(c).keep_past_capture(on);
        }
    }
    fn set_spread_capture(&mut self, on: bool) -> Result<(), TtError> {
        for c in 0..2 {
            self.mesh.card(c).set_spread_capture(on);
        }
        Ok(())
    }
    fn probe_captures(&mut self) -> Result<u64, TtError> {
        Ok(self.mesh.card(0).probe_captures())
    }
    fn probe_nc_waits(&mut self) -> Result<Vec<[u32; 8]>, TtError> {
        Ok(self.mesh.card(0).probe_nc_waits()?)
    }
    fn probe_restored_bytes(&mut self) -> Result<(u64, u64), TtError> {
        let s = self.mesh.card(0);
        Ok((s.restored_bytes(), s.mover_restored_bytes()))
    }
    fn host_stage_times(&mut self) -> Result<Vec<(String, f64, u64, u64)>, TtError> {
        Ok(self
            .mesh
            .card(0)
            .host_times()
            .stages
            .iter()
            .map(|(stage, t)| {
                (
                    format!("{stage:?}"),
                    t.time.as_secs_f64() * 1e3,
                    t.count,
                    t.traffic.write_calls,
                )
            })
            .collect())
    }
    fn trace_footprint(
        &mut self,
        trace: u64,
    ) -> Result<Vec<Option<tt_kernels::trace::UnitFootprint>>, TtError> {
        let t = self
            .traces
            .get(&trace)
            .ok_or_else(|| TtError::Device(format!("no trace {trace}")))?;
        let id = t.traces()[0];
        self.mesh.card(0).trace_footprint(id).map_err(TtError::from)
    }

    fn begin_trace(&mut self) -> Result<(), TtError> {
        self.begin_mesh_trace(Begin::Plain).map(|_| ())
    }
    fn begin_trace_planning(&mut self) -> Result<(), TtError> {
        self.begin_mesh_trace(Begin::Planning).map(|_| ())
    }
    fn begin_trace_planned(&mut self, key: u64) -> Result<bool, TtError> {
        if !self.mesh.has_pending_plan() {
            return Ok(false);
        }
        self.begin_mesh_trace(Begin::Planned(key))
    }
    fn keep_plan_as(&mut self, key: u64, name: &str) -> Result<(), TtError> {
        self.mesh.keep_plan_as(key, name);
        Ok(())
    }
    fn begin_trace_cached(&mut self, key: u64) -> Result<bool, TtError> {
        if !self.mesh.has_plan(key) {
            return Ok(false);
        }
        self.begin_mesh_trace(Begin::Cached(key))
    }
    fn has_pending_plan(&mut self) -> Result<bool, TtError> {
        Ok(self.mesh.has_pending_plan())
    }
    fn end_trace(&mut self) -> Result<u64, TtError> {
        let k = self
            .capturing
            .ok_or_else(|| TtError::Device("tensor parallelism: no capture is open".into()))?;
        // A row-parallel sum still held is made inside the capture: a replay
        // rewrites its partials, so only a sum the trace makes is this replay's.
        let mut held: Vec<BufferId> = self
            .placed
            .iter()
            .filter(|(_, p)| matches!(p, Placed::Halves(_)))
            .map(|(&id, _)| id)
            .collect();
        held.sort_unstable();
        for id in held {
            self.gather_for(id, "")?;
        }
        // A result left split stays split (a decode step's logits, which its greedy pick reads
        // split): each replay rewrites each card's columns of it, so it is split again after
        // each (`run_generic_trace`) and gathered only when an op reads it whole.
        // Another trace's split result this capture did not read is that trace's, not this one's.
        let left = std::mem::take(&mut self.left_split);
        let split: Vec<(BufferId, Pending)> = self
            .placed
            .iter()
            .filter_map(|(&id, p)| match p {
                Placed::Pending(p) if !left.iter().any(|(l, _)| *l == id) => Some((id, p.clone())),
                _ => None,
            })
            .collect();
        // Those it read, it joined: whole after each of its replays.
        let joins: Vec<(BufferId, [BufferId; 2])> = left
            .iter()
            .filter(
                |(id, p)| matches!(self.placed.get(id), Some(Placed::Rep(ids)) if *ids == p.ids),
            )
            .map(|(id, p)| (*id, p.ids))
            .collect();
        let t = self.mesh.end_trace();
        self.capturing = None;
        let t = t?;
        self.traces.insert(k, t);
        self.split_outputs.insert(k, split);
        self.joins.insert(k, joins);
        Ok(k)
    }
    fn run_trace(
        &mut self,
        trace: u64,
        input: BufferId,
        values: &[f32],
        output: BufferId,
    ) -> Result<TraceRun, TtError> {
        let run = self.run_generic_trace(
            trace,
            &[(input, InputPayload::F32(values.to_vec()))],
            &[(output, OutputKind::F32)],
        )?;
        let output = match run.outputs.into_iter().next() {
            Some(OutputPayload::F32(v)) => v,
            _ => {
                return Err(TtError::Device(
                    "tensor parallelism: no trace output".into(),
                ))
            }
        };
        Ok(TraceRun {
            output,
            write: run.write,
            replay: run.replay,
            read: run.read,
        })
    }
    fn run_generic_trace(
        &mut self,
        trace: u64,
        inputs: &[(BufferId, InputPayload)],
        outputs: &[(BufferId, OutputKind)],
    ) -> Result<GenericTraceRun, TtError> {
        use std::time::Instant;
        if !self.traces.contains_key(&trace) {
            return Err(TtError::Device(format!("no trace {trace}")));
        }
        // A replay starts and ends with both cards idle (module docs).
        self.idle()?;
        let t0 = Instant::now();
        for c in 0..2 {
            let mapped: Vec<(BufferId, InputPayload)> = inputs
                .iter()
                .map(|(i, p)| Ok((self.rep_ids(*i)?[c], p.clone())))
                .collect::<Result<_, TtError>>()?;
            self.bufs[c].write_trace_inputs(self.mesh.card(c), &mapped)?;
        }
        let t1 = Instant::now();
        let t = self.traces.get(&trace).expect("checked above");
        let ids = t.traces();
        match self.metered.as_mut() {
            Some(m) => {
                let r = self.mesh.replay_metered(t)?;
                let name = self
                    .trace_names
                    .get(&trace)
                    .cloned()
                    .unwrap_or_else(|| format!("#{trace}"));
                let e = m.entry(name).or_insert((0, r.clone()));
                *e = (e.0 + 1, r);
            }
            None => self.mesh.replay(t)?,
        }
        self.idle()?;
        // The trace's split results hold this replay's columns a card: split again.
        for (id, p) in self.split_outputs.get(&trace).cloned().unwrap_or_default() {
            match self.placed.get(&id) {
                Some(Placed::Rep(ids)) | Some(Placed::Pending(Pending { ids, .. }))
                    if *ids == p.ids =>
                {
                    self.placed.insert(id, Placed::Pending(p));
                }
                _ => {}
            }
        }
        // Other traces' results it joined are whole on both cards.
        for (id, ids) in self.joins.get(&trace).cloned().unwrap_or_default() {
            if matches!(self.placed.get(&id), Some(Placed::Pending(p)) if p.ids == ids) {
                self.placed.insert(id, Placed::Rep(ids));
            }
        }
        let t2 = Instant::now();
        let mapped: Vec<(BufferId, OutputKind)> = outputs
            .iter()
            .map(|(i, k)| Ok((self.whole_ids(*i)?[0], *k)))
            .collect::<Result<_, TtError>>()?;
        let outputs = self.bufs[0].read_trace_outputs(self.mesh.card(0), &mapped)?;
        let (write, replay, read) = (t1 - t0, t2 - t1, t2.elapsed());
        if let Some(times) = self.replay_times.as_mut() {
            let host = crate::profile::take_host_inputs();
            for c in 0..2 {
                times[c]
                    .entry(ids[c].raw())
                    .or_default()
                    .push([host, write, replay, read]);
            }
        }
        Ok(GenericTraceRun {
            outputs,
            write,
            replay,
            read,
        })
    }
    fn set_trace_name(&mut self, trace: u64, name: String) {
        if let Some(t) = self.traces.get(&trace) {
            for c in 0..2 {
                self.card_names[c].insert(t.traces()[c].raw(), name.clone());
            }
        }
        self.trace_names.insert(trace, name);
    }
    /// Card 0's profile: [`Engine::profile_mode_cards`] returns both.
    fn profile_mode(
        &mut self,
        options: Option<tt_kernels::profile_mode::ProfileOptions>,
    ) -> Result<Option<crate::profile::Profile>, TtError> {
        Ok(self.profile_mode_cards(options)?.into_iter().next())
    }
    fn profile_report(&mut self) -> Result<Option<crate::profile::Profile>, TtError> {
        Ok(self.profile_reports()?.into_iter().next())
    }
    /// Both cards' sessions into (or out of) the profile mode, both idle first. Each card's
    /// eager ops are then synced and timed alone, and its replays stamp their next window of
    /// ops; a mesh's exchanges and replays issue both cards before either syncs
    /// (`Session::defer_sync`), so neither waits out a deadline for the other's half.
    fn profile_mode_cards(
        &mut self,
        options: Option<tt_kernels::profile_mode::ProfileOptions>,
    ) -> Result<Vec<crate::profile::Profile>, TtError> {
        self.mesh.sync()?;
        let mut reports = Vec::new();
        for c in 0..2 {
            match self.mesh.card(c).profile_mode(options) {
                Ok(r) => reports.push(r),
                Err(e) => {
                    // Neither card left in it alone.
                    if options.is_some() && c == 1 {
                        let _ = self.mesh.card(0).profile_mode(None);
                    }
                    return Err(TtError::from(e));
                }
            }
        }
        let mut out = Vec::new();
        for (c, r) in reports.into_iter().enumerate() {
            if let Some(device) = r {
                out.push(self.card_profile(c, device));
            }
        }
        self.replay_times = options.is_some().then(Default::default);
        Ok(out)
    }
    fn profile_reports(&mut self) -> Result<Vec<crate::profile::Profile>, TtError> {
        let mut out = Vec::new();
        for c in 0..2 {
            if let Some(device) = self.mesh.card(c).profile_report().map_err(TtError::from)? {
                out.push(self.card_profile(c, device));
            }
        }
        Ok(out)
    }
    fn probe_exchange_meter(&mut self, on: bool) -> Result<Vec<TraceMeter>, TtError> {
        let was = match on {
            true => self.metered.replace(Default::default()),
            false => self.metered.take(),
        };
        Ok(was
            .unwrap_or_default()
            .into_iter()
            .map(|(trace, (replays, last))| TraceMeter {
                trace,
                replays,
                last,
            })
            .collect())
    }
    fn release_trace(&mut self, trace: u64) {
        self.split_outputs.remove(&trace);
        self.joins.remove(&trace);
        if let Some(t) = self.traces.remove(&trace) {
            let _ = self.idle();
            let _ = self.mesh.release(t);
        }
        for r in &mut self.reserves {
            for run in &mut r.free {
                if run.owner == Owner::Trace(trace) {
                    run.owner = Owner::Eager;
                }
            }
            r.merge();
        }
        for g in self.gathers.values_mut() {
            if g.trace == Some(trace) {
                g.trace = None;
            }
        }
    }
    fn trace_ops(&mut self, trace: u64) -> Result<Vec<tt_kernels::trace::OpRecord>, TtError> {
        let t = self
            .traces
            .get(&trace)
            .ok_or_else(|| TtError::Device(format!("no trace {trace}")))?;
        let id = t.traces()[0];
        Ok(self
            .mesh
            .card(0)
            .trace_ops(id)
            .map_err(TtError::from)?
            .to_vec())
    }
    /// Card 0's: the trace's ops are card 0's too (`trace_ops`); card 1's records are its own
    /// thread's in the startup report.
    fn trace_record_id(&mut self, trace: u64) -> Result<u64, TtError> {
        let t = self
            .traces
            .get(&trace)
            .ok_or_else(|| TtError::Device(format!("no trace {trace}")))?;
        Ok(t.traces()[0].raw())
    }
}

/// The silicon tensor-parallel engine on `cards` (card 0 first): a session on every tile of each,
/// configured as every silicon engine is (`server::configure_session`), both links found (waiting
/// up to 10 s for them to come up), the E1 mover started on both ends, and a gather reserve
/// growing by `TT_TP_RESERVE_TILES` tiles ([`RESERVE_TILES`]) at least. Each card's session is
/// opened, and their links found, by `opener` (the kernel driver's, [`crate::opener::KmdOpener`],
/// unless a development crate supplies another).
pub(crate) fn card_tp_engine<O: crate::opener::CardOpener>(
    opener: O,
    cards: [u16; 2],
    route: SrcRoute,
    fidelity: Fidelity,
) -> impl FnOnce(crate::server::Serve) -> Result<(), TtError> + Send + 'static {
    move |serve| {
        let mut sessions = Vec::new();
        for card in cards {
            let mut s = opener
                .open(card, tt_kernels::session::TileChoice::All)
                .map_err(|e| crate::error::open_error(card, e))?;
            s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                .map_err(TtError::from)?;
            crate::server::configure_session(&mut s)?;
            s.set_spread(crate::server::EAGER_SPREAD);
            s.set_capture_spread(Some(tt_kernels::session::Spread::All));
            sessions.push(s);
        }
        let links = {
            let [a, b] = &mut sessions[..] else {
                unreachable!()
            };
            opener.links(cards, a, b)?
        };
        let sessions: [Session<O::Transport>; 2] =
            sessions.try_into().map_err(|_| unreachable!()).unwrap();
        let mesh = Mesh::new(sessions, links, tt_firmware_images::ETH_E1)?;
        let tiles = match std::env::var("TT_TP_RESERVE_TILES") {
            Err(_) => RESERVE_TILES,
            Ok(v) => v.parse().map_err(|_| {
                TtError::Device(format!("TT_TP_RESERVE_TILES={v}: expected a tile count"))
            })?,
        };
        let mut engine = TpEngine::new(mesh, route, fidelity, 400_000, tiles)?;
        // `TT_PROFILE=<dir>` (`cargo xtask bench --profile`): both cards in the profile mode,
        // each card's written to `<dir>/chip<N>/` when the device detaches.
        let profile_dir = std::env::var("TT_PROFILE").ok();
        if let Some(p) = &profile_dir {
            if p.ends_with(".json") {
                return Err(TtError::unsupported(
                    "TT_PROFILE=<file>.json (the raw timestamps) is a single card's: name a \
                     directory for a tensor-parallel device",
                ));
            }
            engine
                .profile_mode_cards(Some(crate::profile::options_from_env()))
                .map_err(|e| TtError::Device(format!("TT_PROFILE: {e}")))?;
        }
        serve.serve(&mut engine);
        if let Some(p) = profile_dir {
            match engine.profile_mode_cards(None) {
                Ok(profiles) => {
                    for (card, profile) in cards.iter().zip(&profiles) {
                        let dir = std::path::PathBuf::from(p.replace("{chip}", &card.to_string()))
                            .join(format!("chip{card}"));
                        match profile.write(&dir) {
                            Ok(()) => eprintln!("burn-tt: profile written to {}", dir.display()),
                            Err(e) => eprintln!("burn-tt: TT_PROFILE: {e}"),
                        }
                    }
                }
                Err(e) => eprintln!("burn-tt: TT_PROFILE: {e}"),
            }
        }
        Ok(())
    }
}

/// Deal `weight` (a `[K, N]` linear weight, as Burn's `Linear` keeps it) over a tensor-parallel
/// device's cards along `dim` (1, its columns: the outputs), `segments` the widths of the matrices
/// fused side by side in it (`[q, k, v]`; `[gate, up]`; `[N]` for one), each split on its own,
/// in whole tile columns (`docs/guide/multi-card.md`): what a model's loader calls on
/// each projection, the same call for any model. On one card it does nothing. A weight that is
/// not a plain device or host matrix (a view, a transposed one) is refused by name.
///
/// `dim` 0 names a **row-parallel** projection (`o`, `down`), `segments` its `K` in
/// one segment, split where its `A`'s producer deals its columns: two cards deal its rows (the
/// Megatron layout), and one card holds it whole, or as two `K` halves under
/// `TT_ROW_PARALLEL=halves` ([`set_row_parallel_halves`], the two cards' oracle).
pub fn place_split<B: burn_backend::Backend>(
    weight: &burn_tensor::Tensor<B, 2>,
    dim: usize,
    segments: &[usize],
) -> Result<(), TtError> {
    let units: Vec<(usize, usize)> = segments.iter().map(|&w| (w, 32)).collect();
    place_split_units(weight, dim, &units)
}

/// [`place_split`] with each segment dealt in whole `units` (`(width, unit)`): a projection whose
/// outputs are heads (`q` by a key/value head's query heads, `groups head_dim`; `k` and `v` by
/// `head_dim`), so each card holds whole heads and attention runs by head with no exchange
/// Each unit is whole tile columns (a multiple of 32); others are refused by name.
pub fn place_split_units<B: burn_backend::Backend>(
    weight: &burn_tensor::Tensor<B, 2>,
    dim: usize,
    segments: &[(usize, usize)],
) -> Result<(), TtError> {
    let Some(t) = primitive(weight)? else {
        return Ok(());
    };
    if t.is_view() || t.is_transposed() {
        return Err(TtError::unsupported(
            "tensor parallelism: a weight split over the cards must be a plain matrix, not a view",
        ));
    }
    let d = t.to_dram();
    crate::server::place_split(t.device, d.buffer.id, dim, segments.to_vec())
}

/// How many cards `tensor`'s device computes on as one device: 2 on a tensor-parallel device
/// (`Topology::TensorParallel`), else 1 (another backend's tensor too).
pub fn cards_of<B: burn_backend::Backend, const D: usize>(
    tensor: &burn_tensor::Tensor<B, D>,
) -> usize {
    match primitive(tensor) {
        Ok(Some(t)) => crate::server::cards(t.device),
        _ => 1,
    }
}

/// The extent of a `[rows, cols]` expert matrix dealt by expert along `dim`, checked: an even
/// count of experts laid out as two halves each closed by a zero block, each block whole tiles.
fn expert_extent([rows, cols]: [usize; 2], dim: usize, experts: usize) -> Result<usize, TtError> {
    let extent = match dim {
        0 => rows,
        1 => cols,
        _ => {
            return Err(TtError::unsupported(format!(
                "tensor parallelism: experts dealt along dimension {dim} (their row blocks, \
                 0, or their column blocks, 1)"
            )))
        }
    };
    let blocks = experts + 2;
    if experts == 0 || experts % 2 != 0 || extent % blocks != 0 || (extent / blocks) % 32 != 0 {
        return Err(TtError::unsupported(format!(
            "tensor parallelism: {experts} experts dealt by expert over {extent} along \
             dimension {dim} (an even count, laid out as two halves each closed by a zero \
             block, `[E0..h, Z, Eh..2h, Z]`, each block whole tiles)"
        )));
    }
    Ok(extent)
}

/// Place a mixture-of-experts layer's expert matrix `weight` by expert over a tensor-parallel
/// device's cards (`docs/guide/multi-card.md`): `experts` experts of equal
/// width along `dim` (1: `gate`/`up`, `[hidden, (experts + 2) ff]`; 0: `down`,
/// `[(experts + 2) ff, hidden]`), laid out as two halves each closed by a zero block,
/// `[E0..h, Z, Eh..2h, Z]` (`h = experts / 2`). Each card then holds its half, and a routed
/// product (`crate::matmul_routed`) runs each card over its own experts, an id it does not hold
/// reading its zero block; `down`'s two cards' results are the halves of one sum, card 0's
/// first. Any other reader is refused by name. On one card it does nothing.
pub fn place_experts<B: burn_backend::Backend>(
    weight: &burn_tensor::Tensor<B, 2>,
    dim: usize,
    experts: usize,
) -> Result<(), TtError> {
    let Some(t) = primitive(weight)? else {
        return Ok(());
    };
    if t.is_view() || t.is_transposed() {
        return Err(TtError::unsupported(
            "tensor parallelism: an expert matrix dealt by expert must be a plain matrix, not a view",
        ));
    }
    // Still only on the host: dealt as it goes up, each card sent only its half (packed, if it is
    // then stored in a block format), never the whole matrix to both.
    if t.deal_on_upload(dim, experts) {
        return Ok(());
    }
    let d = t.to_dram();
    crate::server::place_experts(t.device, d.buffer.id, dim, experts)
}

/// Place a model's state `tensor` (a position-major KV cache, `[.., positions, kv_heads
/// head_dim]`, its matrix `[positions, kv_heads head_dim]`) by heads over a tensor-parallel
/// device's cards: each card holds only its key/value heads' columns (`unit`, a head's
/// `head_dim`, a multiple of 32), a tensor of half the columns, so half the GDDR. The
/// state is then written and read by head (its row writes, decode attention, a prompt chunk's
/// batched products), each card its heads; any other reader is refused by name. A model-generic
/// call a cache makes when it is made; on one card it does nothing, and a single head stays whole
/// on both cards.
pub fn place_heads<B: burn_backend::Backend, const D: usize>(
    tensor: &burn_tensor::Tensor<B, D>,
    unit: usize,
) -> Result<(), TtError> {
    let Some(t) = primitive(tensor)? else {
        return Ok(());
    };
    if t.is_view() || t.is_transposed() {
        return Err(TtError::unsupported(
            "tensor parallelism: a state placed by heads must own its buffer, not be a view",
        ));
    }
    let d = t.to_dram();
    crate::server::place_heads(t.device, d.buffer.id, unit)
}

/// `tensor`'s burn-tt primitive, `None` on another backend.
fn primitive<B: burn_backend::Backend, const D: usize>(
    tensor: &burn_tensor::Tensor<B, D>,
) -> Result<Option<crate::TtTensor>, TtError> {
    use burn_tensor::TensorPrimitive;
    use std::any::{Any, TypeId};
    fn cast<F: 'static, X: 'static>(x: F) -> Option<X> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<X>()
            .ok()
            .map(|b| *b)
    }
    let quantized =
        || TtError::unsupported("tensor parallelism: a quantized tensor split over the cards");
    if TypeId::of::<B>() == TypeId::of::<crate::TtBackend>() {
        let w: burn_tensor::Tensor<crate::TtBackend, D> =
            cast(tensor.clone()).expect("checked above");
        return match w.into_primitive() {
            TensorPrimitive::Float(t) => Ok(Some(t)),
            TensorPrimitive::QFloat(_) => Err(quantized()),
        };
    }
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let w: burn_tensor::Tensor<crate::Tt, D> = cast(tensor.clone()).expect("checked above");
        return match w.into_primitive() {
            TensorPrimitive::Float(t) => Ok(Some(crate::fusion::resolve_float_tensor(&t))),
            TensorPrimitive::QFloat(_) => Err(quantized()),
        };
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_are_dealt_whole_tile_columns_first() {
        // `q | k | v` of 2048 each: card 0 the first half of each.
        assert_eq!(
            deal(&[2048, 2048, 2048], 0),
            [(0, 1024), (2048, 1024), (4096, 1024)]
        );
        assert_eq!(
            deal(&[2048, 2048, 2048], 1),
            [(1024, 1024), (3072, 1024), (5120, 1024)]
        );
        // A ragged segment: card 0 rounds up to a tile column.
        assert_eq!(deal(&[100], 0), [(0, 64)]);
        assert_eq!(deal(&[100], 1), [(64, 36)]);
        // Too narrow to share: card 0 alone.
        assert_eq!(deal(&[20], 0), [(0, 20)]);
        assert!(deal(&[20], 1).is_empty());
    }

    #[test]
    fn segments_are_dealt_whole_units_first() {
        // `q | k | v` by heads: 3 key/value heads of 64, 2 query heads each.
        let by_heads = [(384, 128), (192, 64), (192, 64)];
        check_units(&by_heads).unwrap();
        assert_eq!(deal_units(&by_heads, 0), [(0, 256), (384, 128), (576, 128)]);
        assert_eq!(deal_units(&by_heads, 1), [(256, 128), (512, 64), (704, 64)]);
        // Units of 32 are `deal`'s.
        assert_eq!(deal_units(&[(100, 32)], 0), deal(&[100], 0));
        // A head narrower than a tile, or a segment not a whole number of heads: refused.
        assert!(check_units(&[(96, 48)]).is_err());
        assert!(check_units(&[(96, 64)]).is_err());
        assert!(check_units(&[(0, 32)]).is_err());
        // Ranges.
        assert!(covers(&[(0, 64), (64, 32)], 32, 64));
        assert!(!covers(&[(0, 64), (96, 32)], 32, 96));
        assert_eq!(
            merged(vec![(64, 32), (0, 64), (128, 32)]),
            [(0, 96), (128, 32)]
        );
        assert!(meet(&[(0, 64)], &[(32, 64)]));
        assert!(!meet(&[(0, 64)], &[(64, 64)]));
    }

    fn reserve(tiles: usize) -> Reserve {
        let mut r = Reserve::new(Elem::F32);
        r.grow(tiles);
        r
    }

    #[test]
    fn a_freed_destination_waits_two_exchanges() {
        let mut r = reserve(4);
        assert_eq!(r.take(4, 0, None), Some(0));
        // Freed after exchange 3: free again for exchange 5, not 4.
        r.give(0, 4, 4, Owner::Eager);
        assert!(r.take(4, 3, None).is_none(), "the next exchange");
        assert!(r.take(4, 4, None).is_some(), "the one after");
    }

    #[test]
    fn a_freed_run_holds_back_only_itself() {
        let mut r = reserve(8);
        r.take(2, 0, None).unwrap();
        r.give(0, 2, 5, Owner::Eager);
        assert_eq!(r.take(6, 1, None), Some(2));
    }

    #[test]
    fn a_traces_runs_are_its_own() {
        let mut r = reserve(4);
        let t0 = r.take(2, 0, Some(1)).unwrap();
        r.give(t0, 2, 0, Owner::Trace(1));
        // Eager work takes the other two tiles, never the trace's; nor does another capture.
        assert!(
            r.take(4, 9, Some(1)).is_none(),
            "two runs of two owners stay two"
        );
        assert_eq!(r.take(2, 9, None), Some(2));
        assert!(r.take(2, 9, None).is_none());
        assert!(r.take(2, 9, Some(2)).is_none(), "another trace's");
        assert_eq!(r.take(2, 9, Some(1)), Some(0));
    }

    #[test]
    fn runs_never_span_chunks() {
        let mut r = reserve(2);
        r.grow(2);
        assert_eq!(r.chunks, [(0, 2), (2, 2)]);
        assert!(
            r.take(3, 0, None).is_none(),
            "two chunks of two are not three tiles"
        );
        assert_eq!(r.chunk_of(3), (1, 1));
    }
}
