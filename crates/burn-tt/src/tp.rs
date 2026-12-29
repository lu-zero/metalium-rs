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

mod engine;
mod experts;
mod gather;
mod heads;
mod layout;
mod place;
mod probes;
mod product;
mod reserve;
mod run;
mod split_ops;

pub use layout::{
    check_units, deal, deal_units, row_parallel_halves, row_split, set_row_parallel_halves,
};
pub use place::{cards_of, place_experts, place_heads, place_split, place_split_units};
pub use probes::{
    probe_exchange_meter, probe_expert_ids_one_off, probe_fused_adds, probe_fused_sum_one_block,
    probe_halves_card1_first, probe_heads_at_part_start, probe_k_half_one_tile_off,
    probe_no_exchanges, probe_no_row_ops, probe_park_receiver_at, probe_parked_at,
    probe_parts_one_tile_off, probe_perturb_next_split, probe_reuse_at_once,
    probe_split_pick_local, probe_whole_products, TraceMeter,
};
use reserve::{Gather, Reserve};

use std::collections::HashMap;

use tt_device::Transport;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::mesh::{Mesh, MeshTrace};
use tt_kernels::session::Session;
use tt_kernels::tensor::{DramTensor, Elem};

use crate::error::TtError;
use crate::server::{BufferId, DramBuffers, Engine};

/// Tiles a card's gather reserve grows by at least, of each element (F32, BF16), unless
/// `TT_TP_RESERVE_TILES` says otherwise: 1,024 F32 tiles are ~4 MB a card. It grows by a gather's
/// own size where that is more.
pub const RESERVE_TILES: usize = 1024;

/// The narrowest transposed replicated `B` a product deals over the cards by row views (a tied
/// table read as the head): narrower ones run on both cards whole.
pub const TRANSPOSED_SPLIT_MIN: usize = 4096;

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

/// Both cards of the mesh.
const BOTH: [usize; 2] = [0, 1];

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
        if mesh.len() != 2 {
            return Err(TtError::unsupported(format!(
                "tensor parallelism (Topology::TensorParallel) over {} cards: it takes two",
                mesh.len()
            )));
        }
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
