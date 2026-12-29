//! What a session is opened and tuned with: how ops spread over the units, where a prefetch waits, the thresholds
//! measured on the card, and the environment settings read at open.

use super::SessionError;

/// How many of a session's units an op runs on ([`Session::set_spread`]).
///
/// Each unit an op runs on costs the host about 5 us an op (its list built, checked and
/// enqueued: `silicon_bench_path::host_time_per_op`), so on many tiles a small op is the
/// host's, and the best tile count differs by workload (card 1, 2026-10-14: the `tt-mnist`
/// transformer fastest on 2 tiles, MNIST on 8). Choosing per op lets a session open every
/// tile and still give a small op only a few.
///
/// [`Session::set_spread`]: super::Session::set_spread
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Spread {
    /// Every unit: what every op did before this setting existed.
    #[default]
    All,
    /// At most this many units.
    Fixed(usize),
    /// One unit for each `share` of the op's work, at least `min` and at most every unit.
    /// The work is output tiles for an element-wise op, input tiles for a reduction, tiles
    /// moved for a copy or a gather, and tile products (`mt * nt * kt`) for a matmul. The
    /// floor matters: a small op on one unit leaves that unit doing every op's fixed cost
    /// alone (the `tt-mnist` transformer at a share of 16, nearly every op on one tile, was
    /// as slow as a one-tile session).
    Work { share: usize, min: usize },
}

/// Tiles of a decode row each job of [`Session::rms_norm`]'s one op divides, at least: every job
/// also reads the row's packed twin, so fewer, wider jobs read it fewer times
/// (`silicon_probe_attention_rows::rms_norm_one_op_against_two`).
///
/// [`Session::rms_norm`]: super::Session::rms_norm
pub const RMS_DIVIDE_TILES: usize = 2;

/// The most units [`Session::argmax_row`]'s partials run on: the choice reads one partial a unit,
/// in order, on one unit.
///
/// [`Session::argmax_row`]: super::Session::argmax_row
pub const ARGMAX_UNITS: usize = 64;

/// The default of the units a one-tile-row product's weight stream runs on
/// ([`Session::set_thin_stream_count`], `TT_THIN_STREAM_UNITS`): each streams ~7 GB/s,
/// and 64 reach ~450 GB/s dealt a column a unit (Blackhole, card 0,
/// `docs/learnings/silicon-operating-notes.md`, "What GDDR delivers"). Past it, SmolLM2-1.7B's
/// `q|k|v`, `gate|up` and head ran slower on 120 units than on 64 (180 / 383 / 1,051 against 160 /
/// 352 / 1,024 us).
///
/// [`Session::set_thin_stream_count`]: super::Session::set_thin_stream_count
pub const THIN_STREAM_UNITS: usize = 64;

/// [`THIN_STREAM_UNITS`] for a weight stored BF16 (`SrcRoute::TF32_WITH_BF16_B`,
/// `TT_THIN_STREAM_UNITS_BF16=<n>` at open): a unit's reads are half
/// the bytes, so more units read together before GDDR saturates. Swept on SmolLM2-1.7B with its
/// weights stored BF16 (card 0, 2026-10-26, `docs/learnings/performance-log.md`, "Re-tuned for BF16
/// weights"): a step at a 32-token prompt 12.89 ms at 64, 12.26 at 80, 12.40 at 88, **11.96 at
/// 96**, 12.21 at 104, 12.32 at 112, 12.21 at 120.
pub const THIN_STREAM_UNITS_BF16: usize = 96;

/// The `K` (tiles) from which a one-tile-row product is a weight stream ([`THIN_STREAM_UNITS`]):
/// with a short `K` each unit's `A` reads and kernel are a larger share, and more units help (the
/// 135M head, `K` = 18 tiles: 308 us on 120 units, 318 on 64).
pub const THIN_STREAM_K_TILES: usize = 32;

/// The default of the most units a product's weight prefetch takes ([`Session::set_weight_prefetch`],
/// [`Session::set_prefetch_units`], `TT_PREFETCH_UNITS`; a streamed product's,
/// `TT_STREAM_PREFETCH_UNITS`): each streams ~7 GB/s, and the ops the prefetch runs under
/// read GDDR too. Re-swept with `down` prefetched (`docs/learnings/performance-log.md`, "`down`
/// prefetched, and the unit counts re-swept"): a SmolLM2-1.7B step is fastest at 32-40 for whole-`K`
/// products and 40 for streamed ones (24 and 56 slower), and 64 stream units ([`THIN_STREAM_UNITS`]).
///
/// [`Session::set_prefetch_units`]: super::Session::set_prefetch_units
/// [`Session::set_weight_prefetch`]: super::Session::set_weight_prefetch
pub const PREFETCH_UNITS: usize = 40;

/// Where, in a capture, a unit starts reading a product's weights ahead of it
/// ([`Session::set_prefetch_anchor`]; `docs/guide/matmul.md`).
/// [`PrefetchAnchor::Own`] by default: a SmolLM2-1.7B step 16.87 / 18.29 -> 16.79 /
/// 18.20 ms; the 135M's 0.01-0.03 ms slower, ResNet-18 and ViT-Tiny unchanged; `OwnOldest`
/// 17.13 / 18.67 (`docs/learnings/performance-log.md`, "Each unit's own prefetch anchor").
///
/// [`Session::set_prefetch_anchor`]: super::Session::set_prefetch_anchor
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefetchAnchor {
    /// After the last weight-streaming product, on every unit; idle units taken in order.
    Last,
    /// After the last such product the unit itself took part in: a unit that sat out the last
    /// one reads under it and the ops before it too. Idle units taken in order.
    Own,
    /// As [`PrefetchAnchor::Own`], the units idle longest taken first.
    OwnOldest,
}

/// `TT_PREFETCH_ANCHOR`: `last` or `own-oldest` ([`PrefetchAnchor`]); anything else, or nothing,
/// [`PrefetchAnchor::Own`].
pub(super) fn prefetch_anchor_from_env() -> PrefetchAnchor {
    match std::env::var("TT_PREFETCH_ANCHOR").as_deref() {
        Ok("last") => PrefetchAnchor::Last,
        Ok("own-oldest") => PrefetchAnchor::OwnOldest,
        _ => PrefetchAnchor::Own,
    }
}

/// The `K` (tiles) from which a one-row product packs its `A` ([`Session::set_packed_thin_a`]):
/// every unit's thin `A` reads cost ~0.27 us an entry (64 at `K` = 2048, 256 at 8192), the packing
/// op one read and two writes a tile spread over every unit.
///
/// [`Session::set_packed_thin_a`]: super::Session::set_packed_thin_a
pub const PACKED_A_K_TILES: usize = 32;

/// The most a residency-planned capture's region takes by default (`Session::set_residency`): 96
/// KiB a unit. Each plan takes what it uses, at most what leaves every op of its graph laid out as
/// the plan pass laid it out (`crate::residency::cap`; at a 2048-wide model, 110,464 bytes, past
/// which its products take narrower blocks: `docs/learnings/performance-log.md`, "What an empty
/// persistent region costs the step").
pub const RESIDENCY_REGION: u64 = 96 << 10;

/// A unit count from the development knob `name` (a positive integer), else `default`.
pub(super) fn units_from_env(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(default)
}

/// `TT_RESIDENCY_ROWS`: `gddr`, `mcast` or `held:<h>` ([`crate::residency::Rows`]); anything else,
/// or nothing, the default `held:2` ([`crate::residency::HOLDERS`]).
pub(super) fn residency_rows_from_env() -> crate::residency::Rows {
    use crate::residency::{Rows, HOLDERS};
    match std::env::var("TT_RESIDENCY_ROWS").as_deref() {
        Ok("gddr") => Rows::Gddr,
        Ok("mcast") => Rows::Multicast,
        Ok(v) => v
            .strip_prefix("held:")
            .and_then(|h| h.parse().ok())
            .filter(|&h| h > 0)
            .map_or(Rows::Held(HOLDERS), Rows::Held),
        Err(_) => Rows::Held(HOLDERS),
    }
}

/// Where a persistent region based at `base` ends: the top of the trace arena for a region above
/// `DATA` ([`Session::set_trace_arena`]), else the top of `DATA`.
///
/// [`Session::set_trace_arena`]: super::Session::set_trace_arena
pub(super) fn region_top_of(base: u64) -> u64 {
    if base >= tt_isa::l1::DATA.end {
        tt_isa::l1::TRACE_ARENA.end
    } else {
        tt_isa::l1::DATA.end
    }
}

/// `TT_RESIDENCY_REGION=<bytes>`: a region both residency passes keep whole, as before
/// the region was sized by its plan (`docs/guide/l1-residency.md`). For measurement: a region past
/// `crate::residency::cap` narrows the ops of both passes alike.
pub(super) fn residency_region_from_env() -> Option<u64> {
    std::env::var("TT_RESIDENCY_REGION")
        .ok()
        .and_then(|v| v.parse().ok())
}

/// The widest row, in tiles, whose statistic and its apply run as one op
/// ([`tensor::row_statistic_apply`], [`row_stat_apply_fits`]): every job of the op reads its tile
/// row's tiles for the statistic, so a wide row would be read once a job.
///
/// [`tensor::row_statistic_apply`]: crate::tensor::row_statistic_apply
pub const ROW_STAT_APPLY_TILES: usize = 8;

/// Whether rows of `[rows, cols]` take [`tensor::row_statistic_apply`] (with
/// [`row_stat_apply`] on): one tile row (a decode step's heads, `rows <= 32`) of 2 to
/// `32 ROW_STAT_APPLY_TILES` columns. A decode row of a packed width takes `tensor::rms_divide`
/// first.
///
/// [`tensor::row_statistic_apply`]: crate::tensor::row_statistic_apply
pub fn row_stat_apply_fits(rows: usize, cols: usize) -> bool {
    (1..=32).contains(&rows) && (2..=32 * ROW_STAT_APPLY_TILES).contains(&cols)
}

/// [`row_stat_apply`]: 0 unread, 1 on, 2 off.
static ROW_STAT_APPLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Whether a small multi-row statistic and its apply run as one op
/// ([`tensor::row_statistic_apply`]: `Session::rms_norm_as`, `Session::l2_clip`): on
/// (`docs/learnings/performance-log.md`: Inkling 2 Mini -1.22% one card; two -1.17%, Qwen3.5-4B -1.7%).
/// Off only through [`set_row_stat_apply`], for gates comparing against the statistic and the
/// element-wise ops after its barrier. burn-tt reads it too, to route a multi-row norm to the
/// session.
///
/// [`tensor::row_statistic_apply`]: crate::tensor::row_statistic_apply
pub fn row_stat_apply() -> bool {
    ROW_STAT_APPLY.load(std::sync::atomic::Ordering::Relaxed)
}

/// Set [`row_stat_apply`] for this process: gates compare the two paths.
#[doc(hidden)]
pub fn set_row_stat_apply(on: bool) {
    ROW_STAT_APPLY.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// A read ahead's cap under [`Session::set_column_weights`]: one 16 KiB request in flight. A
/// 1.7B decode step (card 1, `docs/guide/matmul.md`, measured with the
/// since-retired two-copy layout, whose reads ahead came in the same pieces): 11.14 / 12.17 ms at
/// the default cap of 2, 10.62 / 11.63 at 1 (`1793662331`, `1793662552`).
///
/// [`Session::set_column_weights`]: super::Session::set_column_weights
pub const WEIGHT_LAYOUT_PREFETCH_CAP: u32 = 1;

/// The read-ahead cap a B mover is given at start: `TT_PREFETCH_CAP` where set (`dm::DataMover`
/// reads it), else [`WEIGHT_LAYOUT_PREFETCH_CAP`] where weights are read ahead in large pieces
/// (weights laid by column), else the mover's own.
pub(super) fn prefetch_cap(large_pieces: bool) -> Option<u32> {
    match std::env::var("TT_PREFETCH_CAP")
        .ok()
        .and_then(|v| v.parse().ok())
    {
        Some(cap) => Some(cap),
        None => large_pieces.then_some(WEIGHT_LAYOUT_PREFETCH_CAP),
    }
}

/// The longest piece of a stored trace cut into pieces (`Session::place_pieces`): 8 MiB, so a
/// unit's 60-73 MB stream at 1,024-row chunks takes ~9 `CALL` lists of a mover's 16 queue slots.
pub const TRACE_PIECE_BYTES: u64 = 8 << 20;

/// How [`Session::probe_stream`] deals a tensor's tiles over its units.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamOrder {
    /// Unit `u` reads columns `u, u + units, ..`, each down its tile rows: how an `m = 1`
    /// product deals its `B`, a column a job.
    Columns,
    /// Each unit reads one contiguous share of the tiles, row-major: consecutive tiles, so
    /// consecutive channels.
    Rows,
}

impl Spread {
    /// The units an op with `work` (as [`Spread::Work`] counts it) runs on, of `units`.
    pub fn units_for(self, work: usize, units: usize) -> usize {
        let n = units.max(1);
        match self {
            Spread::All => n,
            Spread::Fixed(k) => k.clamp(1, n),
            Spread::Work { share, min } => work.div_ceil(share.max(1)).max(min).clamp(1, n),
        }
    }
}

/// Settings of session paths that were removed: refused at [`Session::open`] with what
/// replaces them rather than ignored, so a script that still sets one learns why it no longer
/// does anything. `get` reads a variable, as `std::env::var` does.
///
/// [`Session::open`]: super::Session::open
pub fn refuse_retired_settings(get: impl Fn(&str) -> Option<String>) -> Result<(), SessionError> {
    if let Some(value) = get("TT_WEIGHT_LAYOUT") {
        return Err(SessionError::Retired(format!(
            "TT_WEIGHT_LAYOUT={value}: X9's two-copy weight layout was retired on 2026-11-06 (it \
             held every streamed weight twice, GDDR that grows with the model); stored weights are \
             laid by column by default (TT_WEIGHT_COLUMNS), one copy; unset it"
        )));
    }
    if let Some(value) = get("TT_SUB_TRACES") {
        return Err(SessionError::Retired(format!(
            "TT_SUB_TRACES={value}: layer sub-traces were retired on 2026-11-06 (opt-in and \
             0.15 ms a 1.7B step slower; their firmware went for the B mover's room, \
             docs/learnings/failed-approaches.md); a trace is stored whole; unset it"
        )));
    }
    Ok(())
}
