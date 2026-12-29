//! Process-wide switches between an op's one-op path and its composition, for gates' and benches'
//! A/B.

use super::*;

/// Whether a row's argmax runs as one native op (`Session::argmax_row`); on unless turned off.
pub(super) static ARGMAX_ROW: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(true);

/// Turn off (or back on) a row's argmax as one native op, process-wide: off, it is the
/// composition of predicates, masks and reductions. For gates' comparisons. Dev-facing.
#[doc(hidden)]
pub fn set_argmax_row(on: bool) {
    ARGMAX_ROW.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// Whether attention for a few query rows a key/value head runs as one op
/// (`module::attention_rows`, `Session::attention_rows`); on unless turned off.
pub(super) static ATTENTION_ROWS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(true);

/// Turn off (or back on) attention as one op for a decode step's rows, process-wide: off,
/// attention runs as its composition of products, scale, mask and softmax. For gates' and
/// benches' comparisons. Dev-facing.
#[doc(hidden)]
pub fn set_attention_rows(on: bool) {
    ATTENTION_ROWS.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// Which rows take attention's softmax as one op. Stored as its `u8`
/// discriminant so the process-wide knob stays a lock-free atomic; the values
/// are the ones `TT_SOFTMAX_ROWS` has always used.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SoftmaxRows {
    Off = 0,
    On = 1,
    Auto = 2,
}

impl SoftmaxRows {
    pub(super) fn from_stored(v: u8) -> Self {
        match v {
            0 => Self::Off,
            1 => Self::On,
            _ => Self::Auto,
        }
    }
}

/// When attention's scale, mask and softmax run as one op over each row of the scores
/// (`module::softmax_rows`, `Session::softmax_rows`): `Auto` by default, on rows
/// too long for one reduction run, where the composition's maximum and sum each stream the row
/// through GDDR again on a unit a tile row (`tensor::reduce_chunked`); `TT_SOFTMAX_ROWS=1` on
/// every row it takes, `0` never. On short rows the composition's own reductions read each row
/// once on every unit, and the one op measured slower there
/// (`docs/guide/attention.md`).
pub(super) static SOFTMAX_ROWS: std::sync::LazyLock<std::sync::atomic::AtomicU8> =
    std::sync::LazyLock::new(|| {
        let when = match std::env::var("TT_SOFTMAX_ROWS").as_deref() {
            Ok("1") => SoftmaxRows::On,
            Ok("0") => SoftmaxRows::Off,
            _ => SoftmaxRows::Auto,
        };
        std::sync::atomic::AtomicU8::new(when as u8)
    });

/// Turn attention's softmax as one op on for every row it takes (`true`) or off (`false`),
/// process-wide: off, the scale and mask, the maximum, `SUB_EXP`, the sum and `DIV` run as their
/// own ops. For gates' and benches' comparisons; [`set_softmax_rows_auto`] restores the default.
/// Dev-facing.
#[doc(hidden)]
pub fn set_softmax_rows(on: bool) {
    let when = if on {
        SoftmaxRows::On
    } else {
        SoftmaxRows::Off
    };
    SOFTMAX_ROWS.store(when as u8, std::sync::atomic::Ordering::SeqCst);
}

/// Attention's softmax as one op on long rows only, the default ([`SOFTMAX_ROWS`]). Dev-facing.
#[doc(hidden)]
pub fn set_softmax_rows_auto() {
    SOFTMAX_ROWS.store(SoftmaxRows::Auto as u8, std::sync::atomic::Ordering::SeqCst);
}

/// Whether Burn's plain softmax over rows of at most `32 tt_kernels::tensor::SOFTMAX_SHORT_TILES`
/// columns runs as one op (`Session::softmax_short`: the maximum, `SUB_EXP`, the sum and `DIV` in
/// one job a tile row, its padding zeroed), eagerly ([`activation::softmax`]) and on `Tt`'s
/// fusion stream (`fusion::chain::SOFTMAX`): `docs/guide/kernel-fusion.md`.
/// Inkling 2 Mini -3.19% one card, -3.0% two. On; off only for gates ([`set_softmax_short`]).
static SOFTMAX_SHORT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// [`SOFTMAX_SHORT`]: whether a short-row plain softmax runs as one op.
pub fn softmax_short() -> bool {
    SOFTMAX_SHORT.load(std::sync::atomic::Ordering::Relaxed)
}

/// Turn the short-row softmax as one op on or off, process-wide ([`SOFTMAX_SHORT`]). For gates'
/// and benches' A/B. Dev-facing.
#[doc(hidden)]
pub fn set_softmax_short(on: bool) {
    SOFTMAX_SHORT.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// Whether a router's weights from its picks -- Burn's `x.gather(last, ids)`, its `sum_dim`, an
/// optional `add_scalar(eps)`, the division by that column and an optional `mul_scalar(scale)` --
/// run as one op on `Tt`'s fusion stream (`fusion::chain::PICK_NORMALIZE`,
/// `Session::pick_normalize`: the picks and the four kernels in one job a tile row):
/// `docs/guide/mixture-of-experts.md`. On; off only for gates' comparisons
/// ([`set_pick_normalize`]).
static PICK_NORMALIZE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// [`PICK_NORMALIZE`]: whether a router's picks and their normalisation run as one op.
pub fn pick_normalize() -> bool {
    PICK_NORMALIZE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Turn a router's picks and their normalisation as one op on or off, process-wide
/// ([`PICK_NORMALIZE`]). For gates' and benches' A/B. Dev-facing.
#[doc(hidden)]
pub fn set_pick_normalize(on: bool) {
    PICK_NORMALIZE.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// Whether a router runs joined (`docs/guide/mixture-of-experts.md`,
/// "The router"): its scores -- `(x * w).sum_dim(0)`, `x` a column -- as one
/// op on `Tt`'s fusion stream (`fusion::chain::SUM_PRODUCTS`, `Session::sum_products_rows`), and
/// its top-k with the pick normalised as one ([`top_k_pick_normalize`]). On; off only for gates'
/// comparisons ([`set_route_joined`]).
static ROUTE_JOINED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// [`ROUTE_JOINED`]: whether a router runs joined.
pub fn route_joined() -> bool {
    ROUTE_JOINED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Turn a router's joined ops on or off, process-wide ([`ROUTE_JOINED`]). For gates' and benches'
/// A/B. Dev-facing.
#[doc(hidden)]
pub fn set_route_joined(on: bool) {
    ROUTE_JOINED.store(on, std::sync::atomic::Ordering::SeqCst);
}

#[cfg(test)]
mod softmax_rows_tests {
    use super::SoftmaxRows;

    #[test]
    fn softmax_rows_stored_values_keep_the_env_contract() {
        assert_eq!(SoftmaxRows::Off as u8, 0);
        assert_eq!(SoftmaxRows::On as u8, 1);
        assert_eq!(SoftmaxRows::Auto as u8, 2);
        assert_eq!(SoftmaxRows::from_stored(0), SoftmaxRows::Off);
        assert_eq!(SoftmaxRows::from_stored(1), SoftmaxRows::On);
        assert_eq!(SoftmaxRows::from_stored(2), SoftmaxRows::Auto);
        assert_eq!(SoftmaxRows::from_stored(u8::MAX), SoftmaxRows::Auto);
    }
}
