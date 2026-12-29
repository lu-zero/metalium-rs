//! Why a session does not open.

use tt_device::TransportError;

use crate::runtime::RunError;

/// Why a session could not be opened.
#[derive(Debug)]
pub enum SessionError {
    Transport(TransportError),
    /// The requested tile is fused off (or never existed) on this chip.
    NoSuchTile {
        x: u8,
        y: u8,
        columns: Vec<u8>,
    },
    /// More tiles were asked for than this chip has.
    TooFewTiles {
        asked: usize,
        have: usize,
    },
    /// The reset program did not run.
    Reset(RunError),
    /// Fewer tiles than asked for came out of reset; the rest are wedged
    /// ([`RunError::Wedged`]) and need a board reset.
    TooFewHealthy {
        asked: usize,
        healthy: usize,
        wedged: Vec<(u8, u8)>,
    },
    /// `TT_MATH` named no math mode (`sfpu::approx::MathMode`).
    Math(String),
    /// Another descriptor -- another process, or another session in this one
    /// -- holds the card ([`tt_kmd::Kmd::lock_card`]).
    CardBusy {
        card: u16,
    },
    /// A setting of a retired path is set ([`refuse_retired_settings`]): refused with what
    /// replaced it rather than ignored.
    ///
    /// [`refuse_retired_settings`]: super::refuse_retired_settings
    Retired(String),
}

impl From<TransportError> for SessionError {
    fn from(e: TransportError) -> Self {
        SessionError::Transport(e)
    }
}

impl std::fmt::Display for SessionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SessionError::Transport(e) => write!(f, "{e}"),
            SessionError::NoSuchTile { x, y, columns } => write!(
                f,
                "({x},{y}) is not a Tensix tile on this chip: it has {} Tensix columns, \
                 so X must be one of {columns:?}",
                columns.len()
            ),
            SessionError::TooFewTiles { asked, have } => write!(
                f,
                "{asked} Tensix tiles asked for, and this chip has {have}"
            ),
            SessionError::CardBusy { card } => write!(
                f,
                "card {card} is in use by another process, or another session in this one"
            ),
            SessionError::Reset(e) => write!(f, "resetting the tile: {e}"),
            SessionError::Retired(why) => write!(f, "{why}"),
            SessionError::TooFewHealthy {
                asked,
                healthy,
                wedged,
            } => write!(
                f,
                "{asked} Tensix tiles asked for, and only {healthy} came out of reset: \
                 {wedged:?} are wedged, which software cannot clear; reset the board \
                 (`tt-smi -r`, or a power cycle)"
            ),
            SessionError::Math(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for SessionError {}
