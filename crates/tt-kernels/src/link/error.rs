//! Why an operation on a link failed.

use tt_device::TransportError;
use tt_isa::eth::mover;

use super::ring::RingState;

#[cfg(doc)]
use super::Mover;

/// Why a link operation did not complete.
#[derive(Debug)]
pub enum LinkError {
    Transport(TransportError),
    /// The two chips name no cabled pair of tiles, or not the one asked for.
    NoLink(&'static str),
    /// A request the mover would refuse, refused here first.
    Invalid(&'static str),
    /// The mover reported [`mover::ERROR`].
    Mover {
        code: u32,
    },
    /// No acknowledgement within the deadline. The link may have dropped.
    TimedOut {
        seq: u32,
        acked: u32,
    },
    /// E1 did not reach its prologue.
    NotStarted,
    /// A ring did not write out the pages waited for within the deadline:
    /// both ends' counts, the sender's first ([`Mover::wait_ring`]). A
    /// doorbell short of the page (`ready`) is a credit never given.
    RingStalled {
        want: u32,
        sender: RingState,
        receiver: RingState,
    },
}

impl From<TransportError> for LinkError {
    fn from(e: TransportError) -> Self {
        LinkError::Transport(e)
    }
}

impl std::fmt::Display for LinkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LinkError::Transport(e) => write!(f, "{e}"),
            LinkError::NoLink(why) => write!(f, "no link: {why}"),
            LinkError::Invalid(why) => write!(f, "refused: {why}"),
            LinkError::Mover { code } => write!(
                f,
                "the E1 mover gave up with code {code} ({})",
                mover::error::name(*code)
            ),
            LinkError::TimedOut { seq, acked } => {
                write!(
                    f,
                    "transfer {seq} was not acknowledged (last acknowledged: {acked})"
                )
            }
            LinkError::NotStarted => write!(f, "E1 did not start"),
            LinkError::RingStalled {
                want,
                sender,
                receiver,
            } => {
                let why = if (sender.ready.wrapping_sub(*want) as i32) < 0 {
                    "its doorbell was not credited that far"
                } else {
                    "the pages did not move"
                };
                write!(
                    f,
                    "the ring did not write out {want} pages: {why} (sender {sender:?}, receiver {receiver:?})"
                )
            }
        }
    }
}

impl std::error::Error for LinkError {}

pub type Result<T> = std::result::Result<T, LinkError>;
