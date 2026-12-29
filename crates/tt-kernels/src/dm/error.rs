//! Why a mover's operation failed.

use tt_device::TransportError;
use tt_isa::dm::{self};

use super::WriteNoc;

#[cfg(doc)]
use super::DataMover;

/// Why a data-mover operation did not complete.
#[derive(Debug)]
pub enum DmError {
    Transport(TransportError),
    /// A descriptor the mover would refuse, refused here first, with its
    /// `tt_isa::dm::error` code.
    Invalid(u32),
    /// The mover refused the descriptor with this code.
    Mover(u32),
    /// Not finished within the deadline. `stuck`: what the list it waited on held and the tile's
    /// credit words, read on the time-out path only ([`DataMover::stuck_list`]); empty where it
    /// was not read.
    TimedOut {
        seq: u32,
        done: u32,
        stuck: String,
    },
    /// B did not reach its prologue.
    NotStarted,
    /// The write NoC asked for is one this mover's image does not have: only
    /// NC writes on NoC #1 (`tt_isa::dm::write_noc`); B writes on NoC #0.
    WriteNoc {
        mover: dm::Mover,
        noc: WriteNoc,
    },
    /// Queued list `list` failed with this code (`tt_isa::dm::QUEUE_ERROR`);
    /// the queue has stopped.
    Queued {
        list: u32,
        code: u32,
    },
    /// The mover's list ring (`ring` entries, `tt_isa::dm::LIST_MAX`, and its
    /// `tt_isa::dm::QUEUE_LEN` slots) has no room for `need` more entries
    /// unless list `held` finishes first, and `held` waits for the host
    /// ([`DataMover::enqueue_held`]: a gate the host opens after queueing):
    /// waiting would never end. Queue less, or open the gate
    /// ([`DataMover::release_held`]) first.
    RingFull {
        need: u32,
        ring: u32,
        held: u32,
    },
    /// List `seq` made no progress (last finished: `done`) while another unit's queue had
    /// stopped on a refusal ([`DataMover::drain_watching`]): this unit waits, at a barrier, for a
    /// unit that will never arrive. The refusal is the other unit's to report.
    PeerRefused {
        seq: u32,
        done: u32,
    },
    /// The mover's own words (`[SEQ, DONE, ERROR, QUEUE_HEAD, QUEUE_DONE, QUEUE_ERROR,
    /// QUEUE_ERROR_AT]`) were not all zero once its image ran, though the host zeroed them with
    /// the core held ([`DataMover::start_on`]): something else wrote them.
    Unsettled {
        words: [u32; 7],
    },
}

impl From<TransportError> for DmError {
    fn from(e: TransportError) -> Self {
        DmError::Transport(e)
    }
}

impl std::fmt::Display for DmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DmError::Transport(e) => write!(f, "{e}"),
            DmError::Invalid(c) => write!(
                f,
                "descriptor refused before submission (code {c}, {})",
                tt_isa::dm::error::name(*c)
            ),
            DmError::Mover(c) => write!(
                f,
                "the data mover refused the descriptor (code {c}, {})",
                tt_isa::dm::error::name(*c)
            ),
            DmError::TimedOut { seq, done, stuck } => {
                write!(f, "descriptor {seq} did not finish (last finished: {done})")?;
                if !stuck.is_empty() {
                    write!(f, "; {stuck}")?;
                }
                Ok(())
            }
            DmError::NotStarted => write!(f, "RISCV B did not start the data mover"),
            DmError::WriteNoc { mover, noc } => {
                write!(f, "{:?} writes on NoC #0 only; {noc:?} is NC's", mover.core)
            }
            DmError::Queued { list, code } => {
                write!(
                    f,
                    "queued list {list} failed (code {code}, {}); the queue has stopped",
                    tt_isa::dm::error::name(*code)
                )?;
                if *list == 0 {
                    // The mover's own refusal names the list, from 1.
                    write!(
                        f,
                        " (no failed list: an error word the mover did not write)"
                    )?;
                }
                Ok(())
            }
            DmError::Unsettled { words } => write!(
                f,
                "the data mover's words [seq done error queue_head queue_done queue_error \
                 queue_error_at] were {words:x?} once it started, after the host zeroed them"
            ),
            DmError::PeerRefused { seq, done } => write!(
                f,
                "descriptor {seq} waits (last finished: {done}) behind another unit's queue, \
                 stopped on a refusal"
            ),
            DmError::RingFull { need, ring, held } => write!(
                f,
                "the mover's {ring}-entry list ring has no room for {need} more entries until \
                 list {held} finishes, and list {held} waits for the host (a gate not yet \
                 opened): queue less, or open the gate first"
            ),
        }
    }
}

impl std::error::Error for DmError {}

pub type Result<T> = std::result::Result<T, DmError>;
