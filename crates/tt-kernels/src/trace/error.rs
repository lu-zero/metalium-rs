//! Why a trace operation was refused.

use super::CaptureFailure;

/// Why a trace operation was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TraceError {
    /// A capture is already open.
    Capturing,
    /// No capture is open.
    NotCapturing,
    /// No trace by this id (never made, or released).
    Unknown(u64),
    /// The tiles have been reset or a mover restarted since the capture: the
    /// programs, descriptors and counters it was made against are gone.
    Stale,
    /// [`TraceError::Stale`] at the end of a capture, because an op failed on the card meanwhile and
    /// its recovery reset tiles (why it failed): nothing was kept, and every trace captured before
    /// the failure is stale too.
    Lost(String),
    /// A host transfer during the capture -- `what` -- which a replay could
    /// not repeat.
    HostTransfer(&'static str),
    /// Traces queue on the movers: the session must be batching
    /// (`Session::set_batching`).
    NotBatching,
    /// A kernel whose programs the program cache does not admit: the host
    /// stages those itself, which a replay cannot.
    NotResident,
    /// A capture with nothing in it.
    Empty,
    /// A planned capture that is not its plan's (`Session::begin_trace_planned`): why. Nothing
    /// was kept; what its run wrote to the state is the plain trace's to restore.
    Planned(String),
    /// A list's programs did not fit a unit's program cache, though its bytes did: the capture's
    /// own programs lay scattered where other traces' had been (`why`). Nothing was kept; taken
    /// again after `Session::clear_unprotected_programs`, its programs pack from
    /// the cache's base.
    ProgramsScattered(String),
    /// A list's programs did not fit a unit's program cache because the capture's own programs
    /// there fill it (`why`). Nothing was kept; taken again with `Session::set_spread_capture`
    /// on, the ops between products put their programs on other units.
    ProgramsCrowded(String),
    /// Tensors that outlive the capture lie in other traces' scratch, which those traces' replays write
    /// (`Session::set_scratch_sharing`; how many). Nothing was kept; the next capture keeps them out of it.
    Outlived(usize),
    /// A joined op whose parts race (`crate::barriers::check_parts`): a part reads or writes, on
    /// one unit, what another part wrote on another, with no barrier between them (why). Nothing
    /// was kept.
    UnorderedParts(String),
    /// Captured op `op` (`label`, `what`) planned L1 up to `top` (0: its layout was not planned
    /// while captured, so its need is unknown), past the persistent region's base `base`
    /// (`Session::set_l1_region`).
    IntoRegion {
        op: usize,
        label: &'static str,
        what: &'static str,
        top: u64,
        base: u64,
    },
}

/// Why a capture that ends keeps nothing, if it does: an op that `failed` in it, and whether the
/// session's epoch moved since it began (`stale`) with, where a failure on the card moved it, that
/// failure (`lost`). The failure is told before what it led to: a stale capture that named neither
/// sent its reader after the resets instead (`1798240502`).
pub(crate) fn refusal(
    stale: bool,
    lost: Option<String>,
    failed: Option<CaptureFailure>,
) -> Option<crate::tensor::TensorError> {
    use CaptureFailure::{Crowded, Other, Scattered};
    if stale {
        let failed = failed.map(|(Other(why) | Scattered(why) | Crowded(why))| why);
        let why = match (failed, lost) {
            (Some(failed), Some(lost)) if !failed.contains(&lost) => {
                Some(format!("{failed}; on the card: {lost}"))
            }
            (failed, lost) => failed.or(lost),
        };
        return Some(why.map_or(TraceError::Stale, TraceError::Lost).into());
    }
    Some(match failed? {
        Scattered(why) => TraceError::ProgramsScattered(format!(
            "an op failed during the trace capture ({why}): nothing was kept; taken again once \
             other traces' programs are evicted (`Session::clear_unprotected_programs`), its \
             programs pack"
        ))
        .into(),
        Crowded(why) => TraceError::ProgramsCrowded(format!(
            "an op failed during the trace capture ({why}): nothing was kept; taken again with its \
             small ops dealt from other units (`Session::set_spread_capture`), its programs may fit"
        ))
        .into(),
        Other(why) => crate::tensor::TensorError::Shape(format!(
            "an op failed during the trace capture ({why}): nothing was kept"
        )),
    })
}

impl core::fmt::Display for TraceError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            TraceError::Capturing => write!(f, "a trace capture is already open"),
            TraceError::NotCapturing => write!(f, "no trace capture is open"),
            TraceError::Unknown(id) => write!(f, "no trace {id}: never made, or released"),
            TraceError::Stale => write!(
                f,
                "the trace is stale: a tile was reset or a data mover restarted since it was \
                 captured, so the programs and counters it names are gone; capture it again"
            ),
            TraceError::Lost(why) => write!(
                f,
                "an op failed on the card during the trace capture ({why}): nothing was kept, and \
                 its recovery made every trace captured before it stale; capture them again"
            ),
            TraceError::HostTransfer(what) => write!(
                f,
                "a {what} during a trace capture: a replay runs device work only and could \
                 not repeat it; end the capture before reading results"
            ),
            TraceError::NotBatching => write!(
                f,
                "traces run from the data movers' queues: turn batching on (Session::set_batching)"
            ),
            TraceError::NotResident => write!(
                f,
                "a kernel too large for the program cache: the host stages it itself, which \
                 a replay cannot do"
            ),
            TraceError::Empty => write!(f, "the capture ran no device work"),
            TraceError::Planned(why) => write!(f, "the planned capture is not its plan's: {why}"),
            TraceError::ProgramsScattered(why) | TraceError::ProgramsCrowded(why) => {
                f.write_str(why)
            }
            TraceError::Outlived(n) => write!(
                f,
                "{n} tensors that outlive the capture lie in other traces' scratch: nothing was kept; \
                 taken again, they are kept out of it"
            ),
            TraceError::UnorderedParts(why) => {
                write!(f, "a joined op's parts are not ordered: {why}")
            }
            TraceError::IntoRegion {
                op,
                label,
                what,
                top,
                base,
            } => match top {
                0 => write!(
                    f,
                    "captured op {op} ({label}, {what}) did not plan its L1 layout while captured, \
                     so whether it stays below the persistent region at {base:#x} is unknown"
                ),
                _ => write!(
                    f,
                    "captured op {op} ({label}, {what}) plans L1 up to {top:#x}, into the \
                     persistent region at {base:#x}"
                ),
            },
        }
    }
}
