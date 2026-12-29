//! Which op ran where, and what each one moved across PCIe.
//!
//! Generated dispatch (`xtask/src/gen_burn.rs`) opens an [`enter`] guard
//! for native and unsupported methods. Async methods enter when polled.
//! Downloads and uploads (`server/client/transfer.rs`) are charged
//! to the innermost op running on the calling thread, and the tensor
//! constructors (`tensor.rs`) say whether an op's result was made on the
//! device or on the host. [`report`] is the process-wide table; [`with_report`]
//! is one thread's, for a gate.
//!
//! `TT_REPORT=1` prints the table at exit. `TT_STRICT=1` (or [`set_strict`],
//! or [`strictly`] for one thread's block)
//! turns a download caused by a host op -- the device had the data and a
//! host op needed it -- and a host-staged matmul into a panic naming the op,
//! except where a caller has said host work is intended ([`host_ok`]).
//! Reading a tensor back (`*_into_data`, transactions) is never a fallback.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, Once};
use std::time::Duration;

/// One op's counts. `on_device` and `on_host` count calls by where their
/// result was made; a call whose result is neither (a shape, a view of a
/// host tensor, a future) counts in `calls` only.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OpStat {
    pub op: &'static str,
    /// Implemented in `burn-tt`, or an explicit unsupported method.
    pub hand_written: bool,
    pub calls: u64,
    /// Jobs queued on the device's server thread while this op was the
    /// innermost one on the calling thread: device work, downloads and
    /// waits, not frees ([`server_report`] counts those).
    pub jobs: u64,
    pub on_device: u64,
    pub on_host: u64,
    pub downloads: u64,
    pub downloaded: u64,
    pub uploads: u64,
    pub uploaded: u64,
    /// Bytes a host-staged matmul copied to the device and back: operands
    /// that were not resident, per batch element (`ops/matmul.rs`'s batched path).
    pub staged: u64,
    /// Calls dispatched through the explicit matrix elementwise route.
    pub matrix_eltwise: u64,
    /// The stored `[rows, cols]` of the first tensor this op downloaded.
    pub first_download: Option<[usize; 2]>,
}

impl OpStat {
    /// Bytes this op moved across PCIe, all ways.
    pub fn moved(&self) -> u64 {
        self.downloaded + self.uploaded + self.staged
    }

    fn add(&mut self, o: &OpStat) {
        self.calls += o.calls;
        self.jobs += o.jobs;
        self.on_device += o.on_device;
        self.on_host += o.on_host;
        self.downloads += o.downloads;
        self.downloaded += o.downloaded;
        self.uploads += o.uploads;
        self.uploaded += o.uploaded;
        self.staged += o.staged;
        self.matrix_eltwise += o.matrix_eltwise;
        self.first_download = self.first_download.or(o.first_download);
    }
}

/// A snapshot: every op seen, most bytes moved first, then most host results.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report(pub Vec<OpStat>);

impl Report {
    pub fn op(&self, name: &str) -> Option<&OpStat> {
        self.0.iter().find(|s| s.op == name)
    }

    /// Bytes moved by every op.
    pub fn moved(&self) -> u64 {
        self.0.iter().map(OpStat::moved).sum()
    }

    /// The ops that produced a result on the host, or moved bytes: what is
    /// left to bring to the device. An op that makes a tensor from no tensor
    /// (`from_data`, `zeros`, `random`, ...) is left out unless it moved
    /// bytes: its host result is uploaded by whichever device op needs it.
    pub fn off_device(&self) -> impl Iterator<Item = &OpStat> {
        self.0
            .iter()
            .filter(|s| s.moved() > 0 || (s.on_host > 0 && !is_creation(s.op)))
    }

    fn from_map(m: &HashMap<&'static str, OpStat>) -> Report {
        let mut v: Vec<OpStat> = m.values().cloned().collect();
        v.sort_by(|a, b| {
            (b.moved(), b.on_host, b.calls, a.op).cmp(&(a.moved(), a.on_host, a.calls, b.op))
        });
        Report(v)
    }
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fn bytes(b: u64) -> String {
            match b {
                0 => "-".into(),
                b if b < 1 << 10 => format!("{b} B"),
                b if b < 1 << 20 => format!("{:.1} KiB", b as f64 / 1024.0),
                b => format!("{:.1} MiB", b as f64 / (1 << 20) as f64),
            }
        }
        writeln!(
            f,
            "{:<34} {:>5} {:>8} {:>8} {:>8} {:>8} {:>11} {:>11} {:>11}  first download",
            "op", "path", "calls", "jobs", "device", "host", "down", "up", "staged"
        )?;
        for s in &self.0 {
            writeln!(
                f,
                "{:<34} {:>5} {:>8} {:>8} {:>8} {:>8} {:>11} {:>11} {:>11}  {}",
                s.op,
                if s.hand_written { "tt" } else { "unsupported" },
                s.calls,
                s.jobs,
                s.on_device,
                s.on_host,
                bytes(s.downloaded),
                bytes(s.uploaded),
                bytes(s.staged),
                s.first_download
                    .map(|[r, c]| format!("[{r}, {c}]"))
                    .unwrap_or_default()
            )?;
        }
        Ok(())
    }
}

/// Every thread's counts.
static GLOBAL: Mutex<Option<HashMap<&'static str, OpStat>>> = Mutex::new(None);

struct Frame {
    op: &'static str,
    /// The part of `op` now running ([`part`]): jobs are charged to it
    /// instead of `op`.
    part: Option<&'static str>,
    /// Where the last tensor made inside this op (not inside a nested one)
    /// was made: `Some(true)` on the device. The last one is the result.
    made_on_device: Option<bool>,
}

thread_local! {
    static STACK: RefCell<Vec<Frame>> = const { RefCell::new(Vec::new()) };
    static LOCAL: RefCell<HashMap<&'static str, OpStat>> = RefCell::new(HashMap::new());
    static HOST_OK: Cell<u32> = const { Cell::new(0) };
    static STRICT_HERE: Cell<u32> = const { Cell::new(0) };
}

/// Apply `f` to `op`'s counts, on this thread's table and the global one.
fn bump(op: &'static str, hand_written: Option<bool>, f: impl Fn(&mut OpStat)) {
    let apply = |m: &mut HashMap<&'static str, OpStat>| {
        let s = m.entry(op).or_insert_with(|| OpStat {
            op,
            ..OpStat::default()
        });
        if let Some(h) = hand_written {
            s.hand_written = h;
        }
        f(s);
    };
    LOCAL.with(|l| apply(&mut l.borrow_mut()));
    apply(
        GLOBAL
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get_or_insert_with(HashMap::new),
    );
}

/// The op running on this thread, innermost first.
fn current() -> Option<&'static str> {
    STACK.with(|s| s.borrow().last().map(|f| f.op))
}

/// The op running on this thread when it is the only one: not an op composed inside another
/// (`rope`'s own adds).
pub(crate) fn outermost() -> Option<&'static str> {
    STACK.with(|s| match s.borrow().as_slice() {
        [f] => Some(f.op),
        _ => None,
    })
}

/// Charges what happens on this thread to `op` until dropped.
#[must_use]
pub struct OpGuard {
    op: &'static str,
}

/// Enter op `op` (`hand_written`: `burn-tt` implements it; otherwise it is
/// explicitly unsupported). Called by generated dispatch.
pub fn enter(op: &'static str, hand_written: bool) -> OpGuard {
    static AT_EXIT: Once = Once::new();
    AT_EXIT.call_once(|| {
        if std::env::var("TT_REPORT").is_ok_and(|v| v == "1") {
            extern "C" fn print() {
                eprintln!("burn-tt report (TT_REPORT=1):\n{}", report());
            }
            // SAFETY: registers a plain `extern "C"` function with no
            // arguments, as `atexit` requires.
            unsafe { libc::atexit(print) };
        }
    });
    STACK.with(|s| {
        s.borrow_mut().push(Frame {
            op,
            part: None,
            made_on_device: None,
        })
    });
    bump(op, Some(hand_written), |s| s.calls += 1);
    OpGuard { op }
}

impl Drop for OpGuard {
    fn drop(&mut self) {
        let made = STACK.with(|s| s.borrow_mut().pop().and_then(|f| f.made_on_device));
        match made {
            Some(true) => bump(self.op, None, |s| s.on_device += 1),
            Some(false) => bump(self.op, None, |s| s.on_host += 1),
            None => {}
        }
    }
}

pub(crate) fn matrix_eltwise() {
    bump(current().unwrap_or(OUTSIDE), None, |s| {
        s.matrix_eltwise += 1
    });
}

/// A tensor was made, on the device or on the host, inside the current op.
pub(crate) fn made(on_device: bool) {
    STACK.with(|s| {
        if let Some(f) = s.borrow_mut().last_mut() {
            f.made_on_device = Some(on_device);
        }
    });
}

/// The name a transfer outside every op is charged to: a tensor built by a
/// caller with `burn-tt`'s own API rather than through Burn.
const OUTSIDE: &str = "(outside an op)";

/// Ops that make a tensor from no tensor operand.
fn is_creation(op: &str) -> bool {
    [
        "_from_data",
        "_zeros",
        "_ones",
        "_full",
        "_empty",
        "_random",
        "_arange",
        "_arange_step",
    ]
    .iter()
    .any(|s| op.ends_with(s))
}

/// Ops whose download is the caller reading a result, never a fallback.
fn is_readback(op: &str) -> bool {
    op.ends_with("_into_data") || op == "tr_execute"
}

/// Charges the jobs the innermost op queues to `name`, one part of a composed
/// op (`"attention/qk"`), until dropped: the jobs and their server time get a
/// row of their own instead of the op's, so the parts sum to what the op alone
/// counted. Calls and where the result was made stay the op's.
pub(crate) fn part(name: &'static str) -> PartGuard {
    let previous = STACK.with(|s| s.borrow_mut().last_mut().map(|f| f.part.replace(name)));
    PartGuard { previous }
}

/// Restores the enclosing part ([`part`]) when dropped.
#[must_use]
pub(crate) struct PartGuard {
    previous: Option<Option<&'static str>>,
}

impl Drop for PartGuard {
    fn drop(&mut self) {
        if let Some(previous) = self.previous {
            STACK.with(|s| {
                if let Some(f) = s.borrow_mut().last_mut() {
                    f.part = previous;
                }
            });
        }
    }
}

thread_local! {
    /// What every job queued on this thread is charged to while set ([`charge`]), whichever op
    /// queues it.
    static CHARGED: Cell<Option<&'static str>> = const { Cell::new(None) };
}

/// Charges every job queued on this thread to `name` until dropped, whichever ops queue them: a
/// composed path run in place of one op (`"attention/partials composed"`), named as one row in the
/// report, in a capture's records and in the profile instead of as its parts' ops. Calls and where
/// results were made stay each op's.
pub(crate) fn charge(name: &'static str) -> ChargeGuard {
    ChargeGuard {
        previous: CHARGED.with(|c| c.replace(Some(name))),
    }
}

/// Restores the enclosing charge ([`charge`]) when dropped.
#[must_use]
pub(crate) struct ChargeGuard {
    previous: Option<&'static str>,
}

impl Drop for ChargeGuard {
    fn drop(&mut self) {
        CHARGED.with(|c| c.set(self.previous));
    }
}

/// A job is being queued on a server thread: charge it to the innermost op
/// on this thread (or the part of it running, [`part`]), and return that name
/// for [`served`]. A job queued outside every op (a trace's capture, a
/// caller's own `burn-tt` API) is timed under [`OUTSIDE`] and counted in no
/// op's row.
pub(crate) fn queued() -> &'static str {
    if let Some(name) = CHARGED.with(Cell::get) {
        bump(name, Some(true), |s| s.jobs += 1);
        return name;
    }
    let charged = STACK.with(|s| s.borrow().last().map(|f| (f.part, f.op)));
    match charged {
        Some((Some(part), _)) => {
            bump(part, Some(true), |s| s.jobs += 1);
            part
        }
        Some((None, op)) => {
            bump(op, None, |s| s.jobs += 1);
            op
        }
        None => OUTSIDE,
    }
}

/// What a server thread spent on the jobs queued by one op.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ServerStat {
    pub op: &'static str,
    pub jobs: u64,
    /// Wall time on the server thread, from a job's start to its end: the
    /// host work that builds and enqueues device work, and any wait inside.
    pub time: Duration,
}

/// Every server thread's time, by the op that queued the job.
static SERVER: Mutex<Option<HashMap<&'static str, ServerStat>>> = Mutex::new(None);

/// The name a buffer free is charged to on the server thread.
pub(crate) const FREE: &str = "(free)";

/// A server thread finished a job that `op` queued, after `time`.
pub(crate) fn served(op: &'static str, time: Duration) {
    let mut m = SERVER.lock().unwrap_or_else(|p| p.into_inner());
    let s = m
        .get_or_insert_with(HashMap::new)
        .entry(op)
        .or_insert_with(|| ServerStat {
            op,
            ..ServerStat::default()
        });
    s.jobs += 1;
    s.time += time;
}

/// Server-thread time by the op that queued each job, most time first. It is
/// process-wide and asynchronous: a job is counted once it has run, so wait for
/// the device (a readback, `Backend::sync`) before reading it.
pub fn server_report() -> Vec<ServerStat> {
    let m = SERVER.lock().unwrap_or_else(|p| p.into_inner());
    let mut v: Vec<ServerStat> = m.iter().flat_map(|m| m.values().cloned()).collect();
    v.sort_by(|a, b| (b.time, a.op).cmp(&(a.time, b.op)));
    v
}

/// Forget the server-thread times counted so far.
pub fn server_report_reset() {
    *SERVER.lock().unwrap_or_else(|p| p.into_inner()) = None;
}

/// A tensor of stored `[rows, cols]` was downloaded.
pub(crate) fn downloaded(rows: usize, cols: usize) {
    downloaded_width(rows, cols, 4);
}

pub(crate) fn downloaded_width(rows: usize, cols: usize, width: usize) {
    let op = current().unwrap_or(OUTSIDE);
    let bytes = (rows * cols * width) as u64;
    bump(op, None, |s| {
        s.downloads += 1;
        s.downloaded += bytes;
        s.first_download.get_or_insert([rows, cols]);
    });
    if refuses() && !is_readback(op) {
        panic!(
            "burn-tt strict mode: `{op}` downloaded a [{rows}, {cols}] device tensor to \
             run on the host. Bring the op to the device, or wrap intended host work \
             in burn_tt::host_ok(..)\n{}",
            report_of_thread()
        );
    }
}

/// A tensor of stored `[rows, cols]` was uploaded.
pub(crate) fn uploaded(rows: usize, cols: usize) {
    uploaded_width(rows, cols, 4);
}

pub(crate) fn uploaded_width(rows: usize, cols: usize, width: usize) {
    uploaded_bytes((rows * cols * width) as u64);
}

/// A tensor uploaded as `bytes` (a packed one's tiles).
pub(crate) fn uploaded_bytes(bytes: u64) {
    let op = current().unwrap_or(OUTSIDE);
    bump(op, None, |s| {
        s.uploads += 1;
        s.uploaded += bytes;
    });
}

/// A native reduction staged its input, column result and scalar through L1.
pub(crate) fn staged_reduce([rows, cols]: [usize; 2]) {
    let op = current().unwrap_or(OUTSIDE);
    // Input, column-reduction readback and reupload, scalar readback.
    let bytes = ((rows * cols + 2 * rows + 1) * 4) as u64;
    bump(op, None, |s| s.staged += bytes);
    if refuses() {
        panic!("burn-tt strict mode: `{op}` staged a native full reduction through the host (engine has no resident tensor storage)");
    }
}

/// A matmul staged its operands through the host: `bytes` up and back.
pub(crate) fn staged(mkn: [usize; 3]) {
    let op = current().unwrap_or(OUTSIDE);
    let [m, k, n] = mkn;
    let bytes = ((m * k + k * n + m * n) * 4) as u64;
    bump(op, None, |s| s.staged += bytes);
    if refuses() {
        panic!(
            "burn-tt strict mode: `{op}` staged a [{m}, {k}] @ [{k}, {n}] matmul through \
             the host (operands not resident as matrices). Wrap intended host work in \
             burn_tt::host_ok(..)"
        );
    }
}

/// Everything every thread has done so far.
pub fn report() -> Report {
    Report::from_map(
        GLOBAL
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get_or_insert_with(HashMap::new),
    )
}

fn report_of_thread() -> Report {
    LOCAL.with(|l| Report::from_map(&l.borrow()))
}

/// Forget everything counted so far, on every thread's global table and on
/// this thread's.
pub fn report_reset() {
    *GLOBAL.lock().unwrap_or_else(|p| p.into_inner()) = None;
    LOCAL.with(|l| l.borrow_mut().clear());
}

/// Run `f` and return what *this thread's* ops did during it: exact for a
/// gate, whatever other test threads do meanwhile.
pub fn with_report<R>(f: impl FnOnce() -> R) -> (R, Report) {
    let before = LOCAL.with(|l| l.borrow().clone());
    let r = f();
    let after = LOCAL.with(|l| l.borrow().clone());
    let mut diff: HashMap<&'static str, OpStat> = HashMap::new();
    for (op, a) in &after {
        let b = before.get(op).cloned().unwrap_or_default();
        let d = OpStat {
            op,
            hand_written: a.hand_written,
            calls: a.calls - b.calls,
            jobs: a.jobs - b.jobs,
            on_device: a.on_device - b.on_device,
            on_host: a.on_host - b.on_host,
            downloads: a.downloads - b.downloads,
            downloaded: a.downloaded - b.downloaded,
            uploads: a.uploads - b.uploads,
            uploaded: a.uploaded - b.uploaded,
            staged: a.staged - b.staged,
            matrix_eltwise: a.matrix_eltwise - b.matrix_eltwise,
            first_download: if a.downloads > b.downloads {
                a.first_download
            } else {
                None
            },
        };
        if d.calls > 0 || d.jobs > 0 || d.moved() > 0 {
            diff.entry(op).or_default().add(&d);
            diff.get_mut(op).expect("inserted").op = op;
            diff.get_mut(op).expect("inserted").hand_written = a.hand_written;
        }
    }
    (r, Report::from_map(&diff))
}

/// Run `f` with strict mode's panics off on this thread: host work the caller
/// intends, such as a loss that has no device kernel yet. Still counted.
pub fn host_ok<R>(f: impl FnOnce() -> R) -> R {
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            HOST_OK.with(|h| h.set(h.get() - 1));
        }
    }
    HOST_OK.with(|h| h.set(h.get() + 1));
    let _restore = Restore;
    f()
}

/// Run `f` in strict mode on this thread only, whatever the process-wide
/// setting: what a gate uses to say a block of ops moves nothing it should
/// not, without changing what other test threads may do.
pub fn strictly<R>(f: impl FnOnce() -> R) -> R {
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            STRICT_HERE.with(|h| h.set(h.get() - 1));
        }
    }
    STRICT_HERE.with(|h| h.set(h.get() + 1));
    let _restore = Restore;
    f()
}

/// Does a device error panic here rather than come back as an `Err`: strict,
/// on this thread or process-wide? [`host_ok`] does not matter, since it
/// permits host work, not failures.
pub(crate) fn strict_here() -> bool {
    STRICT_HERE.with(Cell::get) > 0 || strict()
}

/// Does a fallback here panic: strict, and not inside [`host_ok`]?
fn refuses() -> bool {
    (STRICT_HERE.with(Cell::get) > 0 || strict()) && HOST_OK.with(Cell::get) == 0
}

/// The process-wide strict state, with the same `u8` values the environment
/// knob and [`set_strict`] have always used.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StrictState {
    Unset = 0,
    Off = 1,
    On = 2,
}

impl StrictState {
    fn from_stored(v: u8) -> Self {
        match v {
            0 => Self::Unset,
            1 => Self::Off,
            2 => Self::On,
            // Every writer stores one of the three; keep the old `v == 2`
            // reading for any other value.
            _ => Self::Off,
        }
    }
}

/// Turn strict mode on or off for the process (`TT_STRICT=1` sets it on).
pub fn set_strict(on: bool) {
    let state = if on {
        StrictState::On
    } else {
        StrictState::Off
    };
    STRICT.store(state as u8, Ordering::Relaxed);
}

/// Is strict mode on ([`set_strict`], or `TT_STRICT=1`)?
pub fn strict() -> bool {
    match StrictState::from_stored(STRICT.load(Ordering::Relaxed)) {
        StrictState::Unset => {
            let on = std::env::var("TT_STRICT").is_ok_and(|v| v == "1");
            let state = if on {
                StrictState::On
            } else {
                StrictState::Off
            };
            STRICT.store(state as u8, Ordering::Relaxed);
            on
        }
        StrictState::On => true,
        StrictState::Off => false,
    }
}

static STRICT: AtomicU8 = AtomicU8::new(StrictState::Unset as u8);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_stored_values_keep_the_env_contract() {
        assert_eq!(StrictState::Unset as u8, 0);
        assert_eq!(StrictState::Off as u8, 1);
        assert_eq!(StrictState::On as u8, 2);
        assert_eq!(StrictState::from_stored(0), StrictState::Unset);
        assert_eq!(StrictState::from_stored(1), StrictState::Off);
        assert_eq!(StrictState::from_stored(2), StrictState::On);
        assert_eq!(StrictState::from_stored(u8::MAX), StrictState::Off);
    }

    #[test]
    fn transfers_are_charged_to_the_innermost_op_and_results_to_their_op() {
        let ((), r) = with_report(|| {
            let _outer = enter("outer_op", true);
            uploaded(32, 32);
            {
                let _inner = enter("inner_op", false);
                downloaded(64, 10);
                made(false);
            }
            made(true);
        });
        let outer = r.op("outer_op").unwrap();
        assert_eq!(
            (outer.calls, outer.on_device, outer.on_host, outer.uploaded),
            (1, 1, 0, 32 * 32 * 4)
        );
        let inner = r.op("inner_op").unwrap();
        assert_eq!(
            (
                inner.calls,
                inner.on_host,
                inner.downloaded,
                inner.hand_written
            ),
            (1, 1, 64 * 10 * 4, false)
        );
        assert_eq!(inner.first_download, Some([64, 10]));
        assert_eq!(r.0[0].op, "outer_op", "most bytes first:\n{r}");
    }

    #[test]
    fn a_job_is_charged_to_the_innermost_op_and_timed_under_it() {
        let ((), r) = with_report(|| {
            let _outer = enter("job_outer_op", true);
            let op = queued();
            assert_eq!(op, "job_outer_op");
            served(op, Duration::from_micros(7));
            {
                let _inner = enter("job_inner_op", true);
                served(queued(), Duration::from_micros(5));
                served(queued(), Duration::from_micros(5));
            }
        });
        assert_eq!(r.op("job_outer_op").unwrap().jobs, 1);
        assert_eq!(r.op("job_inner_op").unwrap().jobs, 2);
        let server = server_report();
        let inner = server.iter().find(|s| s.op == "job_inner_op").unwrap();
        assert!(inner.jobs >= 2 && inner.time >= Duration::from_micros(10));
    }

    #[test]
    fn a_readback_is_not_a_fallback_and_host_ok_allows_one() {
        let caught = strictly(|| {
            {
                let _g = enter("float_into_data", true);
                downloaded(1, 1);
            }
            host_ok(|| {
                let _g = enter("float_gather", false);
                downloaded(1, 1);
            });
            std::panic::catch_unwind(|| {
                let _g = enter("float_gather", false);
                downloaded(1, 1);
            })
        });
        let msg = caught.unwrap_err();
        let msg = msg
            .downcast_ref::<String>()
            .expect("a formatted panic message");
        assert!(msg.contains("`float_gather`"), "{msg}");
    }
}
