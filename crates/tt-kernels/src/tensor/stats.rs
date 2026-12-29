//! Host wall-clock time in each stage of the DRAM ops, process-wide: where a
//! device-resident op's time goes. Read with [`stats::take`].

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

static TIMES: Mutex<BTreeMap<&'static str, (u64, Duration)>> = Mutex::new(BTreeMap::new());

pub(crate) fn timed<R>(what: &'static str, f: impl FnOnce() -> R) -> R {
    let t0 = Instant::now();
    let r = f();
    let d = t0.elapsed();
    let mut t = TIMES.lock().unwrap_or_else(|p| p.into_inner());
    let e = t.entry(what).or_default();
    e.0 += 1;
    e.1 += d;
    r
}

/// Every stage's calls and time since the last call, and reset.
pub fn take() -> Vec<(&'static str, u64, Duration)> {
    let mut t = TIMES.lock().unwrap_or_else(|p| p.into_inner());
    std::mem::take(&mut *t)
        .into_iter()
        .map(|(k, (n, d))| (k, n, d))
        .collect()
}
