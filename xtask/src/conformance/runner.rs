//! Running the selection many tests at a time, the slowest of the last run first.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use super::{Matmul, Opts};
use crate::silicon::{unix_secs, Log};
use crate::testrun::{run_one, Built, Verdict};

pub(super) struct Ran {
    pub(super) full: String,
    pub(super) verdict: Verdict,
    secs: f64,
    pub(super) out: PathBuf,
}

/// Each test's last time on this lane, from [`write_times`]; empty when there is none.
pub(super) fn read_times(path: &Path) -> BTreeMap<String, f64> {
    fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| {
            let (name, secs) = l.split_once('\t')?;
            Some((name.to_string(), secs.parse().ok()?))
        })
        .collect()
}

/// Record every test's time, for the next run's order. Best effort: a run without it
/// is only slower.
pub(super) fn write_times(path: &Path, ran: &[Ran]) {
    let mut times = read_times(path);
    times.extend(ran.iter().map(|r| (r.full.clone(), r.secs)));
    let text: String = times
        .iter()
        .map(|(name, secs)| format!("{name}\t{secs:.2}\n"))
        .collect();
    let _ = fs::write(path, text);
}

/// The order to start the selection in: longest last time first, a test with none
/// after them in suite order. Results and outputs keep suite order regardless.
pub(super) fn slowest_first(
    selection: &[(String, Built, String)],
    times: &BTreeMap<String, f64>,
) -> Vec<usize> {
    let mut order: Vec<usize> = (0..selection.len()).collect();
    order.sort_by(|&a, &b| {
        let t = |i: usize| times.get(&selection[i].0).copied().unwrap_or(0.0);
        t(b).total_cmp(&t(a))
    });
    order
}

/// Run the selection `o.jobs` at a time, each test in its own process, starting
/// them in `order`.
pub(super) fn run_all(
    o: &Opts,
    selection: &[(String, Built, String)],
    order: &[usize],
    limits: &BTreeMap<String, Duration>,
    out_dir: &Path,
    log: Option<&Mutex<Log>>,
) -> Vec<Ran> {
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<Ran>>> = Mutex::new((0..selection.len()).map(|_| None).collect());
    let mut env: Vec<(&str, String)> = vec![("TT_REPORT", "1".into())];
    if o.strict {
        env.push(("TT_STRICT", "1".into()));
    }
    if o.matmul == Matmul::Exact {
        env.push(("TT_EXACT_MATMUL", "1".into()));
    }
    if o.matmul == Matmul::Accurate {
        env.push(("TT_ACCURATE_MATMUL", "1".into()));
    }
    // One test per CPU already: burn-flex's rayon pool in each would make that N x N threads.
    if o.jobs > 1 {
        env.push(("RAYON_NUM_THREADS", "1".into()));
    }
    std::thread::scope(|scope| {
        for _ in 0..o.jobs.min(selection.len()) {
            scope.spawn(|| loop {
                let Some(&i) = order.get(next.fetch_add(1, Ordering::SeqCst)) else {
                    return;
                };
                let (full, bin, test) = &selection[i];
                // Long names are cut, and the index keeps them distinct.
                let stem: String = full.replace("::", "__").chars().take(150).collect();
                let out = out_dir.join(format!("{i:04}-{stem}.txt"));
                let started = Instant::now();
                if let Some(log) = log {
                    let _ = log
                        .lock()
                        .unwrap()
                        .line(&format!("{} START {full}", unix_secs()));
                }
                let limit = limits.get(full).copied().unwrap_or(o.timeout);
                let verdict = run_one(&bin.exe, test, &bin.dir, &env, limit, &out)
                    // A harness failure is not a pass.
                    .unwrap_or(Verdict::Fail);
                if let Some(log) = log {
                    let _ = log.lock().unwrap().line(&format!(
                        "{} END {full} {verdict} {:.2}s",
                        unix_secs(),
                        started.elapsed().as_secs_f64()
                    ));
                }
                let ran = Ran {
                    full: full.clone(),
                    verdict,
                    secs: started.elapsed().as_secs_f64(),
                    out,
                };
                results.lock().unwrap()[i] = Some(ran);
                let n = done.fetch_add(1, Ordering::SeqCst) + 1;
                if n % 200 == 0 || n == selection.len() {
                    println!("  {n}/{}", selection.len());
                }
            });
        }
    });
    let ran: Vec<Ran> = results
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|r| r.expect("every test ran"))
        .collect();
    // Suite order is kept, so a failure is found where it ran; name the slowest.
    let slowest = ran
        .iter()
        .max_by(|a, b| a.secs.total_cmp(&b.secs))
        .map(|r| format!("slowest: {:.1}s {}", r.secs, r.full));
    if let Some(s) = slowest {
        println!("{s}");
    }
    ran
}
