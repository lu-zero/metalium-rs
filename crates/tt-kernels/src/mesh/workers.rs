//! The threads kept to run the cards' parts of one call at once.

#[cfg(doc)]
use super::Mesh;

/// A job for [`Worker`]: one card's part of one [`Mesh::each_card`], its
/// borrows' lifetimes erased (see [`fan`]).
type Job = Box<dyn FnOnce() + Send + 'static>;

/// One persistent thread that runs jobs one at a time and reports each one's
/// end (a panic included) on `done`.
pub(super) struct Worker {
    jobs: Option<std::sync::mpsc::Sender<Job>>,
    done: std::sync::mpsc::Receiver<std::thread::Result<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Worker {
    /// Card `card`'s.
    pub(super) fn spawn(card: usize) -> Worker {
        let (jobs, rx) = std::sync::mpsc::channel::<Job>();
        let (tx, done) = std::sync::mpsc::channel();
        let thread = std::thread::Builder::new()
            .name(format!("mesh card {card}"))
            .spawn(move || {
                for job in rx {
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
                    if tx.send(r).is_err() {
                        return;
                    }
                }
            })
            .expect("a mesh card's thread");
        Worker {
            jobs: Some(jobs),
            done,
            thread: Some(thread),
        }
    }
}

/// `f(c, items[c])` for every item at once: the first on this thread, item `c` on
/// `workers[c - 1]`; the results, in order. A panic in any is raised here once
/// all have ended.
pub(super) fn fan<A: Send, R: Send>(
    workers: &[Worker],
    items: &mut [&mut A],
    f: &(impl Fn(usize, &mut A) -> R + Sync),
) -> Vec<R> {
    let Some((first, rest)) = items.split_first_mut() else {
        return Vec::new();
    };
    assert!(
        workers.len() >= rest.len(),
        "a worker an item past the first"
    );
    let mut others: Vec<Option<R>> = rest.iter().map(|_| None).collect();
    let r0 = {
        // Dropped before `others`, on every path out of this block.
        let mut joined: Vec<Joined> = Vec::with_capacity(rest.len());
        for (i, ((worker, item), slot)) in workers.iter().zip(rest).zip(&mut others).enumerate() {
            let item: &mut A = item;
            let job: Box<dyn FnOnce() + Send + '_> = Box::new(move || *slot = Some(f(i + 1, item)));
            // SAFETY: the job borrows its item, its slot of `others` and `f` for this call
            // only. `joined` waits, on every path out of this block (a panic in the first
            // part or in a later send included, through its `Drop`), until the worker has run
            // the job and dropped it, so no borrow outlives what it borrows; and nothing else
            // touches them meanwhile (each job has its own item and slot, the first part
            // `first` only). The scoped-thread pattern, with threads kept instead of spawned a
            // call.
            let job: Job = unsafe { std::mem::transmute(job) };
            let jobs = worker.jobs.as_ref().expect("a live worker");
            jobs.send(job).expect("a mesh card's thread");
            joined.push(Joined {
                done: &worker.done,
                finished: false,
            });
        }
        let r0 = f(0, first);
        let mut panicked = None;
        for j in &mut joined {
            if let Err(panic) = j.wait() {
                panicked.get_or_insert(panic);
            }
        }
        if let Some(panic) = panicked {
            std::panic::resume_unwind(panic);
        }
        r0
    };
    let others = others.into_iter().map(|r| r.expect("every part ran"));
    std::iter::once(r0).chain(others).collect()
}

impl Drop for Worker {
    fn drop(&mut self) {
        // Closing the channel ends the thread's loop.
        self.jobs.take();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Waits, when dropped, for the job a [`Worker`] was sent: what makes the
/// job's borrows sound, on every path out of [`fan`] (a panic in card 0's
/// part included).
struct Joined<'a> {
    done: &'a std::sync::mpsc::Receiver<std::thread::Result<()>>,
    /// The job's end has been received.
    finished: bool,
}

impl Joined<'_> {
    /// The job's end, once: a panic in it, or the thread gone, as `Err`.
    fn wait(&mut self) -> std::thread::Result<()> {
        if self.finished {
            return Ok(());
        }
        self.finished = true;
        self.done
            .recv()
            .unwrap_or_else(|_| Err(Box::new("a mesh card's thread is gone")))
    }
}

impl Drop for Joined<'_> {
    fn drop(&mut self) {
        let _ = self.wait();
    }
}

#[cfg(test)]
mod worker {
    use super::{fan, Worker};

    #[test]
    fn the_parts_run_at_once_on_kept_threads() {
        for n in 1..=4 {
            let w: Vec<Worker> = (1..n).map(Worker::spawn).collect();
            let mut items = vec![vec![0u32]; n];
            // Each part waits for the others: run one after the other, this
            // would never return.
            let meet = std::sync::Barrier::new(n);
            let ids = fan(
                &w,
                &mut items.iter_mut().collect::<Vec<_>>(),
                &|c, v: &mut Vec<u32>| {
                    meet.wait();
                    v.push(c as u32);
                    std::thread::current().id()
                },
            );
            let distinct: std::collections::HashSet<_> = ids.iter().collect();
            assert_eq!(distinct.len(), n);
            for (c, v) in items.iter().enumerate() {
                assert_eq!(v, &[0, c as u32]);
            }
            // The same threads every call.
            for _ in 0..1000 {
                let mut items = vec![0u32; n];
                let again = fan(&w, &mut items.iter_mut().collect::<Vec<_>>(), &|_, _| {
                    std::thread::current().id()
                });
                assert_eq!(again, ids);
            }
        }
    }

    #[test]
    fn a_panic_in_any_part_is_raised_after_all_end() {
        let w: Vec<Worker> = (1..3).map(Worker::spawn).collect();
        for bad in [0usize, 1, 2] {
            let ended = std::sync::atomic::AtomicU32::new(0);
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                fan(&w, &mut [&mut (), &mut (), &mut ()], &|c, _| {
                    if c == bad {
                        panic!("part {c}");
                    }
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    ended.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                })
            }));
            assert!(r.is_err(), "part {bad}'s panic");
            // The other parts had finished before the panic left `fan`.
            assert_eq!(ended.load(std::sync::atomic::Ordering::SeqCst), 2);
        }
        // The workers survive a panic in their parts.
        let got = fan(&w, &mut [&mut 1u8, &mut 2, &mut 3], &|_, v| *v);
        assert_eq!(got, [1, 2, 3]);
    }
}
