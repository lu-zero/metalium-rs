//! How the server is stopped: by `SIGTERM` (`systemctl stop`, `kill`) as by `SIGINT` (Ctrl-C).
//!
//! The first signal [stops](Phase::Stopping) it: no new request is taken, and the replies under way may
//! finish. A second signal, or the end of the time they were given, [cuts](Phase::Cut) them: each ends
//! with an error its client can read. The cards are closed in either case, by the engine's thread as it
//! ends, and no signal here shortens that: a process that exits before it takes its pinned memory from
//! cards that may still be reading it (docs/learnings/silicon-operating-notes.md).
//!
//! The signals are taken from the process's start, for a model loads for minutes and a process killed
//! within them leaves its cards as badly. Stopped while it loads, the server ends after the step of
//! loading under way.

use std::time::Duration;

use tokio::sync::watch;
use tracing::{info, warn};

/// How far the server's end has come.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Phase {
    Serving,
    /// No new request is taken; the replies under way go on.
    Stopping,
    /// The replies under way are ended.
    Cut,
}

/// What a request's handler, and the server, read of it.
#[derive(Clone, Debug)]
pub struct Stop(watch::Receiver<Phase>);

impl Stop {
    /// Of a server nothing stops.
    pub fn never() -> Stop {
        Stop(watch::channel(Phase::Serving).1)
    }

    /// Of a server whose end the sender moves on.
    pub fn channel() -> (watch::Sender<Phase>, Stop) {
        let (tx, rx) = watch::channel(Phase::Serving);
        (tx, Stop(rx))
    }

    pub fn phase(&self) -> Phase {
        *self.0.borrow()
    }

    /// Until the server's end has come as far as `phase`.
    pub async fn reached(&self, phase: Phase) {
        let mut rx = self.0.clone();
        if rx.wait_for(|p| *p >= phase).await.is_err() {
            // Nobody is left to stop it.
            std::future::pending().await
        }
    }

    /// Of this process's signals, taken by a thread of their own from now on. The replies under way at
    /// the first have `grace` to finish.
    pub fn on_signals(grace: Duration) -> Result<Stop, String> {
        let failed = |e: std::io::Error| format!("taking the process's signals: {e}");
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(failed)?;
        let (mut int, mut term) = {
            use tokio::signal::unix::{signal, SignalKind};
            let _in = rt.enter();
            (
                signal(SignalKind::interrupt()).map_err(failed)?,
                signal(SignalKind::terminate()).map_err(failed)?,
            )
        };
        let (tx, stop) = Stop::channel();
        std::thread::Builder::new()
            .name("tt-serve signals".into())
            .spawn(move || {
                rt.block_on(follow(
                    async move || {
                        tokio::select! {
                            _ = int.recv() => {}
                            _ = term.recv() => {}
                        }
                    },
                    grace,
                    &tx,
                ))
            })
            .map_err(failed)?;
        Ok(stop)
    }
}

/// Move `phase` on by each `signal`, and `grace` after the first; never returns.
async fn follow(mut signal: impl AsyncFnMut(), grace: Duration, phase: &watch::Sender<Phase>) {
    signal().await;
    phase.send_replace(Phase::Stopping);
    info!(
        "stopping: the replies under way have {} s to finish (a second signal ends them); \
         then the cards are closed",
        grace.as_secs()
    );
    tokio::select! {
        () = signal() => {}
        () = tokio::time::sleep(grace) => {}
    }
    phase.send_replace(Phase::Cut);
    loop {
        signal().await;
        warn!(
            "still closing the cards. Killing the process now can leave them needing a \
             reset"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::mpsc::unbounded_channel;

    const GRACE: Duration = Duration::from_secs(30);

    /// The phase at each of a run of events, signals (`true`) or ten seconds passing.
    async fn phases(events: &[bool]) -> Vec<Phase> {
        let (signals, mut taken) = unbounded_channel::<()>();
        let (tx, rx) = watch::channel(Phase::Serving);
        let signal = async move || {
            if taken.recv().await.is_none() {
                std::future::pending::<()>().await
            }
        };
        let follows = tokio::spawn(async move { follow(signal, GRACE, &tx).await });
        let mut out = Vec::new();
        for &signalled in events {
            let wait = match signalled {
                true => {
                    signals.send(()).unwrap();
                    Duration::from_millis(1)
                }
                false => Duration::from_secs(10),
            };
            tokio::time::sleep(wait).await;
            out.push(*rx.borrow());
        }
        follows.abort();
        out
    }

    #[tokio::test(start_paused = true)]
    async fn replies_have_their_time_after_the_first_signal() {
        use Phase::{Cut, Serving, Stopping};
        assert_eq!(
            phases(&[false, false, false, false, true, false, false, false]).await,
            [Serving, Serving, Serving, Serving, Stopping, Stopping, Stopping, Cut]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_second_signal_cuts_them_and_a_third_changes_nothing() {
        use Phase::{Cut, Stopping};
        assert_eq!(
            phases(&[true, false, true, true]).await,
            [Stopping, Stopping, Cut, Cut]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_phase_is_reached_once_it_or_a_later_one_is() {
        let (tx, stop) = Stop::channel();
        let soon = |p| {
            let stop = stop.clone();
            async move {
                tokio::time::timeout(Duration::from_secs(1), stop.reached(p))
                    .await
                    .is_ok()
            }
        };
        assert!(!soon(Phase::Stopping).await);
        tx.send_replace(Phase::Stopping);
        assert!(soon(Phase::Stopping).await);
        assert!(!soon(Phase::Cut).await);
        tx.send_replace(Phase::Cut);
        assert!(soon(Phase::Stopping).await && soon(Phase::Cut).await);
        let never = Stop::never();
        let end = tokio::time::timeout(Duration::from_secs(1), never.reached(Phase::Stopping));
        assert!(end.await.is_err());
    }
}
