//! The engine on a thread of its own, from its start to the error that ends it.

use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::Duration;

use burn_tt::{TtDevice, TtError};
use tt_models::generate::GenerateError;

use super::{with_decoder, with_slots, EngineConfig, Ready};
use crate::engine::{self, Job};
use crate::slots;
use crate::stop::{Phase, Stop};

/// A running engine: its queue (requests go in, each is run to its end in turn), what it
/// reported when it was ready, and its thread, which ends once every sender of `jobs` is gone.
pub struct Engine {
    pub jobs: mpsc::Sender<Job>,
    pub ready: Ready,
    /// Ends when every sender of `jobs` is gone, or with the error that ended it.
    pub thread: std::thread::JoinHandle<Result<(), String>>,
}

/// Whether `e` means that no later call on `devices` can succeed, and why: a failed op's error stays
/// with its attachment and a card that can run nothing more says so, where a refused request's or
/// capture's error leaves nothing.
fn lost(devices: &[TtDevice], e: &GenerateError) -> Option<String> {
    use burn::tensor::backend::Backend;
    let GenerateError::Device(e) = e else {
        return None;
    };
    // A server thread that is gone has no error left to give.
    if matches!(
        e.root(),
        TtError::ServerPanicked { .. } | TtError::NotAttached { .. }
    ) {
        return Some(e.to_string());
    }
    let synced = devices.iter().map(burn_tt::TtBackend::sync);
    synced.filter_map(Result::err).next().map(|e| e.to_string())
}

/// Start the engine on its own thread, and wait until its traces are built. A `stop` before that ends
/// the build after the step under way (a trace, a tensor's load), its cards closed, with an error.
pub fn start(config: EngineConfig, stop: &Stop) -> Result<Engine, String> {
    config.check()?;
    let (jobs, rx) = mpsc::channel();
    let (ready_tx, ready_rx) = mpsc::channel::<Result<Ready, String>>();
    let thread = std::thread::Builder::new()
        .name("tt-serve engine".into())
        .spawn(move || {
            // Two cards computing as one attach as device 0, every other card as its own; one that is
            // not attached has no error.
            let cards = config.layout.cards.iter().copied().chain([0]);
            let devices: Vec<TtDevice> = cards.map(TtDevice::new).collect();
            let is_lost = |e: &GenerateError| lost(&devices, e);
            // The receiver waits for `ready`; if it is gone, so is the server.
            let served = match config.by_slots() {
                true => with_slots(&config, |g, ready| {
                    let _ = ready_tx.send(Ok(ready));
                    slots::run(g, rx, config.policy, &is_lost)
                }),
                false => with_decoder(&config, |g, ready| {
                    let _ = ready_tx.send(Ok(ready));
                    engine::run(g, rx, &is_lost)
                }),
            };
            served.unwrap_or_else(|e| {
                let _ = ready_tx.send(Err(e.clone()));
                Err(e)
            })
        })
        .map_err(|e| format!("starting the engine thread: {e}"))?;
    let mut stopped = false;
    let ready = loop {
        if !stopped && stop.phase() >= Phase::Stopping {
            stopped = true;
            tracing::info!("the load ends after the step under way, then the cards are closed");
            burn_tt::stop_builds(true);
        }
        match ready_rx.recv_timeout(Duration::from_millis(200)) {
            Ok(r) => break r,
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => {
                break Err("the engine thread ended before it was ready".to_string())
            }
        }
    };
    // A model that was ready all the same may still capture as it runs.
    burn_tt::stop_builds(false);
    let ready = ready?;
    Ok(Engine {
        jobs,
        ready,
        thread,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Takes tensors in; its matmuls fail, or panic; or no op fails, and its cards are `stopped`.
    struct Failing {
        panics: bool,
        stopped: bool,
        next: burn_tt::BufferId,
    }

    impl burn_tt::Engine for Failing {
        fn usable(&mut self) -> Result<(), TtError> {
            match self.stopped {
                true => Err(TtError::Device("the senders stopped".into())),
                false => Ok(()),
            }
        }
        fn matmul(&mut self, _: &[f32], _: &[f32], _: [usize; 3]) -> Result<Vec<f32>, TtError> {
            Err(TtError::Device("nothing staged here".into()))
        }
        fn supports_dram(&self) -> bool {
            true
        }
        fn upload(&mut self, _: &[f32], _: usize, _: usize) -> Result<burn_tt::BufferId, TtError> {
            self.next += 1;
            Ok(self.next)
        }
        fn free(&mut self, _: burn_tt::BufferId) {}
        fn matmul_dram(
            &mut self,
            _: burn_tt::BufferId,
            _: bool,
            _: burn_tt::BufferId,
            _: bool,
        ) -> Result<(burn_tt::BufferId, [usize; 2]), TtError> {
            assert!(!self.panics, "the engine blew up");
            Err(TtError::Device("the tile hung".into()))
        }
    }

    #[test]
    fn a_device_is_lost_once_an_op_failed_on_it_and_not_by_an_error_that_left_nothing() {
        let refused = GenerateError::Refused("no such length".into());
        let device_error = || GenerateError::Device(TtError::Device("some call's".into()));
        for (n, panics) in [(0, false), (1, true)] {
            let [well, sick] = [300 + 2 * n, 301 + 2 * n].map(TtDevice::new);
            let _attached = [well, sick].map(|d| {
                burn_tt::attach(d, move |serve| {
                    serve.serve(&mut Failing {
                        panics,
                        stopped: false,
                        next: 0,
                    });
                    Ok(())
                })
                .unwrap()
            });
            let both = [well, sick];
            // As after a refused capture, whose failures are taken back: an error, and a device
            // that has none.
            assert_eq!(lost(&both, &device_error()), None);
            let a = burn::tensor::Tensor::<burn_tt::TtBackend, 2>::ones([2, 2], &sick);
            let product = a.clone().matmul(a);
            let why = lost(&both, &device_error()).expect("an op failed");
            let of = ["the tile hung", "the engine blew up"][usize::from(panics)];
            assert!(why.contains(of), "{why}");
            assert_eq!(lost(&both, &refused), None, "a refusal is the request's");
            assert_eq!(lost(&[well], &device_error()), None, "the other device");
            drop(product);
        }
        // A replay's failure is its caller's alone: the cards say that none can follow it.
        let stopped = TtDevice::new(310);
        let _attached = burn_tt::attach(stopped, |serve| {
            serve.serve(&mut Failing {
                panics: false,
                stopped: true,
                next: 0,
            });
            Ok(())
        })
        .unwrap();
        let why = lost(&[stopped], &device_error()).expect("its cards stopped");
        assert!(why.contains("the senders stopped"), "{why}");
        let gone = TtError::NotAttached {
            device: TtDevice::new(399),
        };
        assert!(lost(&[], &GenerateError::Device(gone)).is_some());
    }
}
