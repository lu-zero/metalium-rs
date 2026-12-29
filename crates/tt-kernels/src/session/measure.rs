//! Choosing a product's blocks by timing the candidates on the card.

use tt_device::Transport;

use super::probes::unrepaired;
use super::{Session, UNREPAIRED_SEGMENTS};
use crate::matmul::{Fidelity, SrcRoute};
use crate::tensor::{self, DramTensor, TensorError};

/// [`Session::probe_block_scores`]: a candidate's block, reuse and measured time, us, to the
/// score compared. A one-tile-row candidate that is no block has the block `[0, 0, 0]`.
pub type BlockScores = fn([usize; 3], tensor::Reuse, f64) -> f64;

/// Candidates [`tensor::BlockStream::Measured`] times for a product's question, at most: the
/// first ([`tensor::block_stream_candidates`]) and the climbs' ([`tensor::block_stream_neighbours`]).
pub const MEASURE_MOST: usize = 64;
/// Climbs a measured choice makes, from this many of the listed candidates timed fastest. One
/// climb from the fastest alone kept whichever peak the first round's order led to: H1's LoFi
/// product (`[2048,2048]@[2048,16384]`, BF16 x BFP8, 120 units) chose `[8, 4, 9]` (~1,470 us)
/// in three processes, climbing from `[7, 4, 9]`, and `[6, 4, 12]` (1,673 us) in one, whose
/// neighbours do not lead there (2026-11-14, card 0, `1794620711` against `1794620526`).
pub const MEASURE_STARTS: usize = 3;
/// Candidates within this share of the fastest are timed again ([`MEASURE_ROUNDS`]) before one
/// is kept: near ties are inside a replay's noise (H1's HiFi2 product chose `[9, 3, 9]`,
/// `[8, 3, 9]` and `[8, 2, 9]` in four processes, 1,971-2,025 us).
pub const MEASURE_TIE: f64 = 0.03;
/// Near ties ([`MEASURE_TIE`]) timed again, at most, the fastest first.
pub const MEASURE_FINALISTS: usize = 3;
/// Times each near tie takes in all, in interleaved rounds; the median of its scores decides.
pub const MEASURE_ROUNDS: usize = 3;
/// About how long a measured candidate's trace runs, us: copies of a small product enough for it.
pub const MEASURE_SPAN_US: f64 = 2000.0;
/// Copies of a product a measured candidate's trace holds, at most.
pub const MEASURE_COPIES_MOST: usize = 16;
/// What a climb's step must gain, a share of the time, to be taken.
pub const MEASURE_GAIN: f64 = 0.01;
/// Replays that warm a measured candidate's trace before it is timed ([`Session::time_product`]).
pub const MEASURE_WARMUPS: usize = 2;
/// Replays of a measured candidate's trace whose fastest is its time: what else the host does only
/// adds to one.
pub const MEASURE_RUNS: usize = 5;

/// How a measurement's line says a shortlist answered it ([`crate::shortlist`]).
const SHORT_BY: &str = "from an earlier build's fastest, ";

/// A product's time from traces of `copies` and `2 copies` of it, us: their difference a copy
/// ([`Session::time_product`]). `None` where the difference does not resolve one: the longer
/// trace no slower, or by less than a thousandth of the shorter, which no product of a trace
/// can be (noise, not a time). And whether to believe it: what it leaves the shorter trace beside its
/// products is no more than [`REPLAY_MOST_US`] and a tenth of it.
pub(super) fn product_time(once: f64, twice: f64, copies: usize) -> Option<(f64, bool)> {
    let d = twice - once;
    let believed = once - d <= REPLAY_MOST_US + 0.1 * once;
    (d.is_finite() && d > once * 1e-3).then(|| (d / copies.max(1) as f64, believed))
}

/// What a replay costs whatever it holds, at most, us: starting every unit's stream, its programs put
/// back and the sync (0.05-0.4 ms before the first unit starts, card 0, `1798032505`, `1798046670`).
const REPLAY_MOST_US: f64 = 500.0;

impl<T: Transport> Session<T> {
    /// A gate's scores in place of the times [`tensor::BlockStream::Measured`] measures: each
    /// candidate still runs (a capture is still paused for it), and `scores` maps its block,
    /// reuse and measured time to what is compared, least first. With `Some`, candidates are
    /// measured on ttsim too, whose times say nothing. `None`: the times.
    /// Whether a product the block cache has no answer for is measured
    /// ([`tensor::BlockStream::Measured`], on by default). Off, nothing is timed: the question is
    /// kept as unanswered ([`tensor::unanswered_questions`]) and the product runs what a failed
    /// measurement leaves it (`Auto`'s block; a one-tile-row product unshared), for the process
    /// and nowhere else. For a transport whose times mean nothing (a card that executes nothing:
    /// `tt-dummy`), so that a build there takes the choices a pinned block file gives and no
    /// others.
    pub fn set_measurement(&mut self, on: bool) {
        self.measurement = on;
    }

    /// Count `flops` against the op being queued ([`trace::OpCost::flops`]): what a product path
    /// calls as it builds a product. `fidelity` is the matrix unit's, `None` for arithmetic on the
    /// SFPU.
    ///
    /// [`trace::OpCost::flops`]: crate::trace::OpCost::flops
    pub(crate) fn note_flops(&mut self, flops: u64, fidelity: Option<Fidelity>) {
        self.pending_flops = self.pending_flops.saturating_add(flops);
        if fidelity.is_none() {
            self.pending_sfpu_flops = self.pending_sfpu_flops.saturating_add(flops);
        }
        let phases = fidelity.map_or(0, |f| u64::from(f.phases()));
        self.pending_flop_phases = self
            .pending_flop_phases
            .saturating_add(flops.saturating_mul(phases));
    }

    pub fn probe_block_scores(&mut self, scores: Option<BlockScores>) {
        self.block_scores = scores;
    }

    /// The question `op(A) @ op(B)` asks of the block planner here ([`tensor::BlockQuestion`]): its
    /// route from the operands' formats, its units this session's spread for it. `None` where it
    /// cannot run as 2-D blocks. A sweep's (`silicon_probe_block_sweep`).
    pub fn block_question_of(
        &mut self,
        (a, a_transposed): (&DramTensor, bool),
        (b, b_transposed): (&DramTensor, bool),
        fidelity: Fidelity,
    ) -> Result<Option<tensor::BlockQuestion>, TensorError> {
        let Some(route) = SrcRoute::edges(a.format(), b.format()) else {
            return Ok(None);
        };
        let fidelity = match fidelity {
            Fidelity::HiFi4 if self.derived_fidelity => route.full_precision(),
            other => other,
        };
        let (m, k) = if a_transposed {
            (a.cols, a.rows)
        } else {
            (a.rows, a.cols)
        };
        let n = if b_transposed { b.rows } else { b.cols };
        let units = self.spread_for_product(m.div_ceil(32) * n.div_ceil(32) * k.div_ceil(32));
        tensor::product_question(
            [m, k, n],
            [a_transposed, b_transposed],
            route,
            fidelity,
            units,
            self.pipeline,
        )
    }

    /// What `op(A) @ op(B)` run as `block` with `reuse` costs inside a trace, us: traces of
    /// `copies` and of twice as many products back to back, each replayed
    /// ([`MEASURE_WARMUPS`] replays to warm, the fastest of [`MEASURE_RUNS`], each synced), the
    /// difference a product. What a replay costs whatever it holds (starting every unit's stream,
    /// most of a small product's time alone) cancels: a product timed alone favours blocks that
    /// leave units out, which a model's trace does not pay for (ViT-Tiny's products timed alone
    /// chose blocks 2-5x "faster" that ran the model 11% slower, F4b.2). In the arena the product
    /// would plan in now; outside a capture; the session's own block mode and reuse are kept.
    #[allow(clippy::too_many_arguments)]
    pub fn time_product(
        &mut self,
        a: (&DramTensor, bool),
        b: (&DramTensor, bool),
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        block: tensor::BlockStream,
        reuse: tensor::Reuse,
        copies: usize,
    ) -> Result<f64, TensorError> {
        self.time_candidate(a, b, route, fidelity, budget, block, reuse, copies)?
            .map_err(|cause| {
                TensorError::Shape(format!("a measured candidate did not capture: {cause}"))
            })
    }

    /// [`Session::time_product`], with a candidate that does not capture (`Err(cause)` inside:
    /// its programs or buffers do not fit, say) told apart from a failure of the card or the
    /// session (`Err` outside), so a measurement can skip the one and stop for the other.
    #[allow(clippy::too_many_arguments)]
    fn time_candidate(
        &mut self,
        a: (&DramTensor, bool),
        b: (&DramTensor, bool),
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        block: tensor::BlockStream,
        reuse: tensor::Reuse,
        copies: usize,
    ) -> Result<Result<f64, String>, TensorError> {
        let kept = (self.block_stream, self.reuse);
        self.block_stream = block;
        let copies = copies.max(1);
        let r = self.set_operand_reuse(reuse).and_then(|()| {
            // A difference that does not resolve (noise made the longer trace no slower) is timed
            // once more; still unresolved, the candidate is skipped and named, never taken as
            // infinitely fast (it once won a 1.7B `qkv` at 256 rows, 0.0 us, 2026-11-26). So is one
            // whose products take far less than the shorter trace did ([`product_time`]): a host held up
            // during that trace alone timed Muse Glimmer's `down` at 3.6, 277 and 440 us for 1,150, and a
            // chunk ran 5-17% slower for the blocks it chose (2026-12-23). Three such, and the longest
            // stands, the least far off.
            let mut last = (0.0, 0.0);
            let mut doubted: Option<f64> = None;
            for _ in 0..3 {
                let once = match self.replay_time(a, b, route, fidelity, budget, copies)? {
                    Ok(us) => us,
                    Err(cause) => return Ok(Err(cause)),
                };
                let twice = match self.replay_time(a, b, route, fidelity, budget, 2 * copies)? {
                    Ok(us) => us,
                    Err(cause) => return Ok(Err(cause)),
                };
                match product_time(once, twice, copies) {
                    Some((us, true)) => return Ok(Ok(us)),
                    Some((us, false)) => doubted = Some(doubted.map_or(us, |d| d.max(us))),
                    None => last = (once, twice),
                }
            }
            if let Some(us) = doubted {
                return Ok(Ok(us));
            }
            Ok(Err(format!(
                "its time did not resolve: {} copies {:.1} us, {} copies {:.1} us",
                copies,
                last.0,
                2 * copies,
                last.1
            )))
        });
        self.block_stream = kept.0;
        self.set_operand_reuse(kept.1)?;
        r
    }

    /// The fastest replay of a trace of `copies` products `op(A) @ op(B)` back to back, us
    /// ([`Session::time_product`]); `Err(cause)` inside when the products did not capture.
    fn replay_time(
        &mut self,
        (a, a_transposed): (&DramTensor, bool),
        (b, b_transposed): (&DramTensor, bool),
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        copies: usize,
    ) -> Result<Result<f64, String>, TensorError> {
        let arena_end = crate::l1::arena().end;
        self.begin_trace()?;
        // A candidate whose programs do not fit does not capture, and is skipped: in segments,
        // its time would hold their copies, and its replay could copy over a paused capture's.
        let segments = self.program_segments;
        self.program_segments = segments && unrepaired(UNREPAIRED_SEGMENTS);
        // Its own capture plans in the whole arena; the products, where they would.
        crate::l1::set_arena_end(arena_end);
        let mut outs = Vec::with_capacity(copies);
        let mut made = Ok(());
        for _ in 0..copies {
            match self.matmul_dram(a, a_transposed, b, b_transposed, route, fidelity, budget) {
                Ok(out) => outs.push(out),
                Err(e) => {
                    made = Err(e);
                    break;
                }
            }
        }
        let id = self.end_trace();
        self.program_segments = segments;
        let id = match (made, id) {
            (Ok(()), Ok(id)) => id,
            (made, id) => {
                let cause = match (&made, &id) {
                    (Err(e), _) | (Ok(()), Err(e)) => e.to_string(),
                    (Ok(()), Ok(_)) => unreachable!(),
                };
                if let Ok(id) = id {
                    let _ = self.release_trace(id);
                }
                for out in outs {
                    let _ = self.free(out);
                }
                return Ok(Err(cause));
            }
        };
        let mut times = Vec::with_capacity(MEASURE_RUNS);
        let ran = (0..MEASURE_WARMUPS + MEASURE_RUNS).try_for_each(|i| {
            let start = std::time::Instant::now();
            self.replay(id)?;
            self.sync()?;
            if i >= MEASURE_WARMUPS {
                times.push(start.elapsed().as_secs_f64() * 1e6);
            }
            Ok::<(), TensorError>(())
        });
        for out in outs {
            let _ = self.free(out);
        }
        let released = self.release_trace(id);
        ran.and(released)?;
        Ok(Ok(times.into_iter().fold(f64::INFINITY, f64::min)))
    }

    /// Under [`tensor::BlockStream::Measured`] and [`tensor::Reuse::Auto`], time a one-tile-row
    /// product of several rows ([`tensor::ThinQuestion`], W3's batched decode) unshared, with
    /// `A` pulled from each of [`tensor::THIN_PULL_HOLDERS`] holders a group, and with `K`
    /// streamed in each of [`tensor::thin_blocks`] that fits (review D1), alone or with `A` pulled
    /// from each of [`tensor::THIN_BLOCK_HOLDERS`] holders a group, the first time it is planned, in
    /// [`MEASURE_ROUNDS`] interleaved rounds, and keep the least median for the process
    /// ([`tensor::thin_measured_choice`]). Each is timed alone: what a step's units read ahead of a
    /// block is paid in the ops before it, and counting it as free chose no faster step
    /// (failed-approaches, 2026-12-23). In a capture only, as [`Session::measure_product`]; not on
    /// ttsim. A measurement that fails keeps it unshared.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn measure_thin(
        &mut self,
        a: (&DramTensor, bool),
        b: (&DramTensor, bool),
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        mkn: [usize; 3],
        units: usize,
    ) {
        let Some(q) = tensor::ThinQuestion::of(mkn, [a.1, b.1], route, fidelity, units) else {
            return;
        };
        if self.reuse != tensor::Reuse::Auto
            || tensor::thin_measured_choice(&q).is_some()
            || !self.batching
            || (self.block_scores.is_none() && self.is_simulated())
            || self.capture.as_ref().is_some_and(|c| c.planned)
        {
            return;
        }
        if !self.measurement {
            tensor::note_unanswered(tensor::Question::Thin(q));
            tensor::note_thin_measured(q, None, Vec::new());
            return;
        }
        // Another card's thread may be timing the same product: its answer is this one's too.
        let _asking = tensor::ask(tensor::Question::Thin(q));
        if tensor::thin_measured_choice(&q).is_some() {
            return;
        }
        let _span = crate::startup::span(crate::startup::Stage::Measure);
        // Unshared, `A` pulled, and `K` streamed in one-tile-row blocks where one fits (review
        // D1): a block that does not would time the unshared product again.
        let fits = |block: [usize; 3]| {
            tensor::block_stream_choice(
                tensor::BlockStream::Fixed(block),
                q.tiles,
                units,
                f64::INFINITY,
                route,
                fidelity,
            )
            .is_some()
        };
        let blocks: Vec<[usize; 3]> = tensor::thin_blocks([q.tiles[1], q.tiles[2]], units)
            .into_iter()
            .filter(|&b| fits(b))
            .collect();
        let pulled = tensor::THIN_BLOCK_HOLDERS
            .iter()
            .filter(|&&h| h < units)
            .flat_map(|&h| {
                let pulled = move |&b: &[usize; 3]| Some(tensor::ThinChoice::PulledBlock(b, h));
                blocks.iter().map(pulled)
            });
        let candidates: Vec<Option<tensor::ThinChoice>> = std::iter::once(None)
            .chain(
                tensor::THIN_PULL_HOLDERS
                    .iter()
                    .filter(|&&h| h < units)
                    .map(|&h| Some(tensor::ThinChoice::Pull(h))),
            )
            .chain(blocks.iter().map(|&b| Some(tensor::ThinChoice::Block(b))))
            .chain(pulled)
            .collect();
        let mode_of = |c: Option<tensor::ThinChoice>| match c {
            None => (tensor::BlockStream::Off, tensor::Reuse::Off),
            Some(tensor::ThinChoice::Pull(holders)) => (
                tensor::BlockStream::Off,
                tensor::Reuse::Pull {
                    holders,
                    b_holders: None,
                },
            ),
            Some(tensor::ThinChoice::Block(block)) => {
                (tensor::BlockStream::Fixed(block), tensor::Reuse::Off)
            }
            Some(tensor::ThinChoice::PulledBlock(block, holders)) => (
                tensor::BlockStream::Fixed(block),
                tensor::Reuse::Pull {
                    holders,
                    b_holders: None,
                },
            ),
        };
        let was = tensor::thin_shortlisted(&q, &candidates);
        let scores = self.block_scores;
        let timed = self.paused_to_measure("a thin product's reuse", |s| {
            s.unprofiled(|s| {
                let recoveries = s.recoveries;
                let kept = s.reuse;
                let single = s
                    .set_operand_reuse(tensor::Reuse::Off)
                    .and_then(|()| s.replay_time(a, b, route, fidelity, budget, 1));
                s.set_operand_reuse(kept)?;
                let copies = match single? {
                    Ok(us) => {
                        ((MEASURE_SPAN_US / us).ceil() as usize).clamp(1, MEASURE_COPIES_MOST)
                    }
                    Err(cause) => {
                        return Err(TensorError::Shape(format!("unshared: {cause}")));
                    }
                };
                // Each candidate's median; one that does not capture is left out.
                let mut time = |candidates: &[Option<tensor::ThinChoice>]| {
                    let mut times: Vec<(Option<tensor::ThinChoice>, Vec<f64>)> =
                        candidates.iter().map(|&c| (c, Vec::new())).collect();
                    for _ in 0..MEASURE_ROUNDS {
                        for (c, us) in &mut times {
                            let (block, reuse) = mode_of(*c);
                            let t = s.time_candidate(
                                a, b, route, fidelity, budget, block, reuse, copies,
                            )?;
                            if s.recoveries != recoveries {
                                return Err(TensorError::Shape(format!(
                                    "{c:?}: a tile was reset ({t:?})"
                                )));
                            }
                            match t {
                                Ok(t) => us.push(scores.map_or(t, |f| {
                                    let block = match block {
                                        tensor::BlockStream::Fixed(block) => block,
                                        _ => [0; 3],
                                    };
                                    f(block, reuse, t)
                                })),
                                Err(cause) => eprintln!(
                                    "TT_MATMUL_BLOCK=measured: one-tile-row {:?} on {units} units: \
                                     {c:?} did not capture, skipped: {cause}",
                                    q.tiles
                                ),
                            }
                        }
                    }
                    let median = |v: &[f64]| {
                        let mut v = v.to_vec();
                        v.sort_by(f64::total_cmp);
                        v[v.len() / 2]
                    };
                    Ok(times
                        .iter()
                        .filter(|(_, us)| !us.is_empty())
                        .map(|(c, us)| (*c, median(us)))
                        .collect::<tensor::ThinTrials>())
                };
                // An earlier build's fastest alone, where they take the times they took.
                if let Some(was) = &was {
                    let listed: Vec<_> = was.iter().map(|w| w.0).collect();
                    let now = time(&listed)?;
                    if crate::shortlist::holds(was, &now) {
                        return Ok((now, listed.len(), true));
                    }
                }
                Ok((time(&candidates)?, candidates.len(), false))
            })
        });
        let timed = timed.and_then(|r| r).and_then(|r| r);
        let counted = timed.as_ref().map_or((0, candidates.len() as u32), |t| {
            (t.0.len() as u32, (t.1 - t.0.len()) as u32)
        });
        let short = timed.as_ref().is_ok_and(|t| t.2);
        self.count_measured(timed.is_ok(), short, counted);
        match timed {
            Ok((timed, ..)) => {
                // A gate's scores are no card's times.
                if !short && (scores.is_none() || self.is_simulated()) {
                    tensor::note_thin_shortlist(&q, &candidates, &timed);
                }
                let mut ranked = timed.clone();
                ranked.sort_by(|x, y| x.1.total_cmp(&y.1));
                let choice = ranked.first().and_then(|t| t.0);
                let best: Vec<String> = ranked
                    .iter()
                    .take(5)
                    .map(|(c, us)| match c {
                        None => format!("unshared {us:.2}"),
                        Some(c) => format!("{c:?} {us:.2}"),
                    })
                    .collect();
                let by = if short { SHORT_BY } else { "" };
                eprintln!(
                    "TT_MATMUL_BLOCK=measured: {} rows of one tile row, {:?} on {units} units, \
                     {}us: {}",
                    q.m,
                    q.tiles,
                    by,
                    best.join("; ")
                );
                tensor::note_thin_measured(q, choice, timed);
            }
            Err(e) => {
                // Not silent: the product then runs unshared for the rest of the process.
                eprintln!(
                    "TT_MATMUL_BLOCK=measured: one-tile-row {:?} on {units} units not measured \
                     ({e}); it runs unshared",
                    q.tiles
                );
                tensor::note_thin_measured(q, None, Vec::new());
            }
        }
    }

    /// Under [`tensor::BlockStream::Measured`], time the candidates of `op(A) @ op(B)`'s question
    /// on `units` units the first time it is planned ([`tensor::block_stream_candidates`], `A`
    /// pulled from [`tile_op::reuse::AUTO_HOLDERS`] under [`tensor::Reuse::Auto`]), climb from
    /// each of the [`MEASURE_STARTS`] fastest one step at a time while a step gains
    /// [`MEASURE_GAIN`] ([`tensor::block_stream_neighbours`]), at most [`MEASURE_MOST`] timed,
    /// time the near ties again ([`MEASURE_TIE`], [`MEASURE_FINALISTS`], [`MEASURE_ROUNDS`]), and
    /// keep the one of least median for the process ([`tensor::measured_choice`]). Only in a capture, which is paused for it
    /// ([`Session::paused`]), and not in one applying a plan: its plan pass measured what it
    /// plans. An eager product runs `Auto`'s block ([`tensor::BlockStream::Measured`]). Not on ttsim, whose times say nothing (but see
    /// [`Session::probe_block_scores`]). A measurement that fails keeps `Auto`'s block.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn measure_product(
        &mut self,
        a: (&DramTensor, bool),
        b: (&DramTensor, bool),
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        mkn: [usize; 3],
        units: usize,
    ) {
        let transposed = [a.1, b.1];
        let Ok(Some(q)) =
            tensor::product_question(mkn, transposed, route, fidelity, units, self.pipeline)
        else {
            return;
        };
        if tensor::measured_choice(&q).is_some()
            || !self.batching
            || (self.block_scores.is_none() && self.is_simulated())
            || self.capture.as_ref().is_some_and(|c| c.planned)
        {
            return;
        }
        // Another card's thread may be timing the same product: its answer is this one's too.
        let _asking = tensor::ask(tensor::Question::Block(q));
        if tensor::measured_choice(&q).is_some() {
            return;
        }
        let _span = crate::startup::span(crate::startup::Stage::Measure);
        let pull = match self.reuse {
            tensor::Reuse::Off => None,
            tensor::Reuse::Auto => Some(tensor::Reuse::Pull {
                holders: crate::tile_op::reuse::AUTO_HOLDERS,
                b_holders: None,
            }),
            r => Some(r),
        };
        let candidates = tensor::block_stream_candidates(&q, pull);
        let Some(&first) = candidates.first() else {
            tensor::note_measured(q, None, None);
            return;
        };
        if !self.measurement {
            tensor::note_unanswered(tensor::Question::Block(q));
            tensor::note_measured(q, Some(first), None);
            return;
        }
        let scores = self.block_scores;
        // Unprofiled: the profile mode's stamping and syncs would be what is timed.
        let what = format!("the {:?} product's blocks", q.tiles);
        let mut counted = (0, 0);
        let was = tensor::shortlisted(&q, &candidates);
        let mut short = false;
        let most = MEASURE_MOST + was.as_ref().map_or(0, Vec::len);
        let timed = self.paused_to_measure(&what, |s| {
            s.unprofiled(|s| {
                // Copies enough that a candidate's trace runs ~[`MEASURE_SPAN_US`]: a small product's
                // differences are otherwise inside a replay's noise.
                // A run that fails on the card is named before it ends the measurement: its
                // recovery resets tiles, which makes every trace captured so far stale, so what
                // failed must not be lost (two builds ended so, unnamed, 2026-11-17 and -18).
                let named = |c: tensor::BlockChoice, e: TensorError| {
                    eprintln!(
                        "TT_MATMUL_BLOCK=measured: {:?} on {} units: candidate {:?} {:?} failed on \
                         the card, the measurement ends: {e}",
                        q.tiles, q.units, c.block, c.reuse
                    );
                    e
                };
                let kept = (s.block_stream, s.reuse);
                let recoveries = s.recoveries;
                s.block_stream = tensor::BlockStream::Fixed(first.block);
                let single = s
                    .set_operand_reuse(first.reuse)
                    .and_then(|()| s.replay_time(a, b, route, fidelity, budget, 1));
                s.block_stream = kept.0;
                s.set_operand_reuse(kept.1)?;
                let single = single.map_err(|e| named(first, e))?;
                if let (Err(cause), true) = (&single, s.recoveries != recoveries) {
                    return Err(named(
                        first,
                        TensorError::Shape(format!("a tile was reset: {cause}")),
                    ));
                }
                let copies = match single {
                    Ok(us) => {
                        ((MEASURE_SPAN_US / us).ceil() as usize).clamp(1, MEASURE_COPIES_MOST)
                    }
                    // Timed again below with the others, where a refusal is recorded.
                    Err(_) => 1,
                };
                // Each candidate, its score and its time, us.
                type Timed = Vec<(tensor::BlockChoice, f64, f64)>;
                let mut timed: Timed = Vec::new();
                // The candidates that did not capture, and why: skipped, not the measurement's
                // end. Which candidates a climb reaches depends on the times, so stopping at the
                // first that does not fit left a product on `Auto`'s block in some processes
                // and not others (the 1.7B's 128-row `down`: [2,2,3] for [2,12,3], 2026-11-17).
                let mut refused: Vec<(tensor::BlockChoice, String)> = Vec::new();
                let once = |s: &mut Self, c: tensor::BlockChoice| {
                    let fixed = tensor::BlockStream::Fixed(c.block);
                    let recoveries = s.recoveries;
                    let us = s
                        .time_candidate(a, b, route, fidelity, budget, fixed, c.reuse, copies)
                        .map_err(|e| named(c, e))?;
                    // A run that failed inside the capture comes back as one that did not
                    // capture, but its recovery reset tiles: a failure of the card, not a skip.
                    if let (Err(cause), true) = (&us, s.recoveries != recoveries) {
                        return Err(named(
                            c,
                            TensorError::Shape(format!("a tile was reset: {cause}")),
                        ));
                    }
                    Ok::<_, TensorError>(
                        us.map(|us| (scores.map_or(us, |f| f(c.block, c.reuse, us)), us)),
                    )
                };
                let mut time = |s: &mut Self, timed: &mut Timed, c: tensor::BlockChoice| {
                    if timed.len() + refused.len() >= most
                        || timed.iter().any(|(t, ..)| *t == c)
                        || refused.iter().any(|(t, _)| *t == c)
                    {
                        return Ok(());
                    }
                    match once(s, c)? {
                        Ok((score, us)) => timed.push((c, score, us)),
                        Err(cause) => refused.push((c, cause)),
                    }
                    Ok::<(), TensorError>(())
                };
                // The fastest first; equal scores in the order timed.
                let ranked = |timed: &[(tensor::BlockChoice, f64, f64)]| {
                    let mut r = timed.to_vec();
                    r.sort_by(|x, y| x.1.total_cmp(&y.1));
                    r
                };
                // An earlier build's fastest alone, where they take the times they took.
                if let Some(was) = &was {
                    for c in std::iter::once(first).chain(was.iter().map(|w| w.0)) {
                        time(s, &mut timed, c)?;
                    }
                    let now: Vec<_> = timed.iter().map(|t| (t.0, t.1)).collect();
                    short = crate::shortlist::holds(was, &now);
                }
                if !short {
                    for &c in &candidates {
                        time(s, &mut timed, c)?;
                    }
                }
                if timed.is_empty() {
                    let (c, cause) = &refused[0];
                    return Err(TensorError::Shape(format!(
                        "no candidate captured ({:?} did not: {cause})",
                        c.block
                    )));
                }
                // Climbs: from each of the fastest listed, one step at a time while a step gains. From
                // the fastest alone of a short list, which is what an earlier search's climbs led to.
                let climbs = if short { 1 } else { MEASURE_STARTS };
                let starts: Vec<_> = ranked(&timed).into_iter().take(climbs).collect();
                for mut at in starts {
                    loop {
                        let near = tensor::block_stream_neighbours(&q, at.0, pull);
                        for &n in &near {
                            time(s, &mut timed, n)?;
                        }
                        // This climb's own step: the fastest of its neighbours timed (another
                        // climb's peak is reached only by stepping there).
                        let Some(next) = timed
                            .iter()
                            .filter(|t| near.contains(&t.0))
                            .copied()
                            .min_by(|x, y| x.1.total_cmp(&y.1))
                        else {
                            break;
                        };
                        if next.1 >= at.1 * (1.0 - MEASURE_GAIN) {
                            break;
                        }
                        at = next;
                    }
                }
                // Near ties, timed again in interleaved rounds: the median of each one's scores.
                let ranked = ranked(&timed);
                let best = ranked[0];
                let mut finalists: Vec<(tensor::BlockChoice, Vec<f64>, Vec<f64>)> = ranked
                    .iter()
                    .take(MEASURE_FINALISTS)
                    .filter(|t| t.1 <= best.1 * (1.0 + MEASURE_TIE))
                    .map(|&(c, score, us)| (c, vec![score], vec![us]))
                    .collect();
                if finalists.len() > 1 {
                    for _ in 1..MEASURE_ROUNDS {
                        for (c, scored, us) in &mut finalists {
                            // It captured once; not again would be the session's fault.
                            let (score, t) = once(s, *c)?.map_err(|cause| {
                                TensorError::Shape(format!(
                                    "{:?} captured, then did not: {cause}",
                                    c.block
                                ))
                            })?;
                            scored.push(score);
                            us.push(t);
                        }
                    }
                }
                let median = |v: &[f64]| {
                    let mut v = v.to_vec();
                    v.sort_by(f64::total_cmp);
                    v[v.len() / 2]
                };
                let chosen = finalists
                    .iter()
                    .min_by(|x, y| median(&x.1).total_cmp(&median(&y.1)))
                    .expect("one finalist");
                for (i, (c, cause)) in refused.iter().enumerate() {
                    eprintln!(
                        "TT_MATMUL_BLOCK=measured: {:?} on {} units: candidate {} of {} that did \
                         not capture, skipped: {:?} {:?}: {cause}",
                        q.tiles,
                        q.units,
                        i + 1,
                        refused.len(),
                        c.block,
                        c.reuse
                    );
                }
                counted = (timed.len() as u32, refused.len() as u32);
                let by = if short { SHORT_BY } else { "" };
                // The fastest, so that two processes' choices can be told a tie from a fault.
                let best: Vec<String> = ranked
                    .iter()
                    .take(5)
                    .map(|(c, _, us)| format!("{:?} {:?} {us:.2}", c.block, c.reuse))
                    .collect();
                eprintln!(
                    "TT_MATMUL_BLOCK=measured: {:?} on {} units: {} candidates timed, {} skipped; \
                     {}{:?} {:?} chosen; the fastest, us: {}",
                    q.tiles,
                    q.units,
                    timed.len(),
                    refused.len(),
                    by,
                    chosen.0.block,
                    chosen.0.reuse,
                    best.join("; ")
                );
                // `Auto`'s own time, if it captured (it is the first listed).
                let auto = timed
                    .iter()
                    .find(|t| t.0 == first)
                    .map_or(f64::NAN, |t| t.2);
                if !short && (scores.is_none() || s.is_simulated()) {
                    let timed: Vec<_> = timed.iter().map(|t| (t.0, t.1)).collect();
                    tensor::note_shortlist(&q, &candidates, &timed);
                }
                tensor::note_trials(
                    q,
                    (
                        timed.iter().map(|t| (t.0, t.2)).collect(),
                        refused.iter().map(|r| r.0).collect(),
                    ),
                );
                Ok::<_, TensorError>((chosen.0, [auto, median(&chosen.2)]))
            })
        });
        let timed = timed.and_then(|r| r).and_then(|r| r);
        self.count_measured(timed.is_ok(), short, counted);
        tensor::note_measurement(q, first, timed);
    }
}
