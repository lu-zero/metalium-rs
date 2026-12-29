//! Mesh traces: a capture on each card with the transfers its replay sends.

use tt_device::Transport;

use super::error::{on, MeshError, Result};
use super::exchange::arrived_at;
use super::lane::Lane;
use super::meter::ExchangeRecord;
use super::stream::PROBE_STREAM_SLOTS;
use super::transfers::{list_bytes, list_size};
use super::Mesh;
use crate::codec::{Reader, Writer};
use crate::link::{Dest, Entry, Piece, QueueStream, Source};
use crate::session::Session;
use crate::tensor::TensorError;
use crate::trace::TraceId;

#[cfg(doc)]
use super::{meter, STREAM_ABORT};

/// Each lane's transfers recorded during a capture, with the counts the
/// cards' ops ring and wait for.
#[derive(Clone)]
pub(super) struct Captured {
    /// The cards it is of.
    pub(super) cards: Vec<usize>,
    pub(super) lists: Vec<Vec<Entry>>,
    /// Each exchange's part of `lists`, in order ([`meter`]).
    pub(super) exchanges: Vec<ExchangeRecord>,
}

impl Captured {
    fn of(cards: &[usize], lanes: usize) -> Self {
        Captured {
            cards: cards.to_vec(),
            lists: vec![Vec::new(); lanes],
            exchanges: Vec::new(),
        }
    }
}

/// How [`Mesh::begin_trace_as`] opens a capture on each card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Begin {
    Plain,
    /// As a residency plan pass ([`Session::begin_trace_planning`]): each card plans its own capture,
    /// the tensors its exchanges send and receive kept in GDDR (the E1s read and write them there:
    /// `crate::residency::Graph`). Where a card makes a plan, its part of the trace is not stored
    /// and the mesh trace can only be released.
    Planning,
    /// Applying each card's last plan ([`Session::begin_trace_planned_as`], kept under the key).
    Planned(u64),
    /// Applying each card's plan kept under the key ([`Session::begin_trace_cached`]).
    Cached(u64),
}

/// A mesh trace: the session trace of each card it is of and the transfers its replay
/// sends, in order.
pub struct MeshTrace {
    /// By `captured.cards`.
    traces: Vec<TraceId>,
    captured: Captured,
    /// This mesh's number for it: which trace's transfers a sender's list holds
    /// ([`Mesh::replay`] reloads a list only when it holds another's).
    id: u64,
}

impl<T: Transport> Mesh<T> {
    /// Open a capture on every card: the ops and exchanges until
    /// [`Mesh::end_trace`] run now and are recorded.
    pub fn begin_trace(&mut self) -> Result<()> {
        let all: Vec<usize> = (0..self.len()).collect();
        self.begin_trace_as(&all, Begin::Plain).map(|_| ())
    }

    /// Open a capture on `cards` as `begin` says, one of them without a plan to apply capturing
    /// plainly. `false`, beginning nothing, where none has one. The mesh's other cards run on; an
    /// exchange that is not between `cards` is refused until [`Mesh::end_trace`].
    pub fn begin_trace_as(&mut self, cards: &[usize], begin: Begin) -> Result<bool> {
        let named = |(i, c): (usize, &usize)| *c < self.len() && !cards[..i].contains(c);
        if cards.is_empty() || !cards.iter().enumerate().all(named) {
            return Err(MeshError::Refused(format!(
                "a capture of cards {cards:?} of {}",
                self.len()
            )));
        }
        match begin {
            Begin::Plain => self.begin_each(cards, |s| s.begin_trace().map(|()| true)),
            Begin::Planning => self.begin_each(cards, |s| s.begin_trace_planning().map(|()| true)),
            Begin::Planned(_) if !self.has_pending_plan(cards) => Ok(false),
            Begin::Planned(key) => self.begin_each(cards, |s| s.begin_trace_planned_as(key)),
            Begin::Cached(key) if !self.has_plan(cards, key) => Ok(false),
            Begin::Cached(key) => self.begin_each(cards, |s| s.begin_trace_cached(key)),
        }
    }

    /// Whether the last plan pass of any of `cards` made a plan ([`Session::has_pending_plan`]).
    pub fn has_pending_plan(&self, cards: &[usize]) -> bool {
        let mut cards = cards.iter().map(|&c| &self.cards[c]);
        cards.any(|c| c.session.has_pending_plan())
    }

    /// [`Session::keep_plan_as`] on each of `cards`, each its own part's plan.
    pub fn keep_plan_as(&mut self, cards: &[usize], key: u64, name: &str) {
        for &c in cards {
            let session = &mut self.cards[c].session;
            session.keep_plan_as(key, &format!("{name}, card {c}"));
        }
    }

    /// Whether [`Begin::Cached`] would apply a plan on `cards`: one keeps it under `key`, and each
    /// that does not is known to plan nothing. One card's file of an earlier process lost, the
    /// others' are not used either: all plan again.
    pub fn has_plan(&mut self, cards: &[usize], key: u64) -> bool {
        // Every card asked: each reads its own.
        let has: Vec<(bool, bool)> = (cards.iter())
            .map(|&c| {
                let session = &mut self.cards[c].session;
                (session.has_plan(key), session.plans_nothing(key))
            })
            .collect();
        let lost = has.iter().any(|&(has, nothing)| !has && !nothing);
        if lost {
            for &c in cards {
                self.cards[c].session.drop_plan(key);
            }
        }
        !lost && has.iter().any(|h| h.0)
    }

    /// Open a capture on each of `cards` by `begin` (`true`: begun), or plainly where it begins
    /// nothing; `true` if any card's `begin` began. A card that fails ends what the others began.
    fn begin_each(
        &mut self,
        cards: &[usize],
        begin: impl Fn(&mut Session<T>) -> std::result::Result<bool, TensorError>,
    ) -> Result<bool> {
        if self.capture.is_some() {
            return Err(MeshError::Refused("a mesh capture is open".into()));
        }
        let mut any = false;
        for (i, &c) in cards.iter().enumerate() {
            let session = &mut self.cards[c].session;
            let begun = begin(session).and_then(|b| match b {
                true => Ok(true),
                false => session.begin_trace().map(|()| false),
            });
            match begun {
                Ok(b) => any |= b,
                Err(e) => {
                    for &c in &cards[..i] {
                        let session = &mut self.cards[c].session;
                        if let Ok(t) = session.end_trace() {
                            let _ = session.release_trace(t);
                        }
                    }
                    return Err(on(c)(e));
                }
            }
        }
        self.capture = Some(Captured::of(cards, self.lanes.len()));
        Ok(any)
    }
}

impl<T: Transport> Mesh<T>
where
    Session<T>: Send,
{
    /// Close the capture: each card's end of trace (its barrier analysis, pruning and store) on
    /// its own thread at once ([`Mesh::each_card`]), as a replay is issued. Each touches only its
    /// card's session; the cards' parts are the same size, so one after the other most of the time
    /// was serial for nothing (two-card Qwen4: ~98 s of a 389-s build). A
    /// card that fails gives back the others' traces.
    pub fn end_trace(&mut self) -> Result<MeshTrace> {
        let captured = self
            .capture
            .take()
            .ok_or_else(|| MeshError::Refused("no mesh capture is open".into()))?;
        let cards = &captured.cards;
        let ended = self.each_card(|c, s| cards.contains(&c).then(|| s.end_trace()));
        let mut ended: Vec<_> = ended.into_iter().map(Some).collect();
        let mut traces = Vec::with_capacity(cards.len());
        let mut failed = None;
        for &c in cards {
            match ended[c].take().flatten().expect("each card once") {
                Ok(t) => traces.push((c, t)),
                Err(e) => {
                    failed.get_or_insert(on(c)(e));
                }
            }
        }
        if let Some(e) = failed {
            for (c, t) in traces {
                let _ = self.cards[c].session.release_trace(t);
            }
            return Err(e);
        }
        let traces = traces.into_iter().map(|(_, t)| t).collect();
        let id = self.next_trace;
        self.next_trace += 1;
        // What each sender's loaded list holds against what its descriptors fit, in the startup
        // report: which trace a larger shape would push past `queue::fits`.
        let sizes = captured.lists.iter().zip(&self.lanes).map(|(l, lane)| {
            let size = list_size(l.iter());
            format!(
                "card {}'s sender {} entries, {} pieces ({} B)",
                lane.from,
                size.0,
                size.1,
                list_bytes(size)
            )
        });
        let sizes: Vec<_> = sizes.collect();
        crate::startup::note(
            "mesh trace exchanges",
            std::time::Duration::ZERO,
            format!(
                "mesh trace {id}: {} exchanges; {}, of {} B (a list past it is streamed)",
                captured.exchanges.len(),
                sizes.join(", "),
                tt_isa::eth::mover::queue::DESCRIPTORS_END - tt_isa::eth::mover::queue::LIST,
            ),
        );
        Ok(MeshTrace {
            traces,
            captured,
            id,
        })
    }

    /// Run a mesh trace again: every card's trace replayed, each sender's list
    /// holding the capture's transfers. The replayed ops ring and wait for
    /// the same counts the capture's did.
    ///
    /// **A sender's list is loaded once a trace, not once a replay.** It is
    /// loaded (once its sender is idle) only when it holds something else: a
    /// list holding exactly one replay's transfers, loaded with its first
    /// entry at the sender's next transfer (`queue::BASE`), lines up with
    /// every later replay of the same trace, each of which sends all of it.
    /// Rewriting it every replay cost the host ~95 ns a word over the BAR
    /// before either card started (run `1795968174`: ~24 us of a 39.3-us
    /// exchange at `[1, 512]`, ~0.76 ms of MNIST's data-parallel step).
    /// The sender is still settled first (its last replay's sources read).
    ///
    /// **A list the region does not hold whole is streamed** (`link::QueueStream`;
    /// `tt_isa::eth::mover::queue::fits`): a long prefill chunk's exchanges (two-card
    /// Inkling at 512 rows, ~90 KB of entries and pieces against 64 KiB). Its first window is
    /// written before the cards start; while they run, the host reads each sender's
    /// `ISSUED`, rewrites the slots and pieces E1 has sent with the next entries, fences them
    /// and advances `LIMIT` (the hazard rule is `link::stream`'s). This replay then returns
    /// only once every entry is written, the host polling meanwhile. A refill that fails, or
    /// a stall ([`STREAM_STALL`]), fails the replay ([`MeshError::Stream`]) and cancels every
    /// card's exchange waits ([`STREAM_ABORT`]). [`Mesh::stream_stats`] says how near each E1
    /// came to its bound.
    ///
    /// **Every card's replay is issued at once** ([`Mesh::each_card`]): a
    /// replay's start is a few uncached writes a unit (~1.8 us; 120 units a
    /// card), so issued one card after the other, card 1 started ~0.22 ms
    /// after card 0 and every exchange waited for it (the data-parallel
    /// lane's meter, MNIST's 0.435-ms replay issue).
    pub fn replay(&mut self, t: &MeshTrace) -> Result<()> {
        self.replay_all(&[t])
    }

    /// [`Mesh::replay`] of several traces at once, no two of them of the same card.
    pub fn replay_all(&mut self, ts: &[&MeshTrace]) -> Result<()> {
        self.usable()?;
        let of: Vec<usize> = ts.iter().flat_map(|t| t.cards()).copied().collect();
        if (1..of.len()).any(|i| of[..i].contains(&of[i])) {
            return Err(MeshError::Refused(format!(
                "traces of cards {of:?} replayed at once: each card once"
            )));
        }
        // A lane's list is the trace's that has its ends: of the cards' own traces, one at most.
        let lists: Vec<Option<(u64, &[Entry])>> = (0..self.lanes.len())
            .map(|l| {
                let mut lists = ts.iter().map(|t| (t.id, &t.captured.lists[l][..]));
                lists.find(|(_, list)| !list.is_empty())
            })
            .collect();
        let mut streams: Vec<Option<QueueStream>> = self.lanes.iter().map(|_| None).collect();
        for s in 0..self.lanes.len() {
            let Some((id, list)) = lists[s] else {
                continue;
            };
            let (entries, pieces) = list_size(list.iter());
            let probe = PROBE_STREAM_SLOTS.load(std::sync::atomic::Ordering::Relaxed);
            if probe == 0 && tt_isa::eth::mover::queue::fits(entries, pieces) {
                if self.lanes[s].loaded == Some(id) {
                    self.settle_sender(s)?;
                } else {
                    self.load(s, list)?;
                    self.lanes[s].loaded = Some(id);
                }
            } else {
                streams[s] = Some(self.stream_start(s, list, probe)?);
            }
        }
        for c in &mut self.cards {
            c.session.defer_sync(true);
        }
        let part = |c: usize| ts.iter().find_map(|t| t.on(c));
        let issued = self.each_card(|c, s| part(c).map_or(Ok(()), |t| s.replay(t)));
        // Refilled while the cards run, before any sync a card's session deferred: a sync
        // would wait for exchanges whose transfers are not yet written.
        let all_issued = issued.iter().all(|r| r.is_ok());
        let streamed = match all_issued {
            true => self.stream(&mut streams),
            false => Err(MeshError::Refused(
                "a card's replay was not issued: its streamed sender list stopped".into(),
            )),
        };
        let streamed = match streamed {
            Err(e) if streams.iter().any(Option::is_some) => {
                self.abort_exchanges();
                self.stopped = Some(e.to_string());
                Err(e)
            }
            _ => Ok(()),
        };
        for (s, st) in streams.iter().enumerate() {
            if let Some(st) = st {
                self.lanes[s].streamed = Some(st.stats());
            }
        }
        let mut first = Ok(());
        for (c, (card, r)) in self.cards.iter_mut().zip(issued).enumerate() {
            card.session.defer_sync(false);
            let finished = card.session.finish_deferred();
            if first.is_ok() {
                first = r.and(finished).map_err(on(c));
            }
        }
        for (lane, list) in self.lanes.iter_mut().zip(&lists) {
            let sent = list.map_or(0, |(_, list)| list.len() as u32);
            lane.rung = lane.rung.wrapping_add(sent);
        }
        // A card whose replay was not issued says why; otherwise a failed stream does.
        match all_issued {
            true => streamed.and(first),
            false => first.and(streamed),
        }
    }
}

impl MeshTrace {
    /// The cards it is of, in the order its capture named them.
    pub fn cards(&self) -> &[usize] {
        &self.captured.cards
    }

    /// Each card's session trace, in the order of [`MeshTrace::cards`].
    pub fn traces(&self) -> &[TraceId] {
        &self.traces
    }

    /// Card `c`'s session trace, if it is of that card.
    pub fn on(&self, c: usize) -> Option<TraceId> {
        let i = self.cards().iter().position(|&of| of == c)?;
        Some(self.traces[i])
    }

    /// The capture's exchanges, in order, each with what its senders send ([`meter`]).
    pub fn exchanges(&self) -> &[ExchangeRecord] {
        &self.captured.exchanges
    }
}

impl<T: Transport> Mesh<T> {
    /// `t` as [`Mesh::read_trace`] reads it, for a snapshot of every card
    /// (`Session::take_snapshot_beside`): which trace each card's is, and what its senders send.
    /// Refused where a transfer is not what a capture makes ([`pack`]).
    pub fn write_trace(&self, t: &MeshTrace, w: &mut Writer) -> Result<()> {
        w.len(t.traces.len());
        for (c, id) in t.cards().iter().zip(&t.traces) {
            w.len(*c);
            w.u64(id.raw());
        }
        for (list, lane) in t.captured.lists.iter().zip(&self.lanes) {
            w.len(list.len());
            for e in list {
                let made = match e {
                    Entry::Pieces { pieces, signal } => {
                        (*signal == arrived_at(lane.arrived)).then_some(pieces)
                    }
                    Entry::One(_) => None,
                };
                let ranges = made.and_then(|pieces| {
                    let ranges = pieces.iter().map(|p| match (p.src, p.dst) {
                        (Source::Dram(from), Dest::Dram(to)) => Some((from, to)),
                        _ => None,
                    });
                    ranges.collect::<Option<Vec<_>>>()
                });
                let ranges = ranges.ok_or_else(|| {
                    MeshError::Refused("a transfer a snapshot does not hold".into())
                })?;
                w.all(&ranges, |w, (from, to)| {
                    for r in [from, to] {
                        w.u64(r.channel().index().into());
                        w.u64(r.offset());
                    }
                    w.u64(from.len());
                });
            }
        }
        w.all(&t.captured.exchanges, |w, x| {
            w.text(&x.label);
            (x.transfers.iter().chain(&x.pieces)).for_each(|&n| w.u64(n.into()));
            (x.bytes.iter().chain(&x.tensor_bytes)).for_each(|&n| w.u64(n));
        });
        Ok(())
    }

    /// The trace [`Mesh::write_trace`] wrote, of a mesh [`Mesh::joined`] as this one, once each card has its
    /// half (`Session::put_read`). `None` where `r` is not whole.
    pub fn read_trace(&mut self, r: &mut Reader) -> Result<Option<MeshTrace>> {
        let mut channels = Vec::new();
        for (c, card) in self.cards.iter_mut().enumerate() {
            channels.push(card.session.dram_channels().map_err(on(c))?);
        }
        let (n, lanes) = (self.lanes.len(), &self.lanes);
        let read = |r: &mut Reader| {
            let of = r.all(|r| {
                let c = r.size().filter(|&c| c < channels.len())?;
                Some((c, TraceId::from_raw(r.u64()?)))
            })?;
            let (cards, traces) = of.into_iter().unzip();
            let place = |r: &mut Reader, c: usize| {
                let (channel, at) = (r.u64()?, r.u64()?);
                let mut of = channels[c].iter();
                let channel = of.find(|k| u64::from(k.index()) == channel)?;
                Some((*channel, at))
            };
            let list = |r: &mut Reader, lane: &Lane| {
                r.all(|r| {
                    let pieces = r.all(|r| {
                        let (from, to, len) = (place(r, lane.from)?, place(r, lane.to)?, r.u64()?);
                        Some(Piece {
                            src: Source::Dram(from.0.range(from.1, len)?),
                            dst: Dest::Dram(to.0.range(to.1, len)?),
                            len: len.try_into().ok()?,
                        })
                    })?;
                    let signal = arrived_at(lane.arrived);
                    Some(Entry::Pieces { pieces, signal })
                })
            };
            let lists: Option<Vec<_>> = lanes.iter().map(|l| list(r, l)).collect();
            let lists = lists?;
            let exchanges = r.all(|r| {
                let label = r.text()?.into();
                let counts = |r: &mut Reader| (0..n).map(|_| r.u32()).collect::<Option<Vec<_>>>();
                let (transfers, pieces) = (counts(r)?, counts(r)?);
                let sizes = |r: &mut Reader| (0..n).map(|_| r.u64()).collect::<Option<Vec<_>>>();
                let (bytes, tensor_bytes) = (sizes(r)?, sizes(r)?);
                Some(ExchangeRecord {
                    label,
                    transfers,
                    pieces,
                    bytes,
                    tensor_bytes,
                })
            })?;
            let captured = Captured {
                cards,
                lists,
                exchanges,
            };
            Some((traces, captured))
        };
        Ok(read(r).map(|(traces, captured)| {
            let id = self.next_trace;
            self.next_trace += 1;
            MeshTrace {
                traces,
                captured,
                id,
            }
        }))
    }

    /// Release a mesh trace's session traces.
    pub fn release(&mut self, t: MeshTrace) -> Result<()> {
        for l in &mut self.lanes {
            if l.loaded == Some(t.id) {
                l.loaded = None;
            }
        }
        for (&c, &id) in t.cards().iter().zip(&t.traces) {
            self.cards[c].session.release_trace(id).map_err(on(c))?;
        }
        Ok(())
    }
}
