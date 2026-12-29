//! Exchanges: tensors moved between neighbours by one op on each card.

use tt_device::Transport;
use tt_isa::noc::{Noc0, NocCoord};

use super::error::{on, MeshError, Result};
use super::meter::ExchangeRecord;
use super::transfers::{list_size, slot_bytes, transfers_many, PROBE_LIST_PIECES};
use super::{pair, ring, Mesh, ARRIVED, BELL};
use crate::graph::OpDesc;
use crate::link::{Entry, LinkError, RingShape, Signal};
use crate::session::Session;
use crate::tensor::{DramTensor, Step, TensorError};

#[cfg(doc)]
use super::{meter, Lane};
#[cfg(doc)]
use crate::link::Mover;

/// Tensors to copy from one card to a neighbour ([`Mesh::move_into`]).
#[derive(Clone, Copy)]
pub struct Move<'a> {
    pub from: usize,
    pub to: usize,
    pub sent: &'a [&'a DramTensor],
    /// On `to`, one a sent tensor, of its shape and element.
    pub into: &'a [&'a DramTensor],
}

/// Exchanges folded together: each lane's transfers, and each card's entries a neighbour, in
/// order, and its exchanged tensors (its op's description, joined).
pub(super) struct Fold {
    lists: Vec<Vec<Entry>>,
    /// By lane, for [`Lane::in_flight`].
    tensors: Vec<Vec<DramTensor>>,
    entries: Vec<Vec<Vec<[u32; 8]>>>,
    descs: Vec<Option<OpDesc>>,
}

/// What an exchange's transfer rings on the card it lands on, whose words are at `words`.
pub(super) fn arrived_at(words: NocCoord<Noc0>) -> Signal {
    Signal::Tensix(words, tt_isa::dm::credit_word(ARRIVED))
}

impl<T: Transport> Mesh<T> {
    /// Wait until lane `l`'s sender has sent everything its card's ops have rung
    /// (its E1 has read every source), so its list may be reloaded and the
    /// sources freed.
    pub(super) fn settle_sender(&mut self, l: usize) -> Result<()> {
        self.usable()?;
        let lane = &self.lanes[l];
        let end = lane.end_on(lane.from);
        let c = &mut self.cards[lane.from];
        lane.mover.wait_word(
            c.session.device(),
            &c.window,
            end,
            end.coord(),
            tt_isa::eth::mover::queue::ISSUED,
            lane.rung,
        )?;
        self.lanes[l].in_flight.clear();
        Ok(())
    }

    /// Refused once the senders stopped at a failed streamed replay
    /// ([`MeshError::Stopped`]).
    pub fn usable(&self) -> Result<()> {
        match &self.stopped {
            Some(why) => Err(MeshError::Stopped { why: why.clone() }),
            None => Ok(()),
        }
    }

    /// Wait until every sender has sent everything rung so far: then the mesh holds no tensor of
    /// an exchange any more. ([`Session::sync`] on a card
    /// waits for its ops, which wait for what it receives, not for what it
    /// sent.)
    pub fn settle(&mut self) -> Result<()> {
        (0..self.lanes.len()).try_for_each(|l| self.settle_sender(l))
    }

    /// Tensors copied from cards to their neighbours, all in one exchange: each [`Move`]'s `sent`
    /// into its `into`, no two moves between the same cards the same way. Device-driven and
    /// asynchronous: the ops that follow on each card run after the data is there. A lane's tensors
    /// go in as few vectored transfers as fit, and each card runs one op for the lot, so the
    /// exchange's fixed cost is paid once, not once a tensor (the data-parallel lane's gradient
    /// exchanges). The mesh holds the tensors until they are across ([`Mesh::settle`], or a later
    /// exchange on their lane, which settles first): a caller may drop its own at once, but not
    /// write to a sent one before that. No op but the exchange's own runs on any card.
    pub fn move_into(&mut self, moves: &[Move]) -> Result<()> {
        let mut lists: Vec<Vec<Entry>> = vec![Vec::new(); self.lanes.len()];
        let mut bytes = vec![0; self.lanes.len()];
        let mut tensors = vec![Vec::new(); self.lanes.len()];
        for (i, m) in moves.iter().enumerate() {
            let (from, to) = (m.from, m.to);
            if let Some(c) = &self.capture {
                if !(c.cards.contains(&from) && c.cards.contains(&to)) {
                    return Err(MeshError::Refused(format!(
                        "a move from card {from} to card {to} in a capture of cards {:?}",
                        c.cards
                    )));
                }
            }
            let l = self.lane(from, to).ok_or_else(|| {
                MeshError::Refused(format!(
                    "card {from} has no link to card {to}: a tensor goes from a card to its \
                     neighbours"
                ))
            })?;
            if moves[..i].iter().any(|o| (o.from, o.to) == (from, to)) {
                return Err(MeshError::Refused(format!(
                    "two moves from card {from} to card {to} in one exchange: name every tensor in \
                     one"
                )));
            }
            if m.sent.len() != m.into.len() {
                return Err(MeshError::Refused(format!(
                    "card {to} has {} destinations for card {from}'s {} tensors",
                    m.into.len(),
                    m.sent.len()
                )));
            }
            for (i, (t, o)) in m.sent.iter().zip(m.into).enumerate() {
                if (t.rows, t.cols, t.elem) != (o.rows, o.cols, o.elem) {
                    return Err(MeshError::Refused(format!(
                        "card {to}'s destination {i} is [{}, {}] {:?}, card {from} sends [{}, {}] \
                         {:?}",
                        o.rows, o.cols, o.elem, t.rows, t.cols, t.elem
                    )));
                }
            }
            let pairs: Vec<_> = m.sent.iter().copied().zip(m.into.iter().copied()).collect();
            lists[l] = transfers_many(&pairs, self.lanes[l].arrived, self.max_transfer(), from);
            bytes[l] = slot_bytes(m.sent.iter().copied());
            if self.capture.is_none() {
                tensors[l] = m.sent.iter().chain(m.into).map(|&t| t.clone()).collect();
            }
        }
        for m in moves {
            for o in m.into {
                (self.cards[m.to].session.drop_twin(o)).map_err(on(m.to))?;
            }
        }
        let descs = (0..self.len()).map(|c| {
            let sent = moves.iter().filter(|m| m.from == c).flat_map(|m| m.sent);
            let into = moves.iter().filter(|m| m.to == c).flat_map(|m| m.into);
            // It reads what its card sends and writes what its card receives, through the E1s,
            // not its own movers.
            OpDesc::new("mesh exchange", sent.copied(), into.copied()).moved_by("E1")
        });
        self.run_exchange(&lists, tensors, descs.collect())?;
        for (n, c) in self.cards.iter_mut().enumerate() {
            let sends = moves.iter().filter(|m| m.from == n).map(|m| {
                // Where each sends the other something, the exchange's end says where both are.
                // Folded exchanges are one op at the fold's end: none says yet where the other
                // card is.
                let back = moves
                    .iter()
                    .any(|o| (o.from, o.to) == (m.to, n) && !o.sent.is_empty());
                let both = self.fold.is_none() && back && !m.sent.is_empty();
                (c.side(m.to), m.sent, both)
            });
            let sends: Vec<_> = sends.collect();
            c.session.note_exchange(&sends).map_err(on(n))?;
        }
        for (t, o) in moves.iter().flat_map(|m| m.sent.iter().zip(m.into)) {
            o.set_pad(t.pad());
        }
        self.captured(lists, bytes);
        Ok(())
    }

    /// [`Mesh::move_into`] into new tensors: for each `(from, to, sent)`, the tensors made on card
    /// `to`, in order. Allocating them is an op on that card.
    pub fn moved(
        &mut self,
        moves: &[(usize, usize, &[&DramTensor])],
    ) -> Result<Vec<Vec<DramTensor>>> {
        let mut out: Vec<Vec<DramTensor>> = Vec::with_capacity(moves.len());
        for &(from, to, sent) in moves {
            let Some(side) = self.lane(from, to).map(|_| self.cards[to].side(from)) else {
                // `move_into`'s to refuse.
                out.push(sent.iter().map(|&t| t.clone()).collect());
                continue;
            };
            let session = &mut self.cards[to].session;
            let landing =
                |t: &&DramTensor| (session.landing(side, t.rows, t.cols, t.elem)).map_err(on(to));
            out.push(sent.iter().map(landing).collect::<Result<_>>()?);
        }
        let into: Vec<Vec<&DramTensor>> = out.iter().map(|os| os.iter().collect()).collect();
        let each = moves.iter().zip(&into);
        let each = each.map(|(&(from, to, sent), into)| Move {
            from,
            to,
            sent,
            into,
        });
        self.move_into(&each.collect::<Vec<_>>())?;
        Ok(out)
    }

    /// Every card of `group`'s tensors on every card of it: `parts[i]` are card `group[i]`'s, and
    /// `[i][j]` of what is returned, on card `group[i]`, card `group[j]`'s, in order; nothing where
    /// `i == j` (the caller's own). Shapes may differ from card to card.
    ///
    /// `group` lists cards in order, each a neighbour of the one before. Parts travel both ways at
    /// once, each card passing on what the last exchange brought it: `len / 2` exchanges where the
    /// group is a whole ring, `len - 1` along a line (part of a ring, or a pair: one).
    ///
    /// The mesh holds every tensor until it is across, as [`Mesh::move_into`] says.
    pub fn all_gather(
        &mut self,
        group: &[usize],
        parts: &[&[&DramTensor]],
    ) -> Result<Vec<Vec<Vec<DramTensor>>>> {
        let k = group.len();
        if parts.len() != k {
            return Err(MeshError::Refused(format!(
                "parts of {} cards for a group of {k}",
                parts.len()
            )));
        }
        for (i, c) in group.iter().enumerate() {
            let apart = i > 0 && self.lane(group[i - 1], *c).is_none();
            if apart || *c >= self.len() || group[..i].contains(c) {
                return Err(MeshError::Refused(format!(
                    "a group is cards in order, each once and each a neighbour of the one before, \
                     of this mesh's {}: got {group:?}",
                    self.len()
                )));
            }
        }
        let mut out: Vec<Vec<Vec<DramTensor>>> = Vec::new();
        out.resize_with(k, || (0..k).map(|_| Vec::new()).collect());
        for hops in ring::gather_steps(k, k > 2 && k == self.len()) {
            let sent: Vec<Vec<&DramTensor>> = (hops.iter())
                .map(|h| match h.part == h.from {
                    true => parts[h.part].to_vec(),
                    false => out[h.from][h.part].iter().collect(),
                })
                .collect();
            let moves: Vec<_> = (hops.iter().zip(&sent))
                .map(|(h, sent)| (group[h.from], group[h.to], sent.as_slice()))
                .collect();
            let got = self.moved(&moves)?;
            for (h, ts) in hops.iter().zip(got) {
                out[h.to][h.part] = ts;
            }
        }
        Ok(out)
    }

    /// Refused unless this mesh is a pair.
    fn a_pair(&self) -> Result<()> {
        match self.len() {
            2 => Ok(()),
            n => Err(MeshError::Refused(format!(
                "an exchange of a pair, on a mesh of {n} cards"
            ))),
        }
    }

    /// On a pair, each card's `sent[c]` into a new tensor of its shape on the other card:
    /// returns `[on card 0 (card 1's), on card 1 (card 0's)]` ([`Mesh::moved`]).
    /// [`Mesh::exchange_into`] writes into existing ones.
    pub fn exchange(&mut self, sent: [&DramTensor; 2]) -> Result<[DramTensor; 2]> {
        let got = self.exchange_many([&[sent[0]], &[sent[1]]])?;
        Ok(got.map(|ts| ts.into_iter().next().expect("one sent")))
    }

    /// [`Mesh::exchange`] into existing tensors: `into[r]`, on card `r`, takes
    /// the other card's `sent[1 - r]`, which must have its shape and element.
    pub fn exchange_into(&mut self, sent: [&DramTensor; 2], into: [&DramTensor; 2]) -> Result<()> {
        self.exchange_many_into([&[sent[0]], &[sent[1]]], [&[into[0]], &[into[1]]])
    }

    /// Several tensors each way in one exchange of a pair: card `c`'s `sent[c]` (any
    /// number, any shapes) into new tensors on the other card, returned in
    /// order, `[on card 0 (card 1's), on card 1 (card 0's)]`.
    pub fn exchange_many(&mut self, sent: [&[&DramTensor]; 2]) -> Result<[Vec<DramTensor>; 2]> {
        self.a_pair()?;
        let got = self.moved(&[(1, 0, sent[1]), (0, 1, sent[0])])?;
        Ok(pair(got))
    }

    /// [`Mesh::exchange_many`] into existing tensors: `into[r][i]`, on card
    /// `r`, takes the other card's `sent[1 - r][i]`, of its shape and element.
    pub fn exchange_many_into(
        &mut self,
        sent: [&[&DramTensor]; 2],
        into: [&[&DramTensor]; 2],
    ) -> Result<()> {
        self.a_pair()?;
        let way = |from: usize, to: usize| Move {
            from,
            to,
            sent: sent[from],
            into: into[to],
        };
        self.move_into(&[way(1, 0), way(0, 1)])
    }

    /// An exchange's transfers kept by an open capture, with its record ([`meter`]).
    fn captured(&mut self, lists: Vec<Vec<Entry>>, tensor_bytes: Vec<u64>) {
        let label = self.cards[0].session.op_label();
        if let Some(c) = self.capture.as_mut() {
            c.exchanges
                .push(ExchangeRecord::of(label, &lists, tensor_bytes));
            for (to, from) in c.lists.iter_mut().zip(lists) {
                to.extend(from);
            }
        }
    }

    /// Card `c`'s entries for one exchange, a neighbour each: ring its sender by what its lane
    /// takes in `lists`, wait for what comes back.
    fn entries_of(&self, c: usize, lists: &[Vec<Entry>]) -> Vec<Vec<[u32; 8]>> {
        let card = &self.cards[c];
        let len = |from, to| {
            let lane = self
                .lane(from, to)
                .expect("neighbours have a lane each way");
            lists[lane].len() as u32
        };
        let sides = card.peers.iter().zip(&card.words);
        sides
            .map(|(&p, &words)| exchange_entries(words, len(c, p), len(p, c)))
            .collect()
    }

    /// Load each sender's list (once it is idle) and enqueue each card's
    /// ring-and-wait op for `lists` (lane `l`'s sends in `lists[l]`), card
    /// `c`'s op described by `descs[c]`.
    /// `tensors[l]` is what lane `l`'s sends read and write.
    fn run_exchange(
        &mut self,
        lists: &[Vec<Entry>],
        tensors: Vec<Vec<DramTensor>>,
        descs: Vec<OpDesc>,
    ) -> Result<()> {
        self.usable()?;
        let entries: Vec<_> = (0..self.len()).map(|c| self.entries_of(c, lists)).collect();
        // A planned capture whose plan stopped queues no op more (`Session::plan_stopped`), and
        // its end refuses it: its card would never ring, its neighbours' transfers would wait
        // out their deadline, and their ops would wait for arrivals that never come. So
        // no card exchanges, nothing loaded and nothing rung, where any card's plan has
        // stopped or would stop at this exchange's op (asked before anything is loaded).
        if self.fold.is_none() {
            let mut takes = true;
            for (card, entries) in self.cards.iter_mut().zip(&entries) {
                let jobs = signal_jobs("mesh exchange", entries.clone());
                if !jobs.is_empty() {
                    takes &= card.session.plan_takes_signal(&jobs);
                }
            }
            if !takes
                || self
                    .cards
                    .iter()
                    .any(|c| c.session.plan_stopped().is_some())
            {
                return Ok(());
            }
        }
        if let Some(c) = self.capture.as_ref() {
            // A trace's list that the region does not hold whole is streamed at its replay
            // ([`Mesh::replay`]); only an entry no ring holds is refused, and the probe's room.
            let most = RingShape::with_slots(2).map_or(0, |r| r.pieces);
            for ((held, new), lane) in c.lists.iter().zip(lists).zip(&self.lanes) {
                let s = lane.from;
                if let Some(n) = new.iter().map(|e| list_size(std::iter::once(e)).1).max() {
                    if n > most {
                        return Err(MeshError::Refused(format!(
                            "card {s}'s exchange has a transfer of {n} pieces, more than a \
                             streamed sender list's ring holds ({most})"
                        )));
                    }
                }
                let (entries, pieces) = list_size(held.iter().chain(new));
                let probe = PROBE_LIST_PIECES.load(std::sync::atomic::Ordering::Relaxed);
                if pieces > probe {
                    return Err(MeshError::Refused(format!(
                        "a mesh trace's exchanges outgrow one loaded list (the probe's {probe} \
                         pieces): card {s}'s sender would hold {entries} entries and {pieces} \
                         pieces at the capture's exchange {}",
                        c.exchanges.len() + 1,
                    )));
                }
            }
        }
        if let Some(f) = self.fold.as_mut() {
            for (to, list) in f.lists.iter_mut().zip(lists) {
                to.extend_from_slice(list);
            }
            for (to, new) in f.tensors.iter_mut().zip(tensors) {
                to.extend(new);
            }
            for (c, (desc, new)) in descs.into_iter().zip(entries).enumerate() {
                for (to, new) in f.entries[c].iter_mut().zip(new) {
                    to.extend(new);
                }
                f.descs[c] = Some(match f.descs[c].take() {
                    Some(d) => d.join(desc),
                    None => desc,
                });
            }
            return Ok(());
        }
        for (l, list) in lists.iter().enumerate() {
            if !list.is_empty() {
                self.load(l, list)?;
            }
        }
        self.hold(tensors);
        let mut parts: Vec<_> = descs.into_iter().zip(entries).map(Some).collect();
        self.on_every(|m, c| {
            let (desc, entries) = parts[c].take().expect("each card's op once");
            m.ring_and_wait(c, "mesh exchange", entries, lists, desc)
        })
    }

    /// Each lane's `tensors`, which the ops about to be queued send, held until its sender is idle.
    fn hold(&mut self, tensors: Vec<Vec<DramTensor>>) {
        for (lane, new) in self.lanes.iter_mut().zip(tensors) {
            lane.in_flight.extend(new);
        }
    }

    /// Run `f` for each card in turn, with any sync a card's session
    /// would make at once (the profile mode, batching off) held until all
    /// have issued: each card's part of an exchange waits for its
    /// neighbours' data, so a card that synced before they issued would wait
    /// out its deadline (`Session::defer_sync`).
    fn on_every(&mut self, mut f: impl FnMut(&mut Self, usize) -> Result<()>) -> Result<()> {
        for c in &mut self.cards {
            c.session.defer_sync(true);
        }
        let mut issued = Ok(());
        self.last_issue.fill(None);
        for c in 0..self.len() {
            issued = f(self, c);
            self.last_issue[c] = Some((std::time::Instant::now(), issued.is_ok()));
            if issued.is_err() {
                break;
            }
        }
        let mut finished = Ok(());
        for (i, c) in self.cards.iter_mut().enumerate() {
            c.session.defer_sync(false);
            if let Err(e) = c.session.finish_deferred() {
                if finished.is_ok() {
                    finished = Err(MeshError::Tensor { card: i, error: e });
                }
            }
        }
        issued.and(finished)
    }

    pub(super) fn load(&mut self, l: usize, list: &[Entry]) -> Result<()> {
        self.lanes[l].loaded = None;
        self.settle_sender(l)?;
        let lane = &mut self.lanes[l];
        let (dir, bell) = (lane.dir(), lane.doorbell());
        let c = &mut self.cards[lane.from];
        let issued =
            (lane.mover).load_entries(c.session.device(), &c.window, dir, bell, list, 0)?;
        if issued != lane.rung {
            return Err(MeshError::Refused(format!(
                "card {}'s sender has sent {issued} transfers, its ops rang {}",
                lane.from, lane.rung
            )));
        }
        Ok(())
    }

    /// Card `c`'s op, `entries` a neighbour ([`Mesh::entries_of`]): ring its senders by what
    /// `lists` holds of their lanes, wait for the neighbours' arrivals and
    /// take them back off the count; `desc` names the tensors exchanged.
    fn ring_and_wait(
        &mut self,
        c: usize,
        what: &'static str,
        entries: Vec<Vec<[u32; 8]>>,
        lists: &[Vec<Entry>],
        desc: OpDesc,
    ) -> Result<()> {
        let jobs = signal_jobs(what, entries);
        if jobs.is_empty() {
            return Ok(());
        }
        signal_op(&mut self.cards[c].session, jobs, desc).map_err(on(c))?;
        for (lane, list) in self.lanes.iter_mut().zip(lists) {
            if lane.from == c {
                lane.rung = lane.rung.wrapping_add(list.len() as u32);
            }
        }
        Ok(())
    }

    /// Fold the exchanges until [`Mesh::fold_end`] into one op a card
    /// (`docs/guide/multi-card.md`): each exchange's
    /// transfers and entries are kept, in order, and `fold_end` loads each
    /// sender's list once and submits one list a card with every exchange's
    /// entries -- no op and no barrier an exchange. Exchange `i + 1`'s ring
    /// follows exchange `i`'s wait on each card, so a chain keeps its order;
    /// only the neighbours' units wait, so the ops between folded exchanges must not be
    /// enqueued meanwhile (a probe of the exchange path's floor, not an API).
    #[doc(hidden)]
    pub fn fold_begin(&mut self) -> Result<()> {
        if self.fold.is_some() {
            return Err(MeshError::Refused("already folding".into()));
        }
        self.fold = Some(Fold {
            lists: vec![Vec::new(); self.lanes.len()],
            tensors: vec![Vec::new(); self.lanes.len()],
            entries: (self.cards.iter())
                .map(|c| vec![Vec::new(); c.peers.len()])
                .collect(),
            descs: vec![None; self.len()],
        });
        Ok(())
    }

    /// See [`Mesh::fold_begin`].
    #[doc(hidden)]
    pub fn fold_end(&mut self) -> Result<()> {
        let f = self
            .fold
            .take()
            .ok_or_else(|| MeshError::Refused("not folding".into()))?;
        for (l, list) in f.lists.iter().enumerate() {
            if !list.is_empty() {
                self.load(l, list)?;
            }
        }
        self.hold(f.tensors);
        let (what, lists) = ("mesh exchanges, folded", f.lists);
        let mut parts: Vec<_> = f.descs.into_iter().zip(f.entries).map(Some).collect();
        self.on_every(|m, c| {
            let (desc, entries) = parts[c].take().expect("each card's op once");
            let desc = desc.unwrap_or_else(|| OpDesc::new(what, [], []).moved_by("E1"));
            m.ring_and_wait(c, what, entries, &lists, desc)
        })
    }
}

impl<T: Transport> Mesh<T> {
    /// Hold card `r`'s receiving E1s in reset: nothing sent to card `r` lands
    /// (a negative control's broken link). The mesh cannot exchange again.
    #[doc(hidden)]
    pub fn park_receiver(&mut self, r: usize) -> Result<()> {
        for lane in self.lanes.iter().filter(|l| l.to == r) {
            let c = &mut self.cards[r];
            (c.session.device())
                .park_e1(&c.window, lane.end_on(r))
                .map_err(LinkError::from)?;
        }
        Ok(())
    }

    /// The exchange's op with no transfer, on each card
    /// (`docs/guide/multi-card.md`): the same three entries on unit 0,
    /// `CREDIT` [`ARRIVED`] by one, `WAIT_CREDIT` for it, `CREDIT` it back
    /// down, so the wait is met at once and no E1 is involved. A trace of
    /// these times the op and its barrier alone.
    #[doc(hidden)]
    pub fn null_exchange(&mut self) -> Result<()> {
        for (c, card) in self.cards.iter_mut().enumerate() {
            // Each card's op waits only for its own word.
            let (x, y) = (card.words[0].x() as u32, card.words[0].y() as u32);
            let arrived = tt_isa::dm::credit_word(ARRIVED);
            let entries = vec![
                [tt_isa::dm::op::CREDIT, x, y, arrived, 1, 0, 0, 0],
                [tt_isa::dm::op::WAIT_CREDIT, arrived, 1, 0, 0, 0, 0, 0],
                [
                    tt_isa::dm::op::CREDIT,
                    x,
                    y,
                    arrived,
                    1u32.wrapping_neg(),
                    0,
                    0,
                    0,
                ],
            ];
            let what = "mesh exchange, no transfer";
            let jobs = signal_jobs(what, vec![entries]);
            signal_op(&mut card.session, jobs, OpDesc::new(what, [], [])).map_err(on(c))?;
        }
        let n = self.lanes.len();
        self.captured(vec![Vec::new(); n], vec![0; n]);
        Ok(())
    }

    /// The most bytes one transfer of an exchange takes ([`Mover::max_transfer`], all alike).
    fn max_transfer(&self) -> u32 {
        self.lanes[0].mover.max_transfer()
    }
}

/// The jobs of a card's exchange op: `entries[p]` on its neighbour `p`'s unit; none where the card
/// neither sends nor receives. A neighbour with nothing to do past the last with something has none.
fn signal_jobs(what: &'static str, mut entries: Vec<Vec<[u32; 8]>>) -> Vec<Vec<Step>> {
    while entries.last().is_some_and(|e| e.is_empty()) {
        entries.pop();
    }
    let job = |entries: Vec<[u32; 8]>| match entries.is_empty() {
        true => Vec::new(),
        false => vec![Step::List { what, entries }],
    };
    entries.into_iter().map(job).collect()
}

/// Submit a card's exchange op: `jobs` on its first units, which only ring and wait on the
/// card's credit words (fixed L1, `tt_isa::dm::credit_word`), never in `DATA`. Its record says
/// so (`crate::l1::note_planned`, `DATA.base`): a capture holding it can then be planned for L1
/// residency and keep a region (`Session::set_residency`), which an op of unknown layout refuses.
fn signal_op<T: Transport>(
    session: &mut Session<T>,
    jobs: Vec<Vec<Step>>,
    desc: OpDesc,
) -> std::result::Result<(), TensorError> {
    let none = tt_isa::l1::DATA.base;
    crate::l1::note_planned(crate::l1::Planned {
        top: none,
        need: none,
    });
    session.submit_jobs_on_first(jobs, desc)
}

/// A card's entries for one exchange with a neighbour, whose words are at `words`: ring its sender
/// by `k_out`, wait for `k_in` arrivals and take them back off the count.
fn exchange_entries(words: NocCoord<Noc0>, k_out: u32, k_in: u32) -> Vec<[u32; 8]> {
    let (x, y) = (words.x() as u32, words.y() as u32);
    let (bell, arrived) = (
        tt_isa::dm::credit_word(BELL),
        tt_isa::dm::credit_word(ARRIVED),
    );
    let mut entries = Vec::new();
    if k_out > 0 {
        entries.push([tt_isa::dm::op::CREDIT, x, y, bell, k_out, 0, 0, 0]);
    }
    if k_in > 0 {
        entries.push([tt_isa::dm::op::WAIT_CREDIT, arrived, k_in, 0, 0, 0, 0, 0]);
        entries.push([
            tt_isa::dm::op::CREDIT,
            x,
            y,
            arrived,
            k_in.wrapping_neg(),
            0,
            0,
            0,
        ]);
    }
    entries
}
