//! The meter of a mesh trace's exchanges (`docs/guide/multi-card.md`):
//! what each exchange of one replay moved, and where its time went on the E1s.
//!
//! A capture records each exchange's transfers, pieces and bytes a sender, labelled with card
//! 0's op label when it was enqueued ([`ExchangeRecord`]; burn-tt's tensor-parallel engine sets
//! `tp gather: <what made the result>`). [`super::Mesh::replay_metered`] runs one replay with
//! every E1's trace ring on and reads each sender's `queue::ISSUED` before and after: a sender's
//! transfers are numbered in order (from its session's start, `Mover::start_seq`, plus `ISSUED` + 1), so exchange
//! `i`'s transfers on sender `s` are the next `transfers[s]` numbers after exchange `i - 1`'s.
//! [`MeteredReplay::spans`] joins the rings' events to the exchanges by those numbers.
//!
//! **What it can and cannot see.** Each E1 stamps its own 32-bit cycle counter; the four E1s'
//! counters are not aligned with each other (or with the Tensix wall clock), so every span is
//! between two events of one E1: the sender's pickup, pieces read (NoC-in), data and record
//! latched (wire), acknowledgement seen; the receiver's record seen, landed, pieces written
//! (NoC-out), acknowledgement sent (its signal before). A card's wait at the exchange op (its
//! bell to the other card's arrival) is on Tensix, not on any one E1: the profile mode times
//! the exchange op (`tp gather: ...` labels). A ring holds 1,024 events (five a transfer on a
//! sender, four on a receiver): a replay that fills one leaves its events a prefix, and the
//! exchanges past it are reported unrecorded, never as zero. The simulator does not model the
//! counter (divergence row 71): there, rings are `None` and only the records and numbering are
//! checked.

// `s` names a sender: it indexes every per-sender array alike.
#![allow(clippy::needless_range_loop)]

use tt_device::Transport;
use tt_isa::eth::mover::event as ev;

use super::error::Result;
use super::trace::MeshTrace;
use super::Mesh;
use crate::link::{Entry, EthEvent, LinkError};
use crate::session::Session;

#[cfg(doc)]
use super::meter;

/// One exchange of a capture, as its senders' lists hold it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExchangeRecord {
    /// Card 0's op label when the exchange was enqueued (`Session::op_label`).
    pub label: String,
    /// Per lane (on a pair, `s` is card `s`'s sends): its transfers (list entries).
    pub transfers: Vec<u32>,
    /// Per lane: the pieces its vectored entries name.
    pub pieces: Vec<u32>,
    /// Per lane: the data bytes its entries move.
    pub bytes: Vec<u64>,
    /// Per lane: the bytes of the tile slots of the tensors it sends, counted from the
    /// tensors themselves (so a packing that dropped or repeated a byte would differ).
    pub tensor_bytes: Vec<u64>,
}

impl ExchangeRecord {
    /// An exchange of `lists` (lane `l`'s sends in `lists[l]`), labelled `label`.
    pub(crate) fn of(label: &str, lists: &[Vec<Entry>], tensor_bytes: Vec<u64>) -> Self {
        let n = lists.len();
        let mut r = ExchangeRecord {
            label: label.to_string(),
            transfers: vec![0; n],
            pieces: vec![0; n],
            bytes: vec![0; n],
            tensor_bytes,
        };
        for s in 0..n {
            r.transfers[s] = lists[s].len() as u32;
            for e in &lists[s] {
                match e {
                    Entry::One(t) => r.bytes[s] += u64::from(t.len),
                    Entry::Pieces { pieces, .. } => {
                        r.pieces[s] += pieces.len() as u32;
                        r.bytes[s] += pieces.iter().map(|p| u64::from(p.len)).sum::<u64>();
                    }
                }
            }
        }
        r
    }
}

/// Every E1's trace ring of a mesh: `[l][0]` lane `l`'s sending end, `[l][1]` its
/// receiving end.
pub type E1Rings = Vec<[Vec<EthEvent>; 2]>;

/// One replay of a mesh trace: its exchanges, each sender's numbering and every E1's ring.
#[derive(Clone, Debug)]
pub struct MeteredReplay {
    pub exchanges: Vec<ExchangeRecord>,
    /// Per lane: the number of the replay's first transfer (its start plus `ISSUED` + 1 before it).
    pub first_seq: Vec<u32>,
    /// Per lane: how far its `ISSUED` advanced over the replay (its list's length when the
    /// numbering holds).
    pub sent: Vec<u32>,
    /// `[l][0]` lane `l`'s sending end, `[l][1]` its receiving end, in order. `None` on the simulator.
    pub rings: Option<E1Rings>,
    /// Whether each ring filled: its events are then a prefix of the replay's.
    pub filled: Vec<[bool; 2]>,
}

/// One sender's transfers of one exchange, in its E1s' cycles, summed over the transfers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stages {
    /// Sender: pickup -> every piece read into the stage (NoC #1 reads, GDDR or L1).
    pub noc_in: u64,
    /// Sender: pieces read -> data and record latched by the TX queue (the wire's issue).
    pub wire: u64,
    /// Sender: record latched -> acknowledgement seen: the data's and record's flight, the
    /// receiver's whole turn and the acknowledgement's flight.
    pub remote: u64,
    /// Receiver: record seen -> its data landed (the RX queue drained).
    pub landing: u64,
    /// Receiver: landed -> every piece written out (NoC #1 writes).
    pub noc_out: u64,
    /// Receiver: pieces written -> acknowledgement latched (the arrival signal's atomic first).
    pub signal: u64,
    /// Sender: an acknowledgement seen -> the next transfer's pickup, between this exchange's
    /// transfers (the loop and the doorbell's read).
    pub gaps: u64,
    /// Sender: the first transfer's pickup -> the last's acknowledgement seen.
    pub span: u64,
    /// Sender: the previous exchange's last acknowledgement -> this one's first pickup (`None`
    /// for its first exchange with transfers): the card's work between the two bells, on E1.
    pub idle_before: Option<u64>,
}

/// An exchange and each sender's stages (`None` where an event of it is missing: a ring that
/// filled, or no rings).
#[derive(Clone, Debug)]
pub struct ExchangeSpans {
    pub record: ExchangeRecord,
    pub stages: Vec<Option<Stages>>,
}

impl MeteredReplay {
    /// Whether every sender's `ISSUED` advanced by exactly its transfers in the records: the
    /// numbering [`MeteredReplay::spans`] joins by.
    pub fn numbered(&self) -> bool {
        (0..self.sent.len())
            .all(|s| self.exchanges.iter().map(|e| e.transfers[s]).sum::<u32>() == self.sent[s])
    }

    /// Each exchange's stages, joined by transfer number.
    pub fn spans(&self) -> Vec<ExchangeSpans> {
        let mut out: Vec<ExchangeSpans> = self
            .exchanges
            .iter()
            .map(|r| ExchangeSpans {
                record: r.clone(),
                stages: vec![None; self.sent.len()],
            })
            .collect();
        let Some(rings) = &self.rings else {
            return out;
        };
        for s in 0..self.sent.len() {
            let (tx, rx) = (&rings[s][0], &rings[s][1]);
            let at = |t: &[EthEvent], e: u32, seq: u32| {
                t.iter()
                    .find(|x| x.event == e && x.seq == seq)
                    .map(|x| x.cycles)
            };
            let span = |a: u32, b: u32| u64::from(b.wrapping_sub(a));
            let mut seq = self.first_seq[s];
            let mut last_ack: Option<u32> = None;
            for x in &mut out {
                let n = x.record.transfers[s];
                if n == 0 {
                    x.stages[s] = Some(Stages::default());
                    continue;
                }
                let mut st = Stages::default();
                let mut whole = true;
                let mut prev_ack: Option<u32> = None;
                let mut first_pick = None;
                for q in (0..n).map(|k| seq.wrapping_add(k)) {
                    let got = (|| {
                        let pick = at(tx, ev::SEND_PICKUP, q)?;
                        let read = at(tx, ev::NOC_IN_DONE, q)?;
                        let sent = at(tx, ev::RECORD_SENT, q)?;
                        let acked = at(tx, ev::ACK_SEEN, q)?;
                        let seen = at(rx, ev::RECORD_SEEN, q)?;
                        let landed = at(rx, ev::LANDED, q)?;
                        let written = at(rx, ev::NOC_OUT_DONE, q)?;
                        let ack_sent = at(rx, ev::ACK_SENT, q)?;
                        Some([pick, read, sent, acked, seen, landed, written, ack_sent])
                    })();
                    let Some([pick, read, sent, acked, seen, landed, written, ack_sent]) = got
                    else {
                        whole = false;
                        break;
                    };
                    st.noc_in += span(pick, read);
                    st.wire += span(read, sent);
                    st.remote += span(sent, acked);
                    st.landing += span(seen, landed);
                    st.noc_out += span(landed, written);
                    st.signal += span(written, ack_sent);
                    if let Some(p) = prev_ack {
                        st.gaps += span(p, pick);
                    }
                    first_pick.get_or_insert(pick);
                    prev_ack = Some(acked);
                }
                seq = seq.wrapping_add(n);
                if !whole {
                    // Past a filled ring: nothing later is whole either.
                    last_ack = None;
                    continue;
                }
                let (first, last) = (first_pick.expect("n > 0"), prev_ack.expect("n > 0"));
                st.span = span(first, last);
                st.idle_before = last_ack.map(|a| span(a, first));
                last_ack = Some(last);
                x.stages[s] = Some(st);
            }
        }
        out
    }
}

impl<T: Transport> Mesh<T>
where
    Session<T>: Send,
{
    /// [`Mesh::replay`] once with every E1's trace ring on ([`meter`]): every card idle and
    /// every sender settled before and after, each sender's `SENT` read on either side, and
    /// the rings taken (a filled ring as its prefix). On the simulator, which does not model
    /// E1's counter, no ring is recorded: the records and the numbering alone. Slower than a
    /// replay (the host reads every ring): a meter, not a timing.
    pub fn replay_metered(&mut self, t: &MeshTrace) -> Result<MeteredReplay> {
        let simulated = self
            .cards
            .iter_mut()
            .any(|c| c.session.device().transport().is_simulated());
        self.sync()?;
        let before = self.senders_sent()?;
        if !simulated {
            self.set_e1_trace(true)?;
        }
        let replayed = self.replay(t).and_then(|()| self.sync());
        let rings = match simulated {
            true => None,
            false => {
                let taken = self.take_e1_trace_prefixes();
                let off = self.set_e1_trace(false);
                let taken = taken?;
                off?;
                Some(taken)
            }
        };
        replayed?;
        let after = self.senders_sent()?;
        let (rings, filled) = match rings {
            Some((r, f)) => (Some(r), f),
            None => (None, vec![[false; 2]; self.lanes.len()]),
        };
        Ok(MeteredReplay {
            exchanges: t.exchanges().to_vec(),
            first_seq: (self.lanes.iter().zip(&before))
                .map(|(l, n)| l.start_seq().wrapping_add(*n).wrapping_add(1))
                .collect(),
            sent: (after.iter().zip(&before))
                .map(|(a, b)| a.wrapping_sub(*b))
                .collect(),
            rings,
            filled,
        })
    }
}

impl<T: Transport> Mesh<T> {
    /// Start (`on`) or stop recording at every E1 of the mesh (`mover::TRACE`,
    /// each E1's own cycle counter). Only between exchanges: call
    /// [`Mesh::settle`] first. Silicon-only (ttsim does not model the counter).
    pub fn set_e1_trace(&mut self, on: bool) -> Result<()> {
        for lane in &mut self.lanes {
            for card in lane.ends() {
                let end = lane.end_on(card);
                let c = &mut self.cards[card];
                lane.mover
                    .set_trace(c.session.device(), &c.window, end, on)?;
            }
        }
        Ok(())
    }

    /// What every E1 recorded since [`Mesh::set_e1_trace`]: `[l][0]` lane `l`'s
    /// sending end, `[l][1]` its receiving end.
    pub fn take_e1_traces(&mut self) -> Result<E1Rings> {
        let mut out: E1Rings = vec![Default::default(); self.lanes.len()];
        for (s, lane) in self.lanes.iter_mut().enumerate() {
            for card in lane.ends() {
                let end = lane.end_on(card);
                let c = &mut self.cards[card];
                let t = lane.mover.take_trace(c.session.device(), &c.window, end)?;
                out[s][usize::from(card != lane.from)] = t;
            }
        }
        Ok(out)
    }

    /// [`Mesh::take_e1_traces`], a ring that filled returned as the prefix it holds, flagged
    /// (`[l][0]` lane `l`'s sending end, `[l][1]` the receiving end).
    pub fn take_e1_trace_prefixes(&mut self) -> Result<(E1Rings, Vec<[bool; 2]>)> {
        let mut out: E1Rings = vec![Default::default(); self.lanes.len()];
        let mut filled = vec![[false; 2]; self.lanes.len()];
        for (s, lane) in self.lanes.iter_mut().enumerate() {
            for card in lane.ends() {
                let end = lane.end_on(card);
                let c = &mut self.cards[card];
                let (t, full) =
                    (lane.mover).take_trace_prefix(c.session.device(), &c.window, end)?;
                out[s][usize::from(card != lane.from)] = t;
                filled[s][usize::from(card != lane.from)] = full;
            }
        }
        Ok((out, filled))
    }

    /// Each sender's `queue::ISSUED`: the number of its last transfer.
    fn senders_sent(&mut self) -> Result<Vec<u32>> {
        let mut out = vec![0; self.lanes.len()];
        for (lane, sent) in self.lanes.iter().zip(&mut out) {
            let end = lane.end_on(lane.from);
            let c = &mut self.cards[lane.from];
            *sent = c
                .session
                .device()
                .read32(&c.window, end.coord(), tt_isa::eth::mover::queue::ISSUED)
                .map_err(LinkError::from)?;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(event: u32, seq: u32, cycles: u32) -> EthEvent {
        EthEvent { event, seq, cycles }
    }

    /// One transfer `seq` picked up at `t`: each stage 10 cycles longer than the last.
    fn transfer(tx: &mut Vec<EthEvent>, rx: &mut Vec<EthEvent>, seq: u32, t: u32) -> u32 {
        tx.push(ev(ev::SEND_PICKUP, seq, t));
        tx.push(ev(ev::NOC_IN_DONE, seq, t + 10));
        tx.push(ev(ev::DATA_SENT, seq, t + 20));
        tx.push(ev(ev::RECORD_SENT, seq, t + 30));
        // The receiver's counter is another E1's: unrelated to the sender's, and wrapping
        // between its record and its landing.
        let r = u32::MAX - 19;
        rx.push(ev(ev::RECORD_SEEN, seq, r));
        rx.push(ev(ev::LANDED, seq, r.wrapping_add(40)));
        rx.push(ev(ev::NOC_OUT_DONE, seq, r.wrapping_add(90)));
        rx.push(ev(ev::ACK_SENT, seq, r.wrapping_add(150)));
        tx.push(ev(ev::ACK_SEEN, seq, t + 200));
        t + 200
    }

    fn record(label: &str, n: [u32; 2]) -> ExchangeRecord {
        ExchangeRecord {
            label: label.into(),
            transfers: n.into(),
            ..Default::default()
        }
    }

    #[test]
    fn spans_join_each_exchanges_transfers_by_number() {
        let (mut tx0, mut rx0, mut tx1, mut rx1) = (vec![], vec![], vec![], vec![]);
        // Sender 0: exchange a two transfers (7, 8), b none, c one (9). Sender 1 starts at 100.
        let end = transfer(&mut tx0, &mut rx0, 7, 1000);
        let end = transfer(&mut tx0, &mut rx0, 8, end + 5);
        transfer(&mut tx0, &mut rx0, 9, end + 1000);
        transfer(&mut tx1, &mut rx1, 100, 50);
        transfer(&mut tx1, &mut rx1, 101, 5000);
        let m = MeteredReplay {
            exchanges: vec![
                record("a", [2, 1]),
                record("b", [0, 0]),
                record("c", [1, 1]),
            ],
            first_seq: vec![7, 100],
            sent: vec![3, 2],
            rings: Some(vec![[tx0, rx0], [tx1, rx1]]),
            filled: vec![[false; 2]; 2],
        };
        assert!(m.numbered());
        let s = m.spans();
        let a0 = s[0].stages[0].unwrap();
        assert_eq!(
            (a0.noc_in, a0.wire, a0.remote, a0.landing, a0.noc_out, a0.signal),
            (20, 40, 340, 80, 100, 120),
            "two transfers' stages summed, the receiver's across its counter's wrap"
        );
        assert_eq!((a0.gaps, a0.span, a0.idle_before), (5, 405, None));
        assert_eq!(s[1].stages[0], Some(Stages::default()), "no transfers");
        let c0 = s[2].stages[0].unwrap();
        assert_eq!((c0.span, c0.idle_before), (200, Some(1000)));
        assert_eq!(s[2].stages[1].unwrap().idle_before, Some(5000 - 250));
    }

    /// A window's numbers cross the wrap through 0, which is one of them.
    #[test]
    fn spans_join_transfers_across_the_wrap() {
        let (mut tx, mut rx) = (vec![], vec![]);
        let end = transfer(&mut tx, &mut rx, u32::MAX, 0);
        let end = transfer(&mut tx, &mut rx, 0, end + 5);
        transfer(&mut tx, &mut rx, 1, end + 7);
        let m = MeteredReplay {
            exchanges: vec![record("a", [2, 0]), record("b", [1, 0])],
            first_seq: vec![u32::MAX, 1],
            sent: vec![3, 0],
            rings: Some(vec![[tx, rx], [vec![], vec![]]]),
            filled: vec![[false; 2]; 2],
        };
        assert!(m.numbered());
        let s = m.spans();
        assert_eq!(s[0].stages[0].unwrap().gaps, 5);
        assert_eq!(s[1].stages[0].unwrap().idle_before, Some(7));
    }

    #[test]
    fn a_missing_event_leaves_its_exchange_and_the_rest_unrecorded() {
        let (mut tx, mut rx) = (vec![], vec![]);
        let end = transfer(&mut tx, &mut rx, 1, 0);
        transfer(&mut tx, &mut rx, 2, end + 10);
        // A filled ring: the second transfer's acknowledgement never recorded.
        tx.pop();
        let m = MeteredReplay {
            exchanges: vec![record("a", [1, 0]), record("b", [1, 0])],
            first_seq: vec![1, 1],
            sent: vec![2, 0],
            rings: Some(vec![[tx, rx], [vec![], vec![]]]),
            filled: vec![[true, false], [false, false]],
        };
        let s = m.spans();
        assert!(s[0].stages[0].is_some());
        assert_eq!(s[1].stages[0], None, "never reported as zero");
        // Numbered off by one: the join would be wrong, and says so.
        let off = MeteredReplay {
            sent: vec![3, 0],
            ..m
        };
        assert!(!off.numbered());
    }
}
