//! What a failure's report says of the cards and the links' ends.

use tt_device::{Transport, Window};
use tt_isa::noc::{Noc0, NocCoord};

use super::error::{on, MeshError};
use super::{Card, Mesh, ARRIVED, BELL};
use crate::link::Mover;
use crate::tensor::TensorError;

#[cfg(doc)]
use crate::session::Session;

/// A word read for a failure's report.
fn word<T: Transport>(
    d: &mut tt_device::Device<T>,
    window: &Window,
    at: NocCoord<Noc0>,
    addr: u64,
) -> String {
    let read = d.read32(window, at, addr);
    read.map_or_else(|_| "?".to_string(), |v| format!("{v:#x}"))
}

impl<T: Transport> Mesh<T> {
    /// `, expected E, got G` for a sequence anomaly's code at lane `l`'s end on
    /// `card` (`mover::queue::ANOMALY_PREV` / `ANOMALY_OLD`); empty otherwise.
    pub(super) fn anomaly_numbers(&mut self, l: usize, card: usize, code: u32) -> String {
        use tt_isa::eth::mover;
        if code != mover::error::RECORD_SEQ && code != mover::error::ACK_SEQ {
            return String::new();
        }
        let end = self.lanes[l].end_on(card);
        let c = &mut self.cards[card];
        let d = c.session.device();
        match Mover::state(d, &c.window, end) {
            Ok(st) => format!(", expected {:#x}, got {:#x}", st.anomaly[0], st.anomaly[1]),
            Err(e) => format!(" (its numbers not read: {e})"),
        }
    }

    /// Link `l`'s end on card `card` as a receiver of TT-link packets: why
    /// what was sent to it did not arrive, in its RX queue's words.
    pub(super) fn arrival(&mut self, l: usize, card: usize) -> String {
        let end = self.lanes[l].end_on(card);
        let c = &mut self.cards[card];
        let d = c.session.device();
        if d.transport().is_simulated() {
            return "nothing arrived (the simulator does not model TT-link sequence numbers)"
                .into();
        }
        match d.eth_data_queue_seq(&c.window, end) {
            Ok(q) if q.dropped != 0 => format!(
                "packets dropped as duplicates (receiver expects {}, dropped {})",
                q.expects, q.dropped
            ),
            Ok(q) => format!(
                "nothing arrived (receiver expects {}, dropped 0)",
                q.expects
            ),
            Err(e) => format!("nothing arrived (receive state not read: {e})"),
        }
    }

    /// Every card's side of the exchanges, for a failure's report: read on the failure path only.
    /// For each card and neighbour, that unit's last list queued and finished
    /// ([`Session::probe_unit_queue`]) and its [`BELL`] and [`ARRIVED`] words (the doorbell the
    /// card's ops ring for its sender, and the credits the neighbour's sender has given it), the
    /// count its ops rang, and its sender's `ISSUED` and error words; and whether the last [`Mesh::on_every`] issued each card's half,
    /// and the host time from the first to the last. What tells a card that lags, a half never issued and a
    /// credit sent but lost apart.
    pub fn diagnose(&mut self) -> String {
        // Each piece printed as it is read, host facts first and each card read announced before it
        // is made, so a report cut short (a read the bus refuses) still names how far it got.
        let mut out = Vec::new();
        let mut say = |line: String| {
            eprintln!("mesh diagnosis: {line}");
            out.push(line);
        };
        let issued: Vec<_> = self.last_issue.iter().map_while(|i| *i).collect();
        let how = |ok: bool| if ok { "ok" } else { "FAILED" };
        let halves = issued.iter().enumerate().map(|(c, i)| match c {
            0 => format!("card 0's half {}", how(i.1)),
            c => format!("card {c}'s {}", how(i.1)),
        });
        let halves = halves.collect::<Vec<_>>().join(", ");
        say(match (issued.first(), issued.last()) {
            (Some(first), Some(last)) if issued.len() == self.len() => format!(
                "the last exchange issued {halves}, {:.3} ms apart",
                last.0.duration_since(first.0).as_secs_f64() * 1e3
            ),
            (Some(_), _) => format!(
                "the last exchange issued {halves} and NOT card {}'s",
                issued.len()
            ),
            _ => "no exchange issued since the mesh opened".to_string(),
        });
        for (s, c) in self.cards.iter().enumerate() {
            for (u, &peer) in c.peers.iter().enumerate() {
                let queued = c.session.probe_queued(u);
                let names: Vec<String> = queued
                    .iter()
                    .take(20)
                    .map(|(n, w)| format!("{n} {w}"))
                    .collect();
                let lane = self.lane(s, peer).expect("neighbours have a lane each way");
                say(format!(
                    "card {s} (host's record): its ops rang {:#x} for card {peer}; unit {u}'s \
                     queued lists [{}]{}",
                    self.lanes[lane].rung,
                    names.join(", "),
                    if queued.len() > 20 { " ..." } else { "" }
                ));
            }
            let units = c.session.probe_unfinished();
            say(format!(
                "card {s} (host's record): {} units with lists not seen finished: {}",
                units.len(),
                units.join("; ")
            ));
        }
        for s in 0..self.len() {
            let sends = self.lanes.iter().filter(|l| l.from == s);
            let senders: Vec<_> = sends.map(|l| (l.to, l.end_on(s))).collect();
            let Card {
                session,
                window,
                words,
                ..
            } = &mut self.cards[s];
            if s > 0 {
                say(format!(
                    "reading card {s}'s ARC telemetry (is card {s} on the bus?)"
                ));
                let alive = session
                    .device()
                    .chip_telemetry(window)
                    .map_or_else(|e| format!("refused: {e}"), |_| "read".to_string());
                say(format!("card {s}'s ARC telemetry: {alive}"));
            }
            for (u, words) in words.iter().enumerate() {
                say(format!("reading card {s}'s unit {u} queue"));
                let queue = session.probe_unit_queue(u);
                say(format!(
                    "card {s}'s unit {u} lists queued/finished {}",
                    queue.map_or("(mover not running)".to_string(), |(q, f)| format!(
                        "{q:#x}/{f:#x}"
                    ))
                ));
                say(format!(
                    "reading card {s}'s unit {u} credit words BELL and ARRIVED"
                ));
                let d = session.device();
                let bell = word(d, window, *words, tt_isa::dm::credit_word(BELL) as u64);
                let arrived = word(d, window, *words, tt_isa::dm::credit_word(ARRIVED) as u64);
                say(format!(
                    "card {s}'s unit {u} BELL {bell}, ARRIVED {arrived}"
                ));
            }
            // The senders' own queue words in E1's L1, read as `settle_sender` reads them: reads
            // only, nothing of E0 or the firmware's own L1 is touched.
            for (to, end) in senders {
                say(format!(
                    "reading card {s}'s sender (E1) to card {to}, ISSUED and error words"
                ));
                let d = session.device();
                let issued = word(d, window, end.coord(), tt_isa::eth::mover::queue::ISSUED);
                let error = word(d, window, end.coord(), tt_isa::eth::mover::ERROR);
                say(format!(
                    "card {s}'s sender to card {to} ISSUED {issued}, error {error}"
                ));
            }
        }
        // Every Ethernet end: its mover's words and its TT-link receive state, reads only.
        for (l, lane) in self.lanes.iter().enumerate() {
            for card in lane.ends() {
                let tile = lane.end_on(card);
                let role = lane.role(card);
                let (x, y) = (tile.coord().x(), tile.coord().y());
                let Card {
                    session, window, ..
                } = &mut self.cards[card];
                let d = session.device();
                say(format!(
                    "reading link {l}'s {role} on card {card} (E1 at ({x}, {y}))"
                ));
                let state = Mover::state(d, window, tile)
                    .map_or_else(|e| format!("refused: {e}"), |st| format!("{st:?}"));
                let seq = d
                    .eth_data_queue_seq(window, tile)
                    .map_or_else(|e| format!("not read ({e})"), |q| q.to_string());
                say(format!(
                    "link {l}'s {role} on card {card}: TT-link {seq}; mover {state}"
                ));
            }
        }
        out.join("; ")
    }
}

impl<T: Transport> Mesh<T> {
    /// Card `c`'s failed sync, as a [`MeshError::Anomaly`] if an E1 of the mesh stopped on a
    /// record or acknowledgement out of sequence -- the abort word of a unit that faces a
    /// neighbour holds `mover::ANOMALY_ABORT` (only an E1 writes it), or an end's `ERROR` is
    /// `RECORD_SEQ` or `ACK_SEQ` (an abort a later packet cleared, or another card's E1, which
    /// cannot write this card's word) -- and the mesh then stopped; else as it came. Read on a
    /// failure's path only.
    pub(super) fn named(&mut self, c: usize, error: TensorError) -> MeshError {
        use tt_isa::eth::mover;
        let card = &mut self.cards[c];
        let mut aborted = Vec::new();
        for (p, &unit) in card.words.iter().enumerate() {
            let d = card.session.device();
            let word = d.read32(&card.window, unit, tt_isa::dataflow::ABORT);
            if word.ok() == Some(mover::ANOMALY_ABORT) {
                aborted.push(format!("its unit {p}'s waits cancelled (ANOMALY_ABORT)"));
            }
        }
        let mut stopped = Vec::new();
        for (l, lane) in self.lanes.iter().enumerate() {
            for card in [lane.from, lane.to] {
                let k = &mut self.cards[card];
                let end = lane.end_on(card);
                let Ok(st) = Mover::state(k.session.device(), &k.window, end) else {
                    continue;
                };
                if st.error == mover::error::RECORD_SEQ || st.error == mover::error::ACK_SEQ {
                    stopped.push(format!(
                        "link {l}'s {} on card {card} stopped with code {} ({}), expected \
                         {:#x}, got {:#x}",
                        lane.role(card),
                        st.error,
                        mover::error::name(st.error),
                        st.anomaly[0],
                        st.anomaly[1]
                    ));
                }
            }
        }
        if aborted.is_empty() && stopped.is_empty() {
            return on(c)(error);
        }
        let abort = match aborted.is_empty() {
            false => aborted.join(", "),
            true => "none of its units aborted".into(),
        };
        let why = format!("{}; {abort}; its sync: {error}", stopped.join("; "));
        self.stopped = Some(format!("card {c}'s E1 anomaly: {why}"));
        MeshError::Anomaly { card: c, why }
    }
}
