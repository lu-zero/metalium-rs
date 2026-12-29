//! A lane: one direction between two neighbours, over a link of its own.

use tt_isa::noc::{Noc0, NocCoord};

use super::BELL;
use crate::link::{Dir, Doorbell, Mover, StreamStats};
use crate::tensor::DramTensor;

#[cfg(doc)]
use super::{Mesh, ARRIVED};

/// One direction between two neighbours, over a link of its own.
pub(super) struct Lane {
    pub(super) from: usize,
    pub(super) to: usize,
    pub(super) mover: Mover,
    /// `from`'s unit whose [`BELL`] rings it.
    pub(super) bell: NocCoord<Noc0>,
    /// `to`'s unit whose [`ARRIVED`] counts what it brings.
    pub(super) arrived: NocCoord<Noc0>,
    /// The doorbell count `from`'s ops ring it to, once every op enqueued so
    /// far has run: what its sender's `ISSUED` reaches when it is idle.
    pub(super) rung: u32,
    /// Which mesh trace's transfers its sender's list holds, loaded when the
    /// sender was idle, so that its entries line up with every replay's
    /// transfers (`queue::BASE`): `None` after any other load.
    pub(super) loaded: Option<u64>,
    /// What its sender's stream saw in the last replay that streamed its
    /// list ([`Mesh::stream_stats`]).
    pub(super) streamed: Option<StreamStats>,
    /// The tensors its sender's transfers read and write, held until it is known idle
    /// ([`Mesh::settle_sender`]): a card's own queue says nothing of what the other end of its link
    /// still reads or writes, so a caller may drop them at any time. Empty for a capture's
    /// transfers, whose tensors its trace holds.
    pub(super) in_flight: Vec<DramTensor>,
}

impl Lane {
    /// The two cards, the one at the link's `a` end first: the lower-numbered.
    pub(super) fn ends(&self) -> [usize; 2] {
        [self.from.min(self.to), self.from.max(self.to)]
    }

    pub(super) fn dir(&self) -> Dir {
        dir(self.from, self.to)
    }

    /// Its first transfer's number less one ([`Mover::start_seq`]).
    pub(super) fn start_seq(&self) -> u32 {
        self.mover.start_seq(self.dir())
    }

    pub(super) fn doorbell(&self) -> Doorbell {
        Doorbell::Tensix(self.bell, tt_isa::dm::credit_word(BELL))
    }

    /// Its link's end on `card`, one of its two.
    pub(super) fn end_on(&self, card: usize) -> tt_isa::eth::EthTile {
        let link = self.mover.link();
        match self.ends().iter().position(|&c| c == card) {
            Some(0) => link.a,
            Some(_) => link.b,
            None => unreachable!("card {card} is not on this link"),
        }
    }

    /// What its end on `card` does.
    pub(super) fn role(&self, card: usize) -> &'static str {
        if card == self.from {
            "sender"
        } else {
            "receiver"
        }
    }
}

/// The direction a lane sends in on its link.
pub(super) fn dir(from: usize, to: usize) -> Dir {
    if from < to {
        Dir::AToB
    } else {
        Dir::BToA
    }
}
