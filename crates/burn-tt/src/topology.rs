//! Which cards a Burn device computes on, chosen in one place.
//!
//! Training code attaches one [`TtDevice`] and never learns how many chips are
//! behind it: both engines implement [`crate::Engine`]. So switching between one
//! card and several -- to benchmark a single card, say -- is this one call, or
//! the `TT_TOPOLOGY` environment variable through [`Topology::from_env`].
//!
//! What each gives today:
//! * [`Topology::Single`]: one card, tensors resident in its GDDR (Phase 9),
//!   every supported op on the device, on one Tensix tile or many
//!   ([`TileChoice`]; `TT_TILES` through [`tiles_from_env`]).
//! * [`Topology::Cards`]: matmuls split along `N` across the cabled cards over
//!   Ethernet, bit-identical to one card, with tensor slots retained in GDDR.
//!   Other primitives and batched matmuls compute on chip 0.

use crate::error::TtError;
use crate::TileChoice;

/// The cards behind one [`TtDevice`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Topology {
    /// `/dev/tenstorrent/{card}`, computing on `tile`.
    Single { card: u16, tile: TileChoice },
    /// Every card in `cards`, the first being the host's way in and out,
    /// computing on `compute` and relaying through `relay` on each.
    Cards {
        cards: Vec<u16>,
        compute: (u8, u8),
        relay: (u8, u8),
    },
    /// Two cabled cards computing as one, every tile of each, joined by both links
    /// (`crate::tp::TpEngine`, `docs/guide/multi-card.md`): weights the model deals
    /// over the cards (`crate::tp::place_split`) are split, column-parallel products along `N`,
    /// row-parallel ones (`o`, `down`: the Megatron layout) along `K` with one cross-card sum,
    /// everything else replicated: bit for bit one card under `TT_ROW_PARALLEL=halves` (its
    /// oracle), not one card's default `K` order.
    TensorParallel { cards: [u16; 2] },
}

impl Topology {
    /// The tiles a mesh ([`Topology::Cards`]) computes and relays on: inside the
    /// surviving Tensix columns of both p150a cards here (`tt-tests/src/backend.rs`).
    pub const COMPUTE: (u8, u8) = (3, 4);
    pub const RELAY: (u8, u8) = (4, 4);

    /// One card, computing on every surviving Tensix tile: the default. Fewer is
    /// [`Topology::on_tiles`]'s (`TT_TILES`); a gate that needs one known tile names it.
    pub fn single(card: u16) -> Self {
        Topology::Single {
            card,
            tile: TileChoice::All,
        }
    }

    /// Several cards, sharded.
    pub fn cards(cards: &[u16]) -> Self {
        match cards {
            [card] => Self::single(*card),
            _ => Topology::Cards {
                cards: cards.to_vec(),
                compute: Self::COMPUTE,
                relay: Self::RELAY,
            },
        }
    }

    /// From `TT_TOPOLOGY`: a comma-separated card list, `"0"` or `"0,1"`; one
    /// card is [`Topology::Single`]. `None` when unset.
    pub fn from_env() -> Option<Result<Self, TtError>> {
        let v = std::env::var("TT_TOPOLOGY").ok()?;
        Some(Self::parse(&v))
    }

    /// See [`Topology::from_env`]; `"tp:0,1"` is [`Topology::TensorParallel`].
    pub fn parse(s: &str) -> Result<Self, TtError> {
        if let Some(rest) = s.trim().strip_prefix("tp:") {
            let cards: Result<Vec<u16>, _> = rest.split(',').map(|c| c.trim().parse()).collect();
            return match cards.as_deref() {
                Ok([a, b]) if a != b => Ok(Topology::TensorParallel { cards: [*a, *b] }),
                _ => Err(TtError::Device(format!(
                    "TT_TOPOLOGY={s:?}: tensor parallelism takes two cards, e.g. \"tp:0,1\""
                ))),
            };
        }
        let cards: Result<Vec<u16>, _> = s.split(',').map(|c| c.trim().parse()).collect();
        match cards {
            Ok(c) if !c.is_empty() => Ok(Self::cards(&c)),
            _ => Err(TtError::Device(format!(
                "TT_TOPOLOGY={s:?}: expected card numbers, e.g. \"0\" or \"0,1\""
            ))),
        }
    }

    /// This topology computing on `tile` on each card it has; only
    /// [`Topology::Single`] can spread over several tiles yet.
    pub fn on_tiles(self, tile: TileChoice) -> Result<Self, TtError> {
        match self {
            Topology::Single { card, .. } => Ok(Topology::Single { card, tile }),
            Topology::Cards { .. }
                if tile == TileChoice::Exactly(Self::COMPUTE.0, Self::COMPUTE.1) =>
            {
                Ok(self)
            }
            Topology::Cards { .. } => Err(TtError::Device(format!(
                "{tile:?}: several cards compute on one tile each, for now"
            ))),
            Topology::TensorParallel { .. } if tile == TileChoice::All => Ok(self),
            Topology::TensorParallel { .. } => Err(TtError::Device(format!(
                "{tile:?}: a tensor-parallel device computes on every tile of each card"
            ))),
        }
    }

    /// How many cards.
    pub fn len(&self) -> usize {
        match self {
            Topology::Single { .. } => 1,
            Topology::Cards { cards, .. } => cards.len(),
            Topology::TensorParallel { .. } => 2,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The cards one model computes on and how it is dealt over them: `replicas` whole copies, each of
/// `pp` stages of its layers in turn, each stage's layers in `tp` shards. Every card holds one
/// shard of one stage of one replica.
///
/// `cards` are in the order they are neighbours (`tt_kernels::mesh::RingTopology`), a replica
/// after another, a stage after another. **Every other stage numbers its shards backwards**, so
/// that a shard hands its results straight to the same shard of the next stage: two shards by two
/// stages on a ring 0-1-2-3 are cards 0 and 1, then cards 3 and 2.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayoutSpec {
    pub cards: Vec<u16>,
    pub tp: usize,
    pub pp: usize,
    pub replicas: usize,
}

impl LayoutSpec {
    /// The whole model on `card`.
    pub fn single(card: u16) -> Self {
        LayoutSpec {
            cards: vec![card],
            tp: 1,
            pp: 1,
            replicas: 1,
        }
    }

    /// `"0"`: one card. `"tp:0,1"`: a shard a card. `"pipeline:0,1"` or `"pp:0,1"`: a stage a card.
    /// `"cards=0,1,2,3;tp=2;pp=2"`: both, what is left out being 1 (`tp`, `pp`, `replicas`).
    /// Checked ([`LayoutSpec::check`]).
    pub fn parse(s: &str) -> Result<Self, TtError> {
        let refuse = |why: String| TtError::Device(format!("the layout {s:?}: {why}"));
        let list = |of: &str| {
            let cards: Result<Vec<u16>, _> = of.split(',').map(|c| c.trim().parse()).collect();
            cards.map_err(|_| refuse(format!("{of:?} is not card numbers with commas between")))
        };
        let text = s.trim();
        let of = |cards: Vec<u16>, tp, pp| LayoutSpec {
            cards,
            tp,
            pp,
            replicas: 1,
        };
        let layout = if let Some(cards) = text.strip_prefix("tp:") {
            let cards = list(cards)?;
            let n = cards.len();
            of(cards, n, 1)
        } else if let Some(cards) = (text.strip_prefix("pipeline:")).or(text.strip_prefix("pp:")) {
            let cards = list(cards)?;
            let n = cards.len();
            of(cards, 1, n)
        } else if text.contains('=') {
            let mut layout = of(Vec::new(), 1, 1);
            for field in text.split(';').map(str::trim).filter(|f| !f.is_empty()) {
                let (name, value) = field
                    .split_once('=')
                    .ok_or_else(|| refuse(format!("{field:?} is not name=value")))?;
                let count = || {
                    let n = value.trim().parse::<usize>();
                    n.map_err(|_| refuse(format!("{name}={value:?} is not a count")))
                };
                match name.trim() {
                    "cards" => layout.cards = list(value)?,
                    "tp" => layout.tp = count()?,
                    "pp" => layout.pp = count()?,
                    "replicas" => layout.replicas = count()?,
                    n => return Err(refuse(format!("no {n:?}: cards, tp, pp, replicas"))),
                }
            }
            layout
        } else {
            match list(text)?[..] {
                [card] => Self::single(card),
                _ => {
                    return Err(refuse(
                        "several cards as shards (\"tp:0,1\") or as stages (\"pp:0,1\")?".into(),
                    ))
                }
            }
        };
        layout.check().map_err(|e| match e {
            TtError::Device(why) => refuse(why),
            e => e,
        })?;
        Ok(layout)
    }

    /// Refuse, before any card opens, counts that are not the cards', a card named twice, and
    /// shards by stages that some shard could not hand straight on to a neighbour.
    pub fn check(&self) -> Result<(), TtError> {
        let refuse = |why: String| Err(TtError::Device(why));
        let (tp, pp, replicas) = (self.tp, self.pp, self.replicas);
        let n = tp.checked_mul(pp).and_then(|n| n.checked_mul(replicas));
        if n != Some(self.cards.len()) || self.cards.is_empty() {
            return refuse(format!(
                "{} cards for {replicas} replicas of {pp} stages of {tp} shards",
                self.cards.len()
            ));
        }
        if let Some(i) = (1..self.cards.len()).find(|&i| self.cards[..i].contains(&self.cards[i])) {
            return refuse(format!("card {} is named twice", self.cards[i]));
        }
        let ring = tp * pp;
        for stage in 1..pp {
            for shard in 0..tp {
                let (from, to) = (self.rank_of(stage - 1, shard), self.rank_of(stage, shard));
                let apart = from.abs_diff(to);
                if apart != 1 && apart != ring - 1 {
                    return refuse(format!(
                        "{pp} stages of {tp} shards on a ring of {ring}: shard {shard} of stage \
                         {stage} is no neighbour of its stage before"
                    ));
                }
            }
        }
        Ok(())
    }

    /// Replica `r` as a layout of its own.
    pub fn replica(&self, r: usize) -> Self {
        let n = self.tp * self.pp;
        LayoutSpec {
            cards: self.cards[r * n..(r + 1) * n].to_vec(),
            replicas: 1,
            ..*self
        }
    }

    /// The place among a replica's cards of shard `shard` of stage `stage`.
    pub fn rank_of(&self, stage: usize, shard: usize) -> usize {
        assert!(stage < self.pp && shard < self.tp, "no such shard");
        let at = match stage % 2 {
            0 => shard,
            _ => self.tp - 1 - shard,
        };
        stage * self.tp + at
    }

    /// The first replica's cards of stage `stage`, by shard: each a neighbour of the one before.
    pub fn stage_cards(&self, stage: usize) -> Vec<u16> {
        let shards = 0..self.tp;
        shards.map(|s| self.cards[self.rank_of(stage, s)]).collect()
    }
}

/// As [`LayoutSpec::parse`] reads it.
impl std::fmt::Display for LayoutSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let cards: Vec<String> = self.cards.iter().map(u16::to_string).collect();
        let cards = cards.join(",");
        match (self.tp, self.pp, self.replicas) {
            (1, 1, 1) => write!(f, "{cards}"),
            (_, 1, 1) => write!(f, "tp:{cards}"),
            (1, _, 1) => write!(f, "pipeline:{cards}"),
            (tp, pp, 1) => write!(f, "cards={cards};tp={tp};pp={pp}"),
            (tp, pp, r) => write!(f, "cards={cards};tp={tp};pp={pp};replicas={r}"),
        }
    }
}

/// From `TT_TILES`: how many Tensix tiles one card computes on, a count or
/// `"all"` ([`parse_tiles`]). `None` when unset.
pub fn tiles_from_env() -> Option<Result<TileChoice, TtError>> {
    let v = std::env::var("TT_TILES").ok()?;
    Some(parse_tiles(&v))
}

/// See [`tiles_from_env`].
pub fn parse_tiles(s: &str) -> Result<TileChoice, TtError> {
    match s.trim() {
        "all" => Ok(TileChoice::All),
        n => match n.parse::<usize>() {
            Ok(n) if n > 0 => Ok(TileChoice::Count(n)),
            _ => Err(TtError::Device(format!(
                "TT_TILES={s:?}: expected a tile count, e.g. \"8\", or \"all\""
            ))),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_card_is_single_and_several_are_sharded() {
        assert_eq!(Topology::parse("1").unwrap(), Topology::single(1));
        assert!(
            matches!(Topology::parse("0, 1").unwrap(), Topology::Cards { ref cards, .. } if cards == &[0, 1])
        );
        assert!(Topology::parse("").is_err());
        assert_eq!(
            Topology::parse("tp:0,1").unwrap(),
            Topology::TensorParallel { cards: [0, 1] }
        );
        assert!(Topology::parse("tp:0").is_err());
        assert!(Topology::parse("tp:1,1").is_err());
        assert!(Topology::parse("zero").is_err());
    }

    #[test]
    fn a_layout_deals_shards_and_stages_over_its_cards() {
        let of = |s: &str| LayoutSpec::parse(s).unwrap();
        assert_eq!(of("1"), LayoutSpec::single(1));
        assert_eq!((of("tp:0,1").tp, of("tp:0,1").pp), (2, 1));
        assert_eq!(of("pp: 1, 0"), of("pipeline:1,0"));
        assert_eq!(of("pipeline:1,0").cards, [1, 0]);
        let four = of("cards=0,1,2,3; tp=2; pp=2");
        assert_eq!((four.tp, four.pp, four.replicas), (2, 2, 1));
        // Each shard's next stage is next to it on the ring 0-1-2-3.
        assert_eq!(
            (four.stage_cards(0), four.stage_cards(1)),
            (vec![0, 1], vec![3, 2])
        );
        let two = of("cards=0,1,2,3;pp=2;replicas=2");
        assert_eq!(two.replica(1), of("pp:2,3"));
        for s in ["1", "tp:0,1", "pipeline:0,1,2", "cards=0,1,2,3;tp=2;pp=2"] {
            assert_eq!(of(s).to_string(), s);
        }
        assert_eq!(of(&two.to_string()), two);
    }

    #[test]
    fn a_layout_its_cards_do_not_make_is_refused_by_name() {
        for (s, why) in [
            ("0,1", "as shards"),
            ("", "not card numbers"),
            ("tp:0,x", "not card numbers"),
            ("tp:1,1", "card 1 is named twice"),
            (
                "cards=0,1,2;tp=2",
                "3 cards for 1 replicas of 1 stages of 2 shards",
            ),
            ("cards=0,1;tp=0", "2 cards for"),
            ("tp=2", "0 cards for"),
            ("cards=0,1;shards=2", "no \"shards\""),
            ("cards=0,1;tp", "not name=value"),
            (
                "cards=0,1,2,3,4,5;tp=2;pp=3",
                "no neighbour of its stage before",
            ),
            (
                "cards=0,1,2,3,4,5;tp=3;pp=2",
                "no neighbour of its stage before",
            ),
        ] {
            let e = LayoutSpec::parse(s).unwrap_err().to_string();
            assert!(e.contains(why), "{s:?}: {e}");
        }
    }

    #[test]
    fn tiles_are_a_count_or_all() {
        assert_eq!(parse_tiles("8").unwrap(), TileChoice::Count(8));
        assert_eq!(parse_tiles(" all ").unwrap(), TileChoice::All);
        assert!(parse_tiles("0").is_err());
        assert!(parse_tiles("many").is_err());
        let one = Topology::single(0);
        assert_eq!(
            one.on_tiles(TileChoice::All).unwrap(),
            Topology::Single {
                card: 0,
                tile: TileChoice::All
            }
        );
        assert!(Topology::cards(&[0, 1])
            .on_tiles(TileChoice::Count(4))
            .is_err());
    }
}
