//! Which cards are neighbours, and how a gather goes round them.
//!
//! Two cards need two links between them, one each way; more cards need a closed ring, in the
//! order they are named, with two links between each and the next: an E1 in window mode only sends
//! or only receives (`tt_isa::eth::mover::queue::WINDOW`), so one link does not serve both ways.
//! Nothing here routes past a neighbour.

use tt_device::tlb::WindowKind;
use tt_device::Transport;

use super::{MeshError, Result};
use crate::link::{discover, Link, LinkError};
use crate::session::Session;

/// A link between two of a mesh's cards, by their places in its list: `a < b`, card `a` at the
/// link's `a` end.
pub type Cable = (usize, usize, Link);

/// Cards found cabled as a mesh needs them: a pair, or a ring in the order given.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RingTopology {
    cards: Vec<u16>,
    /// `[p]`: the links between card `p` and the next, at least two. A pair has one entry.
    pairs: Vec<Vec<Link>>,
}

impl RingTopology {
    /// `cards`, by number, in the order they are to be neighbours, joined by `cables`. Refused,
    /// naming every two neighbours short of links, where the cables do not join them so.
    pub fn new(cards: &[u16], cables: &[Cable]) -> Result<Self> {
        let n = cards.len();
        if n < 2 {
            return Err(MeshError::Topology(format!("a mesh of {n} cards")));
        }
        if let Some(i) = (0..n).find(|&i| cards[..i].contains(&cards[i])) {
            return Err(MeshError::Topology(format!(
                "card {} is named twice in {cards:?}",
                cards[i]
            )));
        }
        let of = |x: usize, y: usize| -> Vec<Link> {
            let ends = (x.min(y), x.max(y));
            let joins = cables.iter().filter(|c| (c.0, c.1) == ends);
            joins.map(|c| c.2).collect()
        };
        let pairs: Vec<_> = pairs(n).map(|(x, y)| of(x, y)).collect();
        let short = self::pairs(n).zip(&pairs).filter(|(_, l)| l.len() < 2);
        let short: Vec<String> = short
            .map(|((x, y), l)| {
                format!(
                    "cards {} and {} have {} of the 2 links two neighbours need, one each way",
                    cards[x],
                    cards[y],
                    l.len()
                )
            })
            .collect();
        if short.is_empty() {
            return Ok(RingTopology {
                cards: cards.to_vec(),
                pairs,
            });
        }
        let joined = |x, y| of(x, y).len() >= 2;
        let other = match order(n, &joined) {
            Some(o) if n > 2 => format!(
                "; in the order {:?} they are a ring",
                o.iter().map(|&i| cards[i]).collect::<Vec<_>>()
            ),
            _ => String::new(),
        };
        Err(MeshError::Topology(format!("{}{other}", short.join("; "))))
    }

    /// `cards`' topology read from the cards, `sessions` theirs in order: every two cards' links
    /// that are up at both ends ([`discover`]).
    pub fn discover<T: Transport>(cards: &[u16], sessions: &mut [Session<T>]) -> Result<Self> {
        if cards.len() != sessions.len() {
            return Err(MeshError::Refused(format!(
                "{} sessions for cards {cards:?}",
                sessions.len()
            )));
        }
        let mut ends = Vec::new();
        for s in sessions.iter_mut() {
            let d = s.device();
            let w = d
                .alloc_window(WindowKind::TwoMib)
                .map_err(LinkError::from)?;
            let grid = d.ethernet_grid(&w).map_err(LinkError::from)?;
            ends.push((w, grid));
        }
        let mut cables = Vec::new();
        for (x, y) in (0..cards.len()).flat_map(|x| (x + 1..cards.len()).map(move |y| (x, y))) {
            let (a, b) = super::two(sessions, x, y);
            let ((wa, ga), (wb, gb)) = (&ends[x], &ends[y]);
            let found = discover(a.device(), wa, ga, b.device(), wb, gb)?;
            cables.extend(found.into_iter().map(|l| (x, y, l)));
        }
        Self::new(cards, &cables)
    }

    /// The cards, by number, in the mesh's order.
    pub fn cards(&self) -> &[u16] {
        &self.cards
    }

    /// The links between card `p` of the mesh and the next, in the order the cards name them: the
    /// first carries `p`'s sends, the second the next card's. More than two are not used.
    pub fn links(&self, p: usize) -> &[Link] {
        &self.pairs[p]
    }

    /// Each lane's sending and receiving card and its link: `2 p` from card `p` to the next,
    /// `2 p + 1` back.
    pub(super) fn lanes(&self) -> Vec<(usize, usize, Link)> {
        let each = pairs(self.cards.len()).zip(&self.pairs);
        each.flat_map(|((x, y), l)| [(x, y, l[0]), (y, x, l[1])])
            .collect()
    }
}

/// The neighbours among `n` cards: each and the next, and the last and the first of more than two.
fn pairs(n: usize) -> impl Iterator<Item = (usize, usize)> {
    let count = if n > 2 { n } else { 1 };
    (0..count).map(move |p| (p, (p + 1) % n))
}

/// An order from card 0 in which each card is `joined` to the next and the last to the first.
fn order(n: usize, joined: &impl Fn(usize, usize) -> bool) -> Option<Vec<usize>> {
    fn grow(at: &mut Vec<usize>, n: usize, joined: &impl Fn(usize, usize) -> bool) -> bool {
        let last = at[at.len() - 1];
        if at.len() == n {
            return joined(last, at[0]);
        }
        (0..n).any(|c| {
            if at.contains(&c) || !joined(last, c) {
                return false;
            }
            at.push(c);
            let found = grow(at, n, joined);
            if !found {
                at.pop();
            }
            found
        })
    }
    let mut at = vec![0];
    grow(&mut at, n, joined).then_some(at)
}

/// One part's hop from one place of a group to a neighbouring one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Hop {
    pub from: usize,
    pub to: usize,
    /// Whose part.
    pub part: usize,
}

/// The exchanges of an all-gather over `k` cards in a line, `closed` where the last is the first's
/// neighbour too: in exchange `j` (from 1) a card sends up the part of the card `j - 1` below it,
/// and down that of the card `j - 1` above.
pub(super) fn gather_steps(k: usize, closed: bool) -> Vec<Vec<Hop>> {
    let steps = if closed { k / 2 } else { k.saturating_sub(1) };
    let step = |j: usize| {
        let mut hops = Vec::new();
        for i in 0..k {
            if closed {
                hops.push(Hop {
                    from: i,
                    to: (i + 1) % k,
                    part: (i + k - (j - 1)) % k,
                });
                // Half way round an even ring, both ways bring the same part.
                if 2 * j < k {
                    hops.push(Hop {
                        from: i,
                        to: (i + k - 1) % k,
                        part: (i + j - 1) % k,
                    });
                }
                continue;
            }
            if i + 1 < k && i + 1 >= j {
                hops.push(Hop {
                    from: i,
                    to: i + 1,
                    part: i + 1 - j,
                });
            }
            if i > 0 && i + j - 1 < k {
                hops.push(Hop {
                    from: i,
                    to: i - 1,
                    part: i + j - 1,
                });
            }
        }
        hops
    };
    (1..=steps).map(step).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tt_isa::eth::Ethernet;

    fn link(a: u8, b: u8) -> Link {
        let t = |x| Ethernet::FULL.tile(x).unwrap();
        Link { a: t(a), b: t(b) }
    }

    /// `bh_x4`'s ring, two links a pair.
    fn ring() -> Vec<Cable> {
        vec![
            (0, 1, link(12, 2)),
            (0, 1, link(5, 15)),
            (1, 2, link(3, 3)),
            (1, 2, link(14, 2)),
            (2, 3, link(12, 2)),
            (2, 3, link(5, 15)),
            (0, 3, link(3, 3)),
            (0, 3, link(2, 14)),
        ]
    }

    #[test]
    fn a_ring_has_a_lane_each_way_between_neighbours() {
        let t = RingTopology::new(&[0, 1, 2, 3], &ring()).unwrap();
        let lanes = t.lanes();
        let ways: Vec<_> = lanes.iter().map(|l| (l.0, l.1)).collect();
        let want = [
            (0, 1),
            (1, 0),
            (1, 2),
            (2, 1),
            (2, 3),
            (3, 2),
            (3, 0),
            (0, 3),
        ];
        assert_eq!(ways, want);
        // No link carries two lanes, and the lower-numbered card is at the `a` end.
        assert_eq!((lanes[0].2, lanes[1].2), (link(12, 2), link(5, 15)));
        assert_eq!((lanes[6].2, lanes[7].2), (link(3, 3), link(2, 14)));
    }

    #[test]
    fn a_pair_is_one_neighbourhood_not_a_ring_of_two() {
        let cables = [(0, 1, link(2, 12)), (0, 1, link(15, 5))];
        let t = RingTopology::new(&[4, 7], &cables).unwrap();
        let want = [(0, 1, link(2, 12)), (1, 0, link(15, 5))];
        assert_eq!(t.lanes(), want);
        let one = RingTopology::new(&[4, 7], &cables[..1]).unwrap_err();
        assert!(one
            .to_string()
            .contains("cards 4 and 7 have 1 of the 2 links"));
    }

    #[test]
    fn a_broken_ring_is_refused_by_every_hop_it_lacks() {
        // One link of a hop gone, then both, then two hops.
        let without = |gone: &[usize]| -> Vec<Cable> {
            let all = ring().into_iter().enumerate();
            all.filter(|(i, _)| !gone.contains(i))
                .map(|(_, c)| c)
                .collect()
        };
        let why = |gone: &[usize]| {
            let e = RingTopology::new(&[10, 11, 12, 13], &without(gone)).unwrap_err();
            assert!(matches!(e, MeshError::Topology(_)));
            e.to_string()
        };
        assert!(why(&[2]).contains("cards 11 and 12 have 1 of the 2 links"));
        assert!(why(&[6, 7]).contains("cards 13 and 10 have 0 of the 2 links"));
        let both = why(&[0, 1, 4]);
        assert!(both.contains("cards 10 and 11 have 0") && both.contains("cards 12 and 13 have 1"));
        assert!(!both.contains("11 and 12"), "{both}");
        assert!(RingTopology::new(&[0], &[]).is_err());
        assert!(RingTopology::new(&[0, 0], &ring()).is_err());
    }

    #[test]
    fn cards_named_out_of_order_are_told_the_order() {
        // Cards 0, 2, 1, 3 by place: places 1 and 2 are the ring's cards 2 and 1.
        let place = [0, 2, 1, 3];
        let cables: Vec<Cable> = (ring().into_iter())
            .map(|(a, b, l)| {
                let (a, b) = (place[a], place[b]);
                match a < b {
                    true => (a, b, l),
                    false => (b, a, Link { a: l.b, b: l.a }),
                }
            })
            .collect();
        let e = RingTopology::new(&[0, 2, 1, 3], &cables).unwrap_err();
        assert!(e.to_string().contains("in the order [0, 1, 2, 3]"), "{e}");
    }

    #[test]
    fn a_gather_brings_every_part_once_and_sends_only_what_is_there() {
        for k in 1..=9 {
            for closed in [false, true] {
                if closed && k < 3 {
                    continue;
                }
                let steps = gather_steps(k, closed);
                assert_eq!(steps.len(), if closed { k / 2 } else { k - 1 });
                let mut has: Vec<Vec<usize>> = (0..k).map(|i| vec![i]).collect();
                for hops in &steps {
                    let before = has.clone();
                    let mut lanes = std::collections::HashSet::new();
                    for h in hops {
                        assert!(lanes.insert((h.from, h.to)), "one move a lane");
                        let apart = h.from.abs_diff(h.to);
                        assert!(apart == 1 || (closed && apart == k - 1), "neighbours");
                        assert!(before[h.from].contains(&h.part), "{k} {closed} {h:?}");
                        assert!(!has[h.to].contains(&h.part), "brought twice: {h:?}");
                        has[h.to].push(h.part);
                    }
                }
                assert!(has.iter().all(|h| h.len() == k), "{k} {closed}: {has:?}");
            }
        }
    }
}
