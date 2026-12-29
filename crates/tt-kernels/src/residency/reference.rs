//! The slow planners the planner is held to, plan for plan.

use std::collections::{BTreeMap, BTreeSet};

use super::delivery::held_rows;
use super::fit::{near, NEAR_OPS};
use super::planner::{neediest, root, LeaveOut};
use super::repeats::{period, Period};
use super::{Graph, Op, Place, Plan, Reason, Rows, Tensor, Use, ALIGN};

/// Bytes a class's address holds: its largest member.
#[cfg(test)]
fn class_bytes(g: &Graph, members: &[usize]) -> u64 {
    members
        .iter()
        .map(|&t| g.tensors[t].bytes_a_unit())
        .max()
        .unwrap_or(0)
}

/// The planner in its first, slow form (one class left out a fit, each
/// fit quadratic in the classes): the reference the new one is held to, plan for plan.
#[cfg(test)]
impl Plan {
    pub(crate) fn make_rows_reference(
        g: &Graph,
        budget: u64,
        rows: Rows,
        capable: impl Fn(&Op, &Use) -> bool,
    ) -> Plan {
        let period = period(&g.ops.iter().map(|o| &o.signature).collect::<Vec<_>>());
        let make =
            |period, leave| Self::make_inner_reference(g, budget, rows, &capable, period, leave);
        let pinned = make(period, LeaveOut::Longest);
        let room = |p: &Plan| p.place.contains(&Place::Gddr(Reason::Room));
        // Pinning costs tensors where a repeat's two live at once, one stays in GDDR, or a class
        // takes its room in every repeat while the tensors themselves would share it (a layer's
        // products' outputs beside its residual stream, Phase 3).
        let costs = period.is_some()
            && pinned.place.iter().any(|p| {
                matches!(
                    p,
                    Place::Gddr(Reason::OutlivesPeriod | Reason::RepeatInGddr | Reason::Room)
                )
            });
        // The candidates, the first kept on a tie: pinned, then not, each leaving out first what
        // holds the most region longest, then what spares the least a byte (Phase 4: a mask or a
        // table every layer reads lives the whole step and spares the most).
        let mut candidates = vec![(pinned, true)];
        if costs {
            candidates.push((make(None, LeaveOut::Longest), false));
        }
        if room(&candidates[0].0) {
            candidates.push((make(period, LeaveOut::LeastSpared), true));
        }
        if period.is_some() && candidates.iter().any(|(p, pinned)| !pinned && room(p)) {
            candidates.push((make(None, LeaveOut::LeastSpared), false));
        }
        let spared = |p: &Plan| p.gddr_avoided(g).iter().sum::<u64>();
        let mut best = 0;
        for (i, (p, _)) in candidates.iter().enumerate() {
            if spared(p) > spared(&candidates[best].0) {
                best = i;
            }
        }
        let (plan, is_pinned) = candidates.swap_remove(best);
        if is_pinned {
            plan
        } else {
            Plan { period, ..plan }.unpinned()
        }
    }

    fn make_inner_reference(
        g: &Graph,
        budget: u64,
        rows: Rows,
        capable: &impl Fn(&Op, &Use) -> bool,
        period: Option<Period>,
        leave: LeaveOut,
    ) -> Plan {
        let (neediest, _) = neediest(g);
        // Each tensor on its own first.
        let mut reason: Vec<Option<Reason>> = g
            .tensors
            .iter()
            .map(|t| {
                if t.agent {
                    Some(Reason::Agent)
                } else if !t.internal {
                    Some(Reason::Output)
                } else if !t.uses.iter().any(Use::reads) {
                    Some(Reason::NeverRead)
                } else if !t.uses[0].writes() {
                    Some(Reason::ReadFirst)
                } else if t.uses.iter().any(|u| u.reads() && u.writes()) {
                    Some(Reason::ReadAndWritten)
                } else if t.uses.iter().any(|u| !capable(&g.ops[u.op], u))
                    || t.replicated()
                        && match rows {
                            Rows::Gddr => true,
                            Rows::Multicast => false,
                            Rows::Held(_) => !t.read_alike(),
                        }
                {
                    Some(Reason::NoPath)
                } else {
                    None
                }
            })
            .collect();
        let dropped: BTreeSet<usize> = (0..g.tensors.len())
            .filter(|&t| {
                reason[t] == Some(Reason::NeverRead) && g.tensors[t].uses.iter().all(|u| u.plain)
            })
            .collect();
        // Tensors at one place of two layers share an address: the `j`th tensor op `k` touches,
        // and the `j`th the op a period later does.
        let n = g.tensors.len();
        let mut parent: Vec<usize> = (0..n).collect();
        if let Some(per) = period {
            for k in per.span() {
                let next = k + per.p;
                if !per.span().contains(&next) {
                    continue;
                }
                for (&a, &b) in g.ops[k].tensors.iter().zip(&g.ops[next].tensors) {
                    let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
                    if ra != rb {
                        parent[ra.max(rb)] = ra.min(rb);
                    }
                }
            }
        }
        let mut classes: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for t in 0..n {
            let r = root(&mut parent, t);
            classes.entry(r).or_default().push(t);
        }
        let mut classes: Vec<Vec<usize>> = classes.into_values().collect();
        for members in &classes {
            if members.len() > 1 && members.iter().any(|&t| reason[t].is_some()) {
                for &t in members {
                    reason[t].get_or_insert(Reason::RepeatInGddr);
                }
            }
        }
        // A class's members must live one after another.
        for members in &classes {
            let mut spans: Vec<(usize, usize)> = members
                .iter()
                .filter(|&&t| reason[t].is_none())
                .filter_map(|&t| g.tensors[t].lifetime())
                .collect();
            spans.sort_unstable();
            if spans.windows(2).any(|w| w[1].0 <= w[0].1) {
                for &t in members {
                    reason[t].get_or_insert(Reason::OutlivesPeriod);
                }
            }
        }
        classes.retain(|m| reason[m[0]].is_none());
        // Place, and drop the costliest class until the rest fit.
        loop {
            let (mut offsets, mut region) = assign_reference(g, &classes);
            if region <= budget || classes.is_empty() {
                region = repair_reference(g, &classes, NEAR_OPS, &mut offsets, budget);
                let mut place: Vec<Place> = reason
                    .iter()
                    .map(|r| Place::Gddr(r.unwrap_or(Reason::Room)))
                    .collect();
                for (c, members) in classes.iter().enumerate() {
                    let bytes = class_bytes(g, members);
                    for &t in members {
                        place[t] = Place::Resident {
                            class: c,
                            offset: offsets[c],
                            bytes,
                        };
                    }
                }
                let held = match rows {
                    Rows::Held(h) => held_rows(g, &place, h),
                    _ => BTreeMap::new(),
                };
                return Plan {
                    place,
                    region,
                    budget,
                    neediest,
                    period,
                    pinned: true,
                    held,
                    dropped,
                };
            }
            let worst = match leave {
                LeaveOut::Longest => {
                    let cost = |m: &Vec<usize>| -> u64 {
                        let life: usize = m
                            .iter()
                            .filter_map(|&t| g.tensors[t].lifetime())
                            .map(|(a, b)| b - a + 1)
                            .sum();
                        class_bytes(g, m) * life as u64
                    };
                    let (worst, _) = classes
                        .iter()
                        .enumerate()
                        .max_by_key(|&(i, m)| (cost(m), i))
                        .expect("not empty");
                    worst
                }
                LeaveOut::LeastSpared => {
                    // `spared / bytes`, compared across: `spared_a * bytes_b` against the other.
                    let of = |m: &Vec<usize>| -> (u128, u128) {
                        let spared: u64 = m
                            .iter()
                            .map(|&t| g.tensors[t].gddr_bytes().iter().sum::<u64>())
                            .sum();
                        (spared as u128, class_bytes(g, m).max(1) as u128)
                    };
                    let (worst, _) = classes
                        .iter()
                        .enumerate()
                        .map(|(i, m)| (i, of(m)))
                        .min_by(|(i, (sa, ba)), (j, (sb, bb))| {
                            (sa * bb).cmp(&(sb * ba)).then(j.cmp(i))
                        })
                        .expect("not empty");
                    worst
                }
            };
            for &t in &classes[worst] {
                reason[t] = Some(Reason::Room);
            }
            classes.remove(worst);
        }
    }
}

/// The reference planner, certified fast enough for the largest recorded captures: its selection
/// and its first fit as they are, a class's bytes read once, and a fit skipped only where the bytes
/// live at one op already exceed the budget (a fit puts classes live at one op in disjoint ranges, so
/// its region is at least their sum; every fit it does make is checked against that bound). The new
/// planner is held to it where the reference itself takes hours (`docs/guide/l1-residency.md`).
#[cfg(test)]
impl Plan {
    pub(crate) fn make_rows_certified(
        g: &Graph,
        budget: u64,
        rows: Rows,
        capable: impl Fn(&Op, &Use) -> bool,
    ) -> Plan {
        let period = period(&g.ops.iter().map(|o| &o.signature).collect::<Vec<_>>());
        let make =
            |period, leave| Self::make_inner_certified(g, budget, rows, &capable, period, leave);
        let pinned = make(period, LeaveOut::Longest);
        let room = |p: &Plan| p.place.contains(&Place::Gddr(Reason::Room));
        // Pinning costs tensors where a repeat's two live at once, one stays in GDDR, or a class
        // takes its room in every repeat while the tensors themselves would share it (a layer's
        // products' outputs beside its residual stream, Phase 3).
        let costs = period.is_some()
            && pinned.place.iter().any(|p| {
                matches!(
                    p,
                    Place::Gddr(Reason::OutlivesPeriod | Reason::RepeatInGddr | Reason::Room)
                )
            });
        // The candidates, the first kept on a tie: pinned, then not, each leaving out first what
        // holds the most region longest, then what spares the least a byte (Phase 4: a mask or a
        // table every layer reads lives the whole step and spares the most).
        let mut candidates = vec![(pinned, true)];
        if costs {
            candidates.push((make(None, LeaveOut::Longest), false));
        }
        if room(&candidates[0].0) {
            candidates.push((make(period, LeaveOut::LeastSpared), true));
        }
        if period.is_some() && candidates.iter().any(|(p, pinned)| !pinned && room(p)) {
            candidates.push((make(None, LeaveOut::LeastSpared), false));
        }
        let spared = |p: &Plan| p.gddr_avoided(g).iter().sum::<u64>();
        let mut best = 0;
        for (i, (p, _)) in candidates.iter().enumerate() {
            if spared(p) > spared(&candidates[best].0) {
                best = i;
            }
        }
        let (plan, is_pinned) = candidates.swap_remove(best);
        if is_pinned {
            plan
        } else {
            Plan { period, ..plan }.unpinned()
        }
    }

    fn make_inner_certified(
        g: &Graph,
        budget: u64,
        rows: Rows,
        capable: &impl Fn(&Op, &Use) -> bool,
        period: Option<Period>,
        leave: LeaveOut,
    ) -> Plan {
        let (neediest, _) = neediest(g);
        // Each tensor on its own first.
        let mut reason: Vec<Option<Reason>> = g
            .tensors
            .iter()
            .map(|t| {
                if t.agent {
                    Some(Reason::Agent)
                } else if !t.internal {
                    Some(Reason::Output)
                } else if !t.uses.iter().any(Use::reads) {
                    Some(Reason::NeverRead)
                } else if !t.uses[0].writes() {
                    Some(Reason::ReadFirst)
                } else if t.uses.iter().any(|u| u.reads() && u.writes()) {
                    Some(Reason::ReadAndWritten)
                } else if t.uses.iter().any(|u| !capable(&g.ops[u.op], u))
                    || t.replicated()
                        && match rows {
                            Rows::Gddr => true,
                            Rows::Multicast => false,
                            Rows::Held(_) => !t.read_alike(),
                        }
                {
                    Some(Reason::NoPath)
                } else {
                    None
                }
            })
            .collect();
        let dropped: BTreeSet<usize> = (0..g.tensors.len())
            .filter(|&t| {
                reason[t] == Some(Reason::NeverRead) && g.tensors[t].uses.iter().all(|u| u.plain)
            })
            .collect();
        // Tensors at one place of two layers share an address: the `j`th tensor op `k` touches,
        // and the `j`th the op a period later does.
        let n = g.tensors.len();
        let mut parent: Vec<usize> = (0..n).collect();
        if let Some(per) = period {
            for k in per.span() {
                let next = k + per.p;
                if !per.span().contains(&next) {
                    continue;
                }
                for (&a, &b) in g.ops[k].tensors.iter().zip(&g.ops[next].tensors) {
                    let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
                    if ra != rb {
                        parent[ra.max(rb)] = ra.min(rb);
                    }
                }
            }
        }
        let mut classes: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for t in 0..n {
            let r = root(&mut parent, t);
            classes.entry(r).or_default().push(t);
        }
        let mut classes: Vec<Vec<usize>> = classes.into_values().collect();
        for members in &classes {
            if members.len() > 1 && members.iter().any(|&t| reason[t].is_some()) {
                for &t in members {
                    reason[t].get_or_insert(Reason::RepeatInGddr);
                }
            }
        }
        // A class's members must live one after another.
        for members in &classes {
            let mut spans: Vec<(usize, usize)> = members
                .iter()
                .filter(|&&t| reason[t].is_none())
                .filter_map(|&t| g.tensors[t].lifetime())
                .collect();
            spans.sort_unstable();
            if spans.windows(2).any(|w| w[1].0 <= w[0].1) {
                for &t in members {
                    reason[t].get_or_insert(Reason::OutlivesPeriod);
                }
            }
        }
        classes.retain(|m| reason[m[0]].is_none());
        // Certified: what the reference computes, with a class's bytes and spared bytes read once
        // (pure functions of the class), and a fit skipped only where the live-bytes bound proves its
        // region over the budget -- checked against every fit made.
        let unit: Vec<u64> = g.tensors.iter().map(Tensor::bytes_a_unit).collect();
        let gd: Vec<u64> = g
            .tensors
            .iter()
            .map(|t| t.gddr_bytes().iter().sum())
            .collect();
        let cb = |m: &Vec<usize>| m.iter().map(|&t| unit[t]).max().unwrap_or(0);
        let mut live = vec![0u64; g.ops.len().max(1)];
        let lives = |m: &Vec<usize>| -> Vec<(usize, usize)> {
            m.iter().filter_map(|&t| g.tensors[t].lifetime()).collect()
        };
        for m in &classes {
            for (a, b) in lives(m) {
                for o in &mut live[a..=b] {
                    *o += cb(m);
                }
            }
        }
        // Place, and drop the costliest class until the rest fit.
        loop {
            let bound = live.iter().copied().max().unwrap_or(0);
            let (mut offsets, mut region) = if classes.is_empty() || bound <= budget {
                let fit = assign_reference(g, &classes);
                assert!(fit.1 >= bound, "a fit of {} under its bound {bound}", fit.1);
                fit
            } else {
                (Vec::new(), u64::MAX)
            };
            if region <= budget || classes.is_empty() {
                region = repair_reference(g, &classes, NEAR_OPS, &mut offsets, budget);
                assert!(region <= budget, "a repair to {region} past {budget}");
                let mut place: Vec<Place> = reason
                    .iter()
                    .map(|r| Place::Gddr(r.unwrap_or(Reason::Room)))
                    .collect();
                for (c, members) in classes.iter().enumerate() {
                    let bytes = class_bytes(g, members);
                    for &t in members {
                        place[t] = Place::Resident {
                            class: c,
                            offset: offsets[c],
                            bytes,
                        };
                    }
                }
                let held = match rows {
                    Rows::Held(h) => held_rows(g, &place, h),
                    _ => BTreeMap::new(),
                };
                return Plan {
                    place,
                    region,
                    budget,
                    neediest,
                    period,
                    pinned: true,
                    held,
                    dropped,
                };
            }
            let worst = match leave {
                LeaveOut::Longest => {
                    let cost = |m: &Vec<usize>| -> u64 {
                        let life: usize = m
                            .iter()
                            .filter_map(|&t| g.tensors[t].lifetime())
                            .map(|(a, b)| b - a + 1)
                            .sum();
                        cb(m) * life as u64
                    };
                    let (worst, _) = classes
                        .iter()
                        .enumerate()
                        .max_by_key(|&(i, m)| (cost(m), i))
                        .expect("not empty");
                    worst
                }
                LeaveOut::LeastSpared => {
                    // `spared / bytes`, compared across: `spared_a * bytes_b` against the other.
                    let of = |m: &Vec<usize>| -> (u128, u128) {
                        let spared: u64 = m.iter().map(|&t| gd[t]).sum();
                        (spared as u128, cb(m).max(1) as u128)
                    };
                    let (worst, _) = classes
                        .iter()
                        .enumerate()
                        .map(|(i, m)| (i, of(m)))
                        .min_by(|(i, (sa, ba)), (j, (sb, bb))| {
                            (sa * bb).cmp(&(sb * ba)).then(j.cmp(i))
                        })
                        .expect("not empty");
                    worst
                }
            };
            for (a, b) in lives(&classes[worst]) {
                for o in &mut live[a..=b] {
                    *o -= cb(&classes[worst]);
                }
            }
            for &t in &classes[worst] {
                reason[t] = Some(Reason::Room);
            }
            classes.remove(worst);
        }
    }
}

#[cfg(test)]
/// First fit of `classes` over their members' lifetimes, earliest first: each class's offset, and
/// the region's bytes.
fn assign_reference(g: &Graph, classes: &[Vec<usize>]) -> (Vec<u64>, u64) {
    let lives: Vec<Vec<(usize, usize)>> = classes
        .iter()
        .map(|m| m.iter().filter_map(|&t| g.tensors[t].lifetime()).collect())
        .collect();
    let bytes: Vec<u64> = classes.iter().map(|m| class_bytes(g, m)).collect();
    let mut order: Vec<usize> = (0..classes.len()).collect();
    order.sort_by_key(|&c| {
        let start = lives[c].iter().map(|l| l.0).min().unwrap_or(0);
        (start, std::cmp::Reverse(bytes[c]), c)
    });
    let meet = |a: &[(usize, usize)], b: &[(usize, usize)]| {
        a.iter()
            .any(|&(sa, ea)| b.iter().any(|&(sb, eb)| sa <= eb && sb <= ea))
    };
    let mut offsets = vec![0u64; classes.len()];
    let mut placed: Vec<usize> = Vec::new();
    let mut region = 0;
    for c in order {
        let conflicts: Vec<(u64, u64)> = placed
            .iter()
            .filter(|&&d| meet(&lives[c], &lives[d]))
            .map(|&d| (offsets[d], offsets[d] + bytes[d]))
            .collect();
        let mut candidates: Vec<u64> = std::iter::once(0)
            .chain(
                conflicts
                    .iter()
                    .map(|&(_, end)| end.div_ceil(ALIGN) * ALIGN),
            )
            .collect();
        candidates.sort_unstable();
        let at = candidates
            .into_iter()
            .find(|&at| {
                conflicts
                    .iter()
                    .all(|&(s, e)| at + bytes[c] <= s || at >= e)
            })
            .expect("past every conflict fits");
        offsets[c] = at;
        region = region.max(at + bytes[c]);
        placed.push(c);
    }
    (offsets, region)
}

/// [`repair`] as its rule reads: every class against every other, every candidate against every
/// conflict.
#[cfg(test)]
fn repair_reference(
    g: &Graph,
    classes: &[Vec<usize>],
    near_by: usize,
    offsets: &mut [u64],
    budget: u64,
) -> u64 {
    let lives: Vec<Vec<(usize, usize)>> = classes
        .iter()
        .map(|m| m.iter().filter_map(|&t| g.tensors[t].lifetime()).collect())
        .collect();
    let bytes: Vec<u64> = classes.iter().map(|m| class_bytes(g, m)).collect();
    let mut order: Vec<usize> = (0..classes.len()).collect();
    order.sort_by_key(|&c| (lives[c].iter().map(|l| l.0).min().unwrap_or(0), c));
    let disjoint = |a: (u64, u64), b: (u64, u64)| a.1 <= b.0 || b.1 <= a.0;
    for c in order {
        let conflicts: Vec<(u64, u64)> = (0..classes.len())
            .filter(|&d| d != c && near(&lives[c], &lives[d], near_by))
            .map(|d| (offsets[d], offsets[d] + bytes[d]))
            .collect();
        let here = (offsets[c], offsets[c] + bytes[c]);
        if conflicts.iter().all(|&r| disjoint(here, r)) {
            continue;
        }
        let mut candidates: Vec<u64> = std::iter::once(0)
            .chain(conflicts.iter().map(|&(_, e)| e.div_ceil(ALIGN) * ALIGN))
            .collect();
        candidates.sort_unstable();
        let at = candidates
            .into_iter()
            .find(|&at| conflicts.iter().all(|&r| disjoint((at, at + bytes[c]), r)))
            .expect("past every conflict fits");
        if at + bytes[c] <= budget {
            offsets[c] = at;
        }
    }
    (0..classes.len())
        .map(|c| offsets[c] + bytes[c])
        .max()
        .unwrap_or(0)
}
