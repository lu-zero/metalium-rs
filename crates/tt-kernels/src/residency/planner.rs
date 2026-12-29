//! Making a plan: which tensors live in the region, and what is put back beside them.

use std::collections::{BTreeMap, BTreeSet};

use super::check::Hazard;
use super::delivery::held_rows;
use super::fit::{first_fit, lowest_free, repair, LiveBytes, BUCKET_OPS, NEAR_OPS};
use super::repeats::{period_hashed, Period};
use super::text::graphs_dir;
use super::{putting_back, Graph, Op, Place, Plan, Reason, Rows, Tensor, Use, ALIGN};

/// Which class a region that is short leaves out first ([`Plan::make_rows`] tries both).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum LeaveOut {
    /// The largest `bytes x lifetime`: what holds the most region for longest.
    Longest,
    /// The fewest GDDR bytes spared a byte of its address.
    LeastSpared,
}

/// The op that needs most of a unit's arena, and what it needs (`DATA.base` if none planned).
pub(super) fn neediest(g: &Graph) -> (Option<usize>, u64) {
    g.ops
        .iter()
        .enumerate()
        .filter(|(_, o)| o.l1_top != 0)
        .map(|(k, o)| (Some(k), o.l1_need))
        .max_by_key(|&(k, need)| (need, std::cmp::Reverse(k)))
        .unwrap_or((None, tt_isa::l1::DATA.base))
}

/// Union-find over tensors.
pub(super) fn root(parent: &mut [usize], mut t: usize) -> usize {
    while parent[t] != t {
        parent[t] = parent[parent[t]];
        t = parent[t];
    }
    t
}

/// The tensors that share an address: under a `period`, those at one place of two layers (the `j`th
/// tensor op `k` touches, and the `j`th the op a period later does); each on its own without one.
fn classes(g: &Graph, period: Option<Period>) -> Vec<Vec<usize>> {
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
    classes.into_values().collect()
}

/// The most a region at the top of an arena ending at `data_end` can take with every op of `g`
/// laid out as it was: `data_end` less the highest of the ops' needs
/// ([`crate::trace::OpRecord::l1_need`], the lowest arena end each op's layouts stand at), in whole
/// [`ALIGN`]s (`docs/guide/l1-residency.md`). At the 1.7B, the `K` = 2048 products'
/// widest blocks set it: 110,464 bytes.
pub fn cap(g: &Graph, data_end: u64) -> u64 {
    let (_, need) = neediest(g);
    data_end.saturating_sub(need) / ALIGN * ALIGN
}

impl Plan {
    /// Plan `g` for a unit arena ending at `data_end`: the tensors whose every use `capable` gives an
    /// L1 path (the op and its use), placed so each layer of `g`'s period runs at the same
    /// addresses, in a region of [`cap`].
    pub fn make(g: &Graph, data_end: u64, capable: impl Fn(&Op, &Use) -> bool) -> Plan {
        Self::make_within(g, cap(g, data_end), capable)
    }

    /// [`Plan::make`] for a region of `budget` bytes a unit: what a capture that kept one has
    /// (`Session::set_residency`), every op planned below it.
    ///
    /// The period's pinning (one address for the tensor at one place of every repeat) is what
    /// lets a layer's repeats share a body (retired: `docs/learnings/failed-approaches.md`), not what makes
    /// a plan correct. Where it costs tensors (a repeat's two tensors live at once, one stays in
    /// GDDR, or a class finds no room), the graph is planned without it too, and the plan that
    /// spares more GDDR bytes is kept (the periodic one on a tie). Where a class finds no room,
    /// each is planned again leaving out first what spares least a byte, not what holds the most
    /// region longest, and the same rule keeps one.
    pub fn make_within(g: &Graph, budget: u64, capable: impl Fn(&Op, &Use) -> bool) -> Plan {
        Self::make_rows(g, budget, Rows::Multicast, capable)
    }

    /// [`Plan::make_within`], with the rows many units read whole delivered as `rows` says.
    pub fn make_rows(
        g: &Graph,
        budget: u64,
        rows: Rows,
        capable: impl Fn(&Op, &Use) -> bool,
    ) -> Plan {
        let started = std::time::Instant::now();
        if let Some(dir) = graphs_dir() {
            static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let n = N.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let path = dir.join(format!(
                "{}-{n}-{}ops.graph",
                std::process::id(),
                g.ops.len()
            ));
            let written = std::fs::File::create(&path).and_then(|f| {
                let mut w = std::io::BufWriter::new(f);
                g.write_text(budget, rows, &mut w)
            });
            eprintln!("RESIDENCY graph {} ({written:?})", path.display());
        }
        let plan = Self::make_rows_timed(g, budget, rows, capable, putting_back());
        if graphs_dir().is_some() {
            eprintln!(
                "RESIDENCY planned {} ops, {} tensors in {:.3} s",
                g.ops.len(),
                g.tensors.len(),
                started.elapsed().as_secs_f64()
            );
        }
        plan
    }

    pub(super) fn make_rows_timed(
        g: &Graph,
        budget: u64,
        rows: Rows,
        capable: impl Fn(&Op, &Use) -> bool,
        put_back: bool,
    ) -> Plan {
        let period = crate::startup::timed(crate::startup::Stage::Period, || {
            let sigs: Vec<&str> = g.ops.iter().map(|o| o.signature.as_str()).collect();
            period_hashed(&sigs)
        });
        let make = |period, leave| Self::make_inner(g, budget, rows, &capable, period, leave);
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
        let (mut plan, mut is_pinned) = candidates.swap_remove(best);
        // Only now, beside the plan the fit alone chose: a candidate chosen for what it spares once
        // filled can hold more bytes in fewer tensors, and each tensor it gives up can cost a barrier
        // (Qwen4's decode step: 2% fewer bytes read, 10 more barriers, 3% slower by the plan's model).
        if put_back {
            plan.put_back(g);
            // Repeats that hold different tensors at one op cannot see the same addresses. Their
            // plan is as good without the claim, and refused with it. Tensors that had to go back
            // with their whole class may then fit alone.
            if is_pinned && matches!(plan.check(g), Err(Hazard::NotPeriodic { .. })) {
                plan.pinned = false;
                is_pinned = false;
                plan.put_back(g);
            }
        }
        if is_pinned {
            plan
        } else {
            Plan { period, ..plan }.unpinned()
        }
    }

    /// Put back what the fit left out for room ([`Reason::Room`]) wherever it fits beside what is
    /// resident, the most GDDR bytes spared a byte of region held an op first. The fit leaves
    /// tensors out until the rest fit and stops there: of an Inkling 2 Mini chunk of 512 rows it
    /// used 19 of the region's 96 KiB on average. Nothing resident moves.
    ///
    /// Only tensors no tile of which is read on two units: a write that fans out to its readers can
    /// cost more than the GDDR traffic it spares (`docs/learnings/failed-approaches.md`, "A
    /// residency-planned prefill chunk"). Under a period's pinning a class goes back whole, at one
    /// address, or not at all. A place nothing used within [`NEAR_OPS`] ops is taken first
    /// ([`repair`]'s rule), then any that is free.
    pub(super) fn put_back(&mut self, g: &Graph) {
        let period = self.period.filter(|_| self.pinned);
        struct Out {
            members: Vec<usize>,
            lives: Vec<(usize, usize)>,
            bytes: u64,
            spared: u64,
            /// `bytes` held for this many ops.
            held: u128,
        }
        let mut out: Vec<Out> = classes(g, period)
            .into_iter()
            .filter(|m| {
                m.iter()
                    .all(|&t| self.place[t] == Place::Gddr(Reason::Room) && !g.tensors[t].fans())
            })
            .map(|members| {
                let lives: Vec<(usize, usize)> = members
                    .iter()
                    .filter_map(|&t| g.tensors[t].lifetime())
                    .collect();
                let of = |f: fn(&Tensor) -> u64| members.iter().map(move |&t| f(&g.tensors[t]));
                let bytes = of(Tensor::bytes_a_unit).max().unwrap_or(0);
                let spared = of(|t| t.gddr_bytes().iter().sum()).sum();
                let ops: usize = lives.iter().map(|(a, b)| b - a + 1).sum();
                Out {
                    held: bytes as u128 * ops as u128,
                    members,
                    lives,
                    bytes,
                    spared,
                }
            })
            .filter(|c| c.bytes > 0 && c.bytes <= self.budget)
            .collect();
        // `spared / held`, compared across; the first tensor's on a tie.
        out.sort_by(|a, b| {
            (b.spared as u128 * a.held)
                .cmp(&(a.spared as u128 * b.held))
                .then(a.members[0].cmp(&b.members[0]))
        });
        // What is placed, found by the buckets of ops its lifetimes touch: `(lifetime, range)`.
        let last = g.ops.len() / BUCKET_OPS;
        let bucket = |op: usize| (op / BUCKET_OPS).min(last);
        type Placed = ((usize, usize), (u64, u64));
        let mut buckets: Vec<Vec<Placed>> = vec![Vec::new(); last + 1];
        let note = |buckets: &mut Vec<Vec<Placed>>, life: (usize, usize), range| {
            for placed in &mut buckets[bucket(life.0)..=bucket(life.1)] {
                placed.push((life, range));
            }
        };
        let mut class = 0;
        for (t, p) in self.place.iter().enumerate() {
            if let Place::Resident {
                class: c,
                offset,
                bytes,
            } = *p
            {
                class = class.max(c + 1);
                if let Some(life) = g.tensors[t].lifetime() {
                    note(&mut buckets, life, (offset, offset + bytes));
                }
            }
        }
        let mut conflicts: Vec<(u64, u64)> = Vec::new();
        for c in out {
            let at = [NEAR_OPS, 0].into_iter().find_map(|by| {
                conflicts.clear();
                for &(s, e) in &c.lives {
                    for placed in &buckets[bucket(s.saturating_sub(by))..=bucket(e + by)] {
                        conflicts.extend(
                            placed
                                .iter()
                                .filter(|((a, b), _)| s <= b + by && *a <= e + by)
                                .map(|&(_, range)| range),
                        );
                    }
                }
                let at = lowest_free(&mut conflicts, c.bytes);
                (at + c.bytes <= self.budget).then_some(at)
            });
            let Some(offset) = at else { continue };
            for &t in &c.members {
                self.place[t] = Place::Resident {
                    class,
                    offset,
                    bytes: c.bytes,
                };
            }
            for &life in &c.lives {
                note(&mut buckets, life, (offset, offset + c.bytes));
            }
            self.region = self.region.max(offset + c.bytes);
            class += 1;
        }
    }

    /// A plan made without its period's pinning keeps the period for its report, not its check.
    pub(super) fn unpinned(self) -> Plan {
        Plan {
            pinned: false,
            ..self
        }
    }

    pub(super) fn make_inner(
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
        let mut classes = classes(g, period);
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
        let stats = std::env::var_os("TT_PROBE_RESIDENCY_STATS").is_some();
        let (started, mut fits) = (std::time::Instant::now(), 0usize);
        // Each class's lifetimes and bytes, once (`class_bytes` reads every use of its members).
        let unit: Vec<u64> = g.tensors.iter().map(Tensor::bytes_a_unit).collect();
        let lives: Vec<Vec<(usize, usize)>> = classes
            .iter()
            .map(|m| m.iter().filter_map(|&t| g.tensors[t].lifetime()).collect())
            .collect();
        let bytes: Vec<u64> = classes
            .iter()
            .map(|m| m.iter().map(|&t| unit[t]).max().unwrap_or(0))
            .collect();
        // The order the classes are left out in: each class's cost is its own, so leaving out the
        // costliest of what is left, one at a time, takes them in one order fixed at the start
        // (the later class first on a tie, as the index broke it).
        let mut out: Vec<usize> = (0..classes.len()).collect();
        match leave {
            LeaveOut::Longest => {
                let cost: Vec<u64> = (0..classes.len())
                    .map(|c| {
                        let life: usize = lives[c].iter().map(|(a, b)| b - a + 1).sum();
                        bytes[c] * life as u64
                    })
                    .collect();
                out.sort_by(|&a, &b| (cost[b], b).cmp(&(cost[a], a)));
            }
            LeaveOut::LeastSpared => {
                // `spared / bytes`, compared across: `spared_a * bytes_b` against the other.
                let of: Vec<(u128, u128)> = classes
                    .iter()
                    .enumerate()
                    .map(|(c, m)| {
                        let spared: u64 = m
                            .iter()
                            .map(|&t| g.tensors[t].gddr_bytes().iter().sum::<u64>())
                            .sum();
                        (spared as u128, bytes[c].max(1) as u128)
                    })
                    .collect();
                out.sort_by(|&a, &b| {
                    (of[a].0 * of[b].1)
                        .cmp(&(of[b].0 * of[a].1))
                        .then(b.cmp(&a))
                });
            }
        }
        // A fit's region is at least the bytes of the classes live at any one op (they meet
        // pairwise, so their ranges are disjoint): while that exceeds the budget no fit can fit,
        // and the class is left out without one. The first fit that fits is the plan, as when every
        // count was fitted.
        let mut live = LiveBytes::new(g.ops.len());
        for c in 0..classes.len() {
            for &(a, b) in &lives[c] {
                live.add(a, b, bytes[c] as i64);
            }
        }
        let mut left_out = vec![false; classes.len()];
        let mut next = 0;
        loop {
            if next == classes.len() || live.max() <= budget as i64 {
                fits += 1;
                let kept: Vec<usize> = (0..classes.len()).filter(|&c| !left_out[c]).collect();
                let (mut offsets, mut region) = first_fit(&lives, &bytes, &kept, g.ops.len());
                if region <= budget || kept.is_empty() {
                    region = repair(
                        &lives,
                        &bytes,
                        &kept,
                        g.ops.len(),
                        NEAR_OPS,
                        &mut offsets,
                        budget,
                    );
                    if stats {
                        eprintln!(
                            "RESIDENCY make_inner {leave:?} pinned {}: {} classes, {} kept, {fits} fits, {:.3} s",
                            period.is_some(),
                            classes.len(),
                            kept.len(),
                            started.elapsed().as_secs_f64()
                        );
                    }
                    let mut place: Vec<Place> = reason
                        .iter()
                        .map(|r| Place::Gddr(r.unwrap_or(Reason::Room)))
                        .collect();
                    for (k, &c) in kept.iter().enumerate() {
                        for &t in &classes[c] {
                            place[t] = Place::Resident {
                                class: k,
                                offset: offsets[c],
                                bytes: bytes[c],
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
            }
            let c = out[next];
            next += 1;
            left_out[c] = true;
            for &(a, b) in &lives[c] {
                live.add(a, b, -(bytes[c] as i64));
            }
            for &t in &classes[c] {
                reason[t] = Some(Reason::Room);
            }
        }
    }
}
