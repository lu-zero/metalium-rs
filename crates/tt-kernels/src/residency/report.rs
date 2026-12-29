//! What a plan keeps, spares and leaves out, for a reader and for a comparison of plans.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use super::{Graph, Place, Plan, Reason};

impl Plan {
    /// The resident tensors.
    pub fn resident(&self) -> impl Iterator<Item = usize> + '_ {
        self.place
            .iter()
            .enumerate()
            .filter(|(_, p)| matches!(p, Place::Resident { .. }))
            .map(|(t, _)| t)
    }

    /// A stable hash of what the plan decided over `g`'s ops: equal plans of equal graphs are
    /// equal, whatever run made them.
    pub fn signature(&self, g: &Graph) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for o in &g.ops {
            o.signature.hash(&mut h);
            for &t in &o.tensors {
                match self.place[t] {
                    Place::Resident { offset, bytes, .. } => (1u8, offset, bytes).hash(&mut h),
                    Place::Gddr(r) => (0u8, r as u64, 0u64).hash(&mut h),
                }
                if let Some(held) = self.held.get(&t) {
                    held.holders.hash(&mut h);
                }
                self.dropped.contains(&t).hash(&mut h);
            }
        }
        self.region.hash(&mut h);
        h.finish()
    }

    /// The region the repeats alone need: the highest byte of the addresses some tensor made in a
    /// repeat holds. What the head and tail add beyond it (a step's logits, read whole by one unit)
    /// could leave the plan without changing a layer.
    pub fn region_within_repeats(&self, g: &Graph) -> u64 {
        let Some(per) = self.period else {
            return self.region;
        };
        self.place
            .iter()
            .enumerate()
            .filter_map(|(t, p)| match *p {
                Place::Resident { offset, bytes, .. }
                    if per.span().contains(&g.tensors[t].lifetime()?.0) =>
                {
                    Some(offset + bytes)
                }
                _ => None,
            })
            .max()
            .unwrap_or(0)
    }

    /// What the plan's resident tensors would no longer move through GDDR: `[read, written]`.
    pub fn gddr_avoided(&self, g: &Graph) -> [u64; 2] {
        self.resident().fold([0, 0], |[r, w], t| {
            let [a, b] = g.tensors[t].gddr_bytes();
            [r + a, w + b]
        })
    }

    /// The plan, as the lines a probe prints (`RESIDENCY ...`).
    pub fn report(&self, g: &Graph) -> String {
        let mut out = String::new();
        let local: [u64; 2] = g.tensors.iter().fold([0, 0], |[r, w], t| {
            let [a, b] = t.gddr_bytes();
            [r + a, w + b]
        });
        let external = g
            .ops
            .iter()
            .fold([0, 0], |[r, w], o| [r + o.external[0], w + o.external[1]]);
        let unplanned: BTreeSet<(&str, &str)> = g
            .unplanned()
            .map(|k| (g.ops[k].label, g.ops[k].what))
            .collect();
        let _ = writeln!(
            out,
            "RESIDENCY graph: {} ops, {} capture tensors ({} internal); GDDR {} B read / {} B written of \
             them, {} B / {} B external; {} moves unattributed; {} ops unplanned {:?}",
            g.ops.len(),
            g.tensors.len(),
            g.tensors.iter().filter(|t| t.internal).count(),
            local[0],
            local[1],
            external[0],
            external[1],
            g.unattributed,
            g.unplanned().count(),
            unplanned,
        );
        match self.period {
            Some(p) => {
                let _ = writeln!(
                    out,
                    "RESIDENCY period: {} ops x {} from op {} ({} of {} ops repeat at it); addresses {}",
                    p.p,
                    p.repeats,
                    p.start,
                    p.matches,
                    g.ops.len() - p.p,
                    if self.pinned {
                        "the same in every repeat"
                    } else {
                        "not pinned: pinning spared less"
                    }
                );
            }
            None => {
                let _ = writeln!(out, "RESIDENCY period: none");
            }
        }
        let avoided = self.gddr_avoided(g);
        let classes: BTreeSet<usize> = self
            .place
            .iter()
            .filter_map(|p| match p {
                Place::Resident { class, .. } => Some(*class),
                Place::Gddr(_) => None,
            })
            .collect();
        let neediest = self
            .neediest
            .map(|k| format!("{}/{}", g.ops[k].label, g.ops[k].what))
            .unwrap_or_default();
        let _ = writeln!(
            out,
            "RESIDENCY plan: {} tensors resident in {} addresses; region {} B a unit ({} B within the \
             repeats) of a budget of {} B (the neediest op {neediest}); {} B a unit left for prefetched \
             B; GDDR avoided {} B read / {} B written; check: {}; signature {:016x}",
            self.resident().count(),
            classes.len(),
            self.region,
            self.region_within_repeats(g),
            self.budget,
            self.budget.saturating_sub(self.region),
            avoided[0],
            avoided[1],
            match self.check(g) {
                Ok(()) => "ok".to_string(),
                Err(e) => e.to_string(),
            },
            self.signature(g),
        );
        // Each address, by its first member.
        let mut seen = BTreeSet::new();
        for (t, p) in self.place.iter().enumerate() {
            let Place::Resident {
                class,
                offset,
                bytes,
            } = *p
            else {
                continue;
            };
            if !seen.insert(class) {
                continue;
            }
            let members = self
                .place
                .iter()
                .filter(|q| matches!(q, Place::Resident { class: c, .. } if *c == class))
                .count();
            let _ = writeln!(
                out,
                "RESIDENCY   @{offset:>7} {bytes:>7} B x{members:<3} {}",
                describe(g, t)
            );
        }
        let mut by_reason: BTreeMap<Reason, (usize, u64)> = BTreeMap::new();
        for (t, p) in self.place.iter().enumerate() {
            if let Place::Gddr(r) = p {
                let e = by_reason.entry(*r).or_default();
                e.0 += 1;
                let [a, b] = g.tensors[t].gddr_bytes();
                e.1 += a + b;
            }
        }
        for (r, (count, bytes)) in by_reason {
            let _ = writeln!(
                out,
                "RESIDENCY   in GDDR, {r:?}: {count} tensors, {bytes} B moved"
            );
        }
        // The internal tensors left out, by what made them; those left out for room with what
        // they would take a unit.
        let mut left: BTreeMap<String, usize> = BTreeMap::new();
        for (t, p) in self.place.iter().enumerate() {
            if let Place::Gddr(r) = p {
                let what = match r {
                    Reason::Output => continue,
                    Reason::Room => format!(
                        "Room ({} B a unit): {}",
                        g.tensors[t].bytes_a_unit(),
                        describe(g, t)
                    ),
                    r => format!("{r:?}: {}", describe(g, t)),
                };
                *left.entry(what).or_default() += 1;
            }
        }
        for (what, count) in left.iter().take(32) {
            let _ = writeln!(out, "RESIDENCY   left x{count:<3} {what}");
        }
        out
    }
}

/// A tensor's ops: who makes it and who reads it, how.
fn describe(g: &Graph, t: usize) -> String {
    let tensor = &g.tensors[t];
    let name = |k: usize| format!("{}/{}", g.ops[k].label, g.ops[k].what);
    let mut s = String::new();
    for u in &tensor.uses {
        let role = match (u.reads(), u.writes()) {
            (true, true) => "rw",
            (true, false) => "r",
            (false, true) => "w",
            (false, false) => "-",
        };
        let units = u.reads.len().max(u.writes.len());
        let layout = if u.reads() {
            format!(" {:?}", u.layout())
        } else {
            String::new()
        };
        let _ = write!(s, "{role} {}[{units}u{layout}] ", name(u.op));
    }
    let (a, b) = tensor.lifetime().unwrap_or((0, 0));
    let _ = write!(s, "lives {} ops", b - a + 1);
    s
}
