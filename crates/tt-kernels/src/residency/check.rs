//! A plan's own rules, checked apart from how it was made.

use super::{Graph, Place, Plan, ALIGN};

/// A plan that breaks a rule ([`Plan::check`]).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Hazard {
    /// Resident tensors `a` and `b` overlap in the region and live at once: op `op` would find
    /// one where it wrote the other.
    Overlap { a: usize, b: usize, op: usize },
    /// Op `op` and the op one period later see different addresses.
    NotPeriodic { op: usize },
    /// The region does not fit the budget.
    DoesNotFit { region: u64, budget: u64 },
    /// A resident tensor is placed past the region.
    OutOfRegion { tensor: usize },
    /// A held tensor's holders do not serve its readers: one reads from no holder, or from a unit
    /// that is not one, or the readers do not read it alike.
    NotHeld { tensor: usize },
    /// A tensor whose writes are dropped is read, or is not the graph's own, or is resident, or is
    /// written other than by plain moves.
    ReadDropped { tensor: usize },
}

impl std::fmt::Display for Hazard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Hazard::Overlap { a, b, op } => write!(
                f,
                "tensors {a} and {b} share bytes of the region and are both live at op {op}"
            ),
            Hazard::NotPeriodic { op } => {
                write!(
                    f,
                    "op {op} and the op a period later see different addresses"
                )
            }
            Hazard::DoesNotFit { region, budget } => {
                write!(f, "a region of {region} bytes does not fit {budget}")
            }
            Hazard::OutOfRegion { tensor } => {
                write!(f, "tensor {tensor} is placed past the region")
            }
            Hazard::NotHeld { tensor } => {
                write!(f, "tensor {tensor}'s holders do not serve its readers")
            }
            Hazard::ReadDropped { tensor } => {
                write!(f, "tensor {tensor}'s writes are dropped, but it is needed")
            }
        }
    }
}

impl Plan {
    /// Check the plan against `g`'s rules, independently of how it was made.
    pub fn check(&self, g: &Graph) -> Result<(), Hazard> {
        if self.region > self.budget {
            return Err(Hazard::DoesNotFit {
                region: self.region,
                budget: self.budget,
            });
        }
        let resident: Vec<(usize, u64, u64, (usize, usize))> = self
            .place
            .iter()
            .enumerate()
            .filter_map(|(t, p)| match *p {
                Place::Resident { offset, bytes, .. } => {
                    Some((t, offset, bytes, g.tensors[t].lifetime()?))
                }
                Place::Gddr(_) => None,
            })
            .collect();
        for &(t, offset, bytes, _) in &resident {
            if offset + bytes > self.region || offset % ALIGN != 0 {
                return Err(Hazard::OutOfRegion { tensor: t });
            }
        }
        // Fast O(R log R) sweep to prove no overlaps; if one is found, run the exact O(R^2) scan
        // below so the reported `(a, b, op)` matches the canonical tensor-index order.
        let mut by_start: Vec<(usize, usize, u64, u64)> = resident
            .iter()
            .map(|&(_, o, b, (s, e))| (s, e, o, o + b))
            .collect();
        by_start.sort_unstable_by_key(|&(s, ..)| s);
        let mut has_overlap = false;
        'sweep: for (i, &(sa, ea, oa, oa_end)) in by_start.iter().enumerate() {
            for &(sb, eb, ob, ob_end) in &by_start[i + 1..] {
                if sb > ea {
                    break;
                }
                if sa <= eb && oa < ob_end && ob < oa_end {
                    has_overlap = true;
                    break 'sweep;
                }
            }
        }
        if has_overlap {
            for (i, &(a, oa, ba, (sa, ea))) in resident.iter().enumerate() {
                for &(b, ob, bb, (sb, eb)) in &resident[i + 1..] {
                    let bytes_meet = oa < ob + bb && ob < oa + ba;
                    let lives_meet = sa <= eb && sb <= ea;
                    if bytes_meet && lives_meet {
                        return Err(Hazard::Overlap {
                            a,
                            b,
                            op: sa.max(sb),
                        });
                    }
                }
            }
        }
        for &t in &self.dropped {
            let tensor = &g.tensors[t];
            let needed = !tensor.internal
                || tensor.agent
                || tensor.uses.iter().any(|u| u.reads() || !u.plain)
                || matches!(self.place.get(t), Some(Place::Resident { .. }));
            if needed {
                return Err(Hazard::ReadDropped { tensor: t });
            }
        }
        for (&t, h) in &self.held {
            let tensor = &g.tensors[t];
            let by = tensor.read_by();
            // A holder holds what it reads itself, so it serves the readers of the same tiles.
            let serves = matches!(self.place.get(t), Some(Place::Resident { .. }))
                && !h.holders.is_empty()
                && h.holders.iter().all(|v| by.contains_key(v))
                && h.of.keys().eq(by.keys())
                && h.of
                    .iter()
                    .all(|(u, v)| h.holders.contains(v) && by[u] == by[v]);
            if !serves {
                return Err(Hazard::NotHeld { tensor: t });
            }
        }
        if let Some(per) = self.period.filter(|_| self.pinned) {
            let seen = |k: usize| -> Vec<Option<u64>> {
                g.ops[k]
                    .tensors
                    .iter()
                    .map(|&t| match self.place[t] {
                        Place::Resident { offset, .. } => Some(offset),
                        Place::Gddr(_) => None,
                    })
                    .collect()
            };
            for k in per.span() {
                if per.span().contains(&(k + per.p)) && seen(k) != seen(k + per.p) {
                    return Err(Hazard::NotPeriodic { op: k });
                }
            }
        }
        Ok(())
    }
}
