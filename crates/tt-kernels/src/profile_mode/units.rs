//! Whether an op keeps the whole chip working or the chip waits for a few of its units: how many
//! units' worth of work its units did, where the rest of their time went, and whether the slowest
//! had more to do or were slower at the same.

use std::fmt::Write as _;

use super::limits::{Limit, UNIT_CYCLES_A_READ, UNIT_READ_GBPS};
use super::{named, OpInfo, ProfileReport, TraceSamples, UnitMedian};

/// Why an op's slowest units took longer than the others.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cause {
    /// They did not: no unit took a tenth longer than the mean.
    Even,
    Entries,
    Bytes,
    Both,
    /// As much to do as the others, and slower at it.
    Neither,
}

impl Cause {
    pub const ALL: [Cause; 5] = [
        Cause::Even,
        Cause::Entries,
        Cause::Bytes,
        Cause::Both,
        Cause::Neither,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Cause::Even => "even",
            Cause::Entries => "more entries",
            Cause::Bytes => "more bytes",
            Cause::Both => "more entries and bytes",
            Cause::Neither => "neither",
        }
    }
}

/// How one op used the chip. Times are in tile cycles, summed over units where named so.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Use {
    /// The op's span on unit 0, and the trace's units: `span * units` is the time there was.
    pub span: u64,
    pub units: u32,
    /// Units that had work in it.
    pub used: u32,
    /// The units' work over the slowest unit's: how many units as busy as the slowest would do it.
    pub effective: f64,
    /// Of the time there was, what no unit worked: in all, and of it what waited for the other card,
    /// what units the op gave nothing lost, and what units that finished early lost. The three add
    /// up to the first.
    pub idle: f64,
    pub other_card: f64,
    pub unused: f64,
    pub uneven: f64,
    pub cause: Cause,
    /// The unit with the most work, and its work.
    pub slowest: u16,
    pub slowest_work: u64,
}

/// What the matrix unit takes for a tile product a fidelity phase, in tile cycles: 2 x 32^3
/// operations at 4,096 a cycle ([`super::limits::PEAK_TFLOPS`] over the tiles). Derived, never
/// measured.
pub const CYCLES_A_PRODUCT_PHASE: f64 = 16.0;

/// Below this share of what there was, an op is named as using few units, or its slowest unit as
/// slow: a factor of four, more than an error in any one of the rates explains.
pub const FAR: f64 = 0.25;

/// What an op's slowest unit had to do, and the least time its own bytes, reads and products take.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Slowest {
    /// [`Limit::UnitBytes`], [`Limit::UnitReads`] and [`Limit::Math`] of this unit, microseconds.
    pub limits: [f64; 3],
    /// Pieces of work its kernels were given one after another: the batches streamed, and the kernels
    /// started where none was streamed.
    pub pieces: u64,
    pub products: u64,
}

impl Slowest {
    pub fn of(o: &OpInfo, u: &Use, ticks_per_us: f64) -> Slowest {
        let Some(b) = o.unit_bytes(u.slowest) else {
            return Slowest::default();
        };
        let cycles = |n: f64| {
            if ticks_per_us > 0.0 {
                n / ticks_per_us
            } else {
                0.0
            }
        };
        let phases = o.flop_phases as f64 / o.flops.max(1) as f64;
        Slowest {
            limits: [
                (b.read - b.ahead) as f64 / UNIT_READ_GBPS / 1e3,
                cycles((b.reads - b.ahead_reads) as f64 * UNIT_CYCLES_A_READ),
                cycles(b.products as f64 * phases * CYCLES_A_PRODUCT_PHASE),
            ],
            pieces: u64::from(b.launches.max(b.batches)),
            products: b.products,
        }
    }

    /// The largest of its limits and which it is: the first of equals.
    pub fn best(&self) -> (Limit, f64) {
        [Limit::UnitBytes, Limit::UnitReads, Limit::Math]
            .into_iter()
            .zip(self.limits)
            .reduce(|a, b| if b.1 > a.1 { b } else { a })
            .expect("three limits")
    }
}

/// Whether an op is held up by how few units work, by how slowly its slowest one works, or both.
fn held_by(u: &Use, s: &Slowest, work_us: f64) -> &'static str {
    let few = u.effective < FAR * f64::from(u.units);
    let slow = s.best().1 < FAR * work_us;
    match (few, slow) {
        (true, true) => "few units, slow units",
        (true, false) => "few units",
        (false, true) => "slow units",
        (false, false) => "",
    }
}

/// A unit's work counts as longer than the mean from a tenth over it; below, a cause would be read
/// off the noise of one replay.
const LONGER: f64 = 0.1;

/// The share of the slowest units' extra time that their extra entries (or bytes) must match to be
/// named its cause: half, so that a cause explains more of it than it leaves.
const EXPLAINS: f64 = 0.5;

impl Use {
    /// From op `o`'s units, each one's median work, and its span. `None` without a unit's time.
    pub fn of(o: &OpInfo, units: &[UnitMedian], span: u64) -> Option<Use> {
        let busiest = units
            .iter()
            .max_by_key(|u| (u.work, std::cmp::Reverse(u.unit)))?;
        let slowest = Some(busiest.work).filter(|&w| w > 0)?;
        let n = (o.load.units as usize).max(units.len());
        let total: u64 = units.iter().map(|u| u.work).sum();
        let effective = total as f64 / slowest as f64;
        let there = span as f64 * n as f64;
        let idle = span as f64 * (n as f64 - effective);
        let used = o.units.clamp(1, n);
        let (other_card, unused) = if o.other_card {
            (idle, 0.0)
        } else {
            // The units given nothing can have lost no more than was lost.
            (0.0, (there * (n - used) as f64 / n as f64).min(idle))
        };
        Some(Use {
            span,
            units: n as u32,
            used: used as u32,
            effective,
            idle,
            other_card,
            unused,
            uneven: idle - other_card - unused,
            cause: cause(o, units, used),
            slowest: busiest.unit,
            slowest_work: slowest,
        })
    }
}

/// What the slowest units had more of than the mean of the `used` units that worked. The slowest are
/// those nearer the slowest than the mean.
fn cause(o: &OpInfo, units: &[UnitMedian], used: usize) -> Cause {
    // Units without work arrive at the barrier at once: the `used` busiest are those that worked.
    let mut by: Vec<&UnitMedian> = units.iter().collect();
    by.sort_by_key(|u| std::cmp::Reverse(u.work));
    by.truncate(used);
    let mean = |v: &[&UnitMedian], f: &dyn Fn(&UnitMedian) -> f64| {
        v.iter().map(|u| f(u)).sum::<f64>() / v.len().max(1) as f64
    };
    let work = |u: &UnitMedian| u.work as f64;
    let all = mean(&by, &work);
    let slowest = by.first().map_or(0.0, |u| work(u));
    if slowest < all * (1.0 + LONGER) {
        return Cause::Even;
    }
    let slow: Vec<&UnitMedian> = by
        .iter()
        .copied()
        .filter(|u| work(u) >= (all + slowest) / 2.0)
        .collect();
    let more = |f: &dyn Fn(&UnitMedian) -> f64| {
        let of_all = mean(&by, f);
        if of_all > 0.0 {
            mean(&slow, f) / of_all - 1.0
        } else {
            0.0
        }
    };
    let longer = more(&work) * EXPLAINS;
    let entries = more(&|u| o.unit_bytes(u.unit).map_or(0.0, |b| b.listed as f64)) >= longer;
    let bytes = more(&|u| {
        o.unit_bytes(u.unit)
            .map_or(0.0, |b| (b.read + b.write + b.l1 - b.ahead) as f64)
    }) >= longer;
    match (entries, bytes) {
        (true, true) => Cause::Both,
        (true, false) => Cause::Entries,
        (false, true) => Cause::Bytes,
        (false, false) => Cause::Neither,
    }
}

impl TraceSamples {
    /// Each op's [`Use`], `None` where no replay stamped it.
    pub fn uses(&self) -> Vec<Option<Use>> {
        self.ops
            .iter()
            .zip(self.unit_medians())
            .zip(self.medians())
            .map(|((o, units), m)| Use::of(o, &units, m?.span))
            .collect()
    }
}

impl ProfileReport {
    /// How fast each op's slowest unit worked, which is what the op waits for: its time beside the
    /// least its own bytes, reads and products take, and the size of the pieces it was given.
    pub(super) fn pieces_table(&self, out: &mut String, t: &TraceSamples) {
        let mut ops: Vec<(usize, Use, Slowest, f64)> = t
            .uses()
            .into_iter()
            .enumerate()
            .filter_map(|(i, u)| {
                let u = u.filter(|_| !t.ops[i].other_card)?;
                let s = Slowest::of(&t.ops[i], &u, self.ticks_per_us);
                Some((i, u, s, self.us(u.slowest_work)))
            })
            .collect();
        if ops.iter().all(|(.., s, _)| s.best().1 == 0.0) {
            return;
        }
        let work: f64 = ops.iter().map(|o| o.3).sum();
        let best: f64 = ops.iter().map(|o| o.2.best().1).sum();
        ops.sort_by(|a, b| (b.3 - b.2.best().1).total_cmp(&(a.3 - a.2.best().1)));
        let _ = writeln!(
            out,
            "\nHow fast is the slowest unit? An op waits for it. Over {} timed ops the slowest units \
             worked {work:.1} us; their own bytes, reads and products need {best:.1}. `pieces` are \
             the batches of work its kernels were handed one after another: many pieces of one tile \
             product, each far longer than the {:.0} cycles a fidelity phase one takes, is work cut \
             too small. `read back` is what the op reads from where it also writes: partial results \
             put back and fetched again, or a tensor changed in place. `few units`: worth less than \
             a quarter of them; `slow units`: this one needs less than a quarter of its time.\n\n\
             | op | label | what | span us | units at this pace | slowest unit | its work us | its \
             best us | from | pieces | tile products a piece | us a piece | read back MB | held by |\n\
             |--:|---|---|--:|--:|--:|--:|--:|---|--:|--:|--:|--:|---|",
            ops.len(),
            CYCLES_A_PRODUCT_PHASE,
        );
        for (i, u, s, work) in ops.into_iter().take(25) {
            let o = &t.ops[i];
            let (limit, best) = s.best();
            let a_piece = |n: f64| match s.pieces {
                0 => "-".to_string(),
                p => format!("{:.2}", n / p as f64),
            };
            let _ = writeln!(
                out,
                "| {i} | {} | {} | {:.1} | {:.1} | {} | {work:.1} | {best:.1} | {} | {} | {} | {} | \
                 {:.2} | {} |",
                named(o.label),
                o.what,
                self.us(u.span),
                u.effective,
                u.slowest,
                limit.name(),
                s.pieces,
                a_piece(s.products as f64),
                a_piece(work),
                o.reuse.read_back as f64 / 1e6,
                held_by(&u, &s, work),
            );
        }
    }

    /// Is the whole chip working, or waiting for a few units: over the trace, by cause, and the ops
    /// that lose the most.
    pub(super) fn units_table(&self, out: &mut String, t: &TraceSamples, wall_us: Option<f64>) {
        let uses = t.uses();
        let known: Vec<(usize, &Use)> = uses
            .iter()
            .enumerate()
            .filter_map(|(i, u)| Some((i, u.as_ref()?)))
            .collect();
        let sum = |f: &dyn Fn(&Use) -> f64| known.iter().map(|(_, u)| f(u)).sum::<f64>();
        let there = sum(&|u| u.span as f64 * f64::from(u.units));
        if there == 0.0 {
            return;
        }
        let span = sum(&|u| u.span as f64);
        let pct = |x: f64| 100.0 * x / there;
        let wall = wall_us.filter(|w| *w > 0.0).map_or(String::new(), |w| {
            format!(
                ", {:.0}% of a replay's {w:.1} us",
                100.0 * self.us(span as u64) / w
            )
        });
        let _ = writeln!(
            out,
            "\nIs the whole chip working? Of the time the units had in the ops that were timed, {:.1}% \
             was idle: the chip did the work of {:.1} units out of {}. These shares are of the time \
             covered: {} of {} ops, {:.1} us{wall}.\n\n\
             | the units' time | % |\n|---|--:|\n| working | {:.1} |\n\
             | waiting for the other card | {:.1} |\n\
             | idle, the op gave them nothing | {:.1} |\n\
             | idle, done before the slowest unit | {:.1} |",
            pct(sum(&|u| u.idle)),
            (there - sum(&|u| u.idle)) / span,
            known.iter().map(|(_, u)| u.units).max().unwrap_or(0),
            known.len(),
            t.ops.len(),
            self.us(span as u64),
            pct(there - sum(&|u| u.idle)),
            pct(sum(&|u| u.other_card)),
            pct(sum(&|u| u.unused)),
            pct(sum(&|u| u.uneven)),
        );
        let _ = writeln!(
            out,
            "\nWhat the slowest units had more of than the mean, over the last of these. `neither`: as \
             much to do, and slower at it. Read from counts, not tested.\n\n| cause | ops | % of the units' time |\n|---|--:|--:|"
        );
        for c in Cause::ALL {
            let of = |u: &Use| u.cause == c && u.other_card == 0.0;
            let ops = known.iter().filter(|(_, u)| of(u)).count();
            if ops > 0 {
                let lost = sum(&|u| if of(u) { u.uneven } else { 0.0 });
                let _ = writeln!(out, "| {} | {ops} | {:.1} |", c.name(), pct(lost));
            }
        }
        let mut by = known.clone();
        by.sort_by(|a, b| b.1.idle.total_cmp(&a.1.idle));
        let _ = writeln!(
            out,
            "\n| op | label | what | span us | units with work | worth units | idle % | of all idle % \
             | replays | the slowest had (from counts) |\n|--:|---|---|--:|--:|--:|--:|--:|--:|---|"
        );
        let idle = sum(&|u| u.idle).max(1.0);
        for (i, u) in by.into_iter().take(25) {
            let o = &t.ops[i];
            let _ = writeln!(
                out,
                "| {i} | {} | {} | {:.1} | {} | {:.1} | {:.0} | {:.1} | {} | {} |",
                named(o.label),
                o.what,
                self.us(u.span),
                u.used,
                u.effective,
                100.0 * u.idle / (u.span as f64 * f64::from(u.units)).max(1.0),
                100.0 * u.idle / idle,
                t.samples[i].len(),
                if o.other_card {
                    "to wait for the other card"
                } else {
                    u.cause.name()
                },
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use tt_isa::dm::op;

    use super::super::entries::Core;
    use super::super::*;
    use super::*;

    fn medians(work: &[u64]) -> Vec<UnitMedian> {
        work.iter()
            .enumerate()
            .map(|(u, &work)| UnitMedian {
                unit: u as u16,
                work,
                work_p10: work,
                work_p90: work,
                wait: 0,
                push: 0,
                drain: 0,
                words: 0,
                writer: 0,
                samples: 1,
            })
            .collect()
    }

    /// An op over `of` units whose unit `u` has `load[u]`: entries and bytes.
    fn op(of: u32, load: &[(u64, u64)]) -> OpInfo {
        OpInfo {
            units: load.iter().filter(|l| l.0 > 0).count(),
            unit_bytes: load
                .iter()
                .enumerate()
                .map(|(u, &(listed, read))| {
                    (
                        u as u16,
                        OpBytes {
                            listed,
                            read,
                            ..OpBytes::default()
                        },
                    )
                })
                .collect(),
            load: entries::Entries {
                units: of,
                ..Default::default()
            },
            ..OpInfo::default()
        }
    }

    /// Eight units of a hundred and twenty, all as busy: worth eight, the rest given nothing. The
    /// same work with one unit three times as long: the rest finish early.
    #[test]
    fn idle_time_is_split_by_what_the_units_waited_for() {
        let u = Use::of(&op(120, &[(10, 10); 8]), &medians(&[100; 8]), 100).unwrap();
        assert_eq!((u.effective, u.idle), (8.0, 11_200.0));
        assert_eq!((u.unused, u.uneven, u.other_card), (11_200.0, 0.0, 0.0));
        assert_eq!(u.cause, Cause::Even);
        let u = Use::of(&op(4, &[(10, 10); 4]), &medians(&[300, 100, 100, 100]), 300).unwrap();
        assert_eq!((u.effective, u.idle), (2.0, 600.0));
        assert_eq!((u.unused, u.uneven), (0.0, 600.0));
        // An exchange's one unit waits for the other card, and so does the chip: not imbalance.
        let mut exchange = op(120, &[(3, 0)]);
        exchange.other_card = true;
        let u = Use::of(&exchange, &medians(&[500]), 500).unwrap();
        assert_eq!(
            (u.other_card, u.unused, u.uneven),
            (500.0 * 119.0, 0.0, 0.0)
        );
        assert!(Use::of(&op(4, &[]), &[], 100).is_none());
    }

    /// The slowest unit has three times the entries, or the bytes, or both, or no more than the rest.
    #[test]
    fn the_slowest_units_are_set_against_what_they_had_to_do() {
        let of = |first: (u64, u64)| {
            let load = [first, (10, 10), (10, 10), (10, 10)];
            Use::of(&op(4, &load), &medians(&[300, 100, 100, 100]), 300)
                .unwrap()
                .cause
        };
        assert_eq!(of((30, 10)), Cause::Entries);
        assert_eq!(of((10, 30)), Cause::Bytes);
        assert_eq!(of((30, 30)), Cause::Both);
        assert_eq!(of((10, 10)), Cause::Neither);
        // A little more work does not explain three times the time.
        assert_eq!(of((12, 12)), Cause::Neither);
        let even = Use::of(
            &op(4, &[(30, 30), (10, 10), (10, 10), (10, 10)]),
            &medians(&[105, 100, 100, 100]),
            105,
        );
        assert_eq!(even.unwrap().cause, Cause::Even);
    }

    /// An op whose busy units are handed one tile product at a time: eight units of 120, 256
    /// pieces each of two reads and a product, 394 us of work where their own reads need 19. It is
    /// held up both ways. **Control:** the same products in one piece on every unit, done in the
    /// time they need, is held up by neither.
    #[test]
    fn work_cut_into_single_tiles_is_told_from_work_that_is_large() {
        use tt_isa::dm::record;
        let op_of = |pieces: u32, terms: u32, busy: u16| {
            let mut unit = OpBytes::default();
            let reserve = [
                op::CB,
                tt_isa::dataflow::Stream::Input.word(),
                tt_isa::dataflow::Action::Reserve.word(),
                1,
                0,
                0,
                0,
                0,
            ];
            let tensor = record::TensorRef {
                n: 8,
                channels: [0, 1, 2, 3, 4, 5, 6, 7],
                base: [0x10_0000; 8],
                ct: 1,
                ..Default::default()
            }
            .encode();
            let gather = [
                [record::GATHER, terms << 8, 0x2_0000, 0x4_0000, 0, 1, 0, 1],
                tensor[0],
                tensor[1],
                tensor[0],
                tensor[1],
            ];
            for _ in 0..pieces {
                unit.count_on(&[reserve], None, Core::B, None);
                unit.count_on(&gather, None, Core::B, None);
            }
            unit.count_on(&[[op::LAUNCH, 1, 0, 0, 0, 0, 0, 0]], None, Core::B, None);
            OpInfo {
                units: busy as usize,
                flops: 1,
                flop_phases: 4,
                unit_bytes: (0..busy).map(|u| (u, unit)).collect(),
                ..OpInfo::default()
            }
        };
        let of = |o: &OpInfo, work_us: f64| {
            let work: Vec<u64> = (0..120u16)
                .map(|u| match o.unit_bytes(u) {
                    Some(_) => (work_us * 1350.0) as u64,
                    None => 0,
                })
                .collect();
            let u = Use::of(o, &medians(&work), (work_us * 1350.0) as u64).unwrap();
            let s = Slowest::of(o, &u, 1350.0);
            (u, s, held_by(&u, &s, work_us))
        };
        let (u, s, held) = of(&op_of(256, 1, 8), 394.0);
        assert_eq!((u.slowest, s.pieces, s.products), (0, 256, 256));
        assert!((u.effective - 8.0).abs() < 1e-9);
        let (limit, best) = s.best();
        assert_eq!(limit, Limit::UnitReads);
        assert!((best - 512.0 * 100.0 / 1350.0).abs() < 1e-9);
        assert_eq!(held, "few units, slow units");
        let (_, s, held) = of(&op_of(1, 256, 120), 40.0);
        assert_eq!((s.pieces, s.products, held), (1, 256, ""));
    }
}
