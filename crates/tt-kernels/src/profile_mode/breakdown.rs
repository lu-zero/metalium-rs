//! Where an op's time went on unit 0, in parts that do not overlap and sum to its span.
//!
//! Every part but the last is stamped by the mover. The last, [`Part::Unexplained`], is what no
//! stamp covers: a remainder, printed as one, so a gap in what is measured is never read as a
//! measurement. The parts are one replay's (the one whose span is the median), not medians part by
//! part: medians taken apart do not add up to the median span.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use super::{OpTime, ProfileReport, TraceSamples};

/// One part of an op's span on unit 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Part {
    Launch,
    Trace,
    Issue,
    Land,
    Slot,
    Credits,
    Kernels,
    Writer,
    Imbalance,
    Release,
    Barrier,
    Data,
    OtherCard,
    Unexplained,
}

impl Part {
    pub const ALL: [Part; 14] = [
        Part::Launch,
        Part::Trace,
        Part::Issue,
        Part::Land,
        Part::Slot,
        Part::Credits,
        Part::Kernels,
        Part::Writer,
        Part::Imbalance,
        Part::Release,
        Part::Barrier,
        Part::Data,
        Part::OtherCard,
        Part::Unexplained,
    ];

    /// Its column's name: `ops.tsv`'s is `part_<name>_us`.
    pub const fn name(self) -> &'static str {
        match self {
            Part::Launch => "launch",
            Part::Trace => "trace",
            Part::Issue => "issue",
            Part::Land => "land",
            Part::Slot => "slot",
            Part::Credits => "credits",
            Part::Kernels => "kernels",
            Part::Writer => "writer",
            Part::Imbalance => "imbalance",
            Part::Release => "release",
            Part::Barrier => "barrier",
            Part::Data => "data",
            Part::OtherCard => "other_card",
            Part::Unexplained => "unexplained",
        }
    }

    /// What the time in it was, for a reader.
    pub const fn meaning(self) -> &'static str {
        match self {
            Part::Launch => "starting the op: role descriptors, the kernels' launch, the pair's start",
            Part::Trace => "fetching the trace itself from GDDR and patching it",
            Part::Issue => {
                "issuing a batch's reads, each waiting for room in flight: the mover's own work and \
                 most of the reads' flight, not told apart"
            }
            Part::Land => "waiting for the last reads issued to land",
            Part::Slot => "waiting for a free input slot: the kernels are behind the reads",
            Part::Credits => "the pair's other stream credits",
            Part::Kernels => "waiting for the op's kernels to finish",
            Part::Writer => "waiting for the writer core to finish its writes",
            Part::Imbalance => "at the barrier, waiting for slower units",
            Part::Release => {
                "the barrier with nobody late: the last unit's wait, its own last moves included"
            }
            Part::Barrier => {
                "at the barrier, where other units' arrivals were not kept, so imbalance and release \
                 are not told apart"
            }
            Part::Data => "moving data, each entry stamped (the `full` detail)",
            Part::OtherCard => {
                "in an exchange with the other card, and in no stamp: waiting for what it sends"
            }
            Part::Unexplained => "in no stamp: a remainder, not a measurement",
        }
    }
}

/// An op's span on unit 0 (or several ops', summed), in tile cycles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Breakdown {
    pub span: u64,
    /// By [`Part::ALL`]'s order. They sum to `span + over`.
    pub parts: [u64; Part::ALL.len()],
    /// What the stamped parts exceed the span by: zero unless stamps overlap, which a lost or
    /// repeated stamp can make them do. Printed wherever it is not zero.
    pub over: u64,
}

impl Breakdown {
    pub fn of(t: &OpTime) -> Breakdown {
        let mut parts = [0; Part::ALL.len()];
        let mut set = |p: Part, v: u64| parts[p as usize] = v;
        set(Part::Launch, t.poke + t.launch + t.pair_start);
        set(Part::Trace, t.fetch + t.patch);
        set(Part::Issue, t.read_ahead + t.issue);
        set(Part::Land, t.land + t.prefetch);
        set(Part::Slot, t.slot);
        set(
            Part::Credits,
            t.cb.saturating_sub(t.slot + t.land) + t.credit,
        );
        set(Part::Kernels, t.kernels);
        set(Part::Writer, t.writer);
        match t.release {
            Some(r) => {
                let r = r.min(t.barrier);
                set(Part::Release, r);
                set(Part::Imbalance, t.barrier - r);
            }
            None => set(Part::Barrier, t.barrier),
        }
        // `full` stamps each data entry and leaves the rest as `other`; the other details stamp none,
        // and their `data` is what is left.
        let stamped: u64 = parts.iter().sum();
        let left = t.span.saturating_sub(stamped);
        if t.full {
            parts[Part::Data as usize] = t.data;
            parts[Part::Unexplained as usize] = t.other;
        } else {
            parts[Part::Unexplained as usize] = left;
        }
        let sum: u64 = parts.iter().sum();
        Breakdown {
            span: t.span,
            parts,
            over: sum.saturating_sub(t.span),
        }
    }

    /// An exchange with the other card does nothing but wait for it: what no stamp covers of its
    /// span is that wait.
    fn of_exchange(mut self) -> Breakdown {
        let left = std::mem::take(&mut self.parts[Part::Unexplained as usize]);
        self.parts[Part::OtherCard as usize] += left;
        self
    }

    pub fn part(&self, p: Part) -> u64 {
        self.parts[p as usize]
    }

    pub fn add(&mut self, o: &Breakdown) {
        self.span += o.span;
        self.over += o.over;
        for (a, b) in self.parts.iter_mut().zip(o.parts) {
            *a += b;
        }
    }
}

impl TraceSamples {
    /// Each op's breakdown, from the replay whose span is the median, or `None` for an op no replay
    /// stamped. Of the replays with that span, the first whose barrier could be split.
    pub fn breakdowns(&self) -> Vec<Option<Breakdown>> {
        self.samples
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let exchange = self.ops.get(i).is_some_and(|o| o.other_card);
                let span = super::median(s.iter().map(|t| t.span).collect());
                s.iter()
                    .filter(|t| t.span == span)
                    .max_by_key(|t| t.release.is_some())
                    .map(Breakdown::of)
                    .map(|b| if exchange { b.of_exchange() } else { b })
            })
            .collect()
    }
}

/// What a table's figures rest on: how many of the ops were timed, and over how many replays.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Row {
    pub ops: u64,
    /// Replays behind each op's figures: the fewest and the most over the ops.
    pub replays: [u64; 2],
    pub sum: Breakdown,
}

impl Row {
    pub fn add(&mut self, b: &Breakdown, replays: usize) {
        let n = replays as u64;
        self.replays = match self.ops {
            0 => [n, n],
            _ => [self.replays[0].min(n), self.replays[1].max(n)],
        };
        self.ops += 1;
        self.sum.add(b);
    }

    pub fn replays(&self) -> String {
        let [lo, hi] = self.replays;
        if lo == hi {
            lo.to_string()
        } else {
            format!("{lo}-{hi}")
        }
    }
}

impl ProfileReport {
    /// Where each label's time went, in parts that sum to it, and what the parts mean.
    pub(super) fn breakdown_table<'a>(
        &self,
        out: &mut String,
        ops: impl Iterator<Item = (&'a str, Breakdown, usize)>,
    ) {
        let mut labels: BTreeMap<&str, Row> = BTreeMap::new();
        let mut all = Row::default();
        for (label, b, replays) in ops {
            labels.entry(label).or_default().add(&b, replays);
            all.add(&b, replays);
        }
        if all.ops == 0 {
            return;
        }
        let mut labels: Vec<_> = labels.into_iter().collect();
        labels.sort_by_key(|(_, r)| std::cmp::Reverse(r.sum.span));
        let shown: Vec<Part> = Part::ALL
            .into_iter()
            .filter(|&p| all.sum.part(p) > 0 || p == Part::Unexplained)
            .collect();
        let _ = write!(out, "| label | ops | replays | us | % | us each |");
        for p in &shown {
            let _ = write!(out, " {} |", p.name());
        }
        let _ = writeln!(
            out,
            "\n|---|--:|--:|--:|--:|--:|{}",
            "--:|".repeat(shown.len())
        );
        labels.push(("all", all));
        for (label, r) in &labels {
            let span = r.sum.span.max(1) as f64;
            let _ = write!(
                out,
                "| {} | {} | {} | {:.1} | {:.1} | {:.2} |",
                super::named(label),
                r.ops,
                r.replays(),
                self.us(r.sum.span),
                100.0 * r.sum.span as f64 / all.sum.span.max(1) as f64,
                self.us(r.sum.span) / r.ops.max(1) as f64,
            );
            for &p in &shown {
                let _ = write!(out, " {:.0}% |", 100.0 * r.sum.part(p) as f64 / span);
            }
            out.push('\n');
        }
        let _ = writeln!(
            out,
            "\nEach row's parts sum to its time. `replays`: how many replays an op's figures rest on.\n"
        );
        for p in shown {
            let _ = writeln!(out, "- `{}`: {}.", p.name(), p.meaning());
        }
        if all.sum.over > 0 {
            let _ = writeln!(
                out,
                "\nStamps overlap by {:.1} us in all, so the parts sum to that much more than the \
                 time: some stamps were lost or repeated.",
                self.us(all.sum.over)
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use tt_isa::mailbox::trace as ev;

    use super::super::*;
    use super::*;
    use tt_isa::dataflow::{Action, Stream};

    fn sums(b: &Breakdown) {
        assert_eq!(b.parts.iter().sum::<u64>(), b.span + b.over, "{b:?}");
    }

    /// Each part set to a power of two of its own: one counted twice, or left out, shows.
    fn every_part() -> OpTime {
        OpTime {
            poke: 1,
            launch: 2,
            pair_start: 4,
            fetch: 8,
            patch: 16,
            read_ahead: 32,
            issue: 64,
            land: 128,
            prefetch: 256,
            slot: 512,
            cb: 128 + 512 + 1024,
            credit: 2048,
            kernels: 4096,
            writer: 8192,
            barrier: 16384 + 32768,
            release: Some(16384),
            span: 65535 + 65536,
            data: 64 + 65536,
            ..OpTime::default()
        }
    }

    #[test]
    fn the_parts_do_not_overlap_and_sum_to_the_span() {
        let b = Breakdown::of(&every_part());
        sums(&b);
        assert_eq!(b.over, 0);
        let want = [
            (Part::Launch, 7),
            (Part::Trace, 24),
            (Part::Issue, 96),
            (Part::Land, 384),
            (Part::Slot, 512),
            (Part::Credits, 1024 + 2048),
            (Part::Kernels, 4096),
            (Part::Writer, 8192),
            (Part::Imbalance, 32768),
            (Part::Release, 16384),
            (Part::Barrier, 0),
            (Part::Data, 0),
            (Part::Unexplained, 65536),
        ];
        for (p, v) in want {
            assert_eq!(b.part(p), v, "{p:?}");
        }
    }

    /// A barrier whose other units were not kept is not called imbalance, and a release longer than
    /// unit 0's own wait takes no more than it.
    #[test]
    fn a_barrier_is_split_only_where_the_other_units_are_known() {
        let t = OpTime {
            release: None,
            ..every_part()
        };
        let b = Breakdown::of(&t);
        sums(&b);
        assert_eq!(b.part(Part::Barrier), t.barrier);
        assert_eq!(b.part(Part::Imbalance) + b.part(Part::Release), 0);
        let b = Breakdown::of(&OpTime {
            release: Some(u64::MAX),
            ..t
        });
        sums(&b);
        assert_eq!(b.part(Part::Release), t.barrier);
    }

    /// **Negative control:** stamps that overlap are reported, not hidden in the remainder.
    #[test]
    fn stamps_that_exceed_the_span_show_as_over() {
        let t = OpTime {
            span: 1000,
            ..every_part()
        };
        let b = Breakdown::of(&t);
        sums(&b);
        assert_eq!(b.over, 65535 - 1000);
        assert_eq!(b.part(Part::Unexplained), 0);
    }

    /// The table takes one replay's parts, so a label's sum to its time even where part-by-part
    /// medians would not. Here they would give 30 + 60 + 10 of a median span of 90.
    #[test]
    fn a_table_is_of_one_replay_so_its_parts_add_up() {
        let t = |span, kernels, writer| OpTime {
            span,
            kernels,
            writer,
            ..OpTime::default()
        };
        let trace = TraceSamples {
            samples: vec![vec![t(80, 10, 60), t(90, 30, 50), t(200, 120, 70)]],
            ..TraceSamples::default()
        };
        let b = trace.breakdowns()[0].unwrap();
        assert_eq!(b.span, 90);
        assert_eq!((b.part(Part::Kernels), b.part(Part::Writer)), (30, 50));
        assert_eq!(b.part(Part::Unexplained), 10);
        sums(&b);
    }

    /// The mover's own stamps through the decoder, in both details: a batch's slot wait, its reads
    /// issued (less a fetch stamped inside them) and their landing, each in its part.
    #[test]
    fn a_batchs_credits_split_the_remainder() {
        use tt_isa::dm::{entry_detail, op, trace_mode as m};
        let cb = |a: Action| entry_detail(&[op::CB, Stream::Input.word(), a.word(), 0, 0, 0, 0, 0]);
        let mut v = vec![super::super::tests::e(ev::LIST_BEGIN, 1, 0)];
        for (what, a, b) in [
            (op::LAUNCH, 0, 5),
            (cb(Action::Reserve), 6, 16),
            (m::FETCH, 20, 23),
            (cb(Action::Push), 50, 57),
            (op::KERNEL_WAIT, 60, 80),
            (op::BARRIER, 90, 100),
        ] {
            v.extend(super::super::tests::entry(what, a, b));
        }
        let t = attribute_replay(&v, 0, Detail::Ops)[0];
        let b = Breakdown::of(&t);
        sums(&b);
        assert_eq!((b.span, b.over), (100, 0));
        assert_eq!(b.part(Part::Slot), 10);
        assert_eq!(
            b.part(Part::Issue),
            (50 - 16) - 3,
            "the fetch is the trace's"
        );
        assert_eq!(b.part(Part::Trace), 3);
        assert_eq!(b.part(Part::Land), 7);
        assert_eq!(b.part(Part::Unexplained), 1 + 3 + 10);
        // `full` stamps the data entries themselves, so what is between a slot and its push is
        // theirs or unexplained, never counted again as `issue`.
        v.splice(5..5, super::super::tests::entry(op::READ, 17, 19));
        let t = attribute_replay(&v, 0, Detail::Full)[0];
        let b = Breakdown::of(&t);
        sums(&b);
        assert_eq!((b.part(Part::Data), b.part(Part::Issue)), (2, 0));
        assert_eq!(b.over, 0);
    }

    /// An exchange's remainder is its wait for the other card; any other op's stays unexplained.
    #[test]
    fn an_exchanges_remainder_is_the_other_cards() {
        let time = OpTime {
            span: 100,
            barrier: 10,
            ..OpTime::default()
        };
        let of = |other_card| {
            let t = TraceSamples {
                ops: vec![OpInfo {
                    other_card,
                    ..OpInfo::default()
                }],
                samples: vec![vec![time]],
                ..TraceSamples::default()
            };
            let b = t.breakdowns()[0].unwrap();
            (b.part(Part::OtherCard), b.part(Part::Unexplained))
        };
        assert_eq!(of(true), (90, 0));
        assert_eq!(of(false), (0, 90));
    }
}
