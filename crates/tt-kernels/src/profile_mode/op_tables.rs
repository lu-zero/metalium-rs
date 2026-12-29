//! The summary's tables of a trace's ops: bytes, products, the math role's pushes and the floors.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use super::attribute::OpTime;
use super::barriers::UnitMedian;
use super::bytes::{OpBytes, CHANNELS, PORTS};
use super::samples::{OpInfo, TraceSamples};
use super::{gbps, median, ProfileReport};

#[cfg(doc)]
use super::{Detail, PipeStats, ProfileOptions};

/// The most cycles a word an op's pushing may take and still count as bound by the pushing
/// (`ProfileReport`'s push table): the runner pushes at ~3.3 (`.ttinsn` experiment, card 0);
/// a push that waited on a full FIFO takes far more.
pub const PUSH_BOUND_CYCLES_A_WORD: f64 = 4.0;

/// The cycles a word fused code (`tt_isa::ttinsn`) takes to push, where the runner takes ~3.31
/// (`.ttinsn` experiment, card 0): what the push table's saving is estimated from.
pub const FUSED_CYCLES_A_WORD: f64 = 1.19;

/// The card's GDDR6 read rate, what a step's bytes are held against: its peak, 512 GB/s, which
/// reads reach on our movers (511.2 with one reader beside each channel and long entries,
/// performance scoreboard, tt-metal's adjacent gate). Not the 469 of every tile reading its own
/// share (the scoreboard's "120 tiles" row): that is a limit of how we read, not of the card.
pub const CARD_READ_GBPS: f64 = 512.0;

/// The words the math role pushed as a table shows them. Fused code (`tt_isa::ttinsn`) pushes by
/// running, past the counter: time spent pushing and no word counted is that, not no words.
pub(super) fn words_pushed(push: u64, words: u64) -> String {
    if push > 0 && words == 0 {
        "not counted".into()
    } else {
        words.to_string()
    }
}

impl ProfileReport {
    /// A trace's ops charged to the model code's sections (`burn_tt::profile::section`), then its
    /// costliest call sites (a section and an op's label) by time and by entries. Written only
    /// where some op was queued inside a section. Time is the covered ops' median spans; entries
    /// and bytes count every op, covered or not.
    /// A trace's GDDR traffic (counted when it was stored, in the profile mode) against its covered
    /// ops' median spans: by label, then the step budget -- its bytes at [`CARD_READ_GBPS`] against
    /// its time, the products (ops that gathered a `B` operand) apart from everything else.
    pub(super) fn bytes_tables(
        &self,
        out: &mut String,
        t: &TraceSamples,
        medians: &[Option<OpTime>],
    ) {
        let covered: Vec<(&OpInfo, &OpTime)> = t
            .ops
            .iter()
            .zip(medians)
            .filter_map(|(o, m)| m.as_ref().map(|m| (o, m)))
            .collect();
        if covered.iter().all(|(o, _)| o.bytes == OpBytes::default()) {
            return;
        }
        #[derive(Default)]
        struct Sum {
            ops: u64,
            span: u64,
            barrier: u64,
            bytes: OpBytes,
        }
        impl Sum {
            fn add(&mut self, o: &OpInfo, m: &OpTime) {
                self.ops += 1;
                self.span += m.span;
                self.barrier += m.barrier;
                self.bytes.add(&o.bytes);
            }
        }
        let mb = |b: u64| b as f64 / 1e6;
        let mut labels: BTreeMap<&str, Sum> = BTreeMap::new();
        for (o, m) in &covered {
            labels.entry(o.label).or_default().add(o, m);
        }
        let mut labels: Vec<_> = labels.into_iter().collect();
        labels.sort_by_key(|(_, s)| std::cmp::Reverse(s.bytes.read + s.bytes.write));
        let _ = writeln!(
            out,
            "\nGDDR traffic by label (all units; `A`/`B`: what gathers read into a product's operands):\n\n\
             | label | ops | us | read MB | write MB | reads | writes | A MB | B MB | ahead MB | GB/s in its span |\n\
             |---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"
        );
        for (label, s) in &labels {
            let b = &s.bytes;
            let _ = writeln!(
                out,
                "| {} | {} | {:.1} | {:.1} | {:.1} | {} | {} | {:.1} | {:.1} | {:.1} | {:.0} |",
                if label.is_empty() {
                    "(unlabelled)"
                } else {
                    label
                },
                s.ops,
                self.us(s.span),
                mb(b.read),
                mb(b.write),
                b.reads,
                b.writes,
                mb(b.a),
                mb(b.b),
                mb(b.ahead),
                gbps(b.read + b.write - b.ahead, self.us(s.span)),
            );
        }
        let (mut products, mut rest, mut all) = (Sum::default(), Sum::default(), Sum::default());
        for (o, m) in &covered {
            all.add(o, m);
            if o.bytes.b > 0 {
                products.add(o, m)
            } else {
                rest.add(o, m)
            }
        }
        let floor = |bytes: u64| bytes as f64 / CARD_READ_GBPS / 1e3;
        let _ = writeln!(
            out,
            "\nStep budget ({} of {} ops covered): {:.1} us, {:.1} MB read and {:.1} MB written; \
             at {CARD_READ_GBPS} GB/s those bytes take {:.1} us, the products' `B` alone {:.1} us. \
             Barriers {:.1} us. The products' `B` is {:.1} MB, {:.1} of it read ahead of its \
             product: over the covered spans the weights stream at {:.0} GB/s.\n\n\
             | part | ops | us | MB moved | entries | GB/s | us at {CARD_READ_GBPS} GB/s | us over it |\n\
             |---|--:|--:|--:|--:|--:|--:|--:|",
            covered.len(),
            t.ops.len(),
            self.us(all.span),
            mb(all.bytes.read),
            mb(all.bytes.write),
            floor(all.bytes.read + all.bytes.write),
            floor(all.bytes.b),
            self.us(all.barrier),
            mb(products.bytes.b),
            mb(products.bytes.ahead),
            gbps(products.bytes.b, self.us(all.span)),
        );
        for (part, s) in [
            ("products", &products),
            ("everything else", &rest),
            ("all", &all),
        ] {
            let moved = s.bytes.read + s.bytes.write;
            let _ = writeln!(
                out,
                "| {part} | {} | {:.1} | {:.1} | {} | {:.0} | {:.1} | {:.1} |",
                s.ops,
                self.us(s.span),
                mb(moved),
                s.bytes.reads + s.bytes.writes,
                gbps(moved, self.us(s.span)),
                floor(moved),
                self.us(s.span) - floor(moved),
            );
        }
        // Where the products' reads land: by label, their in-span reads by channel and NoC #0
        // endpoint, each against an even share (1.00: every channel, or each of the 16 endpoints
        // NoC #0 owns, read alike).
        let mut by_label: BTreeMap<&str, (u64, OpBytes)> = BTreeMap::new();
        for (o, m) in covered.iter().filter(|(o, _)| o.bytes.b > 0) {
            let e = by_label.entry(o.label).or_default();
            e.0 += m.span;
            e.1.add(&o.bytes);
        }
        if !by_label.is_empty() {
            let _ = writeln!(
                out,
                "\nWhere the products read in their spans (by channel and NoC #0 endpoint;                  busiest against an even share, 1.00 even):\n\n                 | label | us | span MB | busiest channel | its share | busiest endpoint | its share |\n\
                 |---|--:|--:|--:|--:|--:|--:|"
            );
            for (label, (span, b)) in &by_label {
                let e = b.span_endpoint();
                let total: u64 = e.iter().flatten().sum();
                if total == 0 {
                    continue;
                }
                let (ch, ch_bytes) = e
                    .iter()
                    .enumerate()
                    .map(|(c, p)| (c, p.iter().sum::<u64>()))
                    .max_by_key(|&(c, b)| (b, std::cmp::Reverse(c)))
                    .unwrap_or_default();
                let ((ec, ep), ep_bytes) = e
                    .iter()
                    .enumerate()
                    .flat_map(|(c, p)| p.iter().enumerate().map(move |(q, &b)| ((c, q), b)))
                    .max_by_key(|&(at, b)| (b, std::cmp::Reverse(at)))
                    .unwrap_or_default();
                let endpoints = (CHANNELS * (PORTS - 1)) as f64;
                let _ = writeln!(
                    out,
                    "| {label} | {:.1} | {:.1} | {ch} | {:.2} | {ec}.{ep} | {:.2} |",
                    self.us(*span),
                    mb(total),
                    ch_bytes as f64 * CHANNELS as f64 / total as f64,
                    ep_bytes as f64 * endpoints / total as f64,
                );
            }
        }
    }

    /// The products (ops that read a `B`, or whose description names a matmul: under
    /// `TT_PROBE_STREAM=skip` they read none), each class (label, what, units and `B` bytes) a row of
    /// means over its ops: what a unit reads of `B` in the op's span against what it read ahead,
    /// and the span's parts beside its slowest unit's work and math.
    /// A unit whose `B` was read ahead reads nothing of it in the span, so `B`'s
    /// bytes over the span is not a read rate; the slowest unit's own reads over its own work are.
    pub(super) fn products_table(
        &self,
        out: &mut String,
        t: &TraceSamples,
        medians: &[Option<OpTime>],
    ) {
        #[derive(Default)]
        struct Class {
            ops: u64,
            b: u64,
            ahead: u64,
            span: u64,
            barrier: u64,
            kernels: u64,
            control: u64,
            data: u64,
            work: u64,
            push: u64,
            drain: u64,
            /// The slowest unit's `B` read in the span, and all it read there (`A` too).
            b_in_span: u64,
            read_in_span: u64,
            median_work: u64,
        }
        let per_op = t.unit_medians();
        let mut classes: BTreeMap<(&str, &str, usize, u64), Class> = BTreeMap::new();
        for ((o, m), units) in t.ops.iter().zip(medians).zip(&per_op) {
            let (Some(m), false) = (m, units.is_empty()) else {
                continue;
            };
            // A product reads a `B`, or is one with its reads skipped (`TT_PROBE_STREAM=skip`).
            if o.bytes.b == 0 && !o.what.contains("matmul") {
                continue;
            }
            let mut work: Vec<&UnitMedian> = units.iter().collect();
            work.sort_by_key(|u| (u.work, u.unit));
            let slowest = work[work.len() - 1];
            let mine = o.unit_bytes(slowest.unit).copied().unwrap_or_default();
            let c = classes
                .entry((o.label, o.what, o.units, o.bytes.b))
                .or_default();
            c.ops += 1;
            c.b += o.bytes.b;
            c.ahead += o.bytes.ahead.min(o.bytes.b);
            c.span += m.span;
            c.barrier += m.barrier;
            c.kernels += m.kernels;
            c.control += m.control;
            c.data += m.data;
            c.work += slowest.work;
            c.push += slowest.push;
            c.drain += slowest.drain;
            c.b_in_span += mine.b.saturating_sub(mine.ahead);
            c.read_in_span += o.unit_span_bytes(slowest.unit);
            c.median_work += work[work.len() / 2].work;
        }
        if classes.is_empty() {
            return;
        }
        let mut rows: Vec<_> = classes.into_iter().collect();
        rows.sort_by_key(|(_, c)| std::cmp::Reverse(c.span));
        let _ = writeln!(
            out,
            "\nProducts: a unit's `B` in the op's span against what it read ahead, and the span's \
             parts (means over a class's ops; each op's slowest unit by its own stamps). `B` a unit \
             over the span is what a reader of bytes and spans would call the rate; a unit whose `B` \
             was read ahead reads none of it in the span, which is then its `K` chain (the math \
             role's push, which waits behind the unpacker and so behind data) and the op's fixed \
             costs:\n\n\
             | label | what | ops | units | `B` a unit, KB | read ahead | span us | barrier / kernels / \
             control / data us | `B` a unit over the span, GB/s | slowest unit's work us | its push us | \
             its drain us | its `B` in the span, KB | its reads in the span over its work, GB/s | \
             median unit's work us |\n\
             |---|---|--:|--:|--:|--:|--:|---|--:|--:|--:|--:|--:|--:|--:|"
        );
        for ((label, what, units, _), c) in rows {
            let n = c.ops as f64;
            let each = |v: u64| self.us(v) / n;
            let per_unit = c.b as f64 / c.ops as f64 / units.max(1) as f64;
            let _ = writeln!(
                out,
                "| {} | {what} | {} | {units} | {:.1} | {} | {:.1} | {:.1} / {:.1} / {:.1} / {:.1} | \
                 {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} |",
                if label.is_empty() {
                    "(unlabelled)"
                } else {
                    label
                },
                c.ops,
                per_unit / 1e3,
                match c.b {
                    0 => "-".to_string(),
                    b => format!("{:.0}%", 100.0 * c.ahead as f64 / b as f64),
                },
                each(c.span),
                each(c.barrier),
                each(c.kernels),
                each(c.control),
                each(c.data),
                per_unit / each(c.span).max(f64::MIN_POSITIVE) / 1e3,
                each(c.work),
                each(c.push),
                each(c.drain),
                c.b_in_span as f64 / n / 1e3,
                gbps(c.read_in_span, self.us(c.work)),
                each(c.median_work),
            );
        }
    }

    /// A trace's math role against its units' work, by label: per op, the slowest unit's work, and
    /// its math role's pushing and its waits after pushing for the coprocessor
    /// ([`ProfileOptions::push`]). A label whose pushing is most of its work, with little drain, is
    /// bound by its pushing: what a faster push (`.ttinsn`) would take from.
    pub(super) fn push_table(&self, out: &mut String, t: &TraceSamples) {
        let per_op = t.unit_medians();
        if per_op.iter().flatten().all(|m| m.push == 0 && m.drain == 0) {
            return;
        }
        #[derive(Default)]
        struct Push {
            ops: u64,
            work: u64,
            push: u64,
            drain: u64,
            words: u64,
            /// Of `push`, the ops' whose pushing ran at the runner's own rate.
            bound: u64,
            /// What fused code would save of `bound`, op by op: its pushing less its words at
            /// fused code's rate. An op already fused pushes near that rate and saves nothing.
            fusable: u64,
            /// Of `push` and `ops`, those of ops whose words were not counted: fused code pushes
            /// by running, past the counter ([`words_pushed`]).
            uncounted: u64,
            uncounted_ops: u64,
        }
        let mut labels: BTreeMap<&str, Push> = BTreeMap::new();
        let mut all = Push::default();
        for (o, units) in t.ops.iter().zip(&per_op) {
            let Some(slowest) = units.iter().max_by_key(|m| (m.work, m.unit)) else {
                continue;
            };
            let bound = slowest.words > 0
                && slowest.push as f64 <= PUSH_BOUND_CYCLES_A_WORD * slowest.words as f64;
            let uncounted = slowest.push > 0 && slowest.words == 0;
            for p in [labels.entry(o.label).or_default(), &mut all] {
                p.ops += 1;
                p.work += slowest.work;
                p.push += slowest.push;
                p.drain += slowest.drain;
                p.words += slowest.words;
                if bound {
                    p.bound += slowest.push;
                    p.fusable += slowest
                        .push
                        .saturating_sub((FUSED_CYCLES_A_WORD * slowest.words as f64) as u64);
                }
                if uncounted {
                    p.uncounted += slowest.push;
                    p.uncounted_ops += 1;
                }
            }
        }
        let mut labels: Vec<_> = labels.into_iter().collect();
        labels.sort_by_key(|(_, p)| std::cmp::Reverse(p.bound));
        let pct = |a: u64, b: u64| 100.0 * a as f64 / b.max(1) as f64;
        // Over the ops whose words were counted only: an op's pushing with no word counted is fused
        // code's, and spread over the others' words it would read as a slow push.
        let rate = |p: &Push| (p.words > 0).then(|| (p.push - p.uncounted) as f64 / p.words as f64);
        let words = |p: &Push| match (p.uncounted_ops, p.ops) {
            (0, _) => p.words.to_string(),
            (n, ops) if n == ops => "not counted".into(),
            (n, ops) => format!("{} ({n} of {ops} ops not counted)", p.words),
        };
        let reading = match rate(&all) {
            None => "No op's words were counted, so the rate is unknown".to_string(),
            Some(r) if r <= PUSH_BOUND_CYCLES_A_WORD => format!(
                "Over the ops whose words were counted, {r:.1} cycles a word: near the runner's own ~3.3, \
                 so their pushing ran as fast as the runner pushes"
            ),
            Some(r) => format!(
                "Over the ops whose words were counted, {r:.1} cycles a word: far above the runner's own \
                 ~3.3, so their pushes waited on a full FIFO behind the backend"
            ),
        };
        // Op by op ([`FUSED_CYCLES_A_WORD`]).
        let saved = |p: &Push| self.us(p.fusable);
        let _ = writeln!(
            out,
            "\nThe math role on each op's slowest unit (its own totals, stamped by the mover after each \
             kernel): pushing {:.1} us of {:.1} us of work; waiting after pushing {:.1} us. Of the \
             pushing, {:.1} us ({:.1}%, {} ops) ran fused code, which pushes past the counter: its time is \
             measured, its words are not, and no rate is drawn from it. {reading}. Pushing near the \
             runner's ~3.3 cycles a word is bound by the pushing (at most {PUSH_BOUND_CYCLES_A_WORD} \
             counts here: {:.1} us of it, {:.1}% of the work, and a fused push would save ~{:.1} us). A \
             push waits until the coprocessor takes the word, so time spent pushing is not proof that \
             it was computing.\n\n\
             | label | ops | slowest's work us | push us | words | cycles a word | push-bound us | \
             fused saves ~us | drain us |\n\
             |---|--:|--:|--:|--:|--:|--:|--:|--:|",
            self.us(all.push),
            self.us(all.work),
            self.us(all.drain),
            self.us(all.uncounted),
            pct(all.uncounted, all.push),
            all.uncounted_ops,
            self.us(all.bound),
            pct(all.bound, all.work),
            saved(&all),
        );
        for (label, p) in labels {
            if p.push == 0 && p.drain == 0 {
                continue;
            }
            let _ = writeln!(
                out,
                "| {} | {} | {:.1} | {:.1} | {} | {} | {:.1} | {:.1} | {:.1} |",
                if label.is_empty() {
                    "(unlabelled)"
                } else {
                    label
                },
                p.ops,
                self.us(p.work),
                self.us(p.push),
                words(&p),
                rate(&p).map_or("-".into(), |r| format!("{r:.1}")),
                self.us(p.bound),
                saved(&p),
                self.us(p.drain),
            );
        }
    }

    /// [`Detail::Pipeline`]: a trace's streamed batches by label. Per op, its slowest unit (most work)
    /// in each replay, its time split by the pipeline's steps as shares of its work; and its units'
    /// mean. B's columns (ring, issue, land) and the roles' (starve, kernel, out wait) run at once
    /// on different cores, so a row does not sum to 100%. *What-if saves* is the slowest unit's
    /// pipe less its batches perfectly overlapped ([`PipeStats::ideal`]), a share of its work.
    /// The per-op floor: a replay's time by phase, the products (ops that gathered a `B` operand)
    /// apart from the other ops, and the median other op's phases. What is not data, kernels or a
    /// barrier is the mover's control: descriptors, launches, stream credits, a pair's start, a
    /// chunk's patch, reads issued ahead, the trace's fetches and the wait for the writer.
    pub(super) fn floor_table(
        &self,
        out: &mut String,
        t: &TraceSamples,
        medians: &[Option<OpTime>],
    ) {
        let covered: Vec<(&OpInfo, &OpTime)> = t
            .ops
            .iter()
            .zip(medians)
            .filter_map(|(o, m)| m.as_ref().map(|m| (o, m)))
            .collect();
        let (products, rest): (Vec<_>, Vec<_>) = covered.iter().partition(|(o, _)| o.bytes.b > 0);
        if rest.is_empty() {
            return;
        }
        type Phase = (&'static str, fn(&OpTime) -> u64);
        let phases: [Phase; 15] = [
            ("descriptors (`POKE`, `POKE_RUN`)", |m| m.poke),
            ("launch (`LAUNCH`, `KERNEL`)", |m| m.launch),
            ("stream credits (`CB`)", |m| m.cb),
            ("pair start", |m| m.pair_start),
            ("chunk patch", |m| m.patch),
            ("read ahead issued", |m| m.read_ahead),
            ("trace fetch", |m| m.fetch),
            ("writer wait", |m| m.writer),
            ("strip credits", |m| m.credit),
            ("prefetch wait", |m| m.prefetch),
            ("kernels' wait", |m| m.kernels),
            ("barrier", |m| m.barrier),
            ("not stamped (a remainder; `full`: data)", |m| m.data),
            ("other", |m| m.other),
            ("span", |m| m.span),
        ];
        let sum = |ops: &[&(&OpInfo, &OpTime)], f: fn(&OpTime) -> u64| -> u64 {
            ops.iter().map(|(_, m)| f(m)).sum()
        };
        let mid = |ops: &[&(&OpInfo, &OpTime)], f: fn(&OpTime) -> u64| -> u64 {
            median(ops.iter().map(|(_, m)| f(m)).collect())
        };
        let _ = writeln!(
            out,
            "\nThe per-op floor (unit 0's stamps; a replay's us, and the median other op's):\n\n\
             | phase | products ({}), us | other ops ({}), us | an other op's median, us |\n\
             |---|--:|--:|--:|",
            products.len(),
            rest.len()
        );
        for (name, f) in phases {
            let _ = writeln!(
                out,
                "| {name} | {:.1} | {:.1} | {:.2} |",
                self.us(sum(&products, f)),
                self.us(sum(&rest, f)),
                self.us(mid(&rest, f)),
            );
        }
        let dropped = sum(&products, |m| m.unmatched) + sum(&rest, |m| m.unmatched);
        let moved = sum(&products, |m| m.dropped) + sum(&rest, |m| m.dropped);
        let span = sum(&products, |m| m.span) + sum(&rest, |m| m.span);
        let share = 100.0 * moved as f64 / span.max(1) as f64;
        let _ = writeln!(
            out,
            "\nStamps dropped as unmatched, a replay's median an op summed: {dropped} (a begin whose \
             kind was still open, or an end with nothing open: the timestamper repeats or loses \
             stamps written back to back). The time they moved into the remainder is at most \
             {:.1} us, {share:.2}% of the covered span.",
            self.us(moved)
        );
        if share > 1.0 {
            let _ = writeln!(
                out,
                "\n**Dropped stamps moved up to {share:.1}% of the covered span into the remainder** \
                 ({:.1} us): a part that looks too small, or a remainder that looks too large, may be \
                 this.",
                self.us(moved)
            );
        }
        self.f3_lines(out, t, medians);
    }

    /// The bound of F3 (`docs/learnings/failed-approaches.md`): the writer waits that the
    /// next op need not wait for, since it touches none of what they drain
    /// ([`OpInfo::writes_unread`]). Told on unit 0 and on each op's last unit to arrive at its
    /// barrier (the least wait there: the barrier's tail), each as an upper bound (the whole wait
    /// of an op any of whose merged ops leaves its writes alone) and pro rata (the wait times the
    /// share of its merged ops that do), against the covered ops' span.
    pub(super) fn f3_lines(&self, out: &mut String, t: &TraceSamples, medians: &[Option<OpTime>]) {
        if t.ops.iter().all(|o| o.writes_unread.is_empty()) {
            return;
        }
        let units = t.unit_medians();
        let (mut span, mut ops, mut known) = (0u64, 0usize, 0usize);
        // [all, upper, pro rata] on unit 0, then on the last unit.
        let mut zero = [0f64; 3];
        let mut last = [0f64; 3];
        let mut free_ops = [0usize; 2];
        let add = |acc: &mut [f64; 3], writer: u64, c: Option<[u16; 2]>, n: &mut usize| {
            let w = writer as f64;
            acc[0] += w;
            if let Some([free, of]) = c.filter(|c| c[1] > 0) {
                if free > 0 {
                    acc[1] += w;
                    *n += 1;
                }
                acc[2] += w * free as f64 / of as f64;
            }
        };
        for (k, (o, m)) in t.ops.iter().zip(medians).enumerate() {
            let Some(m) = m else { continue };
            ops += 1;
            span += m.span;
            known += !o.writes_unread.is_empty() as usize;
            add(&mut zero, m.writer, o.writes_unread(0), &mut free_ops[0]);
            if let Some(l) = units.get(k).and_then(|us| us.iter().min_by_key(|u| u.wait)) {
                add(
                    &mut last,
                    l.writer,
                    o.writes_unread(l.unit),
                    &mut free_ops[1],
                );
            }
        }
        let ms = |c: f64| self.us(c as u64) / 1e3;
        let pct = |c: f64| 100.0 * c / span.max(1) as f64;
        let _ = writeln!(
            out,
            "\nF3, the writer's drain off the critical path: the writer waits the next op need not \
             wait for ({known} of {ops} covered ops' footprints known; the covered span {:.3} ms):\n\n\
             | unit | writer wait, ms | ops whose next leaves a write alone | ceiling, ms (%) | pro rata, ms (%) |\n\
             |---|--:|--:|--:|--:|",
            ms(span as f64),
        );
        for (name, acc, n) in [
            ("0", zero, free_ops[0]),
            ("last to arrive", last, free_ops[1]),
        ] {
            let _ = writeln!(
                out,
                "| {name} | {:.3} | {n} | {:.3} ({:.1}%) | {:.3} ({:.1}%) |",
                ms(acc[0]),
                ms(acc[1]),
                pct(acc[1]),
                ms(acc[2]),
                pct(acc[2]),
            );
        }
    }
}

/// The profile's tables by the model code's sections (`OpInfo::section`): each section's ops, the
/// covered ones' median spans (`spans`, cycles, `None` where an op was never timed), entries and
/// GDDR bytes, then the call sites (section and label) costliest by time and by entries. Nothing
/// where no op names a section.
pub(super) fn section_tables(
    out: &mut String,
    ops: &[OpInfo],
    spans: &[Option<u64>],
    us: impl Fn(u64) -> f64,
) {
    if ops.iter().all(|o| o.section.is_empty()) {
        return;
    }
    #[derive(Default)]
    struct Row {
        ops: u64,
        covered: u64,
        span: u64,
        entries: u64,
        read: u64,
        write: u64,
        crossed: u64,
    }
    let name = |s: &'static str| if s.is_empty() { "(no section)" } else { s };
    let mut sections: BTreeMap<&str, Row> = BTreeMap::new();
    let mut sites: BTreeMap<(&str, &str), Row> = BTreeMap::new();
    for (o, m) in ops.iter().zip(spans) {
        for r in [
            sections.entry(name(o.section)).or_default(),
            sites.entry((name(o.section), o.label)).or_default(),
        ] {
            r.ops += 1;
            r.entries += o.entries;
            r.read += o.bytes.read;
            r.write += o.bytes.write;
            r.crossed += u64::from(o.sections_crossed);
            if let Some(m) = m {
                r.covered += 1;
                r.span += m;
            }
        }
    }
    let span: u64 = sections.values().map(|r| r.span).sum::<u64>().max(1);
    let entries: u64 = sections.values().map(|r| r.entries).sum::<u64>().max(1);
    let crossed: u64 = sections.values().map(|r| r.crossed).sum();
    let _ = writeln!(
        out,
        "\nBy the model's sections (`burn_tt::profile::section`; time over covered ops, the rest \
         over all; {crossed} ops merged across a section boundary, charged to the first):\n\n\
         | section | ops | covered | us | % of us | entries | % of entries | GDDR read MB | GDDR \
         write MB | crossed |\n|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|"
    );
    let mut rows: Vec<_> = sections.iter().collect();
    rows.sort_by_key(|(_, r)| std::cmp::Reverse((r.span, r.entries)));
    for (section, r) in rows {
        let _ = writeln!(
            out,
            "| {section} | {} | {} | {:.1} | {:.1} | {} | {:.1} | {:.1} | {:.1} | {} |",
            r.ops,
            r.covered,
            us(r.span),
            100.0 * r.span as f64 / span as f64,
            r.entries,
            100.0 * r.entries as f64 / entries as f64,
            r.read as f64 / 1e6,
            r.write as f64 / 1e6,
            r.crossed,
        );
    }
    let mut sites: Vec<_> = sites.into_iter().collect();
    for by_entries in [false, true] {
        sites.sort_by_key(|(_, r)| std::cmp::Reverse(if by_entries { r.entries } else { r.span }));
        let _ = writeln!(
            out,
            "\nCall sites by {}:\n\n| section | label | ops | us | entries | GDDR read MB | GDDR \
             write MB |\n|---|---|--:|--:|--:|--:|--:|",
            if by_entries { "entries" } else { "time" }
        );
        for ((section, label), r) in sites.iter().take(20) {
            let _ = writeln!(
                out,
                "| {section} | {} | {} | {:.1} | {} | {:.1} | {:.1} |",
                if label.is_empty() {
                    "(unlabelled)"
                } else {
                    label
                },
                r.ops,
                us(r.span),
                r.entries,
                r.read as f64 / 1e6,
                r.write as f64 / 1e6,
            );
        }
    }
}
