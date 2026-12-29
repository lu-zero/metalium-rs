//! The streamed pairs' tables: the roles, a multicast's senders and NC.

use std::fmt::Write as _;

use super::op_tables::PUSH_BOUND_CYCLES_A_WORD;
use super::pipes::{PipeStats, DROP_REASONS};
use super::samples::TraceSamples;
use super::ProfileReport;

#[cfg(doc)]
use super::{Batch, Detail, NcStats, RoleTotals};

/// A label's row of [`ProfileReport::sender_table`]: `(label, samples, units, every unit's sum,
/// senders, the senders' sum)`.
type SenderRow<'a> = (&'a str, u64, u64, &'a PipeStats, u64, &'a PipeStats);

impl ProfileReport {
    pub(super) fn pipeline_table(&self, out: &mut String, t: &TraceSamples) {
        if t.pipes.iter().all(Vec::is_empty) {
            return;
        }
        #[derive(Default)]
        struct Row {
            ops: u64,
            samples: u64,
            units: u64,
            slowest: PipeStats,
            sum: PipeStats,
            sender_units: u64,
            senders: PipeStats,
        }
        let mut rows: Vec<(&str, Row)> = Vec::new();
        for (o, samples) in t.ops.iter().zip(&t.pipes) {
            if samples.is_empty() {
                continue;
            }
            let at = match rows.iter().position(|(l, _)| *l == o.label) {
                Some(i) => i,
                None => {
                    rows.push((o.label, Row::default()));
                    rows.len() - 1
                }
            };
            let r = &mut rows[at].1;
            r.ops += 1;
            for s in samples {
                r.samples += 1;
                r.units += s.units;
                r.slowest.add(&s.slowest);
                r.sum.add(&s.sum);
                r.sender_units += s.sender_units;
                r.senders.add(&s.senders);
            }
        }
        rows.sort_by_key(|(_, r)| std::cmp::Reverse(r.slowest.work / r.samples.max(1) * r.ops));
        let mut dropped: Vec<String> = DROP_REASONS
            .iter()
            .zip(t.pipe_dropped)
            .filter(|(_, n)| *n > 0)
            .map(|(why, n)| format!("{n} {why}"))
            .collect();
        let mut by_label: Vec<(&str, u32)> = Vec::new();
        for (o, &n) in t.ops.iter().zip(&t.pipe_dropped_ops) {
            if n == 0 {
                continue;
            }
            match by_label.iter_mut().find(|(l, _)| *l == o.label) {
                Some((_, m)) => *m += n,
                None => by_label.push((o.label, n)),
            }
        }
        by_label.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
        if !by_label.is_empty() {
            dropped.push(format!(
                "by label {}",
                by_label
                    .iter()
                    .take(8)
                    .map(|(l, n)| format!("`{l}` {n}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        let dropped = if dropped.is_empty() {
            "none".to_string()
        } else {
            dropped.join("; ")
        };
        let _ = writeln!(
            out,
            "\nStreamed batches by label (`Detail::Pipeline`): per op, its slowest unit's work and its \
             shares of it; B's columns and the roles' overlap in time. Pairs told: {}; not told: {}; \
             bases the timestamper repeated: {}.\n\n\
             | label | ops | units | batches a unit | slowest unit us | head | ring | issue | land | \
             starve | kernel | out wait | tail | overlap | what-if saves | mean unit us | its ring | \
             its starve |\n|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
            t.pipe_told,
            dropped,
            t.pipe_repeats
        );
        let share = |part: u64, whole: u64| 100.0 * part as f64 / whole.max(1) as f64;
        for (label, r) in rows.iter().filter(|(_, r)| r.sum.batches > 0) {
            let (w, m) = (&r.slowest, &r.sum);
            let _ = writeln!(
                out,
                "| {label} | {} | {:.0} | {:.1} | {:.2} | {:.0}% | {:.0}% | {:.0}% | {:.0}% | {:.0}% | \
                 {:.0}% | {:.0}% | {:.0}% | {:.0}% | {:.0}% | {:.2} | {:.0}% | {:.0}% |",
                r.ops,
                r.units as f64 / r.samples.max(1) as f64,
                m.batches as f64 / r.units.max(1) as f64,
                self.us(w.work) / r.samples.max(1) as f64,
                share(w.head, w.work),
                share(w.ring, w.work),
                share(w.issue, w.work),
                share(w.land, w.work),
                share(w.starve, w.work),
                share(w.kernel, w.work),
                share(w.out_wait, w.work),
                share(w.tail, w.work),
                share(w.overlap, w.work),
                share(w.pipe.saturating_sub(w.ideal), w.work),
                self.us(m.work) / r.units.max(1) as f64,
                share(m.ring, m.work),
                share(m.starve, m.work),
            );
        }
        let senders: Vec<SenderRow> = rows
            .iter()
            .map(|(l, r)| (*l, r.samples, r.units, &r.sum, r.sender_units, &r.senders))
            .collect();
        self.sender_table(out, &senders);
        let roles: Vec<(&str, u64, &PipeStats)> =
            rows.iter().map(|(l, r)| (*l, r.units, &r.sum)).collect();
        self.roles_table(out, &roles);
    }

    /// The roles in each label's streamed kernels, summed over its units ([`RoleTotals`]): each
    /// role's pushing a word and its shares of the units' pipe (first grant to last push) spent
    /// pushing, draining, waiting on its stream and retiring batches. A role's pushing a word at
    /// or under [`PUSH_BOUND_CYCLES_A_WORD`] (marked `*`) runs at the core's own rate: its feed
    /// binds it. Far above, its pushes stalled behind a busy unit or a semaphore.
    fn roles_table(&self, out: &mut String, rows: &[(&str, u64, &PipeStats)]) {
        if rows.iter().all(|(_, _, m)| !m.roles.any()) {
            return;
        }
        let _ = writeln!(
            out,
            "\nThe roles in the streamed kernels (`Detail::Pipeline`, summed over units): each \
             role's cycles a pushed word (`*` at or under {PUSH_BOUND_CYCLES_A_WORD}: its feed \
             binds) and its shares of the pipe pushing, draining, waiting on its stream and \
             retiring batches.\n\n\
             | label | pipe us a unit | T0 c/w | T0 push | T0 drain | T0 wait | T0 retire | \
             T1 c/w | T1 push | T1 drain | T1 retire | T2 c/w | T2 push | T2 drain | T2 wait | \
             T2 retire |\n|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"
        );
        let share = |part: u64, whole: u64| 100.0 * part as f64 / whole.max(1) as f64;
        for (label, units, m) in rows.iter().filter(|(_, _, m)| m.roles.any()) {
            let r = &m.roles;
            let cw = |t: usize| match r.cycles_a_word(t) {
                Some(c) if c <= PUSH_BOUND_CYCLES_A_WORD => format!("{c:.2}*"),
                Some(c) => format!("{c:.2}"),
                None => "-".to_string(),
            };
            let mut line = format!(
                "| {label} | {:.1} |",
                self.us(m.pipe) / (*units).max(1) as f64
            );
            for t in 0..3 {
                let _ = write!(
                    line,
                    " {} | {:.0}% | {:.0}% |",
                    cw(t),
                    share(r.push[t], m.pipe),
                    share(r.drain[t], m.pipe)
                );
                if t != 1 {
                    let _ = write!(line, " {:.0}% |", share(r.wait[t], m.pipe));
                }
                let _ = write!(line, " {:.0}% |", share(r.retire[t], m.pipe));
            }
            let _ = writeln!(out, "{line}");
        }
    }

    /// [`Detail::Pipeline`]'s units that send strips on (`tile_op::multicast`), and every unit's NC
    /// ([`NcStats`]), by label: the mean sender's B and NC, and the mean other unit's B credit waits
    /// and NC, each as a share of the mean unit's work.
    fn sender_table(&self, out: &mut String, rows: &[SenderRow]) {
        if rows.iter().all(|r| r.3.nc.records == 0 && r.4 == 0) {
            return;
        }
        let lost: u64 = rows.iter().map(|r| r.3.nc.lost).sum();
        let _ = writeln!(
            out,
            "\nSenders and NC by label (`Detail::Pipeline`, NC's entry log): the mean sender's (`s`) and \
             the mean other unit's (`r`) times as shares of that unit's work. B: gather (its strip's \
             reads issued), ring (waiting for a transfer half), credit wait (for strips). NC: transfer \
             wait (for B's strip), credit wait (for readers' frees), multicast and settle (its \
             requests and acknowledgements), ready (raising and copying the ready word), output wait \
             (for its own T2), write, idle (between its lists). NC records lost: {lost}.\n\n\
             | label | senders | s work us | s strips | s B gather | s B ring | s B credit wait | \
             s NC transfer wait | s NC credit wait | s NC multicast | s NC settle | s NC ready | \
             s NC output wait | s NC write | s NC idle | r work us | r B credit wait | \
             r NC output wait | r NC write | r NC idle |\n\
             |---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"
        );
        let share = |part: u64, whole: u64| 100.0 * part as f64 / whole.max(1) as f64;
        for &(label, samples, units, all, n, s) in rows {
            let mut r = *all;
            // The others: every unit less the senders.
            for (a, b) in [
                (&mut r.work, s.work),
                (&mut r.credit_wait, s.credit_wait),
                (&mut r.nc.output_wait, s.nc.output_wait),
                (&mut r.nc.write, s.nc.write),
                (&mut r.nc.idle, s.nc.idle),
            ] {
                *a = a.saturating_sub(b);
            }
            let others = units.saturating_sub(n);
            let (sn, rn) = (n.max(1) as f64, others.max(1) as f64);
            let nc = &s.nc;
            let _ = writeln!(
                out,
                "| {label} | {:.1} | {:.1} | {:.1} | {:.0}% | {:.0}% | {:.0}% | {:.0}% | {:.0}% | \
                 {:.0}% | {:.0}% | {:.0}% | {:.0}% | {:.0}% | {:.0}% | {:.1} | {:.0}% | {:.0}% | \
                 {:.0}% | {:.0}% |",
                n as f64 / samples.max(1) as f64,
                self.us(s.work) / sn,
                nc.strips.max(s.sent) as f64 / sn,
                share(s.gather, s.work),
                share(s.transfer_ring, s.work),
                share(s.credit_wait, s.work),
                share(nc.transfer_wait, s.work),
                share(nc.credit_wait, s.work),
                share(nc.multicast, s.work),
                share(nc.settle, s.work),
                share(nc.credit + nc.copy, s.work),
                share(nc.output_wait, s.work),
                share(nc.write, s.work),
                share(nc.idle, s.work),
                self.us(r.work) / rn,
                share(r.credit_wait, r.work),
                share(r.nc.output_wait, r.work),
                share(r.nc.write, r.work),
                share(r.nc.idle, r.work),
            );
        }
    }

    /// [`Detail::Pipeline`]: every trace op's units from the first replay that stamped it, one line
    /// a unit, tab-separated: whether it sent strips, B's sent batches and their times, and its NC's
    /// times ([`NcStats`]), in microseconds, with the unit's work on the op.
    pub fn nc_tsv(&self, name: &dyn Fn(u64) -> String) -> String {
        let mut out = String::from(
            "source\tindex\tlabel\twhat\tunit\tsender\twork_us\tbatches\tsent\tgather_us\t\
             transfer_ring_us\ttransfer_land_us\tcredit_wait_us\tcredit_us\tstarve_us\tkernel_us\t\
             nc_records\tnc_lost\tnc_strips\tnc_outputs\tnc_transfer_wait_us\tnc_transfer_pop_us\t\
             nc_credit_wait_us\tnc_multicast_us\tnc_settle_us\tnc_credit_us\tnc_copy_us\t\
             nc_output_wait_us\tnc_output_pop_us\tnc_write_us\tnc_other_us\tnc_idle_us\n",
        );
        for (&id, t) in &self.traces {
            let source = name(id);
            for (i, (o, units)) in t.ops.iter().zip(&t.pipe_batches).enumerate() {
                for (u, since, arrive, batches, nc) in units {
                    let p = PipeStats::of(*since, *arrive, batches).with_nc(*nc);
                    let _ = write!(
                        out,
                        "{source}\t{i}\t{}\t{}\t{u}\t{}\t{:.3}\t{}\t{}",
                        o.label,
                        o.what,
                        u8::from(p.sender()),
                        self.us(p.work),
                        p.batches,
                        p.sent,
                    );
                    for c in [
                        p.gather,
                        p.transfer_ring,
                        p.transfer_land,
                        p.credit_wait,
                        p.credit,
                        p.starve,
                        p.kernel,
                    ] {
                        let _ = write!(out, "\t{:.3}", self.us(c));
                    }
                    let _ = write!(
                        out,
                        "\t{}\t{}\t{}\t{}",
                        nc.records, nc.lost, nc.strips, nc.outputs
                    );
                    for c in [
                        nc.transfer_wait,
                        nc.transfer_pop,
                        nc.credit_wait,
                        nc.multicast,
                        nc.settle,
                        nc.credit,
                        nc.copy,
                        nc.output_wait,
                        nc.output_pop,
                        nc.write,
                        nc.other,
                        nc.idle,
                    ] {
                        let _ = write!(out, "\t{:.3}", self.us(c));
                    }
                    out.push('\n');
                }
            }
        }
        out
    }

    /// [`Detail::Pipeline`]: every trace op's streamed batches from the first replay that stamped
    /// it, one line a batch on each unit, tab-separated: each step's time in microseconds from the
    /// unit's previous barrier's release ([`Batch`]), and the unit's work on the op.
    pub fn pipeline_tsv(&self, name: &dyn Fn(u64) -> String) -> String {
        let mut out = String::from(
            "source\tindex\tlabel\twhat\tunit\tbatch\twork_us\treserve_us\tgranted_us\tissued_us\t\
             landed_us\tt0_wait_us\tt0_ready_us\tt0_pop_us\tt2_wait_us\tt2_reserved_us\tt2_push_us\t\
             transfer_reserve_us\ttransfer_granted_us\ttransfer_push_us\ttransfer_landed_us\t\
             credit_wait_us\tcredit_us",
        );
        // The run's role totals, on its last batch's line (`RoleTotals`), zero on the others.
        for t in 0..3 {
            for what in ["push_us", "drain_us", "words", "wait_us", "retire_us"] {
                let _ = write!(out, "\tt{t}_{what}");
            }
        }
        out.push('\n');
        for (&id, t) in &self.traces {
            let source = name(id);
            for (i, (o, units)) in t.ops.iter().zip(&t.pipe_batches).enumerate() {
                for (u, since, arrive, batches, _) in units {
                    let at = |c: u64| self.us(c) - self.us(*since);
                    for (b, x) in batches.iter().enumerate() {
                        let _ = write!(
                            out,
                            "{source}\t{i}\t{}\t{}\t{u}\t{b}\t{:.3}",
                            o.label,
                            o.what,
                            self.us(arrive.saturating_sub(*since)),
                        );
                        for c in [x.reserve, x.granted, x.issued, x.landed]
                            .into_iter()
                            .chain(x.t0)
                            .chain(x.t2)
                        {
                            let _ = write!(out, "\t{:.3}", at(c));
                        }
                        for c in x.transfer {
                            let _ = write!(out, "\t{:.3}", if x.sent() { at(c) } else { 0.0 });
                        }
                        let _ = write!(
                            out,
                            "\t{:.3}\t{:.3}",
                            self.us(x.credit_wait),
                            self.us(x.credit)
                        );
                        let r = &x.roles;
                        for t in 0..3 {
                            let _ = write!(
                                out,
                                "\t{:.3}\t{:.3}\t{}\t{:.3}\t{:.3}",
                                self.us(r.push[t]),
                                self.us(r.drain[t]),
                                r.words[t],
                                self.us(r.wait[t]),
                                self.us(r.retire[t])
                            );
                        }
                        out.push('\n');
                    }
                }
            }
        }
        out
    }
}
