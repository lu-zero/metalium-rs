//! The analysis on captures made by hand and at random.

mod analysis;
mod checks;
mod prune;

use super::*;

use std::collections::BTreeSet;

use tt_isa::dm::op;

use crate::trace::Capture;

use crate::trace::{OpRecord, UnitCapture};

/// The probes are process-wide and every analysis reads them: the test that sets them holds
/// this alone, every other test here holds it shared (in parallel, one test's probe made
/// another's credit word the session's: `every_credit_word_is_owned`, CI 2026-12-05).
static PROBES: std::sync::RwLock<()> = std::sync::RwLock::new(());

fn probes_read() -> std::sync::RwLockReadGuard<'static, ()> {
    PROBES.read().unwrap_or_else(|e| e.into_inner())
}

/// The units' coordinates: unit `u` at `(u + 1, 2)`.
fn coords(n: usize) -> Vec<(u8, u8)> {
    (0..n).map(|u| (u as u8 + 1, 2)).collect()
}

/// A capture of `ops` (per op, per unit, the unit's entries; none where it sat the op out) on
/// `n` units, laid out as a capture lays them out: a unit that sat ops out waits for the latest
/// barrier before its next op and at the end, each op ends in an arrival on every unit it ran
/// on, the targets cumulative.
fn capture(n: usize, ops: &[Vec<Option<Vec<[u32; 8]>>>]) -> Capture {
    let mut units: Vec<UnitCapture> = (0..n).map(|_| UnitCapture::default()).collect();
    let mut records = Vec::new();
    let mut target = 0u32;
    let mut seen = vec![0u32; n];
    let barrier =
        |t: u32, wait: bool, stands: u32| [op::BARRIER, t, 1, 2, wait as u32, stands, 1, 0];
    for (k, per) in ops.iter().enumerate() {
        let ran: Vec<usize> = (0..n)
            .filter(|&u| per.get(u).is_some_and(Option::is_some))
            .collect();
        let starts: Vec<usize> = units.iter().map(|u| u.stream.len()).collect();
        for &u in &ran {
            if seen[u] != k as u32 {
                units[u]
                    .stream
                    .push(barrier(target, true, k as u32 - seen[u]));
            }
            units[u].stream.extend(per[u].clone().unwrap());
        }
        target += ran.len() as u32;
        for &u in &ran {
            units[u].stream.push(barrier(target, false, 0));
            seen[u] = k as u32 + 1;
        }
        records.push(OpRecord {
            what: "w",
            label: "l",
            section: "",
            sections_crossed: 0,
            entries: units
                .iter()
                .zip(starts)
                .map(|(u, s)| s..u.stream.len())
                .collect(),
            barrier: true,
            stamps: [0; crate::profile_mode::DETAILS],
            stamps_over: [0; crate::profile_mode::DETAILS],
            bytes: Default::default(),
            unit_bytes: Vec::new(),
            ahead: Vec::new(),
            ahead_waits: Vec::new(),
            l1_top: 0,
            l1_need: 0,
            shape: 0,
            allocs: 0,
            writes_unread: Vec::new(),
            desc: std::sync::Arc::new(crate::graph::OpDesc::test()),
            cost: Default::default(),
            programs: Vec::new(),
            distinct: [0; 2],
            reuse: Default::default(),
            traffic: Default::default(),
            made_by: Vec::new(),
            products: Vec::new(),
        });
    }
    let total = ops.len() as u32;
    for (u, uc) in units.iter_mut().enumerate() {
        if !uc.stream.is_empty() && seen[u] != total {
            uc.stream.push(barrier(target, true, total - seen[u]));
        }
    }
    Capture {
        epoch: 0,
        serial: 0,
        barriers_base: 0,
        barriers: target,
        barrier_ops: total,
        units,
        freed: Vec::new(),
        ops: records,
        failed: None,
        measured: Default::default(),
        scattered: false,
        crowded: false,
        weight_anchor: None,
        weight_units: 0,
        unit_anchors: Vec::new(),
        written: Vec::new(),
        region_base: None,
        applied: None,
        plan_mismatch: None,
        planned: false,
        plan_pass: false,
        plan_key: None,
        discard_if_planned: false,
        index: Default::default(),
        reuse: false,
        pooled: Vec::new(),
        pool: Default::default(),
        within: false,
    }
}

fn read(at: u32) -> [u32; 8] {
    [op::READ, 0, 0, at, 0x1000, 64, 0, 0]
}
fn write(at: u32) -> [u32; 8] {
    [op::WRITE, 0, 0, at, 0x1000, 64, 0, 0]
}
fn local() -> [u32; 8] {
    [op::LAUNCH, 1, 0, 0, 0, 0, 0, 0]
}

fn l1(op: u32, unit: u8, at: u32) -> [u32; 8] {
    [op, u32::from(unit) + 1, 2, at, 0x1000, 64, 0, 0]
}

/// The classes of a capture of two or three ops.
fn classes(n: usize, ops: &[Vec<Option<Vec<[u32; 8]>>>]) -> Vec<Class> {
    analyse(&capture(n, ops), &coords(n), &BTreeSet::new()).classes
}

/// Each unit's barrier entries: `(target, wait, stands for)`.
fn barriers_of(c: &Capture, u: usize) -> Vec<(u32, bool, u32)> {
    c.units[u]
        .stream
        .iter()
        .filter(|e| e[0] == op::BARRIER)
        .map(|e| (e[1], e[4] == 1, e[tt_isa::dm::BARRIER_STANDS_FOR]))
        .collect()
}

/// A random capture on `n` units for the reference comparison: each op on a random set of
/// units, each running GDDR reads and writes on four channels, reads, writes and credits of
/// its peers' L1, local entries, now and then a move that cannot be placed or a `PAIR_CALL`
/// (its two sections GDDR moves, the calls out of stream order on some units), and some ops
/// declaring a tensor their moves may or may not reach.
fn random_capture(seed: u64, n: usize, ops: usize) -> Capture {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut next = move |m: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % m.max(1)
    };
    let gddr = |op: u32, ch: u64, at: u64, len: u64| {
        [
            op,
            ch as u32,
            0,
            (64 * at) as u32,
            0x1000,
            (64 * len) as u32,
            0,
            0,
        ]
    };
    let mut plan: Vec<Vec<Option<Vec<[u32; 8]>>>> = Vec::new();
    for _ in 0..ops {
        let mut per = Vec::new();
        let mut any = false;
        for u in 0..n {
            let runs = next(3) != 0 || (!any && u + 1 == n);
            if !runs {
                per.push(None);
                continue;
            }
            any = true;
            let mut e = Vec::new();
            for _ in 0..next(6) {
                let peer = next(n as u64) as u8;
                e.push(match next(20) {
                    0..=4 => gddr(op::READ, next(4), next(48), 1 + next(4)),
                    5..=8 => gddr(op::WRITE, next(4), next(48), 1 + next(4)),
                    9..=10 => l1(op::READ_L1, peer, 0x2_0000 + 64 * next(16) as u32),
                    11..=12 => l1(op::WRITE_L1, peer, 0x2_0000 + 64 * next(16) as u32),
                    13 => [op::CREDIT, u32::from(peer) + 1, 2, 0x1_0000, 1, 0, 0, 0],
                    14 => [0xEE, 0, 0, 0, 0, 0, 0, 0],
                    15..=16 => [op::PAIR_CALL, 0, 0, 0, 0, 0, 0, 0],
                    _ => local(),
                });
            }
            per.push(Some(e));
        }
        plan.push(per);
    }
    let mut c = capture(n, &plan);
    for (u, uc) in c.units.iter_mut().enumerate() {
        let mut calls: Vec<usize> = (0..uc.stream.len())
            .filter(|&i| uc.stream[i][0] == op::PAIR_CALL)
            .collect();
        if u % 2 == 1 {
            calls.reverse();
        }
        uc.pending_sections = (0..2 * calls.len())
            .map(|_| {
                (0..1 + next(3))
                    .map(|_| {
                        let kind = if next(2) == 0 { op::READ } else { op::WRITE };
                        gddr(kind, next(4), next(48), 1 + next(4))
                    })
                    .collect()
            })
            .collect();
        uc.pair_calls = calls;
    }
    for (k, rec) in c.ops.iter_mut().enumerate() {
        if next(4) == 0 {
            let id = crate::graph::TensorId::of(&crate::tensor::Slots::with_serial(k as u64));
            let declared = crate::graph::Declared {
                id,
                gddr: vec![(next(4) as u8, 64 * next(48), 64 * (1 + next(4)))],
            };
            let mut desc = crate::graph::OpDesc::test();
            desc.reads.push(declared);
            rec.desc = std::sync::Arc::new(desc);
        }
    }
    c
}

/// [`analyse`] against [`reference::analyse`], the analysis before it was made cheaper, on
/// `c`: every field the same, each op's dependencies whole.
fn same_as_reference(c: &Capture, n: usize, what: &str) {
    let at = coords(n);
    let a = analyse(c, &at, &BTreeSet::new());
    let r = reference::analyse(c, &at, &BTreeSet::new());
    assert_eq!(a.ops, r.ops, "{what}: ops");
    for (k, deps) in r.deps.iter().enumerate() {
        assert_eq!(&a.deps_of(k), deps, "{what}: op {k}'s dependencies");
    }
    assert_eq!(a.classes, r.classes, "{what}: classes");
    assert_eq!(a.unknown, r.unknown, "{what}: unknown moves");
    assert_eq!(a.unseen, r.unseen, "{what}: unseen tensors");
    assert_eq!(a.unread, r.unread, "{what}: unread writes");
}
