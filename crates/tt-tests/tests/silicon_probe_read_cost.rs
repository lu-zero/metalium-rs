//! What one read costs RISCV B, on one unit and on every unit at once, and what it could cost
//! (`docs/learnings/performance-log.md`, "What one read costs the mover").
//!
//! `cargo xtask bench --release --device 0 --filter silicon_probe_read_cost`
//!
//! - **shipped**: `SELECT_ROWS` (64-byte face rows) and `GATHER_INDEXED` (1,088-byte BFP8 tiles)
//!   through the shipped mover, as lists of records.
//! - **bound**: the same sizes from `read_loop_b`, which replays a table of requests the host made
//!   and checked with `DramMove::new` (`tt_tests::read_loop`, gated on ttsim by `step386`): scattered
//!   addresses, and a selection's own list of neighbouring tiles. No record, no check on the card: about 100 cycles a read on
//!   one unit (perf-log, 2026-10-13). On every unit it says whether the card's GDDR can serve
//!   reads that fast. If it cannot, a cheaper loop in the mover is worth only what this shows.
//!
//! - **banded**: an elementwise operand's tiles `k` a read from one channel (stage 2's P1), against a
//!   tile a read.
//!
//! Single face-row `READ` entries, the row-gather path, are `step357_face_row_issue`'s (one unit and
//! all). Every run's landed bytes are compared, and each half has a control that must not match.

#![cfg(feature = "silicon")]

use std::time::Instant;

use tt_isa::dm::{self, op};
use tt_isa::noc::niu::DramRequest;
use tt_isa::noc::read_loop as rl;
use tt_isa::noc::{Noc0, NocCoord};
use tt_kernels::dm::DataMover;
use tt_tests::backend::{device_index, tensix_grid};
use tt_tests::bench::{on_card, report, Conditions, Stats};
use tt_tests::harness::{tensix_tile, tile, Dev};
use tt_tests::read_cost::{
    as_a_select, band, holds, indexed, scattered, select, Entry, Placed, Table, Work, BANDS, BFP8,
    FACE_ROW, IDX, L1,
};
use tt_tests::read_loop::{finished, go, hold, load, repetitions, set_passes, sum, wait, Run};

const CAPS: [u32; 2] = [8, 32];
const SAMPLES: usize = 5;

struct Card {
    data: Placed,
    tiles: Vec<NocCoord<Noc0>>,
    c: Conditions,
}

impl std::ops::Deref for Card {
    type Target = Placed;
    fn deref(&self) -> &Placed {
        &self.data
    }
}

impl Card {
    fn open(d: &mut Dev<'_>) -> Card {
        let data = Placed::write(d);
        let c = Conditions::measure(d, device_index(), tensix_tile());
        c.print();
        let coords: Vec<NocCoord<Noc0>> = tensix_grid(d).tiles::<Noc0>().collect();
        let tiles = coords.iter().map(|t| tile(d, t.x(), t.y())).collect();
        Card { data, tiles, c }
    }

    /// Units counts to run: one, a channel's worth, a quarter of the card, all of it.
    fn units(&self) -> [usize; 4] {
        [1, 8, 32, self.tiles.len()]
    }

    /// What the card's GDDR can move at all, GB/s: four bytes a transfer a channel.
    fn peak(&self) -> f64 {
        let (mts, channels) = (self.c.gddr_mts, self.c.gddr_channels);
        mts.unwrap() as f64 * channels.unwrap() as f64 * 4.0 / 1e3
    }

    /// Report cycles a read a unit, timed by the host from the units' start to the last one's end,
    /// and return the card's rate. A rate above the card's own peak ends the run: the units did
    /// not read together, or the clock is wrong (run 1797726411 reported 2,048 GB/s so).
    fn say(&self, what: &str, units: usize, len: u32, cap: u32, cycles: &[f64]) -> f64 {
        let s = Stats::of(cycles.iter().copied());
        let rate = units as f64 * len as f64 / s.median * self.c.counter_mhz / 1e3;
        println!(
            "MEASURE read cost: {what}, {units} units, cap {cap}: {rate:.1} GB/s over the card"
        );
        report(
            &format!("read cost: {what}, {len} B, {units} units, cap {cap}: cycles a read"),
            "cycles",
            "host",
            s,
        );
        assert!(
            rate <= self.peak(),
            "{what}, {len} B, {units} units: {rate:.0} GB/s is more than the card's {:.0}",
            self.peak()
        );
        rate
    }
}

#[test]
#[ignore = "benchmark"]
fn shipped_records() {
    on_card(|d| {
        let card = Card::open(d);
        let mut movers: Vec<DataMover<Noc0>> = card
            .tiles
            .iter()
            .map(|&t| {
                DataMover::start(d, &card.w, t, &card.dram, tt_firmware_images::DM_B.1).unwrap()
            })
            .collect();
        // Every unit's list behind one barrier, so they read together; the host's time from the last
        // list submitted to the last seen done.
        let together = |d: &mut Dev<'_>, m: &mut [DataMover<Noc0>], lists: &[Vec<Entry>]| {
            let at = card.tiles[0];
            d.write32(&card.w, at, dm::BARRIER_COUNTER, 0).unwrap();
            let barrier = [
                op::BARRIER,
                lists.len() as u32,
                at.x() as u32,
                at.y() as u32,
                0,
                0,
                0,
                0,
            ];
            let mut t0 = Instant::now();
            for (m, list) in m.iter_mut().zip(lists) {
                let list: Vec<Entry> = std::iter::once(barrier)
                    .chain(list.iter().copied())
                    .collect();
                t0 = Instant::now();
                m.submit_list(d, &card.w, &list).unwrap();
            }
            for m in &m[..lists.len()] {
                m.wait(d, &card.w).unwrap();
            }
            t0.elapsed().as_secs_f64() * 1e6
        };
        let index = |d: &mut Dev<'_>, unit: usize, work: &Work| {
            for &(at, v) in &work.index {
                d.write32(&card.w, card.tiles[unit], at as u64, v).unwrap();
            }
        };
        type Make = fn(&Placed, usize) -> Work;
        let paths: [(&str, u32, Make); 2] = [
            ("SELECT_ROWS", FACE_ROW, select),
            ("GATHER_INDEXED", BFP8, indexed),
        ];
        for (name, len, make) in paths {
            let works: Vec<Work> = (0..card.tiles.len()).map(|u| make(&card, u)).collect();
            for (u, work) in works.iter().enumerate() {
                index(d, u, work);
            }
            for cap in CAPS {
                for units in card.units() {
                    let lists: Vec<Vec<Entry>> =
                        works[..units].iter().map(|w| w.list.clone()).collect();
                    let idle = vec![vec![[op::WAIT, 0, 0, 0, 0, 0, 0, 0]]; units];
                    for m in &movers[..units] {
                        m.set_in_flight_cap(d, &card.w, cap).unwrap();
                    }
                    together(d, &mut movers, &lists);
                    let mut cycles = Vec::new();
                    for _ in 0..SAMPLES {
                        // The last record's bytes gone, so each run has to land its own.
                        for u in 0..units {
                            d.l1_write(
                                &card.w,
                                card.tiles[u],
                                L1 as u64,
                                &vec![0xA5u8; (IDX - L1) as usize],
                            )
                            .unwrap();
                        }
                        let empty = together(d, &mut movers, &idle);
                        let us = together(d, &mut movers, &lists) - empty;
                        cycles.push(us * card.c.counter_mhz / works[0].reads as f64);
                        for (u, work) in works[..units].iter().enumerate() {
                            assert!(
                                holds(d, &card, card.tiles[u], work),
                                "{name}: unit {u} read other bytes"
                            );
                        }
                    }
                    card.say(name, units, len, cap, &cycles);
                }
            }
            // The control: one index of unit 0 changed, and its bytes must not be the expected ones.
            let (at, v) = *works[0].index.last().unwrap();
            d.write32(&card.w, card.tiles[0], at as u64, v ^ 1).unwrap();
            together(d, &mut movers, &[works[0].list.clone()]);
            assert!(
                !holds(d, &card, card.tiles[0], &works[0]),
                "{name}: a changed index was not caught"
            );
        }
        for m in movers {
            m.set_in_flight_cap(d, &card.w, dm::TILE_IN_FLIGHT_CAP)
                .unwrap();
            m.stop(d, &card.w).unwrap();
        }
    });
}

/// What an elementwise operand's reads cost B when `k` tiles lie together in one channel and one
/// read brings them (`read_cost::band`; the audit's channel bands, stage 2's probe P1), against a
/// tile a read: cycles a tile a unit, host-timed from the units' common start, on 1, 8, 32 and every
/// unit at the shipped in-flight cap. Every run's bytes are checked; a read from another channel is not
/// them.
#[test]
#[ignore = "benchmark"]
fn banded_reads() {
    on_card(|d| {
        let card = Card::open(d);
        let mut movers: Vec<DataMover<Noc0>> = card
            .tiles
            .iter()
            .map(|&t| {
                DataMover::start(d, &card.w, t, &card.dram, tt_firmware_images::DM_B.1).unwrap()
            })
            .collect();
        let together = |d: &mut Dev<'_>, m: &mut [DataMover<Noc0>], lists: &[Vec<Entry>]| {
            let at = card.tiles[0];
            d.write32(&card.w, at, dm::BARRIER_COUNTER, 0).unwrap();
            let barrier = [
                op::BARRIER,
                lists.len() as u32,
                at.x() as u32,
                at.y() as u32,
                0,
                0,
                0,
                0,
            ];
            let mut t0 = Instant::now();
            for (m, list) in m.iter_mut().zip(lists) {
                let list: Vec<Entry> = std::iter::once(barrier)
                    .chain(list.iter().copied())
                    .collect();
                t0 = Instant::now();
                m.submit_list(d, &card.w, &list).unwrap();
            }
            for m in &m[..lists.len()] {
                m.wait(d, &card.w).unwrap();
            }
            t0.elapsed().as_secs_f64() * 1e6
        };
        let cap = dm::TILE_IN_FLIGHT_CAP;
        for m in &movers {
            m.set_in_flight_cap(d, &card.w, cap).unwrap();
        }
        for (name, k, slot, tiles) in BANDS {
            let works: Vec<Work> = (0..card.tiles.len())
                .map(|u| band(&card, u, k, slot, tiles))
                .collect();
            for units in card.units() {
                let lists: Vec<Vec<Entry>> =
                    works[..units].iter().map(|w| w.list.clone()).collect();
                let idle = vec![vec![[op::WAIT, 0, 0, 0, 0, 0, 0, 0]]; units];
                together(d, &mut movers, &lists);
                let mut cycles = Vec::new();
                for _ in 0..SAMPLES {
                    for u in 0..units {
                        d.l1_write(
                            &card.w,
                            card.tiles[u],
                            L1 as u64,
                            &vec![0xA5u8; (tiles * slot) as usize],
                        )
                        .unwrap();
                    }
                    let empty = together(d, &mut movers, &idle);
                    let us = together(d, &mut movers, &lists) - empty;
                    // Cycles a read: `say` turns them into the card's rate at `k` slots a read.
                    cycles.push(us * card.c.counter_mhz / (works[0].reads / k) as f64);
                    for (u, work) in works[..units].iter().enumerate() {
                        assert!(
                            holds(d, &card, card.tiles[u], work),
                            "{name}: unit {u} read other bytes"
                        );
                    }
                }
                card.say(&format!("banded, {name}"), units, k * slot, cap, &cycles);
                let s = Stats::of(cycles.iter().map(|c| c / k as f64));
                report(
                    &format!("read cost: banded, {name}, {units} units: cycles a tile"),
                    "cycles",
                    "host",
                    s,
                );
            }
            // The control: unit 0's every pass's first read from the next channel over.
            let mut wrong = works[0].list.clone();
            let bands = (tiles / k) as usize;
            for e in wrong.iter_mut().step_by(bands) {
                let c = card
                    .dram
                    .channels()
                    .position(|ch| ch.index() as u32 == e[1])
                    .unwrap();
                e[1] = card.dram.channels().nth((c + 1) % 8).unwrap().index() as u32;
            }
            together(d, &mut movers, &[wrong]);
            assert!(
                !holds(d, &card, card.tiles[0], &works[0]),
                "{name}: a read from another channel was not caught"
            );
        }
        for m in movers {
            m.stop(d, &card.w).unwrap();
        }
    });
}

/// Passes over a table in one repetition, first: ~150 ms a run of 512 reads at 100 cycles.
const PASSES: u32 = 2048;
/// And at most: a repetition's cycles still fit the tile's 32-bit count at 400 a read.
const PASSES_MAX: u32 = 16_384;
const BOUND_SAMPLES: u32 = 3;

/// What the bare loop measured: cycles a read a unit.
struct Bound {
    /// From before the first unit starts to after the last ends: every read counted, so never under
    /// the true cost of all units together.
    whole: Vec<f64>,
    /// By each unit's own clock over its own timed half: too low when its neighbours had not started
    /// or had finished.
    inside: Vec<f64>,
    /// How much of the time went by while units were still starting.
    starting: f64,
    landed: bool,
}

fn bare_loop(
    d: &mut Dev<'_>,
    card: &Card,
    tables: &[Table],
    requests0: &[DramRequest],
    cap: u32,
) -> Bound {
    let tiles = &card.tiles[..tables.len()];
    let count = requests0.len() as f64;
    for (u, (requests, window)) in tables.iter().enumerate() {
        assert_eq!(requests.len(), requests0.len(), "units read alike");
        let run = Run {
            requests: if u == 0 { requests0 } else { requests },
            window: L1..L1 + window.len() as u32,
            passes: PASSES,
            reps: 1,
            cap,
        };
        load(d, &card.w, tiles[u], &run);
    }
    let mut out = Bound {
        whole: Vec::new(),
        inside: Vec::new(),
        starting: 0.0,
        landed: true,
    };
    let (mut passes, mut seq) = (PASSES, 0);
    while out.whole.len() < BOUND_SAMPLES as usize {
        seq += 1;
        let t0 = Instant::now();
        for &t in tiles {
            go(d, &card.w, t, seq);
        }
        let started = t0.elapsed().as_secs_f64();
        let overlap = !finished(d, &card.w, tiles[0], seq);
        for (u, &t) in tiles.iter().enumerate() {
            wait(d, &card.w, t, seq).unwrap_or_else(|e| panic!("unit {u} refused its run: {e:#x}"));
        }
        let whole = t0.elapsed().as_secs_f64();
        out.starting = started / whole;
        // Longer runs until the starts are lost in them.
        if (out.starting > 0.02 || !overlap) && passes < PASSES_MAX {
            passes *= 2;
            for &t in tiles {
                set_passes(d, &card.w, t, passes);
            }
            (out.whole, out.inside) = (Vec::new(), Vec::new());
            continue;
        }
        assert!(
            overlap,
            "the first unit had finished before the last started"
        );
        // The untimed repetition's reads count: they are in the host's time too.
        let reads = count * passes as f64;
        out.whole
            .push(whole * 1e6 * card.c.counter_mhz / (2.0 * reads));
        for (&t, (_, window)) in tiles.iter().zip(tables) {
            let (cycles, landed) = repetitions(d, &card.w, t, 1)[0];
            out.inside.push(cycles as f64 / reads);
            out.landed &= landed == sum(window);
        }
    }
    for (&t, (_, window)) in tiles.iter().zip(tables) {
        let mut back = vec![0u8; window.len()];
        d.l1_read(&card.w, t, L1 as u64, &mut back).unwrap();
        out.landed &= back == *window;
        hold(d, &card.w, t);
    }
    out
}

#[test]
#[ignore = "benchmark"]
fn bound_by_a_bare_loop() {
    on_card(|d| {
        let card = Card::open(d);
        let each = |make: &dyn Fn(NocCoord<Noc0>, usize) -> Table| -> Vec<Table> {
            let tiles = card.tiles.iter().enumerate();
            tiles.map(|(u, &t)| make(t, u)).collect()
        };
        // Tiles come last: their rate on every unit is known (~450-487 GB/s), so they are the
        // check that the method sees the memory's limit at all.
        let arms: [(&str, u32, Vec<Table>); 3] = [
            (
                "bare loop, a select's reads",
                FACE_ROW,
                each(&|t, u| as_a_select(&card, t, u)),
            ),
            (
                "bare loop, scattered",
                FACE_ROW,
                each(&|t, u| scattered(&card, t, u, FACE_ROW, rl::TABLE_MAX)),
            ),
            (
                "bare loop, scattered",
                BFP8,
                each(&|t, u| scattered(&card, t, u, BFP8, 216)),
            ),
        ];
        // The control first, on one unit: its last request swapped for another unit's is caught.
        for (name, len, tables) in &arms {
            let mut wrong = tables[0].0.clone();
            let last = wrong.last_mut().unwrap();
            let other = tables[1].0.last().unwrap();
            (last.targ, last.targ_hi) = (other.targ, other.targ_hi);
            assert!(
                !bare_loop(d, &card, &tables[..1], &wrong, 8).landed,
                "{name}, {len} B: a read aimed elsewhere was not caught"
            );
        }
        // Units grow at the default cap before the cap does; the first failure ends the test.
        let mut known = Vec::new();
        for cap in CAPS {
            for units in card.units() {
                for (name, len, tables) in &arms {
                    let got = bare_loop(d, &card, &tables[..units], &tables[0].0, cap);
                    assert!(
                        got.landed,
                        "{name}, {len} B, {units} units, cap {cap}: other bytes"
                    );
                    let rate = card.say(name, units, *len, cap, &got.whole);
                    println!(
                        "MEASURE read cost: {name}, {len} B, {units} units, cap {cap}: by the units' own \
                         clocks {:.1} cycles (a lower bound); {:.1}% of the time spent starting",
                        Stats::of(got.inside.iter().copied()).median,
                        100.0 * got.starting
                    );
                    if (units, *len) == (card.tiles.len(), BFP8) {
                        known.push(rate);
                    }
                }
            }
        }
        assert!(
            known.iter().any(|&r| r >= 400.0),
            "tiles on every unit reached {known:.0?} GB/s, not the ~487 this card reads at: the \
             all-unit figures above are not the memory's limit"
        );
    });
}
