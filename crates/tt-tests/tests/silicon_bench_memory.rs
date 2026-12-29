//! Memory throughput: what the data mover gets out of GDDR6, device-timed.
//!
//! `cargo xtask bench --feature profile --filter silicon_bench_memory`: the spans are the mover's
//! own stamps, which only an image built with the `profile` feature carries.
//!
//! Every span is the mover's own `LIST_BEGIN -> LIST_END` (or barrier exit ->
//! `LIST_END`) on its tile's counter: from its first look at the list to every
//! move in it having landed, with none of the host's submit or PCIe polling in
//! it. One tile's mover is held against its NIU's link (or, on one channel,
//! the channel); every tile's together against the card's GDDR6.
//!
//! No tile-to-tile L1 copy: the mover has no op for one (`dm::op`), so the NoC
//! alone cannot be separated from GDDR here yet.

#![cfg(feature = "silicon")]

use std::time::Instant;

use tt_device::tlb::WindowKind;
use tt_device::trace::TraceEvent;
use tt_device::Window;
use tt_isa::dm::{self, op};
use tt_isa::dram::Dram;
use tt_isa::mailbox::{trace as ev, TRACE_BUFFER, TRACE_BUFFER_BYTES};
use tt_isa::noc::niu::{self, Niu};
use tt_isa::noc::{Noc0, NocCoord};
use tt_kernels::dm::{DataMover, WriteNoc};
use tt_tests::backend::{device_index, tensix_grid};
use tt_tests::bench::{
    on_card, pattern, report, report_rate, Conditions, Peak, Stats, StreamRegion, UnitStream, REPS,
};
use tt_tests::harness::{tensix_tile, tile, Dev};

/// L1 the moves land in (or leave from): 256 KiB, clear of the mover's list,
/// scratch and trace chunk below it and the role mailboxes and trace buffer
/// above.
const L1: u32 = 0x2_0000;
const L1_SPAN: u32 = 0x4_0000;
/// Where in each channel the benchmarks' data sits: clear of the low GDDR the
/// sessions use, and far from each channel's top 16 MiB (divergence row 63).
const BASE: u64 = 64 << 20;

const _: () = assert!(
    (L1 + L1_SPAN) as u64 <= TRACE_BUFFER || L1 as u64 >= TRACE_BUFFER + TRACE_BUFFER_BYTES
);
const _: () =
    assert!(L1 as u64 >= dm::TRACE_CHUNK + dm::TRACE_CHUNK_ENTRIES as u64 * dm::ENTRY_BYTES);

type Entry = [u32; 8];

fn entry(kind: u32, ch: u8, port: u32, dram_off: u64, l1: u32, len: u32) -> Entry {
    [kind, ch as u32, port, dram_off as u32, l1, len, 0, 0]
}

/// The cycles between the first `begin` and the last `end` of the mover's
/// events.
fn span(trace: &[TraceEvent], begin: u32, end: u32) -> u64 {
    let at = |want: u32| {
        trace
            .iter()
            .filter(|e| ev::split(e.token) == (ev::MOVER, want))
            .map(|e| e.cycles)
            .collect::<Vec<_>>()
    };
    let (b, e) = (at(begin), at(end));
    let (b, e) = (
        *b.first().expect("no begin event"),
        *e.last().expect("no end event"),
    );
    e.checked_sub(b).expect("end before begin")
}

/// Run `list` on `m` with the timestamper on, and return its events.
fn traced(d: &mut Dev<'_>, w: &Window, m: &mut DataMover<Noc0>, list: &[Entry]) -> Vec<TraceEvent> {
    let t = m.tile();
    d.configure_trace(w, t, TRACE_BUFFER, TRACE_BUFFER_BYTES)
        .unwrap();
    m.submit_list(d, w, list).unwrap();
    m.wait(d, w).unwrap();
    d.read_trace(w, t, TRACE_BUFFER).unwrap()
}

/// One traced run's list span, warm-up first, `REPS` times.
fn list_cycles(d: &mut Dev<'_>, w: &Window, m: &mut DataMover<Noc0>, list: &[Entry]) -> Stats {
    traced(d, w, m, list);
    Stats::of((0..REPS).map(|_| span(&traced(d, w, m, list), ev::LIST_BEGIN, ev::LIST_END) as f64))
}

struct One<'a> {
    d: &'a mut Dev<'static>,
    w: Window,
    w4: Window,
    dram: Dram,
    m: DataMover<Noc0>,
    c: Conditions,
}

/// `BENCH_MOVER=nc`: the single-tile benchmarks run RISCV NC's mover
/// (`dm::Mover::NC`) instead of B's -- the same mover code, on a core whose
/// instruction cache may be smaller.
/// `BENCH_WRITE_NOC=1` routes single-tile writes through NoC #1 (default #0;
/// NC's mover only).
fn bench_mover() -> (dm::Mover, &'static [u8]) {
    match std::env::var("BENCH_MOVER").as_deref() {
        Ok("nc") => (dm::Mover::NC, tt_firmware_images::DM_NC.1),
        _ => (dm::Mover::B, tt_firmware_images::DM_B.1),
    }
}

/// Whether the chosen mover can run a benchmark that writes GDDR: only NC's
/// can (`dm::Mover::permits`), so with B (the default) it is skipped.
fn bench_writes(what: &str) -> bool {
    let can = bench_mover().0 != dm::Mover::B;
    if !can {
        println!("MEASURE skipping {what}: B does not write GDDR; BENCH_MOVER=nc runs it");
    }
    can
}

/// The gate tile's mover, traced, with each channel's first MiB at [`BASE`]
/// holding a known pattern.
fn one_tile(d: &mut Dev<'static>, f: impl FnOnce(&mut One<'_>)) {
    one_tile_on(d, bench_mover(), f);
}

/// [`one_tile`] with `mover`'s image given.
fn one_tile_on(
    d: &mut Dev<'static>,
    mover: (dm::Mover, &'static [u8]),
    f: impl FnOnce(&mut One<'_>),
) {
    let w = d.alloc_window(WindowKind::TwoMib).unwrap();
    let w4 = d.alloc_window(WindowKind::FourGib).unwrap();
    let dram = d.dram_grid(&w).unwrap();
    let t = tensix_tile();
    let c = Conditions::measure(d, device_index(), t);
    c.print();
    let (mover, image) = mover;
    println!("MEASURE mover: {:?}", mover.core);
    let m = DataMover::start_on(d, &w, t, &dram, mover, image).unwrap();
    let write_noc = match std::env::var("BENCH_WRITE_NOC").as_deref() {
        Err(_) | Ok("0") => WriteNoc::Noc0,
        Ok("1") => WriteNoc::Noc1,
        Ok(value) => panic!("BENCH_WRITE_NOC={value}: expected 0 or 1"),
    };
    assert!(
        write_noc == WriteNoc::Noc0 || mover == dm::Mover::NC,
        "BENCH_WRITE_NOC=1 needs BENCH_MOVER=nc: B writes on NoC #0 only"
    );
    m.set_write_noc(d, &w, write_noc).unwrap();
    println!("MEASURE write routing: {write_noc:?}");
    d.write32(&w, t, mover.at(dm::TRACE), 1).unwrap();
    let mut one = One {
        d,
        w,
        w4,
        dram,
        m,
        c,
    };
    f(&mut one);
    let One { d, w, m, .. } = one;
    d.write32(&w, t, m.mover().at(dm::TRACE), 0).unwrap();
    m.stop(d, &w).unwrap();
}

/// Entry sizes swept.
const SIZES: [u32; 7] = [64, 256, 1024, 4096, 16384, 65536, 131072];

/// NoC requests the sweeps put in one list. Not a limit any more -- the mover
/// keeps its requests in flight under `tt_isa::noc::niu::MAX_IN_FLIGHT`, so a
/// list of any length completes exactly (`gddr_in_flight` runs 300 a tile) --
/// but the size of the baseline's lists (`docs/learnings/performance-log.md`), so
/// the numbers stay comparable.
const MAX_REQUESTS: u32 = 240;

/// How many entries of `len` a list carries: up to a MiB, and no more than
/// [`MAX_REQUESTS`] 16 KiB packets (which also keeps it inside the 1024-event
/// trace buffer: two events an entry, two a list).
fn entries_of(len: u32) -> u32 {
    ((1u32 << 20) / len)
        .min(MAX_REQUESTS / len.div_ceil(16384))
        .max(1)
}

/// `AGG_CAP`: the in-flight cap the benchmarks give every mover, to compare
/// caps without a rebuild: unset, a mover's own `dm::TILE_IN_FLIGHT_CAP`; 0,
/// `MAX_IN_FLIGHT`.
fn env_cap() -> u32 {
    std::env::var("AGG_CAP")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(dm::TILE_IN_FLIGHT_CAP)
}

/// `AGG_LEN`: the entry size of the card-wide lists (default 64 KiB, which
/// is [`Shape::AGG`]), with [`MAX_REQUESTS`] 16 KiB packets' worth of
/// entries, as there: each tile's share stays inside its MiB of a channel.
fn agg_shape() -> Shape {
    let len = std::env::var("AGG_LEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(AGG_LEN);
    Shape {
        entries: MAX_REQUESTS / len.div_ceil(16384),
        len,
    }
}

/// Which channel index and port list entry `i` uses.
type Spread = Box<dyn Fn(u32) -> (usize, u32)>;

/// Reads and writes of each size: one channel through one port, one channel
/// through all three of its ports, and every channel in turn.
fn sweep(one: &mut One<'_>, kind: u32) {
    let name = if kind == op::READ { "read" } else { "write" };
    let chans: Vec<u8> = one.dram.channels().map(|c| c.index()).collect();
    let n = chans.len();
    if kind == op::WRITE {
        let src = pattern(L1_SPAN as usize, 3);
        let t = one.m.tile();
        one.d.write(&one.w, t, L1 as u64, &src).unwrap();
        let _ = one.d.read32(&one.w, t, (L1 + L1_SPAN - 4) as u64).unwrap();
    }
    let link = one.c.noc_link();
    let chan = one.c.gddr_channel();
    let cap = env_cap();
    one.m.set_in_flight_cap(one.d, &one.w, cap).unwrap();
    println!("MEASURE sweep: in-flight cap {cap}");
    for len in SIZES {
        let count = entries_of(len);
        let bytes = (count * len) as f64;
        let shapes: [(&str, Spread, Option<&Peak>); 3] = [
            ("1ch 1port", Box::new(|_| (0, 0)), chan.as_ref()),
            ("1ch 3ports", Box::new(|i| (0, i % 3)), chan.as_ref()),
            (
                "all ch",
                Box::new(move |i| (i as usize % n, 0)),
                Some(&link),
            ),
        ];
        for (shape, of, peak) in &shapes {
            let list: Vec<Entry> = (0..count)
                .map(|i| {
                    let (c, port) = of(i);
                    // Each channel's run of entries is contiguous in it.
                    let k = if *shape == "all ch" { i / n as u32 } else { i };
                    entry(
                        kind,
                        chans[c],
                        port,
                        BASE + (k * len) as u64,
                        L1 + (i * len) % L1_SPAN,
                        len,
                    )
                })
                .collect();
            let cycles = list_cycles(one.d, &one.w, &mut one.m, &list);
            let us = cycles.map(|c| one.c.cycles_to_us(c));
            report_rate(
                &format!("gddr {name} 1 tile {shape:<10} {len:>6} B x{count}"),
                "device",
                bytes,
                us,
                *peak,
            );
            report(
                &format!("gddr {name} 1 tile {shape:<10} {len:>6} B cycles/entry"),
                "cycles",
                "device",
                cycles.map(|c| c / count as f64),
            );
        }
    }
}

/// One tile's mover reading GDDR6 into its L1: sizes x channel spread.
#[test]
#[ignore = "benchmark"]
fn mover_read_sweep() {
    if bench_mover().0 != dm::Mover::B {
        println!("MEASURE skipping mover_read_sweep: only B reads GDDR");
        return;
    }
    on_card(|d| {
        one_tile(d, |one| {
            let data = pattern(1 << 20, 7);
            let chans: Vec<_> = one.dram.channels().collect();
            for ch in &chans {
                one.d
                    .dram_write(&one.w4, ch.range(BASE, 1 << 20).unwrap(), &data)
                    .unwrap();
            }
            sweep(one, op::READ);
            // The bytes arrived: the last 256 KiB of a 1 MiB read of channel 0
            // in 64 KiB entries.
            let list: Vec<Entry> = (0..16)
                .map(|i| {
                    entry(
                        op::READ,
                        chans[0].index(),
                        0,
                        BASE + i * 65536,
                        L1 + (i as u32 * 65536) % L1_SPAN,
                        65536,
                    )
                })
                .collect();
            one.m.run_list(one.d, &one.w, &list).unwrap();
            let mut back = vec![0u8; L1_SPAN as usize];
            one.d
                .l1_read(&one.w, one.m.tile(), L1 as u64, &mut back)
                .unwrap();
            assert!(
                back[..] == data[(1 << 20) - L1_SPAN as usize..],
                "the reads did not land"
            );
        });
    });
}

/// One tile's `GATHER` records against the same reads as plain entries, in device cycles a tile
/// read: what B pays to expand and issue a matmul block's operands (roadmap W2: a multicast
/// sender's strip). Each record is a sender's strip pair at the probe's block, BF16 `A` 7 x 4 and
/// BF16 `B` 4 x 8 tiles (2,112 bytes each), both interleaved over every usable channel; the
/// plain list is the records' own expansion (`record::expand_reads`), entry for entry.
#[test]
#[ignore = "benchmark"]
fn mover_gather_rate() {
    use tt_isa::dm::record::{self, TensorRef};
    use tt_isa::tile::L1Format;
    if bench_mover().0 != dm::Mover::B {
        println!("MEASURE skipping mover_gather_rate: only B reads GDDR");
        return;
    }
    const RECORDS: u32 = 4;
    const ROWS: u32 = 7;
    const KT: u32 = 4;
    const COLS: u32 = 8;
    let slot = dm::BF16_TILE_SLOT as u32;
    on_card(|d| {
        // B's mover with the gather probe (`dm::PROBE_GATHER`), which a `profile` build carries in
        // its own image (`dm_b_probe`) and not in `dm_b`: the same mover as `dm_b` otherwise.
        #[cfg(feature = "profile")]
        let image = tt_firmware_images::DM_B_PROBE.1;
        #[cfg(not(feature = "profile"))]
        let image = tt_firmware_images::DM_B.1;
        one_tile_on(d, (dm::Mover::B, image), |one| {
            let data = pattern(1 << 20, 7);
            let chans: Vec<_> = one.dram.channels().collect();
            for ch in &chans {
                one.d
                    .dram_write(&one.w4, ch.range(BASE, 1 << 20).unwrap(), &data)
                    .unwrap();
            }
            let mut tensor = TensorRef {
                n: chans.len() as u8,
                base: [BASE as u32; 8],
                slot,
                ..TensorRef::default()
            };
            for (i, c) in chans.iter().enumerate() {
                tensor.channels[i] = c.index();
            }
            let a = TensorRef { ct: KT, ..tensor }.encode();
            let b = TensorRef {
                ct: COLS * RECORDS,
                ..tensor
            }
            .encode();
            let flags = KT << 8
                | record::gather_a_format(L1Format::Bf16).unwrap()
                | record::gather_b_format(L1Format::Bf16).unwrap();
            let (a_at, b_at) = (L1, L1 + 0x1_0000);
            assert!(b_at + KT * COLS * slot <= L1 + L1_SPAN);
            let records: Vec<Entry> = (0..RECORDS)
                .flat_map(|r| {
                    [
                        [
                            record::GATHER,
                            flags,
                            a_at,
                            b_at,
                            r * ROWS,
                            ROWS,
                            r * COLS,
                            COLS,
                        ],
                        a[0],
                        a[1],
                        b[0],
                        b[1],
                    ]
                })
                .collect();
            let mut plain = Vec::new();
            for rec in records.chunks(record::len(record::GATHER)) {
                record::expand_reads(
                    rec,
                    |_| 0,
                    |e| {
                        plain.push(e);
                        Ok(())
                    },
                )
                .unwrap();
            }
            let reads = plain.len() as f64;
            assert_eq!(reads, (RECORDS * (ROWS * KT + KT * COLS)) as f64);
            // Only the lists' begin and end stamped: the reads run as they do untraced.
            let t = one.m.tile();
            let trace = one.m.mover().at(dm::TRACE);
            one.d
                .write32(&one.w, t, trace, dm::trace_mode::LISTS)
                .unwrap();
            // B's in-flight cap swept: whether the reads wait on requests in flight (their
            // latency) or on B issuing them.
            let runs = [8u32, 16, 32, 64]
                .map(|cap| (cap, "GATHER records", &records))
                .into_iter()
                .chain([(dm::TILE_IN_FLIGHT_CAP, "plain READs", &plain)]);
            for (cap, what, list) in runs {
                one.m.set_in_flight_cap(one.d, &one.w, cap).unwrap();
                let what = format!("{what}, cap {cap}");
                let cycles = list_cycles(one.d, &one.w, &mut one.m, list);
                report(
                    &format!("gather rate: {what}, cycles a {slot}-byte tile read"),
                    "cycles",
                    "device",
                    cycles.map(|c| c / reads),
                );
                report_rate(
                    &format!("gather rate: {what}, {reads} x {slot} B"),
                    "device",
                    reads * slot as f64,
                    cycles.map(|c| one.c.cycles_to_us(c)),
                    None,
                );
            }
            // What a gather's tile read is made of (a `profile` image's probe, `dm::PROBE_GATHER`):
            // the records again with each tile's checks skipped, its issue skipped (nothing read),
            // and both; the plain READs beside them for the entry path's cost. At cap 8.
            one.m.set_in_flight_cap(one.d, &one.w, 8).unwrap();
            let probe = one.m.mover().at(dm::PROBE_GATHER);
            use tt_isa::dm::probe_gather::{MAGIC, SKIP_CHECKS, SKIP_ISSUE, SKIP_REQUEST};
            for (what, modes) in [
                ("as built", 0),
                ("without its checks", SKIP_CHECKS),
                ("without its issue", SKIP_ISSUE),
                ("without its checks or issue", SKIP_CHECKS | SKIP_ISSUE),
                ("without any request (the expansion alone)", SKIP_REQUEST),
            ] {
                let word = if modes == 0 { 0 } else { MAGIC | modes };
                one.d.write32(&one.w, t, probe, word).unwrap();
                let cycles = list_cycles(one.d, &one.w, &mut one.m, &records);
                report(
                    &format!("gather rate: a tile read {what}, cycles a {slot}-byte tile"),
                    "cycles",
                    "device",
                    cycles.map(|c| c / reads),
                );
            }
            one.d.write32(&one.w, t, probe, 0).unwrap();
            one.m
                .set_in_flight_cap(one.d, &one.w, dm::TILE_IN_FLIGHT_CAP)
                .unwrap();
            // Roadmap W2, a by-column `B` (`tensor::Layout::ByColumn`, the weights' default): the
            // same strips with `B` laid by column, read a tile at a time (today's block products:
            // the record goes out of line, `walk_by_column`), read a column a request
            // (`REF_L1_BY_COLUMN`, `BSpan`: the one-row products'), and resident (a multicast
            // `A` sender: only `A` is read, yet the record goes out of line for `B`'s layout);
            // and the interleaved `A`-only strip for scale. Cycles a tile's worth of bytes.
            // A tensor laid by column names no slot of its own (`TensorRef::decode`): the
            // gather's slot steps it.
            let by_column = TensorRef {
                ct: COLS * RECORDS,
                col_tiles: KT,
                slot: 0,
                ..tensor
            }
            .encode();
            let mut marked = by_column;
            marked[0][4] |= record::REF_L1_BY_COLUMN;
            let b_resident = flags | record::GATHER_B_RESIDENT;
            let cases = [
                (
                    "B by column, a tile a read",
                    flags,
                    by_column,
                    ROWS * KT + KT * COLS,
                ),
                (
                    "B by column, a column a read",
                    flags,
                    marked,
                    ROWS * KT + KT * COLS,
                ),
                (
                    "B by column, resident (A only)",
                    b_resident,
                    by_column,
                    ROWS * KT,
                ),
                ("B interleaved, resident (A only)", b_resident, b, ROWS * KT),
            ];
            for (what, flags, b, tiles) in cases {
                let list: Vec<Entry> = (0..RECORDS)
                    .flat_map(|r| {
                        [
                            [
                                record::GATHER,
                                flags,
                                a_at,
                                b_at,
                                r * ROWS,
                                ROWS,
                                r * COLS,
                                COLS,
                            ],
                            a[0],
                            a[1],
                            b[0],
                            b[1],
                        ]
                    })
                    .collect();
                for rec in list.chunks(record::len(record::GATHER)) {
                    record::expand_reads(rec, |_| 0, |_| Ok(())).unwrap();
                }
                let tiles = (RECORDS * tiles) as f64;
                let cycles = list_cycles(one.d, &one.w, &mut one.m, &list);
                report(
                    &format!("gather rate: {what}, cycles a {slot}-byte tile's bytes"),
                    "cycles",
                    "device",
                    cycles.map(|c| c / tiles),
                );
            }
            one.d
                .write32(&one.w, t, trace, dm::trace_mode::FULL)
                .unwrap();
        });
    });
}

/// One tile's mover writing its L1 to GDDR6. A write's list ends when every
/// write is acknowledged by the DRAM tile.
#[test]
#[ignore = "benchmark"]
fn mover_write_sweep() {
    if !bench_writes("mover_write_sweep") {
        return;
    }
    on_card(|d| {
        one_tile(d, |one| {
            sweep(one, op::WRITE);
            // The bytes arrived: 256 KiB of L1 written to channel 1, read back.
            let ch = one.dram.channels().nth(1).unwrap();
            let at = BASE + (32 << 20);
            let list: Vec<Entry> = (0..4)
                .map(|i| {
                    entry(
                        op::WRITE,
                        ch.index(),
                        0,
                        at + i * 65536,
                        L1 + i as u32 * 65536,
                        65536,
                    )
                })
                .collect();
            one.m.run_list(one.d, &one.w, &list).unwrap();
            let mut back = vec![0u8; L1_SPAN as usize];
            one.d
                .dram_read(&one.w4, ch.range(at, L1_SPAN as u64).unwrap(), &mut back)
                .unwrap();
            assert!(
                back == pattern(L1_SPAN as usize, 3),
                "the writes did not land"
            );
        });
    });
}

/// The mover's fixed costs: a list of `WAIT`s (loop, decode, a NoC drain
/// check), and the list itself (an empty-of-data one-entry list). Traced and
/// untraced from the host, too: what tracing itself costs the numbers above.
#[test]
#[ignore = "benchmark"]
fn mover_overhead() {
    on_card(|d| {
        one_tile(d, |one| {
            let wait = [op::WAIT, 0, 0, 0, 0, 0, 0, 0];
            for count in [1u32, 16, 256] {
                let list = vec![wait; count as usize];
                let cycles = list_cycles(one.d, &one.w, &mut one.m, &list);
                report(
                    &format!("mover {count:>3} WAITs list span"),
                    "cycles",
                    "device",
                    cycles,
                );
                report(
                    &format!("mover {count:>3} WAITs per entry"),
                    "cycles",
                    "device",
                    cycles.map(|c| c / count as f64),
                );
            }
            // Tracing's own cost: the same 256 x 4 KiB read, host-timed, with
            // and without the timestamper stores.
            let ch = one.dram.channels().next().unwrap().index();
            let list: Vec<Entry> = (0..256)
                .map(|i| {
                    entry(
                        op::READ,
                        ch,
                        0,
                        BASE + i as u64 * 4096,
                        L1 + (i * 4096) % L1_SPAN,
                        4096,
                    )
                })
                .collect();
            let t = one.m.tile();
            for (label, on) in [("traced", 1), ("untraced", 0)] {
                one.d
                    .write32(&one.w, t, one.m.mover().at(dm::TRACE), on)
                    .unwrap();
                one.d
                    .configure_trace(&one.w, t, TRACE_BUFFER, TRACE_BUFFER_BYTES)
                    .unwrap();
                let mut v = Vec::new();
                for _ in 0..=REPS {
                    one.d
                        .configure_trace(&one.w, t, TRACE_BUFFER, TRACE_BUFFER_BYTES)
                        .unwrap();
                    let t0 = Instant::now();
                    one.m.submit_list(one.d, &one.w, &list).unwrap();
                    one.m.wait(one.d, &one.w).unwrap();
                    v.push(t0.elapsed());
                }
                report(
                    &format!("mover 256 x 4096 B read, {label}"),
                    "us",
                    "host",
                    Stats::of_durations(v.into_iter().skip(1)),
                );
            }
            one.d
                .write32(&one.w, t, one.m.mover().at(dm::TRACE), 1)
                .unwrap();
        });
    });
}

/// Every usable tile with a running mover, in the grid's order.
struct Fleet {
    w: Window,
    w4: Window,
    dram: Dram,
    movers: Vec<DataMover<Noc0>>,
    /// Each tile's NC mover, beside `movers` (B's), for the fleets that write
    /// ([`fleet_on`] with `dm::Mover::NC`); empty otherwise.
    writers: Vec<DataMover<Noc0>>,
    c: Conditions,
    /// Each tile's counter less tile 0's, in cycles, and the uncertainty of it.
    offset: Vec<i64>,
    skew_bound: Vec<i64>,
    /// Each tile's raw NoC #0 position (`NOC_NODE_ID`), for placements that
    /// follow the physical grid rather than the translated numbering.
    raw: Vec<(u8, u8)>,
}

fn fleet(d: &mut Dev<'static>) -> Fleet {
    fleet_on(d, dm::Mover::B)
}

/// Every tile's B mover, traced; with `mover` NC, each tile's NC mover too
/// (`Fleet::writers`, untraced), for the benchmarks of writes: NC writes, on
/// either NoC, but only inside B's transfer packets ([`agg_write_lists`]),
/// and B's barrier starts them.
fn fleet_on(d: &mut Dev<'static>, mover: dm::Mover) -> Fleet {
    let writes = mover == dm::Mover::NC;
    let w = d.alloc_window(WindowKind::TwoMib).unwrap();
    let w4 = d.alloc_window(WindowKind::FourGib).unwrap();
    let dram = d.dram_grid(&w).unwrap();
    let grid = tensix_grid(d);
    let coords: Vec<NocCoord<Noc0>> = grid.tiles::<Noc0>().collect();
    let c = Conditions::measure(d, device_index(), tensix_tile());
    c.print();
    let mut movers = Vec::new();
    let mut writers = Vec::new();
    for t in coords {
        let t = tile(d, t.x(), t.y());
        let started = DataMover::start(d, &w, t, &dram, tt_firmware_images::DM_B.1).and_then(|m| {
            if !writes {
                return Ok((m, None));
            }
            let nc =
                DataMover::start_on(d, &w, t, &dram, dm::Mover::NC, tt_firmware_images::DM_NC.1);
            match nc {
                Ok(nc) => Ok((m, Some(nc))),
                Err(e) => {
                    m.stop(d, &w).unwrap();
                    Err(e)
                }
            }
        });
        match started {
            Ok((m, nc)) => {
                d.write32(&w, t, dm::Mover::B.at(dm::TRACE), 1).unwrap();
                movers.push(m);
                writers.extend(nc);
            }
            Err(e) => println!(
                "MEASURE skipping ({},{}): the mover did not start: {e}",
                t.x(),
                t.y()
            ),
        }
    }
    // Every span here is the mover's own stamps, which only an image built with
    // the `profile` feature carries: without it a run reads empty traces.
    assert!(
        movers.iter().all(|m| m.stamps()),
        "the mover image cannot stamp: run with `cargo xtask bench --feature profile`"
    );
    let (offset, skew_bound) = skew(d, &w, &movers, &c);
    let raw = movers
        .iter()
        .map(|m| {
            let v = d
                .read32(&w, m.tile(), niu::NOC0_BASE + niu::NOC_NODE_ID)
                .unwrap();
            ((v & 0x3F) as u8, ((v >> 6) & 0x3F) as u8)
        })
        .collect();
    Fleet {
        raw,
        w,
        w4,
        dram,
        movers,
        writers,
        c,
        offset,
        skew_bound,
    }
}

/// Each tile's counter against tile 0's, estimated from the host: every
/// counter read twice, in a forward and then a reverse sweep, each read
/// placed in host time. The two estimates bracket the read's own PCIe time,
/// so their mean is the offset and half their difference bounds its error.
fn skew(
    d: &mut Dev<'_>,
    w: &Window,
    movers: &[DataMover<Noc0>],
    c: &Conditions,
) -> (Vec<i64>, Vec<i64>) {
    let t0 = Instant::now();
    let sample = |d: &mut Dev<'_>, t| {
        let h = t0.elapsed().as_secs_f64() * 1e6;
        let v = d.wall_clock(w, t).unwrap();
        let h2 = t0.elapsed().as_secs_f64() * 1e6;
        // The counter, less where the host's clock says tile 0's would be.
        v as f64 - (h + h2) / 2.0 * c.cycles_per_us()
    };
    let tiles: Vec<_> = movers.iter().map(|m| m.tile()).collect();
    let fwd: Vec<f64> = tiles.iter().map(|&t| sample(d, t)).collect();
    let mut rev: Vec<f64> = tiles.iter().rev().map(|&t| sample(d, t)).collect();
    rev.reverse();
    let base = (fwd[0] + rev[0]) / 2.0;
    let offset = fwd
        .iter()
        .zip(&rev)
        .map(|(a, b)| ((a + b) / 2.0 - base) as i64)
        .collect::<Vec<_>>();
    let bound = fwd
        .iter()
        .zip(&rev)
        .map(|(a, b)| ((a - b).abs() / 2.0) as i64)
        .collect::<Vec<_>>();
    report(
        &format!("tile counter offset vs tile 0, {} tiles", tiles.len()),
        "cycles",
        "host",
        Stats::of(offset.iter().map(|&o| o as f64)),
    );
    report(
        "tile counter offset uncertainty",
        "cycles",
        "host",
        Stats::of(bound.iter().map(|&o| o as f64)),
    );
    (offset, bound)
}

/// What every tile's list does, by tile and entry index.
#[derive(Copy, Clone, Debug, PartialEq)]
enum Mix {
    Read,
    Write,
    /// Reads, every tile from channel 0 (through its three ports).
    OneChannel,
    /// Writes, every tile to channel 0: whether one channel takes a channel's
    /// worth of writes from many tiles, as it does of reads.
    OneChannelWrite,
    /// Reads, each tile rotating over the four channels in its half of the
    /// chip: west of the DRAM column at raw X 9, channels 0-3 (raw X 0); east of
    /// it, 4-7 (X 9). NoC #0 routes a read's data X first, eastward, so none of
    /// it wraps the torus.
    Column,
    /// Reads, each tile from one channel of its half whose endpoint sits at or
    /// just above it, through that endpoint ([`nearest`]): the data's Y leg is
    /// as short as balance allows.
    Nearest,
    /// [`Mix::Nearest`]'s channels, but alternating each entry between the
    /// two endpoints NoC #0 owns: whether one endpoint, not the channel or the
    /// links, is what holds a channel back under many readers.
    NearestBothPorts,
    /// tt-metal's `8_dram_adjacent_core_read` (the Blackhole CI gate): eight
    /// readers, reader `c` on the tile beside channel `c`'s NoC #0 endpoint
    /// ([`adjacent_tiles`]), each streaming only its own channel from the
    /// channel's first byte, through the endpoint tt-metal gives NoC #0
    /// ([`ADJ_PORT`]).
    Adjacent,
    /// Reads, `r` tiles a channel ([`banked_tiles`]: the tiles moved to the front channel by
    /// channel), tile `t` reading only channel `t / r` (its own share of it) through the NoC #0
    /// endpoint of that channel nearest above it ([`nearest_port`]): F27's bank-local reads at
    /// more than one reader a channel (`docs/guide/matmul.md`).
    Banked(u8),
    /// Today's decode product's weight reads (an `m = 1`, `K`-whole job a unit): tile `t` reads
    /// `nc` consecutive columns of a weight `n * nc` tiles wide and `entries / nc` tall,
    /// interleaved over the eight channels as `tt_kernels` places it (tile `kk * ct + j` on
    /// channel `% 8`, slot `/ 8`), `K` tile by `K` tile, one slot an entry, the port rotating
    /// `(kk + j) % 3` as `record::GATHER`'s does.
    Decode {
        nc: u8,
    },
    /// [`Mix::Decode`]'s units, each reading as many bytes, but from a weight laid out for its
    /// reader at load time (X9 of `docs/learnings/dataflow-compiler.md`, H11): tile `t`'s share is
    /// contiguous in channel `t % 8`, the tiles sharing a channel stacked by `t / 8`, read front to
    /// back in entries of the shape's length, the port rotating `i % 3` as `record::GATHER`'s
    /// does. Whether a decode product's reads, at the same units and bytes, reach the channels'
    /// long-entry rate (F27's 505-511 at 2+ readers a channel) when its entries are large.
    DecodeContiguous,
    /// [`Mix::DecodeContiguous`]'s layout with its channel shifted, its share and entries its own
    /// ([`UnitStream`]): the per-unit read meter ([`decode_unit_read_rate`]).
    Unit(UnitStream),
    /// A blocked product's reads of a weight laid by column ([`Block`]).
    Block(Block),
}

/// A blocked product's reads of its weight, as `record::GATHER` issues them of a `B` laid by column
/// (`docs/guide/storage-formats.md`): unit `u` reads `cols` columns from column `u * cols`, `k`
/// tiles each, `kt` tiles of every column a chunk, in pieces of at most `piece` bytes, piece 0 of
/// each column first.
#[derive(Copy, Clone, Debug, PartialEq)]
struct Block {
    cols: u32,
    kt: u32,
    k: u32,
    piece: u32,
    /// Wait for a chunk's reads before the next chunk's, as a product's list does.
    waits: bool,
    /// Unit `u` starts at chunk `u % chunks`, so that no two neighbours read the same rows at once.
    rotated: bool,
}

impl Block {
    const SLOT: u32 = tt_isa::format::TileFormat::BFP8.slot_bytes() as u32;
    /// Half of the ring its chunks land in, below the trace buffer.
    const HALF: u32 = 0x5_0000;

    fn reads(self, unit: usize, chans: &[u8]) -> Vec<Entry> {
        let n = chans.len() as u32;
        let chunks = self.k.div_ceil(self.kt);
        let mut list = Vec::new();
        for i in 0..chunks {
            let c = match self.rotated {
                true => (i + unit as u32) % chunks,
                false => i,
            };
            let first = c * self.kt;
            let bytes = self.kt.min(self.k - first) * Self::SLOT;
            let half = L1 + (i % 2) * Self::HALF;
            assert!(self.cols * self.kt * Self::SLOT <= Self::HALF, "the ring");
            for p in 0..bytes.div_ceil(self.piece) {
                for r in 0..self.cols {
                    let (col, at) = (unit as u32 * self.cols + r, p * self.piece);
                    let off = BASE
                        + u64::from(col / n * self.k * Self::SLOT)
                        + u64::from(first * Self::SLOT + at);
                    list.push(entry(
                        op::READ,
                        chans[(col % n) as usize],
                        (p * self.cols + r) % 3,
                        off,
                        half + r * self.kt * Self::SLOT + at,
                        (bytes - at).min(self.piece),
                    ));
                }
            }
            if self.waits {
                list.push([op::WAIT, 0, 0, 0, 0, 0, 0, 0]);
            }
        }
        list
    }
}

/// The subchannel (our port) tt-metal's `dram_views` give NoC #0 on each
/// channel (`blackhole_140_arch.yaml`, `worker_endpoint[0]`): 2, 0, 0, 0 on
/// channels 0-3 and 2 on 4-7. Every one is an endpoint NoC #0 owns here
/// (`DramChannel::owns`), checked before a list is built.
const ADJ_PORT: [u8; 8] = [2, 0, 0, 0, 2, 2, 2, 2];

/// Raw NoC #0 Y of each channel's three endpoints, by `channel % 4` and port
/// (tt-metal `soc_descriptors/blackhole_140_arch.yaml:11-21`, the `dram`
/// table; raw X is 0 for channels 0-3 and 9 for 4-7). Ports are UMD's
/// subchannels, which our translated endpoints follow
/// (`DramChannel::endpoint`).
const DRAM_RAW_Y: [[u8; 3]; 4] = [[0, 1, 11], [2, 10, 3], [9, 4, 8], [5, 7, 6]];
/// The raw X of the DRAM column between the two halves of Tensix tiles.
const DRAM_MID_X: u8 = 9;

/// [`Mix::Nearest`]'s `(channel, port)` for each of the first `n` tiles. In
/// each half the tiles, by raw row, are dealt in equal groups to the four
/// channels by their endpoint rows, top down -- so no channel carries more
/// than its share -- and each tile reads through the NoC #0 endpoint of its
/// channel nearest above it: NoC #0 moves data down (`RoutingPaths.md`), so
/// that is the shortest Y leg, wrapping at the bottom.
fn nearest(f: &Fleet, n: usize) -> Vec<(u8, u8)> {
    // The endpoints NoC #0 may use, by channel.
    let owned = |c: u8| -> Vec<u8> {
        let ch = f.dram.channel(c).unwrap();
        (0..tt_isa::dram::PORTS)
            .filter(|&p| ch.owns(Niu::Noc0, p))
            .collect()
    };
    // Rows count down from a tile's own: a row at or above it is that far.
    let gap = |tile_y: u8, row: u8| (tile_y as i32 - row as i32).rem_euclid(12) as u8;
    let mut out = vec![(0u8, 0u8); n];
    for half in [0u8, 4] {
        let mut tiles: Vec<usize> = (0..n)
            .filter(|&t| (f.raw[t].0 < DRAM_MID_X) == (half == 0))
            .collect();
        tiles.sort_by_key(|&t| (f.raw[t].1, f.raw[t].0));
        // Channels top down by where their NoC #0 endpoints sit among the
        // Tensix rows (2..=11), a row above 2 counting as below 11 -- so each
        // band of tile rows gets the channel whose endpoints are in it.
        let mut chans: Vec<u8> = (half..half + 4).collect();
        chans.sort_by_key(|&c| {
            owned(c)
                .iter()
                .map(|&p| {
                    let row = DRAM_RAW_Y[(c % 4) as usize][p as usize];
                    if row < 2 {
                        row as u32 + 12
                    } else {
                        row as u32
                    }
                })
                .sum::<u32>()
        });
        for (k, &t) in tiles.iter().enumerate() {
            let ch = chans[k * 4 / tiles.len().max(1)];
            let port = *owned(ch)
                .iter()
                .min_by_key(|&&p| gap(f.raw[t].1, DRAM_RAW_Y[(ch % 4) as usize][p as usize]))
                .unwrap();
            out[t] = (ch, port);
        }
    }
    out
}

/// The mover (index into the fleet's movers) tt-metal puts beside each
/// channel's NoC #0 endpoint, by channel (`core_assignment.cpp`,
/// `get_optimal_dram_to_physical_worker_assignment`, Blackhole): the tile at
/// the endpoint's row (never above the first Tensix row, 2) in the column
/// just right of the DRAM column (raw X 0 or 9), moved right while that tile
/// is not one of ours (a harvested column). The DRAM endpoint's raw X is
/// 0 on channels 0-3 and [`DRAM_MID_X`] on 4-7.
fn adjacent_tiles(f: &Fleet) -> Vec<usize> {
    let picked: Vec<usize> = (0..8u8)
        .map(|c| {
            let port = ADJ_PORT[c as usize];
            assert!(
                f.dram.channel(c).unwrap().owns(Niu::Noc0, port),
                "channel {c}: NoC #0 does not own endpoint {port}"
            );
            let (dx, dy) = (
                if c < 4 { 0 } else { DRAM_MID_X },
                DRAM_RAW_Y[(c % 4) as usize][port as usize],
            );
            let y = dy.max(2);
            let mut x = dx + 1;
            loop {
                if let Some(i) = f.raw.iter().position(|&r| r == (x, y)) {
                    break i;
                }
                x += 1;
                assert!(x <= 16, "channel {c}: no tile of ours right of ({dx},{dy})");
            }
        })
        .collect();
    let mut sorted = picked.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(
        sorted.len(),
        8,
        "two channels share a reader tile: {picked:?}"
    );
    picked
}

/// The NoC #0 endpoint (port) of channel `ch` nearest above tile `t`: the shortest Y leg, as
/// [`nearest`] chooses.
fn nearest_port(f: &Fleet, t: usize, ch: u8) -> u8 {
    let c = f.dram.channel(ch).unwrap();
    let gap = |row: u8| (f.raw[t].1 as i32 - row as i32).rem_euclid(12);
    (0..tt_isa::dram::PORTS)
        .filter(|&p| c.owns(Niu::Noc0, p))
        .min_by_key(|&p| gap(DRAM_RAW_Y[(ch % 4) as usize][p as usize]))
        .unwrap()
}

/// [`Mix::Banked`]'s readers, `r` a channel, channel by channel: of the tiles [`nearest`] deals
/// to each channel, the `r` nearest it, by the Y leg to their endpoint and then the X leg from
/// the DRAM column.
fn banked_tiles(f: &Fleet, r: usize) -> Vec<usize> {
    let near = nearest(f, f.movers.len());
    let mut out = Vec::new();
    for c in 0..8u8 {
        let dram_x = if c < 4 { 0 } else { DRAM_MID_X };
        let mut group: Vec<usize> = (0..near.len()).filter(|&t| near[t].0 == c).collect();
        group.sort_by_key(|&t| {
            let row = DRAM_RAW_Y[(c % 4) as usize][near[t].1 as usize];
            (
                (f.raw[t].1 as i32 - row as i32).rem_euclid(12),
                f.raw[t].0.abs_diff(dram_x),
                t,
            )
        });
        assert!(
            group.len() >= r,
            "channel {c}: {} tiles near it, {r} asked",
            group.len()
        );
        out.extend(&group[..r]);
    }
    out
}

/// `first` (indices into the fleet's movers) moved to the front, in that
/// order, with the per-mover tables following, so that `agg_run`'s first `n`
/// movers are the ones a placement chose.
fn move_to_front(f: &mut Fleet, first: &[usize]) {
    let mut order = first.to_vec();
    order.extend((0..f.movers.len()).filter(|i| !first.contains(i)));
    let mut movers: Vec<Option<DataMover<Noc0>>> = std::mem::take(&mut f.movers)
        .into_iter()
        .map(Some)
        .collect();
    f.movers = order.iter().map(|&i| movers[i].take().unwrap()).collect();
    if !f.writers.is_empty() {
        let mut writers: Vec<Option<DataMover<Noc0>>> = std::mem::take(&mut f.writers)
            .into_iter()
            .map(Some)
            .collect();
        f.writers = order.iter().map(|&i| writers[i].take().unwrap()).collect();
    }
    f.offset = order.iter().map(|&i| f.offset[i]).collect();
    f.skew_bound = order.iter().map(|&i| f.skew_bound[i]).collect();
    f.raw = order.iter().map(|&i| f.raw[i]).collect();
}

/// Where in L1 a [`Mix::Adjacent`] entry lands: a ring of `len`-byte slots
/// inside the benchmark's window, whole slots only (an entry of 16,320 bytes
/// does not divide the window, so a modulo of the byte offset would run past
/// it).
fn ring_slot(i: u32, len: u32) -> u32 {
    L1 + (i % (L1_SPAN / len)) * len
}

/// Entries per tile per run, of [`AGG_LEN`] each: 3.75 MiB a tile, in
/// [`MAX_REQUESTS`] packets.
const AGG_LEN: u32 = 65536;
const AGG_ENTRIES: u32 = MAX_REQUESTS / (AGG_LEN / 16384);

/// What each tile's list moves: `entries` of `len` bytes.
#[derive(Copy, Clone)]
struct Shape {
    entries: u32,
    len: u32,
}

impl Shape {
    const AGG: Shape = Shape {
        entries: AGG_ENTRIES,
        len: AGG_LEN,
    };

    fn bytes(self) -> f64 {
        (self.entries * self.len) as f64
    }
}

/// A tile's share of a channel: each tile reads (or writes) its own MiB of
/// every channel, so no two tiles touch the same bytes.
fn agg_list(fleet: &Fleet, tile: usize, n: usize, mix: Mix, shape: Shape) -> Vec<Entry> {
    let Shape { entries, len } = shape;
    let chans: Vec<u8> = fleet.dram.channels().map(|c| c.index()).collect();
    let nc = chans.len() as u32;
    let coord = fleet.movers[0].tile();
    let mut list = vec![[
        op::BARRIER,
        n as u32,
        coord.x() as u32,
        coord.y() as u32,
        0,
        0,
        0,
        0,
    ]];
    let near = matches!(mix, Mix::Nearest | Mix::NearestBothPorts).then(|| nearest(fleet, n)[tile]);
    if matches!(
        mix,
        Mix::Column | Mix::Nearest | Mix::NearestBothPorts | Mix::Adjacent
    ) {
        assert_eq!(nc, 8, "the placements assume all eight channels");
    }
    match mix {
        Mix::Banked(r) => {
            let (ch, k) = ((tile / r as usize) as u8, (tile % r as usize) as u64);
            let port = nearest_port(fleet, tile, ch) as u32;
            for i in 0..entries {
                let off = BASE + k * (entries * len) as u64 + (i * len) as u64;
                list.push(entry(op::READ, ch, port, off, ring_slot(i, len), len));
            }
            return list;
        }
        Mix::Decode { nc } => {
            let nc = nc as u32;
            let (kt, ct) = (entries / nc, n as u32 * nc);
            let mut i = 0;
            for kk in 0..kt {
                for j in tile as u32 * nc..(tile as u32 + 1) * nc {
                    let t = (kk * ct + j) as u64;
                    let off = BASE + (t / 8) * len as u64;
                    let port = (kk + j) % 3;
                    list.push(entry(
                        op::READ,
                        (t % 8) as u8,
                        port,
                        off,
                        ring_slot(i, len),
                        len,
                    ));
                    i += 1;
                }
            }
            return list;
        }
        Mix::DecodeContiguous => {
            assert_eq!(nc, 8, "the layout assumes all eight channels");
            let ch = chans[tile % 8];
            let share = (entries * len) as u64;
            let first = BASE + (tile / 8) as u64 * share;
            for i in 0..entries {
                list.push(entry(
                    op::READ,
                    ch,
                    i % 3,
                    first + (i * len) as u64,
                    ring_slot(i, len),
                    len,
                ));
            }
            return list;
        }
        Mix::Unit(s) => {
            assert_eq!(
                (s.entries, s.len),
                (entries, len),
                "the shape is the stream's"
            );
            list.extend(s.reads(tile, &chans));
            return list;
        }
        Mix::Block(b) => {
            assert_eq!(
                (b.cols * b.k, Block::SLOT),
                (entries, len),
                "the shape is the block's"
            );
            list.extend(b.reads(tile, &chans));
            assert!(list.len() < dm::LIST_MAX as usize, "{} entries", list.len());
            return list;
        }
        _ => {}
    }
    for i in 0..entries {
        let (c, k) = match mix {
            Mix::OneChannel | Mix::OneChannelWrite => (0, i),
            Mix::Nearest | Mix::NearestBothPorts => (near.unwrap().0 as u32, i),
            Mix::Adjacent => (tile as u32, i),
            Mix::Column => {
                let half = if fleet.raw[tile].0 < DRAM_MID_X { 0 } else { 4 };
                (half + (i + tile as u32) % 4, i / 4)
            }
            _ => ((i + tile as u32) % nc, i / nc),
        };
        let kind = match mix {
            Mix::Write | Mix::OneChannelWrite => op::WRITE,
            _ => op::READ,
        };
        let per_tile = match mix {
            // One reader a channel: its stream starts at the channel's base.
            Mix::Adjacent => 0,
            Mix::OneChannel | Mix::OneChannelWrite | Mix::Nearest | Mix::NearestBothPorts => {
                (entries * len) as u64
            }
            _ => 1 << 20,
        };
        let off = BASE + tile as u64 * per_tile + (k * len) as u64;
        list.push(entry(
            kind,
            chans[c as usize],
            match (mix, near) {
                // NoC #0's two endpoints, 0 and 2, in turn.
                (Mix::NearestBothPorts, _) => 2 * (i % 2),
                (Mix::Adjacent, _) => ADJ_PORT[tile] as u32,
                (_, Some((_, p))) => p as u32,
                _ => tile as u32 % 3,
            },
            off,
            if mix == Mix::Adjacent {
                ring_slot(i, len)
            } else {
                L1 + (i * len) % L1_SPAN
            },
            len,
        ));
    }
    list
}

impl Mix {
    /// Whether the mix writes: NC's, inside B's packets ([`agg_write_lists`]).
    fn writes(self) -> bool {
        matches!(self, Mix::Write | Mix::OneChannelWrite)
    }
}

/// `writes` (WRITE entries) as one transfer packet (`dm::op::PAIR`) for B:
/// B's reader section only hands NC one credit, and NC's writer section waits
/// for it, makes the writes and returns it. B finishes the packet once NC's
/// section is done; a `trailer` (a barrier) then runs on B.
fn write_packet(writes: &[Entry], trailer: Option<Entry>) -> Vec<Entry> {
    use tt_isa::dataflow::{Action, Stream};
    let credit = |action: Action| {
        [
            op::CB,
            Stream::Transfer.word(),
            action.word(),
            1,
            0,
            0,
            0,
            0,
        ]
    };
    let reader = [credit(Action::Reserve), credit(Action::Push)];
    let mut packet = vec![[
        op::PAIR,
        reader.len() as u32,
        writes.len() as u32 + 2,
        1,
        trailer.is_some() as u32,
        0,
        0,
        0,
    ]];
    packet.extend(reader);
    packet.push(credit(Action::Wait));
    packet.extend_from_slice(writes);
    packet.push(credit(Action::Pop));
    packet.extend(trailer);
    packet
}

/// [`agg_list`]'s write list (a barrier, then the writes) as B's two lists:
/// the barrier, then the writes in a packet ([`write_packet`]) -- a barrier is
/// B's alone, and NC writes only inside B's packets. B's events still time
/// the run, release to its last `LIST_END`: the reader section's own list
/// ends as soon as it hands NC the credit, so the packet's trailer, a
/// wait-only barrier on the same counter (already at its target: one NoC
/// read), is a last list on B that ends after NC's last write has landed.
/// NC stays untraced: its events would share the tile's timestamper with B's
/// (`performance-scoreboard.md`, concurrent B/NC exports).
fn agg_write_lists(list: &[Entry]) -> (Vec<Entry>, Vec<Entry>) {
    assert_eq!(list[0][0], op::BARRIER);
    let mut wait = list[0];
    wait[4] = 1;
    let packet = write_packet(&list[1..], Some(wait));
    // Both sit in B's ring at once: the barrier's one entry and the packet.
    assert!(
        packet.len() < dm::LIST_MAX as usize,
        "a packet of {} entries",
        packet.len()
    );
    (list[..1].to_vec(), packet)
}

/// Queue a write list's two lists ([`agg_write_lists`]) on a tile's B mover
/// `m`; [`DataMover::drain`] waits for them.
fn submit_writes(d: &mut Dev<'_>, w: &Window, m: &mut DataMover<Noc0>, list: &[Entry]) {
    let (barrier, packet) = agg_write_lists(list);
    m.enqueue(d, w, &barrier).unwrap();
    m.enqueue(d, w, &packet).unwrap();
}

/// One run of `n` tiles' lists at once: per tile, its rate from the last tile's barrier entry
/// to its list end; together, all bytes over that entry to the latest end
/// on tile 0's clock (each tile's events less its offset); and the host's
/// time from the last list submitted to the last seen done. Also how many of
/// the tiles' requests waited for room under the in-flight cap.
fn agg_run(d: &mut Dev<'_>, f: &mut Fleet, n: usize, mix: Mix, shape: Shape) -> AggRun {
    let coord = f.movers[0].tile();
    d.write32(&f.w, coord, dm::BARRIER_COUNTER, 0).unwrap();
    let lists: Vec<_> = (0..n).map(|t| agg_list(f, t, n, mix, shape)).collect();
    // A write mix's requests wait under NC's cap, not B's.
    let throttle = |d: &mut Dev<'_>, f: &Fleet| {
        let issuers = if mix.writes() { &f.writers } else { &f.movers };
        issuers[..n]
            .iter()
            .map(|m| m.throttle(d, &f.w).unwrap().stalls as u64)
            .sum::<u64>()
    };
    let stalls_before = throttle(d, f);
    // The lists' own events and the barrier's release are all the timing needs. Tracing every read
    // (`AGG_TRACE=full`, what these runs did before) adds ~94 cycles to an encoded read and keeps a
    // run of them out of the tight loop: it halved the rate one tile showed (29, not 58 GB/s).
    let trace_mode = match std::env::var("AGG_TRACE").as_deref() {
        Ok("full") => dm::trace_mode::FULL,
        _ => dm::trace_mode::LISTS,
    };
    for m in &f.movers[..n] {
        d.write32(&f.w, m.tile(), m.mover().at(dm::TRACE), trace_mode)
            .unwrap();
        d.configure_trace(&f.w, m.tile(), TRACE_BUFFER, TRACE_BUFFER_BYTES)
            .unwrap();
    }
    // The barrier holds every list until the last is submitted.
    for (m, list) in f.movers[..n].iter_mut().zip(&lists) {
        if mix.writes() {
            submit_writes(d, &f.w, m, list);
        } else {
            m.submit_list(d, &f.w, list).unwrap();
        }
    }
    let h0 = Instant::now();
    for m in &mut f.movers[..n] {
        if mix.writes() {
            m.drain(d, &f.w).unwrap();
        } else {
            m.wait(d, &f.w).unwrap();
        }
    }
    let host_us = h0.elapsed().as_secs_f64() * 1e6;
    let bytes = shape.bytes();
    let mut ends = Vec::new();
    let (mut first, mut last) = (i64::MAX, i64::MIN);
    let (mut last_release, mut first_end) = (i64::MIN, i64::MAX);
    // `AGG_TRACE=full`: every tile's read entries' ends on tile 0's clock, with their bytes.
    let mut issued: Vec<(i64, u64)> = Vec::new();
    for (i, m) in f.movers[..n].iter().enumerate() {
        let trace = d.read_trace(&f.w, m.tile(), TRACE_BUFFER).unwrap();
        if trace_mode == dm::trace_mode::FULL {
            issued.extend(
                trace
                    .iter()
                    .filter(|e| {
                        let (src, event) = ev::split(e.token);
                        src == ev::MOVER
                            && event == ev::ENTRY_END
                            && ev::detail(e.token) == op::READ
                    })
                    .map(|e| (e.cycles as i64 - f.offset[i], shape.len as u64)),
            );
        }
        // The barrier is the list's first entry. Its end is this tile's arrival (split barriers,
        // `dm::SPLIT_BARRIERS`: the wait is made before the first read) or its release: either
        // way no tile reads before the last of them.
        let released = trace
            .iter()
            .find(|e| ev::split(e.token) == (ev::MOVER, ev::ENTRY_END))
            .unwrap_or_else(|| {
                panic!(
                    "no barrier end: tile {i} ({:?}) traced {} events: {:?}",
                    m.tile(),
                    trace.len(),
                    trace
                        .iter()
                        .take(6)
                        .map(|e| ev::split(e.token))
                        .collect::<Vec<_>>()
                )
            })
            .cycles;
        let end = trace
            .iter()
            .rfind(|e| ev::split(e.token) == (ev::MOVER, ev::LIST_END))
            .expect("no list end")
            .cycles;
        ends.push(end as i64 - f.offset[i]);
        first = first.min(released as i64 - f.offset[i]);
        last = last.max(end as i64 - f.offset[i]);
        last_release = last_release.max(released as i64 - f.offset[i]);
        first_end = first_end.min(end as i64 - f.offset[i]);
    }
    let release_spread = (last_release - first) as f64;
    let first = last_release;
    let rates = ends
        .iter()
        .map(|end| f.c.rate(bytes, (end - first) as f64))
        .collect();
    let together = f.c.rate(bytes * n as f64, (last - first) as f64);
    let stalls = throttle(d, f) - stalls_before;
    // What the card read while every tile was reading, and in tenths of the run.
    let in_window = |a: i64, b: i64| -> f64 {
        let moved: u64 = issued
            .iter()
            .filter(|&&(t, _)| t > a && t <= b)
            .map(|&(_, l)| l)
            .sum();
        f.c.rate(moved as f64, (b - a).max(1) as f64)
    };
    let (all_running, tenths) = if issued.is_empty() {
        (None, Vec::new())
    } else {
        let tenth = (last - first) / 10;
        (
            (first_end > last_release).then(|| in_window(last_release, first_end)),
            (0..10)
                .map(|k| in_window(first + k * tenth, first + (k + 1) * tenth))
                .collect(),
        )
    };
    AggRun {
        rates,
        together,
        host_us,
        stalls,
        release_spread,
        end_spread: (last - first_end) as f64,
        all_running,
        tenths,
    }
}

struct AggRun {
    /// Each tile's rate, bytes per second.
    rates: Vec<f64>,
    /// All tiles' bytes over the last barrier entry to the latest end.
    together: f64,
    host_us: f64,
    /// Requests, over every tile, that waited under the in-flight cap.
    stalls: u64,
    /// Cycles from the first tile's barrier entry's end to the last's, and from
    /// the first tile's list end to the last's: how far "together" is from
    /// every tile moving at once.
    release_spread: f64,
    end_spread: f64,
    /// `AGG_TRACE=full` only: the card's rate (bytes per second, by the read entries' ends) from
    /// the last barrier release to the first list end, while every tile reads.
    all_running: Option<f64>,
    /// `AGG_TRACE=full` only: the card's rate in each tenth of the run.
    tenths: Vec<f64>,
}

/// [`agg_run`] after a warm-up, [`REPS`] times, reported as `label`: the
/// tiles together against `peak`, the same from the host, each tile against
/// its NoC link, and the requests that waited under the in-flight cap.
#[allow(clippy::too_many_arguments)]
fn measure(
    d: &mut Dev<'_>,
    f: &mut Fleet,
    n: usize,
    mix: Mix,
    shape: Shape,
    peak: Option<&Peak>,
    label: &str,
) -> Vec<AggRun> {
    agg_run(d, f, n, mix, shape);
    let runs: Vec<AggRun> = (0..REPS).map(|_| agg_run(d, f, n, mix, shape)).collect();
    let bytes = shape.bytes() * n as f64;
    // As microseconds for the whole card, so the stats are a time and the
    // rate is the median's.
    let us = Stats::of(runs.iter().map(|r| bytes / r.together * 1e6));
    report_rate(&format!("{label} together"), "device", bytes, us, peak);
    report_rate(
        &format!("{label} together (host-timed)"),
        "host",
        bytes,
        Stats::of(runs.iter().map(|r| r.host_us)),
        peak,
    );
    let link = f.c.noc_link();
    let per = Stats::of(
        runs.iter()
            .flat_map(|r| r.rates.iter().map(|rate| shape.bytes() / rate * 1e6)),
    );
    report_rate(
        &format!("{label}, each tile"),
        "device",
        shape.bytes(),
        per,
        Some(&link),
    );
    report(
        &format!("{label}: barrier releases spread over"),
        "us",
        "device",
        Stats::of(runs.iter().map(|r| f.c.cycles_to_us(r.release_spread))),
    );
    report(
        &format!("{label}: list ends spread over"),
        "us",
        "device",
        Stats::of(runs.iter().map(|r| f.c.cycles_to_us(r.end_spread))),
    );
    let all: Vec<f64> = runs.iter().filter_map(|r| r.all_running).collect();
    if !all.is_empty() {
        let s = Stats::of(all.iter().map(|r| r / 1e9));
        println!(
            "MEASURE {label}: while every tile reads {:.1} GB/s (p10 {:.1}, p90 {:.1}, n {})",
            s.median,
            s.p10,
            s.p90,
            all.len()
        );
    }
    if runs.iter().all(|r| r.tenths.len() == 10) {
        let tenths: Vec<String> = (0..10)
            .map(|k| {
                let s = Stats::of(runs.iter().map(|r| r.tenths[k] / 1e9));
                format!("{:.0}", s.median)
            })
            .collect();
        println!(
            "MEASURE {label}: GB/s by tenth of the run {}",
            tenths.join(" ")
        );
    }
    report(
        &format!("{label}: requests that waited under the in-flight cap, per run"),
        "requests",
        "device",
        Stats::of(runs.iter().map(|r| r.stalls as f64)),
    );
    runs
}

/// Every tile's mover at once, against the card's GDDR6: how many movers it
/// takes to reach the ceiling, and what the ceiling is. Reads, writes, a mix,
/// and every tile on one channel.
#[test]
#[ignore = "benchmark"]
fn gddr_aggregate() {
    on_card(|d| {
        let t0 = Instant::now();
        let mover = bench_mover().0;
        let mut f = fleet_on(d, mover);
        let have = f.movers.len();
        println!(
            "MEASURE gddr_aggregate: {have} movers running, started in {:.1?}",
            t0.elapsed()
        );
        // Two tiles' ranges hold a pattern, checked after the read runs.
        let check = [0usize, have - 1];
        for &t in &check {
            for ch in f.dram.channels() {
                let data = pattern(1 << 20, t as u32 * 16 + ch.index() as u32 + 1);
                d.dram_write(
                    &f.w4,
                    ch.range(BASE + t as u64 * (1 << 20), 1 << 20).unwrap(),
                    &data,
                )
                .unwrap();
            }
        }
        // Every tile's L1 a known pattern before the writes (the reads
        // overwrite it).
        let src = pattern(L1_SPAN as usize, 5);
        let card = f.c.gddr_card();
        let chan = f.c.gddr_channel();
        // `AGG_TILES=4,120` runs only those counts.
        let counts: Vec<usize> = match std::env::var("AGG_TILES") {
            Ok(s) => s
                .split(',')
                .map(|n| n.trim().parse::<usize>().unwrap().min(have))
                .collect(),
            Err(_) => {
                let mut c: Vec<usize> = [1, 2, 4, 8, 16, 32, 64]
                    .into_iter()
                    .filter(|&n| n < have)
                    .collect();
                c.push(have);
                c
            }
        };
        // B reads and NC writes: each mix runs on the mover that has it
        // (`BENCH_MOVER=nc` for the writes). Reads and writes together are
        // what the streaming sweep measures.
        for mix in [Mix::Read, Mix::Write, Mix::OneChannel] {
            if (mix == Mix::Write) != (mover != dm::Mover::B) {
                println!(
                    "MEASURE skipping the {mix:?} mix on {:?}: B reads, NC writes",
                    mover.core
                );
                continue;
            }
            if mix == Mix::Write {
                for m in &f.movers {
                    d.write(&f.w, m.tile(), L1 as u64, &src).unwrap();
                }
            }
            let peak = if mix == Mix::OneChannel {
                chan.as_ref()
            } else {
                card.as_ref()
            };
            for &n in &counts {
                // `AGG_LEN` set (not the 64 KiB the baseline has) is part of the label.
                let shape = agg_shape();
                let label = if shape.len == AGG_LEN {
                    format!("gddr {mix:?} {n:>3} tiles")
                } else {
                    format!("gddr {mix:?} {n:>3} tiles, {} B entries", shape.len)
                };
                measure(d, &mut f, n, mix, shape, peak, &label);
            }
            if mix == Mix::Read {
                // The timed lists reuse L1 slots across channels, so which
                // entry's bytes a slot ends with is a race. The check runs a
                // tile's last four entries alone -- one slot each, through the
                // same mover -- and compares them with the GDDR they read.
                for &t in &check {
                    let list = agg_list(&f, t, have, Mix::Read, agg_shape());
                    let last = &list[list.len() - 4..];
                    f.movers[t].run_list(d, &f.w, last).unwrap();
                    let mut back = vec![0u8; L1_SPAN as usize];
                    d.l1_read(&f.w, f.movers[t].tile(), L1 as u64, &mut back)
                        .unwrap();
                    let len = agg_shape().len as usize;
                    for (k, e) in last.iter().enumerate() {
                        let ch = e[1];
                        let at = (e[3] as u64 - BASE - t as u64 * (1 << 20)) as usize;
                        let want = pattern(1 << 20, t as u32 * 16 + ch + 1);
                        let l1 = (e[4] - L1) as usize;
                        assert!(
                            back[l1..l1 + len] == want[at..at + len],
                            "tile {t}'s read entry {k} (ch {ch}, +{at:#x}) did not land"
                        );
                    }
                }
            }
        }
        // A tile's write landed: tile 0's first entry, its L1's first 64 KiB.
        if mover != dm::Mover::B {
            let list = agg_list(&f, 0, have, Mix::Write, Shape::AGG);
            let ch = f.dram.channel(list[1][1] as u8).unwrap();
            let mut back = vec![0u8; AGG_LEN as usize];
            d.dram_read(
                &f.w4,
                ch.range(list[1][3] as u64, AGG_LEN as u64).unwrap(),
                &mut back,
            )
            .unwrap();
            assert!(
                back[..] == src[..AGG_LEN as usize],
                "tile 0's write did not land"
            );
        }
        let bound = f.skew_bound.iter().copied().max().unwrap_or(0);
        println!(
            "MEASURE gddr_aggregate: 'together' spans carry up to {bound} cycles ({:.2} us) of counter-offset uncertainty",
            f.c.cycles_to_us(bound as f64)
        );
        let Fleet {
            w, movers, writers, ..
        } = f;
        for m in writers.into_iter().chain(movers) {
            let t = m.tile();
            d.write32(&w, t, m.mover().at(dm::TRACE), 0).unwrap();
            m.stop(d, &w).unwrap();
        }
    });
}

/// [`gddr_aggregate`]'s reads placed by where each tile sits: rotating over
/// every channel (as there), over its half's four ([`Mix::Column`]), or from
/// one channel just above it ([`Mix::Nearest`]). Whether the card-wide read
/// plateau (~400-430 GB/s from 16 tiles up, against 64 GB/s per channel that
/// one channel holds under 120 readers) is the crossing traffic's links.
/// `AGG_TILES` picks the tile counts, as there.
#[test]
#[ignore = "benchmark"]
fn gddr_aggregate_affinity() {
    on_card(|d| {
        let mut f = fleet(d);
        let shape = agg_shape();
        println!("MEASURE entries: {} x {} B", shape.entries, shape.len);
        let have = f.movers.len();
        let card = f.c.gddr_card();
        let counts: Vec<usize> = match std::env::var("AGG_TILES") {
            Ok(s) => s
                .split(',')
                .map(|n| n.trim().parse::<usize>().unwrap().min(have))
                .collect(),
            Err(_) => vec![8, 16, 32, 64, have],
        };
        let mut load = [0usize; 8];
        for &(ch, _) in &nearest(&f, have) {
            load[ch as usize] += 1;
        }
        let west = f.raw.iter().filter(|r| r.0 < DRAM_MID_X).count();
        let near = nearest(&f, have);
        for ch in 0..8u8 {
            let rows: Vec<String> = (0..have)
                .filter(|&t| near[t].0 == ch)
                .map(|t| {
                    format!(
                        "{}->{}",
                        f.raw[t].1,
                        DRAM_RAW_Y[(ch % 4) as usize][near[t].1 as usize]
                    )
                })
                .collect();
            println!(
                "MEASURE affinity: channel {ch}: tile row->endpoint row {}",
                rows.join(" ")
            );
        }
        println!(
            "MEASURE affinity: {have} tiles, {west} west of X {DRAM_MID_X}; nearest's tiles per channel {load:?}"
        );
        let mixes: Vec<Mix> = match std::env::var("AGG_MIXES") {
            Ok(s) if s == "nearest" => vec![Mix::Nearest, Mix::NearestBothPorts],
            Ok(s) if s == "read" => vec![Mix::Read],
            _ => vec![Mix::Read, Mix::Column, Mix::Nearest, Mix::NearestBothPorts],
        };
        // `AGG_CAP` (`env_cap`): whether fewer in flight per tile evens out
        // the NoC's service between tiles.
        let cap = env_cap();
        for m in &f.movers {
            m.set_in_flight_cap(d, &f.w, cap).unwrap();
        }
        println!("MEASURE affinity: in-flight cap {cap}");
        for mix in mixes {
            for &n in &counts {
                measure(
                    d,
                    &mut f,
                    n,
                    mix,
                    shape,
                    card.as_ref(),
                    &format!("gddr {mix:?} {n:>3} tiles"),
                );
            }
            // Each checked tile's last entries, alone, against a pattern in
            // the GDDR they name: four, or as many as hold distinct slots of
            // the L1 ring (two at 128 KiB).
            let keep = 4.min((L1_SPAN / shape.len) as usize).max(1);
            for t in [0usize, have - 1] {
                let list = agg_list(&f, t, have, mix, shape);
                let last = &list[list.len() - keep..];
                let mut want = Vec::new();
                for (k, e) in last.iter().enumerate() {
                    let ch = f.dram.channel(e[1] as u8).unwrap();
                    let p = pattern(shape.len as usize, (t * 16 + k) as u32 + 7);
                    d.dram_write(&f.w4, ch.range(e[3] as u64, shape.len as u64).unwrap(), &p)
                        .unwrap();
                    want.push(p);
                }
                f.movers[t].run_list(d, &f.w, last).unwrap();
                let mut back = vec![0u8; L1_SPAN as usize];
                d.l1_read(&f.w, f.movers[t].tile(), L1 as u64, &mut back)
                    .unwrap();
                for (k, e) in last.iter().enumerate() {
                    let l1 = (e[4] - L1) as usize;
                    assert!(
                        back[l1..l1 + shape.len as usize] == want[k][..],
                        "{mix:?}: tile {t}'s read entry {k} did not land"
                    );
                }
            }
        }
        let Fleet { w, movers, .. } = f;
        for m in movers {
            let t = m.tile();
            m.set_in_flight_cap(d, &w, dm::TILE_IN_FLIGHT_CAP).unwrap();
            d.write32(&w, t, dm::TRACE, 0).unwrap();
            m.stop(d, &w).unwrap();
        }
    });
}

/// tt-metal's Blackhole CI bound on the adjacent-core DRAM read, in GB/s
/// (`tests/scripts/test_moreh_microbenchmark.py`, `test_dram_read_all_core`:
/// `490.0 <= throughput <= 512.0`, decimal GB/s from the kernel's device
/// duration over all the bytes of the buffer).
const GATE_LOWER: f64 = 490.0;
const GATE_UPPER: f64 = 512.0;

/// One of the gate's data formats: the packet a reader moves (tt-metal's
/// `get_max_page_size_and_num_pages`: the most whole tiles in one 16 KiB NoC
/// burst) and the bytes each of the eight readers streams in the CI's shape
/// (`test_dram_read_all_core`, Blackhole rows: `k` 524,288, `n` 1,024 or
/// 2,048, 8 banks; the last is the padded FF1 shape, `k` 2,048, `n` 3,840).
struct AdjFormat {
    name: &'static str,
    page: u32,
    /// Bytes a bank holds of the buffer, which its reader reads.
    per_bank: u64,
}

const ADJ_FORMATS: [AdjFormat; 4] = [
    // BFP8, 1,088-byte tiles: 15 to a packet.
    AdjFormat {
        name: "bfp8",
        page: 15 * 1088,
        per_bank: 524_288 * 1088 / 8,
    },
    // BF16, 2,048-byte tiles: 8 to a packet.
    AdjFormat {
        name: "bf16",
        page: 8 * 2048,
        per_bank: 524_288 * 1024 * 2 / 8,
    },
    // BFP4, 576-byte tiles: 28 to a packet.
    AdjFormat {
        name: "bfp4",
        page: 28 * 576,
        per_bank: 524_288 * 2048 * 576 / 1024 / 8,
    },
    // BF16, `k` 2,048, `n` 3,840: under 2 MiB a bank.
    AdjFormat {
        name: "ff1",
        page: 8 * 2048,
        per_bank: 2048 * 3840 * 2 / 8,
    },
];

/// A reader's list for `fmt`: `stream` makes each entry as many whole
/// packets as fit in 128 KiB (the mover splits it into NoC packets as it
/// does every long entry); otherwise one entry is one tt-metal packet. A list
/// holds at most `dm::LIST_MAX` entries, so the long formats stream a part of
/// what the gate reads (a few MiB a bank with packet entries, under 64 MiB
/// with long ones, against 68-128 MiB): the span is still 0.1-1 ms, and the
/// ramp is a few microseconds of it.
fn adj_shape(fmt: &AdjFormat, stream: bool) -> Shape {
    let len = if stream {
        fmt.page * (131_072 / fmt.page)
    } else {
        fmt.page
    };
    Shape {
        entries: ((fmt.per_bank / len as u64) as u32).clamp(1, dm::LIST_MAX - 2),
        len,
    }
}

/// Each reader's last entries, alone: GDDR holds a pattern of its own at
/// them, and the L1 slots they land in must hold it. A reader that read the
/// wrong channel, or a list that ended before its bytes landed, fails here.
fn adj_check(d: &mut Dev<'_>, f: &mut Fleet, shape: Shape) {
    let keep = ((L1_SPAN / shape.len) as usize)
        .min(4)
        .min(shape.entries as usize);
    for t in 0..8usize {
        let list = agg_list(f, t, 8, Mix::Adjacent, shape);
        let last = &list[list.len() - keep..];
        let mut want = Vec::new();
        for (k, e) in last.iter().enumerate() {
            let ch = f.dram.channel(e[1] as u8).unwrap();
            let p = pattern(shape.len as usize, (t * 16 + k) as u32 + 7);
            d.dram_write(&f.w4, ch.range(e[3] as u64, shape.len as u64).unwrap(), &p)
                .unwrap();
            want.push(p);
        }
        f.movers[t].run_list(d, &f.w, last).unwrap();
        let mut back = vec![0u8; L1_SPAN as usize];
        d.l1_read(&f.w, f.movers[t].tile(), L1 as u64, &mut back)
            .unwrap();
        for (k, e) in last.iter().enumerate() {
            let l1 = (e[4] - L1) as usize;
            assert!(
                back[l1..l1 + shape.len as usize] == want[k][..],
                "channel {t}'s read entry {k} did not land"
            );
        }
    }
}

/// tt-metal's Blackhole DRAM read gate (`8_dram_adjacent_core_read`, run by
/// CI as `test_dram_read_all_core`), on our mover: eight readers, one a DRAM
/// channel, each on the tile beside its channel's NoC #0 endpoint
/// ([`adjacent_tiles`]) and each reading only its own channel from its base,
/// through the endpoint tt-metal gives NoC #0 ([`ADJ_PORT`]). The metric is
/// the gate's: every byte over the first start to the last end of the eight
/// (here on tile 0's clock, each tile's events less its measured offset),
/// decimal GB/s, against `490 <= x <= 512`.
///
/// What differs, so the number is read for what it is:
/// - tt-metal's reader is a compiled kernel keeping up to two 1 MiB blocks of
///   packets in flight on three transaction IDs and a static virtual channel
///   (`bank & 3`); ours is the mover firmware with an in-flight cap
///   (`AGG_CAP`, `ADJ_CAPS`) and the NoC's own virtual-channel choice.
/// - A list holds `dm::LIST_MAX` entries ([`adj_shape`]), so each reader
///   streams 8-64 MiB, not 68-128.
/// - tt-metal reserves cores for fast dispatch and starts the eight through a
///   dispatch command; ours start from a barrier released by a counter.
///
/// Reports each configuration's `together` (the gate's metric) through
/// `measure`, then the verdict of each format as shipped (packet entries, the
/// mover's default cap) and at its best. `ADJ_GATE=1` fails the test below
/// 490 GB/s at the best; above 512 (by more than 2%) it always fails, since a
/// list cannot end before its data lands.
///
/// `ADJ_FORMATS=bf16,ff1` picks formats, `ADJ_ENTRY=page|stream` one entry
/// shape (default both), `ADJ_CAPS=8,32,0` the in-flight caps (0 is the
/// mover's maximum, 128). One tile reads 16 KiB packets at ~58 GB/s, under the 61 GB/s a
/// bank must supply.
#[test]
#[ignore = "benchmark"]
fn gddr_adjacent_banks() {
    on_card(|d| {
        let mut f = fleet(d);
        let adj = adjacent_tiles(&f);
        move_to_front(&mut f, &adj);
        for c in 0..8usize {
            let (x, y) = f.raw[c];
            let port = ADJ_PORT[c];
            println!(
                "MEASURE adjacent: channel {c} through endpoint {port} (raw y {}), read by the tile at raw ({x},{y})",
                DRAM_RAW_Y[c % 4][port as usize]
            );
        }
        let card = f.c.gddr_card();
        let list = |var: &str| std::env::var(var).ok();
        let formats: Vec<&AdjFormat> = match list("ADJ_FORMATS") {
            Some(s) => s
                .split(',')
                .map(|n| {
                    ADJ_FORMATS
                        .iter()
                        .find(|f| f.name == n.trim())
                        .unwrap_or_else(|| panic!("ADJ_FORMATS: no format `{n}`"))
                })
                .collect(),
            None => ADJ_FORMATS.iter().collect(),
        };
        let modes: Vec<bool> = match list("ADJ_ENTRY").as_deref() {
            Some("page") => vec![false],
            Some("stream") => vec![true],
            None => vec![false, true],
            Some(v) => panic!("ADJ_ENTRY={v}: expected page or stream"),
        };
        let caps: Vec<u32> = match list("ADJ_CAPS") {
            Some(s) => s.split(',').map(|c| c.trim().parse().unwrap()).collect(),
            None => vec![dm::TILE_IN_FLIGHT_CAP, 32, 0],
        };
        let ceiling = card.as_ref().map_or(GATE_UPPER * 1e9, |p| p.bytes_per_sec);
        let mut results: Vec<(&str, bool, u32, f64)> = Vec::new();
        for fmt in &formats {
            for &stream in &modes {
                let shape = adj_shape(fmt, stream);
                let entry = if stream { "stream" } else { "page" };
                println!(
                    "MEASURE adjacent {}: {} entries x {} B = {:.2} MiB a bank (the gate reads {:.1} MiB)",
                    fmt.name,
                    shape.entries,
                    shape.len,
                    shape.bytes() / (1 << 20) as f64,
                    fmt.per_bank as f64 / (1 << 20) as f64
                );
                for &cap in &caps {
                    for m in &f.movers[..8] {
                        m.set_in_flight_cap(d, &f.w, cap).unwrap();
                    }
                    let shown = if cap == 0 { 128 } else { cap };
                    let label = format!("gddr adjacent {} {entry} cap {shown}", fmt.name);
                    let runs = measure(d, &mut f, 8, Mix::Adjacent, shape, card.as_ref(), &label);
                    let gbs = Stats::of(runs.iter().map(|r| r.together / 1e9)).median;
                    assert!(
                        gbs * 1e9 <= ceiling * 1.02,
                        "{label}: {gbs:.1} GB/s is over the card's {:.1}: a list ended before its data landed",
                        ceiling / 1e9
                    );
                    println!(
                        "MEASURE adjacent gate: {label}: {gbs:.1} GB/s, {} {GATE_LOWER:.0}",
                        if gbs >= GATE_LOWER { ">=" } else { "<" }
                    );
                    results.push((fmt.name, stream, cap, gbs));
                }
                adj_check(d, &mut f, shape);
            }
        }
        println!(
            "MEASURE adjacent gate: tt-metal Blackhole bound {GATE_LOWER:.0} <= GB/s <= {GATE_UPPER:.0}; mover default cap {}",
            dm::TILE_IN_FLIGHT_CAP
        );
        let mut failed = Vec::new();
        for fmt in &formats {
            let of = |f: &&(&str, bool, u32, f64)| f.0 == fmt.name;
            let best = results.iter().filter(of).max_by(|a, b| a.3.total_cmp(&b.3));
            let shipped = results
                .iter()
                .filter(of)
                .find(|r| !r.1 && r.2 == dm::TILE_IN_FLIGHT_CAP);
            let verdict = |g: f64| if g >= GATE_LOWER { "PASS" } else { "FAIL" };
            if let Some(&(_, stream, cap, g)) = best {
                println!(
                    "MEASURE adjacent gate: {}: best {g:.1} GB/s ({}, cap {}) {}",
                    fmt.name,
                    if stream { "stream" } else { "page" },
                    if cap == 0 { 128 } else { cap },
                    verdict(g)
                );
                if g < GATE_LOWER {
                    failed.push(fmt.name);
                }
            }
            if let Some(&(_, _, _, g)) = shipped {
                println!(
                    "MEASURE adjacent gate: {}: as shipped (page entries, cap {}) {g:.1} GB/s {}",
                    fmt.name,
                    dm::TILE_IN_FLIGHT_CAP,
                    verdict(g)
                );
            }
        }
        let Fleet { w, movers, .. } = f;
        for m in movers {
            let t = m.tile();
            m.set_in_flight_cap(d, &w, dm::TILE_IN_FLIGHT_CAP).unwrap();
            d.write32(&w, t, dm::TRACE, 0).unwrap();
            m.stop(d, &w).unwrap();
        }
        if std::env::var("ADJ_GATE").as_deref() == Ok("1") {
            assert!(
                failed.is_empty(),
                "under {GATE_LOWER} GB/s at best: {failed:?}"
            );
        }
    });
}

/// F27's first question (`docs/guide/matmul.md`): does a channel still
/// give its ~64 GB/s when 2, 4 or 8 tiles beside it share it, and at decode's one-tile entries,
/// and what does today's decode deal ([`Mix::Decode`]) read at on the same card.
///
/// - **Decode** first (the fleet in the grid's order, as a session deals units): `DECODE_UNITS`
///   (default `64,96`) units, `DECODE_NC` columns a unit (default 2, `gate|up`'s), one BF16 tile
///   slot (2,112 B) an entry.
/// - **Decode contiguous** (H11's bound, 2026-10-31): the same units and bytes a unit, each unit's
///   share contiguous in one channel ([`Mix::DecodeContiguous`]), at `DECODE_LENS` (default
///   `2112,16384,65536`) bytes an entry. Prediction: at 16 KiB and cap 2, ≥ 490 GB/s with list ends
///   within 10% of the run; kill: < 470 GB/s, or ends spread like the deal's. Result (`1793463838`,
///   card 1): missed; 64 units 395 -> 499 GB/s at 16 KiB but ends over 28-90 us, and the 96-unit
///   deal already reads ~499 evenly (`docs/learnings/performance-log.md`, "H11's bound").
/// - **Banked** (`BANK_READERS=none` skips it): `BANK_READERS` (default `1,2,4,8`) tiles a channel ([`banked_tiles`]), each
///   streaming its own share of its channel through its nearest NoC #0 endpoint, at
///   `BANK_LENS` (default `2112,16384,131072`) bytes an entry.
///
/// Each at the in-flight caps `BANK_CAPS` (default `3,8`: a BF16 weight stream's and the mover's).
/// The metric is the adjacent gate's: every byte over the first start to the last end. A rate past
/// the card's ceiling fails (a list that ended before its data landed).
///
/// Decision rule (set before running): A2 if 8 readers a channel reach 465 GB/s at 2,112-byte
/// entries and the decode deal is at most 430; A3 first if only long entries reach 465.
#[test]
#[ignore = "benchmark"]
fn gddr_readers_by_channel() {
    on_card(|d| {
        let mut f = fleet(d);
        let card = f.c.gddr_card();
        let ceiling = card.as_ref().map_or(GATE_UPPER * 1e9, |p| p.bytes_per_sec);
        let list = |var: &str, default: &str| -> Vec<u32> {
            std::env::var(var)
                .unwrap_or_else(|_| default.into())
                .split(',')
                .map(|v| v.trim().parse().unwrap())
                .collect()
        };
        let caps = list("BANK_CAPS", "3,8");
        let entries_for = |len: u32| ((8u32 << 20) / len).clamp(1, dm::LIST_MAX - 2);
        let run = |d: &mut Dev<'_>, f: &mut Fleet, n: usize, mix: Mix, shape: Shape, what: &str| {
            for &cap in &caps {
                for m in &f.movers[..n] {
                    m.set_in_flight_cap(d, &f.w, cap).unwrap();
                }
                let label = format!("gddr {what} cap {cap}");
                let runs = measure(d, f, n, mix, shape, card.as_ref(), &label);
                let gbs = Stats::of(runs.iter().map(|r| r.together / 1e9)).median;
                assert!(
                    gbs * 1e9 <= ceiling * 1.02,
                    "{label}: {gbs:.1} GB/s is over the card's {:.1}",
                    ceiling / 1e9
                );
                println!("MEASURE by channel: {label}: {gbs:.1} GB/s");
            }
        };
        let nc = list("DECODE_NC", "2")[0];
        for units in list("DECODE_UNITS", "64,96") {
            let units = units as usize;
            assert!(
                units <= f.movers.len(),
                "{units} units, {} tiles",
                f.movers.len()
            );
            let len = tt_isa::dm::BF16_TILE_SLOT as u32;
            let shape = Shape {
                entries: (dm::LIST_MAX - 2) / nc * nc,
                len,
            };
            let mix = Mix::Decode { nc: nc as u8 };
            run(
                d,
                &mut f,
                units,
                mix,
                shape,
                &format!("decode {units} units {nc} columns {len} B"),
            );
            // H11's bound: the same units and bytes a unit (or `DECODE_BYTES`, comma-separated:
            // a product's bytes a unit, item 2b's stream time), each unit's share contiguous in
            // one channel, read in `DECODE_LENS`-byte entries.
            for bytes in list("DECODE_BYTES", &shape.bytes().to_string()) {
                for len in list("DECODE_LENS", "2112,16384,65536") {
                    let shape = Shape {
                        entries: bytes.div_ceil(len).clamp(1, dm::LIST_MAX - 2),
                        len,
                    };
                    run(
                        d,
                        &mut f,
                        units,
                        Mix::DecodeContiguous,
                        shape,
                        &format!(
                            "decode contiguous {units} units {len} B, {} B a unit",
                            shape.bytes()
                        ),
                    );
                }
            }
        }
        if std::env::var("BANK_READERS").is_ok_and(|v| v == "none") {
            return;
        }
        for r in list("BANK_READERS", "1,2,4,8") {
            let tiles = banked_tiles(&f, r as usize);
            move_to_front(&mut f, &tiles);
            for c in 0..8usize {
                let at: Vec<String> = (0..r as usize)
                    .map(|k| {
                        let t = c * r as usize + k;
                        format!("{:?} port {}", f.raw[t], nearest_port(&f, t, c as u8))
                    })
                    .collect();
                println!(
                    "MEASURE by channel: {r} a channel: channel {c} read by {}",
                    at.join(", ")
                );
            }
            // `BANK_BYTES` (comma-separated, bytes a reader): a product's own bytes over `8 r`
            // readers, against `DECODE_BYTES` over the deal's units (H17 in
            // `docs/learnings/dataflow-compiler.md`); unset, `entries_for` a list.
            let bytes = std::env::var("BANK_BYTES")
                .ok()
                .map(|_| list("BANK_BYTES", "0"))
                .unwrap_or_default();
            for len in list("BANK_LENS", "2112,16384,131072") {
                let sizes: Vec<u32> = match bytes.is_empty() {
                    true => vec![entries_for(len)],
                    false => bytes
                        .iter()
                        .map(|&b| b.div_ceil(len).clamp(1, dm::LIST_MAX - 2))
                        .collect(),
                };
                for entries in sizes {
                    let shape = Shape { entries, len };
                    let what =
                        format!("banked {r} a channel {len} B, {} B a reader", shape.bytes());
                    run(
                        d,
                        &mut f,
                        8 * r as usize,
                        Mix::Banked(r as u8),
                        shape,
                        &what,
                    );
                }
            }
        }
    });
}

/// What a blocked product's own reads run at with nothing else on the card ([`Block`]): `BLOCKS`
/// (default Muse Glimmer's `gate|up`, `down` and head), each `units:cols:kt:k[:piece[:flags]]`, the
/// piece in bytes (default 16,384, the mover's), the flags `n` (no wait between
/// chunks) and `r` (each unit starts at a chunk of its own), at the in-flight caps `BLOCK_CAPS`
/// (default `3,8`).
#[test]
#[ignore = "benchmark"]
fn gddr_block_reads() {
    on_card(|d| {
        let mut f = fleet(d);
        let card = f.c.gddr_card();
        let var = |v: &str, default: &str| std::env::var(v).unwrap_or_else(|_| default.into());
        for spec in var("BLOCKS", "90:7:32:208,52:4:64:208,96:33:8:104").split(',') {
            let p: Vec<&str> = spec.trim().split(':').collect();
            let num = |i: usize| p[i].parse::<u32>().unwrap();
            let flags = p.get(5).copied().unwrap_or("");
            let block = Block {
                cols: num(1),
                kt: num(2),
                k: num(3),
                piece: p.get(4).map_or(16384, |v| v.parse().unwrap()),
                waits: !flags.contains('n'),
                rotated: flags.contains('r'),
            };
            let shape = Shape {
                entries: block.cols * block.k,
                len: Block::SLOT,
            };
            for cap in var("BLOCK_CAPS", "3,8").split(',') {
                let units = num(0) as usize;
                for m in &f.movers[..units] {
                    m.set_in_flight_cap(d, &f.w, cap.parse().unwrap()).unwrap();
                }
                let label = format!("block {spec} cap {cap}");
                let runs = measure(
                    d,
                    &mut f,
                    units,
                    Mix::Block(block),
                    shape,
                    card.as_ref(),
                    &label,
                );
                let gbs = Stats::of(runs.iter().map(|r| r.together / 1e9)).median;
                println!("MEASURE block reads: {spec} cap {cap}: {gbs:.1} GB/s");
            }
        }
    });
}

/// One unit's GDDR read rate against its
/// requests in flight and their size, alone and with up to every tile reading at once, by the
/// channel each reads (reads on NoC #0 only: B's, through the endpoints NoC #0 owns).
///
/// Each unit streams a decode product's share of a weight ([`UnitStream`]: contiguous in one
/// channel, as weights laid by column are), plain `READ`s of `UNIT_LENS` bytes (default 1,152, a
/// BFP8 tile slot; 4,608; 16 KiB; 64 KiB) under the in-flight caps `UNIT_CAPS` (default
/// `1,2,4,8`: NoC requests of at most 16 KiB in flight, so a 64 KiB entry is four), `UNIT_BYTES` a
/// unit (default `73728,294912`: a BFP8 column at `K` = 2,048 and 8,192, `o`'s and `down`'s), on
/// `UNIT_COUNTS` units (default `1,8,32,64,all`), the fleet in the grid's order as a session deals
/// units. One unit is run on each channel in turn (`UNIT_CHANNELS`, default all eight).
///
/// Prints per configuration `MEASURE unit-read ...`: the units' median rate (p10, p90), the card's,
/// and the latency Little's law gives at the cap's bytes in flight (`cap * min(len, 16 KiB)` over
/// the median unit's rate: the read's latency if the depth binds, larger if issue does); with more
/// than one unit, each channel's median unit. The `profile` image is needed (the spans are the
/// movers' stamps). A plain `READ` costs the mover ~359 cycles to issue
/// (`silicon_probe_read_loop`), a `GATHER`'s tile ~214: the tile-sized rows bound a gather's
/// from below. Validated outside the timing: unit 0's and the last unit's rings hold their shares'
/// last entries, byte for byte; a rate past the card's ceiling fails.
///
/// `cargo xtask bench --feature profile --release --device 0 --filter
/// silicon_bench_memory::decode_unit_read_rate`
#[test]
#[ignore = "benchmark"]
fn decode_unit_read_rate() {
    on_card(|d| {
        let mut f = fleet(d);
        let have = f.movers.len();
        let card = f.c.gddr_card();
        let ceiling = card.as_ref().map_or(GATE_UPPER * 1e9, |p| p.bytes_per_sec);
        let list = |var: &str, default: &str| -> Vec<u32> {
            std::env::var(var)
                .unwrap_or_else(|_| default.into())
                .split(',')
                .map(|v| match v.trim() {
                    "all" => have as u32,
                    v => v.parse().unwrap(),
                })
                .collect()
        };
        let slot = tt_isa::format::TileFormat::BFP8.slot_bytes() as u32;
        let caps = list("UNIT_CAPS", "1,2,4,8");
        let lens = list("UNIT_LENS", &format!("{slot},{},16384,65536", 4 * slot));
        let shares = list("UNIT_BYTES", "73728,294912");
        let counts: Vec<usize> = list("UNIT_COUNTS", "1,8,32,64,all")
            .into_iter()
            .map(|n| {
                assert!(n as usize <= have, "{n} units, {have} tiles");
                n as usize
            })
            .collect();
        let lone: Vec<u8> = list("UNIT_CHANNELS", "0,1,2,3,4,5,6,7")
            .into_iter()
            .map(|c| c as u8)
            .collect();
        let at = StreamRegion {
            base: BASE,
            l1: L1,
            l1_span: L1_SPAN,
        };
        // Every configuration, built (and so checked) before the card reads anything.
        let mut runs = Vec::new();
        for &bytes in &shares {
            for &len in &lens {
                for &n in &counts {
                    let shifts = if n == 1 { lone.clone() } else { vec![0] };
                    for shift in shifts {
                        runs.push(
                            UnitStream::new(n, bytes, len, shift, at)
                                .unwrap_or_else(|e| panic!("{e}")),
                        );
                    }
                }
            }
        }
        // What every channel holds from `BASE`: each read lands known bytes.
        let chans: Vec<_> = f.dram.channels().collect();
        assert_eq!(chans.len(), 8, "the layout deals over eight channels");
        let extent = runs.iter().map(UnitStream::extent).max().unwrap();
        let data: Vec<Vec<u8>> = (0..8)
            .map(|c| pattern(extent as usize, 0x13d0 + c as u32))
            .collect();
        for (c, ch) in chans.iter().enumerate() {
            d.dram_write(&f.w4, ch.range(BASE, extent).unwrap(), &data[c])
                .unwrap();
        }
        println!(
            "MEASURE unit-read: {have} tiles; caps {caps:?}, entries {lens:?} B, {shares:?} B a \
             unit, units {counts:?}, a lone unit on channels {lone:?}"
        );
        for s in runs {
            let n = s.units;
            let shape = Shape {
                entries: s.entries,
                len: s.len,
            };
            let what = format!(
                "unit-read {n} units{} {} B entries, {} B a unit",
                if n == 1 {
                    format!(" (channel {})", s.channel(0))
                } else {
                    String::new()
                },
                s.len,
                s.bytes()
            );
            for &cap in &caps {
                for m in &f.movers[..n] {
                    m.set_in_flight_cap(d, &f.w, cap).unwrap();
                }
                let label = format!("{what}, cap {cap}");
                let got = measure(d, &mut f, n, Mix::Unit(s), shape, card.as_ref(), &label);
                let card_gbs = Stats::of(got.iter().map(|r| r.together / 1e9)).median;
                assert!(
                    card_gbs * 1e9 <= ceiling * 1.02,
                    "{label}: {card_gbs:.1} GB/s is over the card's {:.1}",
                    ceiling / 1e9
                );
                // Each unit's median over the runs, then the units'.
                let unit: Vec<f64> = (0..n)
                    .map(|t| Stats::of(got.iter().map(|r| r.rates[t] / 1e9)).median)
                    .collect();
                let u = Stats::of(unit.iter().copied());
                // Requests in flight at most: the cap (0 is the NIU's own), or every request.
                let piece = s.len.min(niu::MAX_REQUEST_BYTES);
                let depth = if cap == 0 {
                    niu::MAX_IN_FLIGHT as u32
                } else {
                    cap
                };
                let in_flight = depth.min(s.entries * s.len.div_ceil(piece)) * piece;
                println!(
                    "MEASURE {label}: a unit {:.2} GB/s (p10 {:.2}, p90 {:.2}), the card {card_gbs:.1} \
                     GB/s, {in_flight} B in flight -> {:.2} us a read by Little's law",
                    u.median,
                    u.p10,
                    u.p90,
                    in_flight as f64 / (u.median * 1e3)
                );
                if n > 1 {
                    let by: Vec<String> = (0..8)
                        .map(|c| {
                            let of: Vec<f64> = (0..n)
                                .filter(|&t| s.channel(t) == c)
                                .map(|t| unit[t])
                                .collect();
                            if of.is_empty() {
                                "-".into()
                            } else {
                                format!("{:.2}", Stats::of(of).median)
                            }
                        })
                        .collect();
                    println!(
                        "MEASURE {label}: a unit by channel 0-7 (median GB/s) {}",
                        by.join(" ")
                    );
                }
            }
            // The bytes landed: the first and last unit's rings hold their shares' last lap.
            for t in [0, n - 1] {
                let at_tile = f.movers[t].tile();
                let mut ring = vec![0u8; L1_SPAN as usize];
                d.l1_read(&f.w, at_tile, L1 as u64, &mut ring).unwrap();
                let c = s.channel(t);
                for i in s.last() {
                    let at = (s.slot(i) - L1) as usize;
                    let from = (s.offset(t, i) - BASE) as usize;
                    assert!(
                        ring[at..at + s.len as usize] == data[c][from..from + s.len as usize],
                        "{what}: unit {t}'s entry {i} did not land"
                    );
                }
            }
        }
        for m in &f.movers {
            m.set_in_flight_cap(d, &f.w, dm::TILE_IN_FLIGHT_CAP)
                .unwrap();
        }
    });
}

/// [`gddr_aggregate`]'s writes, and its reads and writes mixed, with the
/// writes on each NIU (`tt_isa::dm::WRITE_NOC`; reads are always NoC #0's).
/// Each GDDR endpoint is one NoC's (`DramChannel::owns`), so the mixes with
/// writes on NoC #1 put both NoCs on the card at once without sharing an
/// endpoint -- the SYS-1419 hang needs one endpoint fed by both. The writes
/// are NC's, the only mover with NoC #1 writes, in B's packets
/// ([`agg_write_lists`]). `AGG_TILES` picks the tile counts, as there.
#[test]
#[ignore = "benchmark"]
fn gddr_aggregate_nocs() {
    on_card(|d| {
        let mut f = fleet_on(d, dm::Mover::NC);
        let shape = agg_shape();
        println!("MEASURE entries: {} x {} B", shape.entries, shape.len);
        let have = f.movers.len();
        let card = f.c.gddr_card();
        let counts: Vec<usize> = match std::env::var("AGG_TILES") {
            Ok(s) => s
                .split(',')
                .map(|n| n.trim().parse::<usize>().unwrap().min(have))
                .collect(),
            Err(_) => vec![1, 4, 16, 64, have],
        };
        let src = pattern(L1_SPAN as usize, 5);
        // `AGG_CAP`, as in `gddr_aggregate_affinity`.
        let cap = env_cap();
        // The writes are NC's (in B's packets): its cap and its NoC.
        for m in &f.writers {
            d.write(&f.w, m.tile(), L1 as u64, &src).unwrap();
            m.set_in_flight_cap(d, &f.w, cap).unwrap();
        }
        println!("MEASURE nocs: in-flight cap {cap}");
        for noc in [WriteNoc::Noc0, WriteNoc::Noc1, WriteNoc::Alternate] {
            for m in &f.writers {
                m.set_write_noc(d, &f.w, noc).unwrap();
            }
            let mixes: Vec<Mix> = match std::env::var("AGG_MIXES") {
                Ok(s) if s == "onechannel" => vec![Mix::OneChannelWrite],
                _ => vec![Mix::Write, Mix::OneChannelWrite],
            };
            for mix in mixes {
                let peak = if mix == Mix::OneChannelWrite {
                    f.c.gddr_channel()
                } else {
                    card.clone()
                };
                for &n in &counts {
                    measure(
                        d,
                        &mut f,
                        n,
                        mix,
                        shape,
                        peak.as_ref(),
                        &format!("gddr {mix:?} writes on {noc:?} {n:>3} tiles"),
                    );
                }
            }
            // A write through `noc` lands: tile 0's first write entry, run
            // alone (a packet of its own, on B) from a known L1.
            let list = agg_list(&f, 0, have, Mix::Write, shape);
            d.write(&f.w, f.movers[0].tile(), L1 as u64, &src).unwrap();
            f.movers[0]
                .run_list(d, &f.w, &write_packet(&list[1..2], None))
                .unwrap();
            let ch = f.dram.channel(list[1][1] as u8).unwrap();
            let mut back = vec![0u8; shape.len as usize];
            d.dram_read(
                &f.w4,
                ch.range(list[1][3] as u64, shape.len as u64).unwrap(),
                &mut back,
            )
            .unwrap();
            assert!(
                back[..] == src[..shape.len as usize],
                "{noc:?}: tile 0's write did not land"
            );
        }
        let Fleet {
            w, movers, writers, ..
        } = f;
        for m in writers {
            m.set_write_noc(d, &w, Niu::Noc0).unwrap();
            m.set_in_flight_cap(d, &w, dm::TILE_IN_FLIGHT_CAP).unwrap();
            m.stop(d, &w).unwrap();
        }
        for m in movers {
            d.write32(&w, m.tile(), dm::Mover::B.at(dm::TRACE), 0)
                .unwrap();
            m.stop(d, &w).unwrap();
        }
    });
}

/// More than the NIU's 8-bit counter holds, under the worst contention:
/// every tile reading 300 x 16 KiB -- 300 requests a list -- from one
/// channel. The in-flight cap (`tt_isa::noc::niu::InFlight`) must engage,
/// and the card's total must stay at or under the channel's ceiling: a list
/// reported done before its data landed would show as more than the channel
/// can carry. Each checked tile's last entries are then run alone and their
/// bytes compared.
#[test]
#[ignore = "benchmark"]
fn gddr_in_flight() {
    on_card(|d| {
        let mut f = fleet(d);
        let have = f.movers.len();
        let shape = Shape {
            entries: 300,
            len: 16384,
        };
        let chan = f.c.gddr_channel();
        let per_tile = shape.bytes() as usize;
        let check = [0usize, have - 1];
        let ch0 = f.dram.channels().next().unwrap();
        for &t in &check {
            let data = pattern(per_tile, t as u32 + 101);
            d.dram_write(
                &f.w4,
                ch0.range(BASE + (t * per_tile) as u64, per_tile as u64)
                    .unwrap(),
                &data,
            )
            .unwrap();
        }
        let runs = measure(
            d,
            &mut f,
            have,
            Mix::OneChannel,
            shape,
            chan.as_ref(),
            &format!(
                "gddr in flight {have:>3} tiles x {} x {} B, one channel",
                shape.entries, shape.len
            ),
        );
        let stalls: u64 = runs.iter().map(|r| r.stalls).sum();
        assert!(
            stalls > 0,
            "300 requests a tile on one channel never reached the in-flight cap"
        );
        let ceiling = chan.as_ref().unwrap().bytes_per_sec;
        for r in &runs {
            assert!(
                r.together <= ceiling * 1.02,
                "{:.1} GB/s through one channel of {:.1}: a list ended before its data landed",
                r.together / 1e9,
                ceiling / 1e9
            );
        }
        for &t in &check {
            let list = agg_list(&f, t, have, Mix::OneChannel, shape);
            let last = &list[list.len() - (L1_SPAN / shape.len) as usize..];
            f.movers[t].run_list(d, &f.w, last).unwrap();
            let mut back = vec![0u8; L1_SPAN as usize];
            d.l1_read(&f.w, f.movers[t].tile(), L1 as u64, &mut back)
                .unwrap();
            let want = pattern(per_tile, t as u32 + 101);
            for e in last {
                let at = (e[3] as u64 - BASE) as usize - t * per_tile;
                let l1 = (e[4] - L1) as usize;
                assert!(
                    back[l1..l1 + shape.len as usize] == want[at..at + shape.len as usize],
                    "tile {t}: the entry at +{at:#x} did not land"
                );
            }
        }
        let Fleet { w, movers, .. } = f;
        for m in movers {
            let t = m.tile();
            d.write32(&w, t, dm::TRACE, 0).unwrap();
            m.stop(d, &w).unwrap();
        }
    });
}

/// How a tile copies GDDR -> L1 -> GDDR, block by block ([`copy_lists`]): B
/// reads each block into L1 and NC writes it out, a transfer packet
/// (`dm::op::PAIR`), the credits' depth the difference.
#[derive(Copy, Clone, Debug, PartialEq)]
enum CopyScheme {
    /// One credit: B reads the next block only once NC's write of the last
    /// is acknowledged.
    Serial,
    /// Two credits, alternating halves of L1: B reads block k + 1 while NC
    /// writes block k.
    Overlapped,
}

/// The size of a block: double-buffered in L1.
const COPY_BLOCK: u32 = 65536;

/// Blocks per tile per run: 1 MiB each way, or half that with entries under
/// 16 KiB, so a list stays under `dm::LIST_MAX` entries and a tile's two
/// movers under the trace buffer's 1024 events.
fn copy_blocks() -> u32 {
    if copy_entry() < 16384 {
        8
    } else {
        16
    }
}
const COPY_DST: u64 = BASE + (256 << 20);

/// `COPY_ENTRY`: the entry size a block is moved in (default the whole
/// block): small entries make each mover's per-entry cost the limit.
fn copy_entry() -> u32 {
    std::env::var("COPY_ENTRY")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(COPY_BLOCK)
}

/// Tile `t`'s lists for one run on B: the barrier that starts every tile
/// together, then the transfer packet. Block `k` comes from channel
/// `(k + t) % 8` at the tile's MiB there, through L1 buffer `k % 2`, and goes
/// to the same place above [`COPY_DST`].
fn copy_lists(f: &Fleet, t: usize, n: usize, copy: CopyScheme) -> (Vec<Entry>, Vec<Entry>) {
    use tt_isa::dataflow::{Action, Stream};
    let chans: Vec<u8> = f.dram.channels().map(|c| c.index()).collect();
    let nc_ = chans.len() as u32;
    let coord = f.movers[0].tile();
    let piece = copy_entry();
    let block = |k: u32, kind: u32| -> Vec<Entry> {
        let ch = chans[((k + t as u32) % nc_) as usize];
        let off = t as u64 * (1 << 20) + ((k / nc_) * COPY_BLOCK) as u64;
        let dram = if kind == op::READ { BASE } else { COPY_DST } + off;
        (0..COPY_BLOCK / piece)
            .map(|p| {
                entry(
                    kind,
                    ch,
                    0,
                    dram + (p * piece) as u64,
                    L1 + (k % 2) * COPY_BLOCK + p * piece,
                    piece,
                )
            })
            .collect()
    };
    let depth = match copy {
        CopyScheme::Serial => 1,
        CopyScheme::Overlapped => 2,
    };
    let credit = |action: Action| {
        [
            op::CB,
            Stream::Transfer.word(),
            action.word(),
            depth,
            0,
            0,
            0,
            0,
        ]
    };
    let (mut reader, mut writer) = (Vec::new(), Vec::new());
    for k in 0..copy_blocks() {
        reader.push(credit(Action::Reserve));
        reader.extend(block(k, op::READ));
        reader.push(credit(Action::Push));
        writer.push(credit(Action::Wait));
        writer.extend(block(k, op::WRITE));
        writer.push(credit(Action::Pop));
    }
    assert!(
        1 + reader.len() + writer.len() <= dm::LIST_MAX as usize,
        "a packet of {} entries; raise COPY_ENTRY",
        1 + reader.len() + writer.len()
    );
    let mut packet = vec![[
        op::PAIR,
        reader.len() as u32,
        writer.len() as u32,
        depth,
        0,
        0,
        0,
        0,
    ]];
    packet.extend(reader);
    packet.extend(writer);
    let barrier = vec![[
        op::BARRIER,
        n as u32,
        coord.x() as u32,
        coord.y() as u32,
        0,
        0,
        0,
        0,
    ]];
    (barrier, packet)
}

/// [`copy_pipeline`]'s run of `n` tiles: bytes copied over the earliest
/// barrier release to the latest list end, on tile 0's clock.
fn copy_run(d: &mut Dev<'_>, f: &mut Fleet, n: usize, copy: CopyScheme) -> f64 {
    let coord = f.movers[0].tile();
    d.write32(&f.w, coord, dm::BARRIER_COUNTER, 0).unwrap();
    let mut lists = Vec::new();
    for t in 0..n {
        let tile = f.movers[t].tile();
        lists.push(copy_lists(f, t, n, copy));
        d.configure_trace(&f.w, tile, TRACE_BUFFER, TRACE_BUFFER_BYTES)
            .unwrap();
    }
    for (t, (barrier, packet)) in lists.iter().enumerate() {
        f.movers[t].enqueue(d, &f.w, barrier).unwrap();
        f.movers[t].enqueue(d, &f.w, packet).unwrap();
    }
    for t in 0..n {
        f.movers[t].drain(d, &f.w).unwrap();
    }
    let (mut first, mut last) = (i64::MAX, i64::MIN);
    for t in 0..n {
        let trace = d
            .read_trace(&f.w, f.movers[t].tile(), TRACE_BUFFER)
            .unwrap();
        // B's barrier is the first entry to end on the tile.
        let released = trace
            .iter()
            .find(|e| ev::split(e.token) == (ev::MOVER, ev::ENTRY_END))
            .expect("no barrier end")
            .cycles;
        let end = trace
            .iter()
            .filter(|e| ev::split(e.token) == (ev::MOVER, ev::LIST_END))
            .map(|e| e.cycles)
            .max()
            .expect("no list end");
        first = first.min(released as i64 - f.offset[t]);
        last = last.max(end as i64 - f.offset[t]);
    }
    let bytes = (copy_blocks() * COPY_BLOCK) as f64 * n as f64;
    f.c.rate(bytes, (last - first) as f64)
}

/// GDDR -> L1 -> GDDR copies as transfer packets (`CopyScheme`): B reads and
/// NC writes, on NoC #1, with one credit or two. What the second mover buys
/// once a tile's reads and writes overlap. `AGG_TILES` picks the tile counts.
#[test]
#[ignore = "benchmark"]
fn copy_pipeline() {
    on_card(|d| {
        let mut f = fleet(d);
        let have = f.movers.len();
        let ncs: Vec<DataMover<Noc0>> = f
            .movers
            .iter()
            .map(|m| {
                let nc = DataMover::start_on(
                    d,
                    &f.w,
                    m.tile(),
                    &f.dram,
                    dm::Mover::NC,
                    tt_firmware_images::DM_NC.1,
                )
                .unwrap();
                nc.set_write_noc(d, &f.w, WriteNoc::Noc1).unwrap();
                d.write32(&f.w, nc.tile(), dm::Mover::NC.at(dm::TRACE), 1)
                    .unwrap();
                nc
            })
            .collect();
        let counts: Vec<usize> = match std::env::var("AGG_TILES") {
            Ok(s) => s
                .split(',')
                .map(|n| n.trim().parse::<usize>().unwrap().min(have))
                .collect(),
            Err(_) => vec![1, 4, 16, 64, have],
        };
        let card = f.c.gddr_card();
        // Tile 0's and the last tile that runs, for the check.
        let check = [0usize, counts.iter().copied().max().unwrap_or(1) - 1];
        for &t in &check {
            for ch in f.dram.channels() {
                let data = pattern(1 << 20, t as u32 * 16 + ch.index() as u32 + 1);
                d.dram_write(
                    &f.w4,
                    ch.range(BASE + t as u64 * (1 << 20), 1 << 20).unwrap(),
                    &data,
                )
                .unwrap();
            }
        }
        for copy in [CopyScheme::Serial, CopyScheme::Overlapped] {
            for &n in &counts {
                copy_run(d, &mut f, n, copy);
                let rates: Vec<f64> = (0..REPS).map(|_| copy_run(d, &mut f, n, copy)).collect();
                let bytes = (copy_blocks() * COPY_BLOCK) as f64 * n as f64;
                report_rate(
                    &format!("copy {copy:?} {n:>3} tiles"),
                    "device",
                    bytes,
                    Stats::of(rates.iter().map(|r| bytes / r * 1e6)),
                    card.as_ref(),
                );
            }
            // Every byte of the checked tiles' copies landed: their
            // destinations against their sources.
            for &t in &check {
                for ch in f.dram.channels() {
                    let want = pattern(1 << 20, t as u32 * 16 + ch.index() as u32 + 1);
                    let used =
                        (copy_blocks() / f.dram.channel_count() as u32 * COPY_BLOCK) as usize;
                    let mut back = vec![0u8; used];
                    d.dram_read(
                        &f.w4,
                        ch.range(COPY_DST + t as u64 * (1 << 20), used as u64)
                            .unwrap(),
                        &mut back,
                    )
                    .unwrap();
                    assert!(
                        back[..] == want[..used],
                        "{copy:?}: tile {t}'s copy in ch {} did not land",
                        ch.index()
                    );
                    d.dram_write(
                        &f.w4,
                        ch.range(COPY_DST + t as u64 * (1 << 20), used as u64)
                            .unwrap(),
                        &vec![0u8; used],
                    )
                    .unwrap();
                }
            }
        }
        for nc in ncs {
            d.write32(&f.w, nc.tile(), dm::Mover::NC.at(dm::TRACE), 0)
                .unwrap();
            nc.stop(d, &f.w).unwrap();
        }
        let Fleet { w, movers, .. } = f;
        for m in movers {
            let t = m.tile();
            d.write32(&w, t, dm::TRACE, 0).unwrap();
            m.stop(d, &w).unwrap();
        }
    });
}

/// What one face row costs the movers when rows are picked by an index the card holds
/// (`record::SCATTER_ROWS` on NC, `record::SELECT_ROWS` on B), against the same bytes as whole
/// tiles and against plain 64-byte entries: the screen for writing a product's rows where an index
/// says (`docs/learnings/silicon-operating-notes.md`, the movers' per-entry costs). One unit, NC's
/// writes on NoC #1 as a session sends them; `X` interleaved over every channel, 8 tile columns
/// a record, 32 indices.
/// - `scattered`: 32 distinct rows from 32 tile rows, 512 face-row writes a record.
/// - `whole tile row`: rows `64..96`, the record's tile form: 8 writes of 4 KiB, the same bytes.
/// - `one row`: all 32 indices one row, written once: 16 writes, and the record's whole loop.
/// - `plain`: the 512 writes of `scattered` as `op::WRITE` entries of a list.
/// - B's `SELECT_ROWS` of `scattered`'s rows: 512 face-row reads.
#[test]
#[ignore = "benchmark"]
fn row_moves_per_face_row() {
    use tt_isa::dm::record::{self, TensorRef};
    const COLS: u32 = 8;
    const RECORDS: usize = 64;
    const BOUND: u32 = 32 * 32;
    let (idx_at, stage_at) = (L1, L1 + dm::TILE_SLOT as u32);
    let base = (BASE + (96 << 20)) as u32;
    let rows_of = |pattern: &str| -> Vec<u32> {
        (0..32u32)
            .map(|r| match pattern {
                "scattered" => (r * 37 + 5) % 32 * 32 + r % 32,
                "whole tile row" => 64 + r,
                _ => 100,
            })
            .collect()
    };
    let x_of = |one: &One<'_>| {
        let mut x = TensorRef {
            ct: COLS,
            ..Default::default()
        };
        for (i, ch) in one.dram.channels().enumerate() {
            x.n += 1;
            x.channels[i] = ch.index();
            x.base[i] = base;
        }
        x
    };
    // The index tile: index `r` at `(0, r)`.
    let put_indices = |one: &mut One<'_>, rows: &[u32]| {
        let t = one.m.tile();
        for (r, &v) in rows.iter().enumerate() {
            let at = idx_at + 16 + ((r as u32 / 16) * 256 + r as u32 % 16) * 4;
            one.d.write32(&one.w, t, at as u64, v).unwrap();
        }
    };
    let record_list = |head: u32, x: &TensorRef| -> Vec<Entry> {
        let [m0, m1] = x.encode();
        let rec = [head, idx_at, 32, BOUND, 0, COLS, stage_at, 0];
        (0..RECORDS).flat_map(|_| [rec, m0, m1]).collect()
    };
    let per = |one: &One<'_>, what: &str, cycles: Stats, moves: f64| {
        report(
            &format!("{what}, per face row"),
            "cycles",
            "device",
            cycles.map(|c| c / moves),
        );
        report(
            &format!("{what}, per face row"),
            "us",
            "device",
            cycles.map(|c| one.c.cycles_to_us(c) / moves),
        );
    };
    on_card(|d| {
        one_tile_on(d, (dm::Mover::NC, tt_firmware_images::DM_NC.1), |one| {
            one.m.set_write_noc(one.d, &one.w, WriteNoc::Noc1).unwrap();
            let x = x_of(one);
            for (pattern, moves) in [
                ("scattered", 32 * COLS * 2),
                ("whole tile row", 32 * COLS * 2),
                ("one row", COLS * 2),
            ] {
                put_indices(one, &rows_of(pattern));
                let list = record_list(record::SCATTER_ROWS, &x);
                let cycles = list_cycles(one.d, &one.w, &mut one.m, &list);
                report(
                    &format!("NC SCATTER_ROWS {pattern}, {RECORDS} records"),
                    "cycles",
                    "device",
                    cycles,
                );
                per(
                    one,
                    &format!("NC SCATTER_ROWS {pattern}"),
                    cycles,
                    (RECORDS as u32 * moves) as f64,
                );
            }
            // The same writes `scattered` makes, as plain entries (as the record emits them).
            let rows = rows_of("scattered");
            let mut plain = Vec::new();
            record::expand_writes(
                &record_list(record::SCATTER_ROWS, &x)[..3],
                |at| {
                    let r = (at - idx_at - 16) / 4;
                    rows[(r / 256 * 16 + r % 256) as usize]
                },
                |e| {
                    plain.push(e);
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(plain.len(), 32 * COLS as usize * 2);
            plain.truncate(480);
            let cycles = list_cycles(one.d, &one.w, &mut one.m, &plain);
            per(
                one,
                "NC plain 64-byte WRITE entries",
                cycles,
                plain.len() as f64,
            );
        });
        one_tile_on(d, (dm::Mover::B, tt_firmware_images::DM_B.1), |one| {
            let x = x_of(one);
            put_indices(one, &rows_of("scattered"));
            let list = record_list(record::SELECT_ROWS, &x);
            let cycles = list_cycles(one.d, &one.w, &mut one.m, &list);
            per(
                one,
                "B SELECT_ROWS scattered",
                cycles,
                (RECORDS as u32 * 32 * COLS * 2) as f64,
            );
        });
    });
}
