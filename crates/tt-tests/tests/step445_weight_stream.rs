//! A dense product whose partials never leave `Dst` (`tt_kernels::matmul::weight_stream`): a unit
//! runs a `2 x 4` subblock's whole `K` and packs once, `A`'s strip resident, `B` streamed past.
//!
//! The claim: the blocked product's bits at the same fidelity, over values whose sums round and
//! signed zeros, subnormals, infinities and NaNs, with `K` on one unit and cut over two (the
//! partial handed on), ragged strips, subblocks and chunks. Each unit leaves its credit words at
//! zero. The negative control: chunks multicast one tile past their slots change the product.
//!
//! A BFP8 result is the F32 product's values as the host's packer rounds them (`tt_tests::bfp8`), by
//! the stream and by the product that is converted after it.
//!
//! What ttsim cannot show, its requests completing in order, a slot overwritten in use, the unit
//! tests' random interleavings and the card's replays do. A BF16 result, and the planner's own
//! choice of a stream in a trace, on a card only: ttsim refuses a BF16 pack and has no grid of
//! strips enough.

use tt_isa::dm::{credit_word, CREDIT_WORDS};
use tt_isa::format::TileFormat;
use tt_kernels::bfp::BfpFormat;
use tt_kernels::matmul::weight_stream::{self, Feed, Shape};
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Elem};
use tt_tests::harness::BUDGET;
use tt_ttsim::fork_scope;

#[cfg(not(feature = "silicon"))]
fn open(tiles: TileChoice, f: impl FnOnce(&mut Session<tt_ttsim::LibTtsim<'_>>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(dev, tt_firmware_images::ROLES, tiles, |_, _| Ok(None)).unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

#[cfg(feature = "silicon")]
fn open(tiles: TileChoice, f: impl FnOnce(&mut Session<tt_kmd::Kmd>)) {
    if let Err(e) = fork_scope(|| {
        let index = tt_tests::backend::device_index();
        let mut s = Session::open_card(index, tt_firmware_images::ROLES, tiles)
            .unwrap_or_else(|e| panic!("{e}"));
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

/// Values whose sums round, so a product's terms and order show in its bits, with the special
/// values sprinkled in.
fn values(n: usize, seed: usize, special: bool) -> Vec<f32> {
    let mut v: Vec<f32> = (0..n)
        .map(|i| ((i * 73 + seed) % 257) as f32 / 131.0 - 1.0 + ((i * 7 + seed) % 5) as f32 * 1e-3)
        .collect();
    if special {
        let special = [
            0.0,
            -0.0,
            f32::from_bits(1),
            -f32::from_bits(0x007f_ffff),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::MIN_POSITIVE,
        ];
        for (i, s) in special.into_iter().enumerate() {
            v[(i * 977 + seed * 31) % n] = s;
        }
    }
    v
}

fn zeroed<T: tt_device::Transport>(s: &mut Session<T>) {
    s.sync().unwrap();
    let tiles = s.tiles();
    let d = s.device();
    let w = d.alloc_window(tt_device::tlb::WindowKind::TwoMib).unwrap();
    for t in tiles {
        for i in 0..CREDIT_WORDS {
            assert_eq!(
                d.read32(&w, t, credit_word(i) as u64).unwrap(),
                0,
                "{t:?} word {i}"
            );
        }
    }
    d.free_window(w);
}

/// `(result, K, result) tiles`, the cut, the feed.
type Case = ([usize; 3], Shape, Feed);

const CASES: [Case; 8] = [
    (
        [2, 6, 4],
        Shape {
            rows: 2,
            kq: 3,
            parts: 1,
            groups: 1,
            ring: 2,
        },
        Feed::Own,
    ),
    (
        [3, 5, 7],
        Shape {
            rows: 2,
            kq: 2,
            parts: 1,
            groups: 1,
            ring: 3,
        },
        Feed::Own,
    ),
    (
        [4, 11, 10],
        Shape {
            rows: 2,
            kq: 2,
            parts: 2,
            groups: 1,
            ring: 3,
        },
        Feed::Own,
    ),
    (
        [2, 6, 9],
        Shape {
            rows: 1,
            kq: 1,
            parts: 2,
            groups: 1,
            ring: 2,
        },
        Feed::Own,
    ),
    (
        [5, 7, 14],
        Shape {
            rows: 2,
            kq: 2,
            parts: 1,
            groups: 2,
            ring: 3,
        },
        Feed::Stream,
    ),
    (
        [7, 14, 23],
        Shape {
            rows: 2,
            kq: 2,
            parts: 2,
            groups: 1,
            ring: 4,
        },
        Feed::Stream,
    ),
    (
        [3, 10, 5],
        Shape {
            rows: 1,
            kq: 1,
            parts: 2,
            groups: 1,
            ring: 3,
        },
        Feed::Stream,
    ),
    (
        [4, 12, 9],
        Shape {
            rows: 2,
            kq: 1,
            parts: 4,
            groups: 1,
            ring: 4,
        },
        Feed::Stream,
    ),
];

fn check<T: tt_device::Transport>(
    s: &mut Session<T>,
    a: &DramTensor,
    b: &DramTensor,
    (tiles, shape, feed): Case,
    fidelity: Fidelity,
    out: Elem,
    what: &str,
) {
    let want = s
        .matmul_dram_as(
            a,
            false,
            b,
            false,
            SrcRoute::Tf32FromFp32,
            fidelity,
            BUDGET * 40,
            out,
        )
        .unwrap();
    let got = s
        .matmul_weight_stream(a, b, shape, fidelity, out, feed, BUDGET * 40)
        .unwrap_or_else(|e| panic!("{what} {tiles:?} {shape:?} {feed:?}: {e}"));
    let [w, g] = [&want, &got].map(|t| match out {
        Elem::F32 => s.download(t).unwrap(),
        _ => {
            let f = s.bf16_to_f32(&t.as_bf16().unwrap()).unwrap();
            let v = s.download(&f).unwrap();
            s.free(f).unwrap();
            v
        }
    });
    for (i, (x, y)) in g.iter().zip(&w).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{what} {tiles:?} {shape:?} {feed:?} {fidelity:?}: element {i}: {x} vs {y}"
        );
    }
    s.free(want).unwrap();
    s.free(got).unwrap();
    zeroed(s);
}

/// The formats a model holds a streamed weight in.
const STORED: [TileFormat; 3] = [TileFormat::BFP8, TileFormat::BFP4, TileFormat::BFP2];

/// A BF16 `A` and a `B` stored as `format`, of `[m, k, n]` tiles.
fn operands<T: tt_device::Transport>(
    s: &mut Session<T>,
    [m, k, n]: [usize; 3],
    format: TileFormat,
) -> (DramTensor, DramTensor) {
    let a: Vec<u16> = values(m * k * 1024, 3, false)
        .iter()
        .map(|v| (v.to_bits() >> 16) as u16)
        .collect();
    let a = s.upload_bf16(&a, m * 32, k * 32).unwrap();
    let a = DramTensor::from_bf16(a, tt_kernels::tensor::Pad::Zero);
    let b = values(k * n * 1024, 5, false);
    let format = BfpFormat::of(format).unwrap();
    let b = s.upload_bfp(&b, k * 32, n * 32, format).unwrap();
    (a, b)
}

/// `case` over a BF16 `A` and a stored block-float `B`, as a model holds them.
#[test]
fn packed_operands_give_the_blocked_products_bits() {
    open(TileChoice::Rect { rows: 2, cols: 4 }, |s| {
        s.set_column_weights(true).unwrap();
        for case @ ([m, k, n], ..) in CASES {
            // ttsim refuses a BFP2 operand (`docs/learnings/ttsim-divergence.md`, row 121).
            let on_card = cfg!(feature = "silicon");
            for format in STORED
                .into_iter()
                .filter(|&f| on_card || f != TileFormat::BFP2)
            {
                let (a, b) = operands(s, [m, k, n], format);
                let what = format!("BF16 x {format:?}");
                check(s, &a, &b, case, Fidelity::HiFi2, Elem::F32, &what);
                s.free(a).unwrap();
                s.free(b).unwrap();
            }
        }
    });
}

#[test]
fn the_partials_kept_in_dst_give_the_blocked_products_bits() {
    open(TileChoice::Rect { rows: 2, cols: 4 }, |s| {
        for case @ ([m, k, n], ..) in CASES {
            for special in [false, true] {
                let (a, b) = (
                    values(m * k * 1024, 3, special),
                    values(k * n * 1024, 5, special),
                );
                let a = s.upload(&a, m * 32, k * 32).unwrap();
                let b = s.upload(&b, k * 32, n * 32).unwrap();
                for fidelity in [Fidelity::HiFi4, Fidelity::HiFi2] {
                    check(s, &a, &b, case, fidelity, Elem::F32, "F32");
                }
                s.free(a).unwrap();
                s.free(b).unwrap();
            }
        }
    });
}

#[test]
fn a_misrouted_chunk_changes_the_product() {
    open(TileChoice::Rect { rows: 2, cols: 4 }, |s| {
        let ([m, k, n], shape, feed) = CASES[4];
        assert_eq!(feed, Feed::Stream);
        let a = values(m * k * 1024, 3, false);
        let b = values(k * n * 1024, 5, false);
        let a = s.upload(&a, m * 32, k * 32).unwrap();
        let b = s.upload(&b, k * 32, n * 32).unwrap();
        let mut run = |misroute: bool| {
            weight_stream::probe_misroute(misroute);
            let c = s
                .matmul_weight_stream(&a, &b, shape, Fidelity::HiFi2, Elem::F32, feed, BUDGET * 40)
                .unwrap();
            weight_stream::probe_misroute(false);
            let v = s.download(&c).unwrap();
            s.free(c).unwrap();
            v
        };
        let (right, wrong) = (run(false), run(true));
        let differ = right
            .iter()
            .zip(&wrong)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        assert!(
            differ > right.len() / 4,
            "{differ} of {} values",
            right.len()
        );
    });
}

/// In a trace the session streams a product of a chunk's shape by itself, into BF16 and F32, eager
/// bits kept over replays; the same product with the choice off is the reference.
#[cfg(feature = "silicon")]
#[test]
fn a_captured_chunk_product_streams_and_replays_bit_for_bit() {
    captured(&[
        ([30, 64, 208], Elem::BF16, TileFormat::BFP8),
        ([30, 64, 208], Elem::F32, TileFormat::BFP8),
        ([30, 312, 208], Elem::BF16, TileFormat::BFP8),
        ([29, 208, 136], Elem::BF16, TileFormat::BFP8),
    ]);
}

/// The same of the weights a quantized model holds in fewer bits.
#[cfg(feature = "silicon")]
#[test]
fn a_captured_product_of_a_narrower_weight_streams_and_replays_bit_for_bit() {
    captured(&[
        ([30, 64, 208], Elem::BF16, TileFormat::BFP4),
        ([30, 312, 208], Elem::BF16, TileFormat::BFP4),
        ([29, 208, 136], Elem::BF16, TileFormat::BFP2),
    ]);
}

#[cfg(feature = "silicon")]
fn captured(cases: &[([usize; 3], Elem, TileFormat)]) {
    open(TileChoice::All, |s| {
        // Every replay of the trace reads and writes the same slots again.
        const REPLAYS: usize = 20;
        for &([m, k, n], out, stored) in cases {
            let began = std::time::Instant::now();
            let (a, b) = operands(s, [m, k, n], stored);
            let mut traced = |stream: bool| {
                s.set_weight_stream(stream);
                let before = weight_stream::built();
                s.begin_trace().unwrap();
                let c = s
                    .matmul_dram_as(
                        &a,
                        false,
                        &b,
                        false,
                        SrcRoute::Tf32FromFp32,
                        Fidelity::HiFi2,
                        BUDGET,
                        out,
                    )
                    .unwrap();
                let id = s.end_trace().unwrap();
                assert_eq!(
                    weight_stream::built() > before,
                    stream,
                    "[{m}, {k}, {n}] {stored:?}"
                );
                for _ in 0..REPLAYS {
                    s.replay(id).unwrap();
                }
                s.sync().unwrap();
                let v = match out {
                    Elem::F32 => s.download(&c).unwrap(),
                    _ => {
                        let f = s.bf16_to_f32(&c.as_bf16().unwrap()).unwrap();
                        let v = s.download(&f).unwrap();
                        s.free(f).unwrap();
                        v
                    }
                };
                s.release_trace(id).unwrap();
                s.free(c).unwrap();
                v
            };
            let (want, got) = (traced(false), traced(true));
            let differ = want
                .iter()
                .zip(&got)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            assert_eq!(
                differ,
                0,
                "[{m}, {k}, {n}] {out:?} {stored:?}: of {}",
                want.len()
            );
            s.free(a).unwrap();
            s.free(b).unwrap();
            zeroed(s);
            println!(
                "[{m}, {k}, {n}] {out:?} {stored:?}: {:.1?}",
                began.elapsed()
            );
        }
    });
}

/// A product of a chunk's shape into BFP8, which the stream packs itself, and of a step's, made in
/// F32 and converted: both the host packer's rounding of the F32 product, over replays. The control:
/// that is not the F32 product, nor its BF16 rounding.
#[cfg(feature = "silicon")]
#[test]
fn a_bfp8_result_is_the_f32_products_values_packed() {
    use tt_tests::bfp8::round_trip;
    open(TileChoice::All, |s| {
        const REPLAYS: usize = 20;
        // `(tiles, rows, weight, streamed)`: whole tile rows, one of them ragged, and a step's few.
        for ([k, n], rows, weight, streamed) in [
            ([64, 208], 960, BfpFormat::Bfp8, true),
            ([312, 208], 960, BfpFormat::Bfp8, true),
            ([64, 208], 960, BfpFormat::Bfp4, true),
            ([64, 208], 960, BfpFormat::Bfp2, true),
            ([64, 208], 950, BfpFormat::Bfp8, false),
            ([64, 208], 32, BfpFormat::Bfp8, false),
            ([64, 208], 32, BfpFormat::Bfp4, false),
        ] {
            let (cols, inner) = (n * 32, k * 32);
            let short = |x: &f32| (x.to_bits() >> 16) as u16;
            let a: Vec<u16> = values(rows * inner, 3, false).iter().map(short).collect();
            let a = s.upload_bf16(&a, rows, inner).unwrap();
            let a = DramTensor::from_bf16(a, tt_kernels::tensor::Pad::Zero);
            let b = values(inner * cols, 5, false);
            let b = s.upload_bfp(&b, inner, cols, weight).unwrap();
            let mut traced = |out: Elem| {
                let before = weight_stream::built();
                s.begin_trace().unwrap();
                let c = s
                    .matmul_dram_as(
                        &a,
                        false,
                        &b,
                        false,
                        SrcRoute::Tf32FromFp32,
                        Fidelity::HiFi2,
                        BUDGET,
                        out,
                    )
                    .unwrap();
                let id = s.end_trace().unwrap();
                if streamed {
                    assert!(
                        weight_stream::built() > before,
                        "[{rows}, {k}, {n}] {out:?} {weight:?}"
                    );
                }
                for _ in 0..REPLAYS {
                    s.replay(id).unwrap();
                }
                s.sync().unwrap();
                let v = match out {
                    Elem::F32 => s.download(&c).unwrap(),
                    _ => s.download_bfp(&c.as_bfp().unwrap()).unwrap(),
                };
                s.release_trace(id).unwrap();
                s.free(c).unwrap();
                v
            };
            let (wide, got) = (traced(Elem::F32), traced(Elem::BFP8));
            let want = round_trip(&wide, rows, cols);
            let differ = |x: &[f32], y: &[f32]| {
                let pairs = x.iter().zip(y);
                pairs.filter(|(x, y)| x.to_bits() != y.to_bits()).count()
            };
            assert_eq!(
                differ(&got, &want),
                0,
                "[{rows}, {k}, {n}] {weight:?}: of {}",
                want.len()
            );
            let bf16: Vec<f32> = wide
                .iter()
                .map(|x| f32::from_bits(u32::from(short(x)) << 16))
                .collect();
            assert!(
                differ(&got, &bf16) > want.len() / 4,
                "BFP8 rounds more than BF16"
            );
            s.free(a).unwrap();
            s.free(b).unwrap();
            zeroed(s);
        }
    });
}

/// Two streams, one after the other in one trace, between ops that depend on neither: a capture
/// drops the barriers its data does not need, so units leave an op while others are in it, and both
/// streams count in the same credit words. Every result against the blocked products', replayed.
#[cfg(feature = "silicon")]
#[test]
fn streams_among_ops_without_barriers_between_them_replay_bit_for_bit() {
    use tt_kernels::{kind, tensor::Eltwise};
    open(TileChoice::All, |s| {
        const REPLAYS: usize = 20;
        let [m, k, n] = [30, 64, 208];
        let bfp8 = BfpFormat::of(TileFormat::BFP8).unwrap();
        let a: Vec<u16> = values(m * k * 1024, 3, false)
            .iter()
            .map(|v| (v.to_bits() >> 16) as u16)
            .collect();
        let a = s.upload_bf16(&a, m * 32, k * 32).unwrap();
        let a = DramTensor::from_bf16(a, tt_kernels::tensor::Pad::Zero);
        let [b, d] = [5, 7].map(|seed| {
            let b = values(k * n * 1024, seed, false);
            s.upload_bfp(&b, k * 32, n * 32, bfp8).unwrap()
        });
        let [x, y] = [11, 13].map(|seed| {
            let x = values(m * k * 1024, seed, false);
            s.upload(&x, m * 32, k * 32).unwrap()
        });
        let mut traced = |stream: bool| {
            s.set_weight_stream(stream);
            let before = weight_stream::built();
            s.begin_trace().unwrap();
            let product = |s: &mut Session<_>, b: &DramTensor| {
                let route = SrcRoute::Tf32FromFp32;
                s.matmul_dram_as(
                    &a,
                    false,
                    b,
                    false,
                    route,
                    Fidelity::HiFi2,
                    BUDGET,
                    Elem::F32,
                )
                .unwrap()
            };
            let op = |s: &mut Session<_>, kind: u32| {
                let op = Eltwise {
                    scalar2: 0.0,
                    kind,
                    scalar: 0.0,
                };
                s.eltwise(op, &x, Some(&y)).unwrap()
            };
            let outs = [
                op(s, kind::ADD),
                product(s, &b),
                product(s, &d),
                op(s, kind::MUL),
                product(s, &b),
            ];
            let id = s.end_trace().unwrap();
            let streams = weight_stream::built() - before;
            assert_eq!(streams, if stream { 3 } else { 0 });
            let pruned = s.last_barrier_prune().unwrap().unwrap();
            println!("PRUNED streams {stream}: {:?} ops", pruned.ops);
            assert!(pruned.ops[1] < pruned.ops[0], "{pruned:?}");
            for _ in 0..REPLAYS {
                s.replay(id).unwrap();
            }
            s.sync().unwrap();
            let got = outs.each_ref().map(|t| s.download(t).unwrap());
            s.release_trace(id).unwrap();
            for t in outs {
                s.free(t).unwrap();
            }
            got
        };
        let (want, got) = (traced(false), traced(true));
        for (i, (want, got)) in want.iter().zip(&got).enumerate() {
            let differ = want
                .iter()
                .zip(got)
                .filter(|(x, y)| x.to_bits() != y.to_bits());
            assert_eq!(differ.count(), 0, "op {i}, of {}", want.len());
        }
        zeroed(s);
    });
}

/// The bounds' arms (`weight_stream::Probe`, `silicon_probe_weight_stream`) run to their end and leave
/// no credit behind. Those that leave out a sender's work take something out: their product is not the
/// stream's. Those that cut a chunk's kernel, put empty batches between or leave a setup out keep its
/// bits. With none, it is the stream's again.
#[test]
fn a_stream_with_work_left_out_still_ends() {
    use weight_stream::Probe;
    let none = Probe::default();
    let free = Probe {
        no_read: true,
        no_data: true,
        ..none
    };
    let half = Probe {
        alternate: true,
        ..free
    };
    let read = Probe {
        no_read: true,
        ..none
    };
    let data = Probe {
        no_data: true,
        ..none
    };
    let empty = Probe { empty: 2, ..none };
    let cut = Probe { cut: true, ..none };
    let no_setup = Probe {
        no_setup: true,
        ..none
    };
    let all = Probe {
        empty: 1,
        no_setup: true,
        ..cut
    };
    let wrong = [
        (Feed::Stream, read),
        (Feed::Stream, data),
        (Feed::Stream, half),
        (Feed::Stream, free),
        (Feed::Own, read),
    ];
    let right = [empty, cut, no_setup, all, none];
    let arms = wrong.map(|(f, p)| (f, p, false));
    let arms = arms
        .into_iter()
        .chain(right.map(|p| (Feed::Stream, p, true)));
    let arms: Vec<_> = arms.collect();
    open(TileChoice::Rect { rows: 2, cols: 4 }, |s| {
        s.set_column_weights(true).unwrap();
        for (tiles, shape, _) in CASES.into_iter().filter(|c| c.2 == Feed::Stream) {
            let (a, b) = operands(s, tiles, TileFormat::BFP8);
            let mut run = |feed: Feed, p: Probe| {
                weight_stream::probe(p);
                let c = s
                    .matmul_weight_stream(
                        &a,
                        &b,
                        shape,
                        Fidelity::HiFi2,
                        Elem::F32,
                        feed,
                        BUDGET * 40,
                    )
                    .unwrap_or_else(|e| panic!("{tiles:?} {shape:?} {feed:?} {p:?}: {e}"));
                let v = s.download(&c).unwrap();
                s.free(c).unwrap();
                zeroed(s);
                v.into_iter().map(f32::to_bits).collect::<Vec<_>>()
            };
            let want = run(Feed::Stream, none);
            for &(feed, p, same) in &arms {
                let got = run(feed, p) == want;
                assert_eq!(got, same, "{tiles:?} {shape:?} {feed:?} {p:?}");
            }
            s.free(a).unwrap();
            s.free(b).unwrap();
        }
    });
}
