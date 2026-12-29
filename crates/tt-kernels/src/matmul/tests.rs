//! Unit tests of the matmul kernels' instruction streams.

use super::block_stream::{block_stream_bytes, block_stream_layout};
use super::items::matmul_items_reloading;
use super::k_block::{k_block_layout_with, k_stream_layout};
use super::subblocked::block_stream_kernel_subblocked;
use tt_isa::backend::ConfigWords;
use tt_isa::format::TileFormat;
use tt_isa::isa::generated::encode;
use tt_isa::tile::L1Format;

/// The block kernels' instruction census (`docs/guide/matmul.md`): for
/// the blocks the prefill probe chooses, each role's words the runner pushes a K-tile pair,
/// by mnemonic, for a first chunk and a continuing one. K0 found the kernel bound by T0's and
/// T2's pushing (~15 and ~11 words a pair at H1); this says which words they are. Prints with
/// `--nocapture`.
#[test]
fn block_kernel_census() {
    use super::*;
    use std::collections::BTreeMap;
    let cases: [(&str, [usize; 3], TileFormat, Fidelity); 8] = [
        // Deep `K` chunks (review K1, H23): where T0 binds again.
        (
            "H1 deep HiFi2",
            [4, 16, 4],
            TileFormat::BF16,
            Fidelity::HiFi2,
        ),
        ("H1 deep LoFi", [4, 16, 4], TileFormat::BFP8, Fidelity::Lo),
        (
            "H1 deep wide",
            [2, 16, 8],
            TileFormat::BF16,
            Fidelity::HiFi2,
        ),
        ("H1 HiFi2", [8, 3, 9], TileFormat::BF16, Fidelity::HiFi2),
        ("H1 LoFi", [8, 4, 9], TileFormat::BFP8, Fidelity::Lo),
        (
            "[2048,8192] HiFi2",
            [8, 4, 6],
            TileFormat::BF16,
            Fidelity::HiFi2,
        ),
        (
            "512 down HiFi2",
            [4, 12, 8],
            TileFormat::BF16,
            Fidelity::HiFi2,
        ),
        ("512 down LoFi", [4, 8, 6], TileFormat::BFP8, Fidelity::Lo),
    ];
    for (what, tiles, b, fidelity) in cases {
        let route = SrcRoute::edges(TileFormat::BF16, b).unwrap();
        let mut layout = block_stream_layout(tiles, route.slots()).unwrap();
        layout.b_by_column = true;
        let pairs = (tiles[0] * tiles[1] * tiles[2]) as f64;
        let plan = dst_row_plan(tiles[2]).expect("subblocks by default");
        for c in [0, 1] {
            let (roles, loops) = block_stream_kernel_subblocked(
                &layout,
                c,
                tiles,
                route,
                fidelity,
                false,
                LiveRows::All,
                &plan,
                Out::Fp32,
            )
            .expect("the subblocked kernel builds");
            let mut line = format!("{what} {tiles:?} chunk {c}:");
            for t in 0..3 {
                let code = crate::code::Code {
                    ins: roles[t].clone(),
                    loops: loops[t].clone(),
                };
                let pushed = code.expand();
                let mut by: BTreeMap<&str, usize> = BTreeMap::new();
                for i in &pushed {
                    *by.entry(i.def().mnemonic()).or_default() += 1;
                }
                let mut top: Vec<_> = by.into_iter().collect();
                top.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
                let top: Vec<String> = top
                    .iter()
                    .take(10)
                    .map(|(m, n)| format!("{m} {:.2}", *n as f64 / pairs))
                    .collect();
                line += &format!(
                    "\n  T{t}: {} words stored, {} pushed, {:.2} a pair: {}",
                    roles[t].len(),
                    pushed.len(),
                    pushed.len() as f64 / pairs,
                    top.join(", ")
                );
            }
            println!("{line}");
        }
    }
}

/// [`PairOrder::Auto`] holds both tiles whole exactly where each operand's unpack is measured
/// whole ([`TileFormat::whole_tile_unpack`]): the routes P4 licensed as before, a packed
/// BFP weight beside TF32 since H7, and a BF16 or BFP `A` in `SrcB` since roadmap W1; FP32 cut
/// to BF16 is not measured.
/// The phases each pair of edge formats needs for every mantissa bit (H3): FP32 beside FP32
/// keeps all four (TF32 in `SrcA` has a bit no phase takes); fewer bits in an edge, fewer phases.
#[test]
fn full_precision_by_edges() {
    use super::{Fidelity as F, SrcRoute};
    let all = [
        TileFormat::FP32,
        TileFormat::BF16,
        TileFormat::BFP8,
        TileFormat::BFP4,
        TileFormat::BFP2,
    ];
    for a in all {
        for b in all {
            let r = SrcRoute::edges(a, b).unwrap();
            // TF32 in `SrcA` (`B`): all four. Else `B`'s high slice with `A`'s low one needs
            // three where `A` brings seven or more bits, `B` four or fewer; both slices of
            // `B` need two; one where both bring few.
            let wide_a = matches!(a.l1(), L1Format::Fp32 | L1Format::Bf16);
            let narrow_b = matches!(b.l1(), L1Format::Bfp4 | L1Format::Bfp2);
            let want = match (b.l1(), wide_a, narrow_b) {
                (L1Format::Fp32, _, _) => F::HiFi4,
                (_, true, false) => F::HiFi4,
                (_, true, true) => F::HiFi3,
                (_, false, false) => F::HiFi2,
                (_, false, true) => F::Lo,
            };
            assert_eq!(r.full_precision(), want, "{a:?} x {b:?}");
        }
    }
    assert_eq!(SrcRoute::Tf32FromFp32.full_precision(), F::HiFi4);
    assert_eq!(
        SrcRoute::Bfp(crate::bfp::BfpFormat::Bfp8).full_precision(),
        F::HiFi2
    );
    assert_eq!(
        SrcRoute::Bfp(crate::bfp::BfpFormat::Bfp4).full_precision(),
        F::Lo
    );
    assert_eq!(
        SrcRoute::tf32_with_b(TileFormat::BFP4).full_precision(),
        F::HiFi3
    );
}

#[test]
fn auto_holds_tiles_whole_where_each_unpack_is_measured() {
    use super::{PairOrder, SrcRoute};
    let auto = |route: SrcRoute| PairOrder::Auto.resolve(route.src_formats());
    for (route, want) in [
        (SrcRoute::Tf32FromFp32, PairOrder::Tiles),
        (SrcRoute::TF32_WITH_BF16_B, PairOrder::Tiles),
        (SrcRoute::tf32_with_b(TileFormat::BFP8), PairOrder::Tiles),
        (SrcRoute::tf32_with_b(TileFormat::BFP4), PairOrder::Tiles),
        (SrcRoute::tf32_with_b(TileFormat::BFP2), PairOrder::Tiles),
        (SrcRoute::Bf16FromFp32, PairOrder::Faces),
        (SrcRoute::Bf16FromBf16, PairOrder::Tiles),
        (SrcRoute::Bfp(crate::bfp::BfpFormat::Bfp8), PairOrder::Tiles),
        (SrcRoute::Bfp(crate::bfp::BfpFormat::Bfp4), PairOrder::Tiles),
    ] {
        assert_eq!(auto(route), want, "{route:?}");
    }
    // Every pair of edge formats takes both tiles whole.
    let all = [
        TileFormat::FP32,
        TileFormat::BF16,
        TileFormat::BFP8,
        TileFormat::BFP4,
        TileFormat::BFP2,
    ];
    for a in all {
        for b in all {
            let route = SrcRoute::edges(a, b).unwrap();
            assert_eq!(auto(route), PairOrder::Tiles, "{a:?} x {b:?}");
        }
    }
}

use super::*;

/// Every `PACR` of a kernel's pack role sees the packer configuration a whole rewrite for its
/// output tile would give it, though only the first output's is written whole and each later
/// one's destination alone; and the pack role grows by a few words an output, not dozens.
#[test]
fn the_pack_role_configures_each_output_as_a_whole_rewrite_would() {
    let pacrs = crate::code::transfers(&crate::datapath::pack_rows(TILE_DST_ROWS))
        .0
        .len();
    let mut per_output = Vec::new();
    for tiles in [[1, 2, 1], [2, 3, 5], [1, 2, 20]] {
        let layout = plan_layout(tiles, L1Format::Fp32).unwrap();
        let [_, _, pack] = matmul_items_reloading(
            &layout.outputs,
            layout.sems,
            SrcFormats::same(L1Format::Fp32, 0),
            Fidelity::HiFi4,
            None,
            false,
            LiveRows::All,
            Out::Fp32,
        );
        let stream = crate::loops::Item::unrolled(&pack);
        let (seen, _) = crate::code::transfers(&stream);
        assert_eq!(seen.len(), pacrs * layout.outputs.len(), "{tiles:?}");
        for (k, output) in layout.outputs.iter().enumerate() {
            let mut whole = ConfigWords::new();
            crate::datapath::pack_config(&mut whole, output.out);
            for config in &seen[k * pacrs..(k + 1) * pacrs] {
                for &(addr, value) in whole.words() {
                    assert_eq!(
                        config.get(&(addr as u32)),
                        Some(&value),
                        "{tiles:?} output {k} word {addr}"
                    );
                }
            }
        }
        let stored = crate::loops::lower_with(&pack, false).words.len();
        per_output.push((stored, layout.outputs.len()));
    }
    let (a, b) = (per_output[1], per_output[2]);
    let words_an_output = (b.0 - a.0) / (b.1 - a.1);
    // 74 words an output when each wrote the whole configuration (16 words of three
    // instructions and a separating `NOP`); its destination takes 4, the semaphores and
    // `pack_rows` the rest.
    assert!(
        words_an_output <= 32,
        "{words_an_output} pack words an output"
    );
}

#[test]
fn lo_fidelity_is_the_established_encoding() {
    // Two MVMULs per face pair at LoFi, as the backend receives them.
    let l = plan_layout([1, 1, 1], L1Format::Fp32).unwrap();
    let [_, math, _] = matmul_roles(&l.outputs, l.sems, L1Format::Fp32, TF32_CODE, Fidelity::Lo);
    // As the backend receives them: the replays expanded.
    let math = crate::loops::frontend_stream(&math, None).unwrap();
    let mvmuls = math
        .iter()
        .filter(|i| i.word() >> 24 == encode::Mvmul::ZERO.encode().unwrap().word() >> 24)
        .count();
    assert_eq!(mvmuls, 16);
}

/// The semaphores are the plan's, not constants: a matmul planned alone
/// gets two distinct ones, and the same layout with the pair swapped builds
/// programs that differ exactly where they post and take them.
#[test]
fn the_roles_use_the_semaphores_they_are_given() {
    let l = plan_layout([1, 2, 1], L1Format::Fp32).unwrap();
    assert_ne!(l.sems.ready, l.sems.free);
    let swapped = MatmulSemaphores {
        ready: l.sems.free,
        free: l.sems.ready,
    };
    let a = matmul_roles(&l.outputs, l.sems, L1Format::Fp32, TF32_CODE, Fidelity::Lo);
    let b = matmul_roles(&l.outputs, swapped, L1Format::Fp32, TF32_CODE, Fidelity::Lo);
    assert_eq!(a[0], b[0], "the unpacker uses no semaphore");
    for role in [1, 2] {
        assert_eq!(a[role].len(), b[role].len());
        let differ = a[role]
            .iter()
            .zip(&b[role])
            .filter(|(x, y)| x.word() != y.word())
            .count();
        // One output tile: a take (`SEMWAIT`, `SEMGET`) and a post
        // (`SEMPOST`) per role, each naming its semaphore.
        assert_eq!(differ, 3, "role {role}");
    }
}

#[test]
fn each_phase_is_one_more_mvmul_per_half() {
    let l = plan_layout([1, 1, 1], L1Format::Fp32).unwrap();
    let opcode = encode::Mvmul::ZERO.encode().unwrap().word() >> 24;
    for f in [
        Fidelity::Lo,
        Fidelity::HiFi2,
        Fidelity::HiFi3,
        Fidelity::HiFi4,
    ] {
        let [_, math, _] = matmul_roles(&l.outputs, l.sems, L1Format::Fp32, TF32_CODE, f);
        let math = crate::loops::frontend_stream(&math, None).unwrap();
        let n = math.iter().filter(|i| i.word() >> 24 == opcode).count();
        assert_eq!(n as u32, 16 * f.phases(), "{f:?}");
    }
}

#[test]
fn layout_refuses_rather_than_overrunning() {
    use crate::runtime::RunError;
    // 64 FP32 A tiles alone are 263 KiB; with 64 B tiles they overrun.
    assert!(matches!(
        plan_layout([8, 8, 8], L1Format::Fp32),
        Err(RunError::DoesNotFit {
            what: "the operand tiles",
            ..
        })
    ));
    // 129 output tiles overrun the mailbox.
    assert!(matches!(
        plan_layout([129, 1, 1], L1Format::Fp32),
        Err(RunError::DoesNotFit { .. })
    ));
    assert!(plan_layout([2, 2, 2], L1Format::Fp32).is_ok());
}

/// A K too long for one circular buffer's page counters (found by Burn's own
/// `transaction` test: `[408, 261120] @ [261120, 408]`) is planned in shorter K-blocks, as a K too
/// long for L1 is. It used to panic the planner, and with it the device's server thread.
#[test]
fn a_k_longer_than_a_circular_buffer_holds_is_planned_in_blocks() {
    use crate::l1::MAX_CB_PAGES;
    // One block of this many K tiles needs more pages than the counters hold.
    let kt = MAX_CB_PAGES as usize + 1;
    assert!(
        !chunk_fits_in(
            [1, kt, 1],
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            Staging::Slots
        ),
        "an over-long block is refused, not a panic"
    );
    let shape = plan_in(
        [408, 261_120, 408],
        SrcRoute::Tf32FromFp32,
        Fidelity::HiFi4,
        Staging::Slots,
    )
    .expect("a long K is split into blocks that fit");
    let [_, kc, _] = shape.tiles;
    assert!(kc >= 1 && kc * 32 < 261_120, "{shape:?}");
    assert!(chunk_fits_in(
        shape.tiles,
        SrcRoute::Tf32FromFp32,
        Fidelity::HiFi4,
        Staging::Slots
    ));
}

/// `docs/guide/l1-residency.md`: a product's plan stands in any arena ending at or
/// above its floor, and narrows 64 bytes below it. For a one-row product with `K` whole, the
/// floor is the widest block's probe with `A` unpacked, `(kt + 1)(nc + 1) - 1` slots: at `K` =
/// 2048, 110,464 bytes of `DATA` left for a region. `plan_in` notes it, hit or miss.
#[test]
fn a_plan_stands_down_to_its_floor_and_narrows_below_it() {
    use tt_isa::{dm::TILE_SLOT, l1::DATA};
    let (route, fid) = (SrcRoute::Tf32FromFp32, Fidelity::HiFi4);
    let at = |end: u64, mkn: [usize; 3], st: Staging| {
        let was = crate::l1::set_arena_end(end);
        let p = plan_floor(mkn, route, fid, st).0;
        crate::l1::set_arena_end(was);
        p
    };
    // 1.7B `qkv`, `gate|up`, head; Qwen2.5-1.5B's `gate|up`.
    for (k, n, nc, left) in [
        (2048, 6144, 2, 110_464),
        (2048, 16_384, 2, 110_464),
        (2048, 49_152, 2, 110_464),
        (1536, 17_920, 3, 106_304),
    ] {
        let mkn = [1, k, n];
        let kt = k / 32;
        let (p, floor) = plan_floor(mkn, route, fid, Staging::Slots);
        assert_eq!(p.unwrap().tiles, [1, kt, nc], "{mkn:?}");
        assert_eq!(
            floor,
            DATA.base + TILE_SLOT * ((kt + 1) * (nc + 1) - 1) as u64,
            "{mkn:?}"
        );
        assert_eq!(DATA.end - floor, left, "{mkn:?}");
        assert_eq!(at(floor, mkn, Staging::Slots), p, "{mkn:?} at its floor");
        assert_ne!(at(floor - 64, mkn, Staging::Slots), p, "{mkn:?} below it");
        // Noted on every call, the cached ones too.
        for _ in 0..2 {
            crate::l1::take_planned();
            plan_in(mkn, route, fid, Staging::Slots);
            assert_eq!(crate::l1::take_planned().need, floor, "{mkn:?}");
        }
    }
    // Half the arena: the arena twice the probe, on `half`'s 4096-byte boundary.
    let mkn = [1024, 1024, 1024];
    let (p, floor) = plan_floor(mkn, route, fid, Staging::SlotsHalf);
    assert!(p.is_some() && floor > DATA.base);
    assert_eq!((floor - DATA.base) % (2 * 4096), 0);
    assert_eq!(at(floor, mkn, Staging::SlotsHalf), p);
    assert_ne!(at(floor - 64, mkn, Staging::SlotsHalf), p);
}

/// A BF16 `B` ([`SrcRoute::TF32_WITH_BF16_B`]) takes 2,112-byte slots in every slot layout
/// (`docs/guide/storage-formats.md`): its pairs step by them, its rings take that many
/// bytes a page, and a decode product is planned an FP32 `B`'s columns.
#[test]
fn a_bf16_b_plans_compact_slots() {
    use tt_isa::dm::{BF16_TILE_SLOT, TILE_SLOT};
    let fid = Fidelity::HiFi4;
    let (f32_b, bf16_b) = (SrcRoute::Tf32FromFp32, SrcRoute::TF32_WITH_BF16_B);
    assert_eq!(
        (f32_b.b_slot(), bf16_b.b_slot()),
        (TILE_SLOT, BF16_TILE_SLOT)
    );
    // 1.7B `qkv`, `gate|up`, `o`; Qwen2.5-1.5B's `gate|up`: an FP32 `B`'s columns a job.
    for (k, n, nc) in [
        (2048, 6144, 2),
        (2048, 16_384, 2),
        (2048, 2048, 2),
        (1536, 17_920, 3),
    ] {
        for b in [f32_b, bf16_b] {
            let (p, _) = plan_floor([1, k, n], b, fid, Staging::Slots);
            assert_eq!(p.unwrap().tiles, [1, k / 32, nc], "[1, {k}, {n}], {b:?}");
        }
    }
    let tiles = [2, 5, 3];
    for st in [Staging::Slots, Staging::SlotsHalf] {
        let l = plan_layout_route(
            tiles,
            L1Format::Fp32,
            st,
            Slots {
                a: TILE_SLOT,
                b: BF16_TILE_SLOT,
            },
        )
        .unwrap();
        for (o, out) in l.outputs.iter().enumerate() {
            let (i, j) = (o / 3, o % 3);
            for (kk, &(a, b)) in out.pairs.iter().enumerate() {
                assert_eq!(a, l.a_at + ((i * 5 + kk) as u64) * TILE_SLOT);
                assert_eq!(b, l.b_at + ((kk * 3 + j) as u64) * BF16_TILE_SLOT);
            }
        }
    }
    let (kb, _) = k_block_layout_with(
        7,
        2,
        Slots {
            a: TILE_SLOT,
            b: BF16_TILE_SLOT,
        },
    )
    .unwrap();
    assert!(kb.outputs[0]
        .pairs
        .windows(2)
        .all(|p| p[1].1 - p[0].1 == BF16_TILE_SLOT));
    let s = k_stream_layout(16, 2, BF16_TILE_SLOT).unwrap();
    let (c, _) = s.chunk(1, 16, 16, 64);
    assert!(c.outputs[0]
        .pairs
        .windows(2)
        .all(|p| p[1].1 - p[0].1 == BF16_TILE_SLOT));
    assert!(s.b_at[0].abs_diff(s.b_at[1]) >= 16 * BF16_TILE_SLOT);
    let bl = block_stream_layout(
        [2, 4, 3],
        Slots {
            a: TILE_SLOT,
            b: BF16_TILE_SLOT,
        },
    )
    .unwrap();
    let (c, _) = bl.chunk(0, [2, 4, 3]);
    assert_eq!(
        c.outputs[4].pairs[3].1,
        bl.b_at[0] + (3 * 3 + 1) * BF16_TILE_SLOT
    );
    assert_eq!(
        block_stream_bytes(
            [2, 4, 3],
            Slots {
                a: TILE_SLOT,
                b: BF16_TILE_SLOT
            }
        ),
        2 * ((8 + 6) * TILE_SLOT + 12 * BF16_TILE_SLOT)
    );
    // A packed `A` likewise: its tiles its own slot apart, the outputs FP32 slots.
    let packed_a = Slots {
        a: BF16_TILE_SLOT,
        b: TILE_SLOT,
    };
    let bl = block_stream_layout([2, 4, 3], packed_a).unwrap();
    let (c, _) = bl.chunk(1, [2, 4, 3]);
    assert_eq!(
        c.outputs[4].pairs[3].0,
        bl.a_at[1] + (4 + 3) * BF16_TILE_SLOT
    );
    assert_eq!(
        block_stream_bytes([2, 4, 3], packed_a),
        2 * (8 * BF16_TILE_SLOT + (6 + 12) * TILE_SLOT)
    );
    let l = plan_layout_route([2, 5, 3], L1Format::Fp32, Staging::Slots, packed_a).unwrap();
    assert_eq!(l.outputs[4].pairs[3].0, l.a_at + (5 + 3) * BF16_TILE_SLOT);
}

#[test]
fn the_plan_fits_and_is_maximal_along_n() {
    for (shape, fid) in [
        ([64, 784, 128], Fidelity::HiFi4),
        ([64, 784, 128], Fidelity::Lo),
        ([64, 128, 10], Fidelity::HiFi4),
        ([1, 1, 1], Fidelity::HiFi4),
        ([2048, 32, 2048], Fidelity::Lo),
    ] {
        let ChunkShape { tiles } = plan(shape, SrcRoute::Tf32FromFp32, fid).unwrap();
        assert!(
            chunk_fits(tiles, SrcRoute::Tf32FromFp32, fid),
            "{shape:?} {tiles:?}"
        );
        let nt = shape[2].div_ceil(32);
        if tiles[2] < nt {
            let wider = [tiles[0], tiles[1], tiles[2] + 1];
            assert!(
                !chunk_fits(wider, SrcRoute::Tf32FromFp32, fid),
                "{shape:?} {tiles:?}"
            );
        }
    }
}

#[test]
fn chunking_reassembles_the_whole_product() {
    // Small-integer operands, so every order of summation is exact and the
    // host reference is the answer. The "device" here is the host.
    let [m, k, n] = [70, 900, 150];
    let a: Vec<f32> = (0..m * k).map(|i| ((i * 7) % 5) as f32 - 2.0).collect();
    let b: Vec<f32> = (0..k * n).map(|i| ((i * 3) % 7) as f32 - 3.0).collect();
    let host = |a: &[f32], b: &[f32], [m, k, n]: [usize; 3]| -> Vec<f32> {
        (0..m * n)
            .map(|x| (0..k).map(|q| a[x / n * k + q] * b[q * n + x % n]).sum())
            .collect()
    };
    let mut runs = 0;
    let c = matmul_chunked::<crate::runtime::RunError>(
        &a,
        &b,
        [m, k, n],
        SrcRoute::Tf32FromFp32,
        Fidelity::HiFi4,
        |a, b, mkn| {
            runs += 1;
            Ok(host(a, b, mkn))
        },
    )
    .unwrap();
    assert!(runs > 1, "the shape must need more than one run");
    assert_eq!(c, host(&a, &b, [m, k, n]));
}
