//! Tensor parallelism (`docs/guide/multi-card.md`), dual-chip simulator: the tensor-parallel
//! engine (`burn_tt::tp::TpEngine`) op by op, driven through its `Engine` methods as the Burn
//! server drives them.
//!
//! The claims:
//! * a product of a replicated row (1, 7 or 32 rows) and a weight dealt over the cards
//!   (`place_split`, fused segments each split, ragged ones too) is the same product of the same
//!   weight replicated -- one card's -- bit for bit (fractions), and the host's exact product
//!   (integers); after the parts are stored BFP8 as well;
//! * a transposed replicated table read as a head is dealt by row views, bit for bit the whole
//!   product;
//! * a split weight is read by a product alone: any other op, a download, a second split, a
//!   transposed read and a product of more than 32 rows are refused by name; a gather wider than
//!   the reserve's step grows it;
//! * products over split weights in a trace (a chain through an element-wise op) replay with new
//!   inputs as fresh runs;
//! * the cross-card rule: a freed destination is not a destination again before two more
//!   exchanges. **Negative control** (`tp::probe_reuse_at_once`): reused at once, while card 0 is
//!   held back by a long product, card 1's next gather lands in the slots card 0's consumer has
//!   yet to read, and the consumer's result is wrong.
//!
//! * element-wise chains (main's G2.1/G2.2 graphs, one op of an interned `sfpu::chain` kind, as
//!   burn-fusion's `dag` fuser sends them through `Engine::eltwise_op`): over two or three
//!   operands split alike they run on each card's columns with no exchange, one card's bit for
//!   bit; a chain with a row sum gathers its operands first. **Negative control:** a split operand
//!   beside a replicated one is gathered (the engine before the merge gathered every chain).
//!
//! * attention by head: a layer whose `qkv` is dealt by heads and whose KV cache
//!   is placed by heads (`place_heads`, half its columns a card) runs RoPE, the cache's writes
//!   and decode attention on each card's heads, eager and traced, multi-head, grouped-query and
//!   an odd count of key/value heads, every output bit for bit one card's, gathering only the
//!   context; a prompt chunk's composed attention over it likewise; RoPE by heads is the host's
//!   too (integers). **Negative controls:** every card's heads rebased to its part's start
//!   (`tp::probe_heads_at_part_start`) fails the decode and chunk gates; the cache read by any
//!   other op, a chunk's rows a card read by any other op, and a head not whole tiles are refused
//!   by name.
//!
//! * the greedy pick on a row held split (a tied head's logits): each card's argmax
//!   of its columns as one partial, one small exchange, the choice over both on both cards: the
//!   single card's id bit for bit over crafted rows (ties across and within the halves, NaN in
//!   either, both or a whole half, `-0`/`+0`, infinities, all `-inf`, ragged, a tile row of rows,
//!   a half past one choice's partials) and random ones, with the other card's columns poisoned;
//!   eager and in a trace replayed with new inputs, one exchange and no logits gather unless the
//!   logits are read. **Negative control** (`tp::probe_split_pick_local`, each card counting from
//!   its own first column) fails the cross-half tie and card 1's best.
//! * a capture that reads another trace's split result whole (a sampler's choice over a step's
//!   logits) records the join, so each replay reads that trace's last replay's columns from both
//!   cards, the result whole after; replayed alone, the other trace leaves it split again. Before
//!   the fix (a capture's start joined it eagerly, the capture holding no join) it failed from its
//!   first round.
//!
//! * the step's meter: the decode step's trace holds the exchanges the model's
//!   dimensions predict (two a layer, the Megatron layout's partials), each labelled by what made
//!   the result, each sender's entries moving its tensors' bytes, each sender's `SENT` advancing by
//!   the records' transfers over a replay; with `tp::probe_no_exchanges`, the step replays with
//!   every gather but the pick's the exchange op alone (nothing else sent, the logits no longer the
//!   real run's), and the probe off again, the real run's bit for bit (**positive control**).
//!
//! * one product per projection a card: a card holds a fused weight's shares as one
//!   weight, and card 0 runs as many ops for a product over it as for the weight replicated, its
//!   replays one card's and the host's bit for bit. **Negative control**
//!   (`tp::probe_parts_one_tile_off`): a card's second part one tile column off changes the product.
//!
//! * the Megatron layout (the only layout: gathers at the
//!   product and the columns layout are retired): row-parallel products bit for bit the one-card
//!   oracle (`TT_ROW_PARALLEL=halves`) and the host's, and Burn's Llama on two cards bit for bit
//!   the oracle on ttsim's one-chip engine. **Negative controls:** a `K` half one tile off, card
//!   1's rows doubled.
//!
//! * planned L1 residency on a mesh capture (`docs/guide/l1-residency.md`): each card plans
//!   its own capture, and a plan pass, its planned capture and the one applying the kept plan
//!   replay the host's product bit for bit, what the exchanges move kept in GDDR. **Negative
//!   control:** card 0's plan with its resident tensors at one offset replays wrong bits.
//!
//! * an op one card refuses (its GDDR full at every room up to what the op needs) keeps nothing on
//!   either, and leaves its operands as they were. **Control:** before the engine freed the other
//!   card's result, card 0 kept one for each element-wise op card 1 refused.
//!
//! The performance contract's BF16 results cannot run here (ttsim packs no BF16): its gate is
//! silicon's (`silicon_tp_decode`). A BF16 cache by heads is gated here with BF16 rows uploaded.

#![cfg(not(feature = "silicon"))]

use burn_tt::tp::TpEngine;
use burn_tt::{BufferId, Engine, InputPayload, OutputKind, OutputPayload};
use tt_device::Device;
use tt_isa::eth::Ethernet;
use tt_kernels::index::Repeats;
use tt_kernels::link::Link;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::mesh::Mesh;
use tt_kernels::session::{Session, TileChoice};
use tt_tests::tp::{fractions, host_matmul, integers};
use tt_ttsim::{fork_scope, LibTtsim, Simulator};

/// `bh_x2`'s two links, card 0 at `a` (`step291`).
const LINKS: [(u8, u8); 2] = [(2, 12), (15, 5)];

type E<'a> = TpEngine<LibTtsim<'a>>;

fn with_engine(tiles: usize, reserve: usize, f: impl FnOnce(&mut E<'_>)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = Simulator::open_path(tt_ttsim::x2_lib_path()).unwrap();
        let sessions: Vec<Session<LibTtsim<'_>>> = sim
            .transports()
            .into_iter()
            .map(|t| {
                let dev = Device::open(t).unwrap();
                let mut s = Session::open(
                    dev,
                    tt_firmware_images::ROLES,
                    TileChoice::Count(tiles),
                    |_, _| Ok(None),
                )
                .unwrap();
                s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                    .unwrap();
                s
            })
            .collect();
        let sessions = sessions.try_into().ok().unwrap();
        let t = |x| Ethernet::FULL.tile(x).unwrap();
        let links = LINKS.map(|(a, b)| Link { a: t(a), b: t(b) });
        let mesh = Mesh::new(sessions, links, tt_firmware_images::ETH_E1).unwrap();
        let mut engine = TpEngine::new(
            mesh,
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            1 << 40,
            reserve,
        )
        .unwrap();
        f(&mut engine);
    }) {
        panic!("{e}");
    }
}

/// Segments dealt by tile columns.
fn tiles(widths: &[usize]) -> Vec<(usize, usize)> {
    widths.iter().map(|&w| (w, 32)).collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// A weight uploaded twice: replicated (one card's product) and dealt over `segments`.
fn weight(e: &mut E<'_>, w: &[f32], k: usize, segments: &[usize]) -> (BufferId, BufferId) {
    let n: usize = segments.iter().sum();
    let rep = e.upload(w, k, n).unwrap();
    let split = e.upload(w, k, n).unwrap();
    e.place_split(split, 1, &tiles(segments)).unwrap();
    (rep, split)
}

fn product(e: &mut E<'_>, a: BufferId, b: BufferId) -> Vec<f32> {
    let (c, _) = e.matmul_dram(a, false, b, false).unwrap();
    let v = e.download(c).unwrap();
    e.free(c);
    v
}

#[test]
fn split_products_are_the_replicated_product() {
    with_engine(12, 1024, |e| {
        for (m, k, segments) in [
            (1usize, 1024usize, vec![256usize, 128, 128]),
            (7, 256, vec![96, 64, 100]),
            (32, 256, vec![512]),
        ] {
            let n: usize = segments.iter().sum();
            let what = format!("[{m}, {k}] @ [{k}, {n}] in segments {segments:?}");
            // Fractions against the replicated weight; integers against the host too.
            for exact in [false, true] {
                let (a, w) = match exact {
                    false => (fractions(1, m * k), fractions(2, k * n)),
                    true => (integers(3, m * k), integers(4, k * n)),
                };
                let x = e.upload(&a, m, k).unwrap();
                let (rep, split) = weight(e, &w, k, &segments);
                let one = product(e, x, rep);
                let got = product(e, x, split);
                assert_eq!(
                    bits(&got),
                    bits(&one),
                    "{what}, exact {exact}: against one card"
                );
                if exact {
                    assert_eq!(
                        bits(&got),
                        bits(&host_matmul(&a, &w, m, k, n)),
                        "{what}: against the host"
                    );
                }
                // Stored BFP8, part by part and whole: the same products.
                let fmt = Some(tt_kernels::bfp::BfpFormat::Bfp8);
                let (rep8, _) = e.cast_bfp(rep, fmt).unwrap();
                let (split8, _) = e.cast_bfp(split, fmt).unwrap();
                let one = product(e, x, rep8);
                let got = product(e, x, split8);
                assert_eq!(bits(&got), bits(&one), "{what}, exact {exact}: BFP8");
                for b in [x, rep, split, rep8, split8] {
                    e.free(b);
                }
            }
        }
    });
}

/// `silicon_tp_decode`'s negative control in small: card 1's half of a dealt weight corrupted
/// (`tp::probe_perturb_next_split`) changes the product, stored F32 and stored BFP8 after it is
/// dealt (a model's order: dealt, then cast), and only the columns of card 1's first part.
#[test]
fn a_corrupted_half_changes_the_product_in_every_stored_format() {
    with_engine(12, 1024, |e| {
        let (m, k, segments) = (1usize, 256usize, vec![128usize, 64, 64]);
        let n: usize = segments.iter().sum();
        let (a, w) = (fractions(5, m * k), fractions(6, k * n));
        let x = e.upload(&a, m, k).unwrap();
        let (rep, good) = weight(e, &w, k, &segments);
        burn_tt::tp::probe_perturb_next_split();
        let (_, bad) = weight(e, &w, k, &segments);
        let fmt = Some(tt_kernels::bfp::BfpFormat::Bfp8);
        let (good8, _) = e.cast_bfp(good, fmt).unwrap();
        let (bad8, _) = e.cast_bfp(bad, fmt).unwrap();
        // Card 1's first part: the second half of the first segment.
        let (c0, cw) = burn_tt::tp::deal(&segments, 1)[0];
        let card1: Vec<usize> = (c0..c0 + cw).collect();
        for (what, good, bad) in [("F32", good, bad), ("BFP8", good8, bad8)] {
            let (g, b) = (product(e, x, good), product(e, x, bad));
            for j in 0..n {
                if card1.contains(&j) {
                    assert_eq!(b[j], 2.0 * g[j], "{what}: column {j} doubled");
                } else {
                    assert_eq!(
                        b[j].to_bits(),
                        g[j].to_bits(),
                        "{what}: column {j} untouched"
                    );
                }
            }
            assert_ne!(bits(&b), bits(&g), "{what}: the corruption seen");
        }
        for b in [x, rep, good, bad, good8, bad8] {
            e.free(b);
        }
    });
}

/// `silu(gate) * up` on a split
/// `gate|up` product runs on each card's columns and stays split, so the chain gathers
/// `silu * up`'s columns once (the next product's `A`), never `gate|up`'s; every result bit for
/// bit one card's, eager and traced. A block not split alike (one tile column off) runs whole: gathered first, still bit for bit.
#[test]
fn silu_times_up_on_alike_splits_stays_split() {
    use burn_tt::BlockArg;
    use tt_kernels::sfpu::ops::kind_sfpu;
    with_engine(12, 1024, |e| {
        let (m, k, ff) = (1usize, 256usize, 192usize);
        let silu_mul = tt_kernels::tensor::Eltwise {
            kind: kind_sfpu::SILU_MUL,
            scalar: 0.0,
            scalar2: 0.0,
        };
        let (a, w1, w2) = (
            fractions(7, m * k),
            fractions(8, k * 2 * ff),
            fractions(9, ff * k),
        );
        let x = e.upload(&a, m, k).unwrap();
        let (gu_rep, gu) = weight(e, &w1, k, &[ff, ff]);
        let (down_rep, down) = weight(e, &w2, ff, &[k]);
        let blocks = |id: BufferId, shift: usize| {
            (
                BlockArg {
                    id,
                    at: [0, shift],
                    dims: [m, ff],
                },
                BlockArg {
                    id,
                    at: [0, ff + shift],
                    dims: [m, ff - shift.min(ff)],
                },
            )
        };
        // One card's chain.
        let one = |e: &mut E<'_>, gu: BufferId, down: BufferId| {
            let (y, _) = e.matmul_dram(x, false, gu, false).unwrap();
            let (g, u) = blocks(y, 0);
            let (h, _) = e
                .eltwise_blocks_as(silu_mul, g, Some(u), None, false)
                .unwrap();
            let (z, _) = e.matmul_dram(h, false, down, false).unwrap();
            let out = (e.download(h).unwrap(), e.download(z).unwrap());
            for b in [y, h, z] {
                e.free(b);
            }
            out
        };
        let want = one(e, gu_rep, down_rep);
        let x0 = e.exchanges();
        let (y, _) = e.matmul_dram(x, false, gu, false).unwrap();
        assert_eq!(e.exchanges() - x0, 0, "gate|up held split");
        let (g, u) = blocks(y, 0);
        let (h, _) = e
            .eltwise_blocks_as(silu_mul, g, Some(u), None, false)
            .unwrap();
        assert_eq!(e.exchanges() - x0, 0, "silu * up held split");
        let (z, _) = e.matmul_dram(h, false, down, false).unwrap();
        // `silu * up` gathered as the product's `A`; `down`'s own at its read.
        let (got_h, got_z) = (e.download(h).unwrap(), e.download(z).unwrap());
        assert_eq!(e.exchanges() - x0, 2, "two gathers");
        assert_eq!(bits(&got_h), bits(&want.0), "silu * up");
        assert_eq!(bits(&got_z), bits(&want.1), "down");
        for b in [y, h, z] {
            e.free(b);
        }
        // Not alike: the blocks a tile column on, so each card's columns straddle them.
        let (y, _) = e.matmul_dram(x, false, gu, false).unwrap();
        let (yr, _) = e.matmul_dram(x, false, gu_rep, false).unwrap();
        let (g, u) = (
            BlockArg {
                id: y,
                at: [0, 32],
                dims: [m, ff],
            },
            BlockArg {
                id: y,
                at: [0, ff + 32],
                dims: [m, ff - 32],
            },
        );
        let g = BlockArg {
            dims: [m, ff - 32],
            ..g
        };
        let x0 = e.exchanges();
        let (h, _) = e
            .eltwise_blocks_as(silu_mul, g, Some(u), None, false)
            .unwrap();
        assert_eq!(
            e.exchanges() - x0,
            1,
            "a block not split alike is gathered first"
        );
        let (hr, _) = e
            .eltwise_blocks_as(
                silu_mul,
                BlockArg { id: yr, ..g },
                Some(BlockArg { id: yr, ..u }),
                None,
                false,
            )
            .unwrap();
        assert_eq!(
            bits(&e.download(h).unwrap()),
            bits(&e.download(hr).unwrap())
        );
        for b in [x, gu_rep, gu, down_rep, down, y, yr, h, hr] {
            e.free(b);
        }
    });
}

/// burn-fusion's element-wise graphs (`burn_tt::fusion::dag`) reach the engine as one op of an
/// interned chain kind (`tt_kernels::sfpu::chain`) over whole buffers (`Engine::eltwise_op`).
#[test]
fn element_wise_chains_on_alike_splits_stay_split() {
    use tt_kernels::kind;
    use tt_kernels::sfpu::chain::{self, Chain, Link, Src};
    use tt_kernels::sfpu::ops::kind_sfpu;
    let (i, l) = (Src::Input, Src::Link);
    let op = |inputs: usize, links: Vec<Link>| tt_kernels::tensor::Eltwise {
        kind: chain::intern(Chain::new(inputs, links).unwrap()).unwrap(),
        scalar: 0.0,
        scalar2: 0.0,
    };
    let link = |kind, args| Link::new(kind, [0.0; 2], args);
    // sigmoid(a * b); sigmoid(a * b + c); the column sums of a * b (a row sum: one row).
    let two = op(
        2,
        vec![
            link(kind::MUL, vec![i(0), i(1)]),
            link(kind_sfpu::SIGMOID, vec![l(0)]),
        ],
    );
    let three = op(
        3,
        vec![
            link(kind::MUL, vec![i(0), i(1)]),
            link(kind::ADD, vec![l(0), i(2)]),
            link(kind_sfpu::SIGMOID, vec![l(1)]),
        ],
    );
    let sum = op(
        2,
        vec![
            link(kind::MUL, vec![i(0), i(1)]),
            Link::new(chain::SUM_ROWS, [32.0, 0.0], vec![l(0)]),
        ],
    );
    with_engine(12, 1024, |e| {
        let (m, k, n) = (32usize, 256usize, 192usize);
        let (rep, split) = weight(e, &fractions(1, k * 2 * n), k, &[n, n]);
        let xs: Vec<BufferId> = (0..3)
            .map(|s| e.upload(&fractions(10 + s, m * k), m, k).unwrap())
            .collect();
        let products = |e: &mut E<'_>, w: BufferId| -> Vec<BufferId> {
            xs.iter()
                .map(|&x| e.matmul_dram(x, false, w, false).unwrap().0)
                .collect()
        };
        let ys_rep = products(e, rep);
        let x0 = e.exchanges();
        let ys = products(e, split);
        assert_eq!(e.exchanges() - x0, 0, "the products held split");
        let run = |e: &mut E<'_>, f, ys: &[BufferId], inputs: usize| {
            let (b, c) = ((inputs > 1).then(|| ys[1]), (inputs > 2).then(|| ys[2]));
            e.eltwise_op(f, ys[0], b, c).unwrap().0
        };
        for (name, f, inputs) in [("two operands", two, 2), ("three operands", three, 3)] {
            let want = run(e, f, &ys_rep, inputs);
            let x0 = e.exchanges();
            let got = run(e, f, &ys, inputs);
            assert_eq!(e.exchanges() - x0, 0, "{name}: held split");
            assert_eq!(
                bits(&e.download(got).unwrap()),
                bits(&e.download(want).unwrap()),
                "{name}: one card's bit for bit"
            );
            assert_eq!(e.exchanges() - x0, 1, "{name}: gathered when read");
            e.free(got);
            e.free(want);
        }
        // A row sum is not column-local in its rows' shape: its split operands are gathered.
        let want = run(e, sum, &ys_rep[1..], 2);
        let x0 = e.exchanges();
        let got = run(e, sum, &ys[1..], 2);
        let gathered = e.exchanges() - x0;
        assert!(gathered > 0, "a row sum's operands gathered");
        assert_eq!(
            bits(&e.download(got).unwrap()),
            bits(&e.download(want).unwrap()),
            "a row sum: one card's bit for bit"
        );
        e.free(got);
        e.free(want);
        // Negative control: a split operand beside a replicated one is not split alike.
        let want = run(e, two, &ys_rep, 2);
        let x0 = e.exchanges();
        let got = e.eltwise_op(two, ys[0], Some(ys_rep[1]), None).unwrap().0;
        assert_eq!(
            e.exchanges() - x0,
            1,
            "a split operand beside a replicated one is gathered"
        );
        assert_eq!(
            bits(&e.download(got).unwrap()),
            bits(&e.download(want).unwrap())
        );
        println!("MEASURE tp chains: split alike held split; a row sum gathered {gathered}");
        let all = [rep, split, got, want].into_iter().chain(xs.clone());
        for b in all.chain(ys).chain(ys_rep) {
            e.free(b);
        }
    });
}

#[test]
fn a_tied_head_is_dealt_by_row_views() {
    with_engine(12, 1024, |e| {
        let (v, h) = (burn_tt::tp::TRANSPOSED_SPLIT_MIN + 96, 256);
        let table = e.upload(&fractions(10, v * h), v, h).unwrap();
        let x = e.upload(&fractions(11, h), 1, h).unwrap();
        let before = e.exchanges();
        let (c, dims) = e.matmul_dram(x, false, table, true).unwrap();
        assert_eq!(dims, [1, v]);
        // Held split (v2) until it is read whole.
        assert_eq!(
            e.exchanges(),
            before,
            "the head was dealt, not yet gathered"
        );
        let got = e.download(c).unwrap();
        assert_eq!(e.exchanges(), before + 1, "gathered when read");
        burn_tt::tp::probe_whole_products(true);
        let (w, _) = e.matmul_dram(x, false, table, true).unwrap();
        burn_tt::tp::probe_whole_products(false);
        assert_eq!(
            e.exchanges(),
            before + 1,
            "the whole product gathered nothing"
        );
        assert_eq!(bits(&got), bits(&e.download(w).unwrap()));
    });
}

#[test]
fn a_split_weight_is_read_by_a_product_alone() {
    with_engine(4, 16, |e| {
        let (k, n) = (64, 128);
        let w = e.upload(&fractions(20, k * n), k, n).unwrap();
        e.place_split(w, 1, &[(n, 32)]).unwrap();
        let named = |r: Result<(BufferId, [usize; 2]), burn_tt::TtError>, what: &str| {
            let err = r.err().unwrap_or_else(|| panic!("{what}: not refused"));
            assert!(
                err.to_string().contains("split over the cards"),
                "{what}: {err}"
            );
        };
        named(
            e.eltwise(tt_kernels::kind::ADD_SCALAR, 1.0, w, None),
            "an element-wise op",
        );
        named(e.sum_rows(w), "a reduction");
        assert!(e.download(w).is_err(), "a download");
        assert!(e.place_split(w, 1, &[(n, 32)]).is_err(), "a second split");
        let other = e.upload(&fractions(21, k * n), k, n).unwrap();
        assert!(
            e.place_split(other, 1, &[(64, 32), (32, 32)]).is_err(),
            "segments short of the columns"
        );
        assert!(
            e.place_split(other, 2, &[(k, 32)]).is_err(),
            "along a third dimension"
        );
        let x = e.upload(&fractions(22, k), 1, k).unwrap();
        named(e.matmul_dram(w, false, x, false), "a split `A`");
        assert!(
            e.matmul_dram(x, false, w, true).is_err(),
            "a split weight transposed"
        );
        let tall = e.upload(&fractions(23, 33 * k), 33, k).unwrap();
        assert!(e.matmul_dram(tall, false, w, false).is_err(), "33 rows");
        // A gather wider than the reserve's step (16 tiles) grows it.
        let wide = e.upload(&fractions(24, k * 1024), k, 1024).unwrap();
        e.place_split(wide, 1, &[(1024, 32)]).unwrap();
        let (g, dims) = e.matmul_dram(x, false, wide, false).unwrap();
        assert_eq!(dims, [1, 1024]);
        e.download(g).unwrap();
        // The engine still works after the refusals.
        let (c, _) = e.matmul_dram(x, false, w, false).unwrap();
        e.download(c).unwrap();
    });
}

#[test]
fn traced_split_products_replay_as_fresh_runs() {
    with_engine(12, 1024, |e| {
        let (k, n) = (1024, 1024);
        let ws = [integers(30, k * n), integers(31, k * n)];
        let mut split = Vec::new();
        for w in &ws {
            let id = e.upload(w, k, n).unwrap();
            e.place_split(id, 1, &[(512, 32), (512, 32)]).unwrap();
            split.push(id);
        }
        let x = e.upload(&integers(32, k), 1, k).unwrap();
        e.begin_trace().unwrap();
        let (y1, _) = e.matmul_dram(x, false, split[0], false).unwrap();
        // Scaled down so the second product stays exact in TF32: 2^-6 is exact.
        let (h, _) = e
            .eltwise(tt_kernels::kind::MUL_SCALAR, 1.0 / 64.0, y1, None)
            .unwrap();
        let (y2, _) = e.matmul_dram(h, false, split[1], false).unwrap();
        let trace = e.end_trace().unwrap();
        for round in 0..3u64 {
            let a = integers(40 + round, k);
            let run = e
                .run_generic_trace(
                    trace,
                    &[(x, InputPayload::F32(a.clone()))],
                    &[(y1, OutputKind::F32), (y2, OutputKind::F32)],
                )
                .unwrap();
            let want1 = host_matmul(&a, &ws[0], 1, k, n);
            let hh: Vec<f32> = want1.iter().map(|v| v / 64.0).collect();
            let want2 = host_matmul(&hh, &ws[1], 1, k, n);
            let got: Vec<Vec<f32>> = run
                .outputs
                .into_iter()
                .map(|o| match o {
                    OutputPayload::F32(v) => v,
                    _ => panic!("F32 outputs"),
                })
                .collect();
            assert_eq!(
                bits(&got[0]),
                bits(&want1),
                "round {round}: the first product"
            );
            assert_eq!(bits(&got[1]), bits(&want2), "round {round}: the second");
        }
        e.release_trace(trace);
    });
}

/// Planned L1 residency on a mesh capture (`docs/guide/l1-residency.md`): each card plans its
/// own capture (a plan pass, then a capture applying it, then one applying the plan kept under its
/// key), and the tensors the exchange moves stay in GDDR, where the E1s read and write them
/// (`residency::Reason::Agent`): a column-split product, element-wise ops on its result, a
/// row-parallel product (one exchange of its partials) and a scale, three times over, each replay
/// the host's product bit for bit. The exchanges move the engine's gather reserve, which a plan
/// pass that grew it and the capture after it both see outside the capture; a capture's own tensor
/// an exchange moves is kept in GDDR (`residency::tests::tensors_an_agent_moves_stay_in_gddr`).
/// Before the reserve was left out of the capture's log, the planned capture found op 0 moving
/// other tensors than its plan pass, queued nothing more, and its first exchange never sent.
/// **Control:** card 0's plan with every resident tensor at one offset
/// (`Session::probe_mutate_plan`) replays wrong bits.
#[test]
fn a_planned_mesh_capture_keeps_what_the_exchanges_move_in_gddr() {
    use tt_kernels::kind;
    use tt_kernels::residency::{Place, Reason};
    with_engine(12, 1024, |e| {
        e.set_residency(tt_kernels::session::RESIDENCY_REGION)
            .unwrap();
        let (m, k0, k, n, unit) = (1, 64, 256, 96, 64);
        let (wc, w) = (integers(71, k0 * k), integers(72, k * n));
        let x = e.upload(&integers(70, m * k0), m, k0).unwrap();
        let c = e.upload(&wc, k0, k).unwrap();
        e.place_split(c, 1, &[(k, unit)]).unwrap();
        let b = e.upload(&w, k, n).unwrap();
        e.place_split(b, 0, &[(k, unit)]).unwrap();
        // Three times over, so the first passes' exchanged buffers are freed inside the capture (a
        // freed destination waits two exchanges, `a_freed_destination_waits_two_exchanges`), as a
        // model's are: the last pass's result is the output.
        let graph = |e: &mut E<'_>| -> BufferId {
            let mut last: Option<BufferId> = None;
            for _ in 0..3 {
                let (y, _) = e.matmul_dram(x, false, c, false).unwrap();
                // `h` is still to be read when `h2` is written: 1.5 y.
                let (h, _) = e.eltwise(kind::MUL_SCALAR, 0.5, y, None).unwrap();
                let (h2, _) = e.eltwise(kind::MUL_SCALAR, 2.0, h, None).unwrap();
                let (h3, _) = e.eltwise(kind::ADD, 0.0, h2, Some(h)).unwrap();
                let before = e.exchanges();
                let (z, _) = e.matmul_dram(h3, false, b, false).unwrap();
                assert_eq!(e.exchanges() - before, 1, "one exchange, the partials'");
                let (o, _) = e.eltwise(kind::MUL_SCALAR, 0.25, z, None).unwrap();
                for id in [y, h, h2, h3, z].into_iter().chain(last) {
                    e.free(id);
                }
                last = Some(o);
            }
            last.expect("three passes")
        };
        let check = |e: &mut E<'_>, trace: u64, o: BufferId, what: &str| {
            for round in 0..3u64 {
                let a = integers(80 + round, m * k0);
                let run = e
                    .run_generic_trace(
                        trace,
                        &[(x, InputPayload::F32(a.clone()))],
                        &[(o, OutputKind::F32)],
                    )
                    .unwrap();
                let y: Vec<f32> = host_matmul(&a, &wc, m, k0, k)
                    .iter()
                    .map(|v| v * 1.5)
                    .collect();
                let want: Vec<f32> = host_matmul(&y, &w, m, k, n)
                    .iter()
                    .map(|v| v * 0.25)
                    .collect();
                let Some(OutputPayload::F32(got)) = run.outputs.into_iter().next() else {
                    panic!("an F32 output");
                };
                assert_eq!(bits(&got), bits(&want), "{what}, round {round}");
            }
        };

        e.begin_trace_planning().unwrap();
        let o = graph(e);
        let pass = e.end_trace().unwrap();
        assert!(e.has_pending_plan().unwrap(), "a card planned its capture");
        let applied = e
            .mesh()
            .card(0)
            .probe_last_plan()
            .expect("card 0 planned its capture");
        let (g, p) = (&applied.graph, &applied.plan);
        // What the exchanges move is the engine's gather reserve, allocated outside the
        // capture (`Session::empty_outside_pool`), or else marked and kept in GDDR.
        for t in (0..g.tensors.len()).filter(|&t| g.tensors[t].agent) {
            assert_eq!(p.place[t], Place::Gddr(Reason::Agent), "tensor {t}");
            assert!(!p.dropped.contains(&t), "tensor {t}'s writes kept");
        }
        assert!(p.resident().count() > 0, "something else is resident");
        // Control: card 0's plan with every resident tensor at one offset, each written onto
        // others still to be read.
        assert!(e.mesh().card(0).probe_mutate_plan(|g, plan| {
            for place in plan.place.iter_mut() {
                if let Place::Resident { offset, .. } = place {
                    *offset = 0;
                }
            }
            assert!(plan.check(g).is_err(), "the check took the overlaps");
        }));
        e.release_trace(pass);
        e.free(o);
        assert!(
            e.begin_trace_planned(0x0c0).unwrap(),
            "the mutated plan applied"
        );
        let o = graph(e);
        let bad = e.end_trace().unwrap();
        let caught =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check(e, bad, o, "mutated")));
        assert!(
            caught.is_err(),
            "control: resident tensors written onto each other changed nothing"
        );
        e.release_trace(bad);
        e.free(o);

        e.begin_trace_planning().unwrap();
        let o = graph(e);
        let pass = e.end_trace().unwrap();
        assert!(e.has_pending_plan().unwrap());
        e.release_trace(pass);
        e.free(o);

        let key = 0x0c1;
        assert!(e.begin_trace_planned(key).unwrap(), "the plan applied");
        let o = graph(e);
        let planned = e.end_trace().unwrap();
        check(e, planned, o, "planned");
        e.release_trace(planned);
        e.free(o);

        assert!(e.begin_trace_cached(key).unwrap(), "the plan kept");
        let o = graph(e);
        let cached = e.end_trace().unwrap();
        check(e, cached, o, "cached");
        e.release_trace(cached);
        for id in [o, x, c, b] {
            e.free(id);
        }
    });
}

/// A capture that reads another trace's split result whole (a sampler's choice over a decode
/// step's logits, `crates/tt-serve`): the join is recorded in it and replayed with it, so each of
/// its replays reads the other trace's last replay's columns from both cards. **Negative
/// control** (before the fix, 2026-12-05): the capture's start joined the result eagerly, so the
/// capture held no join and its replays read the other card's columns of the replay before the
/// capture: wrong from the first round.
#[test]
fn a_capture_reading_another_traces_split_result_joins_it_at_each_replay() {
    with_engine(12, 1024, |e| {
        // `y = x @ w1` exact in TF32 (|y| <= 256), `z = y @ w2` exact in FP32.
        let (k, n, m) = (64, 1024, 64);
        let (w1, w2) = (integers(60, k * n), integers(61, n * m));
        let split = e.upload(&w1, k, n).unwrap();
        e.place_split(split, 1, &[(512, 32), (512, 32)]).unwrap();
        let rep = e.upload(&w2, n, m).unwrap();
        let x = e.upload(&integers(62, k), 1, k).unwrap();
        // Trace A: its product left split, as a decode step's logits.
        e.begin_trace().unwrap();
        let (y, _) = e.matmul_dram(x, false, split, false).unwrap();
        let a = e.end_trace().unwrap();
        e.run_generic_trace(a, &[(x, InputPayload::F32(integers(63, k)))], &[])
            .unwrap();
        // Trace B reads A's result whole: the join is the capture's own.
        let before = e.exchanges();
        e.begin_trace().unwrap();
        let (z, _) = e.matmul_dram(y, false, rep, false).unwrap();
        let b = e.end_trace().unwrap();
        assert_eq!(
            e.exchanges(),
            before + 1,
            "the join recorded in B's capture"
        );
        for round in 0..3u64 {
            let xa = integers(70 + round, k);
            e.run_generic_trace(a, &[(x, InputPayload::F32(xa.clone()))], &[])
                .unwrap();
            let run = e
                .run_generic_trace(b, &[], &[(z, OutputKind::F32)])
                .unwrap();
            let OutputPayload::F32(got) = &run.outputs[0] else {
                panic!("F32 output")
            };
            let want = host_matmul(&host_matmul(&xa, &w1, 1, k, n), &w2, 1, n, m);
            assert_eq!(bits(got), bits(&want), "round {round}: B read A's replay");
            // B's replay joined it: read whole with no exchange more.
            let before = e.exchanges();
            assert_eq!(
                bits(&e.download(y).unwrap()),
                bits(&host_matmul(&xa, &w1, 1, k, n)),
                "round {round}: A's result"
            );
            assert_eq!(
                e.exchanges(),
                before,
                "round {round}: whole after B's replay"
            );
        }
        // A replayed alone: its result split again, joined when read.
        let xa = integers(80, k);
        e.run_generic_trace(a, &[(x, InputPayload::F32(xa.clone()))], &[])
            .unwrap();
        let before = e.exchanges();
        assert_eq!(
            bits(&e.download(y).unwrap()),
            bits(&host_matmul(&xa, &w1, 1, k, n))
        );
        assert_eq!(e.exchanges(), before + 1, "split after A's replay");
        e.release_trace(b);
        e.release_trace(a);
    });
}

/// Card 0 held back by a long product, card 1 runs on to the next gather. Returns whether the
/// consumer of the first gather, issued on card 0 behind the long product, read it intact.
fn consumer_reads_intact(e: &mut E<'_>) -> bool {
    let (k, n) = (1024, 512);
    let w = e.upload(&integers(50, k * n), k, n).unwrap();
    e.place_split(w, 1, &[(n, 32)]).unwrap();
    let (a1, a2) = (integers(51, k), integers(52, k));
    let x1 = e.upload(&a1, 1, k).unwrap();
    let x2 = e.upload(&a2, 1, k).unwrap();
    e.mesh().sync().unwrap();
    let (y1, _) = e.matmul_dram(x1, false, w, false).unwrap();
    // Gathered now (a read of it whole), ahead of card 0's long product: card 1 then runs far
    // ahead of card 0's consumer.
    let (early, _) = e
        .eltwise(tt_kernels::kind::ADD_SCALAR, 0.0, y1, None)
        .unwrap();
    // Card 0 busy for a while.
    let s = e.mesh().card(0);
    // A long `K` over few columns: few lists to enqueue (the host does not wait for room), much
    // to compute.
    let la = s.upload(&fractions(53, 16384), 1, 16384).unwrap();
    let lb = s.upload(&fractions(54, 16384 * 384), 16384, 384).unwrap();
    let long = s
        .matmul_dram(
            &la,
            false,
            &lb,
            false,
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            1 << 40,
        )
        .unwrap();
    // The consumer (`y1 + 0`), then the gather freed and the next one made.
    let (c1, _) = e
        .eltwise(tt_kernels::kind::ADD_SCALAR, 0.0, y1, None)
        .unwrap();
    e.free(y1);
    let (y2, _) = e.matmul_dram(x2, false, w, false).unwrap();
    // The next gather issued at once (card 1 sends it as soon as it passes the first).
    let (next, _) = e
        .eltwise(tt_kernels::kind::ADD_SCALAR, 0.0, y2, None)
        .unwrap();
    let got = e.download(c1).unwrap();
    let _ = e.download(next).unwrap();
    for id in [early, y2] {
        e.free(id);
    }
    let s = e.mesh().card(0);
    for t in [la, lb, long] {
        s.free(t).unwrap();
    }
    bits(&got) == bits(&host_matmul(&a1, &integers(50, k * n), 1, k, n))
}

#[test]
fn a_freed_destination_waits_two_exchanges() {
    // Each gather forced at its product (a read of it whole), so the next gather follows its
    // consumer closely: the hazard the rule guards. A gather left later comes later still, never
    // earlier, than its destination's allocation, which the rule is counted from.
    with_engine(12, 1024, |e| {
        assert!(consumer_reads_intact(e), "with the rule");
    });
    let control = std::panic::catch_unwind(|| {
        with_engine(12, 1024, |e| {
            burn_tt::tp::probe_reuse_at_once(true);
            assert!(consumer_reads_intact(e), "reused at once");
        })
    });
    assert!(
        control.is_err(),
        "a destination reused at once was read intact: the staging does not race"
    );
}

// ---- attention by head (`docs/guide/multi-card.md`) ----

use burn_tt::BlockArg;
use tt_kernels::attention::{Item, Placement};
use tt_kernels::tensor::{Block, BlockMove, Elem};

/// A Llama-like attention layer's shapes: `heads` query heads of `hd`, `kv` key/value heads
/// (`heads / kv` query heads a group), over a position-major cache of `len` positions.
#[derive(Clone, Copy, Debug)]
struct Attn {
    hidden: usize,
    heads: usize,
    kv: usize,
    hd: usize,
    len: usize,
}

impl Attn {
    fn groups(&self) -> usize {
        self.heads / self.kv
    }
    fn qw(&self) -> usize {
        self.heads * self.hd
    }
    fn kvw(&self) -> usize {
        self.kv * self.hd
    }
    fn width(&self) -> usize {
        self.qw() + 2 * self.kvw()
    }
}

/// The layer's weights: `qkv` and `o`, replicated (one card's) or dealt by heads.
#[derive(Clone, Copy)]
struct Layer {
    qkv: BufferId,
    o: BufferId,
    cache: [BufferId; 2],
}

/// The layer uploaded, replicated (`split` false: every op whole on both cards, one card's
/// chain) or placed by heads: `qkv` by `(q, groups hd)`, `(k, hd)`, `(v, hd)`, `o` by tile
/// columns, the cache by heads (`place_heads`).
fn layer(e: &mut E<'_>, a: Attn, split: bool) -> Layer {
    let wq = fractions(60, a.hidden * a.width());
    let wo = fractions(61, a.qw() * a.hidden);
    let qkv = e.upload(&wq, a.hidden, a.width()).unwrap();
    let o = e.upload(&wo, a.qw(), a.hidden).unwrap();
    let zeros = vec![0.0f32; a.len * a.kvw()];
    let cache = [0, 1].map(|_| e.upload(&zeros, a.len, a.kvw()).unwrap());
    if split {
        let g = a.groups() * a.hd;
        e.place_split(qkv, 1, &[(a.qw(), g), (a.kvw(), a.hd), (a.kvw(), a.hd)])
            .unwrap();
        e.place_split(o, 1, &[(a.hidden, 32)]).unwrap();
        for c in cache {
            e.place_heads(c, a.hd).unwrap();
        }
    }
    Layer { qkv, o, cache }
}

fn whole(id: BufferId, dims: [usize; 2]) -> BlockArg {
    BlockArg {
        id,
        at: [0, 0],
        dims,
    }
}

/// One step's inputs: `x` `[t, hidden]`, the rows written (`[t, 1]` I32), the mask (`[t, len]`
/// Bool: a position later than the row's own), and the rotary tables of `q` and `k` (`[t, width]`
/// each, a head's table row repeated over the heads, as burn-tt lays them).
struct Inputs {
    x: BufferId,
    rows: BufferId,
    mask: BufferId,
    tables: [BufferId; 4],
}

fn inputs_data(a: Attn, t: usize, start: usize, seed: u64) -> Vec<(Vec<u32>, [usize; 2])> {
    let x = fractions(seed, t * a.hidden);
    let rows: Vec<u32> = (0..t).map(|i| (start + i) as u32).collect();
    let mask: Vec<u32> = (0..t)
        .flat_map(|i| (0..a.len).map(move |p| u32::from(p > start + i)))
        .collect();
    // A table row a position: `cos` and `sin` of made-up frequencies, `sin`'s first half negated.
    let table = |w: usize, sin: bool| -> Vec<u32> {
        (0..t)
            .flat_map(|i| {
                (0..w).map(move |j| {
                    let d = j % a.hd;
                    let f = ((start + i) as f32 + 1.0) / (1.0 + (d % (a.hd / 2)) as f32);
                    let v = match sin {
                        false => f.cos(),
                        true if d < a.hd / 2 => -f.sin(),
                        true => f.sin(),
                    };
                    v.to_bits()
                })
            })
            .collect()
    };
    vec![
        (bits(&x), [t, a.hidden]),
        (rows, [t, 1]),
        (mask, [t, a.len]),
        (table(a.qw(), false), [t, a.qw()]),
        (table(a.qw(), true), [t, a.qw()]),
        (table(a.kvw(), false), [t, a.kvw()]),
        (table(a.kvw(), true), [t, a.kvw()]),
    ]
}

fn upload_inputs(e: &mut E<'_>, a: Attn, t: usize, start: usize, seed: u64) -> Inputs {
    let d = inputs_data(a, t, start, seed);
    let elems = [
        Elem::F32,
        Elem::I32,
        Elem::Bool,
        Elem::F32,
        Elem::F32,
        Elem::F32,
        Elem::F32,
    ];
    let ids: Vec<BufferId> = d
        .iter()
        .zip(elems)
        .map(|((v, [r, c]), el)| e.upload_bits(v, *r, *c, el).unwrap())
        .collect();
    Inputs {
        x: ids[0],
        rows: ids[1],
        mask: ids[2],
        tables: [ids[3], ids[4], ids[5], ids[6]],
    }
}

fn free_inputs(e: &mut E<'_>, i: &Inputs) {
    for b in [i.x, i.rows, i.mask].into_iter().chain(i.tables) {
        e.free(b);
    }
}

/// A decode step of the layer as burn-tt's Llama issues it (`Layer::forward` over a
/// position-major `FixedCache`): `qkv`; RoPE of `q` and of `k`; the cache's writes, of `k`'s
/// RoPE and of `v`'s columns of `qkv`, in place (`in_place`: a traced step's state) or into new
/// caches (eager, `v` first copied out of the row as a view is); one-op attention
/// (`attention_rows`, each key/value head's query rows folded, the context where the queries
/// lay); `o`. Returns `o`'s result.
fn decode(e: &mut E<'_>, a: Attn, l: &mut Layer, i: &Inputs, in_place: bool) -> BufferId {
    let (qw, kvw, hd, g) = (a.qw(), a.kvw(), a.hd, a.groups());
    let (y, _) = e.matmul_dram(i.x, false, l.qkv, false).unwrap();
    let block = |at: usize, w: usize| BlockArg {
        id: y,
        at: [0, at],
        dims: [1, w],
    };
    let [cq, sq, ck, sk] = i.tables;
    let (q, _) = e
        .rope_blocks(
            block(0, qw),
            whole(cq, [1, qw]),
            whole(sq, [1, qw]),
            hd,
            false,
        )
        .unwrap();
    let (k, _) = e
        .rope_blocks(
            block(qw, kvw),
            whole(ck, [1, kvw]),
            whole(sk, [1, kvw]),
            hd,
            false,
        )
        .unwrap();
    if in_place {
        e.scatter_rows_into(
            l.cache[0],
            i.rows,
            whole(k, [1, kvw]),
            true,
            Repeats::LastWins,
        )
        .unwrap();
        e.scatter_rows_into(
            l.cache[1],
            i.rows,
            block(qw + kvw, kvw),
            true,
            Repeats::LastWins,
        )
        .unwrap();
    } else {
        let mv = BlockMove {
            from: [0, qw + kvw],
            to: [0, 0],
            extent: [1, kvw],
            transposed: false,
        };
        let (v, _) = e.copy_blocks(y, &[mv], [1, kvw]).unwrap();
        let (nk, _) = e.scatter_rows(l.cache[0], i.rows, k, true).unwrap();
        let (nv, _) = e.scatter_rows(l.cache[1], i.rows, v, true).unwrap();
        for b in [l.cache[0], l.cache[1], v] {
            e.free(b);
        }
        l.cache = [nk, nv];
    }
    let items: Vec<Item> = (0..a.kv)
        .map(|h| Item {
            q: [0, h * g * hd],
            k: [0, h * hd],
            v: [0, h * hd],
            o: [0, h * g * hd],
        })
        .collect();
    let place = Placement {
        q_step: [0, hd],
        o_step: [0, hd],
        out: [1, qw],
    };
    let (ctx, _) = e
        .attention_rows(
            [q, l.cache[0], l.cache[1], i.mask],
            &items,
            place,
            [g, hd, a.len, hd],
            0.125,
            None,
        )
        .unwrap();
    let (out, _) = e.matmul_dram(ctx, false, l.o, false).unwrap();
    for b in [y, q, k, ctx] {
        e.free(b);
    }
    out
}

const SHAPES: [Attn; 3] = [
    // Multi-head: four key/value heads a card.
    Attn {
        hidden: 256,
        heads: 8,
        kv: 8,
        hd: 64,
        len: 64,
    },
    // Grouped-query: two query heads a key/value head.
    Attn {
        hidden: 256,
        heads: 8,
        kv: 4,
        hd: 64,
        len: 64,
    },
    // An odd count of key/value heads: two on card 0, one on card 1.
    Attn {
        hidden: 256,
        heads: 6,
        kv: 3,
        hd: 64,
        len: 64,
    },
];

/// Decode steps of a layer whose cache is placed by heads, eager then traced (replayed with new
/// inputs), each output bit for bit one card's (the same layer replicated: every op whole), with
/// no gather of `qkv`: a step gathers once before `o`'s product (the context) and the cache holds
/// half its columns a card. Returns whether every step matched (the mutation's control asks).
fn decode_by_head_matches(e: &mut E<'_>, a: Attn) -> bool {
    let mut split = layer(e, a, true);
    let mut one = layer(e, a, false);
    let what = format!("{a:?}");
    // The cache's own GDDR: each card its heads' columns, `len` rows.
    for c in split.cache {
        let parts = e.probe_parts(c).expect("the cache placed by heads");
        let first = a.kv.div_ceil(2) * a.hd;
        assert_eq!(
            parts[0],
            [(0, first, [a.len, first])],
            "{what}: card 0's heads"
        );
        assert_eq!(
            parts[1],
            [(first, a.kvw() - first, [a.len, a.kvw() - first])],
            "{what}: card 1's heads"
        );
    }
    let mut same = true;
    let check = |e: &mut E<'_>, got: BufferId, want: BufferId| {
        let (g, w) = (e.download(got).unwrap(), e.download(want).unwrap());
        bits(&g) == bits(&w)
    };
    // Eager steps at positions 0..3.
    for p in 0..3 {
        let i = upload_inputs(e, a, 1, p, 70 + p as u64);
        let before = e.exchanges();
        let got = decode(e, a, &mut split, &i, false);
        assert_eq!(
            e.exchanges() - before,
            1,
            "{what}: an eager step gathers the context alone (no `qkv`, no cache)"
        );
        let want = decode(e, a, &mut one, &i, false);
        same &= check(e, got, want);
        for b in [got, want] {
            e.free(b);
        }
        free_inputs(e, &i);
    }
    // A traced step: the capture's own run at position 3, then replays at 4..7 with new inputs.
    let i = upload_inputs(e, a, 1, 3, 73);
    e.begin_trace().unwrap();
    let before = e.exchanges();
    let got = decode(e, a, &mut split, &i, true);
    assert_eq!(e.exchanges() - before, 1, "{what}: a traced step's gathers");
    let want = decode(e, a, &mut one, &i, true);
    let trace = e.end_trace().unwrap();
    same &= check(e, got, want);
    for p in 4..7 {
        let d = inputs_data(a, 1, p, 70 + p as u64);
        let ids = [
            i.x,
            i.rows,
            i.mask,
            i.tables[0],
            i.tables[1],
            i.tables[2],
            i.tables[3],
        ];
        let inputs: Vec<(BufferId, InputPayload)> = ids
            .iter()
            .zip(d)
            .map(|(&id, (v, _))| (id, InputPayload::Bits(v)))
            .collect();
        let run = e
            .run_generic_trace(
                trace,
                &inputs,
                &[(got, OutputKind::F32), (want, OutputKind::F32)],
            )
            .unwrap();
        let outs: Vec<Vec<u32>> = run
            .outputs
            .into_iter()
            .map(|o| match o {
                OutputPayload::F32(v) => bits(&v),
                _ => panic!("F32 outputs"),
            })
            .collect();
        same &= outs[0] == outs[1];
    }
    e.release_trace(trace);
    same
}

/// Attention by head, decode: the cache placed by heads, RoPE, the cache's writes
/// and one-op attention on each card's heads; multi-head, grouped-query and an odd count of
/// key/value heads; eager and traced; every output bit for bit one card's. **Negative control**
/// (`tp::probe_heads_at_part_start`, every card's heads rebased to its part's first column):
/// the outputs differ.
#[test]
fn decode_attention_by_head_is_one_cards_bit_for_bit() {
    for a in SHAPES {
        with_engine(12, 1024, |e| {
            assert!(decode_by_head_matches(e, a), "{a:?}: not one card's");
        });
    }
    with_engine(12, 1024, |e| {
        burn_tt::tp::probe_heads_at_part_start(true);
        let matched = decode_by_head_matches(e, SHAPES[0]);
        burn_tt::tp::probe_heads_at_part_start(false);
        assert!(!matched, "every head read at its part's start went unseen");
    });
}

/// A prompt chunk of `t` (32) tokens from position `start` as burn-tt's Llama composes its
/// attention over a `FixedCache` (a mask a row: no one-op attention): `qkv`; RoPE; the cache's
/// writes (eager: new caches); `Q K^T` as one batched product over the cache (each key/value
/// head's query rows: `q`'s own columns for one query head a group, else `q` copied a head a
/// block first); `softmax_rows` with the chunk's mask; `P V`; the context's copy back to a row a
/// token (`copy_blocks`); `o`. Returns `o`'s result.
fn chunk(e: &mut E<'_>, a: Attn, l: &mut Layer, i: &Inputs, t: usize) -> BufferId {
    let (qw, kvw, hd, g) = (a.qw(), a.kvw(), a.hd, a.groups());
    let (y, _) = e.matmul_dram(i.x, false, l.qkv, false).unwrap();
    let block = |at: usize, w: usize| BlockArg {
        id: y,
        at: [0, at],
        dims: [t, w],
    };
    let [cq, sq, ck, sk] = i.tables;
    let (q, _) = e
        .rope_blocks(
            block(0, qw),
            whole(cq, [t, qw]),
            whole(sq, [t, qw]),
            hd,
            false,
        )
        .unwrap();
    let (k, _) = e
        .rope_blocks(
            block(qw, kvw),
            whole(ck, [t, kvw]),
            whole(sk, [t, kvw]),
            hd,
            false,
        )
        .unwrap();
    let mv = BlockMove {
        from: [0, qw + kvw],
        to: [0, 0],
        extent: [t, kvw],
        transposed: false,
    };
    let (v, _) = e.copy_blocks(y, &[mv], [t, kvw]).unwrap();
    let (nk, _) = e.scatter_rows(l.cache[0], i.rows, k, true).unwrap();
    let (nv, _) = e.scatter_rows(l.cache[1], i.rows, v, true).unwrap();
    for b in [l.cache[0], l.cache[1], v] {
        e.free(b);
    }
    l.cache = [nk, nv];
    let m = g * t;
    // The queries a key/value head reads: `q`'s columns where one query head a group, else the
    // query heads copied a head a block of `t` rows.
    let (qa, qat): (BufferId, Box<dyn Fn(usize) -> [usize; 2]>) = match g {
        1 => (q, Box::new(move |h| [0, h * hd])),
        _ => {
            let moves: Vec<BlockMove> = (0..a.heads)
                .map(|j| BlockMove {
                    from: [0, j * hd],
                    to: [j * t, 0],
                    extent: [t, hd],
                    transposed: false,
                })
                .collect();
            let (qs, _) = e.copy_blocks(q, &moves, [a.heads * t, hd]).unwrap();
            (qs, Box::new(move |h| [h * m, 0]))
        }
    };
    let blk = |at, transposed| Block { at, transposed };
    let qk: Vec<(Block, Block)> = (0..a.kv)
        .map(|h| (blk(qat(h), false), blk([0, h * hd], true)))
        .collect();
    let (scores, _) = e
        .matmul_dram_batched(qa, l.cache[0], &qk, [m, hd, a.len])
        .unwrap();
    let (p, _) = e.softmax_rows(scores, i.mask, 0.125).unwrap();
    let pv: Vec<(Block, Block)> = (0..a.kv)
        .map(|h| (blk([h * m, 0], false), blk([0, h * hd], false)))
        .collect();
    let (o, _) = e
        .matmul_dram_batched(p, l.cache[1], &pv, [m, a.len, hd])
        .unwrap();
    // Query head `j`'s rows are `o`'s rows `j t..`: back to a row a token.
    let moves: Vec<BlockMove> = (0..a.heads)
        .map(|j| BlockMove {
            from: [j * t, 0],
            to: [0, j * hd],
            extent: [t, hd],
            transposed: false,
        })
        .collect();
    let (ctx, _) = e.copy_blocks(o, &moves, [t, qw]).unwrap();
    let (out, _) = e.matmul_dram(ctx, false, l.o, false).unwrap();
    for b in [y, q, k, scores, p, o, ctx] {
        e.free(b);
    }
    if g > 1 {
        e.free(qa);
    }
    out
}

/// A prompt chunk's composed attention over a cache placed by heads, then decode steps over what
/// it wrote: every output bit for bit one card's; the chunk gathers only its context (one query
/// head a group) or its queries too (grouped: `q` copied a head a block, more than one tile row).
fn chunk_by_head_matches(e: &mut E<'_>, a: Attn) -> bool {
    let t = 32;
    let mut split = layer(e, a, true);
    let mut one = layer(e, a, false);
    let i = upload_inputs(e, a, t, 0, 80);
    let before = e.exchanges();
    let got = chunk(e, a, &mut split, &i, t);
    let gathers = e.exchanges() - before;
    assert_eq!(
        gathers,
        if a.groups() == 1 { 1 } else { 2 },
        "{a:?}: a chunk's gathers"
    );
    let want = chunk(e, a, &mut one, &i, t);
    free_inputs(e, &i);
    let mut same = bits(&e.download(got).unwrap()) == bits(&e.download(want).unwrap());
    for p in t..t + 2 {
        let i = upload_inputs(e, a, 1, p, 90 + p as u64);
        let got = decode(e, a, &mut split, &i, false);
        let want = decode(e, a, &mut one, &i, false);
        same &= bits(&e.download(got).unwrap()) == bits(&e.download(want).unwrap());
        free_inputs(e, &i);
    }
    same
}

/// Attention by head, a prompt chunk: its batched products run every item on both
/// cards (an item whose cache block is the other card's pointed at this card's part, its rows
/// garbage here), the scores and probabilities held as each card's rows (never gathered), the
/// context's copy a column split again; then decode steps; multi-head, grouped-query and an odd
/// count of key/value heads, every output bit for bit one card's. **Negative control**
/// (`tp::probe_heads_at_part_start`): the outputs differ.
#[test]
fn a_prompt_chunks_attention_by_head_is_one_cards_bit_for_bit() {
    for a in SHAPES {
        with_engine(12, 1024, |e| {
            assert!(chunk_by_head_matches(e, a), "{a:?}: not one card's");
        });
    }
    with_engine(12, 1024, |e| {
        burn_tt::tp::probe_heads_at_part_start(true);
        let matched = chunk_by_head_matches(e, SHAPES[0]);
        burn_tt::tp::probe_heads_at_part_start(false);
        assert!(!matched, "every head read at its part's start went unseen");
    });
}

/// A cache placed by heads is read only by its writes, attention and a chunk's batched products:
/// anything else (a download, an element-wise op, a reduction, a row slice) is refused by name,
/// not wrong and not hung; so are a chunk's rows a card (never gathered) read by any other op, a
/// head not a whole number of tiles, and attention with sinks over it. The engine works after.
#[test]
fn a_cache_by_heads_is_read_by_its_ops_alone() {
    with_engine(12, 1024, |e| {
        let a = SHAPES[0];
        let mut l = layer(e, a, true);
        let named = |r: Result<(BufferId, [usize; 2]), burn_tt::TtError>, what: &str, by: &str| {
            let err = r.err().unwrap_or_else(|| panic!("{what}: not refused"));
            assert!(err.to_string().contains(by), "{what}: {err}");
        };
        let cache = l.cache[0];
        let by = "split over the cards";
        assert!(
            e.download(cache).unwrap_err().to_string().contains(by),
            "a download"
        );
        named(
            e.eltwise(tt_kernels::kind::ADD_SCALAR, 1.0, cache, None),
            "an element-wise op",
            by,
        );
        named(e.sum_rows(cache), "a reduction", by);
        named(e.slice_rows(cache, 0, 32), "a row slice", by);
        // A head of 48 columns cannot be dealt by heads.
        let odd = e.upload(&vec![0.0; 64 * 96], 64, 96).unwrap();
        assert!(
            e.place_heads(odd, 48)
                .unwrap_err()
                .to_string()
                .contains("units of 48"),
            "a head of 48 columns"
        );
        // A chunk's scores, each card's rows: an element-wise op on whole rows runs on each card's
        // rows (the composed softmax's, `row_op`), its result still each card's rows; a reduction
        // over rows (mixing the cards' rows) and a download are refused.
        let t = 32;
        let i = upload_inputs(e, a, t, 0, 81);
        let (y, _) = e.matmul_dram(i.x, false, l.qkv, false).unwrap();
        let qk: Vec<(Block, Block)> = (0..a.kv)
            .map(|h| {
                (
                    Block {
                        at: [0, h * a.hd],
                        transposed: false,
                    },
                    Block {
                        at: [0, h * a.hd],
                        transposed: true,
                    },
                )
            })
            .collect();
        let (scores, _) = e
            .matmul_dram_batched(y, l.cache[0], &qk, [t, a.hd, a.len])
            .unwrap();
        let (plus, _) = e
            .eltwise(tt_kernels::kind::ADD_SCALAR, 1.0, scores, None)
            .expect("an element-wise op on a chunk's rows a card");
        named(
            e.reduce(
                plus,
                tt_kernels::sfpu::reduce::ReduceOp::Sum,
                tt_kernels::sfpu::reduce::Axis::Rows,
                None,
                false,
            ),
            "a reduction over a chunk's rows a card",
            "rows of attention by head",
        );
        assert!(e.download(scores).is_err(), "a chunk's rows downloaded");
        assert!(e.download(plus).is_err(), "a row op's rows downloaded");
        e.free(plus);
        // The engine still works: a decode step over the cache.
        let i1 = upload_inputs(e, a, 1, 0, 82);
        let out = decode(e, a, &mut l, &i1, false);
        e.download(out).unwrap();
        for b in [y, scores, out, odd] {
            e.free(b);
        }
        free_inputs(e, &i);
        free_inputs(e, &i1);
    });
}

/// `x cos + rotate(x) sin` on the host, `x` `[rows, cols]` in heads of `hd` (each head's halves
/// swapped): exact for small integers.
fn host_rope(x: &[f32], cos: &[f32], sin: &[f32], cols: usize, hd: usize) -> Vec<f32> {
    (0..x.len())
        .map(|f| {
            let (r, c) = (f / cols, f % cols);
            let (h, j) = (c / hd, c % hd);
            let rot = x[r * cols + h * hd + (j + hd / 2) % hd];
            x[f] * cos[f] + rot * sin[f]
        })
        .collect()
}

/// RoPE on the `q` and `k` blocks of a `qkv` product dealt by heads runs on each card's heads
/// into a split result, no exchange until it is read: bit for bit one card's and the host's
/// (integers, so every product and sum exact), 1 and 32 rows, grouped-query and an odd count of
/// key/value heads. A block whose cards' columns are not whole heads (six heads of 64 read as
/// two of 192) runs whole, gathered first: still bit for bit.
#[test]
fn rope_by_heads_stays_split() {
    with_engine(12, 1024, |e| {
        for a in [SHAPES[1], SHAPES[2]] {
            for m in [1usize, 32] {
                let (k, n) = (a.hidden, a.width());
                let (xs, ws) = (integers(100, m * k), integers(101, k * n));
                let x = e.upload(&xs, m, k).unwrap();
                let rep = e.upload(&ws, k, n).unwrap();
                let split = e.upload(&ws, k, n).unwrap();
                let g = a.groups() * a.hd;
                e.place_split(split, 1, &[(a.qw(), g), (a.kvw(), a.hd), (a.kvw(), a.hd)])
                    .unwrap();
                let y_host = host_matmul(&xs, &ws, m, k, n);
                for (at, w) in [(0, a.qw()), (a.qw(), a.kvw())] {
                    let what = format!("{a:?}, {m} rows, columns {at}..{}", at + w);
                    let (cos, sin) = (integers(102, m * w), integers(103, m * w));
                    let (tc, ts) = (e.upload(&cos, m, w).unwrap(), e.upload(&sin, m, w).unwrap());
                    let run = |e: &mut E<'_>, b: BufferId, head: usize| {
                        let (y, _) = e.matmul_dram(x, false, b, false).unwrap();
                        let x0 = e.exchanges();
                        let blk = BlockArg {
                            id: y,
                            at: [0, at],
                            dims: [m, w],
                        };
                        let (r, _) = e
                            .rope_blocks(blk, whole(tc, [m, w]), whole(ts, [m, w]), head, false)
                            .unwrap();
                        let gathered = e.exchanges() - x0;
                        let out = e.download(r).unwrap();
                        for b in [y, r] {
                            e.free(b);
                        }
                        (out, gathered)
                    };
                    let (got, gathered) = run(e, split, a.hd);
                    assert_eq!(gathered, 0, "{what}: RoPE by heads gathered");
                    let (want, _) = run(e, rep, a.hd);
                    assert_eq!(bits(&got), bits(&want), "{what}: against one card");
                    let ys = tt_tests::tp::cols(&y_host, n, at, w);
                    assert_eq!(
                        bits(&got),
                        bits(&host_rope(&ys, &cos, &sin, w, a.hd)),
                        "{what}: against the host"
                    );
                    // Read in heads of three: card 0's columns (two groups of two heads) end
                    // inside a head.
                    if a.kv % 2 == 1 && at == 0 {
                        let (whole_run, gathered) = run(e, split, 3 * a.hd);
                        assert_eq!(gathered, 1, "{what}: not whole heads, gathered first");
                        let (want, _) = run(e, rep, 3 * a.hd);
                        assert_eq!(bits(&whole_run), bits(&want), "{what}: gathered first");
                    }
                    for b in [tc, ts] {
                        e.free(b);
                    }
                }
                for b in [x, rep, split] {
                    e.free(b);
                }
            }
        }
    });
}

#[test]
fn a_bf16_cache_by_heads_is_one_cards_bit_for_bit() {
    with_engine(12, 1024, |e| {
        let a = SHAPES[1];
        let (qw, kvw, hd, g) = (a.qw(), a.kvw(), a.hd, a.groups());
        let bf16 =
            |v: Vec<f32>| -> Vec<u16> { v.iter().map(|x| (x.to_bits() >> 16) as u16).collect() };
        let caches = |e: &mut E<'_>, split: bool| -> [BufferId; 2] {
            [120u64, 121].map(|s| {
                let c = e
                    .upload_bf16(&bf16(fractions(s, a.len * kvw)), a.len, kvw)
                    .unwrap();
                if split {
                    e.place_heads(c, hd).unwrap();
                }
                c
            })
        };
        let mut sides = [caches(e, true), caches(e, false)];
        let parts = e.probe_parts(sides[0][0]).expect("placed by heads");
        assert_eq!(parts[0][0].2, [a.len, kvw / 2], "card 0's half");
        let items: Vec<Item> = (0..a.kv)
            .map(|h| Item {
                q: [0, h * g * hd],
                k: [0, h * hd],
                v: [0, h * hd],
                o: [0, h * g * hd],
            })
            .collect();
        let place = Placement {
            q_step: [0, hd],
            o_step: [0, hd],
            out: [1, qw],
        };
        let qs = e.upload(&fractions(122, qw), 1, qw).unwrap();
        for p in 0..3usize {
            let i = upload_inputs(e, a, 1, p, 130 + p as u64);
            let kv: [BufferId; 2] = [140u64, 141].map(|s| {
                e.upload_bf16(&bf16(fractions(s + p as u64, kvw)), 1, kvw)
                    .unwrap()
            });
            let mut outs = Vec::new();
            for side in &mut sides {
                if p == 1 {
                    for (c, v) in side.iter().zip(kv) {
                        e.scatter_rows_into(
                            *c,
                            i.rows,
                            whole(v, [1, kvw]),
                            true,
                            Repeats::LastWins,
                        )
                        .unwrap();
                    }
                } else {
                    for (c, v) in side.iter_mut().zip(kv) {
                        let (n, _) = e.scatter_rows(*c, i.rows, v, true).unwrap();
                        e.free(*c);
                        *c = n;
                    }
                }
                let (ctx, _) = e
                    .attention_rows(
                        [qs, side[0], side[1], i.mask],
                        &items,
                        place,
                        [g, hd, a.len, hd],
                        0.125,
                        None,
                    )
                    .unwrap();
                outs.push(bits(&e.download(ctx).unwrap()));
                e.free(ctx);
            }
            assert_eq!(outs[0], outs[1], "BF16 step {p}");
            for b in kv {
                e.free(b);
            }
            free_inputs(e, &i);
        }
    });
}

/// The greedy pick's crafted rows over `cols` columns (`h` card 0's, `burn_tt::tp::deal`'s):
/// `(what, row)`.
fn pick_rows(cols: usize, h: usize, seed: u64) -> Vec<(&'static str, Vec<f32>)> {
    let base = |s: u64| -> Vec<f32> { fractions(s, cols).iter().map(|v| v - 4.0).collect() };
    let with = |s: u64, at: &[(usize, f32)]| {
        let mut r = base(s);
        for &(i, v) in at {
            r[i] = v;
        }
        r
    };
    let (nan, inf) = (f32::NAN, f32::INFINITY);
    let last = cols - 1;
    let mut rows = vec![
        (
            "a tie across the halves",
            with(seed, &[(100, 5.0), (h + 900, 5.0)]),
        ),
        // Card 1's local index of its tie (5) is below card 0's (h - 112).
        (
            "a tie across the halves, card 1's local index lower",
            with(seed + 1, &[(h - 112, 5.0), (h + 5, 5.0)]),
        ),
        (
            "a tie within card 0",
            with(seed + 2, &[(20, 6.0), (10, 6.0)]),
        ),
        (
            "a tie within card 1",
            with(seed + 3, &[(h + 300, 7.0), (h + 200, 7.0)]),
        ),
        (
            "the best in card 1",
            with(seed + 4, &[(h + 17, 9.0), (3, 8.0)]),
        ),
        (
            "NaN in both halves",
            with(seed + 5, &[(h - 1, nan), (h, nan)]),
        ),
        (
            "NaN in card 1 alone",
            with(seed + 6, &[(h + 40, nan), (0, inf)]),
        ),
        (
            "NaN in card 0 alone",
            with(seed + 7, &[(h - 40, nan), (h, inf)]),
        ),
        (
            "-0 before +0 across the halves",
            with(seed + 8, &[(h - 64, -0.0), (h + 1, 0.0)]),
        ),
        (
            "+0 before -0 in card 1",
            with(seed + 9, &[(h + 70, 0.0), (h + 90, -0.0)]),
        ),
        (
            "+inf in both halves",
            with(seed + 10, &[(h + 2, inf), (h - 2, inf)]),
        ),
        ("all -inf", vec![-inf; cols]),
        (
            "the best in the last column",
            with(seed + 11, &[(last, 3.0)]),
        ),
        (
            "the best in card 1's first column",
            with(seed + 12, &[(h, 3.0)]),
        ),
    ];
    let mut all_nan_1 = base(seed + 13);
    all_nan_1[h..].iter_mut().for_each(|v| *v = nan);
    rows.push(("card 1's half all NaN", all_nan_1.clone()));
    all_nan_1[500] = nan;
    rows.push(("card 1's half all NaN, a NaN in card 0", all_nan_1));
    let mut all_nan_0 = base(seed + 14);
    all_nan_0[..h].iter_mut().for_each(|v| *v = nan);
    rows.push(("card 0's half all NaN", all_nan_0));
    for s in 0..4 {
        rows.push(("random fractions", fractions(seed + 20 + s, cols)));
        rows.push(("random integers (ties)", integers(seed + 30 + s, cols)));
    }
    rows
}

/// The id the single card's `argmax_row` chooses over `row` (replicated, whole on each card).
fn one_cards_pick(e: &mut E<'_>, rows: &[f32], n: usize, cols: usize) -> Vec<u32> {
    let rep = e.upload(rows, n, cols).unwrap();
    let (id, _) = e.argmax_row(rep).unwrap();
    let got = e.download_bits(id).unwrap();
    e.free(id);
    e.free(rep);
    got
}

/// Every crafted row picked split ([`burn_tt::tp::TpEngine::probe_split_row`]: the other card's
/// columns NaN), against the single card's argmax and the host's: the mismatches, named.
fn split_pick_mismatches(e: &mut E<'_>, cols: usize, rows_at_once: usize) -> Vec<String> {
    let h = burn_tt::tp::deal(&[cols], 1)[0].0;
    let cases = pick_rows(cols, h, 70);
    let mut bad = Vec::new();
    for group in cases.chunks(rows_at_once) {
        let n = group.len();
        let flat: Vec<f32> = group.iter().flat_map(|(_, r)| r.iter().copied()).collect();
        let split = e.probe_split_row(&flat, n, cols).unwrap();
        let before = e.exchanges();
        let (id, dims) = e.argmax_row(split).unwrap();
        assert_eq!(dims, [n, 1]);
        assert_eq!(e.exchanges(), before + 1, "one small exchange");
        let got = e.download_bits(id).unwrap();
        e.free(id);
        // Still split after the pick (gathered now, when read whole): the pick read it split.
        assert_eq!(bits(&e.download(split).unwrap()), bits(&flat));
        assert_eq!(e.exchanges(), before + 2, "the row gathered only when read");
        e.free(split);
        let one = one_cards_pick(e, &flat, n, cols);
        for (r, (what, row)) in group.iter().enumerate() {
            let host = tt_kernels::sfpu::select::host(row) as u32;
            assert_eq!(
                one[r], host,
                "{cols} columns, {what}: the single card is the host's"
            );
            if got[r] != one[r] {
                bad.push(format!(
                    "{cols} columns, {n} rows, {what}: split {} against one card's {}",
                    got[r], one[r]
                ));
            }
        }
    }
    bad
}

#[test]
fn the_greedy_pick_on_a_split_row_is_one_cards_bit_for_bit() {
    with_engine(12, 64, |e| {
        let mut bad = Vec::new();
        // Ragged (card 1's last tile part filled), whole tiles, a tile row of rows at once.
        for (cols, at_once) in [(4209, 1), (4096, 1), (4209, 13)] {
            bad.extend(split_pick_mismatches(e, cols, at_once));
        }
        // A half wider than one choice's partials (65,536 columns): its partials fold in levels.
        let cols = 2 * 65_536 + 32 * 5 + 7;
        let h = burn_tt::tp::deal(&[cols], 1)[0].0;
        for (what, row) in pick_rows(cols, h, 90).into_iter().step_by(3) {
            let split = e.probe_split_row(&row, 1, cols).unwrap();
            let before = e.exchanges();
            let (id, _) = e.argmax_row(split).unwrap();
            let got = e.download_bits(id).unwrap()[0];
            e.free(id);
            e.free(split);
            assert_eq!(
                e.exchanges(),
                before + 1,
                "{what}: the pick's exchange alone"
            );
            let host = tt_kernels::sfpu::select::host(&row) as u32;
            if got != host {
                bad.push(format!(
                    "{cols} columns, {what}: split {got} against {host}"
                ));
            }
        }
        assert!(bad.is_empty(), "{bad:#?}");
    });
}

#[test]
fn a_split_pick_counting_from_each_cards_first_column_fails() {
    with_engine(12, 64, |e| {
        burn_tt::tp::probe_split_pick_local(true);
        let bad = split_pick_mismatches(e, 4209, 1);
        burn_tt::tp::probe_split_pick_local(false);
        for must in [
            "a tie across the halves, card 1's local index lower",
            "the best in card 1",
            "NaN in card 1 alone",
        ] {
            assert!(
                bad.iter().any(|b| b.contains(&format!(", {must}: split "))),
                "the negative control missed `{must}`: {bad:#?}"
            );
        }
    });
}

#[test]
fn the_greedy_pick_on_a_tied_heads_logits_is_one_cards_in_a_trace() {
    with_engine(12, 64, |e| {
        // A ragged vocabulary: card 1's last tile part filled.
        let (v, h) = (burn_tt::tp::TRANSPOSED_SPLIT_MIN + 96 + 17, 64);
        let table = e.upload(&fractions(80, v * h), v, h).unwrap();
        let one_card = |e: &mut E<'_>, x| one_cards_head(e, x, table);
        // Eager, the logits freed after the pick: one small exchange and no logits gather.
        let x = e.upload(&fractions(81, h), 1, h).unwrap();
        let before = e.exchanges();
        let (c, _) = e.matmul_dram(x, false, table, true).unwrap();
        let (id, dims) = e.argmax_row(c).unwrap();
        assert_eq!(dims, [1, 1]);
        assert_eq!(e.exchanges(), before + 1, "the pick's exchange alone");
        let split = e.download(c).unwrap();
        assert_eq!(
            e.exchanges(),
            before + 2,
            "the logits still split after the pick"
        );
        e.free(c);
        let got = e.download_bits(id).unwrap()[0];
        e.free(id);
        let (want, logits) = one_card(e, x);
        assert_eq!(got, want, "eager: one card's id");
        assert_eq!(bits(&split), bits(&logits), "eager: one card's logits");
        assert_eq!(want as usize, tt_kernels::sfpu::select::host(&logits));

        // In a trace: the logits an output, left split; the capture's one exchange the pick's.
        let before = e.exchanges();
        e.begin_trace().unwrap();
        let (c, _) = e.matmul_dram(x, false, table, true).unwrap();
        let (id, _) = e.argmax_row(c).unwrap();
        let trace = e.end_trace().unwrap();
        assert_eq!(e.exchanges(), before + 1, "the capture gathers no logits");
        for round in 0..4u64 {
            let a = fractions(90 + round, h);
            // Rounds 0 and 2 read the logits (gathered after the replay), 1 and 3 the id alone.
            let read_logits = round % 2 == 0;
            let mut outputs = vec![(id, OutputKind::Bits)];
            if read_logits {
                outputs.push((c, OutputKind::F32));
            }
            let before = e.exchanges();
            let run = e
                .run_generic_trace(trace, &[(x, InputPayload::F32(a.clone()))], &outputs)
                .unwrap();
            assert_eq!(
                e.exchanges(),
                before + u64::from(read_logits),
                "round {round}: the logits gathered only when read"
            );
            let got = match &run.outputs[0] {
                OutputPayload::Bits(b) => b[0],
                _ => panic!("the id's bits"),
            };
            let xr = e.upload(&a, 1, h).unwrap();
            let (want, logits) = one_card(e, xr);
            e.free(xr);
            assert_eq!(got, want, "round {round}: one card's id");
            if read_logits {
                let OutputPayload::F32(l) = &run.outputs[1] else {
                    panic!("F32 logits")
                };
                assert_eq!(
                    bits(l),
                    bits(&logits),
                    "round {round}: this replay's logits"
                );
            } else {
                // Read after the replay, eagerly: this replay's, not the last gathered; split
                // until then (the pick in the trace read them split).
                let before = e.exchanges();
                assert_eq!(
                    bits(&e.download(c).unwrap()),
                    bits(&logits),
                    "round {round}: the logits read eagerly after the replay"
                );
                assert_eq!(e.exchanges(), before + 1, "round {round}: split until read");
            }
        }
        e.release_trace(trace);

        // Logits gathered first (read whole): the pick then runs whole on the gathered row.
        let before = e.exchanges();
        let (c, _) = e.matmul_dram(x, false, table, true).unwrap();
        e.download(c).unwrap();
        let (id, _) = e.argmax_row(c).unwrap();
        assert_eq!(e.exchanges(), before + 1, "the logits' gather alone");
        // `x` holds the last replay's input.
        assert_eq!(e.download_bits(id).unwrap()[0], one_card(e, x).0);
    });
}

/// The single card's pick over a tied head's logits `x @ table^T` (the product whole on each
/// card), and the logits.
fn one_cards_head(e: &mut E<'_>, x: BufferId, table: BufferId) -> (u32, Vec<f32>) {
    burn_tt::tp::probe_whole_products(true);
    let (w, _) = e.matmul_dram(x, false, table, true).unwrap();
    burn_tt::tp::probe_whole_products(false);
    let (id, _) = e.argmax_row(w).unwrap();
    let got = e.download_bits(id).unwrap()[0];
    let logits = e.download(w).unwrap();
    e.free(id);
    e.free(w);
    (got, logits)
}

// ---------------------------------------------------------------------------------------------
// The model's own route. The gates above drive the `Engine` methods in the order Burn's Llama
// issues them; this one runs Burn's Llama itself (a small random one: two layers, GQA, a tied
// head wide enough to be dealt), through `burn_tt`'s op routing, as `silicon_tp_decode` does on
// silicon. Silicon run `1795995621` found what the hand-built order missed: the composed softmax
// (`SCALE_MASK_FILL`, a row maximum, `SUB_EXP`, a row sum, `DIV`, where `softmax_rows` does not
// take the shapes) applied to a prompt chunk's rows of attention by head.

use burn_tt::TtDevice;
use tt_models::generate::{Shapes, TracedGenerator};
use tt_models::llama::{Llama, LlamaConfig};

/// Two layers of 8 query and 4 key/value heads of 64 (GQA; two key/value heads a card, so a head
/// read from the wrong place shows), a vocabulary of 4,160 (a tied head dealt by row views,
/// `TRANSPOSED_SPLIT_MIN`, with a ragged half).
const TINY: LlamaConfig = LlamaConfig {
    hidden: 256,
    heads: 8,
    kv_heads: 4,
    head_dim: 64,
    ff: 512,
    vocab: 4160,
    layers: 2,
    rope_theta: 10_000.0,
    eps: 1e-5,
    tied_head: true,
};
/// A prompt of two chunks of 32 (the second padded), then greedy steps.
const PROMPT: usize = 40;
const STEPS: usize = 3;

/// The tensor-parallel engine over ttsim's two chips, attached as Burn device 0.
fn attach_tp() -> burn_tt::AttachGuard {
    burn_tt::attach(TtDevice::new(0), |serve| {
        let mut sim = Simulator::open_path(tt_ttsim::x2_lib_path())
            .map_err(|e| burn_tt::TtError::Device(e.to_string()))?;
        let sessions: Vec<Session<LibTtsim<'_>>> = sim
            .transports()
            .into_iter()
            .map(|t| {
                let mut s = Session::open(
                    Device::open(t).unwrap(),
                    tt_firmware_images::ROLES,
                    TileChoice::Count(12),
                    |_, _| Ok(None),
                )
                .unwrap();
                s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
                    .unwrap();
                s
            })
            .collect();
        let t = |x| Ethernet::FULL.tile(x).unwrap();
        let links = LINKS.map(|(a, b)| Link { a: t(a), b: t(b) });
        let mesh = Mesh::new(
            sessions.try_into().ok().unwrap(),
            links,
            tt_firmware_images::ETH_E1,
        )
        .map_err(|e| burn_tt::TtError::Device(e.to_string()))?;
        let mut engine =
            TpEngine::new(mesh, SrcRoute::Tf32FromFp32, Fidelity::HiFi4, 1 << 40, 1024)?;
        serve.serve(&mut engine);
        Ok(())
    })
    .unwrap()
}

/// The prompt's prefill and `STEPS` greedy steps of `model`, traced (`TracedGenerator`, as
/// `silicon_tp_decode`): each prediction's logits, as bits.
fn generate(model: &Llama<burn_tt::Tt>, d: &TtDevice) -> Result<Vec<Vec<u32>>, String> {
    let g = TracedGenerator::<_, burn_tt::Tt>::new(model, &Shapes::new(64, &[32]), d)
        .map_err(|e| e.to_string())?;
    let prompt: Vec<i32> = (0..PROMPT as i32)
        .map(|i| (i * 97 + 5) % TINY.vocab as i32)
        .collect();
    let mut rows = vec![g.prefill(&prompt).map_err(|e| e.to_string())?];
    for i in 0..STEPS {
        let row = rows.last().unwrap();
        let t = (0..row.len()).fold(0, |b, j| if row[j] > row[b] { j } else { b }) as i32;
        rows.push(g.decode(t, PROMPT + i).map_err(|e| e.to_string())?);
    }
    Ok(rows.iter().map(|r| bits(r)).collect())
}

/// The controls of Burn's Llama on two cards by head (the KV cache placed by heads, a chunk's
/// composed attention on each card's rows, the context and the logits held split; its logits are
/// gated bit for bit against the one-card oracle in
/// `the_models_megatron_route_is_the_one_card_oracles_bit_for_bit`). **Negative controls:** the
/// heads rebased to each part's first column changes the logits; the row-local forms off
/// (`probe_no_row_ops`), the prompt's chunk is refused by name at the composed softmax's first
/// element-wise op, as silicon run `1795995621` was.
#[test]
fn the_models_route_by_head_controls_bite() {
    if let Err(e) = fork_scope(|| {
        let d = TtDevice::new(0);
        let _guard = attach_tp();
        // F32 throughout (ttsim packs no BF16): fused and dealt as `for_inference` deals them.
        let model = Llama::<burn_tt::Tt>::new(&TINY, &d)
            .fused()
            .place_split()
            .expect("dealt");
        let base = generate(&model, &d).expect("by head");
        burn_tt::tp::probe_heads_at_part_start(true);
        let wrong = generate(&model, &d).expect("mutated");
        burn_tt::tp::probe_heads_at_part_start(false);
        assert!(
            wrong != base,
            "heads rebased to column 0, and the logits matched: the gate is blind"
        );
        burn_tt::tp::probe_no_row_ops(true);
        // The generator panics on a refused read (`generate::try_read`'s caller): caught here.
        let refused =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| generate(&model, &d)));
        burn_tt::tp::probe_no_row_ops(false);
        let e = match refused {
            Ok(Ok(_)) => panic!("a chunk's rows read by an element-wise op without its row form"),
            Ok(Err(e)) => e,
            Err(p) => p
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default(),
        };
        assert!(
            e.contains("attention by head") && e.contains("eltwise") && e.contains("0x1f5"),
            "{e}"
        );
    }) {
        panic!("{e}");
    }
}

// The step's meter (`docs/guide/multi-card.md`): the decode step's exchanges
// recorded by what made each gathered result, numbered as each sender sends them, with their
// bytes; and the step's compute alone, every exchange but the pick's taken out in place.

/// An F32 tile's slot (ttsim packs no BF16: the model runs F32 here).
const TILE: u64 = tt_isa::dm::TILE_SLOT;

/// The step trace's last metered replay, and how many replays the meter saw.
fn metered_step(meters: &[burn_tt::tp::TraceMeter]) -> (u32, tt_kernels::mesh::MeteredReplay) {
    let names: Vec<&str> = meters.iter().map(|m| m.trace.as_str()).collect();
    let step: Vec<_> = meters
        .iter()
        .filter(|m| m.trace.starts_with("Step("))
        .collect();
    assert_eq!(step.len(), 1, "one step trace among {names:?}");
    (step[0].replays, step[0].last.clone())
}

/// The meter over the model's own route: the decode step's trace holds the
/// exchanges TINY's dimensions predict in the Megatron layout ([`predicted_megatron`]), in
/// order, each labelled by what made the result, each sender's entries moving exactly its
/// tensors' tile bytes, and each sender's `SENT` advancing over a replay by exactly the records'
/// transfers (the numbering the E1 rings are joined by on silicon; ttsim has no E1 counter, so no
/// rings here).
#[test]
fn the_step_meter_records_each_exchange_by_what_made_it() {
    if let Err(e) = fork_scope(|| {
        let d = TtDevice::new(0);
        let _guard = attach_tp();
        let model = Llama::<burn_tt::Tt>::new(&TINY, &d)
            .fused()
            .place_split()
            .expect("dealt");
        burn_tt::tp::probe_exchange_meter(d, true).unwrap();
        generate(&model, &d).expect("generated");
        let meters = burn_tt::tp::probe_exchange_meter(d, false).unwrap();
        let (replays, m) = metered_step(&meters);
        assert_eq!(replays as usize, STEPS, "one metered replay a step");
        assert!(m.rings.is_none(), "ttsim records no E1 ring");
        assert!(
            m.numbered(),
            "SENT advanced {:?}, the records hold {:?}",
            m.sent,
            [0, 1].map(|s| m.exchanges.iter().map(|e| e.transfers[s]).sum::<u32>())
        );
        let got: Vec<(String, u64)> = m
            .exchanges
            .iter()
            .map(|e| {
                assert_eq!(e.bytes, e.tensor_bytes, "{}'s entries", e.label);
                assert_eq!(e.bytes[0], e.bytes[1], "{} halves", e.label);
                assert!(e.transfers.iter().all(|&t| t > 0), "{}", e.label);
                (e.label.clone(), e.bytes[0])
            })
            .collect();
        assert_eq!(got, predicted_megatron(), "two exchanges a layer");
        // Every exchange of the replay is in a record: nothing joined by a guess.
        assert_eq!(m.spans().len(), got.len());
    }) {
        panic!("{e}");
    }
}

/// The step's compute alone: with `probe_no_exchanges`, the decode step's
/// trace captures every gather (the pick's would stay; this route has none) as the exchange op
/// alone; it replays (no hang), neither sender sends anything, and its logits are no longer the
/// real run's (the exchanges were really taken out). **Positive control:** the probe off again,
/// the same model's logits are the real run's bit for bit.
#[test]
fn the_no_exchange_probe_replays_the_step_without_its_transfers() {
    if let Err(e) = fork_scope(|| {
        let d = TtDevice::new(0);
        let _guard = attach_tp();
        let model = Llama::<burn_tt::Tt>::new(&TINY, &d)
            .fused()
            .place_split()
            .expect("dealt");
        let real = generate(&model, &d).expect("real");
        burn_tt::tp::probe_no_exchanges(true);
        burn_tt::tp::probe_exchange_meter(d, true).unwrap();
        let none = generate(&model, &d);
        let meters = burn_tt::tp::probe_exchange_meter(d, false).unwrap();
        burn_tt::tp::probe_no_exchanges(false);
        let none = none.expect("the step replays with its exchanges taken out");
        let (replays, m) = metered_step(&meters);
        assert_eq!(replays as usize, STEPS);
        let labels: Vec<String> = m.exchanges.iter().map(|e| e.label.clone()).collect();
        let want: Vec<String> = predicted_megatron().into_iter().map(|(l, _)| l).collect();
        assert_eq!(labels, want, "the same exchanges, each its op alone");
        assert!(m
            .exchanges
            .iter()
            .all(|e| e.transfers == [0, 0] && e.bytes == [0, 0]));
        assert_eq!(m.sent, [0, 0], "a sender sent something");
        assert!(
            none != real,
            "every gather taken out, and the logits were the real run's"
        );
        let again = generate(&model, &d).expect("real again");
        assert_eq!(again.len(), real.len());
        for (i, (x, y)) in real.iter().zip(&again).enumerate() {
            assert!(x == y, "logits row {i}: the probe off, not the real run's");
        }
    }) {
        panic!("{e}");
    }
}

/// Card 0's ops in trace `t`: each op's first list's name and the units it ran on.
fn card0_ops(e: &mut E<'_>, t: u64) -> Vec<(&'static str, usize)> {
    e.trace_ops(t)
        .unwrap()
        .iter()
        .map(|op| {
            (
                op.what,
                op.entries.iter().filter(|r| r.start < r.end).count(),
            )
        })
        .collect()
}

/// A card holds a fused weight's shares (`[q_c | k_c | v_c]`) as one weight and runs
/// **one product per projection**, as one card does, each output column written where it lies in
/// the whole-width result (`Session::matmul_dram_into_runs`). In a trace, card 0 runs as many ops
/// for the product over the dealt weight (three segments, two, a ragged last one, segments dealt
/// by heads) as for the same product over the weight replicated -- one product, not one a
/// segment -- and its replays with new inputs are that product's bit for bit (and the host's,
/// integers). **Negative control** (`tp::probe_parts_one_tile_off`, each card's second part
/// written one tile column on): the product is no longer one card's.
#[test]
fn a_fused_weights_card_runs_one_product() {
    with_engine(12, 1024, |e| {
        // The last: whether the control's shifted part stays inside the result (card 1's second
        // part of two halves would end past it, which is refused by name, not wrong).
        let cases = [
            (1usize, 1024usize, tiles(&[256, 128, 128]), true),
            (7, 256, tiles(&[96, 64, 100]), true),
            (32, 256, tiles(&[256, 256]), false),
            // Dealt by heads: a key/value head's two query heads of 64, then `k` and `v`.
            (1, 512, vec![(512, 128), (256, 64), (256, 64)], true),
        ];
        for (m, k, segments, control) in cases {
            let n: usize = segments.iter().map(|s| s.0).sum();
            let what = format!("[{m}, {k}] @ [{k}, {n}] in segments {segments:?}");
            let w = integers(60, k * n);
            let rep = e.upload(&w, k, n).unwrap();
            let split = e.upload(&w, k, n).unwrap();
            e.place_split(split, 1, &segments).unwrap();
            let x = e.upload(&integers(61, m * k), m, k).unwrap();
            let mut ops = Vec::new();
            let mut outs = Vec::new();
            for b in [rep, split] {
                e.begin_trace().unwrap();
                let (y, _) = e.matmul_dram(x, false, b, false).unwrap();
                let t = e.end_trace().unwrap();
                ops.push(card0_ops(e, t));
                let mut got = Vec::new();
                for round in 0..2u64 {
                    let a = integers(62 + round, m * k);
                    let run = e
                        .run_generic_trace(
                            t,
                            &[(x, InputPayload::F32(a.clone()))],
                            &[(y, OutputKind::F32)],
                        )
                        .unwrap();
                    let OutputPayload::F32(v) = run.outputs.into_iter().next().unwrap() else {
                        panic!("an F32 output")
                    };
                    assert_eq!(
                        bits(&v),
                        bits(&host_matmul(&a, &w, m, k, n)),
                        "{what}, round {round}: against the host"
                    );
                    got.push(bits(&v));
                }
                outs.push(got);
                e.release_trace(t);
                e.free(y);
            }
            assert_eq!(outs[1], outs[0], "{what}: one card's replays");
            println!(
                "{what}: card 0's ops, replicated {:?}, dealt {:?}",
                ops[0], ops[1]
            );
            assert_eq!(
                ops[1].len(),
                ops[0].len(),
                "{what}: card 0 ran {:?} for the dealt weight, {:?} for the replicated one",
                ops[1],
                ops[0]
            );
            let one = product(e, x, rep);
            if control {
                // Each card's second part one tile column off.
                burn_tt::tp::probe_parts_one_tile_off(true);
                let off = e.matmul_dram(x, false, split, false).map(|(y, _)| {
                    let v = e.download(y);
                    e.free(y);
                    v
                });
                burn_tt::tp::probe_parts_one_tile_off(false);
                match off {
                    Ok(Ok(v)) => assert_ne!(bits(&v), bits(&one), "{what}: the control unseen"),
                    other => panic!("{what}: the control refused, not wrong: {other:?}"),
                }
            }
            assert_eq!(bits(&product(e, x, split)), bits(&one), "{what}: eager");
            for b in [x, rep, split] {
                e.free(b);
            }
        }
    });
}

// ---------------------------------------------------------------------------------------------
// The Megatron layout (`docs/guide/multi-card.md`): a row-parallel weight
// (`place_split` along `dim` 0) dealt by its `K` rows, each card its half's F32 partial, one
// exchange of the partials, the halves added on both cards, card 0's first, rounded once. Gated
// bit for bit against the one-card oracle (`Session::matmul_dram_halves_as`, what
// `TT_ROW_PARALLEL=halves` runs on one card) on card 0's session alone, and against the host
// (integers).

/// One row-parallel case: `[m, k] @ [k, n]`, `K` dealt in units of `unit`.
#[derive(Clone, Copy, Debug)]
struct RowCase {
    m: usize,
    k: usize,
    n: usize,
    unit: usize,
}

const ROW_CASES: [RowCase; 3] = [
    // A decode row; `o`'s shape scaled down, `K` dealt by heads of 64 (128 + 128).
    RowCase {
        m: 1,
        k: 256,
        n: 96,
        unit: 64,
    },
    // Uneven halves, the second ragged (128 + 72), and a ragged `N`.
    RowCase {
        m: 7,
        k: 200,
        n: 72,
        unit: 32,
    },
    // A chunk's 32 rows, halves of 3 and 2 tiles.
    RowCase {
        m: 32,
        k: 160,
        n: 64,
        unit: 32,
    },
];

impl RowCase {
    /// Where `K` splits: as the engine deals it.
    fn h(&self) -> usize {
        burn_tt::tp::row_split(&[(self.k, self.unit)])
            .unwrap()
            .unwrap()
    }
}

/// The one-card oracle on card 0's session alone: `a` (`[m, k]`) times `w` (`[k, n]`) held as its
/// rows `0..h` and `h..k`, each stored BFP8 if asked, as `TT_ROW_PARALLEL=halves` runs it.
fn row_oracle(e: &mut E<'_>, rc: RowCase, a: &[f32], w: &[f32], bfp8: bool) -> Vec<u32> {
    let RowCase { m, k, n, .. } = rc;
    let h = rc.h();
    let s = e.mesh().card(0);
    let ta = s.upload(a, m, k).unwrap();
    let mut halves = Vec::new();
    for (r0, rows) in [(0, h), (h, k - h)] {
        let t = s.upload(&w[r0 * n..(r0 + rows) * n], rows, n).unwrap();
        halves.push(match bfp8 {
            true => {
                let stored = s.store_bfp(&t, tt_kernels::bfp::BfpFormat::Bfp8).unwrap();
                s.free(t).unwrap();
                stored
            }
            false => t,
        });
    }
    let out = s
        .matmul_dram_halves_as(
            &ta,
            [&halves[0], &halves[1]],
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            1 << 40,
            tt_kernels::tensor::Elem::F32,
        )
        .unwrap();
    let got = s.download_bits(&out).unwrap();
    for t in [ta, out].into_iter().chain(halves) {
        s.free(t).unwrap();
    }
    got
}

/// Fractions whose first `h` columns a row are 2^14 times the rest: a large first partial and a
/// small second, where one `K` chain and two halves round differently (the Matrix Unit's group
/// sums carry ~11 significant bits, so `Dst`'s F32 adds round only across a wide range; on a
/// model's random weights the two orders are mostly the same bits: TINY's logits are).
fn skewed(seed: u64, m: usize, k: usize, h: usize) -> Vec<f32> {
    fractions(seed, m * k)
        .into_iter()
        .enumerate()
        .map(|(i, v)| v * if i % k < h { 256.0 } else { 1.0 / 64.0 })
        .collect()
}

/// One card's default product (one `K` chain) on card 0's session alone.
fn one_chain(e: &mut E<'_>, a: &[f32], m: usize, k: usize, w: &[f32], n: usize) -> Vec<u32> {
    let s = e.mesh().card(0);
    let (ta, tw) = (s.upload(a, m, k).unwrap(), s.upload(w, k, n).unwrap());
    let c = s
        .matmul_dram(
            &ta,
            false,
            &tw,
            false,
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            1 << 40,
        )
        .unwrap();
    let got = s.download_bits(&c).unwrap();
    for t in [ta, tw, c] {
        s.free(t).unwrap();
    }
    got
}

/// `w` placed as a row-parallel weight (and stored BFP8 if asked): its id.
fn row_weight(e: &mut E<'_>, rc: RowCase, w: &[f32], bfp8: bool) -> BufferId {
    let id = e.upload(w, rc.k, rc.n).unwrap();
    e.place_split(id, 0, &[(rc.k, rc.unit)]).unwrap();
    if !bfp8 {
        return id;
    }
    let (stored, _) = e
        .cast_bfp(id, Some(tt_kernels::bfp::BfpFormat::Bfp8))
        .unwrap();
    e.free(id);
    stored
}

/// A row-parallel product on two cards is the one-card oracle bit for bit (fractions) and the
/// host's exact product (integers), F32 and BFP8 `B`, 1, 7 and 32 rows, even and ragged `K`
/// halves, a ragged `N`: with `A` replicated (each card reads its `K` columns of the whole), and
/// with `A` held split by those same halves (a column-split product's result, as attention's
/// context and `silu * up` are): no gather of `A`, **one exchange a product**, the partials'.
#[test]
fn row_parallel_products_are_the_one_card_oracle() {
    with_engine(12, 1024, |e| {
        for rc in ROW_CASES {
            let RowCase { m, k, n, unit } = rc;
            for exact in [false, true] {
                for bfp8 in [false, true] {
                    let what = format!("{rc:?}, exact {exact}, BFP8 {bfp8}");
                    let (a, w) = match exact {
                        false => (skewed(60, m, k, rc.h()), fractions(61, k * n)),
                        true => (integers(62, m * k), integers(63, k * n)),
                    };
                    let x = e.upload(&a, m, k).unwrap();
                    let b = row_weight(e, rc, &w, bfp8);
                    let before = e.exchanges();
                    let got = product(e, x, b);
                    assert_eq!(e.exchanges() - before, 1, "{what}: one exchange");
                    let want = row_oracle(e, rc, &a, &w, bfp8);
                    assert_eq!(bits(&got), want, "{what}: against the one-card oracle");
                    if !exact && !bfp8 {
                        // The one-chain control: the oracle is not one card's default here.
                        let chain = one_chain(e, &a, m, k, &w, n);
                        assert_ne!(want, chain, "{what}: the halves are one chain's bits");
                    }
                    if exact {
                        assert_eq!(
                            bits(&got),
                            bits(&host_matmul(&a, &w, m, k, n)),
                            "{what}: against the host"
                        );
                    }
                    // `A` held split by the same `K` halves: `x0 @ wc`, `wc` dealt by columns in
                    // `K`'s units.
                    let k0 = 64;
                    let (a0, wc) = match exact {
                        false => (fractions(64, m * k0), fractions(65, k0 * k)),
                        true => (integers(66, m * k0), integers(67, k0 * k)),
                    };
                    let x0 = e.upload(&a0, m, k0).unwrap();
                    let c = e.upload(&wc, k0, k).unwrap();
                    e.place_split(c, 1, &[(k, unit)]).unwrap();
                    let (y, _) = e.matmul_dram(x0, false, c, false).unwrap();
                    let before = e.exchanges();
                    let got = product(e, y, b);
                    assert_eq!(
                        e.exchanges() - before,
                        1,
                        "{what}: `A` split alike is not gathered"
                    );
                    // One card's `y`: the plain product, as the split one is bit for bit.
                    let s = e.mesh().card(0);
                    let (t0, tc) = (s.upload(&a0, m, k0).unwrap(), s.upload(&wc, k0, k).unwrap());
                    let ty = s
                        .matmul_dram(
                            &t0,
                            false,
                            &tc,
                            false,
                            SrcRoute::Tf32FromFp32,
                            Fidelity::HiFi4,
                            1 << 40,
                        )
                        .unwrap();
                    let y_one = s.download(&ty).unwrap();
                    for t in [t0, tc, ty] {
                        s.free(t).unwrap();
                    }
                    let want = row_oracle(e, rc, &y_one, &w, bfp8);
                    assert_eq!(bits(&got), want, "{what}: `A` split, against the oracle");
                    for id in [x, b, x0, c, y] {
                        e.free(id);
                    }
                }
            }
        }
    });
}

/// **Negative controls:** card 1's `K` half of `A` read one tile column early
/// (`tp::probe_k_half_one_tile_off`) is neither the oracle nor the host's product; nor are the
/// dense partials read 16 bytes late (`tensor::probe_dense_skew`) or taken from each tile's row 1
/// (`tensor::probe_dense_first_row`, another batch index's row). **A check,
/// not a control:** the halves added card 1's first (`tp::probe_halves_card1_first`) are the
/// same bits (two IEEE terms commute). A weight dealt by a negative control's doubled card-1
/// rows (`probe_perturb_next_split`) changes the product. A weight of one unit stays whole (its
/// product one chain, no exchange).
#[test]
fn row_parallel_controls_bite() {
    with_engine(12, 1024, |e| {
        // Whole-tile halves: the second can move a tile early.
        let rc = ROW_CASES[0];
        let RowCase { m, k, n, .. } = rc;
        let (a, w) = (integers(70, m * k), integers(71, k * n));
        let exact = bits(&host_matmul(&a, &w, m, k, n));
        let x = e.upload(&a, m, k).unwrap();
        let b = row_weight(e, rc, &w, false);
        burn_tt::tp::probe_k_half_one_tile_off(true);
        let off = product(e, x, b);
        burn_tt::tp::probe_k_half_one_tile_off(false);
        assert_ne!(
            bits(&off),
            exact,
            "a K half one tile off, and the product was exact"
        );
        let (af, wf) = (fractions(72, m * k), fractions(73, k * n));
        let xf = e.upload(&af, m, k).unwrap();
        let bf = row_weight(e, rc, &wf, false);
        let want = row_oracle(e, rc, &af, &wf, false);
        burn_tt::tp::probe_halves_card1_first(true);
        let swapped = product(e, xf, bf);
        burn_tt::tp::probe_halves_card1_first(false);
        assert_eq!(bits(&swapped), want, "two halves added card 1's first");
        // The dense partials (one row): read 16 bytes late, or each tile's rows taken
        // from row 1, the product is not exact.
        assert!(
            tt_kernels::tensor::dense_slots(m, n).is_some(),
            "a dense row"
        );
        tt_kernels::tensor::probe_dense_skew(16);
        let skewed = product(e, x, b);
        tt_kernels::tensor::probe_dense_skew(0);
        assert_ne!(
            bits(&skewed),
            exact,
            "the dense run read late, and the product was exact"
        );
        tt_kernels::tensor::probe_dense_first_row(1);
        let row1 = product(e, x, b);
        tt_kernels::tensor::probe_dense_first_row(0);
        assert_ne!(
            bits(&row1),
            exact,
            "rows from row 1, and the product was exact"
        );
        burn_tt::tp::probe_perturb_next_split();
        let doubled = row_weight(e, rc, &w, false);
        assert_ne!(
            bits(&product(e, x, doubled)),
            exact,
            "card 1's rows doubled, and the product was exact"
        );
        // One unit of `K`: nothing to share, one chain on both cards.
        let one = RowCase {
            m: 1,
            k: 64,
            n: 64,
            unit: 64,
        };
        let (a1, w1) = (fractions(74, 64), fractions(75, 64 * 64));
        let x1 = e.upload(&a1, 1, 64).unwrap();
        let b1 = e.upload(&w1, 64, 64).unwrap();
        e.place_split(b1, 0, &[(one.k, one.unit)]).unwrap();
        let before = e.exchanges();
        let got = product(e, x1, b1);
        assert_eq!(e.exchanges(), before, "a weight of one unit is not dealt");
        let s = e.mesh().card(0);
        let (t1, tw) = (
            s.upload(&a1, 1, 64).unwrap(),
            s.upload(&w1, 64, 64).unwrap(),
        );
        let plain = s
            .matmul_dram(
                &t1,
                false,
                &tw,
                false,
                SrcRoute::Tf32FromFp32,
                Fidelity::HiFi4,
                1 << 40,
            )
            .unwrap();
        assert_eq!(bits(&got), s.download_bits(&plain).unwrap(), "one chain");
    });
}

/// What a row-parallel weight cannot be is refused by name: read by an element-wise op, a
/// reduction, a download, transposed, as a product's `A`, by 33 rows; split twice; dealt in two
/// segments, or in units not whole tiles. The engine works after.
#[test]
fn a_row_parallel_weight_is_read_by_a_product_alone() {
    with_engine(4, 64, |e| {
        let (k, n) = (128, 64);
        let w = e.upload(&fractions(80, k * n), k, n).unwrap();
        e.place_split(w, 0, &[(k, 32)]).unwrap();
        let named = |r: Result<(BufferId, [usize; 2]), burn_tt::TtError>, what: &str| {
            let err = r.err().unwrap_or_else(|| panic!("{what}: not refused"));
            assert!(err.to_string().contains("by its rows"), "{what}: {err}");
        };
        named(
            e.eltwise(tt_kernels::kind::ADD_SCALAR, 1.0, w, None),
            "an element-wise op",
        );
        named(e.sum_rows(w), "a reduction");
        let err = e.download(w).unwrap_err().to_string();
        assert!(err.contains("by its rows"), "a download: {err}");
        let x = e.upload(&fractions(81, k), 1, k).unwrap();
        named(e.matmul_dram(x, false, w, true), "transposed");
        let xt = e.upload(&fractions(82, n), 1, n).unwrap();
        named(e.matmul_dram(w, true, xt, false), "as `A`");
        let tall = e.upload(&fractions(83, 33 * k), 33, k).unwrap();
        named(e.matmul_dram(tall, false, w, false), "33 rows");
        assert!(e.place_split(w, 0, &[(k, 32)]).is_err(), "a second split");
        let other = e.upload(&fractions(84, k * n), k, n).unwrap();
        let err = e
            .place_split(other, 0, &[(64, 32), (64, 32)])
            .unwrap_err()
            .to_string();
        assert!(err.contains("segments"), "two segments: {err}");
        let err = e.place_split(other, 0, &[(k, 48)]).unwrap_err().to_string();
        assert!(err.contains("units of 48"), "a unit of 48: {err}");
        let (c, dims) = e.matmul_dram(x, false, w, false).unwrap();
        assert_eq!(dims, [1, n]);
        e.download(c).unwrap();
    });
}

/// A chain over a row-parallel weight captured in a trace (a column-split product, its result
/// held split, then the row-parallel product reading it where it lies) replays with new inputs
/// as fresh runs: the host's exact products, every round.
#[test]
fn traced_row_parallel_products_replay_as_fresh_runs() {
    with_engine(12, 1024, |e| {
        let (k0, k, n) = (256, 512, 256);
        let wc = integers(90, k0 * k);
        let wr: Vec<f32> = integers(91, k * n);
        let c = e.upload(&wc, k0, k).unwrap();
        e.place_split(c, 1, &[(k, 64)]).unwrap();
        let r = e.upload(&wr, k, n).unwrap();
        e.place_split(r, 0, &[(k, 64)]).unwrap();
        let x = e.upload(&integers(92, k0), 1, k0).unwrap();
        e.begin_trace().unwrap();
        let (y, _) = e.matmul_dram(x, false, c, false).unwrap();
        // Scaled so the second product stays exact in TF32 (2^-6 is exact), on each card's
        // columns: still split by `K`'s halves, read where it lies.
        let scale = tt_kernels::tensor::Eltwise {
            kind: tt_kernels::kind::MUL_SCALAR,
            scalar: 1.0 / 64.0,
            scalar2: 0.0,
        };
        let (hy, _) = e.eltwise_op_as(scale, y, None, None, false).unwrap();
        let before = e.exchanges();
        let (z, _) = e.matmul_dram(hy, false, r, false).unwrap();
        assert_eq!(e.exchanges() - before, 1, "the partials' exchange alone");
        let trace = e.end_trace().unwrap();
        // Item 15 (a): each card's partial packed dense by the units that wrote it, so in the
        // trace the pack shares the product's op (no barrier between).
        let whats: Vec<&str> = e.trace_ops(trace).unwrap().iter().map(|o| o.what).collect();
        assert!(
            whats
                .iter()
                .any(|w| w.contains("matmul") && w.contains("dense rows")),
            "the pack in the product's op: {whats:?}"
        );
        for round in 0..3u64 {
            let a = integers(93 + round, k0);
            let run = e
                .run_generic_trace(
                    trace,
                    &[(x, InputPayload::F32(a.clone()))],
                    &[(z, OutputKind::F32)],
                )
                .unwrap();
            let want: Vec<f32> = host_matmul(&a, &wc, 1, k0, k)
                .iter()
                .map(|v| v / 64.0)
                .collect();
            let want = host_matmul(&want, &wr, 1, k, n);
            let OutputPayload::F32(got) = &run.outputs[0] else {
                panic!("an F32 output");
            };
            assert_eq!(bits(got), bits(&want), "round {round}");
        }
        e.release_trace(trace);
    });
}

// The model's own route in the Megatron layout: Burn's Llama (TINY, F32) through
// `TracedGenerator`, two cards against one card's oracle. The oracle runs on ttsim's one-chip
// engine (the engine `TT_ROW_PARALLEL=halves` changes on silicon's one card: `DramBuffers`), in a
// fork of its own, its logits written to a file: the two-chip build serves the tensor-parallel
// engine alone, and an oracle inside that engine would share its code. The same seed makes the
// same weights on either engine (a device draw is a function of the seed, the call and the tile).

const SEED: u64 = 7;

/// TINY, seeded, fused and dealt as `for_inference` deals it.
fn tiny(d: &TtDevice) -> Llama<burn_tt::Tt> {
    <burn_tt::Tt as burn::tensor::backend::Backend>::seed(d, SEED);
    Llama::<burn_tt::Tt>::new(&TINY, d)
        .fused()
        .place_split()
        .expect("dealt")
}

/// Where a run's logits go: named by the test process (the parent: a fork's own id differs).
fn logits_file(name: &str, parent: u32) -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("step292_megatron_{name}_{parent}.bin"))
}

fn write_rows(name: &str, parent: u32, rows: &[Vec<u32>]) {
    let mut out = Vec::new();
    for r in rows {
        out.extend_from_slice(&(r.len() as u32).to_le_bytes());
        for v in r {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(logits_file(name, parent), out).unwrap();
}

fn read_rows(name: &str, parent: u32) -> Vec<Vec<u32>> {
    let b = std::fs::read(logits_file(name, parent)).unwrap();
    let word = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
    let (mut rows, mut at) = (Vec::new(), 0);
    while at < b.len() {
        let n = word(at) as usize;
        rows.push((0..n).map(|j| word(at + 4 + 4 * j)).collect());
        at += 4 + 4 * n;
    }
    rows
}

/// A decode step's exchanges in the Megatron layout: two a layer, each card's F32 partial of `o`
/// (`K` = the query heads' width) and of `down` (`K` = `ff`) in its dense form (a decode row's:
/// `tensor::dense_slots` slots), read by the halves' sum; nothing else (the context and
/// `silu * up` read where they lie; TINY's tied table runs whole).
fn predicted_megatron() -> Vec<(String, u64)> {
    let c = &TINY;
    let slots = tt_kernels::tensor::dense_slots(1, c.hidden).unwrap() as u64;
    let partial = |k: usize| {
        (
            format!(
                "tp gather: row-parallel product 1x{k}x{}'s dense partials, read by the halves' sum",
                c.hidden
            ),
            slots * TILE,
        )
    };
    let mut out = Vec::new();
    for _ in 0..c.layers {
        out.push(partial(c.heads * c.head_dim));
        out.push(partial(c.ff));
    }
    out
}

/// Burn's Llama on two cards in the Megatron layout is the one-card oracle's
/// (`TT_ROW_PARALLEL=halves` on ttsim's one-chip engine) bit for bit, every logit row of a
/// 40-token prompt and three greedy steps (its exchanges, two a layer, are the meter gate's).
/// **Negative controls:** card 1's `K` half one tile column off
/// (`tp::probe_k_half_one_tile_off`) and the dense partials read 16 bytes late
/// (`tensor::probe_dense_skew`) each change the logits. (The one-chain control bites in the
/// products' gates, on inputs where the orders differ; on TINY's weights they do not.)
#[test]
fn the_models_megatron_route_is_the_one_card_oracles_bit_for_bit() {
    let config = tt_tests::burn_device::Config {
        tiles: Some(TileChoice::Count(12)),
        budget: 1 << 40,
        ..Default::default()
    };
    let parent = std::process::id();
    tt_tests::burn_device::with_device(config, |d| {
        for (halves, name) in [(true, "halves"), (false, "chain")] {
            burn_tt::tp::set_row_parallel_halves(halves);
            let model = tiny(&d);
            write_rows(name, parent, &generate(&model, &d).expect(name));
        }
    });
    let (oracle, chain) = (read_rows("halves", parent), read_rows("chain", parent));
    for name in ["halves", "chain"] {
        let _ = std::fs::remove_file(logits_file(name, parent));
    }
    assert_eq!(oracle.len(), STEPS + 1);
    // TINY's random weights keep every `Dst` add of `o` and `down` exact, so the halves are one
    // chain's bits here (the products' gates show where they are not): reported, not asserted.
    let same = oracle.iter().zip(&chain).filter(|(x, y)| x == y).count();
    eprintln!(
        "TINY: {same} of {} logit rows of the halves are one chain's",
        chain.len()
    );
    if let Err(e) = fork_scope(|| {
        let d = TtDevice::new(0);
        let _guard = attach_tp();
        let model = tiny(&d);
        let fused = burn_tt::tp::probe_fused_adds();
        let got = generate(&model, &d).expect("megatron");
        // Item 16 (b): the residual adds took the held sums (`ADD_ADD`).
        assert!(
            burn_tt::tp::probe_fused_adds() > fused,
            "no residual add took a held sum on the model's route"
        );
        assert_eq!(got.len(), oracle.len());
        for (i, (x, y)) in got.iter().zip(&oracle).enumerate() {
            assert!(
                x == y,
                "logits row {i}: Megatron is not the one-card oracle's"
            );
        }
        burn_tt::tp::probe_k_half_one_tile_off(true);
        let wrong = generate(&model, &d).expect("mutated");
        burn_tt::tp::probe_k_half_one_tile_off(false);
        assert!(
            wrong != oracle,
            "a K half one tile off, and the logits matched"
        );
        tt_kernels::tensor::probe_dense_skew(16);
        let skewed = generate(&model, &d).expect("skewed");
        tt_kernels::tensor::probe_dense_skew(0);
        assert!(
            skewed != oracle,
            "the dense partials read 16 bytes late, and the logits matched"
        );
    }) {
        panic!("{e}");
    }
}

/// A row-parallel product's sum is held, and the residual's add takes the two
/// partials as they lie (`kind_sfpu::ADD_ADD`, `x + (p0 + p1)`; the other card's half put back
/// in its rows first, merged into the add's op): bit for bit the one-card oracle's sum then its
/// add (`x + s` and `s + x`), eager and in a trace replayed with new inputs, where the sum and the
/// add are one SFPU pass; read by anything else (a download, a product) the sum is made first, the
/// oracle's. **Negative control:** the add reading card 0's half twice
/// (`tp::probe_fused_sum_one_block`) is not the oracle's.
#[test]
fn a_held_sum_is_taken_by_the_residuals_add() {
    use burn_tt::OutputPayload;
    with_engine(12, 1024, |e| {
        let rc = ROW_CASES[0];
        let RowCase { m, k, n, .. } = rc;
        let (a, w, x) = (
            skewed(100, m, k, rc.h()),
            fractions(101, k * n),
            fractions(102, m * n),
        );
        let b = row_weight(e, rc, &w, false);
        let xa = e.upload(&a, m, k).unwrap();
        let res = e.upload(&x, m, n).unwrap();
        let add = tt_kernels::tensor::Eltwise {
            kind: tt_kernels::kind::ADD,
            scalar: 0.0,
            scalar2: 0.0,
        };
        // The oracle: the halves' sum on card 0 alone, then the add there.
        let sum = row_oracle(e, rc, &a, &w, false);
        let want = {
            let s = e.mesh().card(0);
            let (ts, tx) = (
                s.upload(
                    &sum.iter().map(|&v| f32::from_bits(v)).collect::<Vec<_>>(),
                    m,
                    n,
                )
                .unwrap(),
                s.upload(&x, m, n).unwrap(),
            );
            let r = s.eltwise(add, &tx, Some(&ts)).unwrap();
            let bits = s.download_bits(&r).unwrap();
            for t in [ts, tx, r] {
                s.free(t).unwrap();
            }
            bits
        };
        for swap in [false, true] {
            let (y, _) = e.matmul_dram(xa, false, b, false).unwrap();
            let (z, _) = match swap {
                false => e.eltwise_op(add, res, Some(y), None).unwrap(),
                true => e.eltwise_op(add, y, Some(res), None).unwrap(),
            };
            assert_eq!(e.download_bits(z).unwrap(), want, "swap {swap}: fused");
            assert_eq!(
                e.download_bits(y).unwrap(),
                sum,
                "swap {swap}: the sum made"
            );
            e.free(z);
            e.free(y);
        }
        // Read by a product first: made, the oracle's.
        let (y, _) = e.matmul_dram(xa, false, b, false).unwrap();
        let one = e.upload(&vec![1.0; n * 32], n, 32).unwrap();
        let (p, _) = e.matmul_dram(y, false, one, false).unwrap();
        e.download(p).unwrap();
        assert_eq!(e.download_bits(y).unwrap(), sum, "made for a product");
        // In a trace: one SFPU pass, the same bits every replay.
        let ops_of = |e: &mut E<'_>| -> (usize, Vec<Vec<u32>>) {
            e.begin_trace().unwrap();
            let (y, _) = e.matmul_dram(xa, false, b, false).unwrap();
            let (z, _) = e.eltwise_op(add, res, Some(y), None).unwrap();
            // Dropped once read, as a model's projection output is: a sum still held when the
            // capture ends is made inside it (its replays must make it).
            e.free(y);
            let trace = e.end_trace().unwrap();
            // SFPU passes over the trace's ops (ops whose barriers were dropped are merged, their
            // passes named in one label).
            let n_ops = e
                .trace_ops(trace)
                .unwrap()
                .iter()
                .map(|o| o.what.matches("sfpu").count())
                .sum::<usize>();
            let mut rounds = Vec::new();
            for round in 0..2u64 {
                let a2 = skewed(110 + round, m, k, rc.h());
                let run = e
                    .run_generic_trace(
                        trace,
                        &[(xa, InputPayload::F32(a2))],
                        &[(z, OutputKind::F32)],
                    )
                    .unwrap();
                let OutputPayload::F32(v) = &run.outputs[0] else {
                    panic!("an F32 output");
                };
                rounds.push(bits(v));
            }
            e.release_trace(trace);
            e.free(z);
            (n_ops, rounds)
        };
        let (fused_ops, fused) = ops_of(e);
        let (again_ops, again) = ops_of(e);
        assert_eq!(fused, again, "a second capture: the same bits every replay");
        assert_eq!(fused_ops, 1, "the sum and its add: one SFPU pass");
        assert_eq!(again_ops, 1);
        // Round 1's oracle: the halves then the add, on card 0.
        let a1 = skewed(111, m, k, rc.h());
        let s1 = row_oracle(e, rc, &a1, &w, false);
        let want1: Vec<u32> = s1
            .iter()
            .zip(&x)
            .map(|(&s, &xv)| (xv + f32::from_bits(s)).to_bits())
            .collect();
        assert_eq!(fused[1], want1, "round 1 against the oracle");
        // The negative control.
        burn_tt::tp::probe_fused_sum_one_block(true);
        let (y, _) = e.matmul_dram(xa, false, b, false).unwrap();
        let (z, _) = e.eltwise_op(add, res, Some(y), None).unwrap();
        let wrong = e.download_bits(z).unwrap();
        burn_tt::tp::probe_fused_sum_one_block(false);
        assert_ne!(
            wrong, want,
            "card 0's half twice, and the add was the oracle's"
        );
    });
}

/// Free bytes of each card, nothing queued.
fn free_bytes(e: &mut E<'_>) -> [(u64, u64); 2] {
    e.mesh().sync().unwrap();
    [0, 1].map(|c| e.mesh().card(c).dram_free_bytes_by_channel().unwrap())
}

/// `op` with card `full`'s GDDR filled but for `room` slots a channel, from none until it fits: each
/// refusal leaves both cards' free bytes as they were. How many times it was refused.
fn refused_on_one_card(
    e: &mut E<'_>,
    full: usize,
    what: &str,
    op: impl Fn(&mut E<'_>) -> Result<Vec<BufferId>, burn_tt::TtError>,
) -> u32 {
    use tt_isa::dm::TILE_SLOT;
    use tt_kernels::tensor::{Elem, TensorError};
    // What the engine and the sessions keep is made by a run that fits.
    for id in op(e).unwrap_or_else(|x| panic!("{what}: {x}")) {
        e.free(id);
    }
    let before = free_bytes(e);
    for room in 0..64 {
        let (channel, all) = before[full];
        let channels = all / channel;
        let mut left = channel / TILE_SLOT - room;
        let mut filler = Vec::new();
        let mut run = left;
        while left > 0 {
            let card = e.mesh().card(full);
            match card.empty(32 * (run * channels) as usize, 32, Elem::F32) {
                Ok(t) => {
                    filler.push(t);
                    left -= run;
                    run = left;
                }
                Err(TensorError::OutOfMemory { largest, .. }) => run = largest / TILE_SLOT,
                Err(x) => panic!("filling card {full}: {x}"),
            }
        }
        let made = op(e);
        for t in filler {
            e.mesh().card(full).free(t).unwrap();
        }
        let fits = made.is_ok();
        for id in made.into_iter().flatten() {
            e.free(id);
        }
        assert_eq!(
            free_bytes(e),
            before,
            "{what}, card {full} with {room} slots a channel: bytes kept"
        );
        if fits {
            return room as u32;
        }
    }
    panic!("{what}: 64 slots a channel did not fit it");
}

#[test]
fn an_op_one_card_refuses_keeps_nothing_on_either() {
    with_engine(12, 64, |e| {
        let (k, n) = (256usize, 1024usize);
        let x = e.upload(&fractions(1, 32 * n), 32, n).unwrap();
        let a = e.upload(&fractions(2, k), 1, k).unwrap();
        let w = e.upload(&fractions(3, k * n), k, n).unwrap();
        for full in [0, 1] {
            let sum = refused_on_one_card(e, full, "a sum", |e| {
                let (y, _) = e.eltwise(tt_kernels::kind::ADD, 0.0, x, Some(x))?;
                Ok(vec![y])
            });
            let product = refused_on_one_card(e, full, "a product", |e| {
                Ok(vec![e.matmul_dram(a, false, w, false)?.0])
            });
            println!("card {full}: a sum refused {sum} times, a product {product}");
            assert!(sum > 0 && product > 0, "nothing was refused");
        }
        // A weight whose split one card refuses is still the weight.
        let want = bits(&e.download(w).unwrap());
        let before = free_bytes(e);
        let slots = |b: (u64, u64)| (b.1 / tt_isa::dm::TILE_SLOT) as usize;
        for dim in [0, 1] {
            let segments = [[(k, 32)], [(n, 32)]][dim];
            let full =
                e.mesh()
                    .card(1)
                    .empty(32 * slots(before[1]), 32, tt_kernels::tensor::Elem::F32);
            let split = e.place_split(w, dim, &segments);
            e.mesh().card(1).free(full.unwrap()).unwrap();
            assert!(split.is_err(), "dimension {dim}: card 1 had no room");
            assert_eq!(free_bytes(e), before, "dimension {dim}: bytes kept or lost");
            assert_eq!(bits(&e.download(w).unwrap()), want, "dimension {dim}");
        }
    });
}
