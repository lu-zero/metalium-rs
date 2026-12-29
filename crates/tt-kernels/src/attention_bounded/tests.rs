use super::exp::{exp_code, exp_on, score_floor, ExpOn, EXP_ERROR, EXP_FLOOR};
use super::shape::{fits, leaves_room, shape, shape_of_rows, with_room};
use super::share::{parts, restore, shared_reads, Counts, Part, Reads};
use super::*;
use tt_isa::dm::op;

/// The exponential's relative error over its whole domain, for a few scales: the cubic's
/// ([`EXP_ERROR`]), and the reduction's rounding of `x scale log2 e` (half an ulp of the
/// factor and one rounding of a product below 2^7, in `ln 2` of a base-2 exponent), and four
/// roundings along the Horner chain.
#[test]
fn exp_is_within_its_bound() {
    let bound = EXP_ERROR
        + MAX_SCORE * 2f64.powi(-24)
        + std::f64::consts::LN_2 * 2f64.powi(-18)
        + 4.0 * 2f64.powi(-24);
    for scale in [1.0f32, 0.25, 0.08838835] {
        let n = 1 << 18;
        let top = MAX_SCORE / f64::from(scale);
        let x: Vec<f32> = (0..=n)
            .map(|i| (top * (2.0 * i as f64 / n as f64 - 1.0)) as f32)
            .collect();
        let mut worst = 0f64;
        for (&x, y) in x.iter().zip(reference::exp(&x, scale)) {
            let want = (f64::from(x) * f64::from(scale)).exp();
            worst = worst.max((f64::from(y) / want - 1.0).abs());
        }
        assert!(worst < bound, "scale {scale}: {worst:e} against {bound:e}");
        // Before the integer shift and addition; none where two row groups alternate freely.
        for (on, want) in [(ExpOn::Math, 2), (ExpOn::Pack, 0)] {
            let code = exp_code(scale, on);
            let nops = code.ins.iter().filter(|i| i.def().mnemonic() == "SFPNOP");
            assert_eq!(nops.count(), want, "{on:?}");
        }
        assert!(worst > 0.9e-4, "the cubic's own error is there: {worst:e}");
    }
}

/// The two roles' exponentials are the same bits, over the domain, past its ends and at zeros,
/// subnormals and infinities.
#[test]
fn either_role_s_exponential_is_the_same_bits() {
    let run = |x: &[u32], scale, on| {
        let mut v = crate::sfpu::interp::Vector::new();
        v.put_tile(0, x);
        v.run(&exp_code(scale, on).expand()).unwrap();
        v.tile(0).to_vec()
    };
    for scale in [1.0f32, 0.25, 0.08838835] {
        let top = 2.5 * MAX_SCORE as f32 / scale;
        let special = [
            0.0,
            f32::from_bits(1),
            1e-39,
            MASKED,
            score_floor(scale),
            f32::MAX,
        ];
        let special = special
            .into_iter()
            .chain([f32::INFINITY])
            .flat_map(|x| [x, -x]);
        let spread = (0..=(1 << 16)).map(|i| top * (2.0 * i as f32 / 65536.0 - 1.0));
        let mut x: Vec<u32> = special.chain(spread).map(f32::to_bits).collect();
        x.resize(x.len().next_multiple_of(1024), 0);
        for x in x.chunks(1024) {
            let [a, b] = [ExpOn::Math, ExpOn::Pack].map(|on| run(x, scale, on));
            assert!(a == b, "scale {scale}");
        }
    }
}

/// A chunk of 960 rows of 16 heads has the pack role exponentiate, a drafted round and a step do not.
#[test]
fn an_op_with_an_item_a_unit_exponentiates_as_it_packs() {
    assert_eq!(exp_on(30 * 16, 120), ExpOn::Pack);
    for items in [3 * 5, 4 * 5, 4] {
        assert_eq!(exp_on(items, 120), ExpOn::Math);
    }
}

/// A key not seen weighs nothing beside one that is, whatever their scores.
#[test]
fn a_masked_score_is_the_floor() {
    for scale in [1.0f32, 0.25] {
        let top = (MAX_SCORE / f64::from(scale)) as f32;
        for s in [top, 0.0, -top, 1.7] {
            let y = f64::from(reference::exp(&[s + MASKED], scale)[0]);
            assert!(y > 0.0 && y <= 2f64.powf(EXP_FLOOR + 1.0), "{s}: {y:e}");
        }
    }
}

/// A shorter chain takes as many kernels as the longest, over the same keys in the same order.
#[test]
fn chains_are_evened_over_the_same_keys() {
    let block = |at: usize, keys| Block {
        segment: 0,
        keys,
        k: [at, 0],
        v: [at + 64, 0],
        bias: [at, 3],
    };
    let chain = |blocks: Vec<Block>, partial| Chain {
        q: vec![[0, 0]],
        o: vec![[0, 0]],
        blocks,
        partial,
    };
    let long = chain((0..5).map(|b| block(b * 288, 288)).collect(), Some(0));
    let short = chain((0..2).map(|b| block(b * 288, 288)).collect(), Some(1));
    let cut = even(&[long.clone(), short]).unwrap();
    assert_eq!(cut[0].blocks, long.blocks);
    assert_eq!(cut[1].blocks.len(), 5);
    let mut at = 0;
    for b in &cut[1].blocks {
        assert_eq!((b.k, b.v, b.bias), ([at, 0], [at + 64, 0], [at, 3]));
        assert!(b.keys >= 32 && b.keys % 32 == 0);
        at += b.keys;
    }
    assert_eq!(at, 576);
    let least = chain(vec![block(0, 32)], Some(1));
    assert!(even(&[long, least]).is_none());
}

/// Units reading the same blocks share; the credits a group sends each word are the ones taken
/// back, and nobody waits for more than is sent.
#[test]
fn units_of_the_same_reads_share_them_in_groups() {
    let block = |k: usize| Block {
        segment: 0,
        keys: 256,
        k: [k, 0],
        v: [k, 0],
        bias: [0; 2],
    };
    let runs: [Reads; 2] =
        [0, 1000].map(|k| (0..5).map(|b| (block(k + b), b % 2)).collect::<Vec<_>>());
    let reads: Vec<Reads> = (0..11).map(|u| runs[u % 2].clone()).collect();
    let tiles: Vec<(u8, u8)> = (0..11).map(|u| (u, 2)).collect();
    assert!(parts(&reads, &[], 4).iter().all(|p| *p == Part::Alone));
    let parts = parts(&reads, &tiles, 4);
    assert_eq!(parts[0], Part::Holder(vec![(2, 2), (4, 2), (6, 2)]));
    assert_eq!(parts[8], Part::Holder(vec![(10, 2)]));
    assert_eq!(parts[9], Part::Alone);
    let mut sent = std::collections::HashMap::<(u32, u32), i64>::new();
    let mut most = std::collections::HashMap::<(u32, u32), i64>::new();
    for (u, part) in parts.iter().enumerate() {
        let mut counts = Counts::default();
        let gather = vec![[record::GATHER, 0, 0, 0, 0, 0, 0, 0]];
        let slots = [(0x2_0000, 40_000u64), (0x4_0000, 100)];
        let own = [record::READ_RUN, 0, 0, 0, 0, 0, 0, 0];
        let mut list: Vec<[u32; 8]> = Vec::new();
        for &(_, half) in &reads[u] {
            list.extend(shared_reads(
                part,
                &mut counts,
                half,
                vec![own],
                gather.clone(),
                &slots,
            ));
        }
        // A holder's reads into a half, its own too, follow its wait for the copies taken there:
        // five blocks in two halves wait three times.
        if let Part::Holder(_) = part {
            let waits = |e: &[u32; 8]| e[0] == op::WAIT_CREDIT;
            assert_eq!(list.iter().filter(|e| waits(e)).count(), 3);
            assert!(!list
                .windows(2)
                .any(|w| w[0][0] == record::READ_RUN && waits(&w[1])));
        }
        let read = list.iter().filter(|e| e[0] == record::GATHER).count();
        let copied: u32 = list
            .iter()
            .filter(|e| e[0] == op::READ_L1)
            .map(|e| e[5])
            .sum();
        match part {
            Part::Reader { .. } => assert_eq!((read, copied), (0, 5 * 40_100)),
            _ => assert_eq!((read, copied), (5, 0)),
        }
        list.extend(restore(tiles[u], counts));
        for e in list {
            match e[0] {
                op::CREDIT if (e[4] as i32) > 0 => {
                    *sent.entry((e[1], e[3])).or_default() += i64::from(e[4]);
                }
                op::CREDIT => {
                    *most.entry((e[1], e[3])).or_default() = -i64::from(e[4] as i32);
                }
                _ => {}
            }
        }
    }
    assert_eq!(sent, most);
}

/// The fastest of the shapes timed on the card is the one chosen, of a chunk over a short and a
/// long cache; a step's few chains leave units for more keys a block, not more heads.
#[test]
fn the_shape_is_the_fastest_timed() {
    let of = |rows, keys: &[usize]| shape([128, 128], 16, rows, keys, Elem::BF16, 120);
    // 288 keys a block and 256 timed alike (a half-model chunk 34.37 ms both ways, `1798056157`).
    for keys in [8192, 65536] {
        let (g, lb) = of(30, &[keys]).unwrap();
        assert!(g == 8 && lb >= 256, "{keys}: {g} heads, {lb} keys");
    }
    let (g, lb) = of(1, &[8192, 32]).unwrap();
    assert!(g <= 8 && lb >= 256, "{g} heads, {lb} keys");
    // One query head's four sequences: 30 units each, and a block for each.
    let step = shape([128, 128], 1, 4, &[8192, 32], Elem::BF16, 120);
    assert_eq!(step, Some((1, 288)));
    assert_eq!(shape([100, 128], 16, 1, &[64], Elem::BF16, 120), None);
}

/// A round's tile rows are one chain where that was timed faster ([`shape_of_rows`]), and otherwise,
/// as a single tile row always, exactly [`shape`]'s chains.
#[test]
fn a_round_s_rows_are_one_chain_where_that_is_faster() {
    let of = |stacks, deep, keys: usize| {
        shape_of_rows([128, 128], [1, deep], stacks, &[keys], Elem::BF16, 120).unwrap()
    };
    for (stacks, keys, lb) in [
        (3, 4800, 224),
        (4, 4800, 224),
        (3, 17280, 96),
        (4, 17280, 96),
        (1, 66240, 96),
        (4, 263040, 96),
    ] {
        assert_eq!(of(stacks, 5, keys), (5, 5, lb), "{stacks} over {keys}");
    }
    let shapes = [(1, 5, 4800), (2, 5, 4800), (1, 5, 17280), (2, 5, 17280)];
    let single = [4800, 17280, 66240, 263040].map(|keys| (4, 1, keys));
    for (stacks, deep, keys) in shapes.into_iter().chain(single) {
        let (g, lb) = shape([128, 128], 1, stacks * deep, &[keys], Elem::BF16, 120).unwrap();
        assert_eq!(of(stacks, deep, keys), (1, g, lb), "{stacks} over {keys}");
    }
    // Sixteen heads by thirty rows do not fit L1 together.
    let many = shape_of_rows([128, 128], [16, 30], 1, &[65536], Elem::BF16, 120).unwrap();
    assert_eq!((many.0, many.1), (1, 8));
}

/// Where every block has a unit, the longest block clear of the next product's first chunk of
/// weights, not the longest that fits. The control is the block a size up, which reaches it.
#[test]
fn a_block_with_a_unit_to_itself_leaves_the_next_product_room() {
    let clear = |lb| leaves_room([128, lb, 128], 5, Elem::BF16);
    let room = with_room([128, 384, 128], 5, Elem::BF16);
    assert!(fits([128, 384, 128], 5, Elem::BF16) && !clear(384));
    assert!(clear(room) && !clear(room + 32), "{room}");
    assert_eq!(
        with_room([128, 96, 128], 5, Elem::BF16),
        96,
        "already clear"
    );
}

#[test]
fn blocks_are_cut_whole_and_in_order() {
    assert_eq!(cut(13, 4), [0..4, 4..7, 7..10, 10..13]);
    assert_eq!(cut(3, 3), [0..1, 1..2, 2..3]);
}
