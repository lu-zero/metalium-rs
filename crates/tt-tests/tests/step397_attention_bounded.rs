//! Attention whose scores are bounded, one kernel a block of keys
//! (`tt_kernels::attention_bounded`), bit for bit its model.
//!
//! The model, built from the engine's own products and the SFPU interpreter: `S = [q | e] [k | b]^T`
//! (HiFi2, the bias `b` one more `K` tile: `e` ones for a bias of one column, the identity for one a
//! position), `P` its exponential by the kernel's own program on the interpreter,
//! `[O | L] = P [v | 1]` over a piece's keys in order, the pieces' sums by the interpreter's
//! addition, `O / L` by its division. That the exponential is within a derived bound of `e^x` is
//! `tt_kernels::attention_bounded`'s own test.
//!
//! Cases: two segments of keys (a cache with a mask row, its first keys masked; the chunk's own,
//! causal), three query heads of one key/value head by two tile rows of positions; whole chains and
//! chains cut in pieces; keys and values in BF16 and in F32. The same with
//! chains of one head, on units that share their reads in fours; in a trace whose plan keeps the
//! queries in L1; and with both tile rows of positions, seeing the same keys, in one chain.
//!
//! On `Tt` (`burn_tt::attention_bounded`), as a model writes it: two key/value heads of three query
//! heads each, queries a projection's columns, keys and values a cache's rows with the heads side by
//! side, whole and narrowed. One op, nothing refused, within the products' fidelity of the exact
//! softmax and of the op's own composition; refused, and named, for rows that are not whole tiles.
//!
//! The units that read the same blocks share them (`copies` counts them).
//!
//! An op of six tile rows of queries on two and six units has the pack role exponentiate, on more the math role
//! (`exp_on`; `check` reads which one did).
//!
//! **Negative controls:** copies taken from a unit that holds other keys, or before the holder has
//! read them, give other bits (and copies taken late do not); every result is nearer the exact softmax in `f64` than the one of a key
//! fewer, and goes over to that one where the op is told the key is masked.

use burn::tensor::{DType, Tensor, TensorData};
use burn_tt::Tt;
use tt_device::tlb::WindowKind;
use tt_kernels::attention_bounded::{
    copies, cut, ops_on, probe_copies, reference, Bias, Block, Chain, CopyFault, ExpOn, Segment,
    MASKED,
};
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::tensor::{DramTensor, Elem};
use tt_tests::burn_device::{with_device, Config};
use tt_ttsim::fork_scope;

const D: usize = 64;
const DV: usize = 96;
/// Keys in the cache and in the chunk, positions of the chunk, query heads.
const CACHE: usize = 576;
const OWN: usize = 64;
const T: usize = 64;
const HEADS: usize = 3;
/// The column of the cache's bias each of the two rows of chains takes, of either face: of either
/// tile, where each unit reads the bias itself, and of one, where it is shared with the keys.
const APART: [usize; 2] = [1, 32 + 21];
const TOGETHER: [usize; 2] = [1, 21];
const BUDGET: u64 = 200_000_000;

fn values(seed: u64, n: usize, amplitude: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let x = ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 * amplitude;
            // Every datum a BF16 one, so both dtypes of a case hold the same numbers.
            f32::from_bits(x.to_bits() & 0xffff_0000)
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Rows of `parts` side by side, each `(values, columns)`.
fn beside(parts: &[(&[f32], usize)], rows: usize) -> Vec<f32> {
    (0..rows)
        .flat_map(|r| {
            parts
                .iter()
                .flat_map(move |(x, c)| x[r * c..(r + 1) * c].iter().copied())
        })
        .collect()
}

struct Operands {
    q: Vec<f32>,
    /// Cache then chunk: keys, values, and each position's bias a key, `[keys, T]`.
    k: Vec<f32>,
    v: Vec<f32>,
    seen: Vec<bool>,
    /// [`APART`] or [`TOGETHER`].
    one: [usize; 2],
}

fn operands() -> Operands {
    let keys = CACHE + OWN;
    let mut seen = vec![true; keys * T];
    for key in 0..keys {
        for t in 0..T {
            seen[key * T + t] = match key {
                // Two ragged runs of the cache are not seen.
                0..=36 | 100..=101 => false,
                CACHE.. => key - CACHE <= t,
                _ => true,
            };
        }
    }
    Operands {
        q: values(1, HEADS * T * D, 1.5),
        k: values(2, keys * D, 1.0),
        v: values(3, keys * DV, 2.0),
        seen,
        one: APART,
    }
}

/// `softmax(q k^T, masked) v` in `f64`.
fn exact(x: &Operands) -> Vec<f64> {
    let keys = CACHE + OWN;
    let mut out = Vec::new();
    for row in 0..HEADS * T {
        let mut o = [0f64; DV];
        let mut l = 0f64;
        for key in (0..keys).filter(|key| x.seen[key * T + row % T]) {
            let s: f64 = (0..D)
                .map(|i| f64::from(x.q[row * D + i]) * f64::from(x.k[key * D + i]))
                .sum();
            let p = s.exp();
            l += p;
            for (o, &v) in o.iter_mut().zip(&x.v[key * DV..]) {
                *o += p * f64::from(v);
            }
        }
        out.extend(o.map(|o| o / l));
    }
    out
}

/// The operands with row 0's heaviest key masked for every row.
fn without_heaviest() -> Operands {
    let mut x = operands();
    let heaviest = (0..CACHE + OWN)
        .filter(|k| x.seen[k * T])
        .max_by(|&a, &b| {
            let s = |k: usize| -> f32 { (0..D).map(|i| x.q[i] * x.k[k * D + i]).sum() };
            s(a).total_cmp(&s(b))
        })
        .unwrap();
    for t in 0..T {
        x.seen[heaviest * T + t] = false;
    }
    x
}

fn worst(got: &[f32], want: &[f64]) -> f64 {
    let pairs = got.iter().zip(want);
    pairs.fold(0.0, |w, (&g, &e)| w.max((f64::from(g) - e).abs()))
}

fn put<T: tt_device::Transport>(
    s: &mut Session<T>,
    x: &[f32],
    cols: usize,
    kv: Elem,
) -> DramTensor {
    match kv {
        Elem::BF16 => {
            let halves: Vec<u16> = x.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
            s.upload_bf16_weight(&halves, x.len() / cols, cols).unwrap()
        }
        _ => s.upload(x, x.len() / cols, cols).unwrap(),
    }
}

/// The op over `x`, whose chains (one a tile row of positions, of every head) the session cuts
/// into `pieces`.
fn run<T: tt_device::Transport>(s: &mut Session<T>, x: &Operands, kv: Elem, lb: usize) -> Vec<f32> {
    with_op(s, x, kv, [HEADS, lb], |s, q, op| {
        let y = op(s, q);
        let got = s.download(&y).unwrap();
        s.free(y).unwrap();
        got
    })
}

/// `with` the queries and the op over them, its chains of `g` items, the rest of `x` uploaded. An item
/// is a head's tile row of positions, the heads of the first before those of the second: a chain of
/// more than the heads reads the masks of its first.
fn with_op<T: tt_device::Transport, R>(
    s: &mut Session<T>,
    x: &Operands,
    kv: Elem,
    [g, lb]: [usize; 2],
    with: impl FnOnce(
        &mut Session<T>,
        &DramTensor,
        &dyn Fn(&mut Session<T>, &DramTensor) -> DramTensor,
    ) -> R,
) -> R {
    let bias = |keys: std::ops::Range<usize>, t: usize| -> Vec<f32> {
        keys.flat_map(|k| (0..t).map(move |t| (k, t)))
            .map(|(k, t)| {
                if x.seen[k * crate::T + t] {
                    0.0
                } else {
                    MASKED
                }
            })
            .collect()
    };
    let q = s.upload(&x.q, HEADS * crate::T, D).unwrap();
    let ck = put(s, &x.k[..CACHE * D], D, kv);
    let cv = put(s, &x.v[..CACHE * DV], DV, kv);
    // One column counts; what lies beside it is not read as numbers.
    let beside_it = [f32::NAN, f32::INFINITY, -7.0, f32::NEG_INFINITY];
    let one: Vec<f32> = bias(0..CACHE, 1)
        .iter()
        .flat_map(|&b| {
            (0..64).map(move |c| match x.one.contains(&c) {
                true => b,
                false => beside_it[c % 4],
            })
        })
        .collect();
    let cb = put(s, &one, 64, kv);
    let ok = put(s, &x.k[CACHE * D..], D, kv);
    let ov = put(s, &x.v[CACHE * DV..], DV, kv);
    let ob = put(s, &bias(CACHE..CACHE + OWN, crate::T), crate::T, kv);
    let segments = [
        Segment {
            k: &ck,
            v: &cv,
            bias: Some((&cb, Bias::One)),
        },
        Segment {
            k: &ok,
            v: &ov,
            bias: Some((&ob, Bias::Each)),
        },
    ];
    let items: Vec<[usize; 2]> = (0..crate::T / 32)
        .flat_map(|r| (0..HEADS).map(move |h| [r, h]))
        .collect();
    let chains: Vec<Chain> = items
        .chunks(g)
        .map(|items| {
            let r = items[0][0];
            let row = |&[r, h]: &[usize; 2]| [h * crate::T + 32 * r, 0];
            let rows: Vec<[usize; 2]> = items.iter().map(row).collect();
            let block = |segment, key: usize, col| Block {
                segment,
                keys: lb.min([CACHE, OWN][segment] - key),
                k: [key, 0],
                v: [key, 0],
                bias: [key, col],
            };
            let cache = (0..CACHE).step_by(lb).map(|c| block(0, c, x.one[r]));
            let own = (0..OWN).step_by(lb).map(|c| block(1, c, 32 * r));
            Chain {
                q: rows.clone(),
                o: rows,
                blocks: cache.chain(own).collect(),
                partial: None,
            }
        })
        .collect();
    let op = |s: &mut Session<T>, q: &DramTensor| {
        s.attention_bounded(
            q,
            &segments,
            &chains,
            [D, lb, DV],
            [HEADS * crate::T, DV],
            1.0,
            Fidelity::HiFi2,
            BUDGET,
        )
        .unwrap()
    };
    let out = with(s, &q, &op);
    for t in [q, ck, cv, cb, ok, ov, ob] {
        s.free(t).unwrap();
    }
    out
}

/// Every unit's credit words.
fn credits<T: tt_device::Transport>(s: &mut Session<T>) -> Vec<u32> {
    s.sync().unwrap();
    let tiles = s.tiles();
    let d = s.device();
    let w = d.alloc_window(WindowKind::TwoMib).unwrap();
    let words = tiles
        .iter()
        .flat_map(|&t| (0..tt_isa::dm::CREDIT_WORDS).map(move |i| (t, i)))
        .map(|(t, i)| d.read32(&w, t, tt_isa::dm::credit_word(i) as u64).unwrap())
        .collect();
    d.free_window(w);
    words
}

/// Six chains of a head each, cut in two, on twelve units: a piece's six units read the same keys, a
/// group of four and one of two.
fn check_groups<T: tt_device::Transport>(s: &mut Session<T>, one: [usize; 2]) {
    const LB: usize = 128;
    let x = Operands { one, ..operands() };
    let want = bits(&model(s, &x, Elem::BF16, [2, LB]));
    let run = |s: &mut Session<T>| {
        with_op(s, &x, Elem::BF16, [1, LB], |s, q, op| {
            let y = op(s, q);
            let got = bits(&s.download(&y).unwrap());
            s.free(y).unwrap();
            got
        })
    };
    let before = copies();
    assert!(run(s) == want, "units in groups of four are off the model");
    // Four copies of each of a piece's three blocks.
    assert_eq!(copies() - before, 2 * 4 * 3);
    assert!(credits(s).iter().all(|&w| w == 0), "a credit left counted");
    for fault in [CopyFault::WrongHolder, CopyFault::BeforeReady] {
        probe_copies(Some(fault));
        let got = run(s);
        probe_copies(None);
        assert!(got != want, "{fault:?} went unseen");
        assert!(
            credits(s).iter().all(|&w| w == 0),
            "{fault:?}: a credit left"
        );
        assert!(run(s) == want, "after {fault:?}");
    }
    // The second pieces' blocks are of 128, 64 and 64 keys: the third's bias lies where the first's
    // last keys did, and a holder that read it before the copies of those were taken was seen on the
    // card alone (`1798096130`). Late copies show it wherever it is.
    probe_copies(Some(CopyFault::Late));
    let got = run(s);
    probe_copies(None);
    assert!(got == want, "a late copy found its holder's next reads");
}

/// The op between two others in a trace whose plan keeps tensors in L1: every replay is the eager
/// result, units sharing as without a plan, and follows the trace's input.
fn check_planned<T: tt_device::Transport>(s: &mut Session<T>, g: usize, one: [usize; 2]) {
    const LB: usize = 128;
    let x = Operands { one, ..operands() };
    let negated: Vec<f32> = x.q.iter().map(|q| -q).collect();
    let neg = tt_kernels::tensor::Eltwise {
        kind: tt_kernels::sfpu::ops::kind_sfpu::NEG,
        scalar: 0.0,
        scalar2: 0.0,
    };
    with_op(s, &x, Elem::BF16, [g, LB], |s, q, op| {
        let chain = |s: &mut Session<T>| {
            let n = s.eltwise(neg, q, None).unwrap();
            let y = op(s, &n);
            s.free(n).unwrap();
            let z = s.eltwise(neg, &y, None).unwrap();
            s.free(y).unwrap();
            z
        };
        let eager = |s: &mut Session<T>, values: &[f32]| {
            s.write(q, values).unwrap();
            let z = chain(s);
            let got = bits(&s.download(&z).unwrap());
            s.free(z).unwrap();
            got
        };
        let want = [&negated, &x.q].map(|q| eager(s, q));
        assert_ne!(want[0], want[1], "the replay's inputs are others");
        s.begin_trace_plan_pass().unwrap();
        let z = chain(s);
        let id = s.end_trace().unwrap();
        s.free(z).unwrap();
        s.release_trace(id).unwrap();
        assert!(s.begin_trace_planned().unwrap(), "nothing was planned");
        let before = copies();
        let z = chain(s);
        let id = s.end_trace().unwrap();
        assert!(copies() > before, "the planned capture shared nothing");
        for (i, values) in [&negated, &x.q, &negated].into_iter().enumerate() {
            s.write(q, values).unwrap();
            s.replay(id).unwrap();
            let got = bits(&s.download(&z).unwrap());
            assert!(got == want[i % 2], "planned replay {i}");
        }
        assert!(credits(s).iter().all(|&w| w == 0), "a credit left counted");
        s.free(z).unwrap();
        s.release_trace(id).unwrap();
    });
}

/// The model of [`run`] with each chain's blocks in `pieces`.
fn model<T: tt_device::Transport>(
    s: &mut Session<T>,
    x: &Operands,
    kv: Elem,
    [pieces, lb]: [usize; 2],
) -> Vec<f32> {
    use tt_isa::format::TileFormat;
    let route = match kv {
        Elem::BF16 => SrcRoute::edges(TileFormat::FP32, TileFormat::BF16).unwrap(),
        _ => SrcRoute::Tf32FromFp32,
    };
    let (rows, keys) = (HEADS * crate::T, CACHE + OWN);
    let mut product = |a: &[f32], ac: usize, b: &[f32], bc: usize, transposed: bool| {
        let ta = s.upload(a, a.len() / ac, ac).unwrap();
        let tb = put(s, b, bc, kv);
        let y = s
            .matmul_dram(&ta, false, &tb, transposed, route, Fidelity::HiFi2, BUDGET)
            .unwrap();
        let got = s.download(&y).unwrap();
        for t in [y, ta, tb] {
            s.free(t).unwrap();
        }
        got
    };
    // The bias as the kernel folds it in: 32 more columns of queries and of keys.
    let bias_key = |r: usize| -> Vec<f32> {
        (0..keys)
            .flat_map(|k| (0..32).map(move |c| (k, c)))
            .map(|(k, c)| match (k < CACHE, c) {
                (true, 1..) => 0.0,
                _ if x.seen[k * crate::T + 32 * r + c] => 0.0,
                _ => MASKED,
            })
            .collect()
    };
    // Where each block starts, and the last ends.
    let starts: Vec<usize> = (0..CACHE)
        .step_by(lb)
        .chain((CACHE..CACHE + OWN).step_by(lb))
        .chain([CACHE + OWN])
        .collect();
    let ones: Vec<f32> = vec![1.0; rows.max(keys) * 32];
    let eye: Vec<f32> = (0..rows * 32)
        .map(|i| f32::from(u8::from(i / 32 % 32 == i % 32)))
        .collect();
    let mut out = vec![0f32; rows * DV];
    for r in 0..crate::T / 32 {
        let k = beside(&[(&x.k, D), (&bias_key(r), 32)], keys);
        // Each segment's keys against the factor its bias takes.
        let [one, each] = [&ones[..rows * 32], &eye[..]].map(|e| {
            let q = beside(&[(&x.q, D), (e, 32)], rows);
            product(&q, D + 32, &k, D + 32, true)
        });
        let scores: Vec<f32> = (0..rows * keys)
            .map(|i| if i % keys < CACHE { one[i] } else { each[i] })
            .collect();
        let p = reference::exp(&scores, 1.0);
        let v = beside(&[(&x.v, DV), (&ones[..keys * 32], 32)], keys);
        let sums: Vec<Vec<f32>> = cut(starts.len() - 1, pieces)
            .into_iter()
            .map(|run| {
                let (from, to) = (starts[run.start], starts[run.end]);
                let p: Vec<f32> = (0..rows)
                    .flat_map(|row| p[row * keys + from..row * keys + to].iter().copied())
                    .collect();
                let v = &v[from * (DV + 32)..to * (DV + 32)];
                product(&p, to - from, v, DV + 32, false)
            })
            .collect();
        // In turn, and past sixteen each sixteen's sums in turn.
        let in_turn = |parts: &[Vec<f32>]| {
            let first = parts[0].clone();
            parts[1..].iter().fold(first, |a, b| reference::add(&a, b))
        };
        let sixteens: Vec<Vec<f32>> = sums.chunks(16).map(in_turn).collect();
        let sum = in_turn(&sixteens);
        for h in 0..HEADS {
            for row in h * crate::T + 32 * r..h * crate::T + 32 * r + 32 {
                let line = &sum[row * (DV + 32)..(row + 1) * (DV + 32)];
                let y = reference::divide(&line[..DV], &[line[DV]; DV]);
                out[row * DV..(row + 1) * DV].copy_from_slice(&y);
            }
        }
    }
    out
}

fn check<T: tt_device::Transport>(s: &mut Session<T>, [pieces, lb]: [usize; 2], by: ExpOn) {
    let ops = [ExpOn::Math, ExpOn::Pack].map(ops_on);
    let (mut x, masked) = (operands(), without_heaviest());
    let [want, other] = [&x, &masked].map(exact);
    for (kv, one) in [
        (Elem::BF16, APART),
        (Elem::BF16, TOGETHER),
        (Elem::F32, TOGETHER),
    ] {
        x.one = one;
        let before = copies();
        let got = run(s, &x, kv, lb);
        assert!(copies() > before, "no unit shared its reads");
        let model = model(s, &x, kv, [pieces, lb]);
        let off = bits(&got)
            .iter()
            .zip(bits(&model))
            .position(|(a, b)| *a != b);
        assert_eq!(
            off.map(|i| (i / DV, i % DV, got[i], model[i])),
            None,
            "{kv:?}, {pieces} pieces: the first datum off its model"
        );
        let e = worst(&got, &want);
        println!("{kv:?}, {pieces} pieces: within {e:e} of the exact softmax");
        assert!(e < worst(&got, &other), "nearer one key fewer: {e}");
    }
    // That key masked for the op as well: its answer goes over to the other softmax.
    let got = run(s, &masked, Elem::BF16, lb);
    let [near, far] = [&other, &want].map(|w| worst(&got, w));
    assert!(near < far, "a masked key still weighs: {near} {far}");
    let ran = [ExpOn::Math, ExpOn::Pack].map(|on| ops_on(on) - ops[on as usize] > 0);
    assert_eq!(ran, [by == ExpOn::Math, by == ExpOn::Pack], "not {by:?}");
}

/// Both tile rows of positions behind the same columns of every mask: as items of one chain, which one
/// unit reads the keys of, and as a chain each.
fn check_rows_together<T: tt_device::Transport>(s: &mut Session<T>, [pieces, lb]: [usize; 2]) {
    let [x, masked] = [operands(), without_heaviest()].map(|mut x| {
        x.one = [1, 1];
        for key in x.seen.chunks_mut(crate::T) {
            let (first, second) = key.split_at_mut(32);
            second.copy_from_slice(first);
        }
        x
    });
    let [want, other] = [&x, &masked].map(exact);
    let model = bits(&model(s, &x, Elem::BF16, [pieces, lb]));
    for (g, shares) in [(2 * HEADS, false), (2 * HEADS, false), (HEADS, true)] {
        let before = copies();
        let got = with_op(s, &x, Elem::BF16, [g, lb], |s, q, op| {
            let y = op(s, q);
            let got = s.download(&y).unwrap();
            s.free(y).unwrap();
            got
        });
        assert!(bits(&got) == model, "chains of {g} items are off the model");
        assert_eq!(copies() > before, shares, "chains of {g} items");
        let e = worst(&got, &want);
        assert!(e < worst(&got, &other), "nearer one key fewer: {e}");
    }
}

#[cfg(not(feature = "silicon"))]
type Card<'a> = Session<tt_ttsim::LibTtsim<'a>>;
#[cfg(feature = "silicon")]
type Card = Session<tt_kmd::Kmd>;

#[cfg(not(feature = "silicon"))]
fn on(units: usize, check: impl FnOnce(&mut Card)) {
    if let Err(e) = fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(
            dev,
            tt_firmware_images::ROLES,
            TileChoice::Count(units),
            |_, _| Ok(None),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        check(&mut s);
    }) {
        panic!("{e}");
    }
}

#[cfg(feature = "silicon")]
fn on(units: usize, check: impl FnOnce(&mut Card)) {
    if let Err(e) = fork_scope(|| {
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::Count(units),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        check(&mut s);
    }) {
        panic!("{e}");
    }
}

#[test]
fn whole_chains_are_their_model_bit_for_bit() {
    on(2, |s| check(s, [1, 128], ExpOn::Pack));
}

#[test]
fn chains_in_pieces_are_their_model_bit_for_bit() {
    on(6, |s| check(s, [3, 128], ExpOn::Pack));
    // The longest block a caller's shape takes, no power of two.
    on(6, |s| check(s, [3, 288], ExpOn::Pack));
}

/// More pieces than are added in turn: side by side and accumulated, in one level and in two.
#[test]
fn chains_in_many_pieces_are_their_model_bit_for_bit() {
    on(12, |s| check(s, [6, 128], ExpOn::Math));
    on(40, |s| check(s, [20, 32], ExpOn::Math));
}

#[test]
fn tile_rows_behind_one_mask_are_one_chain_s_items() {
    // A block a piece, their sums added in one level and in two.
    on(12, |s| check_rows_together(s, [6, 128]));
    on(40, |s| check_rows_together(s, [20, 32]));
}

#[test]
fn units_in_groups_of_four_are_the_model_and_a_bad_copy_is_not() {
    for one in [APART, TOGETHER] {
        on(12, |s| check_groups(s, one));
    }
}

#[test]
fn a_planned_trace_shares_and_replays_the_eager_bits() {
    // Whole chains, the quotient in their lists; pieces and their merge, in groups of four.
    for one in [APART, TOGETHER] {
        on(2, |s| check_planned(s, HEADS, one));
        on(12, |s| check_planned(s, 1, one));
    }
}

/// Blocks cut for the whole arena, in a capture that leaves less of it: cut again to what fits, so the
/// replay's bits are those of the op whose caller cut them so, and not those of the longer ones.
#[test]
fn blocks_too_long_for_a_captures_arena_are_cut_shorter() {
    /// What a chain of three heads needs with blocks of 128 keys, and not with 160.
    const LEFT: u64 = 250_000;
    on(6, |s| {
        let x = operands();
        let [short, long] = [128, 256].map(|lb| bits(&run(s, &x, Elem::BF16, lb)));
        assert_ne!(short, long, "blocks of either length give other bits");
        s.set_l1_region(tt_isa::l1::DATA.len() - LEFT);
        let got = with_op(s, &x, Elem::BF16, [HEADS, 256], |s, q, op| {
            s.begin_trace().unwrap();
            let y = op(s, q);
            let id = s.end_trace().unwrap();
            s.replay(id).unwrap();
            let got = bits(&s.download(&y).unwrap());
            s.free(y).unwrap();
            s.release_trace(id).unwrap();
            got
        });
        assert!(got == short, "a replay of blocks cut shorter");
    });
}

/// `[n, l, kv d]` as each key/value head's rows, `[n, kv, l, d]`.
fn by_head(x: Tensor<Tt, 3>, kv: usize) -> Tensor<Tt, 4> {
    let [n, l, w] = x.dims();
    x.reshape([n, l, kv, w / kv]).swap_dims(1, 2)
}

#[test]
fn a_model_s_attention_is_one_op_within_the_products_fidelity() {
    const KV: usize = 2;
    let config = Config {
        budget: BUDGET,
        tiles: Some(burn_tt::TileChoice::Count(8)),
        ..Config::default()
    };
    with_device(config, |device| {
        burn_tt::with_numerics(burn_tt::Numerics::Performance, || {
            let x = operands();
            let [want, other] = [&x, &without_heaviest()].map(exact);
            // Key/value head 1 is head 0 with its values negated: its rows are head 0's negated.
            // Uploaded in its dtype: the simulator does not pack BF16 from F32.
            let host = |v: Vec<f32>, dims: [usize; 2], dtype: DType| {
                let data = TensorData::new(v, dims).convert_dtype(dtype);
                Tensor::<Tt, 2>::from_data(data, (&device, dtype))
            };
            let twice = |v: &[f32], w: usize, sign: f32| -> Vec<f32> {
                v.chunks(w)
                    .flat_map(|r| r.iter().copied().chain(r.iter().map(move |x| sign * x)))
                    .collect()
            };
            // `[t, heads d]`, both key/value heads' queries.
            let q: Vec<f32> = (0..T)
                .flat_map(|t| (0..KV * HEADS).map(move |h| (h % HEADS) * T + t))
                .flat_map(|row| x.q[row * D..(row + 1) * D].to_vec())
                .collect();
            let q = host(q, [T, KV * HEADS * D], DType::F32).unsqueeze::<3>();
            let q = by_head(q, KV * HEADS);
            for dtype in [DType::BF16, DType::F32] {
                let kv = |v: &[f32], w: usize, sign: f32, rows: std::ops::Range<usize>| {
                    // Rows past the ones read, as a cache longer than its prefix.
                    let mut all = twice(&v[rows.start * w..rows.end * w], w, sign);
                    all.extend(vec![f32::NAN; 32 * KV * w]);
                    let whole = host(all, [rows.len() + 32, KV * w], dtype);
                    let read = whole.narrow(0, 0, rows.len());
                    by_head(read.unsqueeze::<3>(), KV)
                };
                let bias = |rows: std::ops::Range<usize>, t: usize| {
                    let kind = match t {
                        1 => burn_tt::BoundedBias::Shared,
                        _ => burn_tt::BoundedBias::Position,
                    };
                    let v = rows
                        .clone()
                        .flat_map(|k| (0..t).map(move |t| (k, t)))
                        .map(|(k, t)| match x.seen[k * T + t] {
                            true => 0.0,
                            false => burn_tt::BOUNDED_MASKED,
                        })
                        .collect();
                    Some(kind(host(v, [rows.len(), t], dtype)))
                };
                let segments = [(0..CACHE, 1), (CACHE..CACHE + OWN, T)].map(|(rows, t)| {
                    burn_tt::BoundedKeys {
                        k: kv(&x.k, D, 1.0, rows.clone()),
                        v: kv(&x.v, DV, -1.0, rows.clone()),
                        bias: bias(rows, t),
                    }
                });
                let read = |y: Tensor<Tt, 4>| -> Vec<f32> {
                    assert_eq!(y.dims(), [1, KV * HEADS, T, DV]);
                    y.into_data().to_vec().unwrap()
                };
                let check = |what: &str, got: &[f32]| {
                    let (first, second) = got.split_at(HEADS * T * DV);
                    let second: Vec<f32> = second.iter().map(|x| -x).collect();
                    let e = worst(first, &want).max(worst(&second, &want));
                    println!("{dtype:?} {what}: within {e:e} of the exact softmax");
                    let far = worst(first, &other).min(worst(&second, &other));
                    assert!(e < far, "{what}: {e}, {far} from one key fewer");
                };
                let y =
                    burn_tt::attention_bounded(&q, &segments, 1.0).expect("an op of the card's");
                let named = burn_tt::attention_fallbacks_named();
                check("the op", &read(y));
                assert_eq!(named, burn_tt::attention_fallbacks_named());
                assert!(
                    !named.iter().any(|n| n.contains("bounded")),
                    "refused: {named:?}"
                );
                let composed = burn_tt::attention_bounded_folded(q.clone(), &segments, 1.0);
                check("its composition", &read(composed));
            }
            // Rows that are not whole tiles compose, and say so.
            let short = q.clone().narrow(2, 0, 20);
            let k = host(vec![0.0; 32 * D * KV], [32, KV * D], DType::F32).unsqueeze::<3>();
            let segment = burn_tt::BoundedKeys {
                k: by_head(k.clone(), KV),
                v: by_head(k, KV),
                bias: None,
            };
            if let Some(y) = burn_tt::attention_bounded(&short, &[segment], 1.0) {
                assert_eq!(y.dims(), [1, KV * HEADS, 20, D]);
                y.into_data();
            }
            let named = burn_tt::attention_fallbacks_named();
            assert!(named.iter().any(|n| n.contains("bounded")), "{named:?}");
        });
    });
}

/// A step of sequences each at its own place: a head's queries a row each, and a bias column a
/// sequence. Each sequence's rows are the exact softmax over the keys it sees, and not the other's.
#[test]
fn a_step_masks_each_sequence_s_keys_by_its_own_column() {
    // Sequence `s` has written its first keys.
    let held = [1, 100, CACHE];
    step_masks::<32>(1, move |s, _| held[s], burn_tt::BoundedBias::Sequence);
}

/// Four tile rows a sequence are its chain's four items: no two units read the same keys.
#[test]
fn a_sequence_s_tile_rows_read_its_keys_once() {
    let held = [1, 100, CACHE];
    step_masks::<128>(1, move |s, _| held[s], burn_tt::BoundedBias::Sequence);
}

/// A step of several rows a sequence, each seeing one key more than the last: a bias column a row of
/// a tile, whether a sequence's tile rows are chains of their own (two of them) or one's items (four).
#[test]
fn a_step_masks_each_row_of_a_tile_by_its_own_column() {
    let held = [1, 100, CACHE - 32];
    let seen = move |s: usize, r: usize| held[s] + r % 32;
    step_masks::<64>(32, seen, burn_tt::BoundedBias::Tile);
    step_masks::<128>(32, seen, burn_tt::BoundedBias::Tile);
}

/// Three sequences' queries over caches of their own, row `r` of sequence `s` seeing the first
/// `seen(s, r)` keys by column `s columns + r % columns` of the bias: against the exact softmax. The
/// control takes sequence 0's rows for sequence 1's. No two units read the same keys but where a
/// sequence's two tile rows are chains of their own (`attention_bounded::shape_of_rows`).
fn step_masks<const ROWS: usize>(
    columns: usize,
    seen: impl Fn(usize, usize) -> usize + Copy,
    kind: fn(Tensor<Tt, 2>) -> burn_tt::BoundedBias<Tt>,
) {
    const SEQUENCES: usize = 3;
    let config = Config {
        budget: BUDGET,
        tiles: Some(burn_tt::TileChoice::Count(8)),
        ..Config::default()
    };
    with_device(config, |device| {
        burn_tt::with_numerics(burn_tt::Numerics::Performance, || {
            let upload = |v: Vec<f32>, dims: [usize; 4], dtype: DType| {
                let data = TensorData::new(v, dims).convert_dtype(dtype);
                Tensor::<Tt, 4>::from_data(data, (&device, dtype))
            };
            let q = values(11, SEQUENCES * ROWS * D, 1.5);
            let k = values(12, SEQUENCES * CACHE * D, 1.0);
            let v = values(13, SEQUENCES * CACHE * DV, 2.0);
            let want = |masked_as: usize| -> Vec<f64> {
                let row = |s: usize, r: usize| {
                    let (mut o, mut l) = ([0f64; DV], 0f64);
                    for key in 0..seen(if s == 0 { masked_as } else { s }, r) {
                        let at = (s * CACHE + key) * D;
                        let score: f64 = (0..D)
                            .map(|i| f64::from(q[(s * ROWS + r) * D + i]) * f64::from(k[at + i]))
                            .sum();
                        let p = score.exp();
                        l += p;
                        let values = &v[(s * CACHE + key) * DV..][..DV];
                        o.iter_mut()
                            .zip(values)
                            .for_each(|(o, v)| *o += p * f64::from(*v));
                    }
                    o.map(|o| o / l)
                };
                (0..SEQUENCES)
                    .flat_map(|s| (0..ROWS).flat_map(move |r| row(s, r)))
                    .collect()
            };
            let bias: Vec<f32> = (0..CACHE)
                .flat_map(|key| {
                    (0..SEQUENCES * columns).map(move |c| {
                        match key < seen(c / columns, c % columns) {
                            true => 0.0,
                            false => burn_tt::BOUNDED_MASKED,
                        }
                    })
                })
                .collect();
            let bias =
                TensorData::new(bias, [CACHE, SEQUENCES * columns]).convert_dtype(DType::BF16);
            let keys = burn_tt::BoundedKeys {
                k: upload(k.clone(), [SEQUENCES, 1, CACHE, D], DType::BF16),
                v: upload(v.clone(), [SEQUENCES, 1, CACHE, DV], DType::BF16),
                bias: Some(kind(Tensor::from_data(bias, (&device, DType::BF16)))),
            };
            let queries = upload(q.clone(), [SEQUENCES, 1, ROWS, D], DType::F32);
            let before = copies();
            let y = burn_tt::attention_bounded(&queries, &[keys], 1.0).expect("the card's op");
            assert_eq!(y.dims(), [SEQUENCES, 1, ROWS, DV]);
            let got: Vec<f32> = y.into_data().to_vec().unwrap();
            assert_eq!(burn_tt::attention_fallbacks_named(), Vec::<String>::new());
            assert_eq!(
                copies() > before,
                ROWS == 64,
                "{ROWS} rows: whose keys units read"
            );
            let e = worst(&got, &want(0));
            println!("three sequences: within {e:e} of the exact softmax");
            let other = worst(&got, &want(1));
            assert!(e < other, "sequence 0 by sequence 1's column: {e} {other}");
        });
    });
}
