//! What lies between two products of a decoder with sandwich norms, as one op
//! (`tt_kernels::sandwich`, `Session::sum_norm_add`): `y = x + norm(a + b) g`, and
//! `n = norm(y) h`, rounded to BF16.
//!
//! - Bit for bit its programs run by the interpreter (`sandwich::reference`), at a step's rows, a
//!   ragged two tile rows and a chunk's, F32, BF16 and BFP8 parts, with and without `n`.
//! - Those programs give the values within the bound derived in [`bound`] of the same formula in
//!   f64: the oracle that owes the programs nothing.
//! - An infinity in a row leaves that row's results not finite and no other's.
//! - The same whether it runs as one op whose units hand each other the rows' sums or, on too few
//!   units, as its passes, an op each.
//! - Negative controls: the inverses sent 16 bytes past their slots change every row; a datum of the last part of a row moved changes that row and no other; two
//!   parts swapped with a scale differing between them changes the result.
//! - Shapes and dtypes it does not take are refused.

use tt_kernels::sandwich::{linked_ops, reference};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::sfpu::kernel::Out;
use tt_kernels::tensor::{self, DramTensor, Elem, Pad};
use tt_tests::bfp8::round_trip;
use tt_ttsim::fork_scope;

const EPS: [f32; 2] = [1e-5, 1e-6];

fn values(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|i| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            match i % 61 {
                3 => -0.0,
                29 => 40.0 * scale,
                _ => (((s >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0) * scale,
            }
        })
        .collect()
}

/// BF16 values, as a product packs them.
fn short(v: Vec<f32>) -> Vec<f32> {
    let cut = |x: f32| f32::from_bits(x.to_bits() & 0xffff_0000);
    v.into_iter().map(cut).collect()
}

/// A scale a column, as tiles: 32 equal rows.
fn tiled(scale: &[f32]) -> Vec<f32> {
    scale.repeat(32)
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn upload<T: tt_device::Transport>(
    s: &mut Session<T>,
    v: &[f32],
    [rows, cols]: [usize; 2],
    elem: Elem,
) -> DramTensor {
    if elem == Elem::F32 {
        return s.upload(v, rows, cols).unwrap();
    }
    if elem == Elem::BFP8 {
        let format = tt_kernels::bfp::BfpFormat::Bfp8;
        return s.upload_bfp(v, rows, cols, format).unwrap();
    }
    let short: Vec<u16> = v.iter().map(|x| (x.to_bits() >> 16) as u16).collect();
    DramTensor::from_bf16(s.upload_bf16(&short, rows, cols).unwrap(), Pad::Undefined)
}

/// The values of an F32 result, or of a BF16 one each widened.
fn download<T: tt_device::Transport>(s: &mut Session<T>, t: &DramTensor) -> Vec<f32> {
    match t.as_bf16() {
        Some(t) => {
            let v = s.download_bf16(&t).unwrap();
            let wide = |h: u16| f32::from_bits(u32::from(h) << 16);
            v.into_iter().map(wide).collect()
        }
        None => s.download(t).unwrap(),
    }
}

struct Case {
    rows: usize,
    cols: usize,
    parts: [Vec<f32>; 2],
    x: Vec<f32>,
    scales: [Vec<f32>; 2],
}

impl Case {
    fn new(rows: usize, cols: usize) -> Self {
        let n = rows * cols;
        let scale = |seed| {
            let v = values(seed, cols, 0.2);
            v.into_iter().map(|v| 1.0 + v).collect::<Vec<f32>>()
        };
        Self {
            rows,
            cols,
            parts: [short(values(3, n, 1.5)), short(values(5, n, 0.7))],
            x: values(7, n, 3.0),
            scales: [scale(11), scale(13)],
        }
    }

    fn predicted(&self, then: bool) -> (Vec<f32>, Option<Vec<f32>>) {
        let [g, h] = [0, 1].map(|i| tiled(&self.scales[i]));
        reference::sum_norm_add(
            [&self.parts[0], &self.parts[1]],
            self.cols,
            (&g, EPS[0]),
            &self.x,
            then.then_some((&h, EPS[1], true)),
        )
    }

    fn run<T: tt_device::Transport>(
        &self,
        s: &mut Session<T>,
        elem: Elem,
        then: bool,
    ) -> (Vec<f32>, Option<Vec<f32>>) {
        let (rows, cols) = (self.rows, self.cols);
        let [a, b] = [0, 1].map(|i| upload(s, &self.parts[i], [rows, cols], elem));
        let x = s.upload(&self.x, rows, cols).unwrap();
        let [g, h] = [0, 1].map(|i| s.upload(&tiled(&self.scales[i]), 32, cols).unwrap());
        let then = then.then_some((&h, EPS[1], Elem::BF16));
        let (y, n) = s.sum_norm_add([&a, &b], (&g, EPS[0]), &x, then).unwrap();
        let out = (download(s, &y), n.as_ref().map(|n| download(s, n)));
        for t in [a, b, x, g, h, y].into_iter().chain(n) {
            s.free(t).unwrap();
        }
        out
    }
}

/// How far a normed, scaled value of magnitude `v` may be from the formula's in units of
/// `v 2^-24`, over rows of `cols`. `SFPMAD` rounds once, to nearest, within half a unit in the last
/// place: 1 unit here. The sum of squares takes a square and at most `tiles` + 15 folds + `parts`
/// sums (all of one sign, so their errors add relatively), the mean a product and a constant's
/// rounding, epsilon a sum: `cols / 32 + 40` at most, halved by the root. The root and the
/// reciprocal are within 4 units each of their arguments' (their own gates), and three products
/// follow.
fn bound(cols: usize) -> f64 {
    ((cols / 32 + 40) as f64 / 2.0 + 4.0 + 4.0 + 3.0) * f64::powi(2.0, -24)
}

fn exact(case: &Case) {
    let (y, n) = case.predicted(true);
    let n = n.unwrap();
    let cols = case.cols;
    let rms = |v: &[f64], eps: f32| {
        (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64 + f64::from(eps)).sqrt()
    };
    for r in 0..case.rows {
        let at = r * cols..(r + 1) * cols;
        let f = |v: &[f32]| -> Vec<f64> { v[at.clone()].iter().map(|&x| x.into()).collect() };
        let [a, b, x] = [&case.parts[0], &case.parts[1], &case.x].map(|v| f(v));
        let s: Vec<f64> = a.iter().zip(&b).map(|(a, b)| a + b).collect();
        let by = rms(&s, EPS[0]);
        let mut want = Vec::new();
        for c in 0..cols {
            let term = s[c] / by * f64::from(case.scales[0][c]);
            let y = f64::from(y[r * cols + c]);
            // The sum's own rounding, of the term's operands and of the result.
            let room = bound(cols) * term.abs()
                + f64::powi(2.0, -24) * (a[c].abs() + b[c].abs() + term.abs() + x[c].abs());
            let e = (x[c] + term - y).abs();
            assert!(e <= room, "y[{r}, {c}]: {y} off by {e:e} of {room:e}");
            want.push(y);
        }
        // Of the `y` the programs made: the second norm's own error.
        let by = rms(&want, EPS[1]);
        for c in 0..cols {
            let want = want[c] / by * f64::from(case.scales[1][c]);
            let got = f64::from(n[r * cols + c]);
            let room = (bound(cols) + f64::powi(2.0, -8)) * want.abs();
            let e = (want - got).abs();
            assert!(e <= room, "n[{r}, {c}]: {got} off by {e:e} of {room:e}");
        }
    }
}

#[test]
fn the_programs_give_the_formula_within_its_rounding() {
    for (rows, cols) in [(4, 6656), (37, 6656), (32, 64)] {
        exact(&Case::new(rows, cols));
    }
}

/// `cases` with whether each goes as one linked op, or as the passes, an op each.
fn check<T: tt_device::Transport>(s: &mut Session<T>, cases: &[([usize; 2], bool)]) {
    // The simulator refuses the BF16 pack: there the rounded result is packed as FP32.
    if cfg!(not(feature = "silicon")) {
        tensor::probe_bf16_result(Out::Bf16AsFp32);
    }
    for &([rows, cols], one_op) in cases {
        for (elem, then) in [
            (Elem::BF16, true),
            (Elem::F32, true),
            (Elem::BF16, false),
            (Elem::BFP8, true),
            (Elem::BFP8, false),
        ] {
            let mut case = Case::new(rows, cols);
            if elem == Elem::BFP8 {
                // What the tiles hold, which is not what was put in them.
                let held = case.parts.each_ref().map(|p| round_trip(p, rows, cols));
                assert_ne!(held, case.parts);
                case.parts = held;
            }
            let what = format!("[{rows}, {cols}] of {elem:?} parts, then: {then}");
            let before = linked_ops();
            let (y, n) = case.run(s, elem, then);
            assert_eq!(linked_ops() - before, u64::from(one_op), "{what}: one op");
            let (want_y, want_n) = case.predicted(then);
            assert_eq!(bits(&y), bits(&want_y), "{what}: the stream");
            assert_eq!(
                n.map(|n| bits(&n)),
                want_n.map(|n| bits(&n)),
                "{what}: normed"
            );
        }
    }
    let base = Case::new(37, 6656);
    let (y, n) = base.run(s, Elem::BF16, true);
    let n = n.unwrap();
    let rows_of = |a: &[f32], b: &[f32]| -> Vec<usize> {
        let row = |r: usize| r * 6656..(r + 1) * 6656;
        (0..37)
            .filter(|&r| bits(&a[row(r)]) != bits(&b[row(r)]))
            .collect()
    };
    // A datum of row 33's last part.
    let mut moved = Case::new(37, 6656);
    moved.parts[1][34 * 6656 - 1] = 900.0;
    let (my, mn) = moved.run(s, Elem::BF16, true);
    let mn = mn.unwrap();
    assert_eq!(rows_of(&y, &my), [33], "the stream, a datum moved");
    assert_eq!(rows_of(&n, &mn), [33], "normed, a datum moved");
    // The whole of another row's differs through its norm, not at the datum alone.
    assert_ne!(y[33 * 6656].to_bits(), my[33 * 6656].to_bits());
    let mut infinite = Case::new(37, 6656);
    infinite.parts[0][2 * 6656 + 5] = f32::INFINITY;
    let (iy, inn) = infinite.run(s, Elem::BF16, true);
    let inn = inn.unwrap();
    assert_eq!(rows_of(&y, &iy), [2]);
    assert!(!iy[2 * 6656 + 5].is_finite() && !inn[2 * 6656 + 5].is_finite());
    // An inverse sent past where the parts take it is not the row's: only the one-op way sends any.
    tt_kernels::sandwich::probe_misroute(true);
    let before = linked_ops();
    let (sent, _) = base.run(s, Elem::BF16, true);
    tt_kernels::sandwich::probe_misroute(false);
    let differ = rows_of(&y, &sent).len();
    let want = if linked_ops() > before { 37 } else { 0 };
    assert_eq!(differ, want, "inverses sent 16 bytes on");
    // The scale read a column over is not the scale.
    let mut turned = Case::new(37, 6656);
    turned.scales[0].rotate_left(32);
    let (ty, _) = turned.run(s, Elem::BF16, true);
    assert_eq!(rows_of(&y, &ty).len(), 37, "a scale turned a tile");

    let refused = |s: &mut Session<T>, a: [usize; 2], g: [usize; 2], x: [usize; 2], e: Elem| {
        let mut up = |[r, c]: [usize; 2], e| upload(s, &vec![1.0; r * c], [r, c], e);
        let (a, g, x) = (up(a, e), up(g, Elem::F32), up(x, Elem::F32));
        let made = s.sum_norm_add([&a, &a], (&g, 1e-5), &x, None);
        for t in [a, g, x] {
            s.free(t).unwrap();
        }
        made.is_err()
    };
    assert!(refused(s, [4, 96], [32, 96], [5, 96], Elem::F32), "rows");
    assert!(
        refused(s, [4, 96], [1, 96], [4, 96], Elem::F32),
        "a scale's row"
    );
    assert!(refused(s, [4, 90], [32, 90], [4, 90], Elem::F32), "columns");
}

/// On `n` simulated tiles.
#[cfg(not(feature = "silicon"))]
fn simulated(n: usize, cases: &[([usize; 2], bool)]) {
    if let Err(e) = fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(
            dev,
            tt_firmware_images::ROLES,
            TileChoice::Count(n),
            |_, _| Ok(None),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        check(&mut s, cases);
    }) {
        panic!("{e}");
    }
}

/// Too few units for a wide row's parts, so the passes; and a narrow stream's rows, two a unit,
/// whose hubs are two rows' or norms' at once.
#[cfg(not(feature = "silicon"))]
#[test]
fn on_a_few_units_it_is_its_programs_bit_for_bit() {
    let cases = [
        ([4, 6656], false),
        ([37, 6656], false),
        ([250, 64], true),
        // Five tile rows of four pairs of units: two rows on one pair, one on the others.
        ([150, 64], true),
    ];
    simulated(8, &cases);
}

/// One op whose units hand each other the sums: a row a unit, three rows a unit, the last ragged,
/// and a single row.
#[cfg(not(feature = "silicon"))]
#[test]
fn a_stream_s_sum_and_norms_are_its_programs_bit_for_bit() {
    let one = [[4, 6656], [75, 6656], [96, 2048], [1, 64]];
    simulated(40, &one.map(|shape| (shape, true)));
}

#[cfg(feature = "silicon")]
#[test]
fn a_stream_s_sum_and_norms_are_its_programs_bit_for_bit() {
    if let Err(e) = fork_scope(|| {
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::All,
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        // A step's rows, two tile rows, ten (some units two rows, some one) and a chunk's, four rows
        // a unit.
        let one = [
            [4, 6656],
            [37, 6656],
            [290, 6656],
            [960, 6656],
            [96, 2048],
            [1, 64],
        ];
        check(&mut s, &one.map(|shape| (shape, true)));
    }) {
        panic!("{e}");
    }
}

/// `burn_tt::sum_norm_add` on `Tt`: the session's bits, eager and replayed on other inputs; under
/// the reference contract, and on burn-flex, the caller composes it.
#[test]
fn on_tt_it_is_one_op_eager_and_traced() {
    use burn::tensor::{DType, Tensor, TensorData};
    use burn_tt::{InputPayload, NormScale, Numerics, Tt};
    const ROWS: usize = 37;
    const COLS: usize = 6656;
    let config = tt_tests::burn_device::Config {
        tiles: Some(TileChoice::Count(8)),
        budget: 1 << 40,
        ..Default::default()
    };
    tt_tests::burn_device::with_device(config, |d| {
        let case = Case::new(ROWS, COLS);
        let mut other = Case::new(ROWS, COLS);
        for v in other.parts.iter_mut().chain([&mut other.x]) {
            v.rotate_left(COLS + 77);
        }
        let stream = |v: &[f32]| {
            Tensor::<Tt, 3>::from_data(
                TensorData::new(v.to_vec(), [1, ROWS, COLS]),
                (&d, DType::F32),
            )
        };
        let scale = |v: &[f32]| {
            Tensor::<Tt, 2>::from_data(TensorData::new(tiled(v), [32, COLS]), (&d, DType::F32))
        };
        let [g, h] = [0, 1].map(|i| scale(&case.scales[i]));
        let run = |a: &Tensor<Tt, 3>, b: &Tensor<Tt, 3>, x: &Tensor<Tt, 3>| {
            let norm = |scale, eps| NormScale { scale, eps };
            burn_tt::sum_norm_add(
                [a, b],
                norm(&g, EPS[0].into()),
                x,
                Some((norm(&h, EPS[1].into()), DType::F32)),
            )
        };
        let [a, b] = [0, 1].map(|i| stream(&case.parts[i]));
        let x = stream(&case.x);
        burn_tt::with_numerics(Numerics::Reference, || {
            assert!(burn_tt::sum_norm_add_on::<Tt>(&d, COLS));
            assert!(run(&a, &b, &x).is_none(), "composed under the reference");
        });
        let predicted = |c: &Case| {
            let [g, h] = [0, 1].map(|i| tiled(&c.scales[i]));
            let then = Some((&h[..], EPS[1], false));
            let parts = [&c.parts[0][..], &c.parts[1]];
            let (y, n) = reference::sum_norm_add(parts, COLS, (&g, EPS[0]), &c.x, then);
            [bits(&y), bits(&n.unwrap())]
        };
        let (want, want_other) = (predicted(&case), predicted(&other));
        assert_ne!(want, want_other, "the replay's inputs are others");
        burn_tt::with_numerics(Numerics::Performance, || {
            let (y, n) = run(&a, &b, &x).expect("one op");
            let data = |t: Tensor<Tt, 3>| bits(&t.into_data().to_vec::<f32>().unwrap());
            assert_eq!([data(y), data(n.unwrap())], want, "eager");
            // Parts held in BFP8, which the op reads as they lie; one alone is widened.
            use burn_tt::storage::{StorageFormat, TensorStorageExt};
            let mut held = Case::new(ROWS, COLS);
            held.parts[0] = round_trip(&held.parts[0], ROWS, COLS);
            let sa = a.clone().with_storage(StorageFormat::Bfp8);
            let (y, n) = run(&sa, &b, &x).expect("one op");
            let got = [data(y), data(n.unwrap())];
            assert_eq!(got, predicted(&held), "one part stored");
            held.parts[1] = round_trip(&held.parts[1], ROWS, COLS);
            let sb = b.clone().with_storage(StorageFormat::Bfp8);
            let (y, n) = run(&sa, &sb, &x).expect("one op");
            let got = [data(y), data(n.unwrap())];
            assert_eq!(got, predicted(&held), "both parts stored");
            let handle = |t: &Tensor<Tt, 3>| {
                burn_tt::resolve_float_tensor(&t.clone().into_primitive().tensor())
            };
            let inputs = [handle(&a), handle(&b), handle(&x)];
            let (trace, captured) =
                burn_tt::TracedInference::capture(&[&inputs[0], &inputs[1], &inputs[2]], || {
                    let (y, n) = run(&a, &b, &x).expect("one op");
                    vec![handle(&y), handle(&n.unwrap())]
                })
                .expect("a trace of it");
            let of =
                |out: &[burn_tt::OutputPayload]| [0, 1].map(|i| bits(out[i].as_f32().unwrap()));
            assert_eq!(of(&captured), want, "captured");
            let replayed = trace
                .run(vec![
                    InputPayload::F32(other.parts[0].clone()),
                    InputPayload::F32(other.parts[1].clone()),
                    InputPayload::F32(other.x.clone()),
                ])
                .unwrap();
            assert_eq!(of(&replayed), want_other, "replayed on other inputs");
        });
    });
    let flex = burn_flex::FlexDevice;
    assert!(!burn_tt::sum_norm_add_on::<burn_flex::Flex>(&flex, COLS));
}
