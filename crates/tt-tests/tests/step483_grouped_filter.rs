//! A dynamic causal filter of two taps over blocks of rows, its coefficients one a group of sixteen
//! columns, as one op (`tt_kernels::grouped_filter`, `Session::grouped_filter`):
//! `y[i] = z[i] + (f0 + k0[i]) x[i] + (f1 + k1[i]) x[i - 1]`, `x` one part or the sum of two.
//!
//! - Bit for bit its programs run by the interpreter (`grouped_filter::reference`), in blocks of 2 to
//!   16 rows, of whole tile rows and ragged ones, with one part and two, F32, BF16 and BFP8, with and
//!   without `z`, the result F32 and BF16.
//! - Those programs give the values within the bound derived in [`exact`] of the same formula in f64:
//!   the oracle that owes the programs nothing.
//! - A block's last row reaches no row of the next block; any other row reaches the one after it.
//! - Negative controls: the taps' coefficients swapped, and the rows cut in blocks of half the
//!   length, change the result.
//! - Shapes and blocks it does not take are refused.

use tt_kernels::grouped_filter::{reference, Filter, GROUP};
use tt_kernels::session::{Session, TileChoice};
use tt_kernels::sfpu::kernel::Out;
use tt_kernels::tensor::{self, DramTensor, Elem, Pad};
use tt_tests::bfp8::round_trip;
use tt_ttsim::fork_scope;

fn values(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed | 1;
    let mut next = |i: usize| {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        match i % 61 {
            3 => -0.0,
            29 => 40.0 * scale,
            _ => (((s >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0) * scale,
        }
    };
    (0..n).map(&mut next).collect()
}

/// BF16 values, as a product packs them.
fn short(v: Vec<f32>) -> Vec<f32> {
    let cut = |x: f32| f32::from_bits(x.to_bits() & 0xffff_0000);
    v.into_iter().map(cut).collect()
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
    match elem {
        Elem::BFP8 => {
            let format = tt_kernels::bfp::BfpFormat::Bfp8;
            s.upload_bfp(v, rows, cols, format).unwrap()
        }
        Elem::BF16 => {
            let short: Vec<u16> = v.iter().map(|x| (x.to_bits() >> 16) as u16).collect();
            DramTensor::from_bf16(s.upload_bf16(&short, rows, cols).unwrap(), Pad::Undefined)
        }
        _ => s.upload(v, rows, cols).unwrap(),
    }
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

#[derive(Clone)]
struct Case {
    rows: usize,
    cols: usize,
    block: usize,
    /// How the parts lie, one or two.
    elem: Elem,
    parts: Vec<Vec<f32>>,
    add: Option<Vec<f32>>,
    /// Two filters' coefficients, four taps a row, and the one of them applied.
    projected: Vec<f32>,
    side: usize,
    fixed: [Vec<f32>; 2],
    bf16: bool,
}

impl Case {
    /// A filter of one F32 part made into a product's operand, and one of a product's two parts added
    /// to a stream: `elem` says which.
    fn new([rows, cols]: [usize; 2], block: usize, elem: Option<Elem>) -> Self {
        let n = rows * cols;
        let two = elem.is_some();
        let part = |seed, scale| match elem {
            None | Some(Elem::F32) => values(seed, n, scale),
            Some(Elem::BFP8) => round_trip(&values(seed, n, scale), rows, cols),
            _ => short(values(seed, n, scale)),
        };
        let mut parts = vec![part(3, 1.5)];
        parts.extend(two.then(|| part(5, 0.7)));
        Self {
            rows,
            cols,
            block,
            elem: elem.unwrap_or(Elem::F32),
            parts,
            add: two.then(|| values(7, n, 3.0)),
            projected: values(9, rows * 4 * cols / GROUP, 0.5),
            side: usize::from(two),
            fixed: [11, 13].map(|seed| values(seed, cols, 0.8)),
            bf16: !two,
        }
    }

    fn taps(&self) -> [usize; 2] {
        [0, 1].map(|tap| (2 * self.side + tap) * self.cols / GROUP)
    }

    fn predicted(&self) -> Vec<f32> {
        let parts: Vec<&[f32]> = self.parts.iter().map(|p| &p[..]).collect();
        reference::grouped_filter(
            &parts,
            self.cols,
            (&self.projected, 4 * self.cols / GROUP),
            self.taps(),
            [&self.fixed[0], &self.fixed[1]],
            self.add.as_deref(),
            self.block,
            self.bf16,
        )
    }

    fn run<T: tt_device::Transport>(
        &self,
        s: &mut Session<T>,
    ) -> Result<Vec<f32>, tt_kernels::tensor::TensorError> {
        let dims = [self.rows, self.cols];
        let parts: Vec<_> = self
            .parts
            .iter()
            .map(|p| upload(s, p, dims, self.elem))
            .collect();
        let width = 4 * self.cols / GROUP;
        let projected = s.upload(&self.projected, self.rows, width).unwrap();
        let fixed = [0, 1].map(|i| s.upload(&self.fixed[i].repeat(32), 32, self.cols).unwrap());
        let add = self.add.as_ref().map(|z| upload(s, z, dims, Elem::F32));
        let made = s.grouped_filter(Filter {
            parts: &parts.iter().collect::<Vec<_>>(),
            projected: &projected,
            taps: self.taps(),
            fixed: [&fixed[0], &fixed[1]],
            add: add.as_ref(),
            block: self.block,
            out: if self.bf16 { Elem::BF16 } else { Elem::F32 },
            stack: None,
        });
        let out = made.map(|y| {
            let out = download(s, &y);
            s.free(y).unwrap();
            out
        });
        for t in parts.into_iter().chain([projected]).chain(fixed).chain(add) {
            s.free(t).unwrap();
        }
        out
    }
}

/// Each value within its rounding of the formula in f64. `SFPMAD` rounds once, to nearest, within
/// `u = 2^-24` of the result. With `t` the sum of both taps' `(|f| + |k|) (|a| + |b|)`: `x` is one
/// rounding, `f + k` one, each product one; the two sums one each of at most `|z| + t`. So
/// `u (5 t + 2 |z|)`, and one unit more of each for the terms of second order. BF16's rounding is half
/// a unit of eight bits, `2^-8` of the value.
fn exact(case: &Case) {
    let y = case.predicted();
    let (cols, width) = (case.cols, 4 * case.cols / GROUP);
    let of = |v: &[f32], at: usize| f64::from(v[at]);
    for r in 0..case.rows {
        for c in 0..cols {
            let z = case.add.as_ref().map_or(0.0, |z| of(z, r * cols + c));
            let (mut want, mut t) = (z, 0.0);
            for tap in 0..2 {
                if tap == 1 && r % case.block == 0 {
                    continue;
                }
                let k = of(&case.projected, r * width + case.taps()[tap] + c / GROUP);
                let f = of(&case.fixed[tap], c);
                let x = case.parts.iter().map(|p| of(p, (r - tap) * cols + c));
                let (x, size) = x.fold((0.0, 0.0), |(x, s), v| (x + v, s + v.abs()));
                want += (f + k) * x;
                t += (f.abs() + k.abs()) * size;
            }
            let mut room = f64::powi(2.0, -24) * (6.0 * t + 3.0 * z.abs());
            if case.bf16 {
                room += f64::powi(2.0, -8) * want.abs();
            }
            let got = of(&y, r * cols + c);
            let e = (want - got).abs();
            assert!(
                e <= room,
                "[{r}, {c}]: {got}, not {want}: off by {e:e} of {room:e}"
            );
        }
    }
}

const ELEMS: [Option<Elem>; 4] = [None, Some(Elem::BFP8), Some(Elem::BF16), Some(Elem::F32)];

#[test]
fn the_programs_give_the_formula_within_its_rounding() {
    for (shape, block) in [([32, 512], 8), ([6, 512], 2), ([48, 1024], 16)] {
        for elem in ELEMS {
            exact(&Case::new(shape, block, elem));
        }
    }
}

fn check<T: tt_device::Transport>(s: &mut Session<T>, cases: &[([usize; 2], usize)]) {
    // The simulator refuses the BF16 pack: there the rounded result is packed as FP32.
    if cfg!(not(feature = "silicon")) {
        tensor::probe_bf16_result(Out::Bf16AsFp32);
    }
    // There the programs do not round it either.
    let packs = cfg!(feature = "silicon");
    for &(shape, block) in cases {
        for elem in ELEMS {
            let mut case = Case::new(shape, block, elem);
            let got = case.run(s).unwrap();
            case.bf16 &= packs;
            let want = case.predicted();
            assert_eq!(bits(&got), bits(&want), "{shape:?} by {block}, {elem:?}");
        }
    }
    for elem in [None, Some(Elem::BFP8)] {
        let cols = 512;
        let base = Case::new([32, cols], 8, elem);
        let y = base.run(s).unwrap();
        let differ = |z: &[f32]| -> Vec<usize> {
            let row = |r: usize| r * cols..(r + 1) * cols;
            (0..32)
                .filter(|&r| bits(&y[row(r)]) != bits(&z[row(r)]))
                .collect()
        };
        // Rows of a face's inside, its last, and a block's last in it.
        for (row, reached) in [
            (3, vec![3, 4]),
            (15, vec![15]),
            (7, vec![7]),
            (30, vec![30, 31]),
        ] {
            let mut moved = base.clone();
            moved.parts[0][row * cols + 100] = 64.0;
            assert_eq!(differ(&moved.run(s).unwrap()), reached, "row {row} moved");
        }
        let all: Vec<usize> = (0..32).collect();
        let mut swapped = base.clone();
        swapped.fixed.swap(0, 1);
        assert_eq!(differ(&swapped.run(s).unwrap()), all, "taps swapped");
        let mut halved = base.clone();
        halved.block = 4;
        assert_eq!(
            differ(&halved.run(s).unwrap()),
            [4, 12, 20, 28],
            "blocks of 4"
        );
    }
    let refused = |s: &mut Session<T>, shape, block| Case::new(shape, block, None).run(s).is_err();
    assert!(refused(s, [32, 512], 32), "a block over two faces");
    assert!(
        refused(s, [12, 512], 6),
        "blocks that do not start where faces do"
    );
    assert!(refused(s, [12, 512], 8), "half a block");
    assert!(refused(s, [8, 256], 8), "half a tile of coefficients");
}

#[cfg(not(feature = "silicon"))]
#[test]
fn a_filter_is_its_programs_bit_for_bit() {
    if let Err(e) = fork_scope(|| {
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        let mut s = Session::open(
            dev,
            tt_firmware_images::ROLES,
            TileChoice::Count(5),
            |_, _| Ok(None),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        // Eight tiles a job, four, and one.
        let cases = [
            ([32, 1024], 8),
            ([8, 512], 8),
            ([6, 512], 2),
            ([12, 512], 4),
            ([48, 512], 16),
        ];
        check(&mut s, &cases);
    }) {
        panic!("{e}");
    }
}

#[cfg(feature = "silicon")]
#[test]
fn a_filter_is_its_programs_bit_for_bit() {
    if let Err(e) = fork_scope(|| {
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::All,
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        // A drafted block of one sequence and of four, of two rows, and two tile rows.
        let cases = [
            ([8, 6656], 8),
            ([32, 6656], 8),
            ([2, 512], 2),
            ([64, 6656], 16),
        ];
        check(&mut s, &cases);
    }) {
        panic!("{e}");
    }
}

/// `burn_tt::grouped_filter` on `Tt`: the programs' bits, eager and replayed on other inputs, with
/// one part and with two held in BFP8 or F32; under the reference contract, and on burn-flex, the
/// caller composes it.
#[test]
fn on_tt_it_is_one_op_eager_and_traced() {
    use burn::tensor::{DType, Tensor, TensorData};
    use burn_tt::storage::{StorageFormat, TensorStorageExt};
    use burn_tt::{InputPayload, Numerics, Tt};
    const SHAPE: [usize; 2] = [16, 512];
    const BLOCK: usize = 8;
    let [rows, cols] = SHAPE;
    let config = tt_tests::burn_device::Config {
        tiles: Some(TileChoice::Count(8)),
        budget: 1 << 40,
        ..Default::default()
    };
    tt_tests::burn_device::with_device(config, |d| {
        let wide = |v: &[f32]| {
            let data = TensorData::new(v.to_vec(), [1, rows, cols]);
            Tensor::<Tt, 3>::from_data(data, (&d, DType::F32))
        };
        let flat = |v: Vec<f32>, dims: [usize; 2]| {
            Tensor::<Tt, 2>::from_data(TensorData::new(v, dims), (&d, DType::F32))
        };
        for elem in [None, Some(Elem::BFP8), Some(Elem::F32)] {
            // The result in F32: a rounded one's pack is the silicon gate's above.
            let mut case = Case::new(SHAPE, BLOCK, elem);
            case.bf16 = false;
            let mut other = case.clone();
            for v in other.parts.iter_mut().chain(&mut other.add) {
                v.rotate_left(2 * cols);
            }
            other.projected.rotate_left(96);
            let fixed = [0, 1].map(|i| flat(case.fixed[i].repeat(32), [32, cols]));
            let run = |parts: &[Tensor<Tt, 3>], k: &Tensor<Tt, 2>, z: Option<&Tensor<Tt, 3>>| {
                let parts: Vec<_> = parts.iter().collect();
                let fixed = [&fixed[0], &fixed[1]];
                burn_tt::grouped_filter(&parts, k, case.taps(), fixed, z, BLOCK, DType::F32)
            };
            let parts: Vec<_> = case.parts.iter().map(|p| wide(p)).collect();
            let parts: Vec<_> = match elem {
                Some(Elem::BFP8) => {
                    let held = |p: Tensor<Tt, 3>| p.with_storage(StorageFormat::Bfp8);
                    parts.into_iter().map(held).collect()
                }
                _ => parts,
            };
            let k = flat(case.projected.clone(), [rows, 4 * cols / GROUP]);
            let z = case.add.as_ref().map(|z| wide(z));
            burn_tt::with_numerics(Numerics::Reference, || {
                assert!(burn_tt::grouped_filter_on::<Tt>(&d, cols, BLOCK));
                let made = run(&parts, &k, z.as_ref());
                assert!(made.is_none(), "composed under the reference");
            });
            let (want, want_other) = (bits(&case.predicted()), bits(&other.predicted()));
            assert_ne!(want, want_other, "the replay's inputs are others");
            burn_tt::with_numerics(Numerics::Performance, || {
                let y = run(&parts, &k, z.as_ref()).expect("one op");
                let y = bits(&y.into_data().to_vec::<f32>().unwrap());
                assert_eq!(y, want, "{elem:?} eager");
                // A trace's inputs are F32: the parts held in BFP8 are its constants.
                let handle3 = |t: &Tensor<Tt, 3>| {
                    burn_tt::resolve_float_tensor(&t.clone().into_primitive().tensor())
                };
                let coefficients =
                    burn_tt::resolve_float_tensor(&k.clone().into_primitive().tensor());
                let mut inputs = vec![coefficients];
                inputs.extend(z.as_ref().map(handle3));
                let mut fed = vec![InputPayload::F32(other.projected.clone())];
                fed.extend(other.add.clone().map(InputPayload::F32));
                match elem {
                    Some(Elem::BFP8) => other.parts = case.parts.clone(),
                    _ => {
                        inputs.extend(parts.iter().map(handle3));
                        fed.extend(other.parts.iter().cloned().map(InputPayload::F32));
                    }
                }
                let read: Vec<_> = inputs.iter().collect();
                let (trace, captured) = burn_tt::TracedInference::capture(&read, || {
                    vec![handle3(&run(&parts, &k, z.as_ref()).expect("one op"))]
                })
                .expect("a trace of it");
                assert_eq!(
                    bits(captured[0].as_f32().unwrap()),
                    want,
                    "{elem:?} captured"
                );
                let replayed = trace.run(fed).unwrap();
                let want_other = bits(&other.predicted());
                assert_eq!(
                    bits(replayed[0].as_f32().unwrap()),
                    want_other,
                    "{elem:?} replayed"
                );
            });
        }
    });
    let flex = burn_flex::FlexDevice;
    assert!(!burn_tt::grouped_filter_on::<burn_flex::Flex>(
        &flex, cols, BLOCK
    ));
}
