//! Tensor parallelism's gates over a [`Mesh`], shared by the dual-chip simulator
//! (`step291_mesh_gather`) and silicon (`silicon_tp_gather`, cards 0 and 1):
//! `docs/guide/multi-card.md`.
//!
//! A product split along `N` over two cards, each card writing its columns into its view of one
//! whole-width tensor ([`DramTensor::cols_view`], `Session::matmul_dram_into`) and the exchange
//! sending that view into the same view on the other card (`Mesh::exchange_into`): both cards
//! then hold the whole row, with no join op. Checked bit for bit against the single card's
//! whole product (fractions: any change of a column's `K` order would show) and against the
//! host's exact product (integers: an oracle independent of the device).

// `c` names a card: it indexes the mesh and each card's tensors alike.
#![allow(clippy::needless_range_loop)]

use tt_device::Transport;
use tt_kernels::matmul::{Fidelity, SrcRoute};
use tt_kernels::mesh::Mesh;
use tt_kernels::session::Session;
use tt_kernels::tensor::{DramTensor, Elem, Pad};

const ROUTE: SrcRoute = SrcRoute::Tf32FromFp32;
const BUDGET: u64 = 1 << 40;

/// One split product: `[m, k] @ [k, n]`, its result `out`.
#[derive(Clone, Copy, Debug)]
pub struct Split {
    pub m: usize,
    pub k: usize,
    pub n: usize,
    /// The performance contract's operands: a BF16 `A`, a BFP8 `B` (else F32 both).
    pub packed: bool,
    /// The result's element: F32, or BF16 (silicon: ttsim packs a BF16 result as FP32).
    pub out: Elem,
}

impl Split {
    /// Where card 0's columns end: half of `n`, rounded up to a tile column (card 1 takes a
    /// ragged last column).
    pub fn half(&self) -> usize {
        (self.n / 2).div_ceil(32) * 32
    }

    /// Card `c`'s columns: `(first, count)`.
    pub fn columns(&self, c: usize) -> (usize, usize) {
        let h = self.half();
        if c == 0 {
            (0, h)
        } else {
            (h, self.n - h)
        }
    }
}

pub fn fractions(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// Integers in -2..=2: every product here (`K` <= 2,048, sums under 2^13) is exact in FP32,
/// and BF16 and BFP8 keep them.
pub fn integers(seed: u64, n: usize) -> Vec<f32> {
    fractions(seed, n)
        .into_iter()
        .map(|v| (v * 2.0).round())
        .collect()
}

/// BF16 of `v`, ties-even, widened back.
pub fn bf16_rounded(v: f32) -> f32 {
    let b = v.to_bits();
    f32::from_bits(((b + 0x7fff + ((b >> 16) & 1)) >> 16) << 16)
}

/// Columns `c0..c0 + w` of a row-major `[rows, cols]` matrix.
pub fn cols(v: &[f32], cols: usize, c0: usize, w: usize) -> Vec<f32> {
    v.chunks(cols)
        .flat_map(|r| r[c0..c0 + w].iter().copied())
        .collect()
}

pub fn host_matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0.0f64;
            for kk in 0..k {
                s += f64::from(a[i * k + kk]) * f64::from(b[kk * n + j]);
            }
            c[i * n + j] = s as f32;
        }
    }
    c
}

pub fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// `A` as the split stores it: F32, or BF16 (`a` must then be BF16 values).
fn operand_a<T: Transport>(s: &mut Session<T>, sp: Split, a: &[f32]) -> DramTensor {
    if sp.packed {
        let h: Vec<u16> = a.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        DramTensor::from_bf16(s.upload_bf16(&h, sp.m, sp.k).unwrap(), Pad::Zero)
    } else {
        s.upload(a, sp.m, sp.k).unwrap()
    }
}

/// `B`'s columns `c0..c0 + w`, as the split stores them.
fn operand_b<T: Transport>(
    s: &mut Session<T>,
    sp: Split,
    b: &[f32],
    c0: usize,
    w: usize,
) -> DramTensor {
    let t = s.upload(&cols(b, sp.n, c0, w), sp.k, w).unwrap();
    if sp.packed {
        let stored = s.store_bfp(&t, tt_kernels::bfp::BfpFormat::Bfp8).unwrap();
        s.free(t).unwrap();
        stored
    } else {
        t
    }
}

/// Any tensor's datums as bits: a BF16 one's widened to the high half.
pub fn read<T: Transport>(s: &mut Session<T>, t: &DramTensor) -> Vec<u32> {
    match t.as_bf16() {
        Some(b) => s
            .download_bf16(&b)
            .unwrap()
            .into_iter()
            .map(|h| u32::from(h) << 16)
            .collect(),
        None => s.download_bits(t).unwrap(),
    }
}

/// The whole product on one card: the single card's step.
fn one_card<T: Transport>(s: &mut Session<T>, sp: Split, a: &[f32], b: &[f32]) -> Vec<u32> {
    let ta = operand_a(s, sp, a);
    let tb = operand_b(s, sp, b, 0, sp.n);
    let c = s
        .matmul_dram_as(
            &ta,
            false,
            &tb,
            false,
            ROUTE,
            Fidelity::HiFi4,
            BUDGET,
            sp.out,
        )
        .unwrap();
    let got = read(s, &c);
    for t in [c, ta, tb] {
        s.free(t).unwrap();
    }
    got
}

/// One gather's tensors: each card's whole-width tensor and its two column views.
pub struct Gathered {
    /// `whole[c]`: card `c`'s `[m, n]` tensor.
    pub whole: [DramTensor; 2],
    /// `views[c][j]`: card `c`'s view of card `j`'s columns.
    pub views: [[DramTensor; 2]; 2],
}

impl Gathered {
    pub fn new<T: Transport>(mesh: &mut Mesh<T>, sp: Split) -> Gathered {
        let whole: Vec<DramTensor> = (0..2)
            .map(|c| mesh.card(c).empty(sp.m, sp.n, sp.out).unwrap())
            .collect();
        let view = |t: &DramTensor, j: usize| {
            let (c0, w) = sp.columns(j);
            t.cols_view(c0, w).unwrap()
        };
        let views = [
            [view(&whole[0], 0), view(&whole[0], 1)],
            [view(&whole[1], 0), view(&whole[1], 1)],
        ];
        Gathered {
            whole: whole.try_into().ok().unwrap(),
            views,
        }
    }

    /// The exchange that completes both: card `c`'s own view into the other card's view of it.
    pub fn exchange<T: Transport>(&self, mesh: &mut Mesh<T>) {
        let v = &self.views;
        mesh.exchange_into([&v[0][0], &v[1][1]], [&v[0][1], &v[1][0]])
            .unwrap();
    }
}

/// Each card's `B` half and the product into its own view.
fn split_products<T: Transport>(
    mesh: &mut Mesh<T>,
    a: &[DramTensor; 2],
    halves: &[DramTensor; 2],
    g: &Gathered,
) {
    for c in 0..2 {
        mesh.card(c)
            .matmul_dram_into(
                &a[c],
                false,
                &halves[c],
                false,
                ROUTE,
                Fidelity::HiFi4,
                BUDGET,
                &g.views[c][c],
            )
            .unwrap();
    }
}

fn halves_of<T: Transport>(mesh: &mut Mesh<T>, sp: Split, b: &[f32]) -> [DramTensor; 2] {
    let v: Vec<DramTensor> = (0..2)
        .map(|c| {
            let (c0, w) = sp.columns(c);
            operand_b(mesh.card(c), sp, b, c0, w)
        })
        .collect();
    v.try_into().ok().unwrap()
}

/// The claim, eager: each card's half into its view, one exchange of the views, and both
/// cards' whole tensors are the single card's product, bit for bit (fractions), and the host's
/// (integers). A consumer of the whole row (its sum with itself) enqueued straight after the
/// exchange, with no host wait between, reads both halves.
pub fn split_gathered_is_the_whole_product<T: Transport>(mesh: &mut Mesh<T>, sp: Split) {
    let Split { m, k, n, .. } = sp;
    let what = format!("{sp:?}");
    for (seed, exact) in [(1u64, false), (2, true)] {
        let (a, b) = match exact {
            false => (fractions(seed, m * k), fractions(seed + 100, k * n)),
            true => (integers(seed, m * k), integers(seed + 100, k * n)),
        };
        let a: Vec<f32> = match sp.packed {
            true => a.into_iter().map(bf16_rounded).collect(),
            false => a,
        };
        let want = match exact {
            false => one_card(mesh.card(0), sp, &a, &b),
            // A BF16 result is the F32 product rounded once, ties-even (`step270`).
            true => host_matmul(&a, &b, m, k, n)
                .into_iter()
                .map(|v| match sp.out {
                    Elem::BF16 => bf16_rounded(v).to_bits(),
                    _ => v.to_bits(),
                })
                .collect(),
        };
        let ta: Vec<DramTensor> = (0..2).map(|c| operand_a(mesh.card(c), sp, &a)).collect();
        let ta: [DramTensor; 2] = ta.try_into().ok().unwrap();
        let halves = halves_of(mesh, sp, &b);
        let g = Gathered::new(mesh, sp);
        split_products(mesh, &ta, &halves, &g);
        g.exchange(mesh);
        let add = tt_kernels::tensor::Eltwise {
            kind: tt_kernels::kind::ADD,
            scalar: 0.0,
            scalar2: 0.0,
        };
        let twice: Vec<DramTensor> = (0..2)
            .map(|c| {
                let w = &g.whole[c];
                mesh.card(c).eltwise(add, w, Some(w)).unwrap()
            })
            .collect();
        for c in 0..2 {
            let s = mesh.card(c);
            let got = read(s, &g.whole[c]);
            assert_eq!(
                got, want,
                "{what}, exact {exact}, card {c}: the gathered row"
            );
            let doubled: Vec<u32> = got
                .iter()
                .map(|&w| (f32::from_bits(w) * 2.0).to_bits())
                .collect();
            let t = read(s, &twice[c]);
            if sp.out == Elem::F32 {
                assert_eq!(t, doubled, "{what}, exact {exact}, card {c}: its consumer");
            }
        }
        mesh.sync().unwrap();
    }
}

/// The claim in a trace, as a decode step has it: `LAYERS` split products in a chain, each
/// gathered into its own whole-width tensor (no join op) and read whole as the next product's
/// `A`, captured once and replayed with new inputs; every replay's rows are the single card's
/// chain, bit for bit. `n` must equal `k`.
pub fn a_traced_chain_of_gathers_replays<T: Transport>(mesh: &mut Mesh<T>, sp: Split)
where
    Session<T>: Send,
{
    a_traced_chain_of_gathers_replays_lagged(mesh, sp, None)
}

/// [`a_traced_chain_of_gathers_replays`] with card `lag` (if any) given a long product to run
/// before each replay, so the other card's replay runs ahead of it by that product's time.
pub fn a_traced_chain_of_gathers_replays_lagged<T: Transport>(
    mesh: &mut Mesh<T>,
    sp: Split,
    lag: Option<usize>,
) where
    Session<T>: Send,
{
    const LAYERS: usize = 3;
    assert_eq!(sp.k, sp.n, "a chain's products are square");
    let Split { m, k, n, .. } = sp;
    let what = format!("{sp:?}");
    let weights: Vec<Vec<f32>> = (0..LAYERS)
        .map(|l| fractions(300 + l as u64, k * n))
        .collect();
    let narrow = sp.packed && cfg!(feature = "silicon");
    // Card 0 alone, the whole chain: the single card's step.
    let single = |mesh: &mut Mesh<T>, x: &[f32]| -> Vec<Vec<u32>> {
        let s = mesh.card(0);
        let mut cur = match narrow {
            true => operand_a(s, sp, x),
            false => s.upload(x, m, k).unwrap(),
        };
        let mut rows = Vec::new();
        for w in &weights {
            let tb = operand_b(s, sp, w, 0, n);
            let next = s
                .matmul_dram_as(
                    &cur,
                    false,
                    &tb,
                    false,
                    ROUTE,
                    Fidelity::HiFi4,
                    BUDGET,
                    sp.out,
                )
                .unwrap();
            rows.push(read(s, &next));
            s.free(tb).unwrap();
            s.free(std::mem::replace(&mut cur, next)).unwrap();
        }
        s.free(cur).unwrap();
        rows
    };
    let input = |round: u64| -> Vec<f32> {
        let a = fractions(400 + round, m * k);
        match sp.packed {
            true => a.into_iter().map(bf16_rounded).collect(),
            false => a,
        }
    };
    // The trace's input is F32, written between replays; a packed split narrows it to BF16 in
    // the trace (exact: the values are BF16 already) on silicon, and keeps it F32 on ttsim, which
    // cannot pack BF16 (`tensix_pacr`'s format conversion; `step270`).
    let x0 = input(0);
    let xf: Vec<DramTensor> = (0..2)
        .map(|c| mesh.card(c).upload(&x0, m, k).unwrap())
        .collect();
    let halves: Vec<[DramTensor; 2]> = weights.iter().map(|w| halves_of(mesh, sp, w)).collect();
    let gathers: Vec<Gathered> = (0..LAYERS).map(|_| Gathered::new(mesh, sp)).collect();
    mesh.sync().unwrap();
    mesh.begin_trace().unwrap();
    let ta: Vec<DramTensor> = (0..2)
        .map(|c| match narrow {
            true => {
                let b = mesh.card(c).bf16_from_f32(&xf[c]).unwrap();
                DramTensor::from_bf16(b, Pad::Undefined)
            }
            false => xf[c].clone(),
        })
        .collect();
    for l in 0..LAYERS {
        let a: [DramTensor; 2] = match l {
            0 => [ta[0].clone(), ta[1].clone()],
            _ => [
                gathers[l - 1].whole[0].clone(),
                gathers[l - 1].whole[1].clone(),
            ],
        };
        split_products(mesh, &a, &halves[l], &gathers[l]);
        gathers[l].exchange(mesh);
    }
    let trace = mesh.end_trace().unwrap();
    mesh.sync().unwrap();
    for round in 0..3u64 {
        let x = input(round + 1);
        let want = single(mesh, &x);
        for c in 0..2 {
            mesh.card(c).write(&xf[c], &x).unwrap();
        }
        let delay = lag.map(|c| {
            let s = mesh.card(c);
            let a = s.upload(&fractions(7, 64 * 1024), 64, 1024).unwrap();
            let b = s.upload(&fractions(8, 1024 * 256), 1024, 256).unwrap();
            let p = s
                .matmul_dram(&a, false, &b, false, ROUTE, Fidelity::HiFi4, BUDGET)
                .unwrap();
            (c, [a, b, p])
        });
        mesh.replay(&trace).unwrap();
        mesh.sync().unwrap();
        if let Some((c, ts)) = delay {
            for t in ts {
                mesh.card(c).free(t).unwrap();
            }
        }
        let mut failures = Vec::new();
        for l in 0..LAYERS {
            for c in 0..2 {
                let got = read(mesh.card(c), &gathers[l].whole[c]);
                let wrong: Vec<usize> = (0..got.len()).filter(|&i| got[i] != want[l][i]).collect();
                if wrong.is_empty() {
                    continue;
                }
                failures.push(format!(
                    "{what}, round {round}, layer {l}, card {c}: {} of {} datums differ, in \
                     tile columns {:?}",
                    wrong.len(),
                    got.len(),
                    {
                        let mut t: Vec<usize> = wrong.iter().map(|i| i % n / 32).collect();
                        t.dedup();
                        t
                    }
                ));
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
    mesh.release(trace).unwrap();
}

/// Exchanges whose results are read the moment they are signalled, each a tensor of its own values,
/// into tensors filled with other ones before each replay: what a link's window must wait for
/// (`tt_isa::eth::mover::queue::WINDOW`). A transfer sent before its reads landed carries what its
/// slot held, another tensor's; one signalled before its writes were acknowledged is read as the fill.
/// Tensors swapped back and forth, or looked at after the replay, show neither. Seven tensors a
/// shape, so that no slot of a window is always the same one's.
pub fn exchanges_are_read_as_they_land<T: Transport>(
    mesh: &mut Mesh<T>,
    shapes: &[(usize, usize)],
    replays: usize,
) where
    Session<T>: Send,
{
    const TENSORS: usize = 7;
    for &(rows, cols) in shapes {
        let of = |c: usize, i: usize| fractions((500 + 20 * c + i) as u64, rows * cols);
        let fill: Vec<f32> = vec![-7.0; rows * cols];
        // A card's fill, then its tensors: sent, received, and read from those received.
        let mut held: Vec<(DramTensor, [Vec<DramTensor>; 3])> = Vec::new();
        for c in 0..2 {
            let s = mesh.card(c);
            let sent = (0..TENSORS).map(|i| s.upload(&of(c, i), rows, cols).unwrap());
            let sent = sent.collect();
            let mut empty = || {
                let new = |_| s.empty(rows, cols, Elem::F32).unwrap();
                (0..TENSORS).map(new).collect::<Vec<_>>()
            };
            let (into, read) = (empty(), empty());
            held.push((s.upload(&fill, rows, cols).unwrap(), [sent, into, read]));
        }
        mesh.sync().unwrap();
        mesh.begin_trace().unwrap();
        for i in 0..TENSORS {
            let [a, b] = [0, 1].map(|c| &held[c].1);
            mesh.exchange_into([&a[0][i], &b[0][i]], [&a[1][i], &b[1][i]])
                .unwrap();
            for c in 0..2 {
                let [_, into, read] = &held[c].1;
                mesh.card(c).copy_into(&into[i], &read[i]).unwrap();
            }
        }
        let trace = mesh.end_trace().unwrap();
        for replay in 0..replays {
            // Before the replay on both cards, not in the trace: a card's own barriers do not order
            // its fill with what the other card, ahead of it, has already sent.
            for c in 0..2 {
                let (fill, [_, into, read]) = &held[c];
                let pairs: Vec<_> = into.iter().chain(read).map(|t| (fill, t)).collect();
                mesh.card(c).copy_all_into(&pairs).unwrap();
            }
            mesh.sync().unwrap();
            mesh.replay(&trace).unwrap();
            mesh.sync().unwrap();
            for c in 0..2 {
                for (i, t) in held[c].1[2].iter().enumerate() {
                    let got = mesh.card(c).download(t).unwrap();
                    let want = of(1 - c, i);
                    let wrong = got.iter().zip(&want).filter(|(g, w)| g != w).count();
                    let filled = got.iter().filter(|&&g| g == -7.0).count();
                    assert_eq!(
                        wrong, 0,
                        "[{rows}, {cols}], replay {replay}, card {c}, tensor {i}: {filled} values still the fill"
                    );
                }
            }
        }
        mesh.release(trace).unwrap();
        for (c, (fill, tensors)) in held.into_iter().enumerate() {
            for t in tensors.into_iter().flatten().chain([fill]) {
                mesh.card(c).free(t).unwrap();
            }
        }
    }
}
