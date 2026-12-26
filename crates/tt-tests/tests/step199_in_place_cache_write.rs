//! A traced step's state written in place (`docs/guide/attention.md`).
//!
//! A [`SharedStateTraces`] capture names its state before the step runs (a decoder's key/value
//! cache), so a row scatter into a state tensor (`scatter_nd` with `Assign`, the cache write)
//! writes the state's own buffer, and the trace needs neither the scatter's tile copy of the
//! cache nor the write-back after the step. Burn's tensors are values, so the claims are about
//! what that may never change:
//! - **the same results:** a step written in place gives the copying step's outputs and state,
//!   bit for bit, at the capture and on every replay, the state carried from replay to replay;
//! - **writes chain:** a second write into the first's result is in place too;
//! - **the copies are gone:** the trace has no `copy list` and no `copy_into list`, where the
//!   copying capture has one of each (the negative control, `set_state_in_place(false)`);
//! - **a read of the cache after its write is refused by name,** not answered from the step's
//!   future: the old handle, and a view of it taken before the write;
//! - **nothing kept from before is reused:** a transpose kept beside the state (read twice as a
//!   matmul's `B` eagerly) is not read after the capture writes the state;
//! - **an error ends the donation:** after a refused capture, an eager scatter into the same
//!   tensor copies it and leaves it as it was;
//! - **a decoder's generation:** a synthetic Llama's traced decode steps write their caches in
//!   place, and its traced generation equals the copying one's token for token and bit for bit;
//! - **the position-major cache** (`docs/guide/attention.md`, the A-layout): a step writes its
//!   projection's row as it is, with no repack (the head-major cache's repacks are the negative
//!   control), and generates the head-major cache's tokens and logits bit for bit.
//!
//! Watched failing: with `DramRef::current`'s check removed (the stale reads return the new
//! rows), and with the donation's `written_in_place` removed (the kept transpose is read).

use burn::tensor::{s, IndexingUpdateOp, Int, Tensor, TensorData, TensorPrimitive};
use burn_tt::{InputPayload, OutputPayload, SharedStateTraces, TtBackend, TtDevice, TtTensor};
use tt_models::generate::{FixedShapeDecoder, Shapes, TracedGenerator};
use tt_models::kv_cache::CacheLayout;
use tt_models::llama::{Llama, LlamaCache, LlamaConfig};
use tt_tests::burn_device::{with_device, Config};

const HEADS: usize = 4;
const LEN: usize = 64;
const DIM: usize = 32;

fn float2(t: Tensor<TtBackend, 2>) -> TtTensor {
    match t.into_primitive() {
        TensorPrimitive::Float(t) => t,
        _ => unreachable!(),
    }
}

fn tensor2(t: &TtTensor) -> Tensor<TtBackend, 2> {
    Tensor::from_primitive(TensorPrimitive::Float(t.clone()))
}

fn values(seed: u32, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as u32).wrapping_mul(2654435761).wrapping_add(seed) % 1000) as f32 / 7.0)
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn payload(out: &[OutputPayload], i: usize) -> Vec<f32> {
    match &out[i] {
        OutputPayload::F32(v) => v.clone(),
        other => panic!("output {i} as {other:?}"),
    }
}

/// `[HEADS * LEN, DIM]` on the card, resident.
fn cache(d: &TtDevice) -> TtTensor {
    let t = float2(
        Tensor::<TtBackend, 2>::from_data(
            TensorData::new(values(1, HEADS * LEN * DIM), [HEADS * LEN, DIM]),
            d,
        )
        .add_scalar(0.0),
    );
    t.ensure_resident();
    t
}

/// The rows a step at `position` writes: one a head.
fn rows(position: Tensor<TtBackend, 1, Int>, d: &TtDevice) -> Tensor<TtBackend, 2, Int> {
    (Tensor::<TtBackend, 1, Int>::arange(0..HEADS as i64, d).mul_scalar(LEN as i64)
        + position.expand([HEADS]))
    .reshape([HEADS, 1])
}

/// The new rows, from the position, so each replay writes other values: `[HEADS, DIM]`.
fn new_rows(position: Tensor<TtBackend, 1, Int>, d: &TtDevice) -> Tensor<TtBackend, 2> {
    let base =
        Tensor::<TtBackend, 2>::from_data(TensorData::new(values(2, HEADS * DIM), [HEADS, DIM]), d);
    base + position.float().reshape([1, 1]).expand([HEADS, DIM])
}

/// The host's step: `cache` with the step's rows written at `position`.
fn host_step(cache: &mut [f32], position: usize) {
    let base = values(2, HEADS * DIM);
    for h in 0..HEADS {
        for c in 0..DIM {
            cache[(h * LEN + position) * DIM + c] = base[h * DIM + c] + position as f32;
        }
    }
}

fn position(p: i32, d: &TtDevice) -> TtTensor {
    let t = Tensor::<TtBackend, 1, Int>::from_data([p], d).add_scalar(0);
    let t = t.into_primitive();
    t.ensure_resident();
    t
}

/// What each op of a trace queued first, its name (`tensor::stats`).
fn whats(set: &SharedStateTraces<usize>) -> Vec<&'static str> {
    set.get(0)
        .unwrap()
        .ops()
        .unwrap()
        .into_iter()
        .map(|op| op.what)
        .collect()
}

/// One capture of the step over a fresh cache, then replays at 9, 40 and 63: the outputs (the
/// step's sum over the new cache's columns, and the new cache), and what the trace's ops are.
fn run_step(d: &TtDevice) -> (Vec<Vec<f32>>, Vec<&'static str>) {
    let state = cache(d);
    let mut set = SharedStateTraces::<usize>::new(vec![state.clone()]).unwrap();
    let pp = position(5, d);
    let (s, p) = (state.clone(), pp.clone());
    let first = set
        .capture(0, &[&pp], || {
            let at = Tensor::<TtBackend, 1, Int>::from_primitive(p.clone());
            let new = tensor2(&s).scatter_nd(
                rows(at.clone(), d),
                new_rows(at, d),
                IndexingUpdateOp::Assign,
            );
            let sum = new.clone().sum_dim(1);
            (
                vec![float2(sum), float2(new.clone().mul_scalar(1.0))],
                vec![float2(new)],
            )
        })
        .unwrap();
    let mut out = vec![payload(&first, 0), payload(&first, 1)];
    for p in [9u32, 40, 63] {
        let o = set
            .get(0)
            .unwrap()
            .run(vec![InputPayload::Bits(vec![p])])
            .unwrap();
        out.push(payload(&o, 0));
        out.push(payload(&o, 1));
    }
    (out, whats(&set))
}

#[test]
fn a_step_writes_its_state_in_place_with_the_copying_step_s_bits() {
    with_device(Config::default(), |d| {
        burn_tt::set_state_in_place(false);
        let (copying, copying_ops) = run_step(&d);
        burn_tt::set_state_in_place(true);
        let (in_place, in_place_ops) = run_step(&d);
        // The host's cache, each position written in turn: the state carried across replays.
        let mut host = values(1, HEADS * LEN * DIM);
        for (k, p) in [5usize, 9, 40, 63].into_iter().enumerate() {
            host_step(&mut host, p);
            assert_eq!(
                bits(&in_place[2 * k + 1]),
                bits(&host),
                "the cache after position {p}"
            );
        }
        assert_eq!(copying.len(), in_place.len());
        for (k, (a, b)) in copying.iter().zip(&in_place).enumerate() {
            assert_eq!(bits(a), bits(b), "output {k}: in place against the copy");
        }
        let count = |ops: &[&str], what: &str| ops.iter().filter(|w| **w == what).count();
        // The negative control: the copying trace copies the cache and writes it back.
        assert_eq!(count(&copying_ops, "copy list"), 1, "{copying_ops:?}");
        assert_eq!(count(&copying_ops, "copy_into list"), 1, "{copying_ops:?}");
        assert_eq!(count(&in_place_ops, "copy list"), 0, "{in_place_ops:?}");
        assert_eq!(
            count(&in_place_ops, "copy_into list"),
            0,
            "{in_place_ops:?}"
        );
        assert_eq!(in_place_ops.len() + 2, copying_ops.len());
    });
}

/// Two writes to one state tensor in a step: the second scatters into the first's result, both in
/// place, and the state after the step holds both rows, at the capture and on every replay.
#[test]
fn two_writes_to_one_state_chain_in_place() {
    with_device(Config::default(), |d| {
        let state = cache(&d);
        let mut set = SharedStateTraces::<usize>::new(vec![state.clone()]).unwrap();
        let pp = position(5, &d);
        let (s, p) = (state.clone(), pp.clone());
        let first = set
            .capture(0, &[&pp], || {
                let at = Tensor::<TtBackend, 1, Int>::from_primitive(p.clone());
                let next = at.clone().add_scalar(1);
                let once = tensor2(&s).scatter_nd(
                    rows(at.clone(), &d),
                    new_rows(at, &d),
                    IndexingUpdateOp::Assign,
                );
                let twice = once.scatter_nd(
                    rows(next.clone(), &d),
                    new_rows(next, &d),
                    IndexingUpdateOp::Assign,
                );
                (
                    vec![float2(twice.clone().mul_scalar(1.0))],
                    vec![float2(twice)],
                )
            })
            .unwrap();
        let ops = whats(&set);
        assert!(
            !ops.contains(&"copy list") && !ops.contains(&"copy_into list"),
            "{ops:?}"
        );
        let mut host = values(1, HEADS * LEN * DIM);
        host_step(&mut host, 5);
        host_step(&mut host, 6);
        assert_eq!(bits(&payload(&first, 0)), bits(&host), "the capture's run");
        for p in [20u32, 40] {
            let o = set
                .get(0)
                .unwrap()
                .run(vec![InputPayload::Bits(vec![p])])
                .unwrap();
            host_step(&mut host, p as usize);
            host_step(&mut host, p as usize + 1);
            assert_eq!(bits(&payload(&o, 0)), bits(&host), "the replay at {p}");
        }
    });
}

/// A capture whose step reads `read` (made from the cache and the write's result) after the
/// write: refused, with the message naming what happened.
fn refused(
    d: &TtDevice,
    read: fn(
        Tensor<TtBackend, 2>,
        Tensor<TtBackend, 2>,
        Tensor<TtBackend, 2>,
    ) -> Tensor<TtBackend, 2>,
) {
    let state = cache(d);
    let before = tensor2(&state).into_data().to_vec::<f32>().unwrap();
    let mut set = SharedStateTraces::<usize>::new(vec![state.clone()]).unwrap();
    let pp = position(5, d);
    let (s, p) = (state.clone(), pp.clone());
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        set.capture(0, &[&pp], || {
            let old = tensor2(&s);
            // A view taken before the write: the first head's rows.
            let view = old.clone().slice([0..LEN, 0..DIM]);
            let at = Tensor::<TtBackend, 1, Int>::from_primitive(p.clone());
            let new = old.clone().scatter_nd(
                rows(at.clone(), d),
                new_rows(at, d),
                IndexingUpdateOp::Assign,
            );
            let y = read(old, view, new.clone());
            (vec![float2(y)], vec![float2(new)])
        })
    }));
    let message = match caught {
        Ok(r) => panic!("the stale read was not refused: {r:?}"),
        Err(e) => e
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default(),
    };
    assert!(
        message.contains("after this capture wrote it in place"),
        "refused, but not by name: {message}"
    );
    // The donation ended with the failed capture: an eager scatter into the cache copies it.
    let at = Tensor::<TtBackend, 1, Int>::from_data([7], d).add_scalar(0);
    let written = tensor2(&state).scatter_nd(
        rows(at.clone(), d),
        new_rows(at, d),
        IndexingUpdateOp::Assign,
    );
    let _ = written.into_data();
    let after = tensor2(&state).into_data().to_vec::<f32>().unwrap();
    assert_eq!(
        bits(&after),
        bits(&before),
        "an eager scatter after the failed capture wrote its table"
    );
}

#[test]
fn a_read_of_the_cache_after_its_write_is_refused_by_name() {
    with_device(Config::default(), |d| {
        refused(&d, |old, _, new| old + new);
    });
}

#[test]
fn a_view_taken_before_the_write_is_refused_by_name() {
    with_device(Config::default(), |d| {
        refused(&d, |_, view, new| {
            view.sum_dim(1) + new.slice([0..LEN, 0..DIM]).sum_dim(1)
        });
    });
}

/// A transpose kept beside the state (`DramRef::plain_for_matmul`, made on its second eager use
/// as a matmul's transposed `B`) is dropped when the capture is given the state: the step's
/// product reads the rows the step wrote.
#[test]
fn a_transpose_kept_from_before_the_capture_is_not_read() {
    with_device(Config::default(), |d| {
        let state = cache(&d);
        let x = Tensor::<TtBackend, 2>::from_data(TensorData::new(values(3, DIM), [1, DIM]), &d);
        for _ in 0..3 {
            let _ = x.clone().matmul(tensor2(&state).transpose()).into_data();
        }
        let mut host = tensor2(&state).into_data().to_vec::<f32>().unwrap();
        let mut set = SharedStateTraces::<usize>::new(vec![state.clone()]).unwrap();
        let pp = position(5, &d);
        let (s, p, xc) = (state.clone(), pp.clone(), x.clone());
        let first = set
            .capture(0, &[&pp], || {
                let at = Tensor::<TtBackend, 1, Int>::from_primitive(p.clone());
                let new = tensor2(&s).scatter_nd(
                    rows(at.clone(), &d),
                    new_rows(at, &d),
                    IndexingUpdateOp::Assign,
                );
                let y = xc.clone().matmul(new.clone().transpose());
                (vec![float2(y)], vec![float2(new)])
            })
            .unwrap();
        // The same product on the card over the host's written cache, uploaded afresh.
        host_step(&mut host, 5);
        let w = Tensor::<TtBackend, 2>::from_data(TensorData::new(host, [HEADS * LEN, DIM]), &d);
        let want = x.matmul(w.transpose()).into_data().to_vec::<f32>().unwrap();
        assert_eq!(
            bits(&payload(&first, 0)),
            bits(&want),
            "the product read a stale transpose"
        );
    });
}

/// A synthetic Llama's traced decode steps write their caches in place, and its generation is
/// the copying generation's, token for token and bit for bit.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --filter step199_in_place_cache_write"
)]
fn a_decoder_s_steps_write_their_caches_in_place() {
    with_device(Config::default(), |d| {
        let config = LlamaConfig {
            hidden: 64,
            heads: 2,
            kv_heads: 2,
            head_dim: 32,
            ff: 96,
            vocab: 100,
            layers: 2,
            rope_theta: 10_000.0,
            eps: 1e-5,
            tied_head: true,
        };
        let model = Llama::<TtBackend>::new(&config, &d);
        let shapes = Shapes::new(16, &[4, 8]);
        let prompt = [3, 17, 42, 5, 9];
        let mut runs = Vec::new();
        for in_place in [false, true] {
            burn_tt::set_state_in_place(in_place);
            let g = TracedGenerator::<_, TtBackend>::new(&model, &shapes, &d).unwrap();
            let (mut copies, mut index_copies) = (0, 0);
            for (key, ops) in g.trace_ops().unwrap() {
                if key.starts_with("Step") {
                    copies += ops
                        .iter()
                        .filter(|op| op.what == "copy_into list" || op.what == "copy list")
                        .count();
                    // The write's index column, a `[1, n]` buffer read transposed, is read as
                    // the row it is, not copied.
                    index_copies += ops
                        .iter()
                        .filter(|op| op.label == "float_scatter_nd" && op.what == "block copy list")
                        .count();
                }
            }
            assert_eq!(index_copies, 0, "the write's indices copied");
            let generation = g.generate(&prompt, 4).unwrap();
            let logits: Vec<Vec<u32>> = generation.logits.iter().map(|l| bits(l)).collect();
            runs.push((copies, logits, generation.tokens));
        }
        let (copying, in_place) = (&runs[0], &runs[1]);
        // Two caches a layer, each copied by its scatter and written back: four copies a layer.
        assert_eq!(
            copying.0,
            4 * config.layers * shapes.steps.len(),
            "the negative control"
        );
        assert_eq!(in_place.0, 0, "copies left in the decode steps");
        assert_eq!(copying.1, in_place.1, "every step's logits");
        assert_eq!(copying.2, in_place.2, "the generated tokens");
    });
}

/// A [`Llama`] whose cache is laid out as `layout` says: the same model and steps.
struct InLayout<'a> {
    model: &'a Llama<TtBackend>,
    layout: CacheLayout,
}

impl FixedShapeDecoder<TtBackend> for InLayout<'_> {
    type Cache = LlamaCache<TtBackend>;

    fn snapshot_identity(&self) -> Option<burn_tt::snapshot::Identity> {
        None
    }

    fn new_cache(&self, max_len: usize, device: &TtDevice) -> LlamaCache<TtBackend> {
        self.model
            .fixed_cache_in(max_len, self.layout, burn::tensor::DType::F32, device)
    }

    fn chunk(
        &self,
        tokens: Tensor<TtBackend, 2, Int>,
        start: Tensor<TtBackend, 1, Int>,
        last: Tensor<TtBackend, 1, Int>,
        len: usize,
        cache: &LlamaCache<TtBackend>,
    ) -> (Tensor<TtBackend, 2>, Vec<Tensor<TtBackend, 4>>) {
        self.model.chunk(tokens, start, last, len, cache)
    }

    fn step(
        &self,
        token: Tensor<TtBackend, 2, Int>,
        position: Tensor<TtBackend, 1, Int>,
        len: usize,
        cache: &LlamaCache<TtBackend>,
    ) -> (Tensor<TtBackend, 2>, Vec<Tensor<TtBackend, 4>>) {
        self.model.step(token, position, len, cache)
    }
}

/// A position-major cache (`[1, 1, max_len, kv_heads head_dim]`) takes a step's keys and values
/// as the projection's row they are: its decode steps relay nothing for the write (no `native
/// repack`, no `split row`), where the head-major cache's relay each head's row (the negative control), and its
/// generation is the head-major one's, token for token and bit for bit. The steps attend to 32
/// positions, a ragged 48 (whose operands are not whole tiles of the cache's rows) and the whole
/// 128-position cache, and a prefill of two chunks writes through the layout too.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "model workload, silicon tier: cargo xtask silicon --release --filter step199_in_place_cache_write"
)]
fn a_position_major_cache_writes_the_projection_s_row_as_it_is() {
    with_device(Config::default(), |d| {
        let config = LlamaConfig {
            hidden: 64,
            heads: 4,
            kv_heads: 2,
            head_dim: 32,
            ff: 96,
            vocab: 100,
            layers: 2,
            rope_theta: 10_000.0,
            eps: 1e-5,
            tied_head: true,
        };
        let model = Llama::<TtBackend>::new(&config, &d);
        let shapes = Shapes::new(128, &[8, 16]).with_steps(&[32, 48]);
        let prompt: Vec<i32> = (0..28).map(|i| (i * 37 + 11) % 100).collect();
        let (kv_heads, head_dim) = (config.kv_heads, config.head_dim);
        assert_eq!(
            CacheLayout::for_heads(kv_heads, head_dim),
            CacheLayout::PositionMajor { kv_heads, head_dim },
            "the layout a Llama takes"
        );
        burn_tt::set_state_in_place(true);
        // The ops that lay a row out as its heads' rows.
        let relays = ["native repack", "split row"];
        let mut runs = Vec::new();
        for layout in [
            CacheLayout::HeadMajor { kv_heads, head_dim },
            CacheLayout::PositionMajor { kv_heads, head_dim },
        ] {
            let decoder = InLayout {
                model: &model,
                layout,
            };
            let g = TracedGenerator::<_, TtBackend>::new(&decoder, &shapes, &d).unwrap();
            let mut repacks = 0;
            for (key, ops) in g.trace_ops().unwrap() {
                if key.starts_with("Step") {
                    repacks += ops
                        .iter()
                        .filter(|op| op.label == "float_scatter_nd" && relays.contains(&op.what))
                        .count();
                }
            }
            let generation = g.generate(&prompt, 26).unwrap();
            let logits: Vec<Vec<u32>> = generation.logits.iter().map(|l| bits(l)).collect();
            runs.push((repacks, logits, generation.tokens));
        }
        let (head_major, position_major) = (&runs[0], &runs[1]);
        // At least the value's row (a view of its projection's row) relaid into each layer's
        // heads' rows, at every step length.
        assert!(
            head_major.0 >= config.layers * shapes.steps.len(),
            "the negative control: {} repacks",
            head_major.0
        );
        assert_eq!(position_major.0, 0, "the write relaid");
        assert_eq!(head_major.1, position_major.1, "every step's logits");
        assert_eq!(head_major.2, position_major.2, "the generated tokens");
    });
}

/// `[n, a, b, c]` of `values(seed, ..)` on the card, computed there (no host copy kept), F32.
fn f32_state(seed: u32, dims: [usize; 4], d: &TtDevice) -> TtTensor {
    let n = dims.iter().product();
    let t = Tensor::<TtBackend, 4>::from_data(TensorData::new(values(seed, n), dims), d)
        .add_scalar(0.0);
    match t.into_primitive() {
        TensorPrimitive::Float(t) => {
            t.ensure_resident();
            t
        }
        _ => unreachable!(),
    }
}

/// BF16 bits from `seed`, every pattern but NaNs' and infinities' (ttsim packs no BF16, so a BF16
/// tensor here is uploaded as bits).
fn bf16_bits(seed: u32, n: usize) -> Vec<u16> {
    (0..n)
        .map(|i| {
            let b = ((i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed) >> 16) as u16;
            if b & 0x7f80 == 0x7f80 {
                b ^ 0x4000
            } else {
                b
            }
        })
        .collect()
}

/// `bits` as a BF16 tensor of `dims` on the card.
fn bf16_state(bits: Vec<u16>, dims: [usize; 4], d: &TtDevice) -> TtTensor {
    let mut data = TensorData::new(bits, dims);
    data.dtype = burn::tensor::DType::BF16;
    let t = Tensor::<TtBackend, 4>::from_data(data, (d, burn::tensor::DType::BF16)).to_device(d);
    match t.into_primitive() {
        TensorPrimitive::Float(t) => {
            t.ensure_resident();
            t
        }
        _ => unreachable!(),
    }
}

/// Three blocks of an F32 state of `fd` and a BF16 one of `bd` (each `[3, ..]`), written in turn
/// through `SharedStateTraces::write_state_block` and read back by a replay of a trace captured
/// over them before the writes; the refusals on the last set.
fn blocks_written(fd: [usize; 4], bd: [usize; 4], d: &TtDevice) {
    use burn::tensor::DType;
    let (fb, bb): (usize, usize) = (fd[1..].iter().product(), bd[1..].iter().product());
    let (f, b) = (f32_state(1, fd, d), bf16_state(bf16_bits(5, 3 * bb), bd, d));
    let mut set = SharedStateTraces::<usize>::new(vec![f.clone(), b.clone()]).unwrap();
    // A step that reads both states (outputs each, as F32) and writes the F32 one back
    // unchanged; the BF16 one is handed back as it is.
    let pp = position(0, d);
    let (fs, bs) = (f.clone(), b.clone());
    let out = |t: Tensor<TtBackend, 4>| match t.into_primitive() {
        TensorPrimitive::Float(t) => t,
        _ => unreachable!(),
    };
    set.capture(0, &[&pp], || {
        let f = Tensor::<TtBackend, 4>::from_primitive(TensorPrimitive::Float(fs.clone()));
        let b = Tensor::<TtBackend, 4>::from_primitive(TensorPrimitive::Float(bs.clone()));
        (
            vec![out(f.clone().mul_scalar(1.0)), out(b.cast(DType::F32))],
            vec![out(f.mul_scalar(1.0)), bs.clone()],
        )
    })
    .unwrap();
    let got = |set: &SharedStateTraces<usize>| {
        let o = set
            .get(0)
            .unwrap()
            .run(vec![InputPayload::Bits(vec![0])])
            .unwrap();
        (bits(&payload(&o, 0)), bits(&payload(&o, 1)))
    };
    // What the replays should read: block `k` of each from `seeds[k]`'s whole state.
    let expect = |seeds: [[u32; 2]; 3]| {
        let (mut ef, mut eb) = (Vec::new(), Vec::new());
        for (k, [sf, sb]) in seeds.into_iter().enumerate() {
            ef.extend_from_slice(&bits(&values(sf, 3 * fb)[k * fb..(k + 1) * fb]));
            eb.extend(
                bf16_bits(sb, 3 * bb)[k * bb..(k + 1) * bb]
                    .iter()
                    .map(|&h| u32::from(h) << 16),
            );
        }
        (ef, eb)
    };
    assert_eq!(
        got(&set),
        expect([[1, 5], [1, 5], [1, 5]]),
        "before the write"
    );

    // Block `block` of seeds' whole states, as a value of one block.
    let one = |sf: u32, sb: u32, block: usize| {
        let f =
            Tensor::<TtBackend, 4>::from_primitive(TensorPrimitive::Float(f32_state(sf, fd, d)))
                .slice(s![block..block + 1])
                .add_scalar(0.0);
        let bits = bf16_bits(sb, 3 * bb)[block * bb..(block + 1) * bb].to_vec();
        [out(f), bf16_state(bits, [1, bd[1], bd[2], bd[3]], d)]
    };
    set.write_state_block(1, &one(7, 9, 1)).unwrap();
    assert_eq!(
        got(&set),
        expect([[1, 5], [7, 9], [1, 5]]),
        "block 1 written"
    );

    // The negative control: block 2 is another block.
    set.write_state_block(2, &one(11, 13, 2)).unwrap();
    assert_eq!(
        got(&set),
        expect([[1, 5], [7, 9], [11, 13]]),
        "block 2 written"
    );
    assert_ne!(
        got(&set),
        expect([[1, 5], [7, 9], [1, 5]]),
        "a write to block 2 must show"
    );

    // Each block read back over other values, the state left as it was; a block that is not whole tile
    // rows is refused.
    if (fd[1] * fd[2]) % 32 == 0 {
        for (block, seeds) in [(1, [7, 9]), (2, [11, 13]), (0, [1, 5])] {
            let to = one(15, 17, 0);
            set.read_state_block(block, &to).unwrap();
            let read = to.map(|t| {
                let t = Tensor::<TtBackend, 4>::from_primitive(TensorPrimitive::Float(t));
                bits(&t.cast(DType::F32).into_data().to_vec::<f32>().unwrap())
            });
            let want = one(seeds[0], seeds[1], block).map(|t| {
                let t = Tensor::<TtBackend, 4>::from_primitive(TensorPrimitive::Float(t));
                bits(&t.cast(DType::F32).into_data().to_vec::<f32>().unwrap())
            });
            assert_eq!(read, want, "block {block} read back");
        }
        assert_eq!(got(&set), expect([[1, 5], [7, 9], [11, 13]]), "after reads");
    } else {
        assert!(set.read_state_block(1, &one(15, 17, 0)).is_err(), "a part");
    }

    // Refusals, each leaving the state as it was.
    let [vf, vb] = one(15, 17, 0);
    assert!(
        set.write_state_block(3, &[vf.clone(), vb.clone()]).is_err(),
        "block 3 of 3"
    );
    assert!(
        set.write_state_block(0, std::slice::from_ref(&vf)).is_err(),
        "one value for two"
    );
    assert!(
        set.write_state_block(0, &[vb.clone(), vf.clone()]).is_err(),
        "swapped"
    );
    let narrow = bf16_state(bf16_bits(19, fb), [1, fd[1], fd[2], fd[3]], d);
    assert!(
        set.write_state_block(0, &[narrow, vb]).is_err(),
        "another dtype"
    );
    assert_eq!(
        got(&set),
        expect([[1, 5], [7, 9], [11, 13]]),
        "after the refusals"
    );
}

/// A batch's sequence put in its slot (`SharedStateTraces::write_state_block`, W3's batched
/// prefill): block `index` of each state tensor along its first dimension is overwritten on the
/// card, and every other block is kept. Checked on an F32 state and a BF16 one (the performance
/// contract's cache), each read back by a replay of a trace captured over them before the write,
/// for blocks of whole tile rows (a tile copy into a row view) and of 8 rows (the in-place row
/// scatter):
/// - **the block lands:** block 1 is the values, blocks 0 and 2 the state's own, bit for bit;
/// - **another block is another block** (the negative control): a second write, to block 2,
///   changes block 2 alone, so a write to the wrong slot would be caught;
/// - **refused by name:** a block past the state, values too few, swapped or of another dtype.
///
/// Watched failing: with the tile copy's view, and with the row scatter's rows, at block 0 whatever
/// the index ("block 1 written").
#[test]
fn a_block_of_the_state_is_written_and_the_others_kept() {
    with_device(Config::default(), |d| {
        blocks_written([3, HEADS, LEN, DIM], [3, 2, LEN, 64], &d);
        blocks_written([3, 1, 8, DIM], [3, 1, 8, 64], &d);
    });
}

/// Several prompts' chunks written at once (W3, `FixedCache::chunk_write_within` over a batched
/// cache): `SEQS` sequences' `c` rows each, every one from one start, each into its own block of
/// one position-major state tensor, in place in a capture and on replays at other starts. Each
/// block's rows `start..start + c` are its sequence's values and every other row is kept, bit for
/// bit against the host, for a chunk of whole tile rows (64, the scatter's tile records) and one of
/// 8 rows. The negative control: the host's state with two sequences' rows in each other's blocks
/// differs, so a write to the wrong block is caught.
#[test]
fn a_batch_s_chunks_write_each_sequence_s_block_in_place() {
    use tt_models::kv_cache::FixedCache;
    const SEQS: usize = 3;
    const MAX_LEN: usize = 128;
    const KV: usize = 2;
    const W: usize = KV * DIM;
    with_device(Config::default(), |d| {
        for (c, starts) in [(64usize, [0usize, 64, 32]), (8, [0, 8, 120])] {
            let layout = CacheLayout::PositionMajor {
                kv_heads: KV,
                head_dim: DIM,
            };
            let mut cache = FixedCache::<TtBackend>::zeros_batched_in(
                1,
                layout,
                MAX_LEN,
                SEQS,
                burn::tensor::DType::F32,
                &d,
            );
            let initial = values(3, SEQS * MAX_LEN * W);
            let state = float4(
                Tensor::<TtBackend, 1>::from_data(
                    TensorData::new(initial.clone(), [initial.len()]),
                    &d,
                )
                .reshape([SEQS, 1, MAX_LEN, W])
                .add_scalar(0.0),
            );
            state.ensure_resident();
            cache.set_state(vec![tensor4(&state), tensor4(&state).mul_scalar(1.0)]);
            let k = cache.state()[0].clone();
            let mut set = SharedStateTraces::<usize>::new(vec![float4(k.clone())]).unwrap();
            let base = values(4, SEQS * KV * c * DIM);
            let sp = position(starts[0] as i32, &d);
            let p = sp.clone();
            let first = set
                .capture(0, &[&sp], || {
                    let start = Tensor::<TtBackend, 1, Int>::from_primitive(p.clone());
                    let (write, _) = cache.chunk_write_within(start.clone(), c, MAX_LEN);
                    // Sequence `b`'s new keys, head-major as a layer makes them, from the start
                    // so each replay writes other values.
                    let new = Tensor::<TtBackend, 1>::from_data(
                        TensorData::new(base.clone(), [base.len()]),
                        &d,
                    )
                    .reshape([SEQS, KV, c, DIM])
                        + start
                            .float()
                            .reshape([1, 1, 1, 1])
                            .expand([SEQS, KV, c, DIM]);
                    let written = write.write(k.clone(), new);
                    (
                        vec![float4(written.clone().mul_scalar(1.0))],
                        vec![float4(written)],
                    )
                })
                .unwrap();
            // The host's state: sequence `b`'s row `i`, head `h` at its block's `start + i`.
            let mut host = initial.clone();
            let write = |host: &mut [f32], start: usize, swap: bool| {
                for b in 0..SEQS {
                    let to = match (swap, b) {
                        (true, 0) => 1,
                        (true, 1) => 0,
                        _ => b,
                    };
                    for h in 0..KV {
                        for i in 0..c {
                            for x in 0..DIM {
                                host[(to * MAX_LEN + start + i) * W + h * DIM + x] =
                                    base[((b * KV + h) * c + i) * DIM + x] + start as f32;
                            }
                        }
                    }
                }
            };
            write(&mut host, starts[0], false);
            let mut swapped = initial.clone();
            write(&mut swapped, starts[0], true);
            let got = payload(&first, 0);
            assert_eq!(bits(&got), bits(&host), "chunks of {c} at {}", starts[0]);
            assert_ne!(bits(&got), bits(&swapped), "chunks of {c}: the control");
            for &start in &starts[1..] {
                let out = set
                    .get(0)
                    .unwrap()
                    .run(vec![InputPayload::Bits(vec![start as u32])])
                    .unwrap();
                write(&mut host, start, false);
                assert_eq!(
                    bits(&payload(&out, 0)),
                    bits(&host),
                    "chunks of {c} at {start}"
                );
            }
            let ops = whats(&set);
            assert!(
                !ops.iter()
                    .any(|w| *w == "copy list" || *w == "copy_into list"),
                "chunks of {c}: the write copies the state: {ops:?}"
            );
        }
    });
}

fn float4(t: Tensor<TtBackend, 4>) -> TtTensor {
    match t.into_primitive() {
        TensorPrimitive::Float(t) => t,
        _ => unreachable!(),
    }
}

fn tensor4(t: &TtTensor) -> Tensor<TtBackend, 4> {
    Tensor::from_primitive(TensorPrimitive::Float(t.clone()))
}
