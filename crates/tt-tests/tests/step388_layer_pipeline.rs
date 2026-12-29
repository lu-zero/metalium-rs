//! A layer pipeline's two parts on a mesh pair (`docs/guide/multi-card.md`): the one-way hop of a
//! stage's results to the next stage's card (`burn_tt::mesh_pair::send_into`), and a slot, each card
//! replaying its own trace of its own chunk at once (`run_slot`), in the order
//! `tt_models::pipeline::Schedule` gives.
//!
//! Claims: the hop is a copy, either way, of several tensors, into buffers that exist; chunks sent
//! through two stages on two cards, overlapped, leave every output and both stages' states bit for
//! bit as the stages run one after the other on one card.
//!
//! A request's sampler on a pipeline (`TracedPipeline::prefill_token_with`, `decode_token_with`) chooses,
//! on the last stage's card, burn-flex's token from the same logits and the same noise, the choices
//! captured after each trace and run eagerly alike.
//!
//! A prompt that goes on from the last one (`TracedPipeline::prefill_on`, `TracedGenerator::prefill_on`),
//! over a decoder whose state every token moves, leaves the state and gives the logits the whole of it
//! read from 0 does, bit for bit, whatever was decoded in between.
//!
//! A build put back from the snapshot an earlier process kept of it (`burn_tt::snapshot`) decodes as that
//! build and as one made anew, bit for bit, greedily and with a sampler whose choices are captured after it;
//! and it makes none of the build's captures. One made of other weights, with another knob, or with one tile more on
//! the card before it, finds the snapshot of no use, builds, and is right too.
//!
//! Negative controls: a hop into the buffers in another order, a hop left out, and two chunks'
//! slots exchanged each give other bits; other noise gives other tokens.

use burn::tensor::{FloatDType, Tensor, TensorData, TensorPrimitive};
use burn_tt::mesh_group::GroupStateTraces;
use burn_tt::mesh_pair::{run_slot, send_into, Slot};
use burn_tt::snapshot::{self, Identity};
use burn_tt::{InputPayload, OutputPayload, SharedStateTraces, TtBackend, TtDevice, TtTensor};
use tt_models::generate::{
    choose, gumbel_tensor, Draws, FixedShapeCache, FixedShapeDecoder, GenerateError, Sampler,
    Shapes, TracedGenerator,
};
use tt_models::kv_cache::{CacheLayout, FixedCache, FixedWrite};
use tt_models::pipeline::{Enter, Prompted, Schedule, StagedDecoder, TracedPipeline};
use tt_tests::burn_device::{with_device, with_mesh_pair, Config};

type T2 = Tensor<TtBackend, 2>;

fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn on(v: &[f32], shape: [usize; 2], d: &TtDevice) -> T2 {
    Tensor::from_data(TensorData::new(v.to_vec(), shape), d).to_device(d)
}

fn native(t: T2) -> TtTensor {
    t.into_primitive().tensor()
}

/// What the card holds: a tensor made from host values would read back those.
fn bits(t: TtTensor) -> Vec<u32> {
    word(&t.download_device().to_vec::<f32>().unwrap())
}

fn word(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn a_hop_copies_each_tensor_into_the_other_cards_buffers() {
    with_mesh_pair(Config::default(), |d| {
        let shape = [33, 130];
        let n = shape[0] * shape[1];
        for from in 0..2 {
            let v = [0, 1].map(|i| values(n, 10 * from as u64 + i));
            let sent: Vec<_> = v.iter().map(|v| native(on(v, shape, &d[from]))).collect();
            let zeros = vec![0.0; n];
            let into: Vec<_> = (0..2)
                .map(|_| native(on(&zeros, shape, &d[1 - from])))
                .collect();
            send_into(&sent, &into).unwrap_or_else(|e| panic!("from card {from}: {e}"));
            for i in 0..2 {
                assert_eq!(
                    bits(into[i].clone()),
                    word(&v[i]),
                    "from {from}, tensor {i}"
                );
                assert_eq!(
                    bits(sent[i].clone()),
                    word(&v[i]),
                    "the source is unchanged"
                );
            }
            // The control: into the buffers in the other order.
            let swapped = [into[1].clone(), into[0].clone()];
            send_into(&sent, &swapped).unwrap();
            assert_ne!(bits(into[0].clone()), word(&v[0]));
            assert_eq!(bits(into[0].clone()), word(&v[1]));
        }
        // Refused by name: one card to itself, and lists of two lengths.
        let t = native(on(&values(n, 1), shape, &d[0]));
        let u = native(on(&values(n, 2), shape, &d[1]));
        assert!(send_into(std::slice::from_ref(&t), std::slice::from_ref(&t)).is_err());
        assert!(send_into(&[t.clone(), t], &[u]).is_err());
    });
}

/// A group's trace reads a BF16 output widened to F32, as one card's trace does: every value here is
/// a BF16 one, so it comes back exactly.
#[test]
#[cfg_attr(
    not(feature = "silicon"),
    ignore = "ttsim refuses a BF16 result (docs/learnings/ttsim-divergence.md, row 117)"
)]
fn a_group_s_bf16_output_is_read_as_f32() {
    with_mesh_pair(Config::default(), |d| {
        let zeros = vec![0.0; CHUNK[0] * CHUNK[1]];
        let one = |d: &TtDevice| [native(on(&zeros, CHUNK, d))];
        let (x, state): (Vec<_>, Vec<_>) = d.iter().map(|d| (one(d), one(d).to_vec())).unzip();
        let mut set = GroupStateTraces::new(d, state.clone()).unwrap();
        let of = |t: &TtTensor| T2::from_primitive(TensorPrimitive::Float(t.clone()));
        let half = |t: &TtTensor| native(of(t).mul_scalar(0.5).cast(FloatDType::BF16));
        let step = || {
            let outs: Vec<_> = x.iter().map(|x| vec![half(&x[0])]).collect();
            (outs, state.clone())
        };
        set.capture(0, &x, step).unwrap();
        let v = |c: usize| (0..zeros.len()).map(move |i| ((i + c) % 64) as f32);
        let inputs = (0..2).map(|c| vec![InputPayload::F32(v(c).collect())]);
        let run = set.get(0).unwrap().run(inputs).unwrap();
        for (c, run) in run.runs.iter().enumerate() {
            let want: Vec<f32> = v(c).map(|x| x * 0.5).collect();
            assert_eq!(run.outputs[0].as_f32().unwrap(), &want[..], "card {c}");
        }
    });
}

const CHUNK: [usize; 2] = [32, 64];

/// A stage: its result, and the state the next chunk reads. Neither stage commutes with a change of
/// the chunks' order.
fn stage(s: usize, x: T2, w: T2, state: T2) -> (T2, T2) {
    let y = match s {
        0 => x.clone().matmul(w) + state.clone(),
        _ => (x.clone() * state.clone()).matmul(w) + x.clone(),
    };
    (y, state.mul_scalar(0.5) + x)
}

/// What to do wrong.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Fault {
    None,
    /// The hop after chunk 1's first stage left out.
    NoHop,
    /// Chunks 1 and 2 of the first stage in each other's slots.
    Swapped,
}

/// Each chunk's output, then both stages' states, with the chunks overlapped on two cards.
fn overlapped(d: [TtDevice; 2], chunks: &[Vec<f32>], fault: Fault) -> Vec<Vec<u32>> {
    let [m, n] = CHUNK;
    let inputs = [0, 1].map(|c| on(&vec![0.0; m * n], CHUNK, &d[c]));
    let weights = [0, 1].map(|c| on(&values(n * n, 70 + c as u64), [n, n], &d[c]));
    let states = [0, 1].map(|c| on(&values(m * n, 80 + c as u64), CHUNK, &d[c]));
    let mut sets: Vec<SharedStateTraces<usize>> = Vec::new();
    for c in 0..2 {
        let mut set = SharedStateTraces::new(vec![native(states[c].clone())]).unwrap();
        let (x, w, s) = (inputs[c].clone(), weights[c].clone(), states[c].clone());
        let input = native(inputs[c].clone());
        set.capture(0, &[&input], || {
            let (y, new) = stage(c, x.clone(), w.clone(), s.clone());
            (vec![native(y)], vec![native(new)])
        })
        .unwrap_or_else(|e| panic!("stage {c}'s capture: {e}"));
        sets.push(set);
    }
    // The captures ran each stage once: the states as they began.
    let fresh = [0, 1].map(|c| native(on(&values(m * n, 80 + c as u64), CHUNK, &d[1 - c])));
    for c in 0..2 {
        send_into(
            std::slice::from_ref(&fresh[c]),
            std::slice::from_ref(&native(states[c].clone())),
        )
        .unwrap();
    }
    let traces = [0, 1].map(|c| sets[c].get(0).unwrap());
    let handed = [traces[0].output_tensor(0).unwrap()];
    let taken = [native(inputs[1].clone())];
    let plan = Schedule::new(&[0, 1], chunks.len());
    plan.check(chunks.len()).unwrap();
    let mut out = vec![Vec::new(); chunks.len()];
    for slot in &plan.slots {
        let first = slot[0].map(|v| match (fault, v.chunk) {
            (Fault::Swapped, 1) => 2,
            (Fault::Swapped, 2) => 1,
            (_, c) => c,
        });
        let runs = run_slot(
            d,
            [
                first.map(|c| Slot {
                    trace: traces[0],
                    inputs: vec![Some(InputPayload::F32(chunks[c].clone()))],
                    outputs: &[],
                }),
                slot[1].map(|_| Slot {
                    trace: traces[1],
                    inputs: vec![None],
                    outputs: &[0],
                }),
            ],
        )
        .unwrap();
        assert_eq!(
            [0, 1].map(|c| runs[c].is_some()),
            [0, 1].map(|c| slot[c].is_some())
        );
        if let (Some(v), Some(run)) = (slot[1], &runs[1]) {
            let [OutputPayload::F32(y)] = &run.outputs[..] else {
                panic!("one F32 output: {run:?}");
            };
            out[v.chunk] = word(y);
        }
        if slot[0].is_some_and(|v| !(fault == Fault::NoHop && v.chunk == 1)) {
            send_into(&handed, &taken).unwrap();
        }
    }
    out.extend(states.map(|s| bits(native(s))));
    out
}

#[test]
fn overlapped_stages_are_the_stages_in_turn_bit_for_bit() {
    with_mesh_pair(Config::default(), |d| {
        let [m, n] = CHUNK;
        let chunks: Vec<Vec<f32>> = (0..4).map(|i| values(m * n, 30 + i)).collect();
        // Both stages on card 0, one chunk after the other, eagerly.
        let w = [0, 1].map(|c| on(&values(n * n, 70 + c as u64), [n, n], &d[0]));
        let mut states = [0, 1].map(|c| on(&values(m * n, 80 + c as u64), CHUNK, &d[0]));
        let mut want = Vec::new();
        for v in &chunks {
            let mut x = on(v, CHUNK, &d[0]);
            for s in 0..2 {
                let (y, new) = stage(s, x, w[s].clone(), states[s].clone());
                x = y;
                states[s] = new;
            }
            want.push(bits(native(x)));
        }
        want.extend(states.map(|s| bits(native(s))));

        assert!(overlapped(d, &chunks, Fault::None) == want, "overlapped");
        for fault in [Fault::NoHop, Fault::Swapped] {
            let got = overlapped(d, &chunks, fault);
            assert!(got != want, "{fault:?} computes the same");
            assert!(
                got[0] == want[0],
                "{fault:?}: chunk 0 comes before the fault"
            );
        }
    });
}

/// A decoder of two stages whose logits follow from its last token alone, so that a pass can be asked
/// for its logits and for its token: an embedding, then a head. Its cache is carried and never read.
struct Toy {
    s: usize,
    /// `[VOCAB, WIDTH]` or `[WIDTH, VOCAB]`.
    w: T2,
}

const VOCAB: usize = 64;
const WIDTH: usize = 32;

type Ids<const D: usize> = Tensor<TtBackend, D, burn::tensor::Int>;
type Out = (T2, Vec<Tensor<TtBackend, 4>>);

struct ToyCache(usize, Vec<Tensor<TtBackend, 4>>);

impl FixedShapeCache<TtBackend> for ToyCache {
    fn max_len(&self) -> usize {
        self.0
    }
    fn state(&self) -> Vec<Tensor<TtBackend, 4>> {
        self.1.clone()
    }
    fn set_state(&mut self, state: Vec<Tensor<TtBackend, 4>>) {
        self.1 = state;
    }
    fn running(&self) -> Vec<usize> {
        (0..self.1.len()).collect()
    }
}

impl Toy {
    fn pass(&self, enter: Enter<TtBackend>, last: Option<Ids<1>>, cache: &ToyCache) -> Out {
        let y = match enter {
            Enter::Tokens(t) => {
                let n = t.dims()[1];
                self.w.clone().select(0, t.reshape([n]))
            }
            Enter::Streams(x) => {
                let x = match last {
                    Some(last) => x.select(0, last),
                    None => x,
                };
                x.matmul(self.w.clone())
            }
        };
        let state = cache.1.iter().map(|t| t.clone().mul_scalar(1.0));
        (y, state.collect())
    }
}

impl FixedShapeDecoder<TtBackend> for Toy {
    type Cache = ToyCache;

    fn snapshot_identity(&self) -> Option<burn_tt::snapshot::Identity> {
        None
    }

    fn new_cache(&self, max_len: usize, d: &TtDevice) -> ToyCache {
        let t = Tensor::<TtBackend, 4>::zeros([1, 1, 32, 32], d).to_device(d);
        ToyCache(max_len, vec![t.mul_scalar(1.0)])
    }
    fn chunk(&self, _: Ids<2>, _: Ids<1>, _: Ids<1>, _: usize, _: &ToyCache) -> Out {
        unreachable!("a stage")
    }
    fn step(&self, _: Ids<2>, _: Ids<1>, _: usize, _: &ToyCache) -> Out {
        unreachable!("a stage")
    }
}

impl StagedDecoder<TtBackend> for Toy {
    fn ends(&self) -> [bool; 2] {
        [self.s == 0, self.s == 1]
    }
    fn width(&self) -> usize {
        WIDTH
    }
    fn chunk_from(
        &self,
        enter: Enter<TtBackend>,
        _: Ids<1>,
        last: Ids<1>,
        _: Option<Tensor<TtBackend, 3>>,
        _: usize,
        cache: &ToyCache,
    ) -> Out {
        self.pass(enter, Some(last), cache)
    }
    fn step_from(
        &self,
        enter: Enter<TtBackend>,
        _: Ids<1>,
        _: Option<Tensor<TtBackend, 3>>,
        _: usize,
        cache: &ToyCache,
    ) -> Out {
        self.pass(enter, None, cache)
    }
}

#[test]
fn a_pipeline_samples_burn_flex_s_tokens_on_its_last_card() {
    use burn_flex::{Flex, FlexDevice};
    with_mesh_pair(Config::default(), |d| {
        let shapes = [[VOCAB, WIDTH], [WIDTH, VOCAB]];
        let stages = [0, 1].map(|s| Toy {
            s,
            w: on(&values(VOCAB * WIDTH, 90 + s as u64), shapes[s], &d[s]),
        });
        let shapes = Shapes::new(16, &[4, 8]).with_prefixes(&[]).with_steps(&[]);
        let g = TracedPipeline::<_, TtBackend>::new([&stages[0], &stages[1]], &shapes, d).unwrap();

        let flex = |logits: Vec<f32>, sampler: &Sampler, draws: &mut Draws| {
            let at = FlexDevice;
            let noise = gumbel_tensor::<Flex>(draws, VOCAB, sampler, &at);
            let x = Tensor::<Flex, 2>::from_data(TensorData::new(logits, [1, VOCAB]), &at);
            let t = choose(x, sampler, Some(noise)).into_data().convert::<i32>();
            t.to_vec::<i32>().unwrap()[0]
        };
        // A padded chunk, a whole one, and two chunks of two sizes.
        let prompts: [Vec<i32>; 3] = [vec![5, 9, 61], (20..28).collect(), (3..14).collect()];
        let run = |sampler: &Sampler, seed: u64, check: bool| -> Vec<i32> {
            let mut all = Vec::new();
            for p in &prompts {
                let (mut draws, mut same) = (Draws::new(seed), Draws::new(seed));
                let mut next = g.prefill_token_with(p, sampler, &mut draws).unwrap();
                if check {
                    let want = flex(g.prefill(p).unwrap(), sampler, &mut same);
                    assert_eq!(next, want, "{sampler:?}, after {} tokens", p.len());
                }
                all.push(next);
                for at in p.len()..p.len() + 2 {
                    let fed = next;
                    next = g.decode_token_with(fed, at, sampler, &mut draws).unwrap();
                    if check {
                        let want = flex(g.decode(fed, at).unwrap(), sampler, &mut same);
                        assert_eq!(next, want, "{sampler:?}, position {at}");
                    }
                    all.push(next);
                }
            }
            all
        };
        for (top_k, top_p) in [(None, None), (Some(20), Some(0.95)), (Some(1), None)] {
            let sampler = Sampler::Sample {
                temperature: 1.5,
                top_k,
                top_p,
                seed: 0,
            };
            let captured = run(&sampler, 11, true);
            g.set_sampler_capture(false);
            let eager = run(&sampler, 11, false);
            g.set_sampler_capture(true);
            assert_eq!(captured, eager, "{sampler:?}: captured against eager");
            if top_k == Some(1) {
                let greedy = run(&Sampler::Greedy, 0, false);
                assert_eq!(captured, greedy, "the one most likely token");
            } else {
                let other = run(&sampler, 12, false);
                assert_ne!(captured, other, "{sampler:?}: other noise, the same tokens");
            }
        }
        // Three pairs of cut-offs after each of three traces, none refused.
        assert_eq!(g.sampler_traces(), (9, 0));
        let nothing = Sampler::Sample {
            temperature: 1.0,
            top_k: Some(0),
            top_p: None,
            seed: 0,
        };
        let refused = g.prefill_token_with(&prompts[0], &nothing, &mut Draws::new(1));
        assert!(refused.is_err(), "a sampler that chooses nothing");
    });
}

/// A decoder with a recurrence: a chunk halves the state and adds its tokens' rows, a step its one,
/// and the logits are of the state. The whole of it (`s` `None`) or one of two stages, each with a
/// recurrence of its own.
struct Running {
    /// What its table was made of.
    seed: u64,
    s: Option<usize>,
    table: T2,
    head: T2,
}

impl Running {
    fn new(s: Option<usize>, d: &TtDevice) -> Self {
        Self::of(95, s, d)
    }

    fn of(seed: u64, s: Option<usize>, d: &TtDevice) -> Self {
        Self {
            seed,
            s,
            table: on(&values(VOCAB * WIDTH, seed), [VOCAB, WIDTH], d),
            head: on(&values(VOCAB * WIDTH, 96), [WIDTH, VOCAB], d),
        }
    }

    fn enter(&self, enter: Enter<TtBackend>) -> T2 {
        match enter {
            Enter::Tokens(t) => {
                let n = t.dims()[1];
                self.table.clone().select(0, t.reshape([n]))
            }
            Enter::Streams(x) => x,
        }
    }

    /// The rows after the state, and the state: `at` a chunk's start and last row.
    fn recur(x: T2, at: Option<[Ids<1>; 2]>, state: Tensor<TtBackend, 4>) -> Out {
        let [n, _] = x.dims();
        let state = state.reshape([1, WIDTH]);
        let (state, rows) = match at {
            None => (state, x.clone()),
            Some([start, last]) => {
                let fresh = start.equal_elem(0).reshape([1, 1]).expand([1, WIDTH]);
                let row = Ids::<1>::arange(0..n as i64, &x.device());
                let past = row.greater(last.expand([n])).reshape([n, 1]);
                let rows = x.clone().mask_fill(past.expand([n, WIDTH]), 0.0);
                (state.mask_fill(fresh, 0.0), rows.sum_dim(0))
            }
        };
        let state = state.mul_scalar(0.5) + rows;
        let y = x + state.clone().expand([n, WIDTH]);
        (y, vec![state.reshape([1, 1, 1, WIDTH])])
    }

    fn pass(&self, x: Enter<TtBackend>, at: Option<[Ids<1>; 2]>, cache: &ToyCache) -> Out {
        let last = at.as_ref().map(|[_, last]| last.clone());
        let mut y = self.enter(x);
        let mut new = Vec::new();
        for state in &cache.1 {
            let (out, state) = Self::recur(y, at.clone(), state.clone());
            y = out;
            new.extend(state);
        }
        if self.s != Some(0) {
            let y_last = match last {
                Some(last) => y.select(0, last),
                None => y,
            };
            y = y_last.matmul(self.head.clone());
        }
        (y, new)
    }
}

impl FixedShapeDecoder<TtBackend> for Running {
    type Cache = ToyCache;

    fn snapshot_identity(&self) -> Option<burn_tt::snapshot::Identity> {
        None
    }

    fn new_cache(&self, max_len: usize, d: &TtDevice) -> ToyCache {
        let state = || Tensor::<TtBackend, 4>::zeros([1, 1, 1, WIDTH], d).to_device(d);
        let n = if self.s.is_some() { 1 } else { 2 };
        ToyCache(max_len, (0..n).map(|_| state().mul_scalar(1.0)).collect())
    }
    fn chunk(&self, t: Ids<2>, start: Ids<1>, last: Ids<1>, _: usize, cache: &ToyCache) -> Out {
        self.pass(Enter::Tokens(t), Some([start, last]), cache)
    }
    fn step(&self, t: Ids<2>, _: Ids<1>, _: usize, cache: &ToyCache) -> Out {
        self.pass(Enter::Tokens(t), None, cache)
    }
}

impl StagedDecoder<TtBackend> for Running {
    fn ends(&self) -> [bool; 2] {
        [self.s == Some(0), self.s == Some(1)]
    }
    fn width(&self) -> usize {
        WIDTH
    }
    fn chunk_from(
        &self,
        enter: Enter<TtBackend>,
        start: Ids<1>,
        last: Ids<1>,
        _: Option<Tensor<TtBackend, 3>>,
        _: usize,
        cache: &ToyCache,
    ) -> Out {
        self.pass(enter, Some([start, last]), cache)
    }
    fn step_from(
        &self,
        enter: Enter<TtBackend>,
        _: Ids<1>,
        _: Option<Tensor<TtBackend, 3>>,
        _: usize,
        cache: &ToyCache,
    ) -> Out {
        self.pass(enter, None, cache)
    }
}

/// The two generators, as the test drives them.
trait Reads {
    fn keep(&self, bytes: u64) -> usize;
    fn keep_on_host(&self, bytes: u64) -> usize;
    fn recalls(&self, prompt: &[i32]) -> usize;
    fn recall(&self, prompt: &[i32]) -> usize;
    fn whole(&self, prompt: &[i32]) -> Vec<f32>;
    fn on(&self, tokens: &[i32], start: usize) -> Result<Option<i32>, GenerateError>;
    fn from(&self, common: usize) -> usize;
    fn fed(&self, token: i32, position: usize) -> Vec<f32>;
    /// Six tokens sampled after `prompt`, by choices captured on the card.
    fn sampled(&self, prompt: &[i32]) -> Vec<i32>;
}

macro_rules! reads {
    ($g:ident, $m:ident) => {
        impl Reads for $g<'_, $m, TtBackend> {
            fn keep(&self, bytes: u64) -> usize {
                self.keep_sequences(bytes).unwrap()
            }
            fn keep_on_host(&self, bytes: u64) -> usize {
                $g::keep_on_host(self, bytes).unwrap()
            }
            fn recalls(&self, prompt: &[i32]) -> usize {
                $g::recalls(self, prompt, prompt.len() - 1)
            }
            fn recall(&self, prompt: &[i32]) -> usize {
                $g::recall(self, prompt, prompt.len() - 1).unwrap()
            }
            fn whole(&self, prompt: &[i32]) -> Vec<f32> {
                self.prefill(prompt).unwrap()
            }
            fn on(&self, tokens: &[i32], start: usize) -> Result<Option<i32>, GenerateError> {
                self.prefill_on(tokens, start, Some((&Sampler::Greedy, &mut Draws::new(0))))
            }
            fn from(&self, common: usize) -> usize {
                self.resumes(common)
            }
            fn fed(&self, token: i32, position: usize) -> Vec<f32> {
                self.decode(token, position).unwrap()
            }
            fn sampled(&self, prompt: &[i32]) -> Vec<i32> {
                let sampler = Sampler::Sample {
                    temperature: 1.5,
                    top_k: Some(20),
                    top_p: Some(0.95),
                    seed: 0,
                };
                let mut draws = Draws::new(11);
                let mut out = vec![self
                    .prefill_token_with(prompt, &sampler, &mut draws)
                    .unwrap()];
                for at in prompt.len()..prompt.len() + 5 {
                    let next = self.decode_token_with(out[out.len() - 1], at, &sampler, &mut draws);
                    out.push(next.unwrap());
                }
                assert!(
                    self.sampler_traces().0 > 0,
                    "choices captured after the build"
                );
                out
            }
        }
    };
}
reads!(TracedPipeline, Running);
reads!(TracedGenerator, Running);
reads!(TracedPipeline, Attending);
reads!(TracedGenerator, Attending);

/// Chunks of 4 and 8 over 64 positions.
fn goes_on_as_the_whole_prompt(g: &dyn Reads) {
    let greedy = |l: &[f32]| (0..VOCAB).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap() as i32;
    let ids = |n: usize, seed: usize| -> Vec<i32> {
        (0..n)
            .map(|i| ((i * i * 7 + i * 3 + seed) % VOCAB) as i32)
            .collect()
    };
    let first = ids(19, 1);
    // The next turn: the prompt, three tokens of a reply, and a message of six.
    let second = [&first[..], &[4, 40, 17], &ids(6, 5)].concat();
    let third = [&second[..], &ids(9, 30)].concat();
    // What each prompt read from 0 gives, and a step after it, which reads the state left.
    let alone = |p: &[i32]| {
        let logits = g.whole(p);
        (greedy(&logits), word(&g.fed(33, p.len())))
    };
    let want = [&second, &third].map(|p| alone(p));
    // The control: the same new tokens after another beginning.
    let other = [&ids(16, 2)[..], &second[16..]].concat();
    assert_ne!(
        alone(&other).1,
        want[0].1,
        "the state holds nothing of the first 16"
    );

    g.whole(&first);
    assert_eq!([7, 8, 15, 16, 19].map(|n| g.from(n)), [0, 8, 8, 16, 16]);
    for (i, &t) in second[19..22].iter().enumerate() {
        g.fed(t, 19 + i);
    }
    let start = g.from(19);
    assert_eq!(g.on(&second[start..], start).unwrap(), Some(want[0].0));
    assert_eq!(word(&g.fed(33, second.len())), want[0].1, "the second turn");
    // Now the boundaries at 16 and 24 are kept, and the one at 8 is not.
    assert_eq!([15, 16, 28].map(|n| g.from(n)), [0, 16, 24]);
    assert!(g.on(&third[8..], 8).is_err(), "a state that is not kept");
    // In two calls, the second from where the first ended.
    let start = g.from(28);
    g.on(&third[start..32], start).unwrap();
    assert_eq!(g.on(&third[32..], 32).unwrap(), Some(want[1].0));
    assert_eq!(word(&g.fed(33, third.len())), want[1].1, "the third turn");
    // A prompt from 0 forgets them all but its own.
    g.whole(&first[..5]);
    assert_eq!(g.from(5), 0);
}

fn resume_shapes() -> Shapes {
    Shapes::new(64, &[4, 8]).with_prefixes(&[]).with_steps(&[])
}

#[test]
fn a_pipeline_s_prompt_goes_on_from_the_last_one_bit_for_bit() {
    with_mesh_pair(Config::default(), |d| {
        let m = [0, 1].map(|s| Running::new(Some(s), &d[s]));
        let g = TracedPipeline::<_, TtBackend>::new([&m[0], &m[1]], &resume_shapes(), d).unwrap();
        goes_on_as_the_whole_prompt(&g);
    });
}

#[test]
fn a_generator_s_prompt_goes_on_from_the_last_one_bit_for_bit() {
    with_device(Config::default(), |d| {
        let m = Running::new(None, &d);
        let g = TracedGenerator::<_, TtBackend>::new(&m, &resume_shapes(), &d).unwrap();
        goes_on_as_the_whole_prompt(&g);
    });
}

/// [`Running`]'s recurrence after a sum over every position so far, read from a cache of a row a
/// position: the two kinds of state a hybrid model has. Its caches lie either way
/// ([`CacheLayout`]), a stage each.
struct Attending(Running);

struct Both(FixedCache<TtBackend>, ToyCache);

impl FixedShapeCache<TtBackend> for Both {
    fn max_len(&self) -> usize {
        self.0.max_len()
    }
    fn state(&self) -> Vec<Tensor<TtBackend, 4>> {
        [self.0.state(), self.1.state()].concat()
    }
    fn set_state(&mut self, mut state: Vec<Tensor<TtBackend, 4>>) {
        self.1.set_state(state.split_off(self.0.state().len()));
        self.0.set_state(state);
    }
    fn running(&self) -> Vec<usize> {
        let rows = self.0.state().len();
        self.1.running().iter().map(|i| rows + i).collect()
    }
}

impl Attending {
    fn pass(
        &self,
        x: Enter<TtBackend>,
        (write, at): (FixedWrite<TtBackend>, Option<[Ids<1>; 2]>),
        cache: &Both,
    ) -> Out {
        let x = self.0.enter(x);
        let [n, _] = x.dims();
        let (kv, d) = write.layout().heads();
        let new = x.clone().reshape([1, n, kv, d]).swap_dims(1, 2);
        let (k, v) = cache.0.layer(0);
        let k = write.write(k, new.clone());
        let v = write.write(v, new.mul_scalar(0.5));
        let sees = write.later().bool_not().float();
        let read = sees
            .clone()
            .expand([1, kv, n, sees.dims()[3]])
            .matmul(write.attended(k.clone()) + write.attended(v.clone()));
        let y = x + read.swap_dims(1, 2).reshape([n, WIDTH]).mul_scalar(0.125);
        let (y, running) = self.0.pass(Enter::Streams(y), at, &cache.1);
        (y, [vec![k, v], running].concat())
    }
}

impl FixedShapeDecoder<TtBackend> for Attending {
    type Cache = Both;

    fn snapshot_identity(&self) -> Option<Identity> {
        Some(Identity {
            model: "attending".into(),
            files: format!("a table of {}", self.0.seed),
        })
    }

    fn new_cache(&self, max_len: usize, d: &TtDevice) -> Both {
        let (kv_heads, head_dim) = (2, WIDTH / 2);
        let layout = match self.0.s {
            Some(1) => CacheLayout::HeadMajor { kv_heads, head_dim },
            _ => CacheLayout::PositionMajor { kv_heads, head_dim },
        };
        Both(
            FixedCache::zeros_in(1, layout, max_len, burn::tensor::DType::F32, d),
            self.0.new_cache(max_len, d),
        )
    }
    fn chunk(&self, t: Ids<2>, start: Ids<1>, last: Ids<1>, len: usize, cache: &Both) -> Out {
        self.chunk_from(Enter::Tokens(t), start, last, None, len, cache)
    }
    fn step(&self, t: Ids<2>, at: Ids<1>, len: usize, cache: &Both) -> Out {
        self.step_from(Enter::Tokens(t), at, None, len, cache)
    }
}

impl StagedDecoder<TtBackend> for Attending {
    fn ends(&self) -> [bool; 2] {
        self.0.ends()
    }
    fn width(&self) -> usize {
        WIDTH
    }
    fn chunk_from(
        &self,
        enter: Enter<TtBackend>,
        start: Ids<1>,
        last: Ids<1>,
        _: Option<Tensor<TtBackend, 3>>,
        len: usize,
        cache: &Both,
    ) -> Out {
        let c = match &enter {
            Enter::Tokens(t) => t.dims()[1],
            Enter::Streams(x) => x.dims()[0],
        };
        let write = cache.0.chunk_write_within(start.clone(), c, len).0;
        self.pass(enter, (write, Some([start, last])), cache)
    }
    fn step_from(
        &self,
        enter: Enter<TtBackend>,
        at: Ids<1>,
        _: Option<Tensor<TtBackend, 3>>,
        len: usize,
        cache: &Both,
    ) -> Out {
        self.pass(enter, (cache.0.step_write_within(at, len), None), cache)
    }
}

/// Chunks of 32 over 256 positions: three conversations taking turns, each going on from what was kept
/// of its own last turn. `keep` has bytes of a card, or of the host's memory, hold them.
fn turns_go_on_from_their_own(g: &dyn Reads, keep: &dyn Fn(u64) -> usize) {
    let ids = |n: usize, seed: usize| -> Vec<i32> {
        (0..n)
            .map(|i| ((i * i * 7 + i * 3 + seed) % VOCAB) as i32)
            .collect()
    };
    // The last two begin alike, for two chunks.
    let shared = ids(70, 3);
    let first = [
        ids(140, 1),
        [&shared[..], &ids(50, 9)].concat(),
        [&shared[..], &ids(31, 20)].concat(),
    ];
    let second = [0, 1, 2].map(|i| [&first[i][..], &ids(9 + 20 * i, 40 + i)].concat());
    let greedy = |l: &[f32]| (0..VOCAB).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap() as i32;
    let want: Vec<(i32, Vec<u32>)> = second
        .iter()
        .map(|p| (greedy(&g.whole(p)), word(&g.fed(33, p.len()))))
        .collect();
    assert_eq!(g.recalls(&second[0]), 0, "nothing is kept unasked");
    // A page is 32 rows of two tensors in F32, twice that where a head's half tile is padded.
    let page = (2 * 32 * WIDTH * 4) as u64;
    assert_eq!(keep(3 * page), 0, "less than a whole cache");
    // Marks for all: each conversation comes to have three, and the control below two of its own.
    assert!(keep(256 * page) >= 256);
    for p in &first {
        g.on(p, 0).unwrap();
    }
    assert_eq!(
        [0, 1, 2].map(|i| g.recalls(&second[i])),
        [128, 96, 96],
        "each one's last boundary"
    );
    let other = [&shared[..], &ids(40, 50)].concat();
    assert_eq!(g.recalls(&other), 64, "what the last two share");
    // The control: the first's new tokens, over what the third left.
    let read = |i: usize, at: usize| {
        let picked = g.on(&second[i][at..], at).unwrap().unwrap();
        (picked, word(&g.fed(33, second[i].len())))
    };
    assert_ne!(read(0, 96).1, want[0].1, "the third's rows and state");
    for turn in 0..2 {
        for i in [0, 2, 1] {
            let at = g.recall(&second[i]);
            assert_eq!(at, if turn > 0 { 128 } else { [128, 96, 96][i] });
            assert!(
                read(i, at) == want[i],
                "conversation {i}, turn {turn}, from {at}"
            );
        }
    }
}

fn kept_shapes() -> Shapes {
    Shapes::new(256, &[32]).with_prefixes(&[]).with_steps(&[])
}

#[test]
fn a_pipeline_s_conversations_taking_turns_go_on_from_their_own() {
    with_mesh_pair(Config::default(), |d| {
        let m = [0, 1].map(|s| Attending(Running::new(Some(s), &d[s])));
        let g = TracedPipeline::<_, TtBackend>::new([&m[0], &m[1]], &kept_shapes(), d).unwrap();
        turns_go_on_from_their_own(&g, &|bytes| g.keep(bytes));
    });
}

#[test]
fn a_generator_s_conversations_taking_turns_go_on_from_their_own() {
    with_device(Config::default(), |d| {
        let m = Attending(Running::new(None, &d));
        let g = TracedGenerator::<_, TtBackend>::new(&m, &kept_shapes(), &d).unwrap();
        turns_go_on_from_their_own(&g, &|bytes| g.keep(bytes));
    });
}

/// The same from the host's memory alone. A pipeline's holds both cards' there.
#[test]
fn a_pipeline_s_conversations_go_on_from_the_host_s_memory() {
    with_mesh_pair(Config::default(), |d| {
        let m = [0, 1].map(|s| Attending(Running::new(Some(s), &d[s])));
        let g = TracedPipeline::<_, TtBackend>::new([&m[0], &m[1]], &kept_shapes(), d).unwrap();
        turns_go_on_from_their_own(&g, &|bytes| Reads::keep_on_host(&g, 2 * bytes));
    });
}

#[test]
fn a_generator_s_conversations_go_on_from_the_host_s_memory() {
    with_device(Config::default(), |d| {
        let m = Attending(Running::new(None, &d));
        let g = TracedGenerator::<_, TtBackend>::new(&m, &kept_shapes(), &d).unwrap();
        turns_go_on_from_their_own(&g, &|bytes| Reads::keep_on_host(&g, bytes));
    });
}

/// Three conversations of four chunks, and a card with room for eight: the first is given up there, and
/// comes back from the host's memory, after which the card holds it again.
#[test]
fn what_a_pipeline_s_cards_give_up_comes_back_from_the_host_s_memory() {
    with_mesh_pair(Config::default(), |d| {
        let m = [0, 1].map(|s| Attending(Running::new(Some(s), &d[s])));
        let g = TracedPipeline::<_, TtBackend>::new([&m[0], &m[1]], &kept_shapes(), d).unwrap();
        let ids = |n: usize, seed: usize| -> Vec<i32> {
            (0..n)
                .map(|i| ((i * i * 7 + i * 3 + seed) % VOCAB) as i32)
                .collect()
        };
        let first = [1, 2, 3].map(|seed| ids(140, seed));
        let next = [&first[0][..], &ids(9, 40)].concat();
        let read = |p: &[i32], at: usize| {
            let picked = g.on(&p[at..], at).unwrap().unwrap();
            (picked, word(&g.fed(33, p.len())))
        };
        let want = read(&next, 0);
        let page = (2 * 32 * WIDTH * 4) as u64;
        let small = |g: &dyn Reads| (1..64).find(|k| g.keep(k * page) > 0).unwrap();
        small(&g);
        first.iter().for_each(|p| drop(read(p, 0)));
        assert!(Reads::recalls(&g, &next) < 128, "the card gave it up");
        small(&g);
        assert!(Reads::keep_on_host(&g, 256 * page) >= 256);
        first.iter().for_each(|p| drop(read(p, 0)));
        assert_eq!(Reads::recalls(&g, &next), 128);
        assert_eq!(Reads::recall(&g, &next), 128);
        assert_eq!(read(&next, 128), want, "from the host's memory");
        // Without the host's memory: what the card has of it now.
        Reads::keep_on_host(&g, 0);
        read(&first[2], 0);
        assert_eq!(Reads::recall(&g, &next), 128);
        assert_eq!(read(&next, 128), want, "from the card again");
    });
}

/// A prompt that nobody wants the rest of after `asked` more chunks: whole chunks of it are read, by both
/// stages alike, and the same prompt gone on from there gives what it gives read whole; from the caches,
/// and from what is kept beside them once another was read over it.
#[test]
fn a_pipeline_s_prompt_that_is_left_is_gone_on_from_where_it_was_left() {
    with_mesh_pair(Config::default(), |d| {
        let m = [0, 1].map(|s| Attending(Running::new(Some(s), &d[s])));
        let g = TracedPipeline::<_, TtBackend>::new([&m[0], &m[1]], &kept_shapes(), d).unwrap();
        let prompt: Vec<i32> = (0..140).map(|i| ((i * i * 7 + i) % VOCAB) as i32).collect();
        let over: Vec<i32> = (0..130).map(|i| ((i * 5 + 2) % VOCAB) as i32).collect();
        let greedy = |tokens: &[i32], start: usize| {
            let next = g.prefill_on(tokens, start, Some((&Sampler::Greedy, &mut Draws::new(0))));
            (next.unwrap(), word(&g.decode(33, prompt.len()).unwrap()))
        };
        let want = greedy(&prompt, 0);
        assert_ne!(greedy(&[&over[..], &prompt[130..]].concat(), 0).1, want.1);
        for kept in [false, true] {
            // As `turns_go_on_from_their_own`'s, and empty each time.
            let keep = || g.keep_sequences((256 * 2 * 32 * WIDTH * 4) as u64).unwrap();
            for asked in 0..=5 {
                if kept {
                    assert!(keep() >= 256);
                }
                g.prefill(&over).unwrap();
                let left = std::cell::Cell::new(asked);
                let go_on = || {
                    let more = left.get() > 0;
                    left.set(left.get().max(1) - 1);
                    more
                };
                let pick = Some((&Sampler::Greedy, &mut Draws::new(0)));
                let fed = g.prefill_while(0, &prompt, 0, pick, &go_on).unwrap();
                // Five chunks of 32, the last begun once it was asked for 5 times.
                if asked == 5 {
                    assert_eq!(fed, Prompted::All(want.0));
                    continue;
                }
                let n = 32 * asked;
                assert_eq!(fed, Prompted::Part(n), "after {asked} chunks");
                let start = match kept {
                    false => g.resumes(n),
                    true => {
                        g.prefill(&over).unwrap();
                        g.recall(&prompt, prompt.len() - 1).unwrap()
                    }
                };
                assert_eq!(start, n, "kept {kept}, after {asked} chunks");
                let got = greedy(&prompt[start..], start);
                assert_eq!(got, want, "kept {kept}, gone on from {start}");
            }
        }
    });
}

/// What a slot costs the host, on dummy cards of 120 units, which run nothing: the job's whole wall
/// time is the host's. Both cards in one slot against each alone, and the hop. A dummy's writes go to
/// memory, so PCIe's own time is not in it.
#[cfg(not(feature = "silicon"))]
#[test]
#[ignore = "a timing on dummy cards, run alone: cargo test -p tt-tests --release --test step388_layer_pipeline -- --ignored --nocapture"]
fn what_a_slot_costs_the_host() {
    let d = [TtDevice::new(0), TtDevice::new(1)];
    let _guards = burn_tt::mesh_pair::attach_with_opener(
        tt_dummy::DummyOpener::new(tt_dummy::Fixture::from_env().unwrap()),
        d,
        burn_tt::TileChoice::All,
        burn_tt::mesh_pair::PairConfig::default(),
    )
    .unwrap();
    // A 256-row chunk's streams (Qwen4: four of 2,048), and rows of the host's beside them.
    let (shape, rows) = ([256, 8192], [256, 2048]);
    let zeros = |s: [usize; 2], d: &TtDevice| on(&vec![0.0; s[0] * s[1]], s, d);
    let states = d.map(|d| zeros(shape, &d));
    let streams = d.map(|d| zeros(shape, &d));
    let host = d.map(|d| zeros(rows, &d));
    let sets = [0, 1].map(|c| {
        let mut set = SharedStateTraces::new(vec![native(states[c].clone())]).unwrap();
        let (x, h) = (native(streams[c].clone()), native(host[c].clone()));
        set.capture(0usize, &[&x, &h], || {
            let mut y = streams[c].clone() + states[c].clone();
            for _ in 0..40 {
                y = y.clone() * states[c].clone() + y;
            }
            let picked = host[c].clone().sum_dim(1);
            (vec![native(y.clone()), native(picked)], vec![native(y)])
        })
        .unwrap();
        set
    });
    let traces = [0, 1].map(|c| sets[c].get(0).unwrap());
    let (handed, taken) = (
        [traces[0].output_tensor(0).unwrap()],
        [native(streams[1].clone())],
    );
    let payload = vec![0.5f32; rows[0] * rows[1]];
    let job = |c: usize, with_rows: bool| Slot {
        trace: traces[c],
        inputs: vec![None, with_rows.then(|| InputPayload::F32(payload.clone()))],
        outputs: &[1],
    };
    let time = |what: &str, f: &mut dyn FnMut()| {
        let mut us: Vec<f64> = (0..60)
            .map(|_| {
                let t = std::time::Instant::now();
                f();
                t.elapsed().as_secs_f64() * 1e6
            })
            .collect();
        us.drain(..10);
        us.sort_by(f64::total_cmp);
        eprintln!(
            "HOST {what}: median {:.0} us, 10-90% {:.0}-{:.0}",
            us[25], us[5], us[45]
        );
        us[25]
    };
    for with_rows in [false, true] {
        let w = if with_rows {
            ", 2 MiB of host rows a card"
        } else {
            ""
        };
        let a = time(&format!("card 0 alone{w}"), &mut || {
            run_slot(d, [Some(job(0, with_rows)), None]).unwrap();
        });
        let b = time(&format!("card 1 alone{w}"), &mut || {
            run_slot(d, [None, Some(job(1, with_rows))]).unwrap();
        });
        let both = time(&format!("both cards{w}"), &mut || {
            run_slot(d, [Some(job(0, with_rows)), Some(job(1, with_rows))]).unwrap();
        });
        eprintln!("HOST both over the slower alone{w}: {:.2}", both / a.max(b));
    }
    time("the hop, 8 MiB", &mut || {
        send_into(&handed, &taken).unwrap()
    });
}

/// Qwen4-35B-A3B's first four layers as two stages of two, built and run on dummy cards of 120 units
/// (which compute nothing: the tokens mean nothing): both stages' traces fit their program caches, a
/// prompt's chunks go through the slots the schedule gives, and each stage holds its own layers' state.
#[cfg(not(feature = "silicon"))]
#[test]
#[ignore = "a model's build on dummy cards, ~10 GB: cargo xtask fetch-weights --model qwen4-35b-a3b, then cargo test -p tt-tests --release --test step388_layer_pipeline -- --ignored --nocapture qwen4"]
fn qwen4_four_layers_build_as_two_stages_on_dummy_cards() {
    use tt_models::generate::schedule;
    use tt_models::qwen4::model::Qwen4;
    use tt_models::qwen4::{QWEN4_35B_A3B, QWEN4_35B_A3B_FILES, QWEN4_35B_A3B_MODEL};
    let d = [TtDevice::new(0), TtDevice::new(1)];
    let _guards = burn_tt::mesh_pair::attach_with_opener(
        tt_dummy::DummyOpener::new(tt_dummy::Fixture::from_env().unwrap()),
        d,
        burn_tt::TileChoice::All,
        burn_tt::mesh_pair::PairConfig::default(),
    )
    .unwrap();
    burn_tt::startup::reset();
    let config = QWEN4_35B_A3B.with_layers(4);
    let models = [0, 1].map(|s| {
        burn_tt::set_capture_reuse(d[s], true).unwrap();
        Qwen4::<TtBackend>::stage_for_inference(
            &config,
            2 * s..2 * s + 2,
            QWEN4_35B_A3B_MODEL,
            &QWEN4_35B_A3B_FILES,
            burn_tt::Numerics::Performance,
            burn_tt::Zeros::Last,
            &d[s],
        )
        .unwrap()
        .0
    });
    let shapes = Shapes::new(64, &[8, 16]).with_prefixes(&[]);
    let g = TracedPipeline::<_, TtBackend>::new([&models[0], &models[1]], &shapes, d);
    eprintln!("{}", burn_tt::startup::report());
    let g = g.expect("both stages' traces build");
    for (card, set) in g.footprint().unwrap().iter().enumerate() {
        assert_eq!(
            set.traces.len(),
            3,
            "card {card}: a step and two chunk sizes"
        );
        for (name, units) in &set.traces {
            for (u, f) in units.iter().enumerate() {
                let Some(f) = f else { continue };
                assert!(
                    f.cache_held_bytes <= f.cache_bytes,
                    "card {card}, {name}: unit {u} holds {} program bytes of {}",
                    f.cache_held_bytes,
                    f.cache_bytes
                );
            }
        }
    }
    let prompt: Vec<i32> = (0..40).map(|i| 100 + i).collect();
    let chunks = schedule(prompt.len(), &g.shapes().chunks).len();
    g.prefill_token(&prompt).unwrap();
    let slots = g.slot_times();
    assert_eq!(slots.len(), chunks + 1);
    for (i, s) in slots.iter().enumerate() {
        assert_eq!(
            [0, 1].map(|c| s.replay[c].is_some()),
            [i < chunks, i > 0],
            "slot {i}"
        );
        eprintln!("slot {i}: {s:?}");
    }
    g.decode_token(7, prompt.len()).unwrap();
}

/// Three conversations in slots, two of them in the pipeline at once, against each decoded alone where it
/// was read: the same drawn tokens, whoever shares the pipeline,
/// leaves it between its two stages or takes a slot another left.
#[test]
fn a_pipeline_s_slots_decode_as_each_alone() {
    use tt_models::generate::choose_on_host;
    let ids = |n: usize, seed: usize| -> Vec<i32> {
        (0..n)
            .map(|i| ((i * i * 7 + i * 3 + seed) % VOCAB) as i32)
            .collect()
    };
    let mut prompts = vec![ids(70, 1), ids(33, 9), ids(5, 20), ids(64, 31)];
    const NEW: usize = 7;
    let mut want: Vec<Vec<i32>> = Vec::new();
    with_mesh_pair(Config::default(), |d| {
        let m = [0, 1].map(|s| Attending(Running::new(Some(s), &d[s])));
        let drawn;
        {
            let g = TracedPipeline::<_, TtBackend>::new([&m[0], &m[1]], &kept_shapes(), d).unwrap();
            // The same draws for every conversation, so that only what a slot holds tells them apart, at a
            // temperature where the draws still move the choice.
            let logits = g.prefill(&prompts[0]).unwrap();
            let mean = logits.iter().sum::<f32>() / VOCAB as f32;
            let var = logits.iter().map(|l| (l - mean).powi(2)).sum::<f32>() / VOCAB as f32;
            drawn = Sampler::Sample {
                temperature: var.sqrt() / 4.0,
                top_k: None,
                top_p: None,
                seed: 0,
            };
            let alone = |p: &[i32]| {
                let mut draws = Draws::new(0);
                let mut out = vec![g.prefill_token(p).unwrap()];
                for n in 0..NEW {
                    let logits = g.decode(out[n], p.len() + n).unwrap();
                    out.push(choose_on_host(&[&logits], &drawn, draws.uniform()) as i32);
                }
                out
            };
            want.extend(prompts.iter().map(|p| alone(p)));
            // The first conversation's next turn: its prompt, three tokens of its reply and more.
            prompts.push([&prompts[0][..], &want[0][..3], &ids(40, 44)].concat());
            want.push(alone(&prompts[4]));
        }
        // Each reply says whose it is, and which of its tokens each is.
        for (i, out) in want.iter().enumerate() {
            let kinds: std::collections::BTreeSet<_> = out.iter().collect();
            assert!(kinds.len() >= 3 && !want[..i].contains(out), "{want:?}");
        }
        let g = TracedPipeline::<_, TtBackend>::with_slots([&m[0], &m[1]], &kept_shapes(), d, 3);
        let g = g.unwrap();
        // Which prompt each slot holds, and its tokens.
        let mut held: [Option<(usize, Vec<i32>, Draws)>; 3] = [None, None, None];
        let take = |slot: usize, i: usize| {
            let first = Some((&Sampler::Greedy, &mut Draws::new(0)));
            let first = g.prefill_slot(slot, &prompts[i], 0, first);
            Some((i, vec![first.unwrap().unwrap()], Draws::new(0)))
        };
        let step = |held: &mut [Option<(usize, Vec<i32>, Draws)>; 3]| {
            let fed = held.each_ref().map(|h| {
                let (i, out, _) = h.as_ref()?;
                Some((out[out.len() - 1], prompts[*i].len() + out.len() - 1))
            });
            let mut picks: Vec<_> = held
                .iter_mut()
                .map(|h| h.as_mut().map(|(_, _, draws)| (&drawn, draws)))
                .collect();
            let next = g.step_slots(&fed, &mut picks).unwrap();
            drop(picks);
            assert!(next.iter().filter(|n| !n.is_empty()).count() <= 1);
            for (h, next) in held.iter_mut().zip(next) {
                if let Some((_, out, _)) = h {
                    out.extend(next);
                }
            }
        };
        let right = |held: &[Option<(usize, Vec<i32>, Draws)>; 3]| {
            held.iter()
                .flatten()
                .all(|(i, out, _)| out.iter().zip(&want[*i]).all(|(a, b)| a == b))
        };
        // One alone takes two calls a token.
        held[0] = take(0, 0);
        step(&mut held);
        assert_eq!(held[0].as_ref().unwrap().1.len(), 1, "between its stages");
        step(&mut held);
        assert_eq!(held[0].as_ref().unwrap().1.len(), 2);
        // The others join while it is under way, and read their prompts beside it.
        step(&mut held);
        held[2] = take(2, 2);
        held[1] = take(1, 1);
        for _ in 0..7 {
            step(&mut held);
        }
        assert!(right(&held), "{held:?} for {want:?}");
        // Whichever is between the stages leaves, and another conversation takes its slot.
        for _ in 0..3 {
            let slot = (0..3).find(|&s| g.is_under_way(s)).expect("one is");
            held[slot] = None;
            held[slot] = take(slot, 3);
            for _ in 0..4 {
                step(&mut held);
            }
            assert!(right(&held), "{held:?} for {want:?}");
        }
        // To the end of the longest: every call ends one slot's token.
        while held.iter().flatten().any(|(_, out, _)| out.len() <= NEW) {
            for h in &mut held {
                h.take_if(|(_, out, _)| out.len() > NEW);
            }
            step(&mut held);
        }
        assert!(right(&held), "{held:?} for {want:?}");
        // A next turn goes on from what its slot was left with, though other prompts were read since.
        held = [take(0, 0), take(1, 3), None];
        for _ in 0..8 {
            step(&mut held);
        }
        assert_eq!([63, 64, 73].map(|n| g.resumes_slot(0, n)), [32, 64, 64]);
        // Part of it, the other's steps between, and the rest.
        g.prefill_slot(0, &prompts[4][64..96], 64, None).unwrap();
        held[0] = None;
        for _ in 0..3 {
            step(&mut held);
        }
        let first = (&Sampler::Greedy, &mut Draws::new(0));
        let first = g.prefill_slot(0, &prompts[4][96..], 96, Some(first));
        held[0] = Some((4, vec![first.unwrap().unwrap()], Draws::new(0)));
        for _ in 0..8 {
            step(&mut held);
        }
        assert!(right(&held), "{held:?} for {want:?}");
        println!("{want:?}");
        // The control: a slot that is not given its prompt goes on from the one before it.
        g.prefill_slot(1, &prompts[1], 0, None).unwrap();
        let mut wrong = [None, None, Some((1, vec![want[1][0]], Draws::new(0)))];
        for _ in 0..2 * NEW {
            step(&mut wrong);
        }
        assert!(
            !right(&wrong),
            "a slot left with another's prompt: {wrong:?}"
        );
    });
}

/// What a process of its own decodes over `Attending` made of `seed`, on a pipeline of `slots` or, of none, on
/// one card's generator, with snapshots in `dir` if any: the words of its logits, its sampled tokens, and how
/// many builds were put back. `moved`: a tile is taken on each card before the build.
/// `knob`: under a knob that nothing reads.
fn decoded_apart(
    seed: u64,
    dir: Option<&std::path::Path>,
    moved: bool,
    slots: usize,
    knob: bool,
) -> (Vec<u32>, usize) {
    let out = format!("tt-decoded-{}-{seed}-{slots}", std::process::id());
    let out = std::env::temp_dir().join(out);
    // In the process apart: another test's must not see them.
    let set_up = || {
        match dir {
            Some(dir) => {
                std::env::set_var("TT_TRACE_SNAPSHOTS", "1");
                std::env::set_var("TT_CACHE_DIR", dir);
            }
            None => std::env::remove_var("TT_TRACE_SNAPSHOTS"),
        }
        if knob {
            std::env::set_var("TT_STEP388_KNOB", "1");
        }
    };
    let tile = |d: TtDevice| moved.then(|| on(&values(1024, 7), [32, 32], &d).mul_scalar(1.0));
    let read = |g: &dyn Reads| {
        let prompt: Vec<i32> = (0..75)
            .map(|i| (i * i * 7 + i * 3) % VOCAB as i32)
            .collect();
        let mut words = word(&g.whole(&prompt));
        for (i, t) in [4, 40, 17].into_iter().enumerate() {
            words.extend(word(&g.fed(t, prompt.len() + i)));
        }
        // Goes on from a boundary that was kept.
        let start = g.from(70);
        assert_eq!(start, 64);
        words.push(g.on(&prompt[start..70], start).unwrap().unwrap() as u32);
        words.extend(word(&g.fed(9, 70)));
        words.extend(g.sampled(&prompt[..40]).into_iter().map(|t| t as u32));
        snapshot::wait();
        words.push(snapshot::restored() as u32);
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&out, bytes).unwrap();
    };
    if slots == 0 {
        with_device(Config::default(), |d| {
            set_up();
            let _more = tile(d);
            let m = Attending(Running::of(seed, None, &d));
            read(&TracedGenerator::<_, TtBackend>::new(&m, &kept_shapes(), &d).unwrap());
        });
    } else {
        with_mesh_pair(Config::default(), |d| {
            set_up();
            let _more = d.map(tile);
            let m = [0, 1].map(|s| Attending(Running::of(seed, Some(s), &d[s])));
            let shapes = kept_shapes();
            let g = TracedPipeline::<_, TtBackend>::with_slots([&m[0], &m[1]], &shapes, d, slots);
            read(&g.unwrap());
        });
    }
    let bytes = std::fs::read(&out).unwrap();
    std::fs::remove_file(&out).unwrap();
    let words = bytes.chunks_exact(4);
    let mut words: Vec<u32> = words
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect();
    let restored = words.pop().unwrap() as usize;
    (words, restored)
}

/// A build of `slots` (`decoded_apart`) kept, put back, and refused where the card, the weights or the knobs
/// are not what they were.
fn is_put_back(slots: usize) {
    let dir = std::env::temp_dir().join(format!("tt-kept-builds-{}-{slots}", std::process::id()));
    let at = dir.as_path();
    let dir = Some(at);
    let cards = slots.min(1) + 1;
    let kept = || std::fs::read_dir(at.join("snapshots")).unwrap().count();
    let (want, _) = decoded_apart(95, None, false, slots, false);
    let same = |moved, n, what: &str| {
        let got = decoded_apart(95, dir, moved, slots, false);
        assert_eq!(got, (want.clone(), n), "{what}");
    };
    same(false, 0, "the first");
    assert_eq!(kept(), cards, "one a card");
    same(false, cards, "put back");
    same(false, cards, "again");
    // One tile more on each card first: every address after it is another.
    same(true, 0, "moved");
    same(true, cards, "moved again");
    // Other weights of the same shapes, at the same places.
    let (other, _) = decoded_apart(96, None, true, slots, false);
    assert_ne!(other, want, "the control: other weights decode otherwise");
    let got = decoded_apart(96, dir, true, slots, false);
    assert_eq!(got, (other, 0), "other weights");
    assert_eq!(kept(), cards, "each took the last one's place");
    if slots < 2 {
        // A knob nothing reads: the snapshot is another setup's all the same.
        let got = decoded_apart(96, dir, true, slots, true);
        assert_eq!(got.1, 0, "another knob");
    }
    std::fs::remove_dir_all(at).unwrap();
}

#[test]
fn a_build_put_back_from_an_earlier_process_decodes_as_one_made_anew() {
    [1, 2].into_iter().for_each(is_put_back);
}

#[test]
fn a_generator_s_build_put_back_decodes_as_one_made_anew() {
    is_put_back(0);
}
