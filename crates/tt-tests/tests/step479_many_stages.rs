//! A layer pipeline of one to four stages (`tt_models::pipeline`; `docs/guide/multi-card.md`, "Layer
//! pipeline") on the four-chip simulator: a decoder of four layers, each with a state that every
//! token moves, gives the same bits dealt over any number of cards. A prompt whose chunks overlap, a
//! prompt that goes on from an earlier one or is cut short, sampled tokens, and conversations decoded
//! at once, a stage each. So does the decoder in shards, each with its part of every layer's outputs
//! and of its state: two or four shards, and two stages of two shards on the ring's corners.
//!
//! Negative controls: two chunks in each other's slots, a slot left with another's prompt, and shards
//! that each take their own part for the others'.

#![cfg(not(feature = "silicon"))]

use std::ops::Range;

use burn::tensor::{Int, Tensor, TensorData};
use burn_tt::snapshot::{self, Identity};
use burn_tt::{LayoutSpec, TtBackend, TtDevice};
use tt_models::generate::{
    choose_on_host, Draws, FixedShapeCache, FixedShapeDecoder, Sampler, Shapes, TracedGenerator,
};
use tt_models::parallel::{Echo, Link, RingLink, ShardSpec};
use tt_models::pipeline::{
    Enter, Fed, Left, Prompted, Schedule, ShardedDecoder, StagedDecoder, TracedPipeline,
};
use tt_tests::burn_device::{with_mesh_group, Config};

type T2 = Tensor<TtBackend, 2>;
type Ids<const D: usize> = Tensor<TtBackend, D, Int>;
type Out = (T2, Vec<Tensor<TtBackend, 4>>);

const LAYERS: usize = 4;
const VOCAB: usize = 64;
const WIDTH: usize = 128;

fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut next = || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    (0..n).map(|_| next()).collect()
}

fn on(seed: u64, shape: [usize; 2], d: &TtDevice) -> T2 {
    let v = values(shape[0] * shape[1], seed);
    Tensor::from_data(TensorData::new(v, shape), d).to_device(d)
}

fn word(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Layers `span` of the decoder: a table before the first and a head after the last. A layer halves
/// its state, adds the new rows to it, and gives the state and its product with the row.
struct Layers {
    span: Range<usize>,
    table: T2,
    weights: Vec<T2>,
    head: T2,
}

struct States(usize, Vec<Tensor<TtBackend, 4>>);

impl FixedShapeCache<TtBackend> for States {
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

fn states(layers: usize, width: usize, max_len: usize, d: &TtDevice) -> States {
    let state = |_| {
        let zeros = Tensor::<TtBackend, 4>::zeros([1, 1, 1, width], d);
        zeros.to_device(d).mul_scalar(1.0)
    };
    States(max_len, (0..layers).map(state).collect())
}

impl Layers {
    fn new(span: Range<usize>, d: &TtDevice) -> Self {
        Self {
            table: on(1, [VOCAB, WIDTH], d),
            weights: span
                .clone()
                .map(|l| on(10 + l as u64, [WIDTH, WIDTH], d))
                .collect(),
            head: on(2, [WIDTH, VOCAB], d),
            span,
        }
    }

    fn pass(&self, enter: Enter<TtBackend>, at: Option<[Ids<1>; 2]>, cache: &States) -> Out {
        let mut x = match enter {
            Enter::Tokens(t) => {
                let n = t.dims()[1];
                self.table.clone().select(0, t.reshape([n]))
            }
            Enter::Streams(x) => x,
        };
        let mut new = Vec::new();
        let n = x.dims()[0];
        for (w, state) in self.weights.iter().zip(&cache.1) {
            let state = state.clone().reshape([1, WIDTH]);
            let (state, rows) = match &at {
                None => (state, x.clone()),
                Some([start, last]) => {
                    let fresh = start.clone().equal_elem(0).reshape([1, 1]);
                    let row = Ids::<1>::arange(0..n as i64, &x.device());
                    let past = row.greater(last.clone().expand([n])).reshape([n, 1]);
                    let rows = x.clone().mask_fill(past.expand([n, WIDTH]), 0.0);
                    let state = state.mask_fill(fresh.expand([1, WIDTH]), 0.0);
                    (state, rows.sum_dim(0))
                }
            };
            let state = state.mul_scalar(0.5) + rows;
            x = x.matmul(w.clone()).mul_scalar(0.25) + state.clone().expand([n, WIDTH]);
            new.push(state.reshape([1, 1, 1, WIDTH]));
        }
        if self.span.end == LAYERS {
            if let Some([_, last]) = at {
                x = x.select(0, last);
            }
            x = x.matmul(self.head.clone());
        }
        (x, new)
    }
}

impl FixedShapeDecoder<TtBackend> for Layers {
    type Cache = States;

    fn snapshot_identity(&self) -> Option<burn_tt::snapshot::Identity> {
        None
    }
    fn new_cache(&self, max_len: usize, d: &TtDevice) -> States {
        states(self.span.len(), WIDTH, max_len, d)
    }
    fn chunk(&self, t: Ids<2>, start: Ids<1>, last: Ids<1>, _: usize, cache: &States) -> Out {
        self.pass(Enter::Tokens(t), Some([start, last]), cache)
    }
    fn step(&self, t: Ids<2>, _: Ids<1>, _: usize, cache: &States) -> Out {
        self.pass(Enter::Tokens(t), None, cache)
    }
}

impl StagedDecoder<TtBackend> for Layers {
    fn ends(&self) -> [bool; 2] {
        [self.span.start == 0, self.span.end == LAYERS]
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
        cache: &States,
    ) -> Out {
        self.pass(enter, Some([start, last]), cache)
    }
    fn step_from(
        &self,
        enter: Enter<TtBackend>,
        _: Ids<1>,
        _: Option<Tensor<TtBackend, 3>>,
        _: usize,
        cache: &States,
    ) -> Out {
        self.pass(enter, None, cache)
    }
}

/// [`Layers`] in shards: each has the whole table and head, and of every layer the part of the outputs
/// and of the state that is its share of the width.
struct Shards {
    span: Range<usize>,
    each: Vec<Layers>,
    link: Box<dyn Link<TtBackend>>,
}

impl Shards {
    fn new(span: Range<usize>, devices: &[TtDevice], link: Box<dyn Link<TtBackend>>) -> Self {
        let world = devices.len();
        let on = |(rank, d): (usize, &TtDevice)| {
            let mut of = Layers::new(span.clone(), d);
            let share = ShardSpec { rank, world }.share(WIDTH);
            // Its columns, a buffer of their own.
            let part = |w: T2| w.slice([0..WIDTH, share.clone()]).mul_scalar(1.0);
            of.weights = of.weights.into_iter().map(part).collect();
            of
        };
        let each = devices.iter().enumerate().map(on).collect();
        Self { span, each, link }
    }

    fn pass(&self, fed: Vec<Fed<TtBackend>>, chunk: bool, caches: &[States]) -> Vec<Out> {
        let world = self.each.len();
        let share = |rank| ShardSpec { rank, world }.share(WIDTH);
        let of = self.each.iter().zip(&fed);
        let mut xs: Vec<T2> = of
            .map(|(on, fed)| match fed.enter.clone() {
                Enter::Tokens(t) => {
                    let n = t.dims()[1];
                    on.table.clone().select(0, t.reshape([n]))
                }
                Enter::Streams(x) => x,
            })
            .collect();
        let mut new: Vec<Vec<Tensor<TtBackend, 4>>> = fed.iter().map(|_| Vec::new()).collect();
        for l in 0..self.span.len() {
            let mut parts = Vec::new();
            for (r, on) in self.each.iter().enumerate() {
                let (x, own) = (xs[r].clone(), share(r));
                let ([n, _], w) = (x.dims(), own.len());
                let mut state = caches[r].1[l].clone().reshape([1, w]);
                let mut rows = x.clone().slice([0..n, own]);
                if chunk {
                    let fresh = fed[r].start.clone().equal_elem(0).reshape([1, 1]);
                    let row = Ids::<1>::arange(0..n as i64, &x.device());
                    let past = row.greater(fed[r].last.clone().expand([n]));
                    rows = rows.mask_fill(past.reshape([n, 1]).expand([n, w]), 0.0);
                    rows = rows.sum_dim(0);
                    state = state.mask_fill(fresh.expand([1, w]), 0.0);
                }
                let state = state.mul_scalar(0.5) + rows;
                let y = x.matmul(on.weights[l].clone()).mul_scalar(0.25);
                parts.push((y + state.clone().expand([n, w])).reshape([1, n, w]));
                new[r].push(state.reshape([1, 1, 1, w]));
            }
            let whole = self.link.all(parts).into_iter();
            xs = whole.map(|p| Tensor::cat(p, 2).squeeze_dim(0)).collect();
        }
        let of = xs.into_iter().zip(new).enumerate();
        of.map(|(r, (mut x, new))| {
            if self.span.end == LAYERS {
                if chunk {
                    x = x.select(0, fed[r].last.clone());
                }
                x = x.matmul(self.each[r].head.clone());
            }
            (x, new)
        })
        .collect()
    }
}

impl ShardedDecoder<TtBackend> for Shards {
    type Cache = States;

    fn shards(&self) -> usize {
        self.each.len()
    }
    fn ends(&self) -> [bool; 2] {
        [self.span.start == 0, self.span.end == LAYERS]
    }
    fn width(&self) -> usize {
        WIDTH
    }
    fn new_cache(&self, rank: usize, max_len: usize, d: &TtDevice) -> States {
        let world = self.each.len();
        let width = ShardSpec { rank, world }.share(WIDTH).len();
        states(self.span.len(), width, max_len, d)
    }
    fn snapshot_identity(&self) -> Option<Identity> {
        Some(Identity {
            model: "shards".into(),
            files: format!("layers {:?}", self.span),
        })
    }
    fn chunk_on(&self, f: Vec<Fed<TtBackend>>, _: usize, c: &[States]) -> Vec<Left<TtBackend>> {
        self.pass(f, true, c)
    }
    fn step_on(&self, f: Vec<Fed<TtBackend>>, _: usize, c: &[States]) -> Vec<Left<TtBackend>> {
        self.pass(f, false, c)
    }
}

/// The layers of each stage of `n`, some stages longer than others where they do not divide.
fn spans(n: usize) -> Vec<Range<usize>> {
    let cut = |s: usize| s * LAYERS / n;
    (0..n).map(|s| cut(s)..cut(s + 1)).collect()
}

fn shapes() -> Shapes {
    Shapes::new(64, &[4, 8]).with_prefixes(&[]).with_steps(&[])
}

fn ids(n: usize, seed: usize) -> Vec<i32> {
    let id = |i: usize| ((i * i * 7 + i * 3 + seed) % VOCAB) as i32;
    (0..n).map(id).collect()
}

fn drawn() -> Sampler {
    Sampler::Sample {
        temperature: 1.5,
        top_k: Some(20),
        top_p: Some(0.95),
        seed: 0,
    }
}

const NEW: usize = 6;

/// What a pipeline gives: a prompt's logits and two steps', what the prompt goes on to from its
/// second chunk, and sampled replies.
fn given<M: ShardedDecoder<TtBackend>>(g: &TracedPipeline<'_, M, TtBackend>) -> Vec<Vec<u32>> {
    let prompt = ids(37, 1);
    let mut out = vec![word(&g.prefill(&prompt).unwrap())];
    out.push(word(&g.decode(5, 37).unwrap()));
    out.push(word(&g.decode(9, 38).unwrap()));
    // From the last boundary kept.
    let longer = [&prompt[..], &[5, 9], &ids(9, 4)].concat();
    let start = g.resumes(39);
    assert_eq!(start, 32);
    let greedy = Some((&Sampler::Greedy, &mut Draws::new(0)));
    let next = g.prefill_on(&longer[start..], start, greedy).unwrap();
    out.push(vec![next.unwrap() as u32]);
    out.push(word(&g.decode(33, longer.len()).unwrap()));
    out.push(
        reply(g, &ids(21, 7))
            .into_iter()
            .map(|t| t as u32)
            .collect(),
    );
    out
}

fn reply<M: ShardedDecoder<TtBackend>>(
    g: &TracedPipeline<'_, M, TtBackend>,
    prompt: &[i32],
) -> Vec<i32> {
    let (sampler, mut draws) = (drawn(), Draws::new(11));
    let mut out = vec![g.prefill_token_with(prompt, &sampler, &mut draws).unwrap()];
    for n in 0..NEW {
        let next = g.decode_token_with(out[n], prompt.len() + n, &sampler, &mut draws);
        out.push(next.unwrap());
    }
    out
}

#[test]
fn a_decoder_gives_the_same_bits_over_one_to_four_stages() {
    with_mesh_group(Config::default(), 4, |d| {
        let whole = Layers::new(0..LAYERS, &d[0]);
        let want = {
            let g = TracedGenerator::<_, TtBackend>::new(&whole, &shapes(), &d[0]).unwrap();
            let prompt = ids(37, 1);
            let mut out = vec![word(&g.prefill(&prompt).unwrap())];
            out.push(word(&g.decode(5, 37).unwrap()));
            out.push(word(&g.decode(9, 38).unwrap()));
            out
        };
        assert!(want[0] != want[1] && want[1] != want[2]);
        let mut rest: Option<Vec<Vec<u32>>> = None;
        for n in 1..=4 {
            let stages: Vec<Layers> = (spans(n).into_iter().zip(d))
                .map(|(span, d)| Layers::new(span, d))
                .collect();
            let refs: Vec<&Layers> = stages.iter().collect();
            let g = TracedPipeline::<_, TtBackend>::new(&refs, &shapes(), &d[..n]).unwrap();
            let got = given(&g);
            assert_eq!(got[..3], want, "{n} stages");
            let rest = rest.get_or_insert_with(|| got[3..].to_vec());
            assert_eq!(&got[3..], &rest[..], "{n} stages");

            // Every card at once in the middle of a prompt of five chunks.
            g.prefill(&ids(37, 1)).unwrap();
            let times = g.slot_times();
            assert_eq!(times.len(), 5 + n - 1);
            assert!(times[n - 1].replay.iter().all(Option::is_some));
            assert_eq!(times[0].replay.iter().flatten().count(), 1);

            // Nobody waits for it after two chunks: those go through every stage, and the prompt
            // goes on from there.
            let asked = std::cell::Cell::new(0);
            let go_on = || asked.replace(asked.get() + 1) < 2;
            let greedy = Some((&Sampler::Greedy, &mut Draws::new(0)));
            let read = g.prefill_while(0, &ids(37, 1), 0, greedy, &go_on).unwrap();
            assert_eq!(read, Prompted::Part(16), "{n} stages");
            assert_eq!(g.resumes(36), 16);
            g.prefill_on(&ids(37, 1)[16..], 16, None).unwrap();
            assert_eq!(word(&g.decode(5, 37).unwrap()), want[1], "{n} stages");

            // The control: chunks 1 and 2 in each other's slots, on every card.
            if n > 1 {
                let mut plan = Schedule::new(&(0..n).collect::<Vec<_>>(), 5);
                for v in plan.slots.iter_mut().flatten().flatten() {
                    v.chunk = [0, 2, 1, 3, 4][v.chunk];
                }
                assert!(plan.check(5).is_err());
                let wrong = g.probe_prefill_on(&ids(37, 1), plan).unwrap();
                assert_ne!(word(&wrong), want[0], "{n} stages");
            }
        }
    });
}

#[test]
fn as_many_conversations_as_stages_are_decoded_at_once() {
    with_mesh_group(Config::default(), 4, |d| {
        let stages: Vec<Layers> = (spans(4).into_iter().zip(d))
            .map(|(span, d)| Layers::new(span, d))
            .collect();
        let refs: Vec<&Layers> = stages.iter().collect();
        let prompts = [ids(21, 7), ids(9, 30), ids(3, 12), ids(30, 2), ids(14, 50)];
        let want: Vec<Vec<i32>> = {
            let g = TracedPipeline::<_, TtBackend>::new(&refs, &shapes(), d).unwrap();
            // Slots choose on the host, a draw a token, and here a prompt's first token greedily.
            let alone = |p: &Vec<i32>| {
                let mut draws = Draws::new(11);
                let mut out = vec![g.prefill_token(p).unwrap()];
                for n in 0..NEW {
                    let logits = g.decode(out[n], p.len() + n).unwrap();
                    out.push(choose_on_host(&[&logits], &drawn(), draws.uniform()) as i32);
                }
                out
            };
            prompts.iter().map(alone).collect()
        };
        for (i, out) in want.iter().enumerate() {
            assert!(!want[..i].contains(out), "{want:?}");
        }
        // More slots than stages: one waits its turn.
        let g = TracedPipeline::<_, TtBackend>::with_slots(&refs, &shapes(), d, prompts.len());
        let g = g.unwrap();
        let sampler = drawn();
        let mut draws: Vec<Draws> = prompts.iter().map(|_| Draws::new(11)).collect();
        let read = |slot: usize, i: usize| {
            let first = Some((&Sampler::Greedy, &mut Draws::new(0)));
            let first = g.prefill_slot(slot, &prompts[i], 0, first);
            vec![first.unwrap().unwrap()]
        };
        let mut out: Vec<Vec<i32>> = (0..prompts.len()).map(|i| read(i, i)).collect();
        let step = |out: &mut [Vec<i32>], draws: &mut [Draws], of: &[usize]| {
            let fed: Vec<_> = (out.iter().zip(of))
                .map(|(o, &i)| {
                    (o.len() <= NEW).then(|| (o[o.len() - 1], prompts[i].len() + o.len() - 1))
                })
                .collect();
            let mut picks: Vec<_> = draws.iter_mut().map(|d| Some((&sampler, d))).collect();
            let next = g.step_slots(&fed, &mut picks).unwrap();
            let ended = next.iter().filter(|n| !n.is_empty()).count();
            for (o, next) in out.iter_mut().zip(next) {
                o.extend(next);
            }
            ended
        };
        let own: Vec<usize> = (0..prompts.len()).collect();
        // Full after four calls: each one after ends a token.
        let ended: Vec<usize> = (0..12).map(|_| step(&mut out, &mut draws, &own)).collect();
        assert_eq!(ended, [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1]);
        assert_eq!((0..5).filter(|&s| g.is_under_way(s)).count(), 3);
        // One between two stages leaves, and its slot reads another prompt.
        let slot = (0..5).find(|&s| g.is_under_way(s)).unwrap();
        let mut of = own;
        of[slot] = (slot + 1) % 5;
        draws[slot] = Draws::new(11);
        out[slot] = read(slot, of[slot]);
        assert!(!g.is_under_way(slot));
        while out.iter().any(|o| o.len() <= NEW) {
            step(&mut out, &mut draws, &of);
        }
        for (s, out) in out.iter().enumerate() {
            assert_eq!(out, &want[of[s]], "slot {s}");
        }
        // The control: a slot that is not given its prompt goes on from the one before it.
        of[0] = (of[0] + 2) % 5;
        out[0] = vec![want[of[0]][0]];
        draws[0] = Draws::new(11);
        while out[0].len() <= NEW {
            step(&mut out, &mut draws, &of);
        }
        assert_ne!(out[0], want[of[0]], "a slot left with another's prompt");
    });
}

#[test]
fn a_decoder_gives_the_same_bits_in_shards_and_in_stages_of_shards() {
    with_mesh_group(Config::default(), 4, |d| {
        let want = {
            let whole = Layers::new(0..LAYERS, &d[0]);
            let g = TracedPipeline::<_, TtBackend>::new([&whole], &shapes(), &d[..1]).unwrap();
            given(&g)
        };
        let ring = || Box::new(RingLink) as Box<dyn Link<TtBackend>>;
        for (cards, pp) in [("1,2", 1), ("0,1,2,3", 1), ("0,1,2,3", 2)] {
            let tp = cards.split(',').count() / pp;
            let name = format!("cards={cards};tp={tp};pp={pp}");
            let layout = LayoutSpec::parse(&name).unwrap();
            let on = |s| layout.stage_cards(s).into_iter().map(|c| d[c as usize]);
            let on: Vec<Vec<TtDevice>> = (0..pp).map(|s| on(s).collect()).collect();
            let stages = spans(pp).into_iter().zip(&on);
            let stages: Vec<Shards> = stages.map(|(l, on)| Shards::new(l, on, ring())).collect();
            let refs: Vec<&Shards> = stages.iter().collect();
            let on = on.concat();
            let g = TracedPipeline::<_, TtBackend>::new(&refs, &shapes(), &on).unwrap();
            assert_eq!(given(&g), want, "{name}");
            goes_back(&g);

            g.prefill(&ids(37, 1)).unwrap();
            let times = g.slot_times();
            assert_eq!(times.len(), 5 + pp - 1, "{name}");
            assert!(times[pp - 1].replay.iter().all(Option::is_some), "{name}");
            if pp == 1 {
                continue;
            }
            drop(g);
            // Two conversations at once, a stage each, are what each is alone.
            let g = TracedPipeline::<_, TtBackend>::with_slots(&refs, &shapes(), &on, 2).unwrap();
            let prompts = [ids(21, 7), ids(9, 30)];
            let first = |s: usize| {
                let greedy = Some((&Sampler::Greedy, &mut Draws::new(0)));
                g.prefill_slot(s, &prompts[s], 0, greedy).unwrap().unwrap()
            };
            let mut out = [vec![first(0)], vec![first(1)]];
            while out.iter().any(|o| o.len() <= NEW) {
                let fed = [0, 1].map(|s| {
                    let n = out[s].len();
                    (n <= NEW).then(|| (out[s][n - 1], prompts[s].len() + n - 1))
                });
                let mut draws = [Draws::new(0), Draws::new(0)];
                let mut picks: Vec<_> = draws
                    .iter_mut()
                    .map(|d| Some((&Sampler::Greedy, d)))
                    .collect();
                let next = g.step_slots(&fed, &mut picks).unwrap();
                out.iter_mut().zip(next).for_each(|(o, n)| o.extend(n));
            }
            for (s, out) in out.iter().enumerate() {
                let mut alone = vec![g.prefill_token(&prompts[s]).unwrap()];
                for n in 0..NEW {
                    alone.push(g.decode_token(alone[n], prompts[s].len() + n).unwrap());
                }
                assert_eq!(out, &alone, "{name}, slot {s}");
            }
            assert_ne!(out[0], out[1]);
        }
        // The control: no part crosses.
        let alone = Shards::new(0..LAYERS, &d[..2], Box::new(EchoEach));
        let g = TracedPipeline::<_, TtBackend>::new([&alone], &shapes(), &d[..2]).unwrap();
        assert_ne!(word(&g.prefill(&ids(37, 1)).unwrap()), want[0]);
    });
}

/// A conversation another one took the place of is gone on from where it was, on every card.
fn goes_back(g: &TracedPipeline<'_, Shards, TtBackend>) {
    let (one, other) = (ids(37, 1), ids(26, 9));
    assert!(g.keep_sequences(1 << 20).unwrap() >= 64);
    // A request's prompt, kept once its first token is chosen.
    for prompt in [&one, &other] {
        g.prefill_token_with(prompt, &Sampler::Greedy, &mut Draws::new(0))
            .unwrap();
    }
    assert_eq!(g.recalls(&one, 36), 32);
    assert_eq!(g.recall(&one, 36).unwrap(), 32);
    g.prefill_on(&one[32..], 32, None).unwrap();
    let after = word(&g.decode(5, 37).unwrap());
    g.prefill(&one).unwrap();
    assert_eq!(after, word(&g.decode(5, 37).unwrap()));
}

/// What two stages of two shards give in a process of its own that keeps its builds in `dir`, and how
/// many builds it put back.
fn given_apart(dir: &std::path::Path) -> (Vec<Vec<u32>>, u32) {
    let out = dir.join("given");
    with_mesh_group(Config::default(), 4, |d| {
        // In the process apart: another test's must not see them.
        std::env::set_var("TT_TRACE_SNAPSHOTS", "1");
        std::env::set_var("TT_CACHE_DIR", dir);
        let on = [[d[0], d[1]], [d[3], d[2]]];
        let stages = spans(2).into_iter().zip(&on);
        let stages: Vec<Shards> = stages
            .map(|(l, on)| Shards::new(l, on, Box::new(RingLink)))
            .collect();
        let refs: Vec<&Shards> = stages.iter().collect();
        let on = on.concat();
        let g = TracedPipeline::<_, TtBackend>::new(&refs, &shapes(), &on).unwrap();
        let given = given(&g);
        snapshot::wait();
        let lines = given.iter().map(|w| format!("{w:?}\n"));
        let lines = lines.chain([snapshot::restored().to_string()]);
        std::fs::write(&out, lines.collect::<String>()).unwrap();
    });
    let text = std::fs::read_to_string(&out).unwrap();
    let mut lines: Vec<&str> = text.lines().collect();
    let restored = lines.pop().unwrap().parse().unwrap();
    let words = |l: &str| {
        let each = l.trim_matches(['[', ']']).split(", ");
        each.map(|w| w.parse().unwrap()).collect()
    };
    (lines.into_iter().map(words).collect(), restored)
}

#[test]
fn stages_of_shards_put_back_from_an_earlier_process_give_the_same_bits() {
    let dir = std::env::temp_dir().join(format!("tt-shard-builds-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (want, first) = given_apart(&dir);
    assert_eq!(first, 0, "the first is built");
    assert_eq!(given_apart(&dir), (want, 2), "a build a stage");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Every shard's own part taken for all the others' ([`Echo`]).
struct EchoEach;

impl Link<TtBackend> for EchoEach {
    fn all(&self, parts: Vec<Tensor<TtBackend, 3>>) -> Vec<Vec<Tensor<TtBackend, 3>>> {
        Echo(parts.len()).all(parts)
    }
}

#[test]
fn stages_that_are_not_the_model_s_in_turn_are_refused() {
    with_mesh_group(Config::default(), 4, |d| {
        let made = |spans: &[Range<usize>], cards: usize| {
            let stages: Vec<Layers> = (spans.iter().zip(d))
                .map(|(span, d)| Layers::new(span.clone(), d))
                .collect();
            let refs: Vec<&Layers> = stages.iter().collect();
            let g = TracedPipeline::<_, TtBackend>::new(&refs, &shapes(), &d[..cards]);
            g.map(drop).map_err(|e| e.to_string())
        };
        for (spans, cards) in [
            (&[0..2, 1..3][..], 2),
            (&[1..2, 2..4], 2),
            (&[0..4, 0..4], 2),
            (&[0..2, 2..4], 3),
            (&[], 0),
        ] {
            let e = made(spans, cards).unwrap_err();
            assert!(e.contains("first layers"), "{spans:?}: {e}");
        }
    });
}
