//! A layer's products on a card: what [`crate::refine`] spends its time on ([`Card`], a Llama's
//! layers), and what calibrating any model does ([`Calibrator`]).
//!
//! Each site's second moments, and the step to the next layer, are one trace each, captured once.
//! The layers have the same shapes, so the next one's weights are written over the last one's where
//! the traces read them (so they are captured as a training step's are: nothing derived from a weight
//! is kept). An eager product would be planned on the host every time, which takes ten
//! times as long as the product. Rounding stays on the host: it is sequential, and small.
//!
//! Everything is F32. The moments' products are [`MatmulMode::Accurate`]: the fast ones round each
//! group of eight terms to the largest, so a position whose activations are a thousand times the
//! others' blurs seven beside it. That is small beside the moment and large beside the damping,
//! which is a share of its *mean* diagonal: the sum is then not positive, and a refit goes astray.

use std::collections::BTreeMap;

use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::{Tensor, TensorData, TensorPrimitive};
use burn_flex::{Flex, FlexDevice};
use burn_tt::{
    with_matmul_mode, InputPayload, MatmulMode, OutputPayload, SharedStateTraces, TracedInference,
};
use burn_tt::{TtBackend, TtDevice, TtError, TtTensor};
use tt_models::llama::{Llama, LlamaConfig};

use crate::calibrate::{self, Activations};
use crate::refine::{Moment, Products};
use crate::stages::{site_of, Values, Whole};

type Hidden = Tensor<Flex, 3>;

/// One layer's weights on the card, which the traces read.
struct Weights<M> {
    model: M,
    names: Vec<String>,
    held: Vec<TtTensor>,
}

fn on_card(device: &TtDevice, (dims, v): Values) -> TtTensor {
    let columns = *dims.last().expect("a parameter with a dimension");
    let shape = [v.len() / columns, columns];
    let t = Tensor::<TtBackend, 2>::from_data(TensorData::new(v, shape), device);
    let t = match dims.len() {
        1 => t.reshape([columns]).into_primitive().tensor(),
        _ => t.into_primitive().tensor(),
    };
    t.ensure_resident();
    t
}

fn primitive<const D: usize>(t: Tensor<TtBackend, D>) -> TtTensor {
    t.into_primitive().tensor()
}

impl<M: Module<TtBackend>> Weights<M> {
    /// The parameters of `model` under `prefix`, each replaced by a buffer of its own.
    fn of(model: M, prefix: &str, device: &TtDevice) -> Self {
        struct Take<'a> {
            prefix: &'a str,
            path: Vec<String>,
            device: &'a TtDevice,
            names: Vec<String>,
            held: Vec<TtTensor>,
        }
        impl ModuleMapper<TtBackend> for Take<'_> {
            fn enter_module(&mut self, name: &str, _: &str) {
                self.path.push(name.to_string());
            }
            fn exit_module(&mut self, _: &str, _: &str) {
                self.path.pop();
            }
            fn map_float<const D: usize>(
                &mut self,
                param: Param<Tensor<TtBackend, D>>,
            ) -> Param<Tensor<TtBackend, D>> {
                let name = self.path.join(".");
                let Some(name) = name.strip_prefix(self.prefix) else {
                    return param;
                };
                param.map(|t| {
                    let dims = t.dims().to_vec();
                    let zeros = vec![0f32; dims.iter().product()];
                    let t = on_card(self.device, (dims, zeros));
                    self.names.push(name.to_string());
                    self.held.push(t.clone());
                    Tensor::from_primitive(TensorPrimitive::Float(t))
                })
            }
        }
        let mut take = Take {
            prefix,
            path: Vec::new(),
            device,
            names: Vec::new(),
            held: Vec::new(),
        };
        let model = model.map(&mut take);
        Self {
            model,
            names: take.names,
            held: take.held,
        }
    }

    /// What `values` gives each parameter written over what is held.
    fn load(&self, device: &TtDevice, values: impl Fn(&str) -> Values) -> Result<(), TtError> {
        let new = self.names.iter().map(|n| on_card(device, values(n)));
        overwrite(&self.held, &new.collect::<Vec<_>>())
    }
}

impl Weights<Llama<TtBackend>> {
    fn llama(cfg: &LlamaConfig, device: &TtDevice) -> Self {
        // The table is no part of a layer.
        let one = LlamaConfig {
            layers: 1,
            vocab: 32,
            tied_head: true,
            ..*cfg
        };
        Self::of(Llama::new(&one, device), "layers.0.", device)
    }

    fn load_layer(
        &self,
        from: &Llama<Flex>,
        index: usize,
        device: &TtDevice,
    ) -> Result<(), TtError> {
        self.load(device, |n| from.values(&format!("layers.{index}.{n}")))
    }
}

/// `new` copied over `held`, on the card, each into its own buffer.
fn overwrite(held: &[TtTensor], new: &[TtTensor]) -> Result<(), TtError> {
    SharedStateTraces::<usize>::new(held.to_vec())?.write_state(new)
}

struct Site {
    trace: TracedInference,
    width: usize,
    /// `X'^T X'` and, where the target is refitted, `X'^T (X - X')`; and zeros to start them from.
    sums: Vec<TtTensor>,
    zeros: Vec<TtTensor>,
}

/// [`Products`] on a card that is attached for as long as this lives.
pub struct Card {
    device: TtDevice,
    align: bool,
    /// Sequences a replay takes.
    batch: usize,
    original: Weights<Llama<TtBackend>>,
    refined: Weights<Llama<TtBackend>>,
    sites: BTreeMap<String, Site>,
    step: Option<TracedInference>,
}

/// The sequences of `set` side by side.
fn side_by_side(set: &[Hidden]) -> (Vec<f32>, [usize; 3]) {
    let [_, t, hidden] = set[0].dims();
    let mut out = Vec::with_capacity(set.len() * t * hidden);
    for x in set {
        assert_eq!(x.dims(), [1, t, hidden], "sequences of one length");
        out.extend(x.to_data().to_vec::<f32>().expect("F32 activations"));
    }
    (out, [set.len(), t, hidden])
}

fn floats(o: OutputPayload) -> Result<Vec<f32>, String> {
    match o {
        OutputPayload::F32(v) => Ok(v),
        other => Err(format!("an output as {other:?}")),
    }
}

fn fail(what: &str) -> impl Fn(TtError) -> String + '_ {
    move |e| format!("{what}: {e}")
}

impl Card {
    /// For layers of `cfg`, `batch` sequences at a time, on the attached `device`.
    pub fn new(
        cfg: &LlamaConfig,
        device: TtDevice,
        batch: usize,
        align: bool,
    ) -> Result<Self, String> {
        // An accurate product of two 8,192-wide operands makes some 20 GB of intermediates.
        let reused = burn_tt::set_capture_reuse(device, true);
        reused.map_err(fail("reusing a capture's memory"))?;
        Ok(Self {
            device,
            align,
            batch,
            original: Weights::llama(cfg, &device),
            refined: Weights::llama(cfg, &device),
            sites: BTreeMap::new(),
            step: None,
        })
    }

    /// Both models' hidden states as the inputs of a trace to be captured.
    fn inputs(&self, original: &[Hidden], entering: &[Hidden]) -> [Tensor<TtBackend, 3>; 2] {
        [original, entering].map(|set| {
            let (v, dims) = side_by_side(set);
            let t = Tensor::from_data(TensorData::new(v, dims), &self.device);
            primitive::<3>(t.clone()).ensure_resident();
            t
        })
    }

    fn capture_site(&self, site: &str, x: [Tensor<TtBackend, 3>; 2]) -> Result<Site, String> {
        let (align, device) = (self.align, self.device);
        let width = {
            let seen = site_of(&self.refined.model, 0, x[1].clone(), site);
            seen.dims()[2]
        };
        let zeros = || -> Vec<TtTensor> {
            let some = 1 + usize::from(align);
            let zero = || on_card(&device, (vec![width; 2], vec![0f32; width * width]));
            (0..some).map(|_| zero()).collect()
        };
        let (sums, zeros) = (zeros(), zeros());
        let given = x.clone().map(primitive);
        let (trace, _) = TracedInference::capture_training(&[&given[0], &given[1]], || {
            let flat = |m: &Weights<Llama<TtBackend>>, x: &Tensor<TtBackend, 3>| {
                let t = site_of(&m.model, 0, x.clone(), site);
                let [n, t_, k] = t.dims();
                t.reshape([n * t_, k])
            };
            let sum = |i: usize| {
                Tensor::<TtBackend, 2>::from_primitive(TensorPrimitive::Float(sums[i].clone()))
            };
            let own = flat(&self.refined, &x[1]);
            let turned = own.clone().transpose();
            let exact =
                |a: Tensor<TtBackend, 2>, b| with_matmul_mode(MatmulMode::Accurate, || a.matmul(b));
            let mut new = vec![sum(0) + exact(turned.clone(), own.clone())];
            if align {
                let moved = flat(&self.original, &x[0]) - own;
                new.push(sum(1) + exact(turned, moved));
            }
            let new: Vec<TtTensor> = new.into_iter().map(primitive).collect();
            (
                new.clone(),
                new.into_iter().zip(sums.iter().cloned()).collect(),
            )
        })
        .map_err(fail(site))?;
        trace.set_name(site);
        Ok(Site {
            trace,
            width,
            sums,
            zeros,
        })
    }

    fn run(
        &self,
        trace: &TracedInference,
        original: &[Hidden],
        entering: &[Hidden],
        outputs: &[usize],
    ) -> Result<Vec<Vec<f32>>, String> {
        let inputs = [original, entering].map(|s| InputPayload::F32(side_by_side(s).0));
        let done = trace.run_outputs(inputs.into(), outputs);
        let done = done.map_err(fail("a replay"))?;
        done.outputs.into_iter().map(floats).collect()
    }
}

impl Products<Llama<Flex>> for Card {
    fn load(
        &mut self,
        index: usize,
        original: Option<&Llama<Flex>>,
        refined: &Llama<Flex>,
    ) -> Result<(), String> {
        if let Some(m) = original {
            let done = self.original.load_layer(m, index, &self.device);
            done.map_err(fail("the original's weights"))?;
        }
        let done = self.refined.load_layer(refined, index, &self.device);
        done.map_err(fail("the quantized weights"))
    }

    fn moment(
        &mut self,
        site: &str,
        original: &[Hidden],
        entering: &[Hidden],
    ) -> Result<Moment, String> {
        let n = self.batch;
        if !self.sites.contains_key(site) {
            let x = self.inputs(&original[..n], &entering[..n]);
            let captured = self.capture_site(site, x)?;
            self.sites.insert(site.to_string(), captured);
        }
        let s = &self.sites[site];
        overwrite(&s.sums, &s.zeros).map_err(fail("clearing a sum"))?;
        let batches = original.len() / n;
        let mut sums = Vec::new();
        for (i, (o, e)) in original.chunks(n).zip(entering.chunks(n)).enumerate() {
            let all: Vec<usize> = (0..s.sums.len()).collect();
            let wanted = if i + 1 == batches { &all[..] } else { &[] };
            sums = self.run(&s.trace, o, e, wanted)?;
        }
        let mut sums = sums.into_iter();
        Ok(Moment {
            width: s.width,
            own: sums.next().ok_or("no sequences")?,
            cross: sums.next(),
        })
    }

    fn step(
        &mut self,
        original: &[Hidden],
        entering: &[Hidden],
    ) -> Result<(Vec<Hidden>, Vec<Hidden>), String> {
        let n = self.batch;
        if self.step.is_none() {
            let x = self.inputs(&original[..n], &entering[..n]);
            let given = x.clone().map(primitive);
            let (trace, _) = TracedInference::capture_training(&[&given[0], &given[1]], || {
                let [o, e] = x.clone();
                let run = |m: &Weights<Llama<TtBackend>>, x| {
                    let y = m.model.whole_layer(0, x, None);
                    let [n, t, hidden] = y.dims();
                    primitive(y.reshape([n * t, hidden]))
                };
                (
                    vec![run(&self.original, o), run(&self.refined, e)],
                    Vec::new(),
                )
            })
            .map_err(fail("the step to the next layer"))?;
            trace.set_name("step");
            self.step = Some(trace);
        }
        let trace = self.step.as_ref().expect("just captured");
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for (o, e) in original.chunks(n).zip(entering.chunks(n)) {
            let dims = o[0].dims();
            let out = self.run(trace, o, e, &[0, 1])?;
            for (v, to) in out.iter().zip([&mut a, &mut b]) {
                to.extend(
                    v.chunks(dims[1] * dims[2])
                        .map(|v| Hidden::from_data(TensorData::new(v.to_vec(), dims), &FlexDevice)),
                );
            }
        }
        Ok((a, b))
    }
}

/// The most sequences a replay can take of `n`, all of one length: a divisor of `n`, up to 8.
pub fn batch_of(n: usize) -> usize {
    (1..=8).rev().find(|b| n % b == 0).unwrap_or(1)
}

/// A parameter of a layer of the model being calibrated, by index and path within the layer.
type Parameter<'a> = Box<dyn Fn(usize, &str) -> Values + 'a>;
/// Runs a held layer as layer `index` over whole sequences, showing what its matrices read.
type Run<M> = Box<
    dyn Fn(
        &M,
        usize,
        Tensor<TtBackend, 3>,
        &mut dyn FnMut(&'static str, &Tensor<TtBackend, 3>),
    ) -> Tensor<TtBackend, 3>,
>;

/// The second moment of one site, summed on the card in square blocks of its lower triangle: a block's
/// intermediates are many times its size, and whole they would not fit for a wide site.
struct Summed {
    trace: TracedInference,
    width: usize,
    /// Rows and columns of each block's first input, and their counts.
    blocks: Vec<([usize; 2], [usize; 2])>,
}

/// [`Activations`] on a card that is attached for as long as this lives, of a model whose layers are
/// alike but for a few kinds (`kind`), each a trace of its own.
///
/// A layer's trace leaves what every site saw on the card, where the sites' own traces add it to their
/// sums: so nothing but hidden states and the finished sums crosses to the host.
pub struct Calibrator<'a, M> {
    device: TtDevice,
    batch: usize,
    side: usize,
    weights: Weights<M>,
    parameter: Parameter<'a>,
    kind: Box<dyn Fn(usize) -> usize + 'a>,
    run: Run<M>,
    /// What each site saw in the last batch, `[n t, width]`, which every trace reads and writes.
    seen: Option<BTreeMap<&'static str, TtTensor>>,
    layers: BTreeMap<usize, TracedInference>,
    sums: BTreeMap<&'static str, Summed>,
}

/// Inputs a side of a [`Calibrator`]'s blocks: an accurate product of two operands of 5,000 by 4,096
/// makes about 5 GB of intermediates.
pub const SIDE: usize = 4992;

/// `width` in pieces of whole tiles, at most `side` each and as even as tiles allow.
fn pieces(width: usize, side: usize) -> Vec<[usize; 2]> {
    let step = width.div_ceil(width.div_ceil(side)).next_multiple_of(32);
    let at = (0..width).step_by(step);
    at.map(|i| [i, step.min(width - i)]).collect()
}

impl<'a, M: Module<TtBackend>> Calibrator<'a, M> {
    /// For layers shaped as `layer`, `batch` sequences at a time, on the attached `device`.
    pub fn new(
        layer: M,
        device: TtDevice,
        batch: usize,
        side: usize,
        parameter: Parameter<'a>,
        kind: Box<dyn Fn(usize) -> usize + 'a>,
        run: Run<M>,
    ) -> Result<Self, String> {
        let reused = burn_tt::set_capture_reuse(device, true);
        reused.map_err(fail("reusing a capture's memory"))?;
        Ok(Self {
            device,
            batch,
            side,
            weights: Weights::of(layer, "", &device),
            parameter,
            kind,
            run,
            seen: None,
            layers: BTreeMap::new(),
            sums: BTreeMap::new(),
        })
    }

    fn capture_layer(&mut self, index: usize, set: &[Hidden]) -> Result<TracedInference, String> {
        let (v, dims) = side_by_side(set);
        let [n, t, hidden] = dims;
        let x = Tensor::<TtBackend, 3>::from_data(TensorData::new(v, dims), &self.device);
        let given = primitive(x.clone());
        given.ensure_resident();
        let flat = |t: &Tensor<TtBackend, 3>| {
            let [n, t_, width] = t.dims();
            t.clone().reshape([n * t_, width])
        };
        if self.seen.is_none() {
            let mut widths = Vec::new();
            (self.run)(&self.weights.model, index, x.clone(), &mut |site, t| {
                widths.push((site, t.dims()[2]));
            });
            let empty =
                |width| on_card(&self.device, (vec![n * t, width], vec![0.0; n * t * width]));
            let seen = widths.into_iter().map(|(site, w)| (site, empty(w)));
            self.seen = Some(seen.collect());
        }
        let held = self.seen.as_ref().expect("just made");
        let (trace, _) = TracedInference::capture_training(&[&given], || {
            let mut state = Vec::new();
            let y = (self.run)(&self.weights.model, index, x.clone(), &mut |site, t| {
                state.push((primitive(flat(t)), held[site].clone()));
            });
            (vec![primitive(y.reshape([n * t, hidden]))], state)
        })
        .map_err(fail("a layer"))?;
        trace.set_name("layer");
        Ok(trace)
    }

    fn capture_sum(&self, site: &'static str) -> Result<Summed, String> {
        let seen = self.seen.as_ref().expect("a layer has run")[site].clone();
        let seen = Tensor::<TtBackend, 2>::from_primitive(TensorPrimitive::Float(seen));
        let [rows, width] = seen.dims();
        let pieces = pieces(width, self.side);
        let blocks: Vec<_> = (0..pieces.len())
            .flat_map(|i| (0..=i).map(move |j| (i, j)))
            .collect();
        let zeros = |(i, j): &(usize, usize)| {
            let (r, c) = (pieces[*i][1], pieces[*j][1]);
            on_card(&self.device, (vec![r, c], vec![0.0; r * c]))
        };
        let sums: Vec<TtTensor> = blocks.iter().map(zeros).collect();
        // 0 starts the sums, 1 goes on with them.
        let keep = on_card(&self.device, (vec![1, 1], vec![0.0]));
        let (trace, _) = TracedInference::capture_training(&[&keep], || {
            let of = |t: &TtTensor| {
                Tensor::<TtBackend, 2>::from_primitive(TensorPrimitive::Float(t.clone()))
            };
            let cut = |[at, n]: [usize; 2]| seen.clone().slice([0..rows, at..at + n]);
            let new: Vec<TtTensor> = blocks
                .iter()
                .zip(&sums)
                .map(|(&(i, j), sum)| {
                    let (a, b) = (cut(pieces[i]).transpose(), cut(pieces[j]));
                    let part = with_matmul_mode(MatmulMode::Accurate, || a.matmul(b));
                    primitive(of(sum) * of(&keep) + part)
                })
                .collect();
            (new.clone(), new.into_iter().zip(sums.clone()).collect())
        })
        .map_err(fail(site))?;
        trace.set_name(site);
        let blocks = blocks.iter().map(|&(i, j)| (pieces[i], pieces[j]));
        Ok(Summed {
            trace,
            width,
            blocks: blocks.collect(),
        })
    }
}

impl Summed {
    fn add(&self, start: bool, read: bool) -> Result<Vec<Vec<f32>>, String> {
        let keep = InputPayload::F32(vec![f32::from(u8::from(!start))]);
        let wanted: Vec<usize> = (0..self.blocks.len()).filter(|_| read).collect();
        let done = self.trace.run_outputs(vec![keep], &wanted);
        let done = done.map_err(fail("a sum's replay"))?;
        done.outputs.into_iter().map(floats).collect()
    }

    /// The whole matrix, its lower triangle written, from its blocks.
    fn whole(&self, blocks: &[Vec<f32>]) -> Vec<f32> {
        let mut out = vec![0f32; self.width * self.width];
        for (&([top, _], [left, n]), block) in self.blocks.iter().zip(blocks) {
            for (r, row) in block.chunks(n).enumerate() {
                out[(top + r) * self.width + left..][..n].copy_from_slice(row);
            }
        }
        out
    }
}

impl<M: Module<TtBackend>> Activations for Calibrator<'_, M> {
    fn layer(
        &mut self,
        index: usize,
        hidden: &mut [Hidden],
    ) -> Result<BTreeMap<String, calibrate::Moment>, String> {
        let n = self.batch;
        if hidden.len() % n != 0 {
            return Err(format!("{} sequences, {n} at a time", hidden.len()));
        }
        let parameter = |name: &str| (self.parameter)(index, name);
        let loaded = self.weights.load(&self.device, parameter);
        loaded.map_err(fail("a layer's weights"))?;
        let kind = (self.kind)(index);
        if !self.layers.contains_key(&kind) {
            let trace = self.capture_layer(index, &hidden[..n])?;
            self.layers.insert(kind, trace);
        }
        if self.sums.is_empty() {
            let sites = self.seen.as_ref().expect("a layer was captured").keys();
            for site in sites.copied().collect::<Vec<_>>() {
                let summed = self.capture_sum(site)?;
                self.sums.insert(site, summed);
            }
        }
        let batches = hidden.len() / n;
        let tokens = hidden.iter().map(|x| x.dims()[1]).sum();
        let mut moments = BTreeMap::new();
        for (i, some) in hidden.chunks_mut(n).enumerate() {
            let (v, dims) = side_by_side(some);
            let done = self.layers[&kind].run_outputs(vec![InputPayload::F32(v)], &[0]);
            let done = done.map_err(fail("a layer's replay"))?;
            let out = done.outputs.into_iter().next().ok_or("no output")?;
            for (x, y) in some.iter_mut().zip(floats(out)?.chunks(dims[1] * dims[2])) {
                *x = Hidden::from_data(TensorData::new(y.to_vec(), x.dims()), &FlexDevice);
            }
            for (site, summed) in &self.sums {
                let last = i + 1 == batches;
                let blocks = summed.add(i == 0, last)?;
                if last {
                    let moment = calibrate::Moment {
                        width: summed.width,
                        tokens,
                        sum: summed.whole(&blocks),
                    };
                    moments.insert(site.to_string(), moment);
                }
            }
        }
        Ok(moments)
    }
}
