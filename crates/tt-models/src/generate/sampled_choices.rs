//! Sampled choices made on the card from a trace's logits, each captured at its first pick.

use burn::tensor::{Tensor, TensorData, TensorPrimitive};
use burn_tt::{InputPayload, TtBackend, TtTensor};

use super::sampler::{choose_with, cut_offs, gumbel_values, Draws, Sampler, SamplerInputs};
use super::trace_io::token;
#[cfg(doc)]
use super::traced::TracedGenerator;
use super::GenerateError;

/// Sampler traces, by the trace whose logits they read (its address, fixed for the generator's
/// life) and the cut-offs.
type SamplerTraces =
    std::collections::HashMap<(usize, bool, bool), Option<burn_tt::TracedInference>>;

/// The sampled choices ([`choose_with`]) made on the card from the logits a trace left in its first
/// output: [`TracedGenerator`]'s, and a [`crate::pipeline::TracedPipeline`]'s last stage's.
pub(crate) struct SampledChoices {
    /// The choice captured after each trace, by the trace and the cut-offs its sampler applies
    /// ([`cut_offs`]): reading the logits the trace leaves in its output, its inputs the noise and
    /// the parameters, its output the token. Captured at a trace's first sampled pick; `None` where
    /// the capture was refused, whose picks stay eager.
    traces: std::cell::RefCell<SamplerTraces>,
    /// Whether sampled picks replay their captured choices.
    capture: std::cell::Cell<bool>,
}

impl SampledChoices {
    pub(crate) fn new() -> Self {
        Self {
            traces: Default::default(),
            capture: std::cell::Cell::new(true),
        }
    }

    pub(crate) fn set_capture(&self, on: bool) {
        self.capture.set(on);
    }

    /// The choices captured so far, and those whose capture was refused.
    pub(crate) fn counts(&self) -> (usize, usize) {
        let s = self.traces.borrow();
        let captured = s.values().filter(|t| t.is_some()).count();
        (captured, s.len() - captured)
    }

    /// The token `sampler`, which draws, chooses from the `logits` that the last replay of the trace
    /// `of` left on the card, its noise read from `draws`. Only the token is read back.
    pub(crate) fn choose(
        &self,
        (of, logits): (usize, TtTensor),
        sampler: &Sampler,
        draws: &mut Draws,
    ) -> Result<i32, GenerateError> {
        // On two cards a column-parallel head leaves its logits split by columns: the captured
        // choice holds their join, each of its replays joining this replay's columns.
        let x = Tensor::<TtBackend, 2>::from_primitive(TensorPrimitive::Float(logits));
        let vocab = x.dims()[1];
        let (k, p) = cut_offs(sampler, vocab);
        let key = (of, k, p);
        let (noise, layout) = gumbel_values(draws, vocab, sampler);
        let values = SamplerInputs::<TtBackend>::values(sampler, vocab);
        // A replay of the choice captured after this trace: the noise and the parameters written,
        // the token read back, no host work an op.
        let capture = self.capture.get();
        if let Some(Some(chosen)) = self.traces.borrow().get(&key).filter(|_| capture) {
            let mut payloads = vec![InputPayload::F32(noise)];
            payloads.extend(values.iter().map(|&v| InputPayload::F32(vec![v])));
            return token(chosen.run_outputs(payloads, &[0])?.outputs);
        }
        let device = x.device();
        let g = Tensor::<TtBackend, 2>::from_data(TensorData::new(noise, layout), &device);
        let params = SamplerInputs::<TtBackend>::of(sampler, vocab, &device);
        let tried = self.traces.borrow().contains_key(&key);
        if capture && !tried {
            // The first sampled pick after this trace: the choice captured (its run is this
            // pick), its inputs the noise and the parameters; refused, it stays eager.
            let native = |t: &Tensor<TtBackend, 2>| match t.clone().into_primitive() {
                TensorPrimitive::Float(t) => t,
                TensorPrimitive::QFloat(_) => unreachable!("the sampler's inputs are F32"),
            };
            let mut held = vec![native(&g), native(&params.inv_temperature)];
            held.extend(params.top_k.iter().map(native));
            held.extend(params.top_p.iter().map(native));
            let refs: Vec<&burn_tt::TtTensor> = held.iter().collect();
            let captured = burn_tt::TracedInference::capture(&refs, || {
                vec![choose_with(x.clone(), &params, g.clone()).into_primitive()]
            });
            match captured {
                Ok((chosen, out)) => {
                    self.traces.borrow_mut().insert(key, Some(chosen));
                    return token(out);
                }
                Err(e) => {
                    if std::env::var_os("TT_MODELS_TRACE").is_some() {
                        eprintln!("the sampled choice stays eager: its capture was refused: {e}");
                    }
                    self.traces.borrow_mut().insert(key, None);
                }
            }
        }
        let next = choose_with(x, &params, g);
        Ok(next
            .into_data()
            .to_vec::<i32>()
            .map_err(|e| GenerateError::Refused(format!("a sampled token came back as {e:?}")))?[0])
    }
}
