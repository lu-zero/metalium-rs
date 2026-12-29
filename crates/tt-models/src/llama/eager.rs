//! Eager passes over a growing [`KvCache`], and generation with them: the reference.

use burn::tensor::backend::Backend;
use burn::tensor::{DType, Int, Tensor, TensorData};

use super::cache::{KvCache, LayerCache, Write};
use super::config::Precision;
use super::layer::{normed, ActFn};
use super::Llama;
use crate::generate::{argmax, Generation};
use crate::rope::Rope;

impl<B: Backend> Llama<B> {
    /// An empty cache for `max_len` positions of one sequence.
    pub fn cache(&self, max_len: usize, dtype: DType, device: &B::Device) -> KvCache<B> {
        let shape = [1, self.config.kv_heads, max_len, self.config.head_dim];
        KvCache {
            layers: self
                .layers
                .iter()
                .map(|_| LayerCache {
                    k: Tensor::zeros(shape, (device, dtype)),
                    v: Tensor::zeros(shape, (device, dtype)),
                })
                .collect(),
            len: 0,
            max_len,
            act: None,
        }
    }

    /// The logits `[1, vocab]` after the last of `tokens` (`[1, t]`), which are appended to
    /// `cache`. Either a prompt into an empty cache, or one token into a filled one.
    pub fn forward(
        &self,
        tokens: Tensor<B, 2, Int>,
        cache: &mut KvCache<B>,
        dtype: DType,
    ) -> Tensor<B, 2> {
        let x = self.embed(tokens);
        self.forward_embedded(x, cache, dtype)
    }

    /// [`Self::forward`] from the embedded tokens `[1, t, hidden]`: everything after the table
    /// lookup. It exists to time the model apart from the lookup (`silicon_bench_models`).
    pub fn forward_embedded(
        &self,
        mut x: Tensor<B, 3>,
        cache: &mut KvCache<B>,
        dtype: DType,
    ) -> Tensor<B, 2> {
        let [n, t, _] = x.dims();
        assert_eq!(n, 1, "one sequence at a time");
        let start = cache.len;
        assert!(
            start == 0 || t == 1,
            "a cache holding {start} positions takes one token, not {t}"
        );
        assert!(start + t <= cache.max_len, "the cache is full");
        let device = x.device();

        if x.dtype() != dtype {
            x = x.cast(dtype);
        }
        let cfg = &self.config;
        let rope = Rope::new(start, t, cfg.head_dim, cfg.rope_theta, dtype, &device);
        let act = cache.act.clone();
        let write = Write::At(start);
        for (index, (layer, c)) in self.layers.iter().zip(cache.layers.iter_mut()).enumerate() {
            let (y, k, v) = layer.forward(
                cfg,
                x,
                &rope,
                &c.k,
                &c.v,
                &write,
                index,
                act.as_ref(),
                self.operand,
            );
            (x, c.k, c.v) = (y, k, v);
        }
        cache.len += t;
        self.head(x, t)
    }

    /// Layer `index` alone over a whole sequence `x` (`[1, t, hidden]`) from position 0, its
    /// activations passed through `act`: what a run a layer at a time is made of
    /// ([`Self::whole_logits`] ends it), so that many sequences go through one layer before the next.
    pub fn whole_layer(
        &self,
        index: usize,
        x: Tensor<B, 3>,
        act: Option<&ActFn<B>>,
    ) -> Tensor<B, 3> {
        let [n, t, _] = x.dims();
        let (cfg, dtype, device) = (&self.config, x.dtype(), x.device());
        let rope = Rope::new(0, t, cfg.head_dim, cfg.rope_theta, dtype, &device);
        let shape = [n, cfg.kv_heads, t, cfg.head_dim];
        let empty = Tensor::zeros(shape, (&device, self.kv.unwrap_or(dtype)));
        let write = Write::At(0);
        self.layers[index]
            .forward(
                cfg,
                x,
                &rope,
                &empty,
                &empty,
                &write,
                index,
                act,
                self.operand,
            )
            .0
    }

    /// The logits `[t, vocab]` after every position of the last layer's output `x` (`[1, t,
    /// hidden]`).
    pub fn whole_logits(&self, x: Tensor<B, 3>) -> Tensor<B, 2> {
        let [n, t, hidden] = x.dims();
        self.project_out(normed(&self.norm, x).reshape([n * t, hidden]))
    }
}

fn ids<B: Backend>(tokens: &[i32], device: &B::Device) -> Tensor<B, 2, Int> {
    Tensor::from_data(TensorData::new(tokens.to_vec(), [1, tokens.len()]), device)
}

impl<B: Backend> Llama<B> {
    /// Greedy decoding: `steps` tokens after `prompt`, each chosen from the previous step's logits.
    pub fn generate(
        &self,
        prompt: &[i32],
        steps: usize,
        precision: Precision,
        device: &B::Device,
    ) -> Generation {
        self.generate_with(prompt, steps, precision, None, device)
    }

    /// [`Self::generate`] with named activations passed through `act`.
    pub fn generate_with(
        &self,
        prompt: &[i32],
        steps: usize,
        precision: Precision,
        act: Option<ActFn<B>>,
        device: &B::Device,
    ) -> Generation {
        assert!(steps >= 1);
        let dtype = precision.dtype();
        let mut cache = self.cache(prompt.len() + steps, dtype, device);
        if let Some(act) = act {
            cache = cache.with_activations(act);
        }
        let mut out = Generation {
            times: Vec::new(),
            tokens: Vec::with_capacity(steps),
            logits: Vec::with_capacity(steps),
        };
        out.step(|| self.forward(ids(prompt, device), &mut cache, dtype));
        for step in 0..steps {
            let next = argmax(out.logits.last().expect("one prediction per step")) as i32;
            out.tokens.push(next);
            if step + 1 < steps {
                out.step(|| self.forward(ids(&[next], device), &mut cache, dtype));
            }
        }
        out
    }

    /// The predictions after `prompt` and after each prefix of `continuation`, feeding the
    /// continuation's own tokens, so two backends are compared on the same inputs at every step
    /// however their own argmax would have gone.
    pub fn forced(
        &self,
        prompt: &[i32],
        continuation: &[i32],
        precision: Precision,
        device: &B::Device,
    ) -> Generation {
        self.forced_with(prompt, continuation, precision, None, device)
    }

    /// [`Self::forced`] with named activations passed through `act`.
    pub fn forced_with(
        &self,
        prompt: &[i32],
        continuation: &[i32],
        precision: Precision,
        act: Option<ActFn<B>>,
        device: &B::Device,
    ) -> Generation {
        let dtype = precision.dtype();
        let mut cache = self.cache(prompt.len() + continuation.len() + 1, dtype, device);
        if let Some(act) = act {
            cache = cache.with_activations(act);
        }
        let mut out = Generation {
            times: Vec::new(),
            tokens: continuation.to_vec(),
            logits: Vec::with_capacity(continuation.len() + 1),
        };
        out.step(|| self.forward(ids(prompt, device), &mut cache, dtype));
        for &token in continuation {
            out.step(|| self.forward(ids(&[token], device), &mut cache, dtype));
        }
        out
    }
}

impl<B: Backend> crate::generate::EagerDecoder<B> for Llama<B> {
    fn generate(
        &self,
        prompt: &[i32],
        steps: usize,
        precision: Precision,
        device: &B::Device,
    ) -> Generation {
        Llama::generate(self, prompt, steps, precision, device)
    }

    fn forced(
        &self,
        prompt: &[i32],
        continuation: &[i32],
        precision: Precision,
        device: &B::Device,
    ) -> Generation {
        Llama::forced(self, prompt, continuation, precision, device)
    }
}
