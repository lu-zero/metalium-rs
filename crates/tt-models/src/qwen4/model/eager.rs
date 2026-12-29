//! [`Qwen4`] over a growing [`State`]: the host model's pass, its routed experts among it.

use burn::tensor::activation::sigmoid;
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Int, Tensor, TensorData};

use super::super::hyper::write;
use super::loader::section;
use super::{Qwen4, State};
use crate::fp8::bf16;
use crate::generate::{eager_tokens, EagerDecoder, Generation};
use crate::llama::{project, Precision};
use crate::moe::{bank_experts, dense_experts, routed_experts_swiglu, softmax_routing, swiglu};
use crate::qwen35::{LayerState, Qwen35Config};
use crate::rope::Rope;
use crate::short_conv::After;

impl<B: Backend> Qwen4<B> {
    /// An empty state for `max_len` positions: keys and values in `dtype`, the DeltaNets'
    /// convolution inputs in their taps' dtype, every recurrent and n-gram state and the indexers'
    /// keys in F32.
    pub fn state(&self, max_len: usize, dtype: DType, device: &B::Device) -> State<B> {
        let m = &self.config.mixer;
        let layers = self
            .layers
            .iter()
            .map(|layer| match &layer.linear_attn {
                Some(_) => LayerState::Recurrent {
                    conv: Tensor::zeros([1, m.conv_kernel - 1, m.conv_dim()], (device, DType::F32)),
                    s: Tensor::zeros(
                        [1, m.linear_v_heads, m.linear_k_dim, m.linear_v_dim],
                        (device, DType::F32),
                    ),
                },
                None => {
                    let shape = [1, m.kv_heads, max_len, m.head_dim];
                    LayerState::Attention {
                        k: Tensor::zeros(shape, (device, dtype)),
                        v: Tensor::zeros(shape, (device, dtype)),
                    }
                }
            })
            .collect();
        let ple_conv = self
            .layers
            .iter()
            .find_map(|l| l.ple.as_ref())
            .map(|ple| ple.state(1, device));
        let index_keys = match max_len > self.config.dense_limit() {
            true => self
                .layers
                .iter()
                .filter(|l| l.indexer.is_some())
                .map(|_| {
                    Tensor::zeros(
                        [1, 1, max_len, self.config.indexer_dim],
                        (device, DType::F32),
                    )
                })
                .collect(),
            false => Vec::new(),
        };
        State {
            layers,
            ple_conv,
            ngram: self.hash.context(),
            index_keys,
            len: 0,
            max_len,
        }
    }

    /// The n-gram rows of `tokens` after `state`'s, `[1, t, ple_dim]` in F32 (the BF16 lookups
    /// widened exactly). The one host computation the model has (ADR 0007).
    fn ngram_rows(&self, tokens: &[u32], state: &mut State<B>, device: &B::Device) -> Tensor<B, 3> {
        let table = self
            .table
            .as_ref()
            .expect("the n-gram table (Qwen4::pretrained)");
        let ids = self.hash.ids(&mut state.ngram, tokens);
        let rows: Vec<f32> = table.lookup(&ids).into_iter().map(bf16).collect();
        Tensor::from_data(
            TensorData::new(rows, [1, tokens.len(), self.config.ple_dim]),
            device,
        )
    }

    /// The MoE's output `[1, t, hidden]` for `x` (`[1, t, hidden]`) at layer `index` of those here.
    ///
    /// The router's logits are F32, as the reference's: under the reference contract on the card
    /// each a column of F32 products summed on the SFPU, bit for bit the composition, not the
    /// Matrix Unit's product, whose TF32 operands move a logit enough to swap the 8th expert for
    /// the 9th where their scores are that close (as Inkling's router, `inkling::route`). Under
    /// the performance contract (ADR 0008) a prompt chunk's logits are one matmul on the Matrix
    /// Unit (TF32 operands, HiFi4). The routed experts are the bank's on the host, the dense
    /// matrices' routed form on the card.
    pub(super) fn moe(&self, index: usize, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [n, t, h] = x.dims();
        let cfg = &self.config;
        let moe = &self.layers[index].mlp;
        let dev = x.device();
        let router = section::<B>(&dev, "router");
        let flat = x.clone().reshape([n * t, h]).cast(DType::F32);
        // `[hidden, experts]`.
        let weight = moe.gate.weight.val().cast(DType::F32);
        // The logits under the performance contract: one matmul on the Matrix Unit (TF32 operands,
        // `MatmulMode::Fast`, HiFi4), where the SFPU's F32 products took ~2.4 ms a layer a 1,024-row
        // chunk (profile `1797911835`; 4L 8k prefill -6.3%, 0.29% of rows' expert sets changed, all near
        // ties) and 36 us a layer a decode step (25 now, `1798075353`). Under the reference contract
        // every row's logits as one op on the card where it takes them (`burn_tt::row_products`, bit for
        // bit this composition), else a row at a time.
        let matrix = self.numerics == Some(burn_tt::Numerics::Performance);
        let logits = match matrix {
            true => flat.clone().matmul(weight.clone()),
            false => burn_tt::row_products(&flat, &weight).unwrap_or_else(|| {
                Tensor::cat(
                    (0..n * t)
                        .map(|i| {
                            (flat.clone().narrow(0, i, 1).reshape([h, 1]) * weight.clone())
                                .sum_dim(0)
                        })
                        .collect(),
                    0,
                )
            }),
        };
        if matrix && router_compare() {
            compare_router(index, &logits, &flat, &weight, cfg.top_k);
        }
        let routing = softmax_routing(logits, cfg.top_k, true);
        drop(router);
        let _experts = section::<B>(&dev, "experts");
        let routed = match (&self.bank, moe.dense.as_slice()) {
            (Some(bank), _) => bank_experts(
                flat,
                &routing,
                cfg.expert_ff,
                &|e| bank.expert(self.span.start + index, e),
                &swiglu,
            ),
            (None, [one]) => {
                match routed_experts_swiglu(self.layout(), one, flat.clone(), &routing) {
                    Some(y) => y,
                    None => dense_experts(self.layout(), &moe.dense, flat, &routing, &swiglu),
                }
            }
            (None, []) => panic!("layer {index}'s experts: a bank (Qwen4::pretrained) or dense"),
            (None, chunks) => dense_experts(self.layout(), chunks, flat, &routing, &swiglu),
        };
        let _shared = section::<B>(&dev, "shared");
        let shared = moe.shared_expert.forward(x.clone()).cast(DType::F32);
        let gate = sigmoid(project(x, &moe.shared_expert_gate).cast(DType::F32));
        routed.reshape([n, t, h]) + gate * shared
    }

    /// The streams `[1, t, hc_count * hidden]` after every layer, for `tokens` following
    /// `state`'s positions, which they are appended to.
    pub fn streams(&self, tokens: &[u32], state: &mut State<B>) -> Tensor<B, 3> {
        self.streams_each(tokens, state, &mut |_, _| {})
    }

    /// [`Self::streams`], showing `each` the streams before every layer, with the layer's index.
    pub fn streams_each(
        &self,
        tokens: &[u32],
        state: &mut State<B>,
        each: &mut dyn FnMut(usize, &Tensor<B, 3>),
    ) -> Tensor<B, 3> {
        let cfg = &self.config;
        let m = &cfg.mixer;
        let t = tokens.len();
        let start = state.len;
        assert!(start + t <= state.max_len, "the state is full");
        let device = self.device();
        let ids: Vec<i32> = tokens.iter().map(|&x| x as i32).collect();
        let ids = Tensor::<B, 2, Int>::from_data(TensorData::new(ids, [1, t]), &device);
        let mut x = self.embedded(ids);
        let rope = Rope::new(start, t, m.rotary_dim, m.rope_theta, DType::F32, &device);
        let rows = (self.host_rows_width() > 0).then(|| self.ngram_rows(tokens, state, &device));
        let total = start + t;
        let sparse = total > cfg.dense_limit();
        // The indexers' keys rotate at their groups' first positions: rows of the attention's table.
        let table = (!state.index_keys.is_empty())
            .then(|| Rope::new(0, total, m.rotary_dim, m.rope_theta, DType::F32, &device));
        let mut attention = 0;
        let mut pending_mlp: Option<(Tensor<B, 3>, Tensor<B, 3>)> = None;
        for (i, layer) in self.layers.iter().enumerate() {
            if let Some(ple) = &layer.ple {
                let conv = state.ple_conv.as_mut().expect("an n-gram state");
                let rows = rows.clone().expect("n-gram rows");
                let delta = match pending_mlp.take() {
                    Some((y, w)) => {
                        let (x_next, delta) =
                            ple.write_and_forward(x, y, w, rows, conv, &After::Advanced);
                        x = x_next;
                        each(i, &x);
                        delta
                    }
                    None => {
                        each(i, &x);
                        ple.forward(x.clone(), rows, conv, &After::Advanced)
                    }
                };
                x = x + delta;
            }
            let (h, w) = match pending_mlp.take() {
                Some((y, w_prev)) => {
                    let (x_next, h, w) = layer.attn_hyper_connection.write_and_read(x, y, w_prev);
                    x = x_next;
                    each(i, &x);
                    (h, w)
                }
                None => {
                    if layer.ple.is_none() {
                        each(i, &x);
                    }
                    layer.attn_hyper_connection.read(x.clone())
                }
            };
            let y = match (&mut state.layers[i], &layer.linear_attn, &layer.self_attn) {
                (LayerState::Recurrent { conv, s }, Some(net), None) => {
                    net.forward(m, h, conv, s, None, self.delta_blocks)
                }
                (LayerState::Attention { k, v }, None, Some(attn)) => {
                    let unselected = match (&layer.indexer, &table) {
                        (Some(indexer), Some(table)) => {
                            let cached = &mut state.index_keys[attention];
                            let (keys, q) = indexer.project(cfg, h.clone(), &rope, sparse);
                            let d = cfg.indexer_dim;
                            *cached = cached
                                .clone()
                                .slice_assign([0..1, 0..1, start..total, 0..d], keys);
                            q.map(|q| {
                                let visible =
                                    Tensor::arange(start as i64 + 1..total as i64 + 1, &device);
                                let keys = cached.clone().slice([0..1, 0..1, 0..total, 0..d]);
                                let grouped = indexer.pool_prefix(cfg, keys, table);
                                indexer.unselected(cfg, q, grouped, total, visible)
                            })
                        }
                        _ => None,
                    };
                    attention += 1;
                    attn.forward(m, h, &rope, start, k, v, unselected)
                }
                _ => unreachable!("a layer's state is of its mixer's kind"),
            };
            let (x_next, h, w) =
                layer
                    .mlp_hyper_connection
                    .write_and_read(x, y, w.expect("a block's read"));
            x = x_next;
            let y = self.moe(i, h);
            pending_mlp = Some((y, w.expect("a block's read")));
        }
        if let Some((y, w)) = pending_mlp {
            x = write(x, y, w);
        }
        state.len += t;
        x
    }

    /// The head's input `[1, t, hidden]`: the mixer's read of the streams.
    pub fn mixed(&self, streams: Tensor<B, 3>) -> Tensor<B, 3> {
        let mixer = self.hyper_connection_mixer.as_ref();
        mixer.expect("the last layers' mixer").read(streams).0
    }

    /// The logits `[1, vocab]` after the last of `tokens`, which are appended to `state`.
    pub fn forward(&self, tokens: &[u32], state: &mut State<B>) -> Tensor<B, 2> {
        let t = tokens.len();
        let h = self.config.mixer.hidden;
        let x = self.mixed(self.streams(tokens, state));
        let last = x.slice([0..1, t - 1..t, 0..h]).reshape([1, h]);
        last.matmul(self.head_weight())
    }

    /// The logits `[t, vocab]` at every position of `tokens`, appended to `state`.
    pub fn forward_all(&self, tokens: &[u32], state: &mut State<B>) -> Tensor<B, 2> {
        let t = tokens.len();
        let h = self.config.mixer.hidden;
        let x = self.mixed(self.streams(tokens, state)).reshape([t, h]);
        x.matmul(self.head_weight())
    }

    /// The mixer configuration, for gates that compare layer by layer.
    pub fn mixer_config(&self) -> &Qwen35Config {
        &self.config.mixer
    }
}

impl<B: Backend> EagerDecoder<B> for Qwen4<B> {
    fn generate(
        &self,
        prompt: &[i32],
        steps: usize,
        precision: Precision,
        device: &B::Device,
    ) -> Generation {
        let mut state = self.state(prompt.len() + steps, precision.dtype(), device);
        eager_tokens(prompt, steps, None, |ids| {
            self.forward(&host_ids(ids), &mut state)
        })
    }

    fn forced(
        &self,
        prompt: &[i32],
        continuation: &[i32],
        precision: Precision,
        device: &B::Device,
    ) -> Generation {
        let mut state = self.state(
            prompt.len() + continuation.len() + 1,
            precision.dtype(),
            device,
        );
        eager_tokens(prompt, 0, Some(continuation), |ids| {
            self.forward(&host_ids(ids), &mut state)
        })
    }
}

pub(super) fn host_ids(ids: &[i32]) -> Vec<u32> {
    ids.iter()
        .map(|&v| u32::try_from(v).expect("a token id"))
        .collect()
}

/// `TT_ROUTER_COMPARE=1` (`step305_qwen4::probe_router_matmul_expert_sets` only, eager; the tool
/// for any later change to the router): each prompt chunk's logits also as the SFPU's products,
/// the reference contract's, both downloaded, and printed: the rows whose top-`k` expert set the
/// matmul changes, the largest logit difference, and the near ties, rows whose `k`-th and next
/// logits (the SFPU's) are closer than that row's largest difference.
fn router_compare() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TT_ROUTER_COMPARE").as_deref() == Ok("1"))
}

fn compare_router<B: Backend>(
    layer: usize,
    logits: &Tensor<B, 2>,
    flat: &Tensor<B, 2>,
    weight: &Tensor<B, 2>,
    k: usize,
) {
    let sfpu = burn_tt::row_products(flat, weight).expect("the SFPU's products take the router");
    let [rows, experts] = logits.dims();
    let (a, b) = (
        logits.clone().into_data().to_vec::<f32>().unwrap(),
        sfpu.into_data().to_vec::<f32>().unwrap(),
    );
    let order = |row: &[f32]| {
        let mut i: Vec<usize> = (0..experts).collect();
        i.sort_by(|&x, &y| row[y].total_cmp(&row[x]).then(x.cmp(&y)));
        i
    };
    let (mut changed, mut ties, mut worst, mut gap) = (0usize, 0usize, 0f32, f32::INFINITY);
    for r in 0..rows {
        let (x, y) = (&a[r * experts..][..experts], &b[r * experts..][..experts]);
        let (ox, oy) = (order(x), order(y));
        let set = |o: &[usize]| {
            let mut s = o[..k].to_vec();
            s.sort_unstable();
            s
        };
        changed += usize::from(set(&ox) != set(&oy));
        let diff = x.iter().zip(y).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
        let lead = y[oy[k - 1]] - y[oy[k]];
        ties += usize::from(lead <= diff);
        worst = worst.max(diff);
        gap = gap.min(lead);
    }
    eprintln!(
        "MEASURE router sets, layer {layer}: {changed} of {rows} rows' top-{k} sets changed by the \
         matmul; {ties} near ties (k-th lead within the row's largest difference); largest logit \
         difference {worst:.3e}, least k-th lead {gap:.3e}"
    );
}
