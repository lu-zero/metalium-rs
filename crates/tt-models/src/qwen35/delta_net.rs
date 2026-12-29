//! The Gated DeltaNet mixer ([`GatedDeltaNet`]): its projections, convolution and one pass over its state.

use burn::module::{Module, ModuleMapper, Param};
use burn::nn::Linear;
use burn::tensor::activation::sigmoid;
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Distribution, Int, Tensor};

use super::config::Qwen35Config;
use super::delta_rule::{
    delta_rule_blocks, delta_rule_composed, DELTA_BLOCK_ROWS, GROUPED_NORM_ROWS,
};
use super::layer::{Padding, Rows};
use super::norm::GatedNorm;
use super::projection::{concat, linear, split_columns};
use crate::llama::project;
use crate::short_conv::After;

/// A Gated DeltaNet: linear attention with a recurrent state per value head.
#[derive(Module, Debug)]
pub struct GatedDeltaNet<B: Backend> {
    /// `[hidden, 2 key_dim + value_dim]`: queries, keys and values, before the convolution.
    in_proj_qkv: Option<Linear<B>>,
    /// The output gate, `[hidden, value_dim]`.
    in_proj_z: Option<Linear<B>>,
    /// The write strength and the decay, one per value head.
    in_proj_b: Option<Linear<B>>,
    in_proj_a: Option<Linear<B>>,
    /// `qkv|z|b|a` as one `[hidden, conv_dim + value_dim + 2 v_heads]` matrix, the four parts then
    /// `None` ([`Qwen35::prepared`]): one product where there were four.
    pub(super) in_proj: Option<Linear<B>>,
    /// The depthwise causal convolution's taps, `[conv_dim, 1, conv_kernel]` (no bias).
    pub(super) conv1d: Param<Tensor<B, 3>>,
    /// The taps as rows, `[1, conv_kernel, conv_dim]` ([`Qwen35::prepared`]).
    taps: Option<Param<Tensor<B, 3>>>,
    /// The decay's rate and bias per value head (`A_log`, `dt_bias`).
    a_log: Param<Tensor<B, 1>>,
    dt_bias: Param<Tensor<B, 1>>,
    /// `-exp(A_log)` in F32 ([`Qwen35::prepared`]): the same bits as each step's `exp` then the
    /// product's negation.
    neg_rate: Option<Param<Tensor<B, 1>>>,
    /// The scales that make an RMS norm over `k_dim` (with `eps / k_dim`) the L2 norm the queries
    /// and keys take, `1 / k_dim` and `k_dim^-0.5` ([`Qwen35::prepared`]): one op on the card.
    q_scale: Option<Param<Tensor<B, 1>>>,
    k_scale: Option<Param<Tensor<B, 1>>>,
    /// The same scales over every key head's columns, `[key_dim]` ([`Qwen35::prepared`]): the
    /// norm as one grouped norm over the projection's token-major rows, in groups of `k_dim`
    /// (`burn_tt::rms_norm_grouped`), where a norm over `k_dim` lays the heads out as rows.
    q_scale_heads: Option<Param<Tensor<B, 1>>>,
    k_scale_heads: Option<Param<Tensor<B, 1>>>,
    norm: GatedNorm<B>,
    out_proj: Linear<B>,
}

/// `softplus(x) = log(1 + exp(x))`, and `x` itself above 20, as `torch.nn.functional.softplus`
/// computes it (its default threshold).
fn softplus<B: Backend, const D: usize>(x: Tensor<B, D>) -> Tensor<B, D> {
    let above = x.clone().greater_elem(20.0);
    x.clone().exp().log1p().mask_where(above, x)
}

/// `x rsqrt(sum(x^2) + 1e-6)` over the last dimension (F32 in, F32 out).
fn l2norm<B: Backend, const D: usize>(x: Tensor<B, D>) -> Tensor<B, D> {
    let sum_square = (x.clone() * x.clone()).sum_dim(D - 1);
    x * sum_square.add_scalar(1e-6).sqrt().recip()
}

impl<B: Backend> GatedDeltaNet<B> {
    pub(crate) fn new(cfg: &Qwen35Config, device: &B::Device) -> Self {
        let (h, vh) = (cfg.hidden, cfg.linear_v_heads);
        Self {
            in_proj_qkv: Some(linear(h, cfg.conv_dim(), device)),
            in_proj_z: Some(linear(h, cfg.value_dim(), device)),
            in_proj_b: Some(linear(h, vh, device)),
            in_proj_a: Some(linear(h, vh, device)),
            in_proj: None,
            taps: None,
            neg_rate: None,
            q_scale: None,
            k_scale: None,
            q_scale_heads: None,
            k_scale_heads: None,
            // As PyTorch initialises them: `Conv1d`'s uniform bound for `conv_kernel` inputs a
            // channel, and `A` uniform in `[0.01, 16]` (here its logarithm).
            conv1d: Param::from_tensor(Tensor::random(
                [cfg.conv_dim(), 1, cfg.conv_kernel],
                Distribution::Uniform(
                    -(cfg.conv_kernel as f64).powf(-0.5),
                    (cfg.conv_kernel as f64).powf(-0.5),
                ),
                device,
            )),
            a_log: Param::from_tensor(Tensor::random(
                [vh],
                Distribution::Uniform(0.01f64.ln(), 16f64.ln()),
                device,
            )),
            dt_bias: Param::from_tensor(Tensor::ones([vh], device)),
            norm: GatedNorm::new(cfg.linear_v_dim, cfg.eps, cfg.output_gate, device),
            out_proj: linear(cfg.value_dim(), h, device),
        }
    }

    /// The depthwise causal convolution of `x` (`[1, t, conv_dim]`) after the `conv_kernel - 1`
    /// inputs in `state`, then SiLU; `state` becomes what `after` says.
    fn convolve(
        &self,
        x: Tensor<B, 3>,
        state: &mut Tensor<B, 3>,
        after: &After<B>,
    ) -> Tensor<B, 3> {
        crate::short_conv::silu(x, state, self.taps(), after)
    }

    /// The taps as rows, `[1, conv_kernel, conv_dim]`.
    fn taps(&self) -> Tensor<B, 3> {
        match &self.taps {
            Some(taps) => taps.val(),
            None => {
                let taps = self.conv1d.val();
                let [c, _, kernel] = taps.dims();
                taps.reshape([c, kernel])
                    .swap_dims(0, 1)
                    .reshape([1, kernel, c])
            }
        }
    }

    /// The products of `x` (`[1, t, hidden]`): the convolution's inputs, the output gate, the
    /// write strength's and the decay's logits.
    fn project_in(&self, cfg: &Qwen35Config, x: Tensor<B, 3>) -> [Tensor<B, 3>; 4] {
        fn part<B: Backend>(p: &Option<Linear<B>>) -> &Linear<B> {
            p.as_ref().expect("the in-projections, fused or apart")
        }
        match &self.in_proj {
            Some(w) => {
                let (c, v) = (cfg.conv_dim(), cfg.value_dim());
                let vh = cfg.linear_v_heads;
                split_columns(project(x, w), [0, c, c + v, c + v + vh])
            }
            None => [
                project(x.clone(), part(&self.in_proj_qkv)),
                project(x.clone(), part(&self.in_proj_z)),
                project(x.clone(), part(&self.in_proj_b)),
                project(x, part(&self.in_proj_a)),
            ],
        }
    }

    /// `x` (`[1, t, heads, k_dim]`, F32) L2-normed over `k_dim` and times `scale`: one op on the
    /// card where `gamma` (`scale / k_dim^0.5` as a row) is made (an RMS norm with `1e-6 / k_dim`),
    /// else the composition.
    fn unit(x: Tensor<B, 4>, gamma: &Option<Param<Tensor<B, 1>>>, scale: f64) -> Tensor<B, 4> {
        let width = x.dims()[3];
        if let Some(gamma) = gamma {
            if let Some(y) = burn_tt::rms_norm(&x, &gamma.val(), 1e-6 / width as f64) {
                return y;
            }
        }
        let y = l2norm(x);
        if scale == 1.0 {
            y
        } else {
            y.mul_scalar(scale)
        }
    }

    /// For gates: a DeltaNet of `cfg` with random weights, prepared as a loaded model's is (its
    /// in-projections fused, the grouped norms' scales made), every parameter made: a clone is
    /// then the same layer (a random parameter not yet read is made when first read, a clone's
    /// apart).
    #[doc(hidden)]
    pub fn random_prepared(cfg: &Qwen35Config, device: &B::Device) -> Self {
        struct Made;
        impl<B: Backend> ModuleMapper<B> for Made {
            fn map_float<const D: usize>(
                &mut self,
                param: Param<Tensor<B, D>>,
            ) -> Param<Tensor<B, D>> {
                Param::from_tensor(param.val())
            }
        }
        let mut net = Self::new(cfg, device);
        net.prepare(cfg);
        net.map(&mut Made)
    }

    /// For gates: this DeltaNet without the grouped norms' scales, so its q/k norms and its gated
    /// norm run per head, the heads as rows (the token-major path the grouped norms replaced).
    #[doc(hidden)]
    pub fn heads_as_rows(mut self) -> Self {
        self.q_scale_heads = None;
        self.k_scale_heads = None;
        self.norm.weight_heads = None;
        self
    }

    /// For gates: the forward pass of a chunk `x` (`[1, t, hidden]`) with the chunkwise rule,
    /// from the convolution inputs `conv` (`[1, conv_kernel - 1, conv_dim]`) and the state `s`
    /// (`[1, v_heads, k_dim, v_dim]`), both advanced; the rows from `fed` on are a fixed chunk's
    /// padding (decay 1, write 0; the convolution keeps the inputs that end at row `fed - 1`).
    #[doc(hidden)]
    pub fn chunk_for_gate(
        &self,
        cfg: &Qwen35Config,
        x: Tensor<B, 3>,
        conv: &mut Tensor<B, 3>,
        s: &mut Tensor<B, 4>,
        fed: usize,
    ) -> Tensor<B, 3> {
        let [_, t, _] = x.dims();
        assert!(fed >= 1 && fed <= t, "{fed} rows fed of {t}");
        let device = x.device();
        let padding = (fed < t).then(|| Padding {
            rows: Tensor::<B, 1, Int>::arange(0..t as i64, &device)
                .greater_elem(fed as i64 - 1)
                .reshape([1, t, 1])
                .expand([1, t, cfg.linear_v_heads]),
            conv_rows: burn_tt::WindowRows::new(
                Tensor::<B, 1, Int>::arange(0..(cfg.conv_kernel - 1) as i64, &device)
                    .add_scalar(fed as i64),
            ),
        });
        self.forward(cfg, x, conv, s, padding.as_ref(), true)
    }

    /// The constants a step would otherwise make again ([`Qwen35::prepared`]).
    pub(crate) fn prepare(&mut self, cfg: &Qwen35Config) {
        if let (Some(qkv), Some(z), Some(b), Some(a)) = (
            self.in_proj_qkv.take(),
            self.in_proj_z.take(),
            self.in_proj_b.take(),
            self.in_proj_a.take(),
        ) {
            self.in_proj = Some(concat(&[qkv, z, b, a]));
        }
        if self.taps.is_none() {
            self.taps = Some(Param::from_tensor(self.taps()));
        }
        if self.neg_rate.is_none() {
            let rate = self.a_log.val().cast(DType::F32).exp().neg();
            self.neg_rate = Some(Param::from_tensor(rate));
        }
        let kd = cfg.linear_k_dim;
        let device = self.a_log.val().device();
        let row = |n: usize, v: f64| Param::from_tensor(Tensor::full([n], v, &device));
        let (q, k) = (1.0 / kd as f64, (kd as f64).powf(-0.5));
        if self.q_scale.is_none() {
            self.q_scale = Some(row(kd, q));
            self.k_scale = Some(row(kd, k));
        }
        if self.q_scale_heads.is_none() {
            let key_dim = cfg.key_dim();
            self.q_scale_heads = Some(row(key_dim, q));
            self.k_scale_heads = Some(row(key_dim, k));
        }
        if self.norm.weight_heads.is_none() {
            let (vh, vd) = (cfg.linear_v_heads, cfg.linear_v_dim);
            let w = self.norm.weight.val().unsqueeze::<2>().repeat_dim(0, vh);
            self.norm.weight_heads = Some(Param::from_tensor(w.reshape([vh * vd])));
        }
    }

    /// The mixer's output `[1, t, hidden]` for the normed `x`, the convolution's inputs and the
    /// recurrent state carried in `conv` and `s`.
    /// A chunk's padding rows (`padding`) leave `conv` and `s` as the prompt's last row left them:
    /// their decay is 1 and their write strength 0, so the recurrence carries the state through
    /// them unchanged, and the convolution keeps the inputs that end at the prompt's last token.
    /// `blocks`: from [`DELTA_BLOCK_ROWS`] rows, the rule chunkwise ([`delta_rule_blocks`]: the
    /// performance contract's prefill), else a token at a time.
    pub(crate) fn forward(
        &self,
        cfg: &Qwen35Config,
        x: Tensor<B, 3>,
        conv: &mut Tensor<B, 3>,
        s: &mut Tensor<B, 4>,
        padding: Option<&Padding<B>>,
        blocks: bool,
    ) -> Tensor<B, 3> {
        let rows = padding.map_or(Rows::Tokens, Rows::Padded);
        self.pass(cfg, x, conv, s, rows, blocks).0
    }

    /// [`Self::forward`] of tokens that may yet be refused: `conv` and `s` are left as they are
    /// (never written over, on the card either), and what the tokens would do to them is
    /// returned, `[1, t, held_width]`, for [`Self::settle`].
    pub(crate) fn forward_held(
        &self,
        cfg: &Qwen35Config,
        x: Tensor<B, 3>,
        conv: &Tensor<B, 3>,
        s: &Tensor<B, 4>,
        blocks: bool,
    ) -> (Tensor<B, 3>, Tensor<B, 3>) {
        let (mut conv, mut s) = (conv.clone(), s.clone());
        let (y, held) = self.pass(cfg, x, &mut conv, &mut s, Rows::Held, blocks);
        (y, held.expect("a held pass's updates"))
    }

    /// The columns of a held token ([`Self::forward_held`]): its convolution inputs, key, value,
    /// log decay and write strength.
    pub(crate) fn held_width(cfg: &Qwen35Config) -> usize {
        cfg.conv_dim() + cfg.key_dim() + cfg.value_dim() + 2 * cfg.linear_v_heads
    }

    /// `conv` and `s` past the first tokens of `held` ([`Self::forward_held`]), the others given as
    /// padding in `refused`: their decay is 1 and their write strength 0.
    pub(crate) fn settle(
        &self,
        cfg: &Qwen35Config,
        held: Tensor<B, 3>,
        refused: &Padding<B>,
        conv: &mut Tensor<B, 3>,
        s: &mut Tensor<B, 4>,
        blocks: bool,
    ) {
        let [n, t, _] = held.dims();
        let (c, kw, vw) = (cfg.conv_dim(), cfg.key_dim(), cfg.value_dim());
        let vh = cfg.linear_v_heads;
        let at = [0, c, c + kw, c + kw + vw, c + kw + vw + vh];
        let [x, k, v, g, beta] = split_columns(held, at);
        let inputs = x.cast(conv.dtype());
        After::Ending(refused.conv_rows.clone()).advance(conv, inputs);
        let g = g.mask_fill(refused.rows.clone(), 0.0);
        let beta = beta.mask_fill(refused.rows.clone(), 0.0);
        // The rule's outputs are not read, so any queries do.
        if blocks && n == 1 {
            if let Some((_, next)) = burn_tt::delta_wy_raw(s, &k, &k, &v, &g, &beta) {
                *s = next;
                return;
            }
        }
        let k = k.reshape([n, t, cfg.linear_k_heads, cfg.linear_k_dim]);
        let v = v.reshape([n, t, vh, cfg.linear_v_dim]);
        let decay = g.exp().mask_fill(refused.rows.clone(), 1.0);
        match burn_tt::delta_rule(s, &k, &k, &v, &decay, &beta) {
            Some((_, next)) => *s = next,
            None => {
                delta_rule_composed(s, k.clone(), k, v, decay, beta);
            }
        }
    }

    /// [`Self::forward`] and [`Self::forward_held`]: the output, and a held pass's updates.
    fn pass(
        &self,
        cfg: &Qwen35Config,
        x: Tensor<B, 3>,
        conv: &mut Tensor<B, 3>,
        s: &mut Tensor<B, 4>,
        rows: Rows<'_, B>,
        blocks: bool,
    ) -> (Tensor<B, 3>, Option<Tensor<B, 3>>) {
        let padding = match rows {
            Rows::Padded(p) => Some(p),
            Rows::Tokens | Rows::Held => None,
        };
        let holds = matches!(rows, Rows::Held);
        let [n, t, _] = x.dims();
        let stream = x.dtype();
        let (kh, kd, vh, vd) = (
            cfg.linear_k_heads,
            cfg.linear_k_dim,
            cfg.linear_v_heads,
            cfg.linear_v_dim,
        );
        let (key_dim, value_dim) = (cfg.key_dim(), cfg.value_dim());
        // The model's sections (`burn_tt::profile::section`, `TT_SECTIONS=1`; nothing otherwise).
        let dev = x.device();
        let section = |name| burn_tt::profile::section::<B>(&dev, name);
        let in_section = section("deltanet.in");
        let [qkv, z, b, a] = self.project_in(cfg, x);
        drop(in_section);
        let conv_section = section("deltanet.conv");
        let after = match rows {
            Rows::Tokens => After::Advanced,
            Rows::Padded(p) => After::Ending(p.conv_rows.clone()),
            Rows::Held => After::Inputs,
        };
        let mixed = self.convolve(qkv, conv, &after);
        drop(conv_section);
        let prep = section("deltanet.prep");
        let beta = sigmoid(b).cast(DType::F32);
        let a = a.cast(DType::F32);
        let neg_rate = match &self.neg_rate {
            Some(r) => r.val(),
            None => self.a_log.val().cast(DType::F32).exp().neg(),
        }
        .unsqueeze::<3>();
        let bias = self.dt_bias.val().cast(DType::F32).unsqueeze::<3>();
        // The decay, in log space, `[1, t, v_heads]`: `-(exp(A_log) softplus)`, the negation on
        // the rate (the same bits).
        let g = neg_rate * softplus(a + bias);
        // Per token and head, `[1, t, v_heads]`: the decay factor and the write strength, a
        // padding row's 1 and 0 (exact: `s 1 = s`, and the update it adds is zeros). The chunkwise
        // rule takes the log decay, a padding row's 0 (its decay `exp(0)`, its update zeros all
        // the same).
        let chunkwise = blocks && n * t >= DELTA_BLOCK_ROWS;
        let log_decay = |g: Tensor<B, 3>| match padding {
            Some(p) => g.mask_fill(p.rows.clone(), 0.0),
            None => g,
        };
        let beta = match padding {
            Some(p) => beta.mask_fill(p.rows.clone(), 0.0),
            None => beta,
        };

        let split = |from: usize, to: usize, heads: usize, width: usize| {
            mixed
                .clone()
                .slice([0..n, 0..t, from..to])
                .reshape([n, t, heads, width])
                .cast(DType::F32)
        };
        // The queries and keys L2-normed per head: one grouped norm over the projection's rows as
        // they lie, so each head stays a run of whole tile columns of its token's row (the rule's
        // head-major blocks are then whole tiles), else [`Self::unit`] over each head's `k_dim`.
        type Scale<B> = Option<Param<Tensor<B, 1>>>;
        let normed_flat = |from: usize, gamma: &Scale<B>, heads: &Scale<B>, scale: f64| {
            let x = mixed
                .clone()
                .slice([0..n, 0..t, from..from + key_dim])
                .cast(DType::F32);
            if let Some(y) = heads
                .as_ref()
                .and_then(|w| burn_tt::rms_norm_grouped(&x, &w.val(), kd, 1e-6 / kd as f64))
            {
                return y;
            }
            Self::unit(x.reshape([n, t, kh, kd]), gamma, scale).reshape([n, t, key_dim])
        };
        let q_flat = normed_flat(
            0,
            &self.q_scale,
            &self.q_scale_heads,
            (kd as f64).powf(-0.5),
        );
        let k_flat = normed_flat(key_dim, &self.k_scale, &self.k_scale_heads, 1.0);
        let v_flat = mixed
            .clone()
            .slice([0..n, 0..t, 2 * key_dim..2 * key_dim + value_dim])
            .cast(DType::F32);
        let held = holds.then(|| {
            let inputs = conv.clone().cast(DType::F32);
            let of = [
                inputs,
                k_flat.clone(),
                v_flat.clone(),
                g.clone(),
                beta.clone(),
            ];
            Tensor::cat(of.to_vec(), 2)
        });
        drop(prep);
        let rule = section("deltanet.rule");
        // Under `blocks`, one sequence's rows go through the fused raw WY block op, which takes any
        // number of them (a decode step's row alone too: 0.10 ms a layer against the token-at-a-time
        // op's 0.24, Qwen4 on card 1): no `wy_wide` intermediates, a token-major output fed straight
        // into the grouped norm. Where it does not run, `delta_rule_blocks` or the token-at-a-time op.
        let raw_out = if blocks && n == 1 {
            let g = log_decay(g.clone());
            match holds {
                true => burn_tt::delta_wy_raw_from(s, &q_flat, &k_flat, &v_flat, &g, &beta),
                false => burn_tt::delta_wy_raw(s, &q_flat, &k_flat, &v_flat, &g, &beta).map(
                    |(out, next)| {
                        *s = next;
                        out
                    },
                ),
            }
        } else {
            None
        };
        if let Some(out_tok) = raw_out {
            drop(rule);
            let _out = section("deltanet.out");
            let out = self.norm.forward_grouped(out_tok.cast(stream), z, vh);
            return (project(out, &self.out_proj), held);
        }
        let q = q_flat.reshape([n, t, kh, kd]);
        let k = k_flat.reshape([n, t, kh, kd]);
        let v = split(2 * key_dim, 2 * key_dim + value_dim, vh, vd);
        let out = if holds {
            // The other forms write the next state over `s` where a capture owns it.
            delta_rule_composed(s, q, k, v, g.exp(), beta)
        } else if chunkwise {
            delta_rule_blocks(s, q, k, v, log_decay(g), beta)
        } else {
            let decay = match padding {
                Some(p) => g.exp().mask_fill(p.rows.clone(), 1.0),
                None => g.exp(),
            };
            match burn_tt::delta_rule(s, &q, &k, &v, &decay, &beta) {
                Some((out, next)) => {
                    *s = next;
                    out
                }
                None => delta_rule_composed(s, q, k, v, decay, beta),
            }
        };
        drop(rule);
        let _out = section("deltanet.out");
        // From a tile row of tokens (a prompt chunk): token-major again, `[n, t, value_dim]`, each
        // tile one tile of the rule's head-major output (a head is whole tile columns of its
        // token's row), one copy of whole tiles; the gated norm then runs over those rows as they
        // lie, as `z` lies. Under it (a decode step) the heads as rows, `[n, t, vh, vd]`: one
        // token's 32 heads fill a tile row, where its one row would be 1/32 of each of
        // `value_dim / 32` tiles (+0.27 ms a four-layer step on the card).
        let out = if t >= GROUPED_NORM_ROWS {
            // The rule's head-major heads normed where they lie (`burn_tt::rms_norm_heads`,
            // R1-general: no token-major copy first), else that copy and the grouped norm.
            let heads = (out.dtype() == stream)
                .then(|| self.norm.forward_heads(out.clone(), z.clone()))
                .flatten();
            match heads {
                Some(y) => y,
                None => {
                    let out = out.reshape([n, t, value_dim]);
                    self.norm.forward_grouped(out.cast(stream), z, vh)
                }
            }
        } else {
            let z = z.reshape([n, t, vh, vd]);
            self.norm
                .forward(out.cast(stream), z)
                .reshape([n, t, value_dim])
        };
        (project(out, &self.out_proj), held)
    }
}
