//! The pass over the layer visits, shared by the growing and the fixed-shape states, the
//! embedding and the head.

use burn::module::Param;
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Int, Tensor};

use super::attention::{KvSlot, RelativeIndex};
#[cfg(doc)]
use super::config::InklingConfig;
use super::config::Visit;
use super::conv::Convs;
use super::moe::{moe_experts, route, section};
use super::primitives::{softcap, unit};
use super::residual::attention_residual;
use super::Inkling;

impl<B: Backend> Inkling<B> {
    /// One layer visit: `x` the running state (`[1, t, hidden]`) and `nx` its RMS-normalised form,
    /// `blocks` the finished block states (normalised), `messages` the previous pass's four (query,
    /// key, value, MLP) in passes after the first. Returns the layer's output.
    #[allow(clippy::too_many_arguments)]
    fn visit(
        &self,
        layer: usize,
        x: Tensor<B, 3>,
        nx: &Tensor<B, 3>,
        blocks: &[Tensor<B, 3>],
        messages: Option<&[Tensor<B, 3>; 4]>,
        kv: &mut dyn KvSlot<B>,
        convs: &mut Convs<B>,
        carry: Option<&crate::short_conv::Carry<B>>,
        at: &RelativeIndex<B>,
    ) -> Tensor<B, 3> {
        let cfg = &self.config;
        let l = &self.layers[layer];
        let full = cfg.is_full(layer);
        let ones = &self.ones();
        let eps = cfg.eps;
        let with = |more: &[&Tensor<B, 3>]| {
            let mut s = blocks.to_vec();
            s.extend(more.iter().map(|t| (*t).clone()));
            s
        };
        let gates = l.controllers.as_ref().filter(|_| messages.is_some());
        let u = |t: &Tensor<B, 3>| unit(t.clone(), &ones.hidden, eps);
        let dev = x.device();
        // The attention's inputs: the block residual's mix, the message gates and the norms.
        let s = section::<B>(&dev, "attn.in");
        let (q_in, k_in, v_in) = if full {
            let (q, k, v) = match &l.attn_queries {
                None => (x.clone(), x.clone(), x.clone()),
                Some(queries) => {
                    let mut out = attention_residual(queries.val(), &with(&[nx])).into_iter();
                    let q = out.next().unwrap();
                    let k = out.next().unwrap();
                    (q, k, out.next().unwrap())
                }
            };
            let (q, k, v) = match (gates, messages) {
                (Some(g), Some(m)) => {
                    // Without queries the three inputs are `x`: one norm for the three gates.
                    let uq = u(&q);
                    let (uk, uv) = match &l.attn_queries {
                        None => (uq.clone(), uq.clone()),
                        Some(_) => (u(&k), u(&v)),
                    };
                    (
                        g.attn.forward(q, uq, m[0].clone(), ones, eps),
                        g.k.forward(k, uk, m[1].clone(), ones, eps),
                        g.v.forward(v, uv, m[2].clone(), ones, eps),
                    )
                }
                _ => (q, k, v),
            };
            (
                l.q_input_norm.as_ref().unwrap().forward(q),
                l.k_input_norm.as_ref().unwrap().forward(k),
                l.v_input_norm.as_ref().unwrap().forward(v),
            )
        } else {
            let h = match &l.attn_query {
                None => x.clone(),
                Some(query) => {
                    attention_residual(query.val().unsqueeze::<2>(), &with(&[nx])).remove(0)
                }
            };
            let norm = l.attn_norm.as_ref().unwrap();
            match (gates, messages) {
                (Some(g), Some(m)) => {
                    let uh = u(&h);
                    (
                        norm.forward(g.attn.forward(
                            h.clone(),
                            uh.clone(),
                            m[0].clone(),
                            ones,
                            eps,
                        )),
                        norm.forward(g.k.forward(h.clone(), uh.clone(), m[1].clone(), ones, eps)),
                        norm.forward(g.v.forward(h, uh, m[2].clone(), ones, eps)),
                    )
                }
                _ => {
                    let h = norm.forward(h);
                    (h.clone(), h.clone(), h)
                }
            }
        };
        drop(s);
        let a = l.attn.forward(
            cfg,
            full,
            q_in,
            k_in,
            v_in,
            kv,
            [&mut convs.k, &mut convs.v],
            carry,
            at,
            ones,
        );
        let s = section::<B>(&dev, "attn.conv");
        let a = l.attn_sconv.forward(a, &mut convs.attn, carry);
        drop(s);
        // The MoE's input: the residual, the block residual's mix, the message gate and the norm.
        let s = section::<B>(&dev, "mlp.in");
        let boundary = layer % cfg.block == 0;
        let residual = if boundary { a } else { x.cast(DType::F32) + a };
        let nr = unit(residual.clone(), &ones.hidden, eps);
        let states = if boundary {
            with(&[nx, &nr])
        } else {
            with(&[&nr])
        };
        let m_in = attention_residual(l.mlp_query.val().unsqueeze::<2>(), &states).remove(0);
        let m_in = match (gates, messages) {
            (Some(g), Some(m)) => {
                let um = u(&m_in);
                g.mlp.forward(m_in, um, m[3].clone(), ones, eps)
            }
            _ => m_in,
        };
        let m_in = l.mlp_norm.forward(m_in);
        let [_, t, h] = m_in.dims();
        let flat = m_in.reshape([t, h]);
        drop(s);
        let s = section::<B>(&dev, "router");
        let routing = route(cfg, &l.mlp, flat.clone());
        drop(s);
        let s = section::<B>(&dev, "experts");
        let bank = self.bank.as_deref().map(|b| (b, layer));
        let y = moe_experts(cfg, &l.mlp, bank, flat, &routing).reshape([1, t, h]);
        drop(s);
        let _s = section::<B>(&dev, "mlp.out");
        let y = l.mlp_sconv.forward(y, &mut convs.mlp, carry);
        residual + y
    }

    /// Every visit of `x` (embedded, `[1, t, hidden]`), each with its slot's keys, values and
    /// convolution states, then the final mix and norm: `[1, t, hidden]`. Block states are kept
    /// RMS-normalised, each normalised once where it is made: every read of one normalises it.
    pub(super) fn decode(
        &self,
        x: Tensor<B, 3>,
        kv: &mut [Box<dyn KvSlot<B> + '_>],
        convs: &mut [Convs<B>],
        carry: Option<&crate::short_conv::Carry<B>>,
        at: &RelativeIndex<B>,
    ) -> Tensor<B, 3> {
        self.decode_tapped(x, kv, convs, carry, at, &[], &mut Vec::new())
    }

    /// [`Self::decode`], pushing onto `taps_out` the residual stream entering each visit whose index
    /// (in [`InklingConfig::visits`] order) is in `taps`, `[1, t, hidden]`, in visit order: the
    /// target features a draft reads (SGLang's `state.partial` at `layers_to_capture`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_tapped(
        &self,
        x: Tensor<B, 3>,
        kv: &mut [Box<dyn KvSlot<B> + '_>],
        convs: &mut [Convs<B>],
        carry: Option<&crate::short_conv::Carry<B>>,
        at: &RelativeIndex<B>,
        taps: &[usize],
        taps_out: &mut Vec<Tensor<B, 3>>,
    ) -> Tensor<B, 3> {
        let cfg = &self.config;
        let ones = &self.ones();
        let eps = cfg.eps;
        let norm = |t: &Tensor<B, 3>| unit(t.clone(), &ones.hidden, eps);
        let mut h = x;
        let mut blocks: Vec<Tensor<B, 3>> = Vec::new();
        let mut pre: Option<(Tensor<B, 3>, Vec<Tensor<B, 3>>)> = None;
        let mut messages_from: Option<Vec<Tensor<B, 3>>> = None;
        let pre_blocks = cfg.loop_start / cfg.block;
        for (index, visit) in cfg.visits().into_iter().enumerate() {
            let Visit { layer, pass, slot } = visit;
            if layer == cfg.loop_start && cfg.is_loop(layer) {
                if pass == 0 {
                    pre = Some((h.clone(), blocks.clone()));
                } else {
                    // The previous pass's block states past its first (`transformers` skips the one
                    // the pass appended at its first layer) and its output; restart from the
                    // prelude's state.
                    let mut from = blocks[pre_blocks + 1..].to_vec();
                    from.push(norm(&h));
                    messages_from = Some(from);
                    let (ph, pb) = pre.clone().expect("the prelude's state");
                    h = ph;
                    blocks = pb;
                }
            }
            let messages = match (&messages_from, pass > 0) {
                (Some(from), true) => {
                    let i = layer - cfg.loop_start;
                    let rows = |q: &Option<Param<Tensor<B, 2>>>, r: usize| {
                        q.as_ref()
                            .expect("message queries")
                            .val()
                            .narrow(0, 2 * i + r, 1)
                    };
                    let queries = Tensor::cat(
                        vec![
                            rows(&self.message_queries, 0),
                            rows(&self.message_kv_queries, 0),
                            rows(&self.message_kv_queries, 1),
                            rows(&self.message_queries, 1),
                        ],
                        0,
                    );
                    let _s = section::<B>(&h.device(), "messages");
                    let m = attention_residual(queries, from);
                    Some([m[0].clone(), m[1].clone(), m[2].clone(), m[3].clone()])
                }
                _ => None,
            };
            if taps.contains(&index) {
                taps_out.push(h.clone());
            }
            let nh = {
                let _s = section::<B>(&h.device(), "norm");
                norm(&h)
            };
            let out = self.visit(
                layer,
                h,
                &nh,
                &blocks,
                messages.as_ref(),
                kv[slot].as_mut(),
                &mut convs[slot],
                carry,
                at,
            );
            if layer % cfg.block == 0 {
                blocks.push(nh);
            }
            h = out;
        }
        let _s = section::<B>(&h.device(), "final");
        let mut states = blocks;
        states.push(norm(&h));
        let mixed = attention_residual(self.output_query.val().unsqueeze::<2>(), &states).remove(0);
        self.norm.forward(mixed)
    }

    /// The logits `[1, unpadded_vocab]` of a normed row `[1, hidden]`, soft-capped.
    pub(super) fn head(&self, last: Tensor<B, 2>) -> Tensor<B, 2> {
        softcap(self.unembed_rows(last), self.config.logit_softcap)
    }

    /// The output projection of rows `[n, hidden]`, `[n, unpadded_vocab]` F32, not soft-capped: the
    /// head a draft shares (`tt_models::inkling_dspark`).
    pub fn unembed_rows(&self, last: Tensor<B, 2>) -> Tensor<B, 2> {
        let cfg = &self.config;
        let product = |last: Tensor<B, 2>, weight: Tensor<B, 2>| {
            if weight.dtype() == DType::BF16 {
                // The BF16 table read where it lies, an F32 result (`burn_tt::matmul_wide`).
                let last = last.cast(DType::F32);
                burn_tt::matmul_wide(&last, &weight)
                    .unwrap_or_else(|| last.matmul(weight.cast(DType::F32)))
            } else {
                last.matmul(weight).cast(DType::F32)
            }
        };
        let logits = if self.unembed_parts.is_empty() {
            product(last, self.unembed.weight.val())
        } else {
            Tensor::cat(
                self.unembed_parts
                    .iter()
                    .map(|w| product(last.clone(), w.val()))
                    .collect(),
                1,
            )
        };
        if logits.dims()[1] > cfg.unpadded_vocab {
            logits.narrow(1, 0, cfg.unpadded_vocab)
        } else {
            logits
        }
    }

    /// The normed embedding rows of `tokens` (`[1, t]`), F32.
    pub fn embed(&self, tokens: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        if self.embed_parts.is_empty() {
            return self
                .embed_norm
                .forward(self.embed.forward(tokens).cast(DType::F32));
        }
        // Each piece's rows of the tokens it holds, the others' masked to zero, summed.
        let [n, t] = tokens.dims();
        let ids = tokens.reshape([t]);
        let mut rows: Option<Tensor<B, 2>> = None;
        let mut first = 0i64;
        for part in &self.embed_parts {
            let w = part.val();
            let len = w.dims()[0] as i64;
            let local = ids.clone().sub_scalar(first);
            let inside = local
                .clone()
                .greater_equal_elem(0)
                .bool_and(local.clone().lower_elem(len));
            let got = w
                .select(0, local.clamp(0, len - 1))
                .cast(DType::F32)
                .mask_fill(
                    inside
                        .bool_not()
                        .reshape([t, 1])
                        .expand([t, self.config.hidden]),
                    0.0,
                );
            rows = Some(match rows {
                None => got,
                Some(r) => r + got,
            });
            first += len;
        }
        let x = rows.expect("a piece").reshape([n, t, self.config.hidden]);
        self.embed_norm.forward(x)
    }
}
