//! The same model with outputs of a size side by side.
//!
//! Sixteen consecutive outputs of a matrix share an exponent, so a large one costs its 15
//! neighbours their precision. Which outputs are neighbours is not part of what a model computes:
//!
//! - an MLP's **neurons** are in any order (the outputs of `gate` and `up`, the inputs of `down`),
//!   and so are a head's **values** (the outputs of `v`, the inputs of `o`);
//! - `up`'s and `v`'s outputs are read by one linear map after a product, so a **scale** on each is
//!   taken off again by `down`'s and `o`'s inputs. `gate`'s pass through the activation function
//!   and `q`'s and `k`'s through a dot product and the rotary embedding: they keep their size;
//! - the **residual stream's** channels are in any order, the same one everywhere: the outputs of
//!   `o` and `down` in every layer, every other matrix's inputs, the norms and the embedding.
//!
//! Neither costs anything at inference. An input's order or scale changes no rounding by itself: a
//! group holds one input.

use std::collections::HashMap;

use burn_flex::Flex;
use tt_models::llama::Llama;

use crate::stages::{find, replace, Values};

/// The root mean square of each of `w`'s `n` outputs, `w` being `[k, n]`.
fn sizes(w: &[f32], n: usize) -> Vec<f64> {
    let mut sum = vec![0f64; n];
    for row in w.chunks(n) {
        for (s, v) in sum.iter_mut().zip(row) {
            *s += (*v as f64).powi(2);
        }
    }
    let k = (w.len() / n) as f64;
    sum.iter().map(|s| (s / k).sqrt()).collect()
}

/// The indices of `sizes`, the smallest first.
fn sorted(sizes: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..sizes.len()).collect();
    order.sort_by(|&a, &b| sizes[a].total_cmp(&sizes[b]).then(a.cmp(&b)));
    order
}

/// What each output is multiplied by to be of the mean size; one with nothing in it is left alone.
fn scales(sizes: &[f64]) -> Vec<f32> {
    let mean = sizes.iter().sum::<f64>() / sizes.len() as f64;
    let to_mean = |s: &f64| if *s > 0.0 { (mean / s) as f32 } else { 1.0 };
    sizes.iter().map(to_mean).collect()
}

/// `w`'s columns taken in `order`.
fn columns((dims, w): Values, order: &[usize]) -> Values {
    let n = order.len();
    assert_eq!(dims.last(), Some(&n));
    let taken = w.chunks(n).flat_map(|r| order.iter().map(|&c| r[c]));
    (dims, taken.collect())
}

/// `w`'s rows taken in `order`.
fn rows((dims, w): Values, order: &[usize]) -> Values {
    let n = dims[1];
    assert_eq!(dims[0], order.len());
    let taken = order.iter().flat_map(|&r| w[r * n..][..n].iter().copied());
    (dims, taken.collect())
}

/// `w`'s columns times `by`.
fn columns_times((dims, mut w): Values, by: &[f32]) -> Values {
    for row in w.chunks_mut(by.len()) {
        row.iter_mut().zip(by).for_each(|(v, s)| *v *= s);
    }
    (dims, w)
}

/// `w`'s rows divided by `by`.
fn rows_over((dims, mut w): Values, by: &[f32]) -> Values {
    for (row, s) in w.chunks_mut(dims[1]).zip(by) {
        row.iter_mut().for_each(|v| *v /= s);
    }
    (dims, w)
}

/// [`crate::stages::Whole::equalized`] for the Llama architecture.
pub fn llama(model: Llama<Flex>) -> Llama<Flex> {
    let cfg = *model.config();
    let mut changed: HashMap<String, Values> = HashMap::new();
    // How large each residual channel is among `o`'s and `down`'s outputs, every matrix alike.
    let mut channel = vec![0f64; cfg.hidden];
    for l in 0..cfg.layers {
        let name = |m: &str| format!("layers.{l}.{m}.weight");
        let get = |m: &str| find(&model, &name(m));

        // `up` is scaled to one size, so the neurons' order is `gate`'s to choose.
        let (gate, up, down) = (
            get("mlp.gate_proj"),
            get("mlp.up_proj"),
            get("mlp.down_proj"),
        );
        let by = scales(&sizes(&up.1, cfg.ff));
        let order = sorted(&sizes(&gate.1, cfg.ff));
        let up = columns_times(up, &by);
        let down = rows_over(down, &by);
        changed.insert(name("mlp.gate_proj"), columns(gate, &order));
        changed.insert(name("mlp.up_proj"), columns(up, &order));
        let down = rows(down, &order);

        // Each key/value head's values, read by every query head that shares it.
        let (v, o) = (get("self_attn.v_proj"), get("self_attn.o_proj"));
        let size = sizes(&v.1, cfg.kv_heads * cfg.head_dim);
        let by = scales(&size);
        let mut order = Vec::with_capacity(size.len());
        for (h, head) in size.chunks(cfg.head_dim).enumerate() {
            order.extend(sorted(head).iter().map(|c| h * cfg.head_dim + c));
        }
        let (mut read_by, mut read) = (Vec::new(), Vec::new());
        for head in 0..cfg.heads {
            let kv = head / cfg.groups() * cfg.head_dim;
            for c in 0..cfg.head_dim {
                read_by.push(by[kv + c]);
                read.push(head * cfg.head_dim + order[kv + c] - kv);
            }
        }
        changed.insert(
            name("self_attn.v_proj"),
            columns(columns_times(v, &by), &order),
        );
        let o = rows(rows_over(o, &read_by), &read);

        for (m, w) in [("mlp.down_proj", down), ("self_attn.o_proj", o)] {
            let size = sizes(&w.1, cfg.hidden);
            let all = size
                .iter()
                .map(|s| s * s)
                .sum::<f64>()
                .max(f64::MIN_POSITIVE);
            for (c, s) in channel.iter_mut().zip(&size) {
                *c += s * s / all;
            }
            changed.insert(name(m), w);
        }
    }

    let order = sorted(&channel);
    let mut take = |name: String| {
        let w = changed.remove(&name);
        let w = w.unwrap_or_else(|| find(&model, &name));
        (name, w)
    };
    let mut out = HashMap::new();
    for l in 0..cfg.layers {
        for m in ["q_proj", "k_proj", "v_proj"].map(|m| format!("self_attn.{m}")) {
            let (name, w) = take(format!("layers.{l}.{m}.weight"));
            out.insert(name, rows(w, &order));
        }
        for m in ["gate_proj", "up_proj"] {
            let (name, w) = take(format!("layers.{l}.mlp.{m}.weight"));
            out.insert(name, rows(w, &order));
        }
        for m in [
            "self_attn.o_proj.weight",
            "mlp.down_proj.weight",
            "input_layernorm.gamma",
            "post_attention_layernorm.gamma",
        ] {
            let (name, w) = take(format!("layers.{l}.{m}"));
            out.insert(name, columns(w, &order));
        }
    }
    for name in ["norm.gamma", "embed_tokens.weight"] {
        let (name, w) = take(name.into());
        out.insert(name, columns(w, &order));
    }
    if !cfg.tied_head {
        let (name, w) = take("lm_head.weight".into());
        out.insert(name, rows(w, &order));
    }
    replace(model, out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::nearest_matrix;
    use crate::stages::{Stages, Whole};
    use burn_flex::FlexDevice;
    use tt_layout::bfp::BfpFormat;
    use tt_models::llama::LlamaConfig;

    /// Grouped heads, a head of its own, and outputs whose sizes are eight binades apart.
    fn model(tied_head: bool) -> Llama<Flex> {
        let cfg = LlamaConfig {
            hidden: 64,
            heads: 4,
            kv_heads: 2,
            head_dim: 16,
            ff: 96,
            vocab: 50,
            layers: 2,
            rope_theta: 10_000.0,
            eps: 1e-5,
            tied_head,
        };
        let model = Llama::<Flex>::new(&cfg, &FlexDevice);
        // Drawn now: a clone of a parameter nobody has read yet draws its own.
        for name in model.parameters() {
            find(&model, &name);
        }
        let names = model.matrices().into_iter().map(|m| m.name);
        let uneven = |name: String| {
            let (dims, w) = find(&model, &name);
            let by: Vec<f32> = (0..dims[1])
                .map(|c| 2f32.powi((c * 5 % 9) as i32 - 6))
                .collect();
            (name, columns_times((dims, w), &by))
        };
        let changed = names.map(uneven).collect();
        replace(model, changed)
    }

    #[test]
    fn an_equalized_model_computes_the_same_and_rounds_closer() {
        let tokens: Vec<i32> = (0..40).map(|i| i * 7 % 50).collect();
        for tied in [true, false] {
            let model = model(tied);
            let same = model.clone().equalized();
            let logits = |m: &Llama<Flex>| m.run(&tokens).into_data().to_vec::<f32>().unwrap();
            let (a, b) = (logits(&model), logits(&same));
            let most = a.iter().fold(0f32, |m, v| m.max(v.abs()));
            // Sums of at most 96 terms taken in another order, through about 20 of them in turn.
            let bound = 96.0 * 20.0 * f32::EPSILON * most;
            let off = a
                .iter()
                .zip(&b)
                .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(off <= bound, "{off} against {bound}");

            // The rounding error of each kind that is equalized, as a share of the matrix.
            for m in model.matrices().iter().filter(|m| m.layer == 0) {
                let share = |model: &Llama<Flex>| {
                    let (dims, w) = find(model, &m.name);
                    let by = sizes(&w, dims[1]);
                    let q = nearest_matrix(&w, dims[1], BfpFormat::Bfp4);
                    // Each output's error against its own size.
                    let e = q.iter().zip(&w).enumerate();
                    e.map(|(i, (q, w))| ((q - w) as f64 / by[i % dims[1]]).powi(2))
                        .sum::<f64>()
                };
                let (before, after) = (share(&model), share(&same));
                match m.kind {
                    "self_attn.q_proj" | "self_attn.k_proj" => {
                        assert!((after / before - 1.0).abs() < 1e-9, "{}", m.kind)
                    }
                    kind => assert!(after < 0.5 * before, "{kind}: {after} against {before}"),
                }
            }
        }
    }
}
