//! [`Qwen4`] over a [`Qwen4Cache`]: the pass a chunk, a step and a pass of guesses share.

use burn::tensor::backend::Backend;
use burn::tensor::{IndexingUpdateOp, Int, Tensor};

use super::super::hyper::write;
use super::cache::{Passed, Qwen4Cache};
use super::loader::section;
use super::Qwen4;
use crate::chosen_keys::ChosenKeys;
use crate::generate::FixedShapeCache;
use crate::kv_cache::CacheLayout;
use crate::pipeline::Enter;
use crate::qwen35::{At, Reads};
use crate::short_conv::After;

impl<B: Backend> Qwen4<B> {
    /// The width of the host's n-gram rows, 0 where the layer that reads them is not here.
    pub(super) fn host_rows_width(&self) -> usize {
        match self.span.contains(&self.config.ple_layer) {
            true => self.config.ple_dim,
            false => 0,
        }
    }

    /// One fixed-shape pass over `cache` of the layers here: `enter`, the tokens (`[1, t]`) or the
    /// streams the layers before left (`[t, streams]`), at `at` with the tokens' host rows `rows`
    /// (`[1, t, ple_dim]`), attending to the cache's first `len` positions. The logits `[1, vocab]`
    /// of the step's token or the chunk's row `last` (a held pass's, `[t, vocab]`, of every token), or before the last layers the streams
    /// `[t, streams]`, and the new state. Each row's arithmetic is [`Self::streams`]'.
    ///
    /// `next`: the token after each row (`[1, t]`), a chunk's for the guesser, whose keys it writes.
    pub(super) fn fixed(
        &self,
        enter: Enter<B>,
        rows: Option<Tensor<B, 3>>,
        at: At<B>,
        next: Option<Tensor<B, 2, Int>>,
        len: usize,
        cache: &Qwen4Cache<B>,
    ) -> Passed<B> {
        let mut pass = self.layers_pass(enter, rows, at.clone(), len, cache, false);
        let (Some(mtp), Some(g)) = (self.guesser(), &cache.guessing) else {
            return pass;
        };
        let _s = section::<B>(&g.seen.device(), "guesser");
        let streams = pass.streams.clone().expect("the last layers' streams");
        let row = match &at {
            At::Held { .. } => streams.clone(),
            At::Step(_) => streams.clone().repeat_dim(0, self.held_rows),
            At::Chunk { last, .. } => {
                let row = streams.clone().select(0, last.clone());
                row.repeat_dim(0, self.held_rows)
            }
        };
        pass.state.extend(match (at, next) {
            (At::Chunk { start, .. }, Some(next)) => {
                let x = Enter::Streams(mtp.fused(streams, next));
                let at = At::Held { start };
                (mtp.layer().layers_pass(x, None, at, len, &g.cache, true)).state
            }
            _ => g.cache.state(),
        });
        pass.state.push(row.reshape(g.seen.dims()));
        pass
    }

    /// The guesser's tokens after `chosen[last]`, the model's greedy choice for each by the guesser's
    /// layer, each `[1, 1]`; and the new state. `chosen` (`[1, held_rows]`) are the tokens after each
    /// row of the last pass, the first at position `start` (`[1]`); past `last` (`[1]`) they are
    /// anything: what those rows write is written again before anything reads it.
    pub(super) fn guesses_after(
        &self,
        chosen: Tensor<B, 2, Int>,
        start: Tensor<B, 1, Int>,
        last: Tensor<B, 1, Int>,
        len: usize,
        cache: &Qwen4Cache<B>,
    ) -> (Vec<Tensor<B, 2, Int>>, Vec<Tensor<B, 4>>) {
        let mtp = self.guesser().expect("a guesser");
        let mut g = *cache.guessing.clone().expect("a cache with a guesser's");
        let mut x = mtp.fused(
            g.seen
                .clone()
                .reshape([self.held_rows, self.config.streams()]),
            chosen,
        );
        let mut at = start.clone();
        let mut guesses = Vec::new();
        for i in 1..self.held_rows {
            let held = At::Held { start: at };
            let pass =
                (mtp.layer()).layers_pass(Enter::Streams(x), None, held, len, &g.cache, false);
            g.cache.set_state(pass.state);
            let (mut out, mut own) = (pass.out, pass.streams.expect("the layer's streams"));
            if i == 1 {
                (out, own) = (out.select(0, last.clone()), own.select(0, last.clone()));
            }
            let guess = crate::generate::greedy(out);
            guesses.push(guess.clone());
            at = start.clone() + last.clone() + i as i64;
            x = match i + 1 < self.held_rows {
                true => mtp.fused(own, guess),
                false => break,
            };
        }
        let mut state = cache.own_state();
        state.extend(g.cache.state());
        state.push(g.seen);
        (guesses, state)
    }

    /// The layers' pass. With `keys_only` an attention layer's keys and values alone: the state of
    /// the one layer of a guesser that nothing is asked of yet.
    fn layers_pass(
        &self,
        enter: Enter<B>,
        rows: Option<Tensor<B, 3>>,
        at: At<B>,
        len: usize,
        cache: &Qwen4Cache<B>,
        keys_only: bool,
    ) -> Passed<B> {
        let cfg = &self.config;
        let m = &cfg.mixer;
        let ([n, t], dev) = match &enter {
            Enter::Tokens(tokens) => (tokens.dims(), tokens.device()),
            Enter::Streams(x) => ([1, x.dims()[0]], x.device()),
        };
        let max_len = cache.max_len();
        assert!(
            n == 1 && t <= len && len <= max_len,
            "{t} tokens attending to {len} of {max_len} positions"
        );
        let embed = section::<B>(&dev, "embed");
        let mut x = match enter {
            Enter::Tokens(tokens) => self.embedded(tokens),
            Enter::Streams(x) => x.reshape([1, t, cfg.streams()]),
        };
        drop(embed);
        let positions = section::<B>(&dev, "positions");
        // The indexers' keys: written every pass of a long cache, the selection computed only
        // where the pass attends past the dense range.
        let sparse = len > cfg.dense_limit();
        // Each query reads its chosen groups' rows alone ([`ChosenKeys`]), a chunk's where the
        // card has that attention as one op; elsewhere a chunk reads the cache under a mask.
        let (c, k) = (
            cfg.indexer_compress,
            cfg.indexer_budget / cfg.indexer_compress,
        );
        let by_row = || {
            let shape = burn_tt::ChosenShape {
                kv: m.kv_heads,
                per: m.heads / m.kv_heads,
                d: m.head_dim,
                ids: ChosenKeys::<B>::rows_of(c, k) / c,
            };
            cache.hybrid.kv().is_some_and(|kv| {
                matches!(kv.layout(), CacheLayout::Blocks { block, .. } if block == c)
                    && burn_tt::attention_chosen_runs::<B>(&dev, shape, kv.dtype())
            })
        };
        let gathers = sparse
            && cache.index_keys.is_some()
            && len % c == 0
            && max_len % c == 0
            && (matches!(at, At::Step(_)) || by_row());
        // No query, so no mask either.
        let gathers = gathers || keys_only;
        let (at_all, recurrent) = cache.hybrid.fixed_at(m, &at, t, len, !gathers);
        let holds = matches!(at, At::Held { .. });
        let mut held_new = Vec::new();

        // The n-gram layer's state: zeros for a chunk from position 0; a padded chunk's ends at
        // its prompt's last token.
        let (mut ple_state, ending) = match &cache.ple {
            None => (None, After::Advanced),
            Some(state) => {
                let [_, _, past, width] = state.dims();
                let mut state = state.clone().reshape([1, past, width]);
                let ending = match &at {
                    At::Step(_) => After::Advanced,
                    At::Held { .. } => After::Inputs,
                    At::Chunk { start, last, mask } => {
                        let fresh = start.clone().equal_elem(0).reshape([1, 1, 1]);
                        state = state.mask_fill(fresh.expand([1, past, width]), 0.0);
                        match mask {
                            true => After::Ending(crate::short_conv::carry(
                                cache.hybrid.positions(),
                                last,
                                past,
                            )),
                            false => After::Advanced,
                        }
                    }
                };
                (Some(state), ending)
            }
        };

        let kv = cache.hybrid.kv().map_or_else(Vec::new, |kv| kv.state());
        let (mut kv_new, mut rec_new) = (Vec::with_capacity(kv.len()), Vec::new());
        let index = cache.index_keys.as_ref().map(|keys| {
            let write = match &at {
                At::Step(position) => keys.step_write_rows(position.clone(), len),
                // The keys' and values' write's causal mask: the same chunk over the same
                // positions, not built again.
                At::Chunk { start, .. } | At::Held { start } if gathers => {
                    keys.chunk_write_rows(start.clone(), t, len).0
                }
                At::Chunk { start, .. } | At::Held { start } => match &at_all.attend {
                    Some(attend) => keys.chunk_write_sharing(start.clone(), t, len, attend.later()),
                    None => keys.chunk_write_within(start.clone(), t, len).0,
                },
            };
            (write, keys.state())
        });
        // Each query's visible positions, those its causal mask leaves: its own and every one
        // before it, at most `len` (a padding row at or past `len` sees them all). Once a pass,
        // only where the pass selects.
        let visible = index.as_ref().filter(|_| sparse && !keys_only).map(|_| {
            let own = match &at {
                At::Step(position) => position.clone(),
                At::Chunk { start, .. } | At::Held { start } => {
                    start.clone().expand([t]) + cache.hybrid.positions().clone().narrow(0, 0, t)
                }
            };
            own.add_scalar(1).clamp_max(len as i64)
        });
        let chosen = visible
            .as_ref()
            .filter(|_| gathers)
            .map(|visible| ChosenKeys::new(visible.clone(), len, c, k));
        // The groups whose last row the pass writes (6.12): of rows `s .. s + t`, at most
        // `ceil(t / c)` groups from `s / c` on, whatever the alignment, all below the cache's end.
        // Their raw keys' rows and rotary rows, made once a pass. A group the pass touches but
        // does not complete is rewritten by the pass that does. Only a selecting pass writes them:
        // in the dense range they would cost every step (1% of a short one) and nothing reads
        // them, so a generator catches the cache up before the first selecting pass after a dense
        // one ([`FixedShapeDecoder::caught_up`]).
        let touched = t.div_ceil(c);
        let groups = index.as_ref().filter(|_| sparse).map(|_| {
            let start = match &at {
                At::Step(position) => position.clone(),
                At::Chunk { start, .. } | At::Held { start } => start.clone(),
            };
            let device = start.device();
            let at = start.div_scalar(c as i64).expand([touched])
                + Tensor::<B, 1, Int>::arange(0..touched as i64, &device);
            let first = at.clone().mul_scalar(c as i64);
            let rows = (first.clone().reshape([touched, 1]).expand([touched, c])
                + Tensor::<B, 1, Int>::arange(0..c as i64, &device)
                    .reshape([1, c])
                    .expand([touched, c]))
            .reshape([touched * c]);
            let rope = cache.hybrid.rope().at(first);
            (at.reshape([touched, 1]), rows, rope)
        });
        drop(positions);
        let mut index_new = Vec::new();
        let mut pooled_new = Vec::new();
        let (mut kv_at, mut rec_at) = (0, 0);
        let mut pending_mlp: Option<(Tensor<B, 3>, Tensor<B, 3>)> = None;
        'layers: for (i, layer) in self.layers.iter().enumerate() {
            if let Some(ple) = &layer.ple {
                let state = ple_state.as_mut().expect("an n-gram state");
                let rows = rows.clone().expect("the host's n-gram rows");
                let delta = match pending_mlp.take() {
                    Some((y, w)) => {
                        let _s = section::<B>(&dev, "ple");
                        let (x_next, delta) = ple.write_and_forward(x, y, w, rows, state, &ending);
                        x = x_next;
                        delta
                    }
                    None => {
                        let _s = section::<B>(&dev, "ple");
                        ple.forward(x.clone(), rows, state, &ending)
                    }
                };
                x = x + delta;
            }
            // After the n-gram part, which the whole model runs once, whatever its layers.
            let (kind, here, of) = m.layer_kind(self.span.start + i, self.span());
            let _layer = burn_tt::profile::layer::<B>(&dev, kind, here, of);
            let attn_in = section::<B>(&dev, "attn.in");
            let (h, w) = match pending_mlp.take() {
                Some((y, w_prev)) => {
                    let (x_next, h, w) = layer.attn_hyper_connection.write_and_read(x, y, w_prev);
                    x = x_next;
                    (h, w)
                }
                None => layer.attn_hyper_connection.read(x.clone()),
            };
            drop(attn_in);
            let y = 'mixer: {
                match (&layer.linear_attn, &layer.self_attn) {
                    (Some(net), None) => {
                        rec_at += 2;
                        let (a, b) = (recurrent[rec_at - 2].clone(), recurrent[rec_at - 1].clone());
                        let [_, _, past, c] = a.dims();
                        let mut conv = a.clone().reshape([1, past, c]);
                        if holds {
                            let (y, held) = net.forward_held(m, h, &conv, &b, self.delta_blocks);
                            rec_new.extend([a, b]);
                            held_new.push(held.unsqueeze_dim::<4>(1));
                            break 'mixer y;
                        }
                        let mut s = b;
                        let y = net.forward(
                            m,
                            h,
                            &mut conv,
                            &mut s,
                            at_all.padding.as_ref(),
                            self.delta_blocks,
                        );
                        rec_new.extend([conv.reshape([1, 1, past, c]), s]);
                        y
                    }
                    (None, Some(attn)) => {
                        kv_at += 2;
                        let index_section = section::<B>(&dev, "attn.index");
                        let (a, b) = (kv[kv_at - 2].clone(), kv[kv_at - 1].clone());
                        let write = at_all
                            .attend
                            .as_ref()
                            .expect("a write for an attention layer");
                        // The chosen groups' ids, or the mask over the cache.
                        let (mut ids, mut mask) = (None, None);
                        if let (Some(indexer), Some((index_write, keys))) = (&layer.indexer, &index)
                        {
                            let (new, q) = {
                                let queries = sparse && !keys_only;
                                indexer.project(cfg, h.clone(), &at_all.rope, queries)
                            };
                            let new = index_write.write(keys[index_new.len()].clone(), new);
                            // The touched groups' keys, written over the cache's where the pass
                            // selects; the cache's as they are where it does not.
                            let old = cache.pooled[pooled_new.len()].clone();
                            let d = cfg.indexer_dim;
                            let pooled = match &groups {
                                Some((at, rows, rope)) => {
                                    let raw = new
                                        .clone()
                                        .reshape([max_len, d])
                                        .select(0, rows.clone())
                                        .reshape([1, 1, touched * c, d]);
                                    let fresh =
                                        indexer.pool(cfg, raw, rope).reshape([touched, 1, d]);
                                    let [_, _, slots, _] = old.dims();
                                    old.reshape([slots, 1, d])
                                        .scatter_nd(at.clone(), fresh, IndexingUpdateOp::Assign)
                                        .reshape([1, 1, slots, d])
                                }
                                None => old,
                            };
                            pooled_new.push(pooled.clone());
                            index_new.push(new);
                            if let Some(q) = q {
                                let grouped = pooled.slice([0..1, 0..1, 0..len / c, 0..d]);
                                if let Some(chosen) = &chosen {
                                    ids = Some(chosen.choose(indexer.scores(q, grouped)));
                                } else {
                                    let visible = visible.clone().expect("a selecting pass");
                                    let skip = indexer.unselected(cfg, q, grouped, len, visible);
                                    let skip = skip.reshape([1, 1, t, len]);
                                    mask = Some(write.later().bool_or(skip));
                                }
                            }
                        }
                        if keys_only {
                            drop(index_section);
                            let (k, v) = attn.keys_fixed(m, h, &at_all.rope, a, b, write);
                            kv_new.extend([k, v]);
                            continue 'layers;
                        }
                        let mask = match &ids {
                            Some(_) => None,
                            None => Some(mask.unwrap_or_else(|| write.later())),
                        };
                        let reads = match (&chosen, ids, &mask) {
                            (Some(chosen), Some(ids), _) => Reads::Chosen(chosen, ids),
                            (_, _, Some(mask)) => Reads::Prefix(mask),
                            _ => unreachable!("ids are a choice's, and else there is a mask"),
                        };
                        drop(index_section);
                        let _s = section::<B>(&dev, "attn.core");
                        let (y, k, v) =
                            attn.forward_fixed(m, h, &at_all.rope, a, b, write, reads, true);
                        kv_new.extend([k, v]);
                        y
                    }
                    _ => unreachable!("a layer has one mixer"),
                }
            };
            let mlp_in = section::<B>(&dev, "mlp.in");
            let (x_next, h, w) =
                layer
                    .mlp_hyper_connection
                    .write_and_read(x, y, w.expect("a block's read"));
            x = x_next;
            drop(mlp_in);
            let y = self.moe(i, h);
            pending_mlp = Some((y, w.expect("a block's read")));
        }
        let hidden = m.hidden;
        let mut streams = None;
        let out = match self.lm_head {
            _ if keys_only => x.reshape([t, cfg.streams()]),
            Some(_) => {
                let last_section = section::<B>(&dev, "final");
                let mixed = match pending_mlp.take() {
                    Some((y, w)) => {
                        let mixer = self.hyper_connection_mixer.as_ref();
                        let mixer = mixer.expect("the last layers' mixer");
                        let (left, mixed, _) = mixer.write_and_read(x, y, w);
                        streams = Some(left.reshape([t, cfg.streams()]));
                        mixed
                    }
                    None => self.mixed(x),
                };
                let row = match at {
                    At::Step(_) => mixed.reshape([1, hidden]),
                    At::Held { .. } => mixed.reshape([t, hidden]),
                    At::Chunk { last, .. } => mixed
                        .reshape([t, hidden])
                        .select(0, last)
                        .reshape([1, hidden]),
                };
                drop(last_section);
                let _head = section::<B>(&dev, "head");
                row.matmul(self.head_weight())
            }
            None => {
                if let Some((y, w)) = pending_mlp.take() {
                    let _s = section::<B>(&dev, "mlp.out");
                    x = write(x, y, w);
                }
                x.reshape([t, cfg.streams()])
            }
        };
        kv_new.extend(rec_new);
        if let Some((_, keys)) = index {
            // A spare layer (an odd count of attention layers) is carried as it is.
            index_new.extend(keys.into_iter().skip(cache.index_layers));
            kv_new.extend(index_new);
            kv_new.extend(pooled_new);
        }
        if let Some(state) = ple_state {
            match (&cache.ple, holds) {
                (Some(old), true) => {
                    kv_new.push(old.clone());
                    held_new.push(state.unsqueeze_dim::<4>(1));
                }
                _ => kv_new.push(state.unsqueeze_dim::<4>(1)),
            }
        }
        kv_new.extend(match holds {
            true => held_new,
            false => cache.held.clone(),
        });
        Passed {
            out,
            streams,
            state: kv_new,
        }
    }

    /// `cache`'s state past the first `kept` (`[1]`, 0 to all) tokens of its last held pass
    /// ([`Self::held_pass`]), one tensor for each of the cache's, in its order: the recurrent states
    /// take those tokens' updates and no others'. The keys and values need nothing: what the
    /// refused tokens wrote lies past the sequence's end, masked until it is written again. After it
    /// nothing is pending (`kept` 0 until the next held pass).
    pub fn settle_held(&self, kept: Tensor<B, 1, Int>, cache: &Qwen4Cache<B>) -> Vec<Tensor<B, 4>> {
        let m = &self.config.mixer;
        let mut state = cache.state();
        assert!(!cache.held.is_empty(), "a cache with room for held updates");
        let last = kept.sub_scalar(1);
        let refused = cache.hybrid.padding_after(m, &last, self.held_rows);
        let running = cache.running();
        let nets = self.layers.iter().filter_map(|l| l.linear_attn.as_ref());
        let flat = |t: &Tensor<B, 4>| {
            let [_, _, rows, w] = t.dims();
            t.clone().reshape([1, rows, w])
        };
        for ((net, held), at) in nets.zip(&cache.held).zip(running.chunks(2)) {
            let (mut conv, mut s) = (flat(&state[at[0]]), state[at[1]].clone());
            net.settle(
                m,
                flat(held),
                &refused,
                &mut conv,
                &mut s,
                self.delta_blocks,
            );
            state[at[0]] = conv.unsqueeze_dim::<4>(1);
            state[at[1]] = s;
        }
        if let Some(ple) = &cache.ple {
            let held = cache.held.last().expect("the n-gram layer's inputs");
            let mut conv = flat(ple);
            let past = conv.dims()[1];
            let rows = crate::short_conv::carry(cache.hybrid.positions(), &last, past);
            After::Ending(rows).advance(&mut conv, flat(held));
            state[*running.last().expect("the n-gram state")] = conv.unsqueeze_dim::<4>(1);
        }
        state
    }

    /// A pass of [`Self::set_held_rows`]' tokens (as [`Enter`]) from `start` (`[1]`) that may yet be
    /// refused, over a cache with nothing pending ([`Self::settle_held`]): the logits after each,
    /// `[t, vocab]` (before the last layers their streams `[t, streams]`), and the new state, whose
    /// recurrent states are the old ones and whose held updates are these tokens'.
    pub fn held_pass(
        &self,
        enter: Enter<B>,
        start: Tensor<B, 1, Int>,
        rows: Option<Tensor<B, 3>>,
        len: usize,
        cache: &Qwen4Cache<B>,
    ) -> Passed<B> {
        self.fixed(enter, rows, At::Held { start }, None, len, cache)
    }
}
