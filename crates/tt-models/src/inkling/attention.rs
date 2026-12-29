//! Attention with a learned relative position bias: its modules, the bias and the pass.

use burn::module::{Module, Param};
use burn::nn::Linear;
use burn::tensor::activation::sigmoid;
use burn::tensor::backend::Backend;
use burn::tensor::{Bool, DType, Int, Tensor, TensorData};

use super::config::InklingConfig;
use super::conv::KvConv;
use super::moe::section;
use super::primitives::{l2_clip, unit, Ones, Scale};
#[cfg(doc)]
use super::Inkling;
use crate::llama::project;

/// The relative position bias's bank of profiles, `[d_rel, extent]`, and once prepared
/// ([`Inkling::prepared`]) as rows, `[extent, d_rel]` in F32: row `d` the profile at distance `d`,
/// what a one-query step gathers; and as a prompt chunk's Toeplitz band.
#[derive(Module, Debug)]
pub struct RelProj<B: Backend> {
    pub(super) proj: Param<Tensor<B, 2>>,
    pub(super) rows: Option<Param<Tensor<B, 2>>>,
    /// The band's table, `[(band_tiles + 1) 32, 32 d_rel]` ([`band_tiles`]): row `(t, j)`
    /// (distance tile `t`, key column `j`), column `(m, k)` (query row `m` of its tile, component
    /// `k`), the profile `proj[k, 32 t + m - j]` where that distance lies in `0..extent`, zero
    /// elsewhere; the last tile's rows all zero ([`band_bias`]).
    pub(super) band: Option<Param<Tensor<B, 2>>>,
    /// `[d_rel, 32 d_rel]`: `[k == k']` at column `(m, k')`, each component repeated for every
    /// row of a tile.
    pub(super) band_spread: Option<Param<Tensor<B, 2>>>,
    /// `[32, 32 d_rel]`: `[m == m']` at column `(m', k)`, a tile row's own row kept.
    pub(super) band_diagonal: Option<Param<Tensor<B, 2>>>,
}

/// Distance tiles a query tile's band covers for profiles `extent` positions long, when the tile's
/// first position is a multiple of 32: the key tile `t` tiles back holds distances
/// `32 t - 31 ..= 32 t + 31`, so tiles `0 ..= ceil(extent / 32)` (33 at Inkling's 1,024).
pub fn band_tiles(extent: usize) -> usize {
    extent.div_ceil(32) + 1
}

impl<B: Backend> RelProj<B> {
    pub(super) fn prepare(&mut self) {
        if self.rows.is_none() {
            // Times one (exact, signed zeros too): a tensor of its own, where the transpose alone
            // would stay a view that every step's row select copies first.
            let rows = self.proj.val().cast(DType::F32).transpose().mul_scalar(1.0);
            self.rows = Some(Param::from_tensor(rows));
        }
        if self.band.is_none() {
            let [dr, extent] = self.proj.dims();
            let device = self.proj.device();
            let rows = self.rows.as_ref().expect("rows").val();
            // The profiles' rows with a zero row after them: where a distance lies outside the
            // extent the band reads it.
            let padded = Tensor::cat(vec![rows, Tensor::zeros([1, dr], &device)], 0);
            let tiles = band_tiles(extent);
            let mut at = Vec::with_capacity((tiles + 1) * 32 * 32);
            for t in 0..=tiles {
                for j in 0..32 {
                    for m in 0..32 {
                        let d = 32 * t as i64 + m - j;
                        let inside = t < tiles && (0..extent as i64).contains(&d);
                        at.push(if inside { d } else { extent as i64 });
                    }
                }
            }
            let n = at.len();
            let at = Tensor::<B, 1, Int>::from_data(TensorData::new(at, [n]), &device);
            let band = padded.select(0, at).reshape([(tiles + 1) * 32, 32 * dr]);
            let pattern = |rows: usize, f: &dyn Fn(usize, usize, usize) -> bool| {
                let v: Vec<f32> = (0..rows)
                    .flat_map(|r| {
                        (0..32 * dr)
                            .map(move |c| (c / dr, c % dr))
                            .map(move |(m, k)| (r, m, k))
                    })
                    .map(|(r, m, k)| if f(r, m, k) { 1.0 } else { 0.0 })
                    .collect();
                Tensor::<B, 2>::from_data(TensorData::new(v, [rows, 32 * dr]), &device)
            };
            self.band = Some(Param::from_tensor(band));
            self.band_spread = Some(Param::from_tensor(pattern(dr, &|r, _, k| r == k)));
            self.band_diagonal = Some(Param::from_tensor(pattern(32, &|r, m, _| r == m)));
        }
    }
}

/// A prompt chunk's position bias as a band (Lottolabs' Toeplitz table): for
/// `rs`, each query row's `d_rel` components (`[t heads, d_rel]`, rows `(query, head)`), the bias
/// `[1, heads, t, n]` over the keys `at` names ([`RelativeIndex`]'s `band`, one index a query
/// tile). A query tile's bias at distance tile `t` is `sum_k diag(rs[:, k]) W[t, k]`, every
/// distance tile at once as one product, `D [t heads, 32 d_rel] x band^T`, `D`'s row `(Q, h, m)`
/// holding row `m`'s components at columns `(m, k)` (`rs (Q, h, m) x spread`, times `diagonal`).
/// Each key's column of the result is then a row select of the product's transpose, its index
/// the pair's distance tile and column, so no op here works on pieces smaller than a tile row
/// and none grows with `rows x keys`, where the dense table's did (56% of a 32-row visit's
/// trace entries). Its sums are `d_rel` products each, as the dense table's, and zero where
/// the distance lies past the extent (the far pairs).
pub(super) fn band_bias<B: Backend>(
    proj: &RelProj<B>,
    rs: Tensor<B, 2>,
    at: &Tensor<B, 1, Int>,
    [t, hs, n]: [usize; 3],
) -> Tensor<B, 4> {
    let dr = rs.dims()[1];
    let nq = t / 32;
    let val = |p: &Option<Param<Tensor<B, 2>>>| p.as_ref().expect("prepared").val();
    let rows = rs
        .reshape([nq, 32, hs, dr])
        .swap_dims(1, 2)
        .reshape([t * hs, dr]);
    // The diagonal, one `[32, 32 d_rel]` block, read again down every query tile's rows as it lies
    // (a block broadcast), where an `expand` copied it `nq heads` times on the card.
    let diagonal = val(&proj.band_diagonal).reshape([1, 32, 32 * dr]);
    let d = (rows
        .matmul(val(&proj.band_spread))
        .reshape([nq * hs, 32, 32 * dr])
        * diagonal)
        .reshape([t * hs, 32 * dr]);
    // `[(band_tiles + 1) 32, t heads]`: row `(t, j)`, column `(Q, h, m)`; then stacked by query
    // tile, `[nq (band_tiles + 1) 32, heads 32]` (whole tiles move), for one select of every
    // tile's rows (`at`, [`band_rows`]): `[nq n, heads 32]`, rows `(Q, key)`.
    let r = val(&proj.band).dims()[0];
    let picked = val(&proj.band)
        .matmul(d.transpose())
        .reshape([r, nq, hs * 32])
        .swap_dims(0, 1)
        .reshape([nq * r, hs * 32])
        .select(0, at.clone());
    // `[nq, heads 32, n]` -> `[heads, nq, 32, n]`, whole `[32, n]` slabs.
    picked
        .reshape([nq, n, hs * 32])
        .swap_dims(1, 2)
        .reshape([nq, hs, 32, n])
        .swap_dims(0, 1)
        .reshape([1, hs, t, n])
}

/// The rows of the band stacked by query tile ([`band_bias`]) for the keys at `keys` (`[n]`,
/// positions), the queries' first position `start` (`[1]`, a multiple of 32): `[t / 32 n]`, query
/// tile `Q`'s keys from `Q n`. Key `p` in tile `kt` at column `j = p % 32`, from query tile `Q`
/// (position tile `Q'`), lies `Q' - kt` tiles back: its row of `Q`'s block is `32 (Q' - kt) + j`
/// while `Q' - kt` is below `tiles` ([`band_tiles`]), else the zero tile's row `j`.
/// `32 (Q' - kt) = start + 32 Q - p + j`, so no division.
pub(super) fn band_rows<B: Backend>(
    start: Tensor<B, 1, Int>,
    keys: Tensor<B, 1, Int>,
    t: usize,
    tiles: usize,
) -> Tensor<B, 1, Int> {
    let [n] = keys.dims();
    let nq = t / 32;
    let device = keys.device();
    let j = keys
        .clone()
        .remainder_scalar(32)
        .reshape([1, n])
        .expand([nq, n]);
    let q = Tensor::<B, 1, Int>::arange(0..nq as i64, &device).reshape([nq, 1]);
    // `32 (Q' - kt)`, `[nq, n]`.
    let back = (start.expand([n]) - keys).reshape([1, n]).expand([nq, n])
        + j.clone()
        + q.clone().mul_scalar(32).expand([nq, n]);
    let outside = back
        .clone()
        .lower_elem(0)
        .bool_or(back.clone().greater_elem(32 * (tiles as i64 - 1)));
    // Query tile `Q`'s block starts at `Q (tiles + 1) 32`.
    let block = q.mul_scalar(32 * (tiles as i64 + 1)).expand([nq, n]);
    let zero = j.clone().add_scalar(32 * tiles as i64);
    ((back + j).mask_where(outside, zero) + block).reshape([nq * n])
}

#[derive(Module, Debug)]
pub struct Attention<B: Backend> {
    pub(super) wq_du: Linear<B>,
    pub(super) wk_dv: Linear<B>,
    pub(super) wv_dv: Linear<B>,
    pub(super) wo_ud: Linear<B>,
    /// The output gate's projection of the query's input.
    pub(super) gate_attn: Linear<B>,
    /// The position state's projection, `[hidden] -> [heads d_rel]`.
    pub(super) wr_du: Linear<B>,
    pub(super) attn_sink_proj: Linear<B>,
    pub(super) q_l2_clip: Scale<B>,
    pub(super) rel_l2_clip: Scale<B>,
    pub(super) rel_logits_proj: RelProj<B>,
    pub(super) k_sconv: KvConv<B>,
    pub(super) v_sconv: KvConv<B>,
}

// ---------------------------------------------------------------------------------------------
// Attention.

/// What every attention of one pass shares, made once from its tokens' positions.
pub struct RelativeIndex<B: Backend> {
    /// Rows of the per-pass `[t extent, heads]` table each `(query, key)` reads: the query's row
    /// times `extent`, plus the distance clamped into `0..extent`. With a band, none.
    index: Option<Tensor<B, 1, Int>>,
    /// `(query, key)` pairs at or past the extent, whose bias is zero: `[1, 1, t, len]`. With a
    /// band, none (its zeros are the far pairs').
    far: Option<Tensor<B, 4, Bool>>,
    /// A prompt chunk of whole query tiles: the band's rows ([`band_rows`]), over every position,
    /// where the bias is made as a band ([`band_bias`]) and neither `index` nor `far` is.
    band: Option<Tensor<B, 1, Int>>,
    /// Keys a full layer's query must not see (later positions), and a sliding layer's (later, or
    /// `window` or more back): `[1, 1, t, len]`.
    full_mask: Tensor<B, 4, Bool>,
    sliding_mask: Tensor<B, 4, Bool>,
    /// The full layers' log scale of each query, one a head, `[1, t, heads, 1]`: a column of the
    /// `[1, t, heads, d]` queries and position states, read as it lies by their product (made once a
    /// chunk; an `expand` to their width at each full layer was a copy on the card). `None` where
    /// every position is below the floor (the scale is exactly 1).
    tau: Option<Tensor<B, 4>>,
    len: usize,
    /// Where attention runs flash-style and a sliding layer's window is fewer blocks than every
    /// one: those blocks (`attention_sinks::window_blocks`) and the pairs over their positions
    /// alone, as `index`, `far` and `sliding_mask` over every position.
    window: Option<Window<B>>,
}

/// A sliding layer's blocks and its pairs over their positions ([`RelativeIndex::window`]).
struct Window<B: Backend> {
    blocks: Tensor<B, 2, Int>,
    index: Option<Tensor<B, 1, Int>>,
    far: Option<Tensor<B, 4, Bool>>,
    band: Option<Tensor<B, 1, Int>>,
    sliding_mask: Tensor<B, 4, Bool>,
    len: usize,
}

impl<B: Backend> RelativeIndex<B> {
    /// For queries at `positions` (`[t]`, consecutive) over the first `len` positions;
    /// `below_floor` when every position is known to be below `log_floor - 1`; `tile_start` when
    /// the first position is known to be a multiple of 32, where a chunk of whole query tiles
    /// makes its bias as a band ([`band_bias`]).
    pub fn new(
        cfg: &InklingConfig,
        positions: Tensor<B, 1, Int>,
        len: usize,
        below_floor: bool,
        tile_start: bool,
    ) -> Self {
        let [t] = positions.dims();
        let device = positions.device();
        assert_eq!(
            cfg.window, cfg.rel_extent,
            "one position table extent for both kinds of layer"
        );
        let extent = cfg.rel_extent as i64;
        // A chunk of whole query tiles from a tile's start makes its bias as a
        // band.
        let banded = tile_start && t >= 32 && t % 32 == 0;
        let tiles = band_tiles(cfg.rel_extent);
        // Each query's pairs with the keys at `keys` (`n` of them): the table rows and the far
        // pairs (or the band's rows), the later keys and the sliding layers' mask.
        let pairs = |keys: Tensor<B, 1, Int>, n: usize| {
            let d = positions.clone().reshape([t, 1]).expand([t, n])
                - keys.clone().reshape([1, n]).expand([t, n]);
            let later = d.clone().lower_elem(0);
            let sliding_mask = later
                .clone()
                .bool_or(d.clone().greater_equal_elem(cfg.window as i64));
            if banded {
                let band = band_rows(positions.clone().narrow(0, 0, 1), keys, t, tiles);
                return (None, None, Some(band), later, sliding_mask);
            }
            let far = d.clone().greater_equal_elem(extent);
            let rows = Tensor::<B, 1, Int>::arange(0..t as i64, &device)
                .mul_scalar(extent)
                .reshape([t, 1])
                .expand([t, n]);
            let index = (d.clamp(0, extent - 1) + rows).reshape([t * n]);
            (Some(index), Some(far), None, later, sliding_mask)
        };
        let (index, far, band, later, sliding_mask) =
            pairs(Tensor::<B, 1, Int>::arange(0..len as i64, &device), len);
        let window = crate::attention_sinks::flash_window(&positions, cfg.window, len).map(
            |(blocks, keys)| {
                let n = keys.dims()[0];
                let (index, far, band, _, sliding_mask) = pairs(keys, n);
                Window {
                    blocks,
                    index,
                    far: far.map(|f| f.reshape([1, 1, t, n])),
                    band,
                    sliding_mask: sliding_mask.reshape([1, 1, t, n]),
                    len: n,
                }
            },
        );
        let tau = (!below_floor).then(|| {
            let p = positions
                .float()
                .add_scalar(1.0)
                .div_scalar(cfg.log_floor as f64);
            p.clamp_min(1.0)
                .log()
                .mul_scalar(cfg.log_alpha)
                .add_scalar(1.0)
                .reshape([1, t, 1, 1])
                .expand([1, t, cfg.heads, 1])
        });
        Self {
            index,
            far: far.map(|f| f.reshape([1, 1, t, len])),
            band,
            full_mask: later.reshape([1, 1, t, len]),
            sliding_mask: sliding_mask.reshape([1, 1, t, len]),
            tau,
            len,
            window,
        }
    }
}

/// The attention's keys and values: what is attended, given this pass's new ones.
pub trait KvSlot<B: Backend> {
    /// Store `k` and `v` (`[1, kv_heads, t, head_dim]`) and return every attended position's,
    /// `[1, kv_heads, len, head_dim]`.
    fn store(&mut self, k: Tensor<B, 4>, v: Tensor<B, 4>) -> (Tensor<B, 4>, Tensor<B, 4>);
}

impl<B: Backend> Attention<B> {
    /// The attention of a layer: queries, gate, sink and position bias from `q_in`, keys from
    /// `k_in`, values from `v_in` (each `[1, t, hidden]`, normed).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward(
        &self,
        cfg: &InklingConfig,
        full: bool,
        q_in: Tensor<B, 3>,
        k_in: Tensor<B, 3>,
        v_in: Tensor<B, 3>,
        kv: &mut dyn KvSlot<B>,
        conv: [&mut Tensor<B, 3>; 2],
        carry: Option<&crate::short_conv::Carry<B>>,
        at: &RelativeIndex<B>,
        ones: &Ones<B>,
    ) -> Tensor<B, 3> {
        let [_, t, _] = q_in.dims();
        let (hs, kvh, hd, dr) = (cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.d_rel);
        let [k_state, v_state] = conv;
        let dev = q_in.device();
        let s = section::<B>(&dev, "attn.qkv");
        let log_scaled = |x: Tensor<B, 4>| match (&at.tau, full) {
            (Some(tau), true) => x * tau.clone(),
            _ => x,
        };
        // Queries: `[1, heads, t, hd]`, clipped after their learned scale.
        let q = project(q_in.clone(), &self.wq_du).cast(DType::F32)
            * self
                .q_l2_clip
                .scale
                .val()
                .cast(DType::F32)
                .reshape([1, 1, hs * hd]);
        let q = l2_clip(q.reshape([1, t, hs, hd]), cfg.qk_clip);
        let q = log_scaled(q).swap_dims(1, 2);
        // Keys and values: projected, convolved, then clipped (keys) or normed (values).
        let kp = project(k_in.clone(), &self.wk_dv);
        let k = self.k_sconv.forward(cfg, kp, k_in, k_state, carry);
        let k = l2_clip(k.reshape([1, t, kvh, hd]), cfg.qk_clip).swap_dims(1, 2);
        let vp = project(v_in.clone(), &self.wv_dv);
        let v = self.v_sconv.forward(cfg, vp, v_in, v_state, carry);
        let v = unit(v.reshape([1, t, kvh, hd]), &ones.head, cfg.eps).swap_dims(1, 2);
        drop(s);
        let s = section::<B>(&dev, "attn.kv_write");
        let (k, v) = kv.store(k, v);
        drop(s);
        let s = section::<B>(&dev, "attn.bias");
        // A sliding layer whose window is fewer blocks than all reads those alone (bit for bit
        // every block's attention: the rest are masked for every query).
        let window = at.window.as_ref().filter(|_| !full);
        let (len, index, far, band) = match window {
            Some(w) => (w.len, &w.index, &w.far, &w.band),
            None => (at.len, &at.index, &at.far, &at.band),
        };
        // The position bias: each head's state times the profiles, read at each pair's distance.
        let rs = project(q_in.clone(), &self.wr_du).cast(DType::F32)
            * self
                .rel_l2_clip
                .scale
                .val()
                .cast(DType::F32)
                .reshape([1, 1, hs * dr]);
        let rs = l2_clip(rs.reshape([1, t, hs, dr]), cfg.rel_clip);
        let rs = log_scaled(rs).reshape([t * hs, dr]);
        let bias = match (band, index, far) {
            // A prompt chunk of whole query tiles: the band, its far pairs zero.
            (Some(band), ..) => {
                let rel = &self.rel_logits_proj;
                let prepared;
                let rel = if rel.band.is_some() {
                    rel
                } else {
                    prepared = {
                        let mut r = rel.clone();
                        r.prepare();
                        r
                    };
                    &prepared
                };
                band_bias(rel, rs, band, [t, hs, len])
            }
            (None, Some(index), Some(far)) => match &self.rel_logits_proj.rows {
                // One query: each key's profile gathered (its distance's row), then one product
                // per head and key, `[heads, len]` as the scores lie: the same sums of `d_rel`
                // products as the table's below, without the table's two transposes.
                Some(rows) if t == 1 => rs
                    .matmul(rows.val().select(0, index.clone()).transpose())
                    .reshape([1, hs, 1, len]),
                _ => {
                    let proj = self.rel_logits_proj.proj.val().cast(DType::F32);
                    let extent = proj.dims()[1];
                    // `[t, heads, extent]` -> rows `(query, distance)`, a column a head.
                    let table = rs
                        .matmul(proj)
                        .reshape([t, hs, extent])
                        .swap_dims(1, 2)
                        .reshape([t * extent, hs]);
                    table
                        .select(0, index.clone())
                        .reshape([1, t, len, hs])
                        .permute([0, 3, 1, 2])
                }
            }
            .mask_fill(far.clone().expand([1, hs, t, len]), 0.0),
            _ => unreachable!("a relative index has a band or a table's rows and far pairs"),
        };
        drop(s);
        let s = section::<B>(&dev, "attn.scores");
        let sink = project(q_in.clone(), &self.attn_sink_proj)
            .cast(DType::F32)
            .reshape([1, t, hs])
            .swap_dims(1, 2)
            .reshape([1, hs, t, 1]);
        let mask = match (full, window) {
            (true, _) => &at.full_mask,
            (false, Some(w)) => &w.sliding_mask,
            (false, None) => &at.sliding_mask,
        };
        // The softmax over the scores and the sink, the sink's column dropped: over at most 512
        // positions one softmax (one op a decode step on the card), past them flash-style blocks,
        // each block's part one op, combined with the sink in order (ADR 0006's amendment).
        let scale = (hd as f64).powf(-0.5);
        let o = match window {
            Some(w) => crate::attention_sinks::attention_sinks_window(
                q,
                k,
                v,
                mask.clone(),
                bias,
                sink,
                scale,
                w.blocks.clone(),
            ),
            None => crate::attention_sinks::attention_sinks_by_length(
                q,
                k,
                v,
                mask.clone(),
                bias,
                sink,
                scale,
            ),
        };
        drop(s);
        let _s = section::<B>(&dev, "attn.out");
        let o = o.swap_dims(1, 2).reshape([1, t, hs * hd]);
        let gate = sigmoid(project(q_in, &self.gate_attn).cast(DType::F32));
        project(o * gate, &self.wo_ud).cast(DType::F32)
    }
}
