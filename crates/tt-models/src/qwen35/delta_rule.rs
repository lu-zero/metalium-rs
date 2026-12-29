//! The delta rule composed of Burn ops: a token at a time, a chunk at a time (the WY form), and in blocks of
//! [`DELTA_BLOCK_ROWS`] rows.

use burn::tensor::backend::Backend;
use burn::tensor::{DType, Int, Tensor};

/// The Gated DeltaNet's delta rule composed of Burn ops, token after token: for each token and
/// value head `h` (its key head `h / (vh / kh)`), `S = S decay`, `d = (v - k S) beta`,
/// `S = S + k^T d`, `o = q S`. `s` is `[n, vh, kd, vd]` and advanced past the tokens, `q` and `k`
/// `[n, t, kh, kd]` (the key heads), `v` `[n, t, vh, vd]`, `decay` and `beta` `[n, t, vh]`. The
/// outputs `[n, t, vh, vd]`. What `burn_tt::delta_rule` computes as one op, bit for bit, and its
/// gate's reference (`step325_delta_rule`).
pub fn delta_rule_composed<B: Backend>(
    s: &mut Tensor<B, 4>,
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
    decay: Tensor<B, 3>,
    beta: Tensor<B, 3>,
) -> Tensor<B, 4> {
    let [n, t, kh, kd] = q.dims();
    let [_, vh, _, vd] = s.dims();
    // Each key head repeated for its value heads, `repeat_interleave` order.
    let groups = vh / kh;
    let widen = |x: Tensor<B, 4>| {
        if groups == 1 {
            x
        } else {
            x.reshape([n, t, kh, 1, kd])
                .repeat_dim(3, groups)
                .reshape([n, t, vh, kd])
        }
    };
    let (q, k) = (widen(q), widen(k));
    // `[1, v_heads, t, width]`, and the per-token scalars `[1, v_heads, t, 1]`.
    let (q, k, v) = (q.swap_dims(1, 2), k.swap_dims(1, 2), v.swap_dims(1, 2));
    // Each token's decay as a column of the state's `[v_heads k_dim, v_dim]` matrix, `[1, t,
    // v_heads, k_dim]`: the card multiplies the state by a column where it lies, where a
    // scalar a head would first be expanded to the state's whole size.
    let decay = decay.unsqueeze_dim::<4>(3).expand([n, t, vh, kd]);
    let beta = beta.swap_dims(1, 2).unsqueeze_dim::<4>(3);

    let mut outs = Vec::with_capacity(t);
    for i in 0..t {
        let row =
            |x: &Tensor<B, 4>, width: usize| x.clone().slice([0..n, 0..vh, i..i + 1, 0..width]);
        let (q_i, k_i, v_i) = (row(&q, kd), row(&k, kd), row(&v, vd));
        let decay_i = decay
            .clone()
            .slice([0..n, i..i + 1, 0..vh, 0..kd])
            .reshape([n, vh, kd, 1]);
        let state = s.clone() * decay_i;
        // What the state already predicts for this key, and the correction written for it
        // (the key as a column: `k^T`, the same values).
        let predicted = k_i.clone().matmul(state.clone());
        let delta = (v_i - predicted) * row(&beta, 1);
        let state = state + k_i.reshape([n, vh, kd, 1]).matmul(delta);
        outs.push(q_i.matmul(state.clone()));
        *s = state;
    }
    Tensor::cat(outs, 2).swap_dims(1, 2)
}

/// The delta rule of [`delta_rule_composed`] computed a block of up to `block` tokens at a time
/// (the chunkwise, WY form: `torch_chunk_gated_delta_rule`, flash-linear-attention's, and
/// `ttnn.transformer.chunk_gated_delta_rule`'s): the same function, its sums taken in another
/// order, so it agrees with the token-at-a-time rule to rounding (`delta_bound`), not bit for
/// bit. `g` is the log of the decay (`decay = exp(g)`; a padding row's 0, its `beta` 0), the other
/// shapes [`delta_rule_composed`]'s. Per value head and block, `G` the running sum of `g` in the
/// block and `Kb = beta K`:
/// - `A = strictly_lower((Kb K^T) exp(G_i - G_j))`, `T = (I + A)^-1` by doubling
///   (`(I + N)(I + N^2)(I + N^4)...`, `N = -A` nilpotent): `log2 block` squarings, no per-row step;
/// - `W = T (Kb exp(G))`, `U = T (beta V)`, `V' = U - W S`;
/// - `O = (Q exp(G)) S + lower((Q K^T) exp(G_i - G_j)) V'`;
/// - `S = exp(G_last) S + (K exp(G_last - G))^T V'`.
///
/// Every `exp` argument is at most 0: the triangle's are masked before it.
///
/// No model runs it (`docs/learnings/failed-approaches.md`): composed of Burn ops on the card it has
/// no block both within Qwen4's quality floor and faster than `burn_tt::delta_rule` (the Matrix
/// Unit's products lose `T` of alike keys at blocks of 8 or more; blocks of 4 are 17% slower).
/// Retried 2026-12-18 at blocks of 64 with `MatmulMode::Accurate`
/// products and `T` merged from blocks of 16 ([`unit_lower_inverse`]): numerically it holds (ttsim,
/// step341's `probe_accurate_products_at_large_blocks`), but composed it multiplies a 32-row chunk's
/// ops tenfold (four layers on the dummy: 500 to 4,796 ops, 2.9M to 29M entries, estimate +77%).
/// It is the oracle of [`delta_rule_blocks`], the same form at blocks of 32 as a wide part of
/// batched ops and one op for the recurrence, which the model runs.
pub fn delta_rule_chunkwise<B: Backend>(
    s: &mut Tensor<B, 4>,
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
    g: Tensor<B, 3>,
    beta: Tensor<B, 3>,
    block: usize,
) -> Tensor<B, 4> {
    delta_rule_chunkwise_with(s, q, k, v, g, beta, block, |a, b| a.matmul(b))
}

/// The largest diagonal block [`delta_rule_chunkwise`]'s [`unit_lower_inverse`] inverts by its
/// power product.
pub const POWER_BLOCK: usize = 16;

/// `(I + A)^-1` for each strictly lower triangular `[c, c]` matrix `A` of `a` (`[n, h, c, c]`, F32),
/// each product `mm`.
///
/// Blocks of up to `leaf` rows are the power product `(I + N)(I + N^2)(I + N^4)...` of `N = -A`,
/// which ends once the power passes the block (`N^c = 0`). Larger blocks are split in two and
/// merged as `[[T11, 0], [-T22 A21 T11, T22]]` (FLA's `solve_tril`), the two halves' inverses one
/// batch where they are the same size. The power product alone is unstable past 16 rows
/// ([`POWER_BLOCK`]): when keys are alike its powers grow like `|N|^k` and cancel, and the error on
/// the card went from the token op's 1e-3 to 1e5-1e10 at 32 and 64 rows (step341's
/// `probe_accurate_products_at_large_blocks`, 2026-12-18).
pub fn unit_lower_inverse<B: Backend>(
    a: Tensor<B, 4>,
    leaf: usize,
    mm: &dyn Fn(Tensor<B, 4>, Tensor<B, 4>) -> Tensor<B, 4>,
) -> Tensor<B, 4> {
    let [n, h, c, _] = a.dims();
    let device = a.device();
    if c > leaf {
        let half = (c / 2).div_ceil(leaf) * leaf;
        let (a11, a22) = (
            a.clone().slice([0..n, 0..h, 0..half, 0..half]),
            a.clone().slice([0..n, 0..h, half..c, half..c]),
        );
        let (t11, t22) = if c - half == half {
            let both = unit_lower_inverse(Tensor::cat(vec![a11, a22], 1), leaf, mm);
            (
                both.clone().slice([0..n, 0..h, 0..half, 0..half]),
                both.slice([0..n, h..2 * h, 0..half, 0..half]),
            )
        } else {
            (
                unit_lower_inverse(a11, leaf, mm),
                unit_lower_inverse(a22, leaf, mm),
            )
        };
        let a21 = a.slice([0..n, 0..h, half..c, 0..half]);
        let t21 = mm(t22.clone(), mm(a21, t11.clone())).neg();
        let zeros = Tensor::<B, 4>::zeros([n, h, half, c - half], (&device, DType::F32));
        return Tensor::cat(
            vec![
                Tensor::cat(vec![t11, zeros], 3),
                Tensor::cat(vec![t21, t22], 3),
            ],
            2,
        );
    }
    let index = Tensor::<B, 1, Int>::arange(0..c as i64, &device);
    let row = index.clone().reshape([c, 1]).expand([c, c]);
    let col = index.reshape([1, c]).expand([c, c]);
    let eye = Tensor::<B, 2>::zeros([c, c], (&device, DType::F32))
        .mask_fill(row.equal(col), 1.0)
        .unsqueeze::<4>()
        .expand([n, h, c, c]);
    let neg = a.neg();
    let mut inverse = eye + neg.clone();
    let mut power = neg;
    let mut reach = 2;
    while reach < c {
        power = mm(power.clone(), power);
        inverse = inverse.clone() + mm(inverse, power.clone());
        reach *= 2;
    }
    inverse
}

/// [`delta_rule_chunkwise`] with each of its products `a b` computed as `product(a, b)`.
#[allow(clippy::too_many_arguments)]
pub fn delta_rule_chunkwise_with<B: Backend>(
    s: &mut Tensor<B, 4>,
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
    g: Tensor<B, 3>,
    beta: Tensor<B, 3>,
    block: usize,
    product: impl Fn(Tensor<B, 4>, Tensor<B, 4>) -> Tensor<B, 4>,
) -> Tensor<B, 4> {
    let mm = product;
    let [n, t, kh, kd] = q.dims();
    let [_, vh, _, vd] = s.dims();
    assert!(block > 0, "a block of at least one token");
    let device = q.device();
    let groups = vh / kh;
    let widen = |x: Tensor<B, 4>| {
        if groups == 1 {
            x
        } else {
            x.reshape([n, t, kh, 1, kd])
                .repeat_dim(3, groups)
                .reshape([n, t, vh, kd])
        }
    };
    // `[n, v_heads, t, width]`, and the per-token scalars `[n, v_heads, t]`.
    let (q, k, v) = (
        widen(q).swap_dims(1, 2),
        widen(k).swap_dims(1, 2),
        v.swap_dims(1, 2),
    );
    let (g, beta) = (g.swap_dims(1, 2), beta.swap_dims(1, 2));

    let mut outs = Vec::with_capacity(t.div_ceil(block));
    for start in (0..t).step_by(block) {
        let c = block.min(t - start);
        let rows = |x: &Tensor<B, 4>, width: usize| {
            x.clone().slice([0..n, 0..vh, start..start + c, 0..width])
        };
        let (qb, kb, vb) = (rows(&q, kd), rows(&k, kd), rows(&v, vd));
        let gb = g.clone().slice([0..n, 0..vh, start..start + c]);
        let bb = beta
            .clone()
            .slice([0..n, 0..vh, start..start + c])
            .unsqueeze_dim::<4>(3);
        // The running log decay `[n, vh, c]`, and `G_i - G_j` `[n, vh, c, c]`.
        let big_g = gb.cumsum(2);
        let diff = big_g.clone().unsqueeze_dim::<4>(3) - big_g.clone().unsqueeze_dim::<4>(2);
        // Row and column indices `[c, c]`, made on the device (no upload inside a capture).
        let index = Tensor::<B, 1, Int>::arange(0..c as i64, &device);
        let row = index.clone().reshape([c, 1]).expand([c, c]);
        let col = index.reshape([1, c]).expand([c, c]);
        let decays = |offset: i64| {
            // Zero where `j > i - offset` (above the triangle), `exp(G_i - G_j)` on and below it,
            // the exponent masked first so that every `exp` argument is at most 0.
            let above = col
                .clone()
                .greater(row.clone().sub_scalar(offset))
                .unsqueeze::<4>()
                .expand([n, vh, c, c]);
            diff.clone()
                .mask_fill(above.clone(), 0.0)
                .exp()
                .mask_fill(above, 0.0)
        };
        let strict = decays(1);
        let lower = decays(0);
        let k_t = kb.clone().swap_dims(2, 3);
        let kbeta = kb.clone() * bb.clone();
        let inverse = unit_lower_inverse(mm(kbeta.clone(), k_t.clone()) * strict, POWER_BLOCK, &mm);
        let grow = big_g.clone().exp().unsqueeze_dim::<4>(3);
        let w = mm(inverse.clone(), kbeta * grow.clone());
        let u = mm(inverse, vb * bb);
        let fresh = u - mm(w, s.clone());
        let attn = mm(qb.clone(), k_t) * lower;
        outs.push(mm(qb * grow, s.clone()) + mm(attn, fresh.clone()));
        let last = big_g.clone().slice([0..n, 0..vh, c - 1..c]);
        let carry = last.clone().exp().unsqueeze_dim::<4>(3);
        let tail = (last.expand([n, vh, c]) - big_g)
            .exp()
            .unsqueeze_dim::<4>(3);
        *s = s.clone() * carry + mm((kb * tail).swap_dims(2, 3), fresh);
    }
    Tensor::cat(outs, 2).swap_dims(1, 2)
}

/// The rows of a block of [`delta_rule_blocks`]: one tile, the step of the card's recurrence
/// (`tt_kernels::delta_blocks`).
pub const DELTA_BLOCK_ROWS: usize = 32;

/// The fewest tokens whose DeltaNet output is normed token-major, as one grouped norm over
/// `[n, t, value_dim]` ([`GatedNorm::forward_grouped`]): a tile row of them. Fewer (a decode step)
/// norm the heads as rows, which fill a tile row where one token's row fills 1/32 of each tile.
pub const GROUPED_NORM_ROWS: usize = 32;

/// The chunkwise delta rule's wide part ([`delta_blocks_wide`]): what its in-order part reads for
/// every value head and block of [`DELTA_BLOCK_ROWS`] rows, `nb` blocks over `tp = nb 32` rows
/// (the chunk's rows, padded with zero rows), all F32. Block `b` of head `h` is rows
/// `b 32 .. b 32 + 32` of `[n, vh, tp, _]`, `kd` rows from `b kd` of `kdt`.
#[derive(Clone, Debug)]
pub struct DeltaBlocks<B: Backend> {
    /// `T (beta K exp(G))`, `[n, vh, tp, kd]`.
    pub w: Tensor<B, 4>,
    /// `T (beta V)`, `[n, vh, tp, vd]`.
    pub u: Tensor<B, 4>,
    /// `Q exp(G)`, `[n, vh, tp, kd]`.
    pub qg: Tensor<B, 4>,
    /// `lower_incl(Q K^T exp(G_i - G_j))`, `[n, vh, tp, 32]`.
    pub p: Tensor<B, 4>,
    /// `(K exp(G_last - G))^T`, each block's `[kd, 32]` stacked: `[n, vh, nb kd, 32]`.
    pub kdt: Tensor<B, 4>,
    /// `exp(G_last)`, each block's value on its 32 rows: `[n, vh, tp, 1]`.
    pub gamma: Tensor<B, 4>,
}

/// The wide part of the chunkwise delta rule ([`delta_rule_chunkwise`] at blocks of
/// [`DELTA_BLOCK_ROWS`]): everything that does not read the state, for every value head and block
/// at once, as batched Burn ops whose count does not grow with the rows (the blocks are a tensor
/// axis, `[n, vh nb, 32, _]`). `q`, `k` `[n, t, kh, kd]`, `v` `[n, t, vh, vd]`, `g` (log decay)
/// and `beta` `[n, t, vh]`, a padding row's `g` and `beta` 0; the rows are padded to whole blocks
/// with zero rows (which, with `beta` 0, write nothing and, with `g` 0, decay nothing).
///
/// The products of `A`, `T`, `W` and `U` are the backend's own (on the card the fast ones;
/// `MatmulMode::Accurate` was slower than the token recurrence and still missed the agreement
/// floor: failed-approaches.md), `T` from [`unit_lower_inverse`]. Every `exp` argument is at
/// most 0, the triangle's masked before it.
pub fn delta_blocks_wide<B: Backend>(
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
    g: Tensor<B, 3>,
    beta: Tensor<B, 3>,
) -> DeltaBlocks<B> {
    blocks_from(wy_wide(q, k, v, g, beta))
}

/// [`DeltaBlocks`] from the wide part's tensors before `T`: `T` from [`unit_lower_inverse`] (power
/// products on blocks of up to 4 rows), `W` and `U` one product of it.
fn blocks_from<B: Backend>(x: Wide<B>) -> DeltaBlocks<B> {
    let kdt = x.kdt();
    let [n, h, c, kd] = x.rw.dims();
    let vd = x.ru.dims()[3];
    let vh = x.vh;
    let tp = h / vh * c;
    let inverse = unit_lower_inverse(x.a, 4, &|a, b| a.matmul(b));
    let wu = inverse.matmul(Tensor::cat(vec![x.rw, x.ru], 3));
    let (w, u) = (
        wu.clone().slice([0..n, 0..h, 0..c, 0..kd]),
        wu.slice([0..n, 0..h, 0..c, kd..kd + vd]),
    );
    DeltaBlocks {
        w: w.reshape([n, vh, tp, kd]),
        u: u.reshape([n, vh, tp, vd]),
        qg: x.qg,
        p: x.p,
        kdt,
        gamma: x.gamma,
    }
}

/// The chunkwise delta rule's wide part for the fused op ([`delta_wy_wide`]): [`DeltaBlocks`]'s
/// `qg`, `p`, `kdt` and `gamma`, and instead of `W` and `U` what the op solves them from, all F32
/// in the same layouts (block `b` of head `h` is rows `b 32 .. b 32 + 32` of `[n, vh, tp, _]`).
#[derive(Clone, Debug)]
pub struct DeltaWy<B: Backend> {
    /// `strictly_lower(beta K K^T exp(G_i - G_j))`, `[n, vh, tp, 32]`: zero on and above each
    /// block's diagonal.
    pub a: Tensor<B, 4>,
    /// `beta K exp(G)`, `[n, vh, tp, kd]`: `W`'s right-hand side.
    pub rw: Tensor<B, 4>,
    /// `beta V`, `[n, vh, tp, vd]`: `U`'s right-hand side.
    pub ru: Tensor<B, 4>,
    pub qg: Tensor<B, 4>,
    pub p: Tensor<B, 4>,
    pub kdt: Tensor<B, 4>,
    pub gamma: Tensor<B, 4>,
}

/// The wide part's tensors before `T`: `a`, `rw` and `ru` per block (`[n, vh nb, 32, _]`), the
/// rest in [`DeltaBlocks`]' layouts, and the value heads.
#[derive(Clone)]
struct Wide<B: Backend> {
    a: Tensor<B, 4>,
    rw: Tensor<B, 4>,
    ru: Tensor<B, 4>,
    qg: Tensor<B, 4>,
    p: Tensor<B, 4>,
    /// `Kd` per block, `[n, vh nb, 32, kd]`: `Kd^T` is its blocks transposed ([`Wide::kdt`]).
    kd: Tensor<B, 4>,
    gamma: Tensor<B, 4>,
    vh: usize,
}

impl<B: Backend> Wide<B> {
    /// `Kd^T` stacked, `[n, vh, nb kd, 32]`: each block's `Kd` transposed (a copy).
    fn kdt(&self) -> Tensor<B, 4> {
        let [n, h, c, kd] = self.kd.dims();
        self.kd
            .clone()
            .swap_dims(2, 3)
            .reshape([n, self.vh, h / self.vh * kd, c])
    }
}

/// Everything of the wide part but `T` and its products.
fn wy_wide<B: Backend>(
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
    g: Tensor<B, 3>,
    beta: Tensor<B, 3>,
) -> Wide<B> {
    const C: usize = DELTA_BLOCK_ROWS;
    let [n, t, kh, kd] = q.dims();
    let [_, _, vh, vd] = v.dims();
    let device = q.device();
    let nb = t.div_ceil(C);
    let (tp, h) = (nb * C, vh * nb);
    // Zero rows to whole blocks.
    let pad4 = |x: Tensor<B, 4>| {
        if tp == t {
            return x;
        }
        let [a, _, b, c] = x.dims();
        let zeros = Tensor::<B, 4>::zeros([a, tp - t, b, c], (&device, DType::F32));
        Tensor::cat(vec![x, zeros], 1)
    };
    let pad3 = |x: Tensor<B, 3>| {
        if tp == t {
            return x;
        }
        let zeros = Tensor::<B, 3>::zeros([n, tp - t, vh], (&device, DType::F32));
        Tensor::cat(vec![x, zeros], 1)
    };
    let groups = vh / kh;
    // Each head's rows as blocks, `[n, heads, nb, 32, width]`: the token-major projection seen
    // head-major, a view on the card (a head is a run of whole tile columns of its rows; splitting
    // the rows into blocks keeps it one), where merging the heads with the blocks would copy.
    let heads = |x: Tensor<B, 4>, heads: usize, width: usize| {
        x.swap_dims(1, 2).reshape([n, heads, nb, C, width])
    };
    // `q` and `k` head-major with each key head repeated for its value heads (`repeat_interleave`
    // order), `[n, vh nb, 32, kd]`: the repeat a broadcast view, then one copy of whole tiles (each
    // output tile is one tile of the projection, whose heads are whole tile columns once normed as
    // they lie), where repeating token rows and then transposing them copied twice.
    let widened = |x: Tensor<B, 4>| {
        let x = heads(pad4(x), kh, kd);
        let x = if groups == 1 {
            x
        } else {
            x.unsqueeze_dim::<6>(2)
                .expand([n, kh, groups, nb, C, kd])
                .reshape([n, vh, nb, C, kd])
        };
        x.reshape([n, h, C, kd])
    };
    let (q, k) = (widened(q), widened(k));
    // `v` stays a view until `beta`'s product writes it head-major.
    let v = heads(pad4(v), vh, vd);
    let blocks3 = |x: Tensor<B, 3>| x.swap_dims(1, 2).reshape([n, h, C]);
    let (g, beta) = (blocks3(pad3(g)), blocks3(pad3(beta)));
    // The running log decay in each block, and `G_i - G_j` `[n, h, 32, 32]`.
    let big_g = g.cumsum(2);
    let diff = big_g.clone().unsqueeze_dim::<4>(3) - big_g.clone().unsqueeze_dim::<4>(2);
    let index = Tensor::<B, 1, Int>::arange(0..C as i64, &device);
    let row = index.clone().reshape([C, 1]).expand([C, C]);
    let col = index.reshape([1, C]).expand([C, C]);
    let decays = |offset: i64| {
        let above = col
            .clone()
            .greater(row.clone().sub_scalar(offset))
            .unsqueeze::<4>()
            .expand([n, h, C, C]);
        diff.clone()
            .mask_fill(above.clone(), 0.0)
            .exp()
            .mask_fill(above, 0.0)
    };
    let (strict, lower) = (decays(1), decays(0));
    let bb = beta.unsqueeze_dim::<4>(3);
    let k_t = k.clone().swap_dims(2, 3);
    let kbeta = k.clone() * bb.clone();
    let grow = big_g.clone().exp().unsqueeze_dim::<4>(3);
    let a = kbeta.clone().matmul(k_t.clone()) * strict;
    let p = q.clone().matmul(k_t) * lower;
    let qg = q * grow.clone();
    let last = big_g.clone().slice([0..n, 0..h, C - 1..C]);
    let gamma = last.clone().exp().expand([n, h, C]).reshape([n, vh, tp, 1]);
    let tail = (last.expand([n, h, C]) - big_g).exp().unsqueeze_dim::<4>(3);
    Wide {
        a,
        rw: kbeta * grow,
        ru: (v * bb.clone().reshape([n, vh, nb, C, 1])).reshape([n, h, C, vd]),
        qg: qg.reshape([n, vh, tp, kd]),
        p: p.reshape([n, vh, tp, C]),
        kd: k * tail,
        gamma,
        vh,
    }
}

/// The wide part of the chunkwise delta rule for the fused op (`burn_tt::delta_wy`): what
/// [`delta_blocks_wide`] computes but `T` and its products, which the op solves in F32 on the card
/// (`A` and the right-hand sides instead of `W` and `U`). The same inputs; `A`'s product is the
/// backend's own.
pub fn delta_wy_wide<B: Backend>(
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
    g: Tensor<B, 3>,
    beta: Tensor<B, 3>,
) -> DeltaWy<B> {
    wy_from(wy_wide(q, k, v, g, beta))
}

/// [`DeltaWy`] from the wide part's tensors before `T`.
fn wy_from<B: Backend>(x: Wide<B>) -> DeltaWy<B> {
    let kdt = x.kdt();
    let [n, h, c, kd] = x.rw.dims();
    let vd = x.ru.dims()[3];
    let tp = h / x.vh * c;
    DeltaWy {
        a: x.a.reshape([n, x.vh, tp, c]),
        rw: x.rw.reshape([n, x.vh, tp, kd]),
        ru: x.ru.reshape([n, x.vh, tp, vd]),
        qg: x.qg,
        p: x.p,
        kdt,
        gamma: x.gamma,
    }
}

/// The chunkwise delta rule's in-order part composed of Burn ops, block after block: for each
/// block `b`, `V' = U - W S`, `O = Qg S + P V'`, `S = gamma S + Kd^T V'`. `s` `[n, vh, kd, vd]` is
/// advanced past the blocks; the outputs `[n, vh, tp, vd]`. The stand-in, after
/// [`delta_blocks_wide`], where `burn_tt::delta_wy` does not apply (another backend).
pub fn delta_blocks_composed<B: Backend>(s: &mut Tensor<B, 4>, x: &DeltaBlocks<B>) -> Tensor<B, 4> {
    const C: usize = DELTA_BLOCK_ROWS;
    let [n, vh, kd, vd] = s.dims();
    let tp = x.w.dims()[2];
    let mut outs = Vec::with_capacity(tp / C);
    for b in 0..tp / C {
        let rows = |t: &Tensor<B, 4>, width: usize| {
            t.clone().slice([0..n, 0..vh, b * C..(b + 1) * C, 0..width])
        };
        let (w, u, qg, p) = (
            rows(&x.w, kd),
            rows(&x.u, vd),
            rows(&x.qg, kd),
            rows(&x.p, C),
        );
        let kdt = x
            .kdt
            .clone()
            .slice([0..n, 0..vh, b * kd..(b + 1) * kd, 0..C]);
        let gamma = x.gamma.clone().slice([0..n, 0..vh, b * C..b * C + 1, 0..1]);
        let fresh = u - w.matmul(s.clone());
        outs.push(qg.matmul(s.clone()) + p.matmul(fresh.clone()));
        *s = s.clone() * gamma + kdt.matmul(fresh);
    }
    Tensor::cat(outs, 2)
}

/// The delta rule of [`delta_rule_composed`] chunkwise in blocks of [`DELTA_BLOCK_ROWS`] (the
/// performance contract's prefill). On the card one fused op a
/// chunk: the wide part's element-wise work and `A`, `P` as batched ops
/// ([`delta_wy_wide`]), then `burn_tt::delta_wy`, which solves each block's `W` and `U` in F32 and
/// runs the recurrence, each head's state through L1 once. Where it does not apply (another
/// backend, a shape it does not take; each said once by name), composed of Burn ops: `T`'s products
/// ([`delta_blocks_wide`]), then the recurrence ([`delta_blocks_composed`]). The same function as [`delta_rule_chunkwise`] at blocks of
/// 32, its sums in another order. `g` is the log decay (a padding row's 0, its `beta` 0), the
/// other shapes [`delta_rule_composed`]'s; the outputs `[n, t, vh, vd]`.
pub fn delta_rule_blocks<B: Backend>(
    s: &mut Tensor<B, 4>,
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    v: Tensor<B, 4>,
    g: Tensor<B, 3>,
    beta: Tensor<B, 3>,
) -> Tensor<B, 4> {
    let [n, t, vh, vd] = v.dims();
    let wide = wy_wide(q, k, v, g, beta);
    let x = wy_from(wide.clone());
    let out = match burn_tt::delta_wy(s, &x.a, &x.rw, &x.ru, &x.qg, &x.p, &x.kdt, &x.gamma) {
        Some((out, next)) => {
            *s = next;
            out
        }
        None => {
            // Each refused shape said once.
            static SAID: std::sync::Mutex<Vec<Vec<usize>>> = std::sync::Mutex::new(Vec::new());
            let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
            let shape = s.dims().to_vec();
            if !said.contains(&shape) {
                eprintln!(
                    "delta rule WY: the fused op does not take a state of {shape:?} on this \
                     backend; the rule is composed of Burn ops instead"
                );
                said.push(shape);
            }
            drop(said);
            delta_blocks_composed(s, &blocks_from(wide))
        }
    }
    .swap_dims(1, 2);
    if out.dims()[1] == t {
        out
    } else {
        out.slice([0..n, 0..t, 0..vh, 0..vd])
    }
}
