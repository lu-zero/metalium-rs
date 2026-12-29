# Burn operations on the card: contracts and limits

What `burn-tt` promises for each family of the pinned Burn 0.21 operation traits: how the result compares with
`burn-flex`, which shapes and dtypes it takes, what it refuses, and the gate that holds it. Whether a method is
native, composed from native ones or unsupported is in the generated [burn-op-coverage.md](burn-op-coverage.md);
adding or changing one is [adding-an-op.md](adding-an-op.md).

Gates are files in `crates/tt-tests/tests/`, named by their number. The implementation is `crates/burn-tt/src/ops.rs`
and `ops/`; each function's doc comment is the detailed contract. Ids such as S4 or R1 in older comments are rows of
[isa-coverage.md](../learnings/isa-coverage.md).

## Rules that hold for every operation

- **No host fallback.** What the card cannot do fails with the operation's name and its operands' shapes, dtypes and
  layouts. The host builds addresses and constants from *shapes*; it never computes on tensor values. A read back is
  allowed only where the result's shape depends on the data, and then the smallest one: `bool_argwhere` reads a 4-byte
  count.
- **Half precision (BF16, F16) computes in F32 and rounds once**, at the operation's output, ties to even. Rounding
  every step of a composition instead is what makes a half-type result miss its tolerance, so a composed Burn default
  that loses precision is overridden (`grid_sample_2d`, `ctc_loss`). Element-wise arithmetic and the `NATIVE_BF16`
  list in `xtask/src/gen_burn.rs` read BF16 operands as they lie, with the same bits. Subnormals flush to a signed
  zero. Operands of one operation share a dtype.
- **Precision classes.** *Exact*: bit for bit Flex's, NaN payloads, signed zeros and infinities included where the
  text says "moves words". *Bounded*: bit for bit the program's own interpreter, and within a bound derived beside the
  gate of the true function. The Matrix Unit's matmul is neither ([below](#matmul)).
- **A view stays a view.** Reshape, transpose, permute, dimension swaps and slices with positive steps are strided
  views of one buffer; an operation that needs a plain matrix has it copied on the card.
- **ttsim cannot narrow to BF16** (it refuses `PACR` mode `0x105`), so BF16 results are gated on silicon only.
- F64, integers other than I32, and Burn's portable quantization are refused. BFP is a storage format, not a dtype
  ([storage-formats.md](storage-formats.md)).

## Matmul

`float_matmul`, `linear`, `conv`, `attention` and their gradients share one product and take the attachment's
`MatmulMode` ([matmul.md](matmul.md) for how it is planned and run):

| Mode | Result | Cost |
|---|---|---|
| `Fast` (default) | Matrix Unit. F32 operands truncated to TF32 (10 explicit mantissa bits); each group of eight products rounds to a quantum set by its largest. Bound: `step158` | 1 |
| `Accurate` | Integer slices with shared exponents on the Matrix Unit: within a derived bound of exact (`step163`), for magnitudes from `2^-64` to `2^64` | tens |
| `Exact` | F32 SFPU products summed in `k` order (`step159`) | thousands |

- Any rank; a right-hand side without a real batch folds the left one's batch into rows. Batched, broadcast and
  strided operands are read where they lie. A long `K` runs in blocks (`step68`).
- `Exact` refuses more than 2^20 products a chunk for one `k` (`set_exact_matmul_chunk_products`) or 1,024 chunks.
  Neither `Exact` nor `Accurate` runs on a mesh or a tensor-parallel device.
- `int_matmul` is exact modulo 2^32, composed from `int_mul` and `int_sum_dim`, up to 2^22 elements of
  `batch * M * K * N` (`step128`).

## Element-wise and unary

| Operations | Contract | Notes, gates |
|---|---|---|
| `add`, `sub`, `mul` and scalar forms | exact on normals | Broadcasts at any rank. Subnormals flush; `SFPMAD` is not a fused multiply-add. |
| `div`, `recip` | within 1 ulp | `step28` |
| `remainder` | exact | Flex's `((a % b) + b) % b`; a NaN result is canonical. `step133`, `step134` |
| `neg`, `abs`, `sign`, `clamp*`, comparisons, `is_nan`, `is_inf` | exact | Comparisons return resident `Bool`. |
| `mask_where`, `mask_fill` | exact, moves words | Any operand may broadcast (`step151`). |
| `exp`, `log`, `log1p`, `sqrt`, `powf*`, `powi*` | bounded | `powf(inf, subnormal)` is NaN here and `inf` in Flex. `step29`, `step45`, `step151` |
| `erf`, `tanh`, the hyperbolic functions and inverses | bounded | |
| `sin`, `cos`, `tan` | bounded for every finite input | `step46` |
| `atan`, `asin`, `acos`, `atan2` | bounded | `atan2` refuses operands of different shapes: expand them first. |
| `round`, `floor`, `ceil`, `trunc` | exact | `round` is ties to even. `step72` |
| `float_into_int` | exact | Truncates, saturates, NaN becomes 0. |
| `float_cast` | exact or rounded once | Among F32, BF16 and F16. A large enough view is cast in place of its buffer and stays a view. |
| `float_cross` | the device's `mul` and `sub` | `step128` |

`TT_MATH=approx` replaces `exp`, `log`, `recip`, `sigmoid`, `tanh` and `gelu` with faster programs under wider derived
bounds (`step145`, `step146`).

## Activations

| Operations | Contract |
|---|---|
| `relu`, `leaky_relu`, `prelu`, `hard_sigmoid`, `sigmoid_backward` | exact |
| `sigmoid`, `gelu`, `log_sigmoid` and the other backwards | bounded (`step47`) |
| `softmax`, `log_softmax`, `softmin` | bounded with `n` the axis length; any rank and axis (`step32`, `step149`). Long rows and short rows each have a one-op path. |

## Reductions, scans, order

| Operations | Contract and limits |
|---|---|
| `sum`, `mean`, `prod` and `*_dim` | F32, any axis, in a fixed order of the card's own. Within a derived bound, not Flex's bits. `mean` divides on the SFPU. An integer mean wraps its sum before a checked division. |
| `max_dim`, `argmax`, `argmin` | First tie and first NaN win. Index results are I32; an axis of at most 2^23. Up to 32 rows along the last axis is one op (`step211`). |
| `min*`, `max_abs*`, `any*`, `all*` | Burn's compositions over the above. |
| `cumsum`, `cumprod`, `cummin`, `cummax` | Inclusive, in logical order. NaN propagates; the earlier of equals stays (`step130`, `step131`). |
| `sort*`, `argsort`, `argtopk`, `topk` | F32 in `total_cmp` order, or I32. Stable, any rank. **An axis of at most 1,024**; a longer one is refused. Empty inputs are refused (`step135`, `step136`). |
| I32 `sum`, `prod`, `max`, `min` | Wrapping, signed (`step80`, `step132`). |

For the `k` largest of a longer row (`k` up to 16) use `burn_tt::top_k_ids`; for larger `k`, `wide_top_k_ids`. A sampler on
the host reads back `top_k_candidates` instead of a vocabulary: short lists that prove whether they hold a row's `k`
largest (`step279`).

## Integers and booleans

- I32 `add`, `sub` and `mul` wrap modulo 2^32; `abs(i32::MIN)` is `i32::MIN`. Shifts mask their count to 5 bits; a
  right shift is arithmetic. Comparisons never pass through F32 (`step71`, `step126`).
- `int_div` and `int_remainder` check the divisor on the card: a zero is a device `DOMAIN` error, reported at the next
  wait (`step82`).
- `Bool` is stored as 0 or 1; every incoming store is normalised. Conversions give exactly 0 and 1 in F32 or I32.
- `bool_argwhere` (and `nonzero`) takes a mask of at most 1,024 elements, the sort's limit (`step153`).

## Moving data

All of these move words: NaN payloads, `-0.0` and subnormals survive.

| Operations | How it runs, limits |
|---|---|
| `slice` | A view for positive steps, else a copy (`step182`). |
| `slice_assign` | One job: whole rows as a tile copy with the rows written over it, any other region element by element. The destination is never written in place (`step84`, `step181`). |
| `cat`, `repeat_dim` | One job: whole rows as a row gather, otherwise element by element. Joining along the last dimension, or BF16 and F16 pieces, takes the slow form (`step180`). |
| `expand`, `flip`, `permute`, `unfold` | Views and native copies (`step125`). |
| `select` along the rows of a table | One op that reads only the rows it returns; indices resident. Rank 2, or rank N with leading dimensions of 1; F32, I32, Bool, BF16 (`step171`). `embedding` is this. |
| `select` elsewhere, `gather` | Column picks and row lookups where they fit (`step237`, `step303`). Otherwise staged: **the host names `outputs x axis` addresses**, slow for a large table. |
| `scatter_add`, `select_add` | Duplicates add in index order (`step86`). An embedding's gradient (rank-2 F32 table, rows) is three ops an index (`step236`). |
| `gather_nd`, `scatter_nd` | Every coordinate is checked against its own axis. `Assign` is one row scatter, last duplicate wins (`step189`, `step273`), which keeps more than 32 rows of a tile column on one unit. Where no row is named twice, as in a KV cache's write, use `burn_tt::write_rows`: the same op, dealt over the units. `Add`, `Mul`, `Min`, `Max` fold duplicates in index order, `Mul`, `Min` and `Max` with one pass an index (`step127`, `step156`). |
| zero-extent tensors | Built on the host: a device buffer cannot have a zero dimension (`step152`). |

BF16 and F16 `slice_assign` and `cat` copy a datum at a time, except a joined tile that is one whole tile of a piece. For a BF16 cache write use
`burn_tt::write_rows`.

An index outside its axis is found by the mover on the card and reported as `DOMAIN` at the next wait.

## Modules

| Operations | Contract and limits |
|---|---|
| `conv1d`, `conv2d`, `conv3d`, transposed forms, `unfold4d`, all backwards | Any stride, padding, dilation, groups and output padding. The product is the Matrix Unit's (above). Ungrouped `conv2d` in `Fast` mode runs without chunks over NHWC views; the rest go 32 positions at a time (`step85`, `step154`, `step157`, `step179`). |
| `max_pool*` | Exact. Without indices and with a channel count divisible by 32 it is one select and a fold (`step179`); otherwise 32 windows at a time. |
| `avg_pool*`, `adaptive_avg_pool*` | BF16 averages use `GAPOOL`. A window holding only padding is refused (`step78`). |
| `layer_norm` | Burn's composition (`step70`). `burn_tt::rms_norm` is a native RMS norm. |
| `attention` | Scale, softcap, boolean and causal masks, bias; a fully masked row gives zeros (`step83`, `step183`). Faster forms for long caches are functions of their own: [attention.md](attention.md). |
| `interpolate` | Nearest and bilinear exact, forward and backward; bicubic and Lanczos3 bounded. Lanczos3 backward, which Flex lacks, is the adjoint of forward. At most 2^24 of `taps x N x C x outputs` (`step155`). |
| `deform_conv2d` | Bilinear samples and all five gradients. A NaN offset is an invalid sample (0). At most 2^24 of `4 x samples x channels x (rows + 1)`: fine for small planes, not for a detector head (`step160`). |
| `grid_sample_2d` | Burn's composition in F32, rounded once (`step164`). |
| `ctc_loss` and its backward | Burn's recursion in F32, rounded once. It loops over time steps, so a long sequence is thousands of launches (`step162`). |
| `rfft`, `irfft` | Refused. |

## Random numbers

`float_random` and `int_random` draw on the card (uniform, Bernoulli, normal, integer ranges), seeded by
`Backend::seed`; an unseeded stream starts at seed 0. A draw repeats for the same seed on the same target; silicon,
the simulator and Flex each have their own sequence. Drawing inside a trace is refused, because a replay would repeat
it (`step142`).
