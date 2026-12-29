//! Which cached positions each query sees: as marks, and as the biases of `burn_tt::attention_bounded`.

use burn::tensor::backend::Backend;
use burn::tensor::{Bool, DType, Int, Tensor};
use burn_tt::{BoundedBias, BOUNDED_MASKED};

use super::cache::{Index, Seen, ShardedCache};
use super::norm::TILE_ROWS;
use super::product::cast;

impl<B: Backend> ShardedCache<B> {
    /// The keys queries at `own` do not see, of a global layer's first `len` and of a ring's:
    /// each query's own mask row, `[n, 1, r, l]` for `r` rows of each sequence.
    pub(super) fn marks(
        &self,
        ix: &Index<B>,
        own: Tensor<B, 1, Int>,
        len: usize,
    ) -> [Tensor<B, 4, Bool>; 2] {
        let [m] = own.dims();
        let (n, ring) = (self.batch, self.ring);
        let r = m / n;
        let shape = |l: usize| [n, 1, r, l];
        let against = |l: usize| own.clone().reshape([m, 1]).expand([m, l]);
        let global = ix
            .positions
            .clone()
            .narrow(0, 0, len)
            .reshape([1, len])
            .expand([m, len])
            .greater(against(len))
            .reshape(shape(len));
        // The position each ring row holds once this pass has written, from each sequence's last row:
        // `[1, R]` for a chunk's rows alike, else a row a query.
        let (lasts, last) = match (n, r) {
            (1, _) => (1, own.clone().narrow(0, m - 1, 1)),
            (_, 1) => (n, own.clone()),
            _ => {
                let last = own.clone().reshape([n, r]).narrow(1, r - 1, 1);
                (m, last.expand([n, r]).reshape([m]))
            }
        };
        let last = last.reshape([lasts, 1]).expand([lasts, ring]);
        let rows = ix
            .positions
            .clone()
            .narrow(0, 0, ring)
            .reshape([1, ring])
            .expand([lasts, ring]);
        let held = self.held(last, rows).expand([m, ring]);
        let own = against(ring);
        let passed = held
            .clone()
            .lower_equal(own.clone().sub_scalar(self.window as i64));
        [
            global,
            held.greater(own).bool_or(passed).reshape(shape(ring)),
        ]
    }

    /// The position each of a ring's `rows` holds once a pass ending at `last` has written; past
    /// every query where the sequence had not begun.
    fn held(&self, last: Tensor<B, 2, Int>, rows: Tensor<B, 2, Int>) -> Tensor<B, 2, Int> {
        let held = last.clone() - (last - rows).remainder_scalar(self.ring as i64);
        let unwritten = held.clone().lower_elem(0);
        held.mask_fill(unwritten, i32::MAX as i64)
    }

    /// `(last - row) mod ring` for the ring's rows `rows` (`[ring, m]`) and positions `last`
    /// (`[1, m]`): how long before each the row was written. A remainder of the positions alone, then
    /// a turn of the ring where the row comes after: a remainder of every element is a slow op.
    pub(super) fn ages(
        &self,
        last: Tensor<B, 2, Int>,
        rows: Tensor<B, 2, Int>,
    ) -> Tensor<B, 2, Int> {
        let ring = self.ring as i64;
        let apart = last.remainder_scalar(ring).expand(rows.dims()) - rows;
        let after = apart.clone().lower_elem(0);
        apart.clone().mask_where(after, apart.add_scalar(ring))
    }

    /// [`BOUNDED_MASKED`] where `hidden`, zero elsewhere.
    pub(super) fn bias(&self, hidden: Tensor<B, 2, Bool>) -> Tensor<B, 2> {
        let dims = hidden.dims();
        let zeros = Tensor::<B, 2>::zeros(dims, (&hidden.device(), DType::F32));
        cast(zeros.mask_fill(hidden, BOUNDED_MASKED), self.kv)
    }

    /// The bias of a global layer's first `len` keys for queries at `own` (`[1, m]`), a column a
    /// query: [`BOUNDED_MASKED`] for a key after it, else zero. One pass over a table that has it
    /// all but the queries: positions are whole numbers, so 0 and 1 are the clamp's two answers.
    /// A key seen adds `-0`, which changes no score.
    fn later(&self, ix: &Index<B>, own: Tensor<B, 2, Int>, len: usize) -> Tensor<B, 2> {
        let m = own.dims()[1];
        let rows = match ix.counted.iter().find(|t| t.dims()[1] == m) {
            Some(rows) => rows.clone().narrow(0, 0, len),
            None => {
                let rows = ix.column.clone().narrow(0, 0, len).expand([len, m]);
                rows.float().cast(DType::F32)
            }
        };
        // The table on the left: a row broadcast is read where it lies only on the right.
        let after = rows - own.float().cast(DType::F32);
        cast(after.clamp(0.0, 1.0) * BOUNDED_MASKED, self.kv)
    }

    /// [`Self::marks`] of a step's rows as biases, a row a key: a column a sequence where each has one
    /// row, else a column a row of a tile of its queries, which [`ShardLayer::attention_part`] lays
    /// `r` to a head.
    pub(super) fn step_biases(
        &self,
        ix: &Index<B>,
        own: Tensor<B, 1, Int>,
        len: usize,
    ) -> (Seen<B>, Seen<B>) {
        let n = self.batch;
        let r = own.dims()[0] / n;
        let (m, own) = match r {
            1 => (n, own.reshape([1, n])),
            _ => {
                let tiles = own.reshape([n, r]).repeat_dim(1, TILE_ROWS / r);
                (n * TILE_ROWS, tiles.reshape([1, n * TILE_ROWS]))
            }
        };
        let later = self.later(ix, own.clone(), len);
        let rows = |l: usize| ix.column.clone().narrow(0, 0, l).expand([l, m]);
        // How long before a query a ring row was written: seen within the window, and not before the
        // sequence began. What the step's later rows wrote is a ring less a few rows old, which no
        // window reaches ([`ShardedGlimmer::step`]'s check).
        let ring = self.ring;
        let age = self.ages(own.clone(), rows(ring));
        let oldest = own.clamp_max(self.window as i64 - 1).expand([ring, m]);
        let fill = ix.fills.iter().find(|f| f.0 == r).map(|f| f.1.clone());
        let seen = |bias| Seen::Stepped {
            bias: match r {
                1 => BoundedBias::Sequence(bias),
                _ => BoundedBias::Tile(bias),
            },
            fill: fill.clone(),
        };
        (seen(later), seen(self.bias(age.greater(oldest))))
    }

    /// [`Self::marks`] of a chunk as biases, a row a key. A global layer's cache admits what came
    /// before the chunk, one column for every query, and the chunk's own keys a column a query.
    pub(super) fn biases(
        &self,
        ix: &Index<B>,
        own: Tensor<B, 1, Int>,
        len: usize,
    ) -> (Seen<B>, Seen<B>) {
        let [t] = own.dims();
        let ring = self.ring;
        let bias = |hidden| self.bias(hidden);
        let column = |l: usize| ix.column.clone().narrow(0, 0, l);
        let start = own.clone().narrow(0, 0, 1).reshape([1, 1]).expand([len, 1]);
        let cache = bias(column(len).greater_equal(start));
        let row = |l: usize, x: Tensor<B, 1, Int>| x.reshape([1, t]).expand([l, t]);
        let ordinal = ix.positions.clone().narrow(0, 0, t);
        let later = column(t).expand([t, t]).greater(row(t, ordinal));
        let last = own.clone().narrow(0, t - 1, 1);
        let last = last.reshape([1, 1]).expand([ring, 1]);
        let held = self.held(last, column(ring)).expand([ring, t]);
        let own_row = row(ring, own);
        let passed = held
            .clone()
            .lower_equal(own_row.clone().sub_scalar(self.window as i64));
        let global = Seen::Biased {
            cache,
            own: Some(bias(later)),
        };
        let sliding = Seen::Biased {
            cache: bias(held.greater(own_row).bool_or(passed)),
            own: None,
        };
        (global, sliding)
    }
}
