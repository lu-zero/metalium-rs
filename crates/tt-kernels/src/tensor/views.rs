//! Views of a tensor's slots: other types, rows, columns and shapes, nothing copied.

use super::error::{Result, TensorError};
use super::padding::Pad;
use super::{DramTensor, Elem};

impl DramTensor {
    /// This tensor's slots read as `elem`, a view (nothing copied, nothing freed with it), between
    /// the 32-bit integer types whose words are the same integers: a `Bool`'s canonical `0`/`1`
    /// words are the `I32` `0` and `1`, so a comparison's result is counted by the integer ops
    /// (`Session::route_pages`). Any other pair is refused.
    pub fn retyped(&self, elem: Elem) -> Result<Self> {
        if !matches!(
            (self.elem, elem),
            (Elem::Bool, Elem::I32) | (Elem::I32, Elem::I32) | (Elem::Bool, Elem::Bool)
        ) {
            return Err(TensorError::Elem {
                op: format!("a {:?} tensor read as {elem:?}", self.elem),
                got: self.elem,
                wants: Elem::Bool,
            });
        }
        let v = DramTensor {
            rows: self.rows,
            cols: self.cols,
            elem,
            placement: self.placement.view(),
            pad: self.pad.clone(),
        };
        v.set_pad(self.pad());
        Ok(v)
    }

    /// Rows `[first_row, first_row + rows)` of this tensor, all columns, as a
    /// view of the same slots: nothing is copied. `first_row` must start a tile
    /// row, and the view must end at one or at this tensor's last row. Freeing
    /// the view frees nothing; the caller keeps this tensor alive meanwhile.
    pub fn rows_view(&self, first_row: usize, rows: usize) -> Result<Self> {
        let [_, ct] = self.grid();
        let end = first_row + rows;
        if first_row % 32 != 0
            || (end % 32 != 0 && end != self.rows)
            || end > self.rows
            || rows == 0
        {
            return Err(TensorError::Shape(format!(
                "rows {first_row}..{end} of {} are not whole tile rows",
                self.rows
            )));
        }
        let v = DramTensor {
            rows,
            cols: self.cols,
            elem: self.elem,
            placement: self
                .placement
                .borrowed_tiles(first_row / 32 * ct, rows.div_ceil(32) * ct),
            pad: self.pad.clone(),
        };
        // A view that stops at a tile row has none of the parent's padding
        // rows, only its padding columns: no better known than the parent's.
        v.set_pad(self.pad());
        Ok(v)
    }

    /// Columns `[first_col, first_col + cols)` of a one-tile-row tensor (at most 32 rows), all
    /// rows, as a view of the same slots: a run of consecutive tiles from a first-tile offset, as
    /// [`DramTensor::rows_view`] is for rows; nothing is copied. A tensor split along `N` over
    /// several cards keeps each card's columns in its view of one whole-width tensor, which a
    /// product writes (`Session::matmul_dram_into`) and an exchange fills
    /// (`crate::mesh::Mesh::exchange_into`): the whole row is then there, with no join op
    /// (`docs/guide/multi-card.md`).
    ///
    /// `first_col` must start a tile column and the view end at one or at this tensor's last
    /// column; the tensor must be interleaved (a tensor laid by column names its tiles by its own
    /// grid). Freeing the view frees nothing; the caller keeps this tensor alive meanwhile.
    ///
    /// **Padding.** The view's tiles are this tensor's, padding rows and all, and a view is made
    /// to be written: this tensor's claim drops to [`Pad::Undefined`] (a later op that needs zero
    /// padding repairs a copy), and the view starts with the claim this tensor had. Never the
    /// reverse: nothing written through a view raises its parent's claim.
    pub fn cols_view(&self, first_col: usize, cols: usize) -> Result<Self> {
        let end = first_col + cols;
        if self.rows > 32 || self.rows == 0 {
            return Err(TensorError::Shape(format!(
                "a column view of [{}, {}]: only a tensor of one tile row has its columns' \
                 tiles consecutive",
                self.rows, self.cols
            )));
        }
        if first_col % 32 != 0
            || (end % 32 != 0 && end != self.cols)
            || end > self.cols
            || cols == 0
        {
            return Err(TensorError::Shape(format!(
                "columns {first_col}..{end} of {} are not whole tile columns",
                self.cols
            )));
        }
        if self.placement.by_column.is_some() {
            return Err(TensorError::Shape(
                "a column view of a tensor laid by column: its tiles are named by its own grid"
                    .into(),
            ));
        }
        let claim = self.pad();
        let v = DramTensor {
            rows: self.rows,
            cols,
            elem: self.elem,
            placement: self
                .placement
                .borrowed_tiles(first_col / 32, cols.div_ceil(32)),
            pad: std::cell::Cell::new(claim),
        };
        v.set_pad(claim);
        self.set_pad(Pad::Undefined);
        Ok(v)
    }

    /// This interleaved tensor's tiles, in their order, as a `[rows, cols]` tensor of as many tiles
    /// (`rows` and `cols` need not be this tensor's, nor whole tiles): a view, nothing copied or
    /// owned. An element-wise op over whole tiles reads it as it would this tensor, so a
    /// tensor-parallel engine sends a chunk's `[m, n]` partial as one run of a one-row destination
    /// (`burn_tt::tp`'s cards' sum). Its claim is [`Pad::Undefined`]: its padding is wherever this
    /// tensor's ragged tiles put it.
    pub fn tiles_view(&self, rows: usize, cols: usize) -> Result<Self> {
        self.tiles_shape(rows, cols)?;
        Ok(DramTensor {
            rows,
            cols,
            elem: self.elem,
            placement: self.placement.borrowed_tiles(0, self.placement.tiles),
            pad: std::cell::Cell::new(Pad::Undefined),
        })
    }

    /// [`DramTensor::tiles_view`], this tensor's slots and all: a `[rows, cols]` tensor that owns
    /// what this one did.
    pub fn into_tiles(self, rows: usize, cols: usize) -> Result<Self> {
        self.tiles_shape(rows, cols)?;
        Ok(DramTensor {
            rows,
            cols,
            elem: self.elem,
            placement: self.placement,
            pad: std::cell::Cell::new(Pad::Undefined),
        })
    }

    fn tiles_shape(&self, rows: usize, cols: usize) -> Result<()> {
        if self.placement.by_column.is_some()
            || rows == 0
            || cols == 0
            || rows.div_ceil(32) * cols.div_ceil(32) != self.placement.tiles
        {
            return Err(TensorError::Shape(format!(
                "the {} tiles of [{}, {}] as [{rows}, {cols}] (an interleaved tensor's tiles, as \
                 many)",
                self.placement.tiles, self.rows, self.cols
            )));
        }
        Ok(())
    }

    /// `[rows, cols]` (`rows` at most 32) over this one-tile-row tensor's consecutive tiles from
    /// tile column `first_col / 32`: a column view ([`DramTensor::cols_view`]) of any width and
    /// height its tiles hold, ragged last column included. A tensor-parallel engine's gather
    /// destinations are such views of one reserved tensor a card (`burn_tt::tp`). Its claim is
    /// [`Pad::Undefined`], and its parent's drops to it, as for `cols_view`.
    pub fn run_view(&self, first_col: usize, rows: usize, cols: usize) -> Result<Self> {
        let [rt, ct] = self.grid();
        if rt != 1
            || !(1..=32).contains(&rows)
            || first_col % 32 != 0
            || cols == 0
            || first_col / 32 + cols.div_ceil(32) > ct
        {
            return Err(TensorError::Shape(format!(
                "a [{rows}, {cols}] run of tiles from column {first_col} of [{}, {}]",
                self.rows, self.cols
            )));
        }
        if self.placement.by_column.is_some() {
            return Err(TensorError::Shape(
                "a run of tiles of a tensor laid by column: its tiles are named by its own grid"
                    .into(),
            ));
        }
        let v = DramTensor {
            rows,
            cols,
            elem: self.elem,
            placement: self
                .placement
                .borrowed_tiles(first_col / 32, cols.div_ceil(32)),
            pad: std::cell::Cell::new(Pad::Undefined),
        };
        v.set_pad(Pad::Undefined);
        self.set_pad(Pad::Undefined);
        Ok(v)
    }

    /// `[rows, cols]` (`rows` at most this tensor's) over this one-tile-row tensor's consecutive
    /// tiles from tile column `first_col / 32`, **to be read**: a prefix of a row (a padded
    /// vocabulary's logits narrowed to the real one, `[1, 201024]` to `[1, 200058]`) with nothing
    /// copied. Where [`DramTensor::run_view`] is made to be written, this one leaves its parent's
    /// claim as it is, and claims [`Pad::Undefined`] itself unless it ends where its parent does
    /// (then its parent's claim): the datums past its last column or row are its parent's real
    /// ones. Since it owns no slots, an op that needs zero padding repairs a copy of it, never its
    /// tiles (`Session::meet`), so no repair writes the parent's columns. Freeing it frees nothing;
    /// the caller keeps this tensor alive meanwhile.
    pub fn read_view(&self, first_col: usize, rows: usize, cols: usize) -> Result<Self> {
        let [rt, ct] = self.grid();
        if rt != 1
            || !(1..=self.rows).contains(&rows)
            || first_col % 32 != 0
            || cols == 0
            || first_col + cols > self.cols
        {
            return Err(TensorError::Shape(format!(
                "a [{rows}, {cols}] read view from column {first_col} of [{}, {}]",
                self.rows, self.cols
            )));
        }
        debug_assert!(first_col / 32 + cols.div_ceil(32) <= ct);
        if self.placement.by_column.is_some() {
            return Err(TensorError::Shape(
                "a read view of a tensor laid by column: its tiles are named by its own grid"
                    .into(),
            ));
        }
        let claim = match rows == self.rows && first_col + cols == self.cols {
            true => self.pad(),
            false => Pad::Undefined,
        };
        let v = DramTensor {
            rows,
            cols,
            elem: self.elem,
            placement: self
                .placement
                .borrowed_tiles(first_col / 32, cols.div_ceil(32)),
            pad: std::cell::Cell::new(claim),
        };
        v.set_pad(claim);
        Ok(v)
    }

    /// This tensor's slots under a second name that owns none of them: freeing it frees nothing
    /// (an op's result written into a tensor the caller holds).
    pub(crate) fn alias(&self) -> Self {
        DramTensor {
            rows: self.rows,
            cols: self.cols,
            elem: self.elem,
            placement: self.placement.borrowed_tiles(0, self.placement.tiles),
            pad: self.pad.clone(),
        }
    }
}
