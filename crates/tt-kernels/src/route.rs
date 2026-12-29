//! The route table of a grouped mixture-of-experts product
//! (`docs/guide/mixture-of-experts.md`): a prompt chunk's picks,
//! counting-sorted by expert into **pages** of up to 32 picks, every page one expert's, on the
//! card and with no host read. [`Session::matmul_grouped`] then multiplies page `p` (a tile row of
//! the rows [`RoutePages::page_rows`] gathers) by the expert block [`RoutePages::page_ids`] names.
//!
//! Integer work, exact and deterministic: no numeric contract applies. Composed of existing ops
//! (no kernel of its own): a one-hot of the picks against the card's experts, a cumulative sum
//! down the tokens (each pick's rank within its expert), each expert's page count and first page,
//! a pick of each token's slots, and a scatter of the picks into the slots.
//!
//! **Capacity.** `P = ceil(t k / 32) + E` pages, fixed by the shapes and never by the data, so a
//! captured trace replays it with whatever ids it finds. The pages used are at most
//! `ceil(t k / 32) + E - ceil(E / 32)` (each nonempty expert wastes at most 31 slots), so the last
//! page is always unused: the slot of a pick not on the card. Used pages come first, in ascending
//! expert; every page past them names [`Unused`]'s block.

use crate::index::Repeats;
use crate::session::Session;
use crate::sfpu::ops::kind_sfpu;
use crate::sfpu::reduce::{Axis, ReduceOp};
use crate::sfpu::scan::ScanOp;
use crate::tensor::{BlockOperand, DramTensor, Elem, Eltwise, TensorError};
use tt_device::Transport;

type Result<T> = std::result::Result<T, TensorError>;

/// The integer `v` as an immediate: its raw bits (`kind_sfpu`'s `INT_*` scalars).
fn int(v: i64) -> f32 {
    f32::from_bits(v as i32 as u32)
}

fn op(kind: u32, scalar: f32) -> Eltwise {
    Eltwise {
        kind,
        scalar,
        scalar2: 0.0,
    }
}

/// What an unused page names.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Unused {
    /// `E`: the card's zero block, which a halves layout keeps past its experts (two cards; a
    /// grouped product's weight then has `E + 1` blocks).
    ZeroBlock,
    /// `E`, past a weight of exactly `E` blocks (one card, no zero block): a block no page may
    /// read, so only for a grouped product that skips the pages naming it (its skip at `E`, the
    /// weight's blocks), which reads nothing of them, the table's last page included: on one card
    /// no pick is off the card, so nothing reads that page's rows either.
    Skipped,
}

/// The shapes of a route table, `P` its pages.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct RouteShape {
    /// Tokens of the chunk.
    pub tokens: usize,
    /// Picks a token (top-k).
    pub k: usize,
    /// Experts on the card, `E`: local ids `0..E`, and `E` for a pick on another card.
    pub experts: usize,
    pub unused: Unused,
}

impl RouteShape {
    /// Pages: `ceil(t k / 32) + E`.
    pub fn pages(&self) -> usize {
        (self.tokens * self.k).div_ceil(32) + self.experts
    }

    /// The one-hot's columns: the experts and the sentinel `E`, whole tiles.
    pub fn width(&self) -> usize {
        (self.experts + 1).div_ceil(32) * 32
    }

    /// The slot of a pick not on the card: the last slot of the last page, always unused.
    pub fn sentinel(&self) -> usize {
        self.pages() * 32 - 1
    }

    fn check(&self) -> Result<()> {
        let picks = self.tokens.checked_mul(self.k);
        if self.tokens == 0
            || !(1..=crate::index::PICK_MANY_MAX).contains(&self.k)
            || self.experts == 0
            || picks.is_none_or(|n| n >= 1 << 24)
            || !crate::index::picks_fit(self.tokens, self.width(), self.k)
        {
            return Err(TensorError::Shape(format!(
                "a route table of {} tokens, {} picks a token and {} experts: tokens and experts \
                 at least 1, 1 to {} picks a token, a token's picks fitting one batch",
                self.tokens,
                self.k,
                self.experts,
                crate::index::PICK_MANY_MAX
            )));
        }
        Ok(())
    }
}

/// The data-independent tensors a route table reads, for one [`RouteShape`]
/// ([`Session::route_plan`]): built once and read by every layer's table of a chunk of that shape.
/// They live as long as the traces that read them; free them with [`Session::free_route_plan`].
#[derive(Debug)]
pub struct RoutePlan {
    pub shape: RouteShape,
    /// F32 `[t, k w]`: in every row, block `j`'s column `e` holds `e` for an expert, `-1` for the
    /// sentinel's and the padding experts' columns (`w` [`RouteShape::width`]), so the one-hot
    /// counts a token's picks of each expert on the card and nothing else.
    iota: DramTensor,
    /// Bool `[1, w]`: the columns at or past `E`, whose slot is the sentinel.
    sentinel: DramTensor,
    /// Bool `[1, w]`: the columns whose first page does **not** end an expert an unused page
    /// counts past (all but `1..=E`).
    uncounted: DramTensor,
    /// I32 `[P, w]`: `p` in every column of row `p`.
    page_iota: DramTensor,
    /// I32 `[t k, 2]`: row `r` is `(r / k, r)`, a pick's token and its flat index.
    picks: DramTensor,
    /// I32 `[P 32, 2]`: row `s` is `(s mod t, t k)`, what an unused slot `s` holds. The tokens in
    /// turn, not one: most slots are unused, and naming one token reads that row's few places
    /// from one or two channels.
    empty: DramTensor,
    /// I32 `[1, 2]`: `(0, t k)`.
    empty_row: DramTensor,
}

impl RoutePlan {
    /// Its shape and tensors in a snapshot (`Session::take_snapshot`).
    #[doc(hidden)]
    pub fn write_to(&self, w: &mut crate::codec::Writer) {
        let s = self.shape;
        [s.tokens, s.k, s.experts].iter().for_each(|&n| w.len(n));
        w.flag(s.unused == Unused::Skipped);
        for t in self.tensors() {
            t.write_to(w);
        }
    }

    /// What [`RoutePlan::write_to`] wrote, on a chip of the channels `of`.
    #[doc(hidden)]
    pub fn read_from(
        r: &mut crate::codec::Reader,
        of: &crate::lease::Restored,
    ) -> Option<RoutePlan> {
        let shape = RouteShape {
            tokens: r.size()?,
            k: r.size()?,
            experts: r.size()?,
            unused: match r.flag()? {
                true => Unused::Skipped,
                false => Unused::ZeroBlock,
            },
        };
        let mut next = || DramTensor::read_from(r, of);
        Some(RoutePlan {
            shape,
            iota: next()?,
            sentinel: next()?,
            uncounted: next()?,
            page_iota: next()?,
            picks: next()?,
            empty: next()?,
            empty_row: next()?,
        })
    }

    /// Its tensors, in a snapshot's order.
    #[doc(hidden)]
    pub fn tensors(&self) -> [&DramTensor; 7] {
        [
            &self.iota,
            &self.sentinel,
            &self.uncounted,
            &self.page_iota,
            &self.picks,
            &self.empty,
            &self.empty_row,
        ]
    }
}

/// A chunk's route table on one card, all I32 ([`Session::route_pages`]).
#[derive(Debug)]
pub struct RoutePages {
    /// `[P, 1]`: page `p`'s expert, a grouped product's `pid`. Pages are in ascending expert, an
    /// expert with `c` picks taking `ceil(c / 32)` consecutive pages; an unused page names
    /// [`Unused`]'s block.
    pub page_ids: DramTensor,
    /// `[1, P 32]`: slot `32 p + i`'s token, whose row of `x` it takes (a `[1, n]` index row, as
    /// `Session::select_rows` reads one); any token in an unused slot, and
    /// token 0 in the last ([`RouteShape::sentinel`]). Within a page, picks ascend in
    /// flat order `r = token k + j`.
    pub page_rows: DramTensor,
    /// `[1, P 32]`: slot `32 p + i`'s flat pick `r`, to gather its routing weight; `t k` in an
    /// unused slot (the caller's one zero weight past the picks).
    pub page_picks: DramTensor,
    /// `[t, k]`: each pick's slot `32 p + i`; a pick not on the card (id `E`) gets
    /// [`RouteShape::sentinel`], `32 P - 1`, a slot no pick takes.
    pub slot_of: DramTensor,
}

/// Columns `col..col + cols` of `x`'s `t` rows.
fn block(x: &DramTensor, col: usize, cols: usize) -> BlockOperand<'_> {
    BlockOperand {
        tensor: x,
        at: [0, col],
        dims: [x.rows, cols],
    }
}

impl<T: Transport> Session<T> {
    /// The constants a route table of `shape` reads ([`RoutePlan`]): index metadata uploaded once,
    /// independent of the ids. An upload is allowed in a capture (it is the host's, not the
    /// replay's), so a plan may be made where its first table is.
    pub fn route_plan(&mut self, shape: RouteShape) -> Result<RoutePlan> {
        shape.check()?;
        let (t, k, e, w, p) = (
            shape.tokens,
            shape.k,
            shape.experts,
            shape.width(),
            shape.pages(),
        );
        let n = t * k;
        let iota_row: Vec<f32> = (0..k * w)
            .map(|c| match c % w {
                x if x < e => x as f32,
                _ => -1.0,
            })
            .collect();
        let iota: Vec<f32> = (0..t).flat_map(|_| iota_row.iter().copied()).collect();
        // Every unused page names `E` (either `Unused`), so it counts every expert's end.
        let counted = |c: usize| (1..=e).contains(&c);
        let sentinel: Vec<u32> = (0..w).map(|c| u32::from(c >= e)).collect();
        let uncounted: Vec<u32> = (0..w).map(|c| u32::from(!counted(c))).collect();
        let page_iota: Vec<u32> = (0..p).flat_map(|r| (0..w).map(move |_| r as u32)).collect();
        let picks: Vec<u32> = (0..n).flat_map(|r| [(r / k) as u32, r as u32]).collect();
        let empty: Vec<u32> = (0..32 * p)
            .flat_map(|s| [(s % t) as u32, n as u32])
            .collect();
        let made = [
            self.upload(&iota, t, k * w)?,
            self.upload_bits(&sentinel, 1, w, Elem::Bool)?,
            self.upload_bits(&uncounted, 1, w, Elem::Bool)?,
            self.upload_bits(&page_iota, p, w, Elem::I32)?,
            self.upload_bits(&picks, n, 2, Elem::I32)?,
            self.upload_bits(&empty, 32 * p, 2, Elem::I32)?,
            self.upload_bits(&[0, n as u32], 1, 2, Elem::I32)?,
        ];
        let mut it = made.into_iter();
        let mut next = || it.next().expect("seven constants");
        Ok(RoutePlan {
            shape,
            iota: next(),
            sentinel: next(),
            uncounted: next(),
            page_iota: next(),
            picks: next(),
            empty: next(),
            empty_row: next(),
        })
    }

    /// Free a [`RoutePlan`]'s tensors.
    pub fn free_route_plan(&mut self, plan: RoutePlan) -> Result<()> {
        drop(plan);
        self.reclaim()
    }

    /// Free a [`RoutePages`]' tensors.
    pub fn free_route_pages(&mut self, pages: RoutePages) -> Result<()> {
        drop(pages);
        self.reclaim()
    }

    /// The route table of a chunk's picks `ids` (I32 `[t, k]` on the card, local ids: `0..E` this
    /// card's experts, `E` a pick on another card), as [`RoutePages`] describes it, by `plan`'s
    /// shape. Exact integer work on the card, about 27 ops whose job lists depend on the shapes
    /// alone: a trace replays it with the ids it finds.
    ///
    /// A token's ids on the card must be distinct (a top-k's are): a token's two picks of one
    /// expert would share a slot. An id in `E..w` (`w` [`RouteShape::width`]) is taken as `E`; one
    /// past it stops the mover's pick with `DOMAIN`.
    pub fn route_pages(&mut self, ids: &DramTensor, plan: &RoutePlan) -> Result<RoutePages> {
        let shape = plan.shape;
        ids.expect("a route table's ids", Elem::I32)?;
        if [ids.rows, ids.cols] != [shape.tokens, shape.k] {
            return Err(TensorError::Shape(format!(
                "route table ids [{}, {}] for a plan of [{}, {}]",
                ids.rows, ids.cols, shape.tokens, shape.k
            )));
        }
        let (t, k, w, p) = (shape.tokens, shape.k, shape.width(), shape.pages());
        let n = t * k;
        // The one-hot of each token's picks, a block a pick: `[t, k w]`, column `j w + e` true
        // where pick `j` is expert `e` (`e < E`; the plan's -1 never matches).
        let ids_f = self.eltwise(op(kind_sfpu::I32_TO_F32, 0.0), ids, None)?;
        let spread = self.spread_cols(&ids_f)?;
        let one_hot = self.eltwise3_spread(
            op(kind_sfpu::EQ, 0.0),
            &plan.iota,
            Some(&spread),
            None,
            [w / 32, 0],
        )?;
        // Its blocks summed, halves at a time: `counts[t, e]`, the token's picks of expert `e`
        // (0 or 1 for distinct ids). An odd count's last block is added at the end.
        let mut cur = one_hot.retyped(Elem::I32)?;
        let mut blocks = k;
        let mut left: Vec<(DramTensor, usize)> = Vec::new();
        while blocks > 1 {
            let h = blocks / 2;
            let sum = self.eltwise_blocks(
                op(kind_sfpu::INT_ADD, 0.0),
                block(&cur, 0, h * w),
                Some(block(&cur, h * w, h * w)),
                None,
            )?;
            if blocks % 2 == 1 {
                left.push((cur.clone(), 2 * h * w));
            }
            cur = sum;
            blocks = h;
        }
        for (x, col) in left {
            let sum = self.eltwise_blocks(
                op(kind_sfpu::INT_ADD, 0.0),
                block(&cur, 0, w),
                Some(block(&x, col, w)),
                None,
            )?;
            cur = sum;
        }
        let counts = cur;
        // Each pick's rank within its expert, plus one: the inclusive sum down the tokens.
        let ranks = self.scan(&counts, ScanOp::ISum)?;
        // Each expert's picks, then pages: `ceil(c / 32)`.
        let total = self.reduce(&counts, ReduceOp::SumI32, Axis::Rows)?;
        let plus = self.eltwise(op(kind_sfpu::INT_ADD_S, int(31)), &total, None)?;
        let pages = self.eltwise(op(kind_sfpu::INT_SHR_S, int(5)), &plus, None)?;
        // Each expert's first page: the exclusive sum of the pages, along the row. The row as a
        // column shifted down by one (its first datum the last column's, an empty one: `w > E`),
        // summed down, and laid back as a row.
        let shifted: Vec<[usize; 2]> = (0..w).map(|c| [0, (c + w - 1) % w]).collect();
        let column = self.repack(&pages, &shifted, [w, 1])?;
        let starts_col = self.scan(&column, ScanOp::ISum)?;
        let back: Vec<[usize; 2]> = (0..w).map(|c| [c, 0]).collect();
        let starts = self.repack(&starts_col, &back, [1, w])?;
        // A pick's slot: `32 start[e] + rank - 1`, or the sentinel off the card.
        let first = self.eltwise(op(kind_sfpu::INT_SHL_S, int(5)), &starts, None)?;
        let less = self.eltwise(op(kind_sfpu::INT_SUB_S, int(1)), &first, None)?;
        let offset = self.eltwise(
            op(kind_sfpu::INT_MASK_FILL, int(shape.sentinel() as i64)),
            &less,
            Some(&plan.sentinel),
        )?;
        let slots = self.eltwise(op(kind_sfpu::INT_ADD, 0.0), &ranks, Some(&offset))?;
        let slot_of = self.pick_columns(&slots, ids)?;
        // A page's expert: how many experts' pages end at or before it (expert `e`'s end is
        // expert `e + 1`'s first page), up to `E`; an unused page counts them all.
        let ends = self.eltwise(
            op(kind_sfpu::INT_MASK_FILL, int(i32::MAX as i64)),
            &starts,
            Some(&plan.uncounted),
        )?;
        let past = self.eltwise(op(kind_sfpu::INT_GE, 0.0), &plan.page_iota, Some(&ends))?;
        let page_ids = self.reduce(&past.retyped(Elem::I32)?, ReduceOp::SumI32, Axis::Cols)?;
        // The picks scattered into their slots, `(token, r)` a slot; the sentinel's slot (the
        // last, always unused) restored after. Every other slot is one pick's, so the units may
        // share the picks: only the sentinel repeats, and the restore waits for them all.
        let flat: Vec<[usize; 2]> = (0..n).map(|r| [r / k, r % k]).collect();
        let flat = self.repack(&slot_of, &flat, [1, n])?;
        let table = self.copy(&plan.empty)?;
        let picks = BlockOperand::whole(&plan.picks);
        self.scatter_rows_with(&table, &flat, picks, false, Repeats::Unordered)?;
        self.write_rows(&table, &plan.empty_row, &[(32 * p - 1, 0)])?;
        // Each column as a `[1, P 32]` index row.
        let mut column = |c: usize| {
            let sources: Vec<[usize; 2]> = (0..32 * p).map(|s| [s, c]).collect();
            self.repack(&table, &sources, [1, 32 * p])
        };
        Ok(RoutePages {
            slot_of,
            page_ids,
            page_rows: column(0)?,
            page_picks: column(1)?,
        })
    }
}
