//! Products of GDDR tensors, whole or in `K` halves, and the one path each takes: its operands' forms, its blocks, and
//! its jobs.

use tt_device::Transport;

use crate::matmul::{Fidelity, SrcRoute};
use crate::session::probes::probing_stale_b;
use crate::session::{HostStage, PrefetchAnchor, Session, PACKED_A_K_TILES, THIN_STREAM_K_TILES};
use crate::tensor::{self, DramTensor, TensorError};

impl<T: Transport> Session<T> {
    /// `op(A) @ op(B)` with every operand and the result in GDDR
    /// ([`tensor::matmul_dram`]), on the resident roles.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_dram(
        &mut self,
        a: &DramTensor,
        a_transposed: bool,
        b: &DramTensor,
        b_transposed: bool,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<DramTensor, TensorError> {
        self.matmul_dram_as(
            a,
            a_transposed,
            b,
            b_transposed,
            route,
            fidelity,
            budget,
            tensor::Elem::F32,
        )
    }

    /// [`Session::matmul_dram`] with a result of `out`: F32, or BF16 (roadmap W1, native BF16
    /// arithmetic) -- each output tile rounded once its `K` chain is done, by the compress's
    /// quantize, and packed as BF16, bit for bit `bf16_from_f32` of the F32 product
    /// (`tile_op::matmul()`). A BF16 result has no K-blocked schedule and no packed twin.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_dram_as(
        &mut self,
        a: &DramTensor,
        a_transposed: bool,
        b: &DramTensor,
        b_transposed: bool,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        out_elem: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        self.matmul_dram_inner(
            a,
            a_transposed,
            b,
            b_transposed,
            route,
            fidelity,
            budget,
            out_elem,
            None,
            None,
            None,
        )
    }

    /// A product whose partials stay in `Dst`, its weight streamed past resident strips of `A`
    /// ([`crate::matmul::weight_stream`]), cut as `shape`: the bits of
    /// [`Session::matmul_dram_as`].
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_weight_stream(
        &mut self,
        a: &DramTensor,
        b: &DramTensor,
        shape: crate::matmul::weight_stream::Shape,
        fidelity: Fidelity,
        out_elem: tensor::Elem,
        feed: crate::matmul::weight_stream::Feed,
        budget: u64,
    ) -> Result<DramTensor, TensorError> {
        let out = match out_elem {
            tensor::Elem::F32 => crate::matmul::Out::Fp32,
            tensor::Elem::BF16 => tensor::bf16_result(),
            tensor::Elem::BFP8 => crate::matmul::Out::Bfp8,
            got => {
                return Err(TensorError::Elem {
                    op: "a weight-stream product".into(),
                    got,
                    wants: tensor::Elem::F32,
                })
            }
        };
        let tiles: Vec<(u8, u8)> = self
            .units
            .iter()
            .map(|u| (u.tile.x(), u.tile.y()))
            .collect();
        let work = self.dram_state().and_then(|d| {
            crate::matmul::weight_stream::jobs(
                &mut d.alloc,
                a,
                b,
                shape,
                fidelity,
                out,
                feed,
                &tiles,
                None,
            )
        })?;
        let units = work.jobs.len();
        self.note_flops(
            2 * a.rows as u64 * a.cols as u64 * b.cols as u64,
            Some(fidelity),
        );
        let c = self.writing_arena(|s| s.execute_on(work, units, budget))?;
        c.set_pad(tensor::Pad::Zero);
        Ok(c)
    }

    /// [`Session::matmul_dram_as`] with the result written into `into`, a tensor the caller
    /// holds or a column view of one ([`DramTensor::cols_view`]), of the result's shape, its
    /// element the result's (F32 or BF16): a product split along `N` over cards writes its
    /// columns into its view of the whole-width tensor, which an exchange then completes
    /// (`docs/guide/multi-card.md`). The same jobs as a product into a new tensor,
    /// so the same bits; no packed twin of the result is made (a twin names a whole tensor), and
    /// any twin of `into`'s allocation is dropped. `into`'s padding claim is the product's.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_dram_into(
        &mut self,
        a: &DramTensor,
        a_transposed: bool,
        b: &DramTensor,
        b_transposed: bool,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        into: &DramTensor,
    ) -> Result<(), TensorError> {
        self.matmul_dram_into_with(
            a,
            a_transposed,
            b,
            b_transposed,
            route,
            fidelity,
            budget,
            into,
            None,
        )
    }

    /// [`Session::matmul_dram_into`], the result's rows packed into `dense` (if given) by the jobs
    /// that wrote them.
    #[allow(clippy::too_many_arguments)]
    fn matmul_dram_into_with(
        &mut self,
        a: &DramTensor,
        a_transposed: bool,
        b: &DramTensor,
        b_transposed: bool,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        into: &DramTensor,
        dense: Option<&DramTensor>,
    ) -> Result<(), TensorError> {
        self.drop_twin(into)?;
        let out = self.matmul_dram_inner(
            a,
            a_transposed,
            b,
            b_transposed,
            route,
            fidelity,
            budget,
            into.elem,
            Some(into),
            None,
            dense,
        )?;
        into.set_pad(out.pad());
        Ok(())
    }

    /// [`Session::matmul_dram_into`] of a product of at most 32 rows whose columns go to several
    /// runs of `into`'s columns: `runs` are `(first column, columns)` of `into`, in the product's
    /// column order, their widths summing to its `N`. **One product, however many runs**: the
    /// jobs of the product into a tensor of its own shape, each output tile written to its run's
    /// place ([`tensor::scatter_one_row_into_runs`]), so the same jobs, units and bits as that
    /// product (each output column's `K` sum is its own whichever columns share a product). A
    /// card of a tensor-parallel split holds a fused weight's shares (`[q_c | k_c | v_c]`) as one
    /// weight and writes them where they lie in the whole-width result
    /// (`docs/guide/multi-card.md`).
    ///
    /// `into` is one tile row and interleaved; each run starts a tile column and is whole tile
    /// columns, but one ending at `into`'s last column; the runs are disjoint. Anything else is
    /// refused by name. `into`'s padding claim drops to [`tensor::Pad::Undefined`].
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_dram_into_runs(
        &mut self,
        a: &DramTensor,
        a_transposed: bool,
        b: &DramTensor,
        b_transposed: bool,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        into: &DramTensor,
        runs: &[(usize, usize)],
    ) -> Result<(), TensorError> {
        let n = if b_transposed { b.rows } else { b.cols };
        let refuse = |why: String| {
            Err(TensorError::Shape(format!(
                "a product into runs {runs:?} of a [{}, {}] tensor: {why}",
                into.rows, into.cols
            )))
        };
        if runs.iter().map(|r| r.1).sum::<usize>() != n {
            return refuse(format!("the runs are not the product's {n} columns"));
        }
        let mut tiles = vec![false; into.grid()[1]];
        for &(first, cols) in runs {
            let end = first + cols;
            if first % 32 != 0
                || cols == 0
                || end > into.cols
                || (end % 32 != 0 && end != into.cols)
            {
                return refuse(format!(
                    "columns {first}..{end} are not whole tile columns of it"
                ));
            }
            for t in &mut tiles[first / 32..end.div_ceil(32)] {
                if std::mem::replace(t, true) {
                    return refuse("two runs share a tile column".into());
                }
            }
        }
        if let [(first, cols)] = *runs {
            let view = into.cols_view(first, cols)?;
            return self.matmul_dram_into(
                a,
                a_transposed,
                b,
                b_transposed,
                route,
                fidelity,
                budget,
                &view,
            );
        }
        // The jobs are built to write a stand-in of the product's shape over `into`'s slots (one
        // allocation, so the graph and the capture see `into` written), then sent to the runs.
        let lo = runs.iter().map(|r| r.0).min().unwrap_or(0);
        let stand_in = into.run_view(lo, into.rows, n)?;
        let tile_runs: Vec<(usize, usize)> = runs
            .iter()
            .map(|&(first, cols)| (first / 32, cols.div_ceil(32)))
            .collect();
        self.drop_twin(into)?;
        self.matmul_dram_inner(
            a,
            a_transposed,
            b,
            b_transposed,
            route,
            fidelity,
            budget,
            into.elem,
            Some(&stand_in),
            Some((into, &tile_runs)),
            None,
        )?;
        into.set_pad(tensor::Pad::Undefined);
        Ok(())
    }

    /// One `K` half of a row-parallel product (`docs/guide/multi-card.md`, the
    /// Megatron layout's `o` and `down`): `A`'s columns `k0..k0 + half.rows` times `half` (`B`'s
    /// rows from `k0`, a tensor of its own: a card's part, or one card's oracle half) into `into`,
    /// F32, of `[A's rows, half.cols]`: the half's partial, its `K` chain from zero in the product's
    /// own order. `A` is at most 32 rows (one tile row, read through a column view, its padding
    /// claim kept) and interleaved; `k0` starts a tile column; neither operand is transposed.
    /// Anything else is refused by name. A packed operand's values are exact in either `Src`
    /// type: its edge picks the route, as every product's does.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_dram_half_into(
        &mut self,
        a: &DramTensor,
        k0: usize,
        half: &DramTensor,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        into: &DramTensor,
    ) -> Result<(), TensorError> {
        self.matmul_dram_half_with(a, k0, half, route, fidelity, budget, into, None)
    }

    /// [`Session::matmul_dram_half_into`], its result's rows packed into `dense` (if given) by the
    /// jobs that wrote them ([`Session::matmul_dram_half_dense`]).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn matmul_dram_half_with(
        &mut self,
        a: &DramTensor,
        k0: usize,
        half: &DramTensor,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        into: &DramTensor,
        dense: Option<&DramTensor>,
    ) -> Result<(), TensorError> {
        let refuse = |why: String| {
            Err(TensorError::Shape(format!(
                "a row-parallel product's `K` half ([{}, {}] from column {k0} times [{}, {}]): {why}",
                a.rows, a.cols, half.rows, half.cols
            )))
        };
        if into.elem != tensor::Elem::F32 {
            return refuse(format!(
                "its partial is F32 (the halves are added in F32 and rounded once), not {:?}",
                into.elem
            ));
        }
        if k0 % 32 != 0 {
            return refuse("a `K` split not on a tile boundary".into());
        }
        if k0 + half.rows > a.cols {
            return refuse("past `A`'s columns".into());
        }
        if !(1..=32).contains(&a.rows) {
            return refuse("`A` of more than 32 rows (a decode row or a chunk's)".into());
        }
        // Read, not written: the parent's claim stays as it was.
        let claim = a.pad();
        let view = a.cols_view(k0, half.rows);
        a.set_pad(claim);
        let route = match (a.elem, half.elem) {
            (tensor::Elem::Packed(_), _) | (_, tensor::Elem::Packed(_)) => SrcRoute::Tf32FromFp32,
            _ => route,
        };
        self.matmul_dram_into_with(
            &view?, false, half, false, route, fidelity, budget, into, dense,
        )
    }

    /// The two halves of a row-parallel product added: `partials`' columns
    /// `at[0]..at[0] + n` plus its columns `at[1]..at[1] + n`, in that order (card 0's half first),
    /// in F32 on the SFPU (an add correctly rounded), the sum rounded once at the pack to `out`
    /// (F32, or BF16 for a consumer that reads BF16). A new tensor `[partials' rows, n]`; each
    /// block starts a tile column and its whole tiles lie in `partials`.
    pub fn halves_sum_as(
        &mut self,
        partials: &DramTensor,
        at: [usize; 2],
        n: usize,
        out: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        if partials.elem != tensor::Elem::F32
            || !matches!(out, tensor::Elem::F32 | tensor::Elem::BF16)
        {
            return Err(TensorError::Shape(format!(
                "a row-parallel product's halves' sum: F32 partials into F32 or BF16, not {:?} into \
                 {out:?}",
                partials.elem
            )));
        }
        // Whole tiles of each block (a ragged `n`'s padding columns added too), the sum then named
        // by its `n` columns: the same tiles, its padding claim undefined.
        let w = n.div_ceil(32) * 32;
        if at.iter().any(|&c| c % 32 != 0 || c + w > partials.cols) {
            return Err(TensorError::Shape(format!(
                "a row-parallel product's halves' sum: blocks of {n} columns at {at:?} of a [{}, \
                 {}] partials tensor (each whole tiles, inside it)",
                partials.rows, partials.cols
            )));
        }
        let block = |c: usize| tensor::BlockOperand {
            tensor: partials,
            at: [0, at[c]],
            dims: [partials.rows, w],
        };
        let add = tensor::Eltwise {
            kind: crate::kind::ADD,
            scalar: 0.0,
            scalar2: 0.0,
        };
        let out = (out == tensor::Elem::BF16).then_some(tensor::Elem::BF16);
        let mut sum = self.eltwise_blocks_as(add, block(0), Some(block(1)), None, out)?;
        if w != n {
            sum.cols = n;
            sum.set_pad(tensor::Pad::Undefined);
        }
        Ok(sum)
    }

    /// One card's row-parallel product: the two-card Megatron layout's arithmetic on
    /// one card (its oracle, `TT_ROW_PARALLEL=halves`). `A` (at most 32 rows) times `B` held as
    /// two `K` row blocks `halves` (`B`'s rows `0..h` and `h..K`, `h` = `halves[0].rows` a whole
    /// number of tiles): each half's partial F32 from zero into its block of one partials tensor
    /// (`[m, 2 np]`, half 0 at column 0 and half 1 at `np`, `n` rounded up to a tile column, as a
    /// tensor-parallel card's destination lies), then the halves added, half 0 first, and rounded
    /// once at the pack to `out` ([`Session::halves_sum_as`]). Anything else is refused by name.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_dram_halves_as(
        &mut self,
        a: &DramTensor,
        halves: [&DramTensor; 2],
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        out: tensor::Elem,
    ) -> Result<DramTensor, TensorError> {
        let (m, n, h) = (a.rows, halves[0].cols, halves[0].rows);
        if halves[1].cols != n || h + halves[1].rows != a.cols || h % 32 != 0 {
            return Err(TensorError::Shape(format!(
                "a row-parallel product of [{m}, {}] by halves [{h}, {n}] and [{}, {}]: the halves \
                 are `A`'s columns split on a tile boundary, of one width",
                a.cols, halves[1].rows, halves[1].cols
            )));
        }
        if !(1..=32).contains(&m) {
            return Err(TensorError::Shape(format!(
                "a row-parallel product of {m} rows (at most 32: a decode row or a chunk's)"
            )));
        }
        let np = n.div_ceil(32) * 32;
        let partials = self.empty(m, 2 * np, tensor::Elem::F32)?;
        let made = (|| {
            for (c, half) in halves.into_iter().enumerate() {
                let into = partials.run_view(c * np, m, n)?;
                self.matmul_dram_half_into(a, c * h, half, route, fidelity, budget, &into)?;
            }
            self.halves_sum_as(&partials, [0, np], n, out)
        })();
        self.free(partials)?;
        made
    }

    /// `runs`: where the product's tile columns go instead of `into`'s, a stand-in of its shape
    /// ([`Session::matmul_dram_into_runs`]): the whole tensor and its `(first, tiles)` runs.
    #[allow(clippy::too_many_arguments)]
    fn matmul_dram_inner(
        &mut self,
        a: &DramTensor,
        a_transposed: bool,
        b: &DramTensor,
        b_transposed: bool,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        out_elem: tensor::Elem,
        into: Option<&DramTensor>,
        runs: Option<(&DramTensor, &[(usize, usize)])>,
        dense: Option<&DramTensor>,
    ) -> Result<DramTensor, TensorError> {
        use tensor::OpPadding;
        use tt_isa::format::TileFormat;
        let out = match out_elem {
            tensor::Elem::F32 => crate::matmul::Out::Fp32,
            tensor::Elem::BF16 => tensor::bf16_result(),
            tensor::Elem::BFP8 => crate::matmul::Out::Bfp8,
            other => {
                return Err(TensorError::Elem {
                    op: "a matmul's result".into(),
                    got: other,
                    wants: tensor::Elem::F32,
                })
            }
        };
        // Before any padding fill: an integer tensor is refused untouched.
        for t in [a, b] {
            if matches!(t.elem, tensor::Elem::I32 | tensor::Elem::Bool) {
                t.expect("a matmul", tensor::Elem::F32)?;
            }
        }
        // Each operand is read as it is, in its own edge format: a packed one (BF16, BFP8/4/2)
        // unpacked in that format, the product of the values it decodes to in FP32, bit for bit
        // (`SrcRoute::Edges`, gates `step232`, `step239`, `step241`).
        let packed = a.format() != TileFormat::FP32 || b.format() != TileFormat::FP32;
        let route = match route {
            SrcRoute::Tf32FromFp32 | SrcRoute::Edges { .. } => {
                SrcRoute::edges(a.format(), b.format()).ok_or_else(|| {
                    TensorError::Shape(format!(
                        "a product of {:?} and {:?} operands: no gather reads them",
                        a.format(),
                        b.format()
                    ))
                })?
            }
            _ if packed => {
                return Err(TensorError::Shape(format!(
                    "packed operands ({:?}, {:?}) multiply through TF32 only, not {route:?}",
                    a.format(),
                    b.format()
                )))
            }
            _ => route,
        };
        if route.packed_a().is_some() && a_transposed {
            return Err(TensorError::Shape(
                "a packed `A` is read untransposed: store its transpose".into(),
            ));
        }
        // Every mantissa bit in the phases the edge formats need ([`Session::set_derived_fidelity`]).
        let fidelity = match fidelity {
            Fidelity::HiFi4 if self.derived_fidelity => route.full_precision(),
            other => other,
        };
        // A single-face TF32 operand has a validated Src transpose route.
        // Conversion is already required by this product; arbitrary storage
        // transpose and physically packed BF16 remain raw-copy operations.
        if b_transposed && [b.rows, b.cols] == [16, 16] && route == SrcRoute::Tf32FromFp32 {
            let prepared = self.transpose_src_block(b, route)?;
            let result = self.matmul_dram_inner(
                a,
                a_transposed,
                &prepared,
                false,
                route,
                fidelity,
                budget,
                out_elem,
                into,
                runs,
                dense,
            );
            let _ = self.free(prepared);
            return result;
        }
        let need = tensor::MatmulPadding;
        // Only padding along `K` reaches a real datum: an output row reads its row
        // of `op(A)` alone, an output column its column of `op(B)`. An operand
        // whose `K` is whole tiles has no padding there, so it is used as it is
        // (no refill: SmolLM2's projections refilled a `[1, 576]` input's 31
        // padding rows every time), and what it holds past `M` or `N` lands in
        // the output's padding ([`tensor::matmul_padding_off_k`]).
        let off_k = tensor::matmul_padding_off_k(a, a_transposed, b, b_transposed);
        let needs = |i: usize| match off_k[i] {
            true => tensor::PadNeed::Any,
            false => need.requires(i),
        };
        let ca = self.meet(a, needs(0))?;
        let cb = self.meet(b, needs(1))?;
        let [ar, ac] = a.grid();
        let [br, bc] = b.grid();
        let (mt, kt) = if a_transposed { (ac, ar) } else { (ar, ac) };
        let nt = if b_transposed { br } else { bc };
        let units = self.spread_for_product(mt * nt * kt);
        // A one-tile-row product over a long `K` streams its weights: GDDR is saturated by
        // `THIN_STREAM_UNITS` units, and more only share it while each pays its own `A` reads and
        // the deal's last round (`silicon_probe_decode_stream`).
        let units = if self.thin_stream_units && mt == 1 && kt >= THIN_STREAM_K_TILES {
            units.min(if route.packed_b().is_some() {
                self.thin_stream_count_bf16
            } else {
                self.thin_stream_count
            })
        } else {
            units
        };
        // No `MOP` in the matmul: with its loops replayed it is backend-bound,
        // and the math role's `MOP` measured no faster end to end on silicon
        // (row AE) -- while ttsim's FIFO overflows under one (row 68), so the
        // default would be a path only silicon runs. `step36_mop` and
        // `step37_loops` keep the expander gated.
        let allow_mop = false;
        let pipeline = self.pipeline;
        let max_k_tiles = self.matmul_k_block_limit;
        // A measured choice is a trace's: what is timed is a product inside a trace, which pays
        // its planning once. An eager product pays it every call, which nothing timed counts
        // (eager training ran 1.5-2.9x slower on measured blocks, F4b.2), so it runs `Auto`'s.
        let measuring =
            self.block_stream == tensor::BlockStream::Measured && self.capture.is_some();
        let plain = !a_transposed && !b_transposed && runs.is_none() && dense.is_none();
        let streamed = if self.weight_stream && measuring && plain && max_k_tiles.is_none() {
            crate::matmul::weight_stream::choose(a, b, fidelity, units)
        } else {
            None
        };
        // Only a stream of whole tile rows packs BFP8 itself. Any other product is made in F32 and
        // converted, the packer's work either way and so the same bits.
        if out == crate::matmul::Out::Bfp8 && (streamed.is_none() || a.rows % 32 != 0) {
            if into.is_some() || runs.is_some() || dense.is_some() {
                return Err(TensorError::Shape(
                    "a BFP8 result into a tensor, or of picked rows, is not made".into(),
                ));
            }
            let f32 = tensor::Elem::F32;
            let wide = self.matmul_dram_as(
                a,
                a_transposed,
                b,
                b_transposed,
                route,
                fidelity,
                budget,
                f32,
            )?;
            let narrow = self.bfp_from_f32(&wide, crate::bfp::BfpFormat::Bfp8);
            self.free(wide)?;
            return narrow.map(DramTensor::from_bfp);
        }
        if measuring && max_k_tiles.is_none() && streamed.is_none() {
            let k = if a_transposed { a.rows } else { a.cols };
            let n = if b_transposed { b.rows } else { b.cols };
            let m = if a_transposed { a.cols } else { a.rows };
            self.measure_product(
                (a, a_transposed),
                (b, b_transposed),
                route,
                fidelity,
                budget,
                [m, k, n],
                units,
            );
            self.measure_thin(
                (a, a_transposed),
                (b, b_transposed),
                route,
                fidelity,
                budget,
                [m, k, n],
                units,
            );
        }
        let m = if a_transposed { a.cols } else { a.rows };
        {
            let k = if a_transposed { a.rows } else { a.cols };
            let n = if b_transposed { b.rows } else { b.cols };
            self.note_flops(2 * m as u64 * k as u64 * n as u64, Some(fidelity));
        }
        // A block-float `A` is read as whole tiles: a face row of one is not read alone.
        let thin = self.thin_matmul_reads
            && matches!(route.packed_a(), None | Some(TileFormat::BF16))
            && tensor::thin_rows(m, a_transposed) != 0;
        let resident_a = self.resident_matmul_a;
        let unpack_b = self.unpack_transposed_b;
        // One row over a long `K`: every unit would read `A`'s `K / 32` tiles, an entry each,
        // so it is packed `[K / 32, 32]` once, spread over the product's units, and each unit
        // reads `K / 1024`. An FP32 or a BF16 `A` (a BF16 activation, roadmap W1): the packed row
        // keeps its format ([`tensor::pack_row`]).
        let packs = self.packed_thin_a
            && m == 1
            && !a_transposed
            && a.cols % 32 == 0
            && kt >= PACKED_A_K_TILES
            && matches!(route.packed_a(), None | Some(TileFormat::BF16))
            && matches!(route, SrcRoute::Tf32FromFp32 | SrcRoute::Edges { .. });
        // The op that made `A` may have packed it already (`Session::set_packed_twins`): an F32
        // row only, which is what a twin is.
        // A BF16 row's twin is BF16 too (roadmap W1).
        let twin = packs
            .then(|| self.packed_twin(a).cloned())
            .flatten()
            .filter(|t| t.elem == a.elem);
        // A constant's (an operand the capture neither made nor wrote): packed once, outside the
        // capture, and kept as its twin, so no replay packs it again (`tensor::row_twins`).
        let twin = match twin {
            None if packs && ca.is_none() => self.constant_twin(a, units, budget)?,
            t => t,
        };
        if let Some(t) = twin.as_ref().filter(|_| self.capture.is_some()) {
            if self
                .constant_twins
                .iter()
                .any(|(_, c)| c.placement == t.placement)
            {
                self.capture_twins.push((*t.placement).clone());
            }
        }
        let mut packed = None;
        if packs && twin.is_none() {
            // On the product's own units: the rest stay out of the op (a unit that sits out ops
            // is free for other work, `docs/guide/matmul.md`).
            let work = tensor::pack_row(
                &mut self.dram_state()?.alloc,
                ca.as_ref().unwrap_or(a),
                units,
            )?;
            packed = Some(self.execute_on(work, units, budget)?);
        }
        let n = if b_transposed { b.rows } else { b.cols };
        let mkn = [m, if a_transposed { a.rows } else { a.cols }, n];
        let stacks = self.stack_for(a, a_transposed, mkn, b_transposed, (route, fidelity), units);
        let stack = self.stacked_twin(a).filter(|_| stacks).cloned();
        let mut stacked = None;
        if stacks && stack.is_none() {
            let work = tensor::stack_rows(
                &mut self.dram_state()?.alloc,
                ca.as_ref().unwrap_or(a),
                units,
            )?;
            stacked = Some(self.execute_on(work, units, budget)?);
        }
        let packed_a = packed.as_ref().or(twin.as_ref());
        let packed_row = packed_a.is_some();
        // A product of few rows over a long `K`, a batched step's: its units read their first
        // blocks' `B` ahead as a one-row product's do (`tile_op::lower`), under the ops since the last.
        let streams = packed_row || (mt == 1 && kt >= THIN_STREAM_K_TILES);
        let stream_k = self.streamed_k;
        let stream_prefetch = self.stream_prefetch;
        let prefetch_units = [self.prefetch_units, self.stream_prefetch_units];
        // `B` as the capture found it: a `B` it allocated or wrote in place may be written
        // after the point a prefetch would read it from, so it is read in the product only.
        let b_read = cb.as_ref().unwrap_or(b);
        let b_fresh = self.capture.as_ref().is_none_or(|c| {
            !c.written
                .iter()
                .chain(self.dram.as_ref().map_or(&[][..], |d| d.alloc.logged()))
                .any(|p| p.same_allocation(&b_read.placement))
        }) || probing_stale_b();
        // In a capture, the units past the product's own that ran nothing since their anchor --
        // the last weight-streaming product, or the last they took part in ([`PrefetchAnchor`])
        // -- each with the barrier it waits for: each can read a job's `B` while the ops between
        // run.
        let spread = self.units.len();
        let mode = self.anchor_mode;
        let (prefetch, anchors): (Vec<usize>, Vec<Option<u32>>) = match &self.capture {
            Some(c)
                if self.weight_prefetch
                    && packed_a.is_some()
                    && b_fresh
                    && !tensor::probing_skip_weights() =>
            {
                match &c.weight_anchor {
                    Some((rel, lens)) => {
                        let anchor = |u: usize| match mode {
                            PrefetchAnchor::Last => Some((*rel, lens[u])),
                            _ => c.unit_anchors.get(u).copied().flatten(),
                        };
                        let mut idle: Vec<(usize, u32)> = (units..spread)
                            .filter(|&u| {
                                mode == PrefetchAnchor::Last || c.units[u].probe_entries == 0
                            })
                            .filter_map(|u| {
                                let (rel, len) = anchor(u)?;
                                (c.units[u].stream.len() == len).then_some((u, rel))
                            })
                            .collect();
                        if mode == PrefetchAnchor::OwnOldest {
                            // Relative targets grow through a capture: the oldest anchor first.
                            idle.sort_by_key(|&(u, rel)| (rel, u));
                        }
                        idle.truncate(self.prefetch_units.max(self.stream_prefetch_units));
                        let mut anchors = vec![None; spread];
                        for &(u, rel) in &idle {
                            anchors[u] = Some(rel);
                        }
                        (idle.into_iter().map(|(u, _)| u).collect(), anchors)
                    }
                    None => (Vec::new(), Vec::new()),
                }
            }
            _ => (Vec::new(), Vec::new()),
        };
        // In a capture, each of the product's units' bound for reading its first job's `B` ahead:
        // the highest `DATA` address the ops it ran since the last weight-streaming product
        // planned, if every one of them is known; and each unit's stream length after that
        // product and after its own anchor, between which its list moves ([`busy_start`]).
        type BusyAnchor = Option<(Vec<usize>, Vec<usize>)>;
        let (busy, busy_anchor): (Vec<Option<u64>>, BusyAnchor) = match &self.capture {
            Some(c)
                if self.busy_prefetch && streams && b_fresh && !tensor::probing_skip_weights() =>
            {
                match &c.weight_anchor {
                    Some((_, lens)) => (
                        (0..units)
                            .map(|u| {
                                c.ops
                                    .iter()
                                    .map(|op| &op.entries[u])
                                    .zip(&c.ops)
                                    .filter(|(r, _)| r.start < r.end && r.start >= lens[u])
                                    .try_fold(tt_isa::l1::DATA.base, |top, (_, op)| {
                                        (op.l1_top != 0).then(|| top.max(op.l1_top))
                                    })
                            })
                            .collect(),
                        Some((
                            lens.clone(),
                            (0..spread)
                                .map(|u| match mode {
                                    PrefetchAnchor::Last => lens[u],
                                    _ => c
                                        .unit_anchors
                                        .get(u)
                                        .copied()
                                        .flatten()
                                        .map_or(lens[u], |(_, len)| len.min(lens[u])),
                                })
                                .collect(),
                        )),
                    ),
                    None => (Vec::new(), None),
                }
            }
            _ => (Vec::new(), None),
        };
        // Each unit's stream length before the product, to tell the units that take part in it.
        let before: Vec<usize> = self.capture.as_ref().map_or(Vec::new(), |c| {
            c.units.iter().map(|u| u.stream.len()).collect()
        });
        let block_stream = match self.block_stream {
            tensor::BlockStream::Measured if !measuring => tensor::BlockStream::Auto,
            mode => mode,
        };
        let (reuse, tiles) = (self.reuse, self.reuse_tiles(units));
        // A one-row output over a long `n` also writes its row packed, as an element-wise op's
        // does ([`Session::set_packed_twins`]): the norm after a residual sum reads it.
        let n = if b_transposed { b.rows } else { b.cols };
        let mut twin = None;
        if m == 1 && n % 32 == 0 && into.is_none() {
            twin = self.new_twin(1, n, crate::tile_op::matmul::result_elem(out))?;
        }
        let mut twinned = false;
        // X10: the in-span columns over the prefetching units too, evenly ([`Session::set_even_deal`])
        // or by a development probe's weights.
        let deal = tensor::probing_deal().or_else(|| self.even_deal.then(Vec::new));
        let built = self.mark();
        let unit_tiles: Vec<(u8, u8)> = self.units[..units]
            .iter()
            .map(|u| (u.tile.x(), u.tile.y()))
            .collect();
        let out = match streamed {
            Some(shape) => self
                .dram_state()
                .and_then(|d| {
                    crate::matmul::weight_stream::jobs(
                        &mut d.alloc,
                        ca.as_ref().unwrap_or(a),
                        cb.as_ref().unwrap_or(b),
                        shape,
                        fidelity,
                        out,
                        crate::matmul::weight_stream::Feed::Stream,
                        &unit_tiles,
                        into,
                    )
                })
                .and_then(|work| {
                    self.stage(HostStage::Build, built);
                    self.writing_arena(|s| s.execute_on(work, units, budget))
                }),
            None => self
                .dram_state()
                .and_then(|d| {
                    tensor::matmul_dram_prefetching_into(
                        &mut d.alloc,
                        ca.as_ref().unwrap_or(a),
                        a_transposed,
                        cb.as_ref().unwrap_or(b),
                        b_transposed,
                        route,
                        fidelity,
                        units,
                        allow_mop,
                        pipeline,
                        max_k_tiles,
                        tensor::Reads {
                            thin,
                            resident_a,
                            unpack_b,
                            packed_a,
                            stacked_a: stack.as_ref().or(stacked.as_ref()),
                            stream_k,
                            stream_prefetch,
                            prefetch_units,
                            block_stream,
                            reuse,
                            out,
                        },
                        &prefetch,
                        spread,
                        &busy,
                        &tiles,
                        deal.as_deref(),
                        into,
                    )
                })
                .and_then(|(mut work, dealt)| {
                    self.stage(HostStage::Build, built);
                    if let Some((whole, runs)) = runs {
                        let sent = tensor::scatter_one_row_into_runs(
                            &mut work.jobs,
                            &work.out,
                            whole,
                            runs,
                        );
                        if let Err(e) = sent {
                            let _ = self.free(work.out);
                            return Err(e);
                        }
                    }
                    if let Some(twin) = &twin {
                        twinned = tensor::twin_one_row_scatters(&mut work.jobs, &work.out, twin);
                        if twinned {
                            work.desc = work.desc.writing(twin);
                        }
                    }
                    self.prefetch_anchor = match dealt {
                        Some(_) => anchors,
                        None => Vec::new(),
                    };
                    self.busy_anchor = busy_anchor;
                    // A dense form of the result asked for ([`Session::matmul_dram_half_dense`]):
                    // each tile's rows packed by the job that wrote the tile, so on its unit.
                    let dense = dense.map(|d| {
                        let target = into.cloned().unwrap_or_else(|| work.out.alias());
                        let writers = tensor::tile_writers(&work.jobs, &target);
                        (d.alias(), target, writers, work.jobs.len())
                    });
                    let spread = dealt.unwrap_or(units);
                    let r = self.execute_on(work, spread, budget);
                    self.prefetch_anchor = Vec::new();
                    self.busy_anchor = None;
                    self.busy_moves.clear();
                    let (out, (d, target, writers, jobs)) = match (r, dense) {
                        (Ok(out), Some(dense)) => (out, dense),
                        (r, _) => return r,
                    };
                    match self.rows_to_dense_dealt(&target, &d, writers.as_deref(), jobs, spread) {
                        Ok(dealt) => {
                            self.last_dense_dealt = Some(dealt);
                            Ok(out)
                        }
                        Err(e) => {
                            let _ = self.free(out);
                            Err(e)
                        }
                    }
                }),
        };
        // This product is the next one's anchor: a unit idle after it can prefetch for that one.
        // It is also the own anchor of each unit whose stream grew in it (a job, a list read
        // ahead), and of each unit that has none yet.
        if out.is_ok() && streams {
            let rel = self.barriers;
            if let Some(c) = self.capture.as_mut() {
                let rel = rel.wrapping_sub(c.barriers_base);
                let lens: Vec<usize> = c.units.iter().map(|u| u.stream.len()).collect();
                let lens_all = lens.len();
                c.unit_anchors.resize(lens.len(), None);
                for (u, (&len, own)) in lens.iter().zip(&mut c.unit_anchors).enumerate() {
                    if own.is_none() || before.get(u).is_some_and(|&b| len > b) {
                        *own = Some((rel, len));
                    }
                }
                c.weight_anchor = Some((rel, lens));
                // Only a one-row product's weights stream on the units past its own, which the ops
                // after it then leave alone (`Session::spread_for`).
                c.weight_units = if packed_row { units } else { lens_all };
            }
        }
        let out = out?;
        self.keep_twin(&out, twin.filter(|_| twinned));
        // An operand used with its padding off `K` as it was leaves that padding's
        // image in the output's; a thin read of `A` leaves whatever its L1 slots
        // held past the rows it read.
        let dirty = (off_k[0] && a.pad() != tensor::Pad::Zero)
            || (off_k[1] && b.pad() != tensor::Pad::Zero)
            || thin
            || packed_row;
        out.set_pad(match dirty {
            true => tensor::Pad::Undefined,
            false => need.produces(&[a, b]),
        });
        Ok(out)
    }
}
