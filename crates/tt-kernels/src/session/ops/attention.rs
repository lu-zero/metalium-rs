//! Attention: by rows, by partials, online and bounded.

use tt_device::Transport;

use crate::matmul::{Fidelity, SrcRoute};
use crate::session::submit::tiles_of;
use crate::session::{Session, RESET_BUDGET};
use crate::tensor::{self, DramTensor, TensorError};

impl<T: Transport> Session<T> {
    /// Attention for a few query rows a key/value head, as one op on a unit a head
    /// ([`crate::attention::attention_rows`]): bit for bit the batched `Q K^T`, scale and
    /// mask, softmax and `P V` burn-tt composes, with no tensor between them. The result is
    /// `place.out`, each head's rows where `place` puts them: the `[1, items.len() m dv]` row of
    /// the heads' rows in order ([`crate::attention::Placement::stacked`]), or a batch's context
    /// with each sequence on its own row. A one-row result has its packed twin where twins are
    /// made ([`Session::set_packed_twins`]). The projection after attention reads it with no
    /// repack and no packing op. Its padding is undefined.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_rows(
        &mut self,
        q: &DramTensor,
        k: &DramTensor,
        v: &DramTensor,
        mask: &DramTensor,
        items: &[crate::attention::Item],
        place: crate::attention::Placement,
        dims: [usize; 4],
        scale: f32,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<DramTensor, TensorError> {
        self.attention_rows_with(
            q, k, v, mask, items, place, dims, scale, route, fidelity, budget, None,
        )
    }

    /// [`Session::attention_rows`] with an additive bias and sink logits a query row
    /// (`attention::Softmax::BiasSink`, `sinks`: one head a job, the query rows stacked), or
    /// without (`None`, the same op).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_rows_with(
        &mut self,
        q: &DramTensor,
        k: &DramTensor,
        v: &DramTensor,
        mask: &DramTensor,
        items: &[crate::attention::Item],
        place: crate::attention::Placement,
        dims: [usize; 4],
        scale: f32,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        sinks: Option<crate::attention::Sinks<'_>>,
    ) -> Result<DramTensor, TensorError> {
        let [m, d, l, dv] = dims;
        // A head's two products, `q k^T` and `p v`: `2 m l (d + dv)`, noted as the op is queued.
        let flops = 2 * (items.len() * m * l * (d + dv)) as u64;
        let work = items.len() * (d / 32 + dv / 32) * l.div_ceil(32);
        // A unit a head at most: past as many heads as units, a unit's heads are one job
        // (`attention::items_per_job`), so its blocks run once for them all.
        // A bias and sinks run each head's positions whole (`attention::attention_rows`).
        let runs = if sinks.is_some() {
            1
        } else {
            crate::attention::probe_runs(l)
        };
        let heads = items.len() * runs;
        let units = self.spread_for(work).min(heads).max(1);
        let unpack_b = self.unpack_transposed_b;
        let twin = match place.out {
            [1, cols] => self.new_twin(1, cols, tensor::Elem::F32)?,
            _ => None,
        };
        let work = self.dram_state().and_then(|s| {
            crate::attention::attention_rows(
                &mut s.alloc,
                q,
                k,
                v,
                mask,
                items,
                place,
                dims,
                scale,
                route,
                fidelity,
                unpack_b,
                twin.as_ref(),
                units,
                sinks,
            )
        })?;
        // The units its jobs were built for: each unit's first job reads the mask.
        let units = crate::attention::job_units(units, work.jobs.len());
        self.note_flops(flops, Some(fidelity));
        let out = self.execute_on(work, units, budget)?;
        self.keep_twin(&out, twin);
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// A flash-style attention's block part (`attention::attention_partials`): each item a key/value
    /// head's query rows against one block of keys, its `o_b`, `m_b` and `l_b` written as
    /// `attention::PARTIALS_EXTRA` documents, the blocks spread over the grid.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_partials(
        &mut self,
        q: &DramTensor,
        k: &DramTensor,
        v: &DramTensor,
        mask: &DramTensor,
        bias: &DramTensor,
        items: &[crate::attention::BlockItem],
        index: Option<(&DramTensor, usize)>,
        dims: [usize; 4],
        layout: [usize; 2],
        rows: usize,
        scale: f32,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<DramTensor, TensorError> {
        if !self.unpack_transposed_b {
            return Err(TensorError::Shape(
                "attention partials read their keys transposed by the unpacker, which is off"
                    .into(),
            ));
        }
        let [_, d, lb, dv] = dims;
        let work = items.len() * (d / 32 + dv / 32) * lb.div_ceil(32);
        let units = self.spread_for(work).min(items.len()).max(1);
        let work = self.dram_state().and_then(|s| {
            crate::attention::attention_partials(
                &mut s.alloc,
                q,
                k,
                v,
                mask,
                bias,
                items,
                index,
                dims,
                layout,
                rows,
                scale,
                fidelity,
                units,
            )
        });
        let out = self.execute_on(work?, units, budget)?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// Attention of rows that each chose their keys ([`crate::chosen_attention::attention_chosen`]).
    pub fn attention_chosen(
        &mut self,
        of: crate::chosen_attention::Operands<'_>,
        shape: &crate::chosen_attention::Shape,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<DramTensor, TensorError> {
        let units = self.spread_for(of.ids.rows).min(of.ids.rows).max(1);
        let work = self.dram_state().and_then(|s| {
            crate::chosen_attention::attention_chosen(&mut s.alloc, of, shape, fidelity, units)
        })?;
        let out = self.execute_on(work, units, budget)?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// Positions' keys or values written into a cache laid by block, in place
    /// ([`crate::block_cache::write_blocks`]).
    pub fn write_blocks(
        &mut self,
        cache: &DramTensor,
        positions: &DramTensor,
        values: &DramTensor,
        heads: &[[usize; 2]],
        d: usize,
    ) -> Result<(), TensorError> {
        self.drop_twin(cache)?;
        let jobs = crate::block_cache::write_blocks(cache, positions, values, heads, d)?;
        let units = self.spread_for(jobs.len()).clamp(1, jobs.len());
        // In place, but the cache's slots are only written, never read.
        let desc = crate::graph::OpDesc::new("write_blocks", [positions, values], [cache]);
        self.submit_jobs_on(jobs, desc, units, RESET_BUDGET)
    }

    /// Chosen blocks of a cache laid by block, as rows ([`crate::block_cache::take_blocks`]).
    pub fn take_blocks(
        &mut self,
        cache: &DramTensor,
        ids: &DramTensor,
        d: usize,
    ) -> Result<DramTensor, TensorError> {
        let units = self.spread_for((cache.grid()[1] * ids.cols * 32 / d.max(1)).max(1));
        let work = self
            .dram_state()
            .and_then(|s| crate::block_cache::take_blocks(&mut s.alloc, cache, ids, d, units))?;
        let units = units.min(work.jobs.len()).max(1);
        self.execute_on(work, units, RESET_BUDGET)
    }

    /// A flash-style attention's whole rows as one op (`attention::attention_online`): each chain's
    /// heads against its blocks in order on one unit, the running state in L1, `O / L` written.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_online(
        &mut self,
        q: &DramTensor,
        k: &DramTensor,
        v: &DramTensor,
        mask: &DramTensor,
        chains: &[crate::attention::OnlineChain],
        dims: [usize; 3],
        rows: usize,
        scale: f32,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<DramTensor, TensorError> {
        if !self.unpack_transposed_b {
            return Err(TensorError::Shape(
                "an online attention reads its keys transposed by the unpacker, which is off"
                    .into(),
            ));
        }
        let [d, lb, dv] = dims;
        let blocks: usize = chains.iter().map(|c| c.blocks.len() * c.q.len()).sum();
        let work = blocks * (d / 32 + dv / 32) * lb.div_ceil(32);
        let units = self.spread_for(work).min(chains.len()).max(1);
        // The balance: the chains past the units' last whole round would give some units one
        // chain more than the rest, and the op is as long as its busiest unit. Each is cut into as
        // many pieces of its blocks as the units leave for it, the pieces dealt after the whole
        // chains (one a unit), and a second op merges each chain's pieces (card 0, Qwen4 four
        // layers, 1,024-row chunks: -30.7 ms an 8k prefill, attn-ab 2026-12-22). Performance
        // contract only: the online attention is refused under the reference contract.
        let (chains, merges) = match chains.len() % units {
            extra if extra > 0 && chains.len() > units => {
                let whole = chains.len() - extra;
                let mut cut: Vec<crate::attention::OnlineChain> = chains[..whole].to_vec();
                let mut merges = Vec::new();
                let mut piece = 0;
                for c in &chains[whole..] {
                    let n = (units / extra).min(c.blocks.len());
                    if n < 2 {
                        cut.push(c.clone());
                        continue;
                    }
                    let mut pieces = Vec::with_capacity(n);
                    let (each, more) = (c.blocks.len() / n, c.blocks.len() % n);
                    let mut at = 0;
                    for p in 0..n {
                        let len = each + usize::from(p < more);
                        cut.push(crate::attention::OnlineChain {
                            blocks: c.blocks[at..at + len].to_vec(),
                            partial: Some(piece),
                            ..c.clone()
                        });
                        pieces.push(piece);
                        (at, piece) = (at + len, piece + 1);
                    }
                    merges.push(crate::attention::OnlineMerge {
                        pieces,
                        o: c.o.clone(),
                    });
                }
                (std::borrow::Cow::Owned(cut), merges)
            }
            _ => (std::borrow::Cow::Borrowed(chains), Vec::new()),
        };
        let g = chains.first().map_or(0, |c| c.q.len());
        let pieces = merges.iter().map(|m| m.pieces.len()).sum::<usize>();
        let partials = match pieces {
            0 => None,
            n => Some(tensor::DramTensor::alloc(
                &mut self.dram_state()?.alloc,
                n * g * 32,
                crate::attention::online_partial_cols(dv),
            )?),
        };
        let result = (|| {
            let work = self.dram_state().and_then(|s| {
                crate::attention::attention_online(
                    &mut s.alloc,
                    q,
                    k,
                    v,
                    mask,
                    &chains,
                    partials.as_ref(),
                    dims,
                    rows,
                    scale,
                    fidelity,
                    units,
                )
            });
            let out = self.execute_on(work?, units, budget)?;
            if let Some(p) = &partials {
                let merge_units = merges.len().min(units).max(1);
                let merged = crate::attention::attention_online_merge(
                    p,
                    &out,
                    &merges,
                    g,
                    k.elem,
                    dims,
                    scale,
                    fidelity,
                    merge_units,
                )
                .and_then(|(jobs, desc)| self.submit_jobs_on(jobs, desc, merge_units, budget));
                if let Err(e) = merged {
                    self.free(out)?;
                    return Err(e);
                }
            }
            Ok(out)
        })();
        if let Some(p) = partials {
            self.free(p)?;
        }
        let out = result?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// Attention whose scores are bounded (`attention_bounded::attention_bounded`): `chains`, each
    /// whole, dealt over the units; where the units are at least twice the chains, each chain's
    /// blocks cut into as many pieces as that leaves units for
    /// (`attention_bounded::cut`) and the pieces added up by a second op. Blocks longer than the arena
    /// holds now are cut first (`attention_bounded::shortened`).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_bounded(
        &mut self,
        q: &DramTensor,
        segments: &[crate::attention_bounded::Segment<'_>],
        chains: &[crate::attention_bounded::Chain],
        dims: [usize; 3],
        out_dims: [usize; 2],
        scale: f32,
        fidelity: Fidelity,
        budget: u64,
    ) -> Result<DramTensor, TensorError> {
        use crate::attention_bounded as bounded;
        let [d, _, dv] = dims;
        let shorter = segments
            .first()
            .and_then(|s| bounded::shortened(chains, dims, s.k.elem));
        let (chains, lb) = match &shorter {
            Some((chains, lb)) => (&chains[..], *lb),
            None => (chains, dims[1]),
        };
        let dims = [d, lb, dv];
        let g = chains.first().map_or(0, |c| c.q.len());
        let blocks: usize = chains.iter().map(|c| c.blocks.len() * g).sum();
        let units = self.spread_for(blocks * (d / 32 + dv / 32) * lb.div_ceil(32));
        // Before the chains are cut: a piece is no item of its own.
        let on = bounded::exp_on(chains.len() * g, units);
        // As many pieces a chain for every chain: the merge takes them together.
        let shortest = chains.iter().map(|c| c.blocks.len()).min().unwrap_or(0);
        let pieces = (units / chains.len().max(1)).min(shortest);
        let mut cut = Vec::new();
        let mut merges = Vec::new();
        if pieces > 1 {
            for (n, c) in chains.iter().enumerate() {
                let first = n * pieces;
                for (p, run) in bounded::cut(c.blocks.len(), pieces).into_iter().enumerate() {
                    cut.push(bounded::Chain {
                        blocks: c.blocks[run].to_vec(),
                        partial: Some(first + p),
                        ..c.clone()
                    });
                }
                merges.push(bounded::Merge {
                    pieces: (first..first + pieces).collect(),
                    o: c.o.clone(),
                });
            }
        }
        let beside = pieces > bounded::MERGED_IN_TURN;
        let pipelined = self.pipeline;
        let tiles = self.reuse_tiles(units);
        let chains = if pieces > 1 { &cut } else { chains };
        let units = units.min(chains.len()).max(1);
        let partials = match merges.len() {
            0 => None,
            n => {
                let dims = match beside {
                    true => [n * g * bounded::partial_cols(dv), pieces * 32],
                    false => [cut.len() * g * 32, bounded::partial_cols(dv)],
                };
                let alloc = &mut self.dram_state()?.alloc;
                Some(tensor::DramTensor::alloc(alloc, dims[0], dims[1])?)
            }
        };
        let kv = segments.first().map_or(tensor::Elem::F32, |s| s.k.elem);
        let result = (|| {
            let [columns, ones] = self.attention_constants(kv)?;
            let fixed = bounded::Fixed {
                columns: &columns,
                ones: &ones,
            };
            let work = self.dram_state().and_then(|s| {
                bounded::attention_bounded(
                    &mut s.alloc,
                    q,
                    segments,
                    chains,
                    fixed,
                    partials.as_ref().map(|t| match beside {
                        true => bounded::Partials::Beside(t, pieces),
                        false => bounded::Partials::Rows(t),
                    }),
                    dims,
                    out_dims,
                    scale,
                    fidelity,
                    units,
                    pipelined,
                    &tiles,
                    on,
                )
            });
            let out = self.execute_on(work?, units, budget)?;
            if let Some(p) = partials.as_ref().filter(|_| beside) {
                if let Err(e) = self.merge_beside(p, &out, &merges, dv, budget) {
                    self.free(out)?;
                    return Err(e);
                }
            } else if let Some(p) = &partials {
                let units = self
                    .spread_for(merges.len() * g * pieces * (dv / 32 + 1))
                    .min(merges.len() * g)
                    .max(1);
                let merged = bounded::attention_bounded_merge(p, &out, &merges, dv, units)
                    .and_then(|(jobs, desc)| self.submit_jobs_on(jobs, desc, units, budget));
                if let Err(e) = merged {
                    self.free(out)?;
                    return Err(e);
                }
            }
            Ok(out)
        })();
        if let Some(p) = partials {
            self.free(p)?;
        }
        let out = result?;
        out.set_pad(tensor::Pad::Undefined);
        Ok(out)
    }

    /// The constant tiles bounded attention reads over keys and values of `kv`
    /// (`attention_bounded::Fixed`): uploaded once and kept as long as GDDR is, nothing writing them; from
    /// inside a capture outside it ([`Session::paused`]), as no replay need make them.
    fn attention_constants(&mut self, kv: tensor::Elem) -> Result<[DramTensor; 2], TensorError> {
        let kept = &self.dram_state()?.attention_constants;
        if let Some((_, made)) = kept.iter().find(|(e, _)| *e == kv) {
            return Ok(made.clone());
        }
        let made = self.paused(|s| -> Result<_, TensorError> {
            let (values, [rows, cols]) = crate::attention_bounded::fixed_columns();
            let columns = s.upload(&values, rows, cols)?;
            let ones = match kv {
                tensor::Elem::BF16 => DramTensor::from_bf16(
                    s.upload_bf16(&[0x3f80; 1024], 32, 32)?,
                    tensor::Pad::Zero,
                ),
                _ => s.upload(&[1.0; 1024], 32, 32)?,
            };
            Ok([columns, ones])
        })??;
        self.dram_state()?
            .attention_constants
            .push((kv, made.clone()));
        Ok(made)
    }

    /// The merge of a bounded attention's pieces laid side by side: each tile row of `partials`
    /// summed over its tiles ([`tensor::reduce_split_partials`], in levels of
    /// [`ROW_CHUNK`](crate::sfpu::reduce::ROW_CHUNK)), then each item's quotient into `out`.
    fn merge_beside(
        &mut self,
        partials: &DramTensor,
        out: &DramTensor,
        merges: &[crate::attention_bounded::Merge],
        dv: usize,
        budget: u64,
    ) -> Result<(), TensorError> {
        let mut level = None;
        while level.as_ref().unwrap_or(partials).grid()[1] > 1 {
            let read = tiles_of(level.as_ref().unwrap_or(partials));
            let next = tensor::reduce_split_partials(
                &mut self.dram_state()?.alloc,
                level.as_ref().unwrap_or(partials),
                crate::sfpu::reduce::ReduceOp::Sum,
            )
            .and_then(|work| {
                let units = self.spread_for(read).clamp(1, work.jobs.len());
                self.execute_on(work, units, budget)
            });
            if let Some(l) = level.take() {
                self.free(l)?;
            }
            let next = next?;
            next.set_pad(tensor::Pad::Undefined);
            level = Some(next);
        }
        let sums = level.as_ref().unwrap_or(partials);
        let items: usize = merges.iter().map(|m| m.o.len()).sum();
        // A unit a tile where there are as many: a step's four rows of quotients on a unit each took
        // 32 us, reads and all (card 0, `1798056599`).
        let units = self
            .spread_for(usize::MAX)
            .clamp(1, (items * (dv / 32)).max(1));
        let divided =
            crate::attention_bounded::attention_bounded_divide(sums, out, merges, dv, units)
                .and_then(|(jobs, desc)| self.submit_jobs_on(jobs, desc, units, budget));
        if let Some(l) = level {
            self.free(l)?;
        }
        divided.map(|_| ())
    }

    /// [`Session::attention_rows`] written into `into` (a tensor the caller holds, of
    /// `place.out`'s dims, F32): only the items' output rows are written, the rest left as it is
    /// (`attention::attention_rows_into`). Tensor parallelism runs each card's key/value heads,
    /// over its part of a cache placed by heads, into its columns of one whole-width context,
    /// which an exchange completes (`docs/guide/multi-card.md`). The same jobs as
    /// [`Session::attention_rows`]'s for these items, so the same bits; no twin is made, any
    /// twin of `into`'s allocation is dropped, and nothing of `into` is freed on an error.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_rows_into(
        &mut self,
        q: &DramTensor,
        k: &DramTensor,
        v: &DramTensor,
        mask: &DramTensor,
        items: &[crate::attention::Item],
        place: crate::attention::Placement,
        dims: [usize; 4],
        scale: f32,
        route: SrcRoute,
        fidelity: Fidelity,
        budget: u64,
        into: &DramTensor,
    ) -> Result<(), TensorError> {
        self.drop_twin(into)?;
        let [m, d, l, dv] = dims;
        // A head's two products, `q k^T` and `p v`: `2 m l (d + dv)`, noted as the op is queued.
        let flops = 2 * (items.len() * m * l * (d + dv)) as u64;
        let work = items.len() * (d / 32 + dv / 32) * l.div_ceil(32);
        let heads = items.len() * crate::attention::probe_runs(l);
        let units = self.spread_for(work).min(heads).max(1);
        let unpack_b = self.unpack_transposed_b;
        let work = crate::attention::attention_rows_into(
            &mut self.dram_state()?.alloc,
            q,
            k,
            v,
            mask,
            items,
            place,
            dims,
            scale,
            route,
            fidelity,
            unpack_b,
            None,
            units,
            None,
            Some(into),
        )?;
        let units = crate::attention::job_units(units, work.jobs.len());
        self.note_flops(flops, Some(fidelity));
        self.execute_on(work, units, budget)?;
        into.set_pad(tensor::Pad::Undefined);
        Ok(())
    }
}
