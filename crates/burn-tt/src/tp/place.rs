//! Dealing a weight or a cache over the cards: the engine's side, and the functions a model calls.

use tt_device::Transport;
use tt_kernels::session::Session;
use tt_kernels::tensor::BlockMove;

use super::layout::{deal_units, row_split};
use super::{Part, Parts, Placed, RowParts, TpEngine};
use crate::error::TtError;
use crate::server::BufferId;

impl<T: Transport> TpEngine<T>
where
    Session<T>: Send,
{
    /// `id`'s columns dealt over the cards by `segments` (`(width, unit)`, checked), each card's
    /// parts copied side by side into one tensor out of its replicated buffer, which is freed.
    /// `perturb`: [`probe_perturb_next_split`]'s control.
    pub(super) fn place_parts(
        &mut self,
        id: BufferId,
        segments: &[(usize, usize)],
        perturb: bool,
    ) -> Result<(), TtError> {
        self.gather(id)?;
        let ids = match self.placed.get(&id) {
            Some(Placed::Rep(ids)) => *ids,
            Some(_) => {
                return Err(TtError::Device(format!(
                    "tensor parallelism: buffer {id} is split already"
                )))
            }
            None => return Err(TtError::Device(format!("no device buffer {id}"))),
        };
        let [rows, cols] = {
            let t = self.bufs[0].operand(ids[0])?;
            [t.rows, t.cols]
        };
        if segments.iter().map(|s| s.0).sum::<usize>() != cols {
            return Err(TtError::Device(format!(
                "tensor parallelism: segments {segments:?} do not make the tensor's {cols} columns"
            )));
        }
        // Each card's parts side by side in one tensor: one product a card. A part
        // starts a tile column of the whole, and a ragged one ends it (it is then its card's last).
        let dealt = [0, 1].map(|c| deal_units(segments, c));
        for &(col0, w) in dealt.iter().flatten() {
            if col0 % 32 != 0 || (w % 32 != 0 && col0 + w != cols) {
                return Err(TtError::unsupported(format!(
                    "tensor parallelism: segments {segments:?} put a card's columns {col0}..{} \
                     off whole tile columns (only the tensor's last segment may be ragged)",
                    col0 + w
                )));
            }
        }
        let mut cards: [Vec<Part>; 2] = Default::default();
        let made = (|| -> Result<(), TtError> {
            for c in 0..2 {
                let mut moves = Vec::new();
                let mut at = 0;
                for &(col0, w) in &dealt[c] {
                    moves.push(BlockMove {
                        from: [0, col0],
                        to: [0, at],
                        extent: [rows, w],
                        transposed: false,
                    });
                    cards[c].push(Part {
                        id: BufferId::MAX,
                        col0,
                        cols: w,
                    });
                    at += w;
                }
                if moves.is_empty() {
                    continue;
                }
                let (pid, _) =
                    self.bufs[c].copy_blocks(self.mesh.card(c), ids[c], &moves, [rows, at])?;
                cards[c].iter_mut().for_each(|part| part.id = pid);
                // The negative control: card 1's first part doubled, a power of two, which every
                // stored format keeps (`probe_perturb_next_split`).
                if perturb && c == 1 {
                    let s = self.mesh.card(1);
                    let (scaled, _) =
                        self.bufs[1].eltwise(s, tt_kernels::kind::MUL_SCALAR, 2.0, ids[1], None)?;
                    let (src, dst) = (self.bufs[1].operand(scaled)?, self.bufs[1].operand(pid)?);
                    let r = s.copy_blocks_partial(&src, &moves[..1], [rows, at], Some(&dst));
                    self.bufs[1].free(self.mesh.card(1), scaled);
                    r.map_err(TtError::from)?;
                }
            }
            Ok(())
        })();
        // Failed, the parts go and the tensor stays as it was; made, the parts replace it.
        for c in 0..2 {
            let gone = match (&made, cards[c].first()) {
                (Ok(()), _) => ids[c],
                (Err(_), Some(part)) => part.id,
                (Err(_), None) => continue,
            };
            self.bufs[c].free(self.mesh.card(c), gone);
        }
        made?;
        self.placed
            .insert(id, Placed::Parts(Parts { rows, cols, cards }));
        Ok(())
    }

    /// `id`'s rows dealt over the cards (the Megatron layout): card 0 its rows
    /// `0..h`, card 1 `h..K` ([`row_split`] of `segments`), each a tensor of its own copied out of
    /// its replicated buffer, which is freed. A weight one card would hold all of stays
    /// replicated. `perturb`: [`probe_perturb_next_split`]'s control (card 1's rows doubled).
    pub(super) fn place_rows(
        &mut self,
        id: BufferId,
        segments: &[(usize, usize)],
        perturb: bool,
    ) -> Result<(), TtError> {
        self.gather(id)?;
        let ids = match self.placed.get(&id) {
            Some(Placed::Rep(ids)) => *ids,
            Some(_) => {
                return Err(TtError::Device(format!(
                    "tensor parallelism: buffer {id} is split already"
                )))
            }
            None => return Err(TtError::Device(format!("no device buffer {id}"))),
        };
        let [rows, cols] = {
            let t = self.bufs[0].operand(ids[0])?;
            [t.rows, t.cols]
        };
        if segments.iter().map(|s| s.0).sum::<usize>() != rows {
            return Err(TtError::Device(format!(
                "tensor parallelism: segments {segments:?} do not make the weight's {rows} rows"
            )));
        }
        let Some(h) = row_split(segments)? else {
            return Ok(());
        };
        let k = [(0, h), (h, rows - h)];
        let mut parts = [BufferId::MAX; 2];
        let made = (|| -> Result<(), TtError> {
            for c in 0..2 {
                let (k0, kc) = k[c];
                let moves = [BlockMove {
                    from: [k0, 0],
                    to: [0, 0],
                    extent: [kc, cols],
                    transposed: false,
                }];
                let (pid, _) =
                    self.bufs[c].copy_blocks(self.mesh.card(c), ids[c], &moves, [kc, cols])?;
                parts[c] = pid;
                if perturb && c == 1 {
                    let s = self.mesh.card(1);
                    let (scaled, _) =
                        self.bufs[1].eltwise(s, tt_kernels::kind::MUL_SCALAR, 2.0, pid, None)?;
                    self.bufs[1].free(self.mesh.card(1), pid);
                    parts[1] = scaled;
                }
            }
            Ok(())
        })();
        // Failed, the parts go and the weight stays as it was; made, the parts replace it.
        for c in 0..2 {
            let gone = if made.is_err() { parts[c] } else { ids[c] };
            self.bufs[c].free(self.mesh.card(c), gone);
        }
        made?;
        self.placed.insert(
            id,
            Placed::RowParts(RowParts {
                rows,
                cols,
                k,
                ids: parts,
            }),
        );
        Ok(())
    }
}

/// Deal `weight` (a `[K, N]` linear weight, as Burn's `Linear` keeps it) over a tensor-parallel
/// device's cards along `dim` (1, its columns: the outputs), `segments` the widths of the matrices
/// fused side by side in it (`[q, k, v]`; `[gate, up]`; `[N]` for one), each split on its own,
/// in whole tile columns (`docs/guide/multi-card.md`): what a model's loader calls on
/// each projection, the same call for any model. On one card it does nothing. A weight that is
/// not a plain device or host matrix (a view, a transposed one) is refused by name.
///
/// `dim` 0 names a **row-parallel** projection (`o`, `down`), `segments` its `K` in
/// one segment, split where its `A`'s producer deals its columns: two cards deal its rows (the
/// Megatron layout), and one card holds it whole, or as two `K` halves under
/// `TT_ROW_PARALLEL=halves` ([`set_row_parallel_halves`], the two cards' oracle).
pub fn place_split<B: burn_backend::Backend>(
    weight: &burn_tensor::Tensor<B, 2>,
    dim: usize,
    segments: &[usize],
) -> Result<(), TtError> {
    let units: Vec<(usize, usize)> = segments.iter().map(|&w| (w, 32)).collect();
    place_split_units(weight, dim, &units)
}

/// [`place_split`] with each segment dealt in whole `units` (`(width, unit)`): a projection whose
/// outputs are heads (`q` by a key/value head's query heads, `groups head_dim`; `k` and `v` by
/// `head_dim`), so each card holds whole heads and attention runs by head with no exchange
/// Each unit is whole tile columns (a multiple of 32); others are refused by name.
pub fn place_split_units<B: burn_backend::Backend>(
    weight: &burn_tensor::Tensor<B, 2>,
    dim: usize,
    segments: &[(usize, usize)],
) -> Result<(), TtError> {
    let Some(t) = primitive(weight)? else {
        return Ok(());
    };
    if t.is_view() || t.is_transposed() {
        return Err(TtError::unsupported(
            "tensor parallelism: a weight split over the cards must be a plain matrix, not a view",
        ));
    }
    let d = t.to_dram();
    crate::server::place_split(t.device, d.buffer.id, dim, segments.to_vec())
}

/// How many cards `tensor`'s device computes on as one device: 2 on a tensor-parallel device
/// (`Topology::TensorParallel`), else 1 (another backend's tensor too).
pub fn cards_of<B: burn_backend::Backend, const D: usize>(
    tensor: &burn_tensor::Tensor<B, D>,
) -> usize {
    match primitive(tensor) {
        Ok(Some(t)) => crate::server::cards(t.device),
        _ => 1,
    }
}

/// The extent of a `[rows, cols]` expert matrix dealt by expert along `dim`, checked: an even
/// count of experts laid out as two halves each closed by a zero block, each block whole tiles.
pub(super) fn expert_extent(
    [rows, cols]: [usize; 2],
    dim: usize,
    experts: usize,
) -> Result<usize, TtError> {
    let extent = match dim {
        0 => rows,
        1 => cols,
        _ => {
            return Err(TtError::unsupported(format!(
                "tensor parallelism: experts dealt along dimension {dim} (their row blocks, \
                 0, or their column blocks, 1)"
            )))
        }
    };
    let blocks = experts + 2;
    if experts == 0 || experts % 2 != 0 || extent % blocks != 0 || (extent / blocks) % 32 != 0 {
        return Err(TtError::unsupported(format!(
            "tensor parallelism: {experts} experts dealt by expert over {extent} along \
             dimension {dim} (an even count, laid out as two halves each closed by a zero \
             block, `[E0..h, Z, Eh..2h, Z]`, each block whole tiles)"
        )));
    }
    Ok(extent)
}

/// Place a mixture-of-experts layer's expert matrix `weight` by expert over a tensor-parallel
/// device's cards (`docs/guide/multi-card.md`): `experts` experts of equal
/// width along `dim` (1: `gate`/`up`, `[hidden, (experts + 2) ff]`; 0: `down`,
/// `[(experts + 2) ff, hidden]`), laid out as two halves each closed by a zero block,
/// `[E0..h, Z, Eh..2h, Z]` (`h = experts / 2`). Each card then holds its half, and a routed
/// product (`crate::matmul_routed`) runs each card over its own experts, an id it does not hold
/// reading its zero block; `down`'s two cards' results are the halves of one sum, card 0's
/// first. Any other reader is refused by name. On one card it does nothing.
pub fn place_experts<B: burn_backend::Backend>(
    weight: &burn_tensor::Tensor<B, 2>,
    dim: usize,
    experts: usize,
) -> Result<(), TtError> {
    let Some(t) = primitive(weight)? else {
        return Ok(());
    };
    if t.is_view() || t.is_transposed() {
        return Err(TtError::unsupported(
            "tensor parallelism: an expert matrix dealt by expert must be a plain matrix, not a view",
        ));
    }
    // Still only on the host: dealt as it goes up, each card sent only its half (packed, if it is
    // then stored in a block format), never the whole matrix to both.
    if t.deal_on_upload(dim, experts) {
        return Ok(());
    }
    let d = t.to_dram();
    crate::server::place_experts(t.device, d.buffer.id, dim, experts)
}

/// Place a model's state `tensor` (a position-major KV cache, `[.., positions, kv_heads
/// head_dim]`, its matrix `[positions, kv_heads head_dim]`) by heads over a tensor-parallel
/// device's cards: each card holds only its key/value heads' columns (`unit`, a head's
/// `head_dim`, a multiple of 32), a tensor of half the columns, so half the GDDR. The
/// state is then written and read by head (its row writes, decode attention, a prompt chunk's
/// batched products), each card its heads; any other reader is refused by name. A model-generic
/// call a cache makes when it is made; on one card it does nothing, and a single head stays whole
/// on both cards.
pub fn place_heads<B: burn_backend::Backend, const D: usize>(
    tensor: &burn_tensor::Tensor<B, D>,
    unit: usize,
) -> Result<(), TtError> {
    let Some(t) = primitive(tensor)? else {
        return Ok(());
    };
    if t.is_view() || t.is_transposed() {
        return Err(TtError::unsupported(
            "tensor parallelism: a state placed by heads must own its buffer, not be a view",
        ));
    }
    // Named in the report: on any device this is where a new cache's zeros go up.
    let _op = crate::report::enter("cache/place_heads", true);
    let d = t.to_dram();
    crate::server::place_heads(t.device, d.buffer.id, unit)
}

/// `tensor`'s burn-tt primitive, `None` on another backend.
fn primitive<B: burn_backend::Backend, const D: usize>(
    tensor: &burn_tensor::Tensor<B, D>,
) -> Result<Option<crate::TtTensor>, TtError> {
    use burn_tensor::TensorPrimitive;
    use std::any::{Any, TypeId};
    fn cast<F: 'static, X: 'static>(x: F) -> Option<X> {
        (Box::new(x) as Box<dyn Any>)
            .downcast::<X>()
            .ok()
            .map(|b| *b)
    }
    let quantized =
        || TtError::unsupported("tensor parallelism: a quantized tensor split over the cards");
    if TypeId::of::<B>() == TypeId::of::<crate::TtBackend>() {
        let w: burn_tensor::Tensor<crate::TtBackend, D> =
            cast(tensor.clone()).expect("checked above");
        return match w.into_primitive() {
            TensorPrimitive::Float(t) => Ok(Some(t)),
            TensorPrimitive::QFloat(_) => Err(quantized()),
        };
    }
    #[cfg(feature = "fusion")]
    if TypeId::of::<B>() == TypeId::of::<crate::Tt>() {
        let w: burn_tensor::Tensor<crate::Tt, D> = cast(tensor.clone()).expect("checked above");
        return match w.into_primitive() {
            TensorPrimitive::Float(t) => Ok(Some(crate::fusion::resolve_float_tensor(&t))),
            TensorPrimitive::QFloat(_) => Err(quantized()),
        };
    }
    Ok(None)
}
