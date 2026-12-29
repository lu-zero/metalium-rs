//! Exchanges and jobs over a group's tensors: the all-gather, sends into place, a slot of several
//! cards, and the all-reduce's transport.

use std::sync::Arc;

use burn_backend::{DType, TensorMetadata};

use super::trace::engine_ids;
use super::{cards_of, not_a_group, EngineSend, SlotJob};
use crate::error::TtError;
use crate::server::{self, BufferId, GenericTraceRun, InputPayload};
use crate::{TtDevice, TtTensor};

/// `t`'s buffer as a plain matrix it owns: a transposed or row view copied first (by a
/// multiply by one, which flushes a subnormal as every fold's add does anyway).
fn plain(t: &TtTensor) -> TtTensor {
    let d = t.to_dram();
    if d.transposed || d.buffer.parent.is_some() {
        use burn_backend::ops::FloatTensorOps;
        <crate::TtBackend as FloatTensorOps<crate::TtBackend>>::float_mul_scalar(
            t.clone(),
            burn_backend::Scalar::Float(1.0),
        )
    } else {
        t.clone()
    }
}

/// A tensor on `device` naming the caller's buffer `id` of `like`'s shape and dtype.
fn adopt(id: BufferId, like: &TtTensor, device: TtDevice) -> TtTensor {
    let d = like.to_dram();
    let (rows, cols) = (d.buffer.rows, d.buffer.cols);
    TtTensor::on_device(
        crate::tensor::DramRef {
            buffer: Arc::new(crate::tensor::Buffer {
                id,
                device,
                rows,
                cols,
                parent: None,
                storage: d.buffer.storage,
                plain: Default::default(),
            }),
            transposed: false,
            generation: 0,
        },
        like.shape(),
        like.dtype(),
        device,
    )
}

/// Each card's tensors on the others, over their Ethernet: `parts[i]`, all on one card, and
/// `[i][j]` of what is returned `parts[j]` on `parts[i]`'s card, in order and bit for bit, F32 or
/// BF16; its own where `i == j`. The cards are of one mesh, in an order in which each is a
/// neighbour of the one before, and all their tensors go in as few exchanges as bring them there
/// ([`Mesh::all_gather`]): a step's gradients cost one exchange's fixed cost, not one a gradient.
pub fn all_gather(parts: &[&[TtTensor]]) -> Result<Vec<Vec<Vec<TtTensor>>>, TtError> {
    let devices = parts.iter().map(|ps| ps.first().map(|t| t.device));
    let Some(devices) = devices.collect::<Option<Vec<_>>>() else {
        return Err(TtError::Device(
            "an Ethernet exchange sends at least one tensor from each card".into(),
        ));
    };
    let (members, mesh) = cards_of(&devices, "an Ethernet exchange")?;
    for (ps, device) in parts.iter().zip(&devices) {
        for p in *ps {
            if p.device != *device {
                return Err(TtError::Device(format!(
                    "{device}'s list holds a tensor on {}",
                    p.device
                )));
            }
            if !matches!(p.dtype(), DType::F32 | DType::BF16) || !p.is_storable() {
                return Err(TtError::unsupported(format!(
                    "an Ethernet exchange of {:?}: F32 and BF16 tensors only",
                    p.dtype()
                )));
            }
        }
    }
    let sent: Vec<Vec<TtTensor>> = parts
        .iter()
        .map(|ps| ps.iter().map(plain).collect())
        .collect();
    // The engines' numbers: each card's job runs after every op queued on it before, so the
    // exchange, queued next on card 0, follows them all.
    let ids = devices.iter().zip(&sent).map(|(&d, ts)| engine_ids(d, ts));
    let ids = ids.collect::<Result<Vec<_>, _>>()?;
    let made = server::try_run(mesh[0], move |e, _| {
        let group = e.mesh_group().ok_or_else(not_a_group)?;
        group.all_gather(&members, ids)
    })??;
    let mut out = Vec::with_capacity(sent.len());
    for (i, (made, &device)) in made.into_iter().zip(&devices).enumerate() {
        let likes = sent.iter().zip(&made);
        let likes: Vec<&TtTensor> = likes
            .flat_map(|(ts, ids)| ts.iter().take(ids.len()))
            .collect();
        let dims = likes.iter().map(|t| {
            let d = t.to_dram();
            [d.buffer.rows, d.buffer.cols]
        });
        let dims: Vec<_> = dims.collect();
        let ids: Vec<BufferId> = made.into_iter().flatten().collect();
        let named = server::try_run(device, move |_, names| {
            let each = ids.into_iter().zip(dims).map(|(made, dims)| {
                let id = server::name_buffer(dims);
                names.bind(id, made);
                id
            });
            each.collect::<Vec<_>>()
        })?;
        let each = named.into_iter().zip(likes);
        let mut got = each.map(|(id, like)| adopt(id, like, device));
        let of = sent.iter().enumerate().map(|(j, ts)| match i == j {
            true => parts[j].to_vec(),
            false => got.by_ref().take(ts.len()).collect(),
        });
        out.push(of.collect());
    }
    Ok(out)
}

/// Each pair of `sends` copied bit for bit, the first's tensors, all of one card, into as many of a
/// neighbouring card, each of its source's shape: a pipeline stage's results handed to the next.
/// They go in one exchange, at most one of `sends` from a card to the same other. Nothing
/// is allocated. It runs after each card's earlier ops and
/// is over when this returns, so a replay may overwrite the sources next. Both sides own their
/// buffers, in F32.
///
/// A tensor written into that was made from host values still reads back those values; what the card
/// holds is [`TtTensor::download_device`]'s.
pub fn send_into(sends: &[(&[TtTensor], &[TtTensor])]) -> Result<(), TtError> {
    let mut devices = Vec::with_capacity(2 * sends.len());
    for (sent, into) in sends {
        let (Some(src), Some(dst)) = (sent.first(), into.first()) else {
            return Err(TtError::Device(
                "a send between cards takes at least one tensor".into(),
            ));
        };
        if src.device == dst.device || sent.len() != into.len() {
            return Err(TtError::Device(format!(
                "a send of {} tensors from {} into {} on {}",
                sent.len(),
                src.device,
                into.len(),
                dst.device
            )));
        }
        devices.extend([src.device, dst.device]);
        for (device, ts) in [(src.device, sent), (dst.device, into)] {
            for t in *ts {
                let owned = t.is_storable() && {
                    let d = t.to_dram();
                    !d.transposed && d.buffer.parent.is_none()
                };
                if t.device != device || t.dtype() != DType::F32 || !owned {
                    return Err(TtError::unsupported(format!(
                        "a send between cards of a {:?} tensor on {}: both sides are F32 tensors \
                         that own their buffers, each side on one card",
                        t.dtype(),
                        t.device
                    )));
                }
            }
        }
    }
    if sends.is_empty() {
        return Ok(());
    }
    let (cards, mesh) = cards_of(&devices, "a send between cards")?;
    let mut engine_sends: Vec<EngineSend> = Vec::with_capacity(sends.len());
    for ((sent, into), ends) in sends.iter().zip(cards.chunks_exact(2)) {
        for t in *into {
            server::written_in_place(t.to_dram().buffer.id);
        }
        let sources = engine_ids(sent[0].device, sent)?;
        let lands = engine_ids(into[0].device, into)?;
        engine_sends.push((ends[0], ends[1], sources, lands));
    }
    server::try_run(mesh[0], move |e, _| {
        let group = e.mesh_group().ok_or_else(not_a_group)?;
        group.send_into(engine_sends)
    })?
}

/// What one card runs in a slot of a layer pipeline ([`run_slot`]).
pub struct Slot<'a> {
    pub trace: &'a crate::TracedInference,
    /// One a trace input, in order: `None` leaves what the buffer holds, as [`send_into`] wrote it.
    pub inputs: Vec<Option<InputPayload>>,
    /// The outputs read back, as `TracedInference::run_outputs` names them.
    pub outputs: &'a [usize],
}

/// Replay one trace on each card of `devices`, cards of one mesh, at once, or on some of them:
/// `slots[i]` a trace captured on `devices[i]` alone. One job for them all, so they start together.
/// Returns when all are done.
pub fn run_slot<'a>(
    devices: &[TtDevice],
    slots: impl IntoIterator<Item = Option<Slot<'a>>>,
) -> Result<Vec<Option<GenericTraceRun>>, TtError> {
    let mut slots: Vec<_> = slots.into_iter().collect();
    if let (&[device], [slot]) = (devices, &mut slots[..]) {
        // A card alone is in no mesh.
        let Some(slot) = slot.take() else {
            return Ok(vec![None]);
        };
        let (trace, inputs, outputs) = slot.trace.on(device, slot.inputs, slot.outputs)?;
        return server::run_generic_trace(device, trace, inputs, outputs).map(|r| vec![Some(r)]);
    }
    let (cards, mesh) = cards_of(devices, "a slot")?;
    let mut jobs: Vec<Option<SlotJob>> = Vec::new();
    jobs.resize_with(mesh.len(), || None);
    if slots.len() != devices.len() || (1..cards.len()).any(|i| cards[..i].contains(&cards[i])) {
        return Err(TtError::Device(format!(
            "a slot of {} traces on cards {devices:?}: one a card, each card once",
            slots.len()
        )));
    }
    for ((slot, &device), &card) in slots.into_iter().zip(devices).zip(&cards) {
        let Some(slot) = slot else { continue };
        let (trace, inputs, outputs) = slot.trace.on(device, slot.inputs, slot.outputs)?;
        jobs[card] = server::try_run(device, move |_, ids| {
            ids.healthy()?;
            Ok::<_, TtError>(Some(SlotJob {
                trace,
                inputs: inputs
                    .into_iter()
                    .map(|(b, p)| ids.get(b).map(|b| (b, p)))
                    .collect::<Result<_, _>>()?,
                outputs: outputs
                    .into_iter()
                    .map(|(b, k)| ids.get(b).map(|b| (b, k)))
                    .collect::<Result<_, _>>()?,
            }))
        })??;
    }
    let mut runs = server::try_run(mesh[0], move |e, _| {
        e.mesh_group().ok_or_else(not_a_group)?.run_slot(jobs)
    })??;
    Ok(cards.into_iter().map(|c| runs[c].take()).collect())
}

/// The all-gather over a mesh's Ethernet ([`all_gather`]): every part on every rank's card as its
/// stored tiles, no host copy. The ranks are cards of one mesh, each a neighbour of the one before.
#[derive(Clone, Copy, Debug, Default)]
pub struct Ethernet;

impl crate::distributed::Transport for Ethernet {
    fn name(&self) -> &'static str {
        "Ethernet"
    }

    fn all_gather(&self, parts: &[TtTensor]) -> Result<Vec<Vec<TtTensor>>, TtError> {
        let mut one = self.all_gather_many(&[parts.to_vec()])?;
        Ok(one.remove(0))
    }

    /// Every group's parts together ([`all_gather`]).
    fn all_gather_many(
        &self,
        groups: &[Vec<TtTensor>],
    ) -> Result<Vec<Vec<Vec<TtTensor>>>, TtError> {
        let Some(first) = groups.first() else {
            return Ok(Vec::new());
        };
        let alike = |g: &Vec<TtTensor>| {
            g.len() == first.len() && g.iter().zip(first).all(|(a, b)| a.device == b.device)
        };
        if !groups.iter().all(alike) {
            return Err(TtError::Device(
                "a bucketed all-gather's groups share their cards, rank for rank".into(),
            ));
        }
        let of = |r: usize| groups.iter().map(|g| g[r].clone()).collect();
        let ranks: Vec<Vec<TtTensor>> = (0..first.len()).map(of).collect();
        let ranks: Vec<&[TtTensor]> = ranks.iter().map(Vec::as_slice).collect();
        let got = all_gather(&ranks)?;
        // `got[d][r][g]`: group `g`'s rank `r` part on rank `d`'s card. Wanted by group first.
        let on = |g: usize| {
            let on = got
                .iter()
                .map(|on| on.iter().map(|r| r[g].clone()).collect());
            on.collect()
        };
        Ok((0..groups.len()).map(on).collect())
    }
}
