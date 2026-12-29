//! Two cards joined by their Ethernet, each its own Burn device: [`crate::mesh_group`] of a pair,
//! its results in arrays.

pub use crate::mesh_group::{
    Begin, Ethernet, GroupConfig as PairConfig, GroupRun as PairRun,
    GroupStateTraces as PairStateTraces, GroupTrace as PairTrace, Slot,
};

use tt_kernels::session::TileChoice;

use crate::error::TtError;
use crate::mesh_group;
use crate::server::GenericTraceRun;
use crate::{TtDevice, TtTensor};

fn pair<X>(v: Vec<X>) -> [X; 2] {
    let Ok(two) = v.try_into() else {
        unreachable!("a pair's results are two")
    };
    two
}

/// [`mesh_group::attach_kmd`] of two cards.
pub fn attach_kmd(
    devices: [TtDevice; 2],
    tiles: TileChoice,
    config: PairConfig,
) -> Result<Vec<crate::AttachGuard>, TtError> {
    mesh_group::attach_kmd(&devices, tiles, config)
}

/// [`mesh_group::attach_with_opener`] of two cards.
pub fn attach_with_opener<O: crate::opener::CardOpener>(
    opener: O,
    devices: [TtDevice; 2],
    tiles: TileChoice,
    config: PairConfig,
) -> Result<Vec<crate::AttachGuard>, TtError> {
    mesh_group::attach_with_opener(opener, &devices, tiles, config)
}

/// The two cards' `parts` exchanged over their Ethernet: `[on parts[0]'s card (parts[1]), on
/// parts[1]'s card (parts[0])]`, bit for bit, F32 or BF16.
pub fn exchange(parts: [&TtTensor; 2]) -> Result<[TtTensor; 2], TtError> {
    let got = exchange_many(parts.map(std::slice::from_ref))?;
    Ok(got.map(|mut ts| ts.remove(0)))
}

/// [`exchange`] of several tensors each way in **one** exchange ([`mesh_group::all_gather`]).
pub fn exchange_many(parts: [&[TtTensor]; 2]) -> Result<[Vec<TtTensor>; 2], TtError> {
    let [mut on0, mut on1] = pair(mesh_group::all_gather(&parts)?);
    Ok([on0.swap_remove(1), on1.swap_remove(0)])
}

/// [`mesh_group::send_into`] of one card's tensors.
pub fn send_into(sent: &[TtTensor], into: &[TtTensor]) -> Result<(), TtError> {
    mesh_group::send_into(&[(sent, into)])
}

/// [`mesh_group::run_slot`] on two cards.
pub fn run_slot(
    devices: [TtDevice; 2],
    slots: [Option<Slot<'_>>; 2],
) -> Result<[Option<GenericTraceRun>; 2], TtError> {
    mesh_group::run_slot(&devices, slots).map(pair)
}
