//! The ops as the backend calls them, by kind: each names its result and queues the engine's op.

mod attention;
mod eltwise;
mod matmul;
mod moe;
mod reduce;
mod rows;
mod trace;
mod transfer;

pub(crate) use attention::*;
pub(crate) use eltwise::*;
pub(crate) use matmul::*;
pub(crate) use moe::*;
pub(crate) use reduce::*;
pub(crate) use rows::*;
pub(crate) use trace::*;
pub(crate) use transfer::*;
