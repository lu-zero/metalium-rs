//! Host-side Tensix kernels, and the runner that executes them.
//!
//! A kernel is three instruction streams, one per Tensix thread, split the way
//! tt-metal's LLK splits them: thread 0 unpacks, thread 1 does the math, thread
//! 2 packs ([`runtime`]). The streams are built here from `tt_isa`'s encoders
//! ([`datapath`], [`matmul`]); the role firmware on each baby RISC-V pushes
//! them word for word and knows nothing about what they do.
//!
//! Everything in this crate was established one gate at a time in `tt-tests`
//! (`step8_eltwise`, `step9_matmul`, `step10_matmul_tile`) against ttsim and
//! both p150a cards, and moved here once it was the thing a caller -- a Burn
//! backend -- would need. The gates still run through it.
//!
//! The instruction builders `unwrap` their encoders: every operand is a
//! constant or checked before it gets there, so an encode failure is a bug in
//! this crate, not a condition a caller could handle. The runner, which talks
//! to a device, returns [`runtime::RunError`] instead.

pub use tt_layout::source;

pub mod adc_copy;
pub mod atomics;
pub mod attention;
pub mod attention_bounded;
pub mod barriers;
pub mod bf16;
pub mod bfp;
pub mod block_cache;
pub mod cache;
pub mod causal_conv;
pub mod channel;
pub mod chosen_attention;
pub mod code;
#[doc(hidden)]
pub mod codec;
pub mod datapath;
pub mod delta_blocks;
pub mod delta_rule;
pub mod dm;
pub mod fp16;
pub mod fpu;
pub mod graph;
pub mod grouped_filter;
pub mod hyper_fused;
pub mod index;
pub mod kind;
pub mod l1;
pub mod lease;
pub mod link;
pub mod loops;
pub mod matmul;
pub mod matrix_eltwise;
pub mod mesh;
pub mod mesh_trace;
pub mod moe_fused;
pub mod plan_store;
pub mod prng;
pub mod profile;
pub mod profile_mode;
pub mod program_cache;
pub mod residency;
pub mod route;
pub mod runtime;
pub mod sandwich;
mod scratch;
pub mod session;
pub mod sfpu;
pub mod shard;
pub mod shortlist;
pub mod softmax;
pub mod source_banks;
pub mod startup;
pub mod tensor;
pub mod tile_op;
pub mod trace;
pub mod trace_snapshot;
pub mod wide_top_k;

mod local_movement;

#[cfg(test)]
mod hazard_corpus;
