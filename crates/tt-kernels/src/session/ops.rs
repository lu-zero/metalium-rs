//! The GDDR ops a session runs, one module a family.

mod attention;
pub(super) mod batched;
mod conv_pool;
mod delta;
mod dense_rows;
pub(super) mod eltwise;
mod formats;
mod index;
mod matmul;
mod moe_hyper;
pub(super) mod movement;
mod norm;
mod padding;
mod reduce;
mod rope;
mod routed;
mod softmax;
mod top_k;
