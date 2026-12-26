//! The model ladder: pretrained models on burn-tt, checked against burn-flex.
//!
//! Dev-only (`xtask/src/ship.rs`): it depends on burn-flex as the host reference.

pub mod acceptance;
pub mod attention_sinks;
pub mod batched;
pub mod chosen_keys;
pub mod delta_bound;
pub mod fp8;
pub mod gemma4;
pub mod generate;
pub mod glimmer;
pub mod image_input;
pub mod inkling;
pub mod inkling_dspark;
pub mod kv_cache;
pub mod llama;
pub mod load;
pub mod moe;
pub mod moss_image;
pub mod nemochonk;
pub mod pipeline;
pub mod prefix_store;
pub mod prompt_sets;
pub mod quant;
pub mod qwen35;
pub mod qwen4;
pub mod resnet;
pub mod rope;
mod saved;
pub mod short_conv;
pub mod speculative;
pub mod vit;
