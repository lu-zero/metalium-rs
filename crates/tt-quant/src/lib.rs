//! Offline post-training quantization into the block-float formats Blackhole's unpacker reads
//! (BFP8, BFP4, BFP2), and the accuracy each costs a model.
//!
//! What the hardware fixes, and what follows from it (`README.md`):
//!
//! - Sixteen consecutive **outputs** of one input channel share an exponent: a weight is stored
//!   `[inputs, outputs]` and a group is a face row. So the calibration Hessian, which is over the
//!   inputs, weighs a whole group alike, and scaling an input channel (SmoothQuant) scales a
//!   group and its error together.
//! - The packer keeps a BFP4 or BFP2 magnitude's top bits: it **truncates**. Values already on
//!   the format's grid pack exactly, so the rounding is ours to choose ([`grid`]).
//!
//! [`gptq`] chooses it against the calibration inputs' second moments, [`calibrate`] collects
//! those a layer at a time and [`moments`] keeps them, [`bank`] keeps every matrix in every format, and [`bench`] scores any
//! mix of them, [`solve`] picks one, and [`checkpoint`] writes it. [`refine`] quantizes a chosen mix
//! again, layer after layer, with [`equalize`] and [`tune`] as options.

pub mod bank;
pub mod bench;
pub mod calibrate;
pub mod card;
pub mod checkpoint;
pub mod equalize;
pub mod glimmer;
pub mod goal;
pub mod gptq;
pub mod grid;
pub mod linalg;
pub mod moments;
pub mod refine;
pub mod solve;
pub mod stages;
pub mod tune;
