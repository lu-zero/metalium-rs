//! What the card computes, step by step on the host's interpreter: for gates.

use super::exp::{exp_code, ExpOn};
use super::*;
use crate::kind;
use crate::sfpu::interp::Vector;
use crate::sfpu::ops::{code_for_rows, Broadcast};

/// Whole tiles through `run`, padded with ones.
fn tiles(n: usize, mut run: impl FnMut(std::ops::Range<usize>, usize) -> Vec<u32>) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    for at in (0..n).step_by(1024) {
        let here = at..(at + 1024).min(n);
        let len = here.len();
        out.extend(run(here, 1024)[..len].iter().map(|&b| f32::from_bits(b)));
    }
    out
}

fn tile(x: &[f32], len: usize) -> Vec<u32> {
    let mut t: Vec<u32> = x.iter().map(|v| v.to_bits()).collect();
    t.resize(len, 1.0f32.to_bits());
    t
}

/// `e^(x scale)` of each datum ([`exp_code`]).
pub fn exp(x: &[f32], scale: f32) -> Vec<f32> {
    let code = exp_code(scale, ExpOn::Math).expand();
    tiles(x.len(), |at, len| {
        let mut v = Vector::new();
        v.put_tile(0, &tile(&x[at], len));
        v.run(&code).unwrap_or_else(|e| panic!("exp: {e}"));
        v.tile(0).to_vec()
    })
}

fn binary(kind: u32, a: &[f32], b: &[f32]) -> Vec<f32> {
    assert_eq!(a.len(), b.len());
    let (_, code) = code_for_rows(kind, [0.0; 2], Broadcast::None, 32).unwrap();
    let code = code.expand();
    tiles(a.len(), |at, len| {
        let mut v = Vector::new();
        v.put_tile(sk::A_ROW as usize, &tile(&a[at.clone()], len));
        v.put_tile(sk::B_ROW as usize, &tile(&b[at], len));
        v.run(&code).unwrap_or_else(|e| panic!("{kind:#x}: {e}"));
        v.tile(sk::OUT_ROW as usize).to_vec()
    })
}

pub fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    binary(kind::ADD, a, b)
}

pub fn divide(a: &[f32], b: &[f32]) -> Vec<f32> {
    binary(kind_sfpu::DIV, a, b)
}
