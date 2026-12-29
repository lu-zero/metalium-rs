use super::raw_kernels::{build_raw_kernels, decay_masks_code, prep_g_beta_code, G_SCAN_ROW};
use super::*;
use crate::sfpu::interp::Vector;

fn to_tile(vals: &[f32; 1024]) -> Vec<u32> {
    let mut t = vec![0u32; 1024];
    for r in 0..32 {
        for c in 0..32 {
            let face = (r / 16) * 2 + (c / 16);
            t[face * 256 + (r % 16) * 16 + (c % 16)] = vals[r * 32 + c].to_bits();
        }
    }
    t
}

fn from_tile(t: &[u32]) -> [f32; 1024] {
    let mut v = [0f32; 1024];
    for r in 0..32 {
        for c in 0..32 {
            let face = (r / 16) * 2 + (c / 16);
            v[r * 32 + c] = f32::from_bits(t[face * 256 + (r % 16) * 16 + (c % 16)]);
        }
    }
    v
}

#[test]
fn prep_g_beta_and_decay_masks_match_host_formula() {
    let mut g_in = [0f32; 1024];
    let mut b_in = [0f32; 1024];
    for r in 0..32 {
        for c in 0..32 {
            let s = ((r * 37 + c * 17) as f32) * 0.013;
            g_in[r * 32 + c] = -0.02 - (s.sin().abs() * 0.08);
            b_in[r * 32 + c] = 0.05 + (s.cos().abs() * 0.9);
        }
    }
    for col in [0u32, 1, 7, 15, 16, 23, 31] {
        let mut m = Vector::new();
        m.put_tile(sk::A_ROW as usize, &to_tile(&g_in));
        m.put_tile(sk::B_ROW as usize, &to_tile(&b_in));
        m.run(&prep_g_beta_code(col, false).expand()).unwrap();
        let got_beta = from_tile(&m.tile(sk::B_ROW as usize));
        let got_scan = from_tile(&m.tile(G_SCAN_ROW as usize));
        let got_grow = from_tile(&m.tile(sk::OUT_ROW as usize));
        let got_gamma = from_tile(&m.tile(sk::C_ROW as usize));
        let got_tail = from_tile(&m.tile(sk::SPILL_ROW as usize));

        let mut big_g = [0f32; 32];
        let mut acc = 0.0f32;
        for r in 0..32 {
            acc += g_in[r * 32 + col as usize];
            big_g[r] = acc;
        }
        for r in 0..32 {
            for c in 0..32 {
                let i = r * 32 + c;
                assert_eq!(
                    got_beta[i].to_bits(),
                    b_in[r * 32 + col as usize].to_bits(),
                    "col {col} beta[{r},{c}]"
                );
                assert!(
                    (got_scan[i] - big_g[r]).abs() <= 1e-6 * (1.0 + big_g[r].abs()),
                    "col {col} scan[{r},{c}]: {} vs {}",
                    got_scan[i],
                    big_g[r]
                );
                assert!(
                    (got_grow[i] - big_g[r].exp()).abs() <= 1e-6 * (1.0 + big_g[r].exp()),
                    "col {col} grow[{r},{c}]"
                );
                assert!(
                    (got_gamma[i] - big_g[31].exp()).abs() <= 1e-6 * (1.0 + big_g[31].exp()),
                    "col {col} gamma[{r},{c}]"
                );
                let want_tail = (big_g[31] - big_g[r]).exp();
                assert!(
                    (got_tail[i] - want_tail).abs() <= 1e-6 * (1.0 + want_tail.abs()),
                    "col {col} tail[{r},{c}]"
                );
            }
        }

        if col == 7 {
            let mut m2 = Vector::new();
            m2.put_tile(sk::A_ROW as usize, &m.tile(G_SCAN_ROW as usize));
            m2.run(&decay_masks_code(false).expand()).unwrap();
            let got_strict = from_tile(&m2.tile(sk::OUT_ROW as usize));
            let got_lower = from_tile(&m2.tile(sk::C_ROW as usize));
            for r in 0..32 {
                for c in 0..32 {
                    let i = r * 32 + c;
                    let e = (big_g[r] - big_g[c]).exp();
                    if r > c {
                        assert!(
                            (got_strict[i] - e).abs() <= 1e-6 * (1.0 + e),
                            "strict[{r},{c}]: {} vs {e}",
                            got_strict[i]
                        );
                    } else {
                        assert_eq!(got_strict[i].to_bits(), 0, "strict[{r},{c}] must be +0");
                    }
                    if r >= c {
                        assert!(
                            (got_lower[i] - e).abs() <= 1e-6 * (1.0 + e),
                            "lower[{r},{c}]: {} vs {e}",
                            got_lower[i]
                        );
                    } else {
                        assert_eq!(got_lower[i].to_bits(), 0, "lower[{r},{c}] must be +0");
                    }
                }
            }
        }
    }
}

#[test]
fn raw_kernel_roles_fit_program_cache() {
    let steps = build_raw_kernels([4, 2], 7, SrcRoute::Tf32FromFp32, Fidelity::HiFi4)
        .expect("build_raw_kernels [4, 2]");
    for (si, step) in steps.iter().enumerate() {
        if let Step::Kernel { roles, .. } = step {
            for (ti, role) in roles.iter().enumerate() {
                if !role.is_empty() {
                    assert!(
                        crate::program_cache::admitted(role.len()),
                        "raw kernel step {si} role {ti} has {} words, exceeds program cache half",
                        role.len()
                    );
                }
            }
        }
    }
}
