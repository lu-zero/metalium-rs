//! The network through the interpreter, against a host sort.

use super::network::{build, Mutation};
use super::*;
use crate::sfpu::interp::Vector;

/// Awkward words of both element types: signed zeros, subnormals, NaNs
/// of both signs and payloads, infinities, extremes, duplicates.
fn specials() -> Vec<u32> {
    vec![
        0x0000_0000,
        0x8000_0000,
        0x0000_0001,
        0x8000_0001,
        0x007f_ffff,
        0x807f_ffff,
        0x0080_0000,
        0x8080_0000,
        0x3f80_0000,
        0xbf80_0000,
        0x7f7f_ffff,
        0xff7f_ffff,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_0000,
        0xffc0_0000,
        0x7f80_0001,
        0xff80_0001,
        0x7fff_ffff,
        0xffff_ffff,
        0x7fc1_2345,
        0xffc5_4321,
        0x0000_0002,
        0xffff_fffe,
        0x8000_0000,
        0x3f80_0000,
        0x0000_0000,
        0x7fff_ffff,
        0xffff_ffff,
        0x4000_0000,
        0xc000_0000,
        0x0000_0001,
    ]
}

fn lcg(seed: &mut u64) -> u32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*seed >> 32) as u32
}

/// One problem per lane, `n` positions each.
fn columns(spec: &Spec, seed: u64) -> Vec<Vec<u32>> {
    let mut s = seed;
    let specials = specials();
    (0..32)
        .map(|lane| {
            (0..spec.n)
                .map(|e| match lane % 4 {
                    // Dense specials, with repeats.
                    0 => specials[(e * 7 + lane) % specials.len()],
                    // Few distinct values: ties everywhere.
                    1 => specials[(lcg(&mut s) % 4) as usize],
                    // Random words.
                    2 => lcg(&mut s),
                    _ => {
                        if spec.elem == Elem::I32 {
                            [i32::MIN as u32, 0, i32::MAX as u32, 1, -1i32 as u32]
                                [lcg(&mut s) as usize % 5]
                        } else {
                            [f32::NAN.to_bits(), 0.0f32.to_bits(), (-0.0f32).to_bits()]
                                [lcg(&mut s) as usize % 3]
                        }
                    }
                })
                .collect()
        })
        .collect()
}

/// GDDR as the schedule sees it: tiles of keys and of indices.
struct Gddr {
    keys: Vec<Vec<u32>>,
    indices: Vec<Vec<u32>>,
}

/// The schedule on the interpreter, pass by pass, as a job runs it.
fn simulate(
    spec: Spec,
    input: &[Vec<u32>],
    passes: &[Pass],
    mutate: impl Fn(usize, Kernel) -> Option<Mutation>,
) -> Gddr {
    let tiles = spec.tiles();
    let mut g = Gddr {
        keys: vec![vec![0xdead_beef; 1024]; tiles],
        indices: vec![vec![0xdead_beef; 1024]; tiles],
    };
    for (n, pass) in passes.iter().enumerate() {
        let kernel = pass.kernel();
        let (reads, _) = match *pass {
            Pass::Local { tile, .. } => (vec![(tile, input[tile].clone())], ()),
            _ => (vec![], ()),
        };
        let mut v = Vector::new();
        let put_keys: Vec<(usize, Vec<u32>)> = match *pass {
            Pass::Local { .. } => reads.iter().map(|(t, d)| (*t, d.clone())).collect(),
            Pass::Merge { tile, .. } => vec![(tile, g.keys[tile].clone())],
            Pass::Cross { lo, hi, .. } => {
                vec![(lo, g.keys[lo].clone()), (hi, g.keys[hi].clone())]
            }
        };
        let nkeys = put_keys.len();
        for (i, (_, d)) in put_keys.iter().enumerate() {
            v.put_tile(64 * i, d);
        }
        if spec.indices && !matches!(pass, Pass::Local { .. }) {
            match *pass {
                Pass::Merge { tile, .. } => v.put_tile(64 * nkeys, &g.indices[tile]),
                Pass::Cross { lo, hi, .. } => {
                    v.put_tile(64 * nkeys, &g.indices[lo]);
                    v.put_tile(64 * (nkeys + 1), &g.indices[hi]);
                }
                Pass::Local { .. } => unreachable!(),
            }
        }
        let ins = match mutate(n, kernel) {
            None => program(spec, kernel).unwrap(),
            Some(m) => build(spec, kernel, Some(m)).unwrap(),
        };
        v.run(&ins).unwrap();
        let outs: Vec<usize> = match *pass {
            Pass::Local { tile, .. } | Pass::Merge { tile, .. } => vec![tile],
            Pass::Cross { lo, hi, .. } => vec![lo, hi],
        };
        for (i, &t) in outs.iter().enumerate() {
            g.keys[t] = v.tile(64 * i);
            if spec.indices {
                g.indices[t] = v.tile(64 * (outs.len() + i));
            }
        }
    }
    g
}

/// The planes' tiles of `columns`, padding with junk.
fn plane_tiles(spec: &Spec, cols: &[Vec<u32>]) -> Vec<Vec<u32>> {
    let mut tiles = vec![vec![0xdead_beefu32; 1024]; spec.tiles()];
    for (lane, col) in cols.iter().enumerate() {
        for (e, &x) in col.iter().enumerate() {
            let [r, c] = plane_coord(lane, e);
            tiles[e / SLOTS][tt_isa::dm::face_index(r % 32, c % 32)] = x;
        }
    }
    tiles
}

fn check(spec: Spec, seed: u64, g: &Gddr, cols: &[Vec<u32>]) -> Result<(), String> {
    for (lane, col) in cols.iter().enumerate() {
        let (want_keys, want_idx) = reference(spec.elem, col, spec.descending);
        let at = |e: usize| {
            let [r, c] = plane_coord(lane, e);
            (e / SLOTS, tt_isa::dm::face_index(r % 32, c % 32))
        };
        let got_keys: Vec<u32> = (0..spec.n)
            .map(|e| {
                let (t, i) = at(e);
                g.keys[t][i]
            })
            .collect();
        if got_keys != want_keys {
            return Err(format!("{spec:?} seed {seed} lane {lane} keys"));
        }
        if spec.indices {
            let got_idx: Vec<u32> = (0..spec.n)
                .map(|e| {
                    let (t, i) = at(e);
                    g.indices[t][i]
                })
                .collect();
            if got_idx != want_idx {
                return Err(format!("{spec:?} seed {seed} lane {lane} indices"));
            }
        }
    }
    Ok(())
}

fn run_on_interpreter(spec: Spec, seed: u64) {
    run_schedule(spec, seed, &schedule(&spec), |_, _| None).unwrap();
}

fn run_schedule(
    spec: Spec,
    seed: u64,
    passes: &[Pass],
    mutate: impl Fn(usize, Kernel) -> Option<Mutation>,
) -> Result<(), String> {
    let cols = columns(&spec, seed);
    let input = plane_tiles(&spec, &cols);
    let g = simulate(spec, &input, passes, mutate);
    check(spec, seed, &g, &cols)
}

#[test]
fn plane_coordinates_are_a_bijection() {
    let mut seen = std::collections::HashSet::new();
    for q in 0..64 {
        for e in 0..64 {
            let at = plane_coord(q, e);
            assert!(seen.insert(at), "({q}, {e}) collides");
            assert_eq!(plane_element(at), (q, e));
        }
    }
    assert_eq!(seen.len(), 64 * 64);
    assert_eq!(plane_dims(64, 64), [64, 64]);
}

/// The schedule is the bitonic network: on 0/1 inputs of every length up
/// to four tiles it sorts, executing the passes' wire pairs by their
/// definitions (the independent check of `schedule`'s directions).
#[test]
fn the_schedule_is_a_sorting_network() {
    let spec = |n| Spec {
        elem: Elem::F32,
        n,
        descending: false,
        indices: true,
    };
    for n in [33, 64, 100, 128] {
        let s = spec(n);
        let tiles = s.tiles();
        let mut seed = 7u64;
        for _ in 0..300 {
            // A random 0/1 word per wire.
            let mut w: Vec<u32> = (0..tiles * SLOTS).map(|_| lcg(&mut seed) & 1).collect();
            for pass in schedule(&s) {
                match pass {
                    Pass::Local { tile, .. } => {
                        let flip = tiles > 1 && tile % 2 == 1;
                        let mut k = 2;
                        while k <= SLOTS {
                            let mut j = k / 2;
                            while j >= 1 {
                                for a in 0..SLOTS {
                                    let b = a ^ j;
                                    if b > a {
                                        let asc = (a & k == 0) != (flip && k == SLOTS);
                                        let (x, y) = (tile * SLOTS + a, tile * SLOTS + b);
                                        if (w[x] > w[y]) == asc {
                                            w.swap(x, y);
                                        }
                                    }
                                }
                                j /= 2;
                            }
                            k *= 2;
                        }
                    }
                    Pass::Cross { lo, hi, ascending } => {
                        for s in 0..SLOTS {
                            let (x, y) = (lo * SLOTS + s, hi * SLOTS + s);
                            if (w[x] > w[y]) == ascending {
                                w.swap(x, y);
                            }
                        }
                    }
                    Pass::Merge {
                        tile, ascending, ..
                    } => {
                        let mut j = SLOTS / 2;
                        while j >= 1 {
                            for a in 0..SLOTS {
                                let b = a ^ j;
                                if b > a {
                                    let (x, y) = (tile * SLOTS + a, tile * SLOTS + b);
                                    if (w[x] > w[y]) == ascending {
                                        w.swap(x, y);
                                    }
                                }
                            }
                            j /= 2;
                        }
                    }
                }
            }
            assert!(w.windows(2).all(|p| p[0] <= p[1]), "n={n}: {w:?}");
        }
    }
}

#[test]
fn f32_with_indices_matches_the_oracle() {
    for descending in [false, true] {
        for n in [1, 2, 5, 17, 31, 32, 33, 64, 70] {
            run_on_interpreter(
                Spec {
                    elem: Elem::F32,
                    n,
                    descending,
                    indices: true,
                },
                n as u64 + 100,
            );
        }
    }
}

#[test]
fn i32_with_indices_matches_the_oracle() {
    for descending in [false, true] {
        for n in [1, 3, 24, 32, 50, 128] {
            run_on_interpreter(
                Spec {
                    elem: Elem::I32,
                    n,
                    descending,
                    indices: true,
                },
                n as u64 + 200,
            );
        }
    }
}

#[test]
fn values_only_matches_the_oracle() {
    for elem in [Elem::F32, Elem::I32] {
        for descending in [false, true] {
            for n in [1, 9, 32, 33, 50, 64, 129] {
                run_on_interpreter(
                    Spec {
                        elem,
                        n,
                        descending,
                        indices: false,
                    },
                    n as u64 + 300,
                );
            }
        }
    }
}

#[test]
fn the_longest_axis_matches_the_oracle() {
    run_on_interpreter(
        Spec {
            elem: Elem::F32,
            n: MAX_AXIS,
            descending: true,
            indices: true,
        },
        1024,
    );
}

/// Negative controls, watched to fail: a pass missing from the schedule,
/// a network missing an exchange, and one that does not break ties by
/// index, each disagree with the oracle somewhere.
#[test]
fn a_missing_pass_exchange_or_tie_break_is_caught() {
    for descending in [false, true] {
        let spec = Spec {
            elem: Elem::F32,
            n: 100,
            descending,
            indices: true,
        };
        let all = schedule(&spec);
        // Drop each kind of pass, first and last of its kind.
        for kind in ["local", "cross", "merge"] {
            let of_kind: Vec<usize> = all
                .iter()
                .enumerate()
                .filter(|(_, p)| {
                    matches!(
                        (kind, p),
                        ("local", Pass::Local { .. })
                            | ("cross", Pass::Cross { .. })
                            | ("merge", Pass::Merge { .. })
                    )
                })
                .map(|(i, _)| i)
                .collect();
            for &drop in [of_kind[0], of_kind[of_kind.len() - 1]].iter() {
                let passes: Vec<Pass> = all
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| i != drop)
                    .map(|(_, p)| *p)
                    .collect();
                let caught = (0..4)
                    .any(|seed| run_schedule(spec, 500 + seed, &passes, |_, _| None).is_err());
                assert!(caught, "dropping the {kind} pass {drop} went unnoticed");
            }
        }
        // One exchange fewer in a kernel, first and last.
        let single = Spec { n: 32, ..spec };
        // The exchanges of a tile's network: 1 + 2 + 3 + 4 + 5 stages of 16.
        let count = 15 * 16;
        for drop in [0, 1, count / 2, count - 16, count - 1] {
            let caught = (0..16).any(|seed| {
                run_schedule(single, 77 + seed, &schedule(&single), |_, _| {
                    Some(Mutation::DropExchange(drop))
                })
                .is_err()
            });
            assert!(
                caught,
                "dropping exchange {drop} went unnoticed ({descending})"
            );
        }
        let caught = (0..4).any(|seed| {
            run_schedule(single, 78 + seed, &schedule(&single), |_, _| {
                Some(Mutation::NoTieBreak)
            })
            .is_err()
        });
        assert!(caught, "no tie break went unnoticed ({descending})");
    }
    // Control of the control: the unmutated schedule passes the same input.
    let spec = Spec {
        elem: Elem::F32,
        n: 32,
        descending: false,
        indices: true,
    };
    run_schedule(spec, 78, &schedule(&spec), |_, _| None).unwrap();
}

#[test]
fn lengths_past_the_bound_are_refused_by_name() {
    let e = Spec {
        elem: Elem::F32,
        n: MAX_AXIS + 1,
        descending: false,
        indices: true,
    }
    .check()
    .unwrap_err();
    assert!(
        e.to_string().contains("1025") && e.to_string().contains("1024"),
        "{e}"
    );
    let e = Spec {
        elem: Elem::Bool,
        n: 4,
        descending: false,
        indices: false,
    }
    .check()
    .unwrap_err();
    assert!(e.to_string().contains("Bool"), "{e}");
}

#[test]
fn every_program_fits_a_slot() {
    for indices in [true, false] {
        for elem in [Elem::F32, Elem::I32] {
            let spec = Spec {
                elem,
                n: MAX_AXIS,
                descending: true,
                indices,
            };
            for kernel in [
                Kernel::Local {
                    tile: 31,
                    last: true,
                },
                Kernel::Cross { ascending: false },
                Kernel::Merge {
                    ascending: false,
                    last: true,
                },
            ] {
                let p = program(spec, kernel).unwrap();
                eprintln!("{elem:?} indices={indices} {kernel:?}: {} words", p.len());
            }
        }
    }
}
