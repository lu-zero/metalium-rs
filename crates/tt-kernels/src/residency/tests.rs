//! The planner on graphs made by hand and at random.

mod census;
mod delivery;
mod from_capture;

use super::*;

use super::fit::{near, repair, NEAR_OPS};
use super::planner::LeaveOut;

/// The recorded graphs in `TT_RESIDENCY_GRAPHS` (a directory of [`Graph::write_text`] files:
/// `TT_PROBE_RESIDENCY_GRAPHS` writes them), each planned as the session plans it, timed; and
/// what the plan is. Host only; `cargo test -p tt-kernels --release --lib bench_recorded --
/// --ignored --nocapture` (`docs/guide/l1-residency.md`).
#[test]
#[ignore = "a bench over recorded graphs: TT_RESIDENCY_GRAPHS=<dir>"]
fn bench_recorded_graphs() {
    let Some(dir) = std::env::var_os("TT_RESIDENCY_GRAPHS") else {
        return;
    };
    let mut paths: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "graph"))
        .collect();
    paths.sort();
    for path in paths {
        let f = std::io::BufReader::new(std::fs::File::open(&path).unwrap());
        let (g, budget, rows) = Graph::read_text(f).unwrap();
        // What a region of another size would plan (`TT_RESIDENCY_BUDGET=<bytes>`): the graph's
        // ops as recorded, so its layouts as they were at the recorded budget.
        let budget = std::env::var("TT_RESIDENCY_BUDGET")
            .ok()
            .map_or(budget, |b| b.parse().unwrap());
        let t0 = std::time::Instant::now();
        let plan = if std::env::var_os("TT_RESIDENCY_REFERENCE").is_some() {
            Plan::make_rows_reference(&g, budget, rows, |_, u| u.plain)
        } else {
            Plan::make_rows(&g, budget, rows, |_, u| u.plain)
        };
        let secs = t0.elapsed().as_secs_f64();
        let t1 = std::time::Instant::now();
        let checked = plan.check(&g);
        let check_secs = t1.elapsed().as_secs_f64();
        // The fit alone, before the put-back: what the references give.
        let fit = Plan::make_rows_timed(&g, budget, rows, |_, u| u.plain, false);
        if std::env::var_os("TT_RESIDENCY_CERTIFY").is_some() {
            let t2 = std::time::Instant::now();
            let old = Plan::make_rows_certified(&g, budget, rows, |_, u| u.plain);
            assert_same_plan(&fit, &old, &path.display().to_string());
            eprintln!(
                "BENCH {}: the certified reference's plan ({:.1} s)",
                path.display(),
                t2.elapsed().as_secs_f64()
            );
        }
        if std::env::var_os("TT_RESIDENCY_COMPARE").is_some() {
            let old = Plan::make_rows_reference(&g, budget, rows, |_, u| u.plain);
            assert_same_plan(&fit, &old, &path.display().to_string());
            eprintln!("BENCH {}: the reference's plan", path.display());
        }
        // Each tensor's decision, its bytes a unit and the ops that use it (`TT_RESIDENCY_PLACES=1`).
        if std::env::var_os("TT_RESIDENCY_PLACES").is_some() {
            for (t, p) in plan.place.iter().enumerate() {
                let x = &g.tensors[t];
                let ops: Vec<String> = x.uses.iter().map(|u| u.op.to_string()).collect();
                let what = match p {
                    Place::Resident { .. } if plan.held.contains_key(&t) => "Held".to_string(),
                    Place::Resident { .. } => "Resident".to_string(),
                    Place::Gddr(r) => format!("{r:?}"),
                };
                eprintln!(
                    "PLACE\t{t}\t{what}\t{}\t{:?}\t{}",
                    x.bytes_a_unit(),
                    x.gddr_bytes(),
                    ops.join(",")
                );
            }
        }
        let resident = plan.resident().count();
        eprintln!(
            "BENCH {}: {} ops, {} tensors, budget {budget}: planned in {secs:.3} s; region {}, \
             {resident} resident, {} dropped, gddr avoided {:?} (the fit alone {:?}), pinned {}, signature \
             {:#x}, check {:?} in {check_secs:.3} s",
            path.file_name().unwrap().to_string_lossy(),
            g.ops.len(),
            g.tensors.len(),
            plan.region,
            plan.dropped.len(),
            plan.gddr_avoided(&g),
            fit.gddr_avoided(&g),
            plan.pinned,
            plan.signature(&g),
            checked
        );
    }
}

/// Two plans are one: every field.
fn assert_same_plan(new: &Plan, old: &Plan, what: &str) {
    assert_eq!(new.place, old.place, "{what}: places");
    assert_eq!(new.region, old.region, "{what}: region");
    assert_eq!(new.budget, old.budget, "{what}: budget");
    assert_eq!(new.neediest, old.neediest, "{what}: neediest");
    assert_eq!(new.period, old.period, "{what}: period");
    assert_eq!(new.pinned, old.pinned, "{what}: pinned");
    assert_eq!(new.held, old.held, "{what}: held");
    assert_eq!(new.dropped, old.dropped, "{what}: dropped");
}

/// A random captured graph: `layers` repeats of a body of `body` ops (some repeats varied, so
/// a period is found or not), each op reading a few tensors made before it -- some long-lived
/// (a block state), some read on many units alike (a row), some read and written by one op,
/// some the capture's output -- and writing one new tensor of 1 to 8 tiles over 1 to 4 units.
fn random_graph(seed: u64, layers: usize, body: usize) -> Graph {
    let mut s = seed | 1;
    let mut next = move |n: u64| {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 33) % n.max(1)
    };
    // The body's shape, repeated: for op `j`, how far back each read reaches, and the shape
    // of what it writes.
    let template: Vec<(Vec<usize>, usize, usize, bool)> = (0..body)
        .map(|_| {
            let mut reads = Vec::new();
            for _ in 0..1 + next(3) {
                let reach = if next(6) == 0 { 40 } else { 4 };
                reads.push(1 + next(reach) as usize);
            }
            (
                reads,
                1 + next(8) as usize,
                1 + next(4) as usize,
                next(5) == 0,
            )
        })
        .collect();
    let mut tiles: Vec<usize> = vec![2];
    type Owned = (usize, usize, bool, Vec<u32>);
    let mut ops: Vec<(String, Vec<Owned>)> = vec![("head".into(), vec![(0, 0, true, vec![0, 1])])];
    for _ in 0..layers {
        let varied = next(4) == 0;
        for (j, (reads, n, units, alike)) in template.iter().enumerate() {
            let made = tiles.len();
            let mut acc = Vec::new();
            for &back in reads {
                let back = if varied && next(3) == 0 {
                    1 + next(6) as usize
                } else {
                    back
                };
                let t = made.saturating_sub(back);
                let have = tiles[t] as u32;
                for u in 0..*units {
                    let ts: Vec<u32> = if *alike {
                        (0..have).collect()
                    } else {
                        (0..have).filter(|x| *x as usize % units == u).collect()
                    };
                    if !ts.is_empty() {
                        acc.push((t, u, false, ts));
                    }
                }
            }
            // Now and then an op writes what it reads.
            if next(25) == 0 {
                let t = made - 1;
                acc.push((t, 0, true, vec![0]));
            }
            tiles.push(*n);
            for u in 0..*units {
                let ts: Vec<u32> = (0..*n as u32)
                    .filter(|x| *x as usize % units == u)
                    .collect();
                if !ts.is_empty() {
                    acc.push((made, u, true, ts));
                }
            }
            ops.push((format!("{}{}", j, if varied { "v" } else { "" }), acc));
        }
    }
    let last = tiles.len() - 1;
    ops.push(("tail".into(), vec![(last, 0, false, vec![0])]));
    let ops: Vec<(&str, Vec<Access>)> = ops
        .iter()
        .map(|(s, a)| {
            (
                s.as_str(),
                a.iter()
                    .map(|(t, u, w, ts)| (*t, *u, *w, ts.as_slice()))
                    .collect(),
            )
        })
        .collect();
    let ops: Vec<(&str, &[Access])> = ops.iter().map(|(s, a)| (*s, a.as_slice())).collect();
    let mut g = graph(&tiles, &ops);
    // Some tensors outlive the capture (its outputs), some go through a path the plan has not.
    for t in 0..g.tensors.len() {
        if next(30) == 0 {
            g.tensors[t].internal = false;
        }
        if next(40) == 0 {
            if let Some(u) = g.tensors[t].uses.last_mut() {
                u.plain = false;
            }
        }
    }
    g
}

/// The scaled planner gives the reference's plan, field for field, over random graphs, every
/// row delivery, and budgets from a slot to more than everything (the left-out classes' count
/// from all to none).
#[test]
fn the_planner_is_its_reference_plan_for_plan() {
    let mut planned = 0;
    for seed in 0..120u64 {
        let (layers, body) = (2 + seed as usize % 5, 3 + seed as usize % 9);
        let g = random_graph(seed * 7919 + 3, layers, body);
        let all: u64 = g.tensors.iter().map(|t| t.bytes_a_unit()).sum();
        for budget in [0, SLOT, 3 * SLOT, all / 7, all / 3, all / 2, all + SLOT] {
            for rows in [Rows::Gddr, Rows::Multicast, Rows::Held(2)] {
                let capable = |_: &Op, u: &Use| u.plain;
                let new = Plan::make_rows_timed(&g, budget, rows, capable, false);
                let old = Plan::make_rows_reference(&g, budget, rows, capable);
                let what = format!("seed {seed}, {layers}x{body}, budget {budget}, {rows:?}");
                assert_same_plan(&new, &old, &what);
                let certified = Plan::make_rows_certified(&g, budget, rows, capable);
                assert_same_plan(&certified, &old, &format!("{what}: certified"));
                if new.check(&g).is_ok() {
                    planned += 1;
                }
            }
        }
    }
    assert!(planned > 1000, "{planned} plans checked");
}

const SLOT: u64 = tt_isa::dm::TILE_SLOT;

/// `(tensor, unit, writes, tiles)`.
type Access<'a> = (usize, usize, bool, &'a [u32]);

/// A graph from ops given as `(signature, [(tensor, unit, writes, tiles)])`, each tensor
/// internal, of `tiles` tiles.
fn graph(tiles: &[usize], ops: &[(&str, &[Access])]) -> Graph {
    let mut tensors: Vec<Tensor> = tiles
        .iter()
        .map(|&n| Tensor {
            tiles: n,
            slot_bytes: SLOT,
            internal: true,
            agent: false,
            uses: Vec::new(),
        })
        .collect();
    let mut out = Vec::new();
    for (k, (sig, accesses)) in ops.iter().enumerate() {
        let mut uses: BTreeMap<usize, Use> = BTreeMap::new();
        let mut order = Vec::new();
        for &(t, unit, write, ts) in accesses.iter() {
            if !uses.contains_key(&t) {
                order.push(t);
            }
            let u = uses.entry(t).or_insert_with(|| Use {
                op: k,
                plain: true,
                ..Use::default()
            });
            let side = if write { &mut u.writes } else { &mut u.reads };
            side.entry(unit).or_default().extend(ts.iter().copied());
            u.bytes[usize::from(write)] += ts.len() as u64 * SLOT;
        }
        for (t, u) in uses {
            tensors[t].uses.push(u);
        }
        out.push(Op {
            label: "",
            what: "op",
            signature: sig.to_string(),
            l1_top: tt_isa::l1::DATA.base + 4096,
            l1_need: tt_isa::l1::DATA.base + 4096,
            tensors: order,
            external: [0, 0],
        });
    }
    Graph {
        ops: out,
        tensors,
        unattributed: 0,
    }
}

/// `layers` layers of a pre-norm block: `n = norm(x)`, `y = f(n)`, `h = add(x, y)`,
/// `m = g(h)`, `x' = add2(h, m)`. Layer `i`'s tensors are `5 i..5 i + 5` (`x`, `n`, `y`, `h`,
/// `m`), its `x` the head's for `i = 0`; the last `x'` is `5 layers`, which the tail reads.
fn residual(layers: usize) -> Graph {
    let tiles = vec![1; 5 * layers + 1];
    type Owned = (usize, usize, bool, Vec<u32>);
    let r = |t: usize| (t, 0, false, vec![0]);
    let w = |t: usize| (t, 0, true, vec![0]);
    let mut ops: Vec<(&str, Vec<Owned>)> = vec![("head", vec![w(0)])];
    for i in 0..layers {
        let [x, n, y, h, m, next] = std::array::from_fn(|k| 5 * i + k);
        ops.push(("norm", vec![r(x), w(n)]));
        ops.push(("f", vec![r(n), w(y)]));
        ops.push(("add", vec![r(x), r(y), w(h)]));
        ops.push(("g", vec![r(h), w(m)]));
        ops.push(("add2", vec![r(h), r(m), w(next)]));
    }
    ops.push(("tail", vec![r(5 * layers)]));
    let ops: Vec<(&str, Vec<Access>)> = ops
        .iter()
        .map(|(s, a)| {
            (
                *s,
                a.iter()
                    .map(|(t, u, w, ts)| (*t, *u, *w, ts.as_slice()))
                    .collect(),
            )
        })
        .collect();
    let ops: Vec<(&str, &[Access])> = ops.iter().map(|(s, a)| (*s, a.as_slice())).collect();
    graph(&tiles, &ops)
}

fn offset(p: &Plan, t: usize) -> u64 {
    match p.place[t] {
        Place::Resident { offset, .. } => offset,
        Place::Gddr(r) => panic!("tensor {t} in GDDR: {r:?}"),
    }
}

/// A tile slot, as the region aligns it.
const ONE: u64 = SLOT.div_ceil(ALIGN) * ALIGN;

#[test]
fn the_period_of_repeated_layers_is_found() {
    let g = residual(4);
    let sigs: Vec<&String> = g.ops.iter().map(|o| &o.signature).collect();
    let p = period(&sigs).expect("four layers repeat");
    assert_eq!((p.p, p.start, p.repeats), (5, 1, 4));
    assert_eq!(period(&["a", "b", "c", "d"]), None);
}

/// The residual stream takes two slots, the same in every layer: the first add cannot write
/// where it reads `x`, the second writes the next `x` where this one was, so the next layer
/// finds its `x` where this one found its own -- the head's `x` included.
#[test]
fn the_residual_stream_alternates_two_slots_the_same_in_every_layer() {
    let g = residual(4);
    let p = Plan::make(&g, tt_isa::l1::DATA.end, |_, _| true);
    p.check(&g).expect("the plan keeps its rules");
    assert_eq!(p.resident().count(), g.tensors.len());
    let xs: Vec<u64> = (0..=4).map(|i| offset(&p, 5 * i)).collect();
    assert!(
        xs.windows(2).all(|w| w[0] == w[1]),
        "every layer's x at one address: {xs:?}"
    );
    let hs: Vec<u64> = (0..4).map(|i| offset(&p, 5 * i + 3)).collect();
    assert!(
        hs.windows(2).all(|w| w[0] == w[1]),
        "every layer's h at one address: {hs:?}"
    );
    assert_ne!(xs[0], hs[0]);
    // At most three live at once (x, y and h at the first add): the fit takes three slots,
    // and with room the repair gives each of a layer's five classes its own.
    assert_eq!(p.region, 5 * ONE);
    let plain = Plan::make_within(&g, 3 * ONE, |_, _| true);
    plain.check(&g).expect("the plan keeps its rules");
    assert_eq!(plain.resident().count(), g.tensors.len());
    assert_eq!(plain.region, 3 * ONE);
}

#[test]
fn a_plan_is_the_same_each_time() {
    let (a, b) = (residual(5), residual(5));
    let (pa, pb) = (
        Plan::make(&a, tt_isa::l1::DATA.end, |_, _| true),
        Plan::make(&b, tt_isa::l1::DATA.end, |_, _| true),
    );
    assert_eq!(pa.place, pb.place);
    assert_eq!(pa.signature(&a), pb.signature(&b));
}

/// The negative controls: a slot reused before its last reader, and an op that would read and
/// write one slot, are refused; so is an address that differs a period later.
#[test]
fn a_mutated_plan_is_refused() {
    let g = residual(4);
    let good = Plan::make(&g, tt_isa::l1::DATA.end, |_, _| true);
    good.check(&g).unwrap();
    let x = offset(&good, 5);
    let moved = |t: usize, to: u64| {
        let mut bad = good.clone();
        if let Place::Resident { offset, .. } = &mut bad.place[t] {
            *offset = to;
        }
        bad
    };
    // Layer 1's `y` where its `x` is: `f` writes it while `x` waits for the add.
    let bad = moved(7, x);
    assert!(
        matches!(bad.check(&g), Err(Hazard::Overlap { .. })),
        "{:?}",
        bad.check(&g)
    );
    // Layer 1's `h` where its `x` is: the add (op 8) would read and write one slot.
    let bad = moved(8, x);
    assert_eq!(bad.check(&g), Err(Hazard::Overlap { a: 5, b: 8, op: 8 }));
    // Layer 2's `n` somewhere free: the layer no longer matches the one before it.
    let mut bad = moved(11, good.region);
    bad.region += ONE;
    assert!(
        matches!(bad.check(&g), Err(Hazard::NotPeriodic { .. })),
        "{:?}",
        bad.check(&g)
    );
}

/// With room for less than the fit (three slots), the costliest address (largest bytes x
/// lifetime) leaves first, with every tensor that shares it; what stays still keeps the rules.
#[test]
fn what_does_not_fit_leaves_costliest_first() {
    let g = residual(4);
    let need = tt_isa::l1::DATA.base + 4096;
    let tight = Plan::make(&g, need + 3 * ONE - 1, |_, _| true);
    tight.check(&g).unwrap();
    assert!(tight.region < 3 * ONE);
    // The `x` address lives longest: it goes first.
    assert_eq!(tight.place[0], Place::Gddr(Reason::Room));
    assert_eq!(tight.place[5], Place::Gddr(Reason::Room));
    assert!(matches!(tight.place[1], Place::Resident { .. }));
}

/// Pairs of resident tensors of two classes whose lifetimes come within [`NEAR_OPS`] ops of
/// each other (not overlapping) and whose bytes overlap: the slots a writer reuses right after
/// their last read. (One class's tensors share its address by the period's pinning.)
fn near_sharing(p: &Plan, g: &Graph) -> usize {
    let res: Vec<(u64, u64, (usize, usize), usize)> = p
        .place
        .iter()
        .enumerate()
        .filter_map(|(t, pl)| match *pl {
            Place::Resident {
                offset,
                bytes,
                class,
            } => Some((offset, offset + bytes, g.tensors[t].lifetime()?, class)),
            Place::Gddr(_) => None,
        })
        .collect();
    let mut n = 0;
    for (i, a) in res.iter().enumerate() {
        for b in &res[i + 1..] {
            let close = near(&[a.2], &[b.2], NEAR_OPS) && !near(&[a.2], &[b.2], 0);
            if close && a.3 != b.3 && a.0 < b.1 && b.0 < a.1 {
                n += 1;
            }
        }
    }
    n
}

/// Two tensors one op apart (`a` read by op 1, `b` written by op 2) share a slot in the
/// fit, beside `c`, which `b`'s last reader writes. With room for three slots the repair moves
/// `a` off `b`'s; with room for two (the fit) they stay together, and nothing leaves the region
/// for it. Either plan keeps the rules.
#[test]
fn classes_one_op_apart_get_their_own_bytes_where_there_is_room() {
    let g = graph(
        &[1, 1, 1],
        &[
            ("p", &[(0, 0, true, &[0])]),
            ("q", &[(0, 1, false, &[0])]),
            ("r", &[(1, 1, true, &[0])]),
            ("s", &[(1, 0, false, &[0]), (2, 0, true, &[0])]),
            ("t", &[(2, 1, false, &[0])]),
        ],
    );
    let roomy = Plan::make_within(&g, 3 * ONE, |_, _| true);
    roomy.check(&g).expect("the plan keeps its rules");
    assert_eq!(roomy.resident().count(), 3);
    assert_ne!(offset(&roomy, 0), offset(&roomy, 1));
    assert_eq!(near_sharing(&roomy, &g), 0);
    assert!(roomy.region <= roomy.budget);
    let tight = Plan::make_within(&g, 2 * ONE, |_, _| true);
    tight.check(&g).expect("the plan keeps its rules");
    assert_eq!(tight.resident().count(), 3, "nothing leaves for the repair");
    assert_eq!(tight.region, 2 * ONE);
    assert!(near_sharing(&tight, &g) > 0);
}

/// Over random graphs: every plan's region stays within its budget, every plan that
/// keeps the fit's classes keeps the rules, and with room no tensor shares bytes with one near
/// it in ops.
#[test]
fn the_repair_stays_within_the_budget_and_keeps_the_rules() {
    let mut separated = 0;
    for seed in 0..60u64 {
        let g = random_graph(
            seed * 104_729 + 11,
            2 + seed as usize % 4,
            3 + seed as usize % 7,
        );
        let all: u64 = g.tensors.iter().map(|t| t.bytes_a_unit()).sum();
        for budget in [SLOT, 3 * SLOT, all / 3, all / 2, 4 * all] {
            for rows in [Rows::Gddr, Rows::Multicast, Rows::Held(2)] {
                let p = Plan::make_rows(&g, budget, rows, |_: &Op, u: &Use| u.plain);
                assert!(
                    p.region <= p.budget,
                    "seed {seed}: {} > {}",
                    p.region,
                    budget
                );
                if budget == 4 * all {
                    p.check(&g)
                        .unwrap_or_else(|e| panic!("seed {seed}, {rows:?}: {e}"));
                    assert_eq!(near_sharing(&p, &g), 0, "seed {seed}, {rows:?}");
                    separated += 1;
                }
            }
        }
    }
    assert_eq!(separated, 180);
}

/// The put-back over random graphs: every tensor the fit alone holds keeps its place, its plans
/// pass [`Plan::check`] wherever the fit's do, they stay in the budget, what it adds fans out to
/// no one, and nothing is left out that still fits.
#[test]
fn the_put_back_only_adds_and_keeps_the_rules() {
    let (mut more, mut checked) = (0, 0);
    for seed in 0..120u64 {
        let g = random_graph(
            seed * 7919 + 3,
            2 + seed as usize % 5,
            3 + seed as usize % 9,
        );
        let all: u64 = g.tensors.iter().map(|t| t.bytes_a_unit()).sum();
        let spared = |p: &Plan| p.gddr_avoided(&g).iter().sum::<u64>();
        for budget in [0, SLOT, 3 * SLOT, all / 7, all / 3, all + SLOT] {
            for rows in [Rows::Gddr, Rows::Multicast, Rows::Held(2)] {
                let what = format!("seed {seed}, budget {budget}, {rows:?}");
                let capable = |_: &Op, u: &Use| u.plain;
                let fit = Plan::make_rows_timed(&g, budget, rows, capable, false);
                let full = Plan::make_rows_timed(&g, budget, rows, capable, true);
                assert!(spared(&full) >= spared(&fit), "{what}");
                for (t, (a, b)) in fit.place.iter().zip(&full.place).enumerate() {
                    let held = matches!(a, Place::Resident { .. });
                    assert!(!held || a == b, "{what}: tensor {t} left its place");
                }
                more += usize::from(spared(&full) > spared(&fit));
                assert!(full.region <= budget, "{what}");
                let mut filled = fit.clone();
                filled.put_back(&g);
                for (t, (a, b)) in fit.place.iter().zip(&filled.place).enumerate() {
                    if a != b {
                        assert_eq!(*a, Place::Gddr(Reason::Room), "{what}: tensor {t}");
                        assert!(!g.tensors[t].fans(), "{what}: tensor {t}");
                    }
                }
                if fit.check(&g).is_ok() {
                    for p in [&filled, &full] {
                        p.check(&g).unwrap_or_else(|e| panic!("{what}: {e}"));
                    }
                    checked += 1;
                }
                let mut again = full.clone();
                again.put_back(&g);
                assert_eq!(again.place, full.place, "{what}: something still fitted");
            }
        }
    }
    assert!(
        more > 100 && checked > 1000,
        "{more} better, {checked} checked"
    );
}

/// Three tiles live at once where two fit, then one alone: the fit leaves out the tensor held
/// longest; the one it dropped on the way that still fits goes back. **Control:** put on the
/// resident one's bytes instead, the plan is refused.
#[test]
fn what_fits_beside_the_rest_goes_back() {
    // `a` (2 tiles, ops 0-3) meets `b` (1 tile, ops 1-2); `c` (2 tiles, ops 4-5) meets neither.
    let g = graph(
        &[2, 1, 2],
        &[
            ("p", &[(0, 0, true, &[0, 1])]),
            ("q", &[(1, 0, true, &[0])]),
            ("r", &[(1, 0, false, &[0])]),
            ("s", &[(0, 0, false, &[0, 1])]),
            ("t", &[(2, 0, true, &[0, 1])]),
            ("u", &[(2, 0, false, &[0, 1])]),
        ],
    );
    let mut p = Plan::make_rows_timed(&g, 3 * ONE, Rows::Multicast, |_, _| true, false);
    assert!(p.place.iter().all(|p| matches!(p, Place::Resident { .. })));
    // As a fit that had left `b` out would give it.
    let b_at = p.place[1];
    p.place[1] = Place::Gddr(Reason::Room);
    p.put_back(&g);
    assert!(matches!(p.place[1], Place::Resident { .. }), "{b_at:?}");
    p.check(&g).unwrap();
    let mut bad = p.clone();
    let at = offset(&p, 0);
    if let Place::Resident { offset, .. } = &mut bad.place[1] {
        *offset = at;
    }
    assert!(matches!(bad.check(&g), Err(Hazard::Overlap { .. })));
    // Read on two units, it stays out.
    let mut g2 = g.clone();
    let reads = &mut g2.tensors[1].uses[1].reads;
    let tiles = reads[&0].clone();
    reads.insert(1, tiles);
    p.place[1] = Place::Gddr(Reason::Room);
    p.put_back(&g2);
    assert_eq!(p.place[1], Place::Gddr(Reason::Room));
}

/// The negative control: a repair that ignored the budget (`a` moved off `b`'s slot with room
/// for one) is refused by the plan's region bound.
#[test]
fn a_repair_past_the_budget_is_refused() {
    let g = graph(
        &[1, 1],
        &[
            ("p", &[(0, 0, true, &[0])]),
            ("q", &[(0, 1, false, &[0])]),
            ("r", &[(1, 1, true, &[0])]),
            ("s", &[(1, 0, false, &[0])]),
        ],
    );
    let tight = Plan::make_within(&g, ONE, |_, _| true);
    tight.check(&g).unwrap();
    assert_eq!(offset(&tight, 0), offset(&tight, 1));
    let lives = vec![vec![(0, 1)], vec![(2, 3)]];
    let (bytes, kept) = (vec![SLOT, SLOT], vec![0, 1]);
    let mut offsets = vec![0, 0];
    let region = repair(&lives, &bytes, &kept, 4, NEAR_OPS, &mut offsets, u64::MAX);
    assert_eq!((offsets[0], offsets[1], region), (ONE, 0, ONE + SLOT));
    let mut bad = tight.clone();
    for t in 0..2 {
        if let Place::Resident { offset, .. } = &mut bad.place[t] {
            *offset = offsets[t];
        }
    }
    bad.region = region;
    assert_eq!(
        bad.check(&g),
        Err(Hazard::DoesNotFit {
            region,
            budget: ONE
        })
    );
    let mut kept_in = vec![0, 0];
    assert_eq!(
        repair(&lives, &bytes, &kept, 4, NEAR_OPS, &mut kept_in, ONE),
        SLOT
    );
    assert_eq!(kept_in, [0, 0]);
}

/// Pinned, an address holds its class's largest member in every repeat: where a layer's large
/// tensors are different ones in different layers (`a` 4 tiles in the first, `b` in the second),
/// the classes take 8 slots where the tensors need 5. With room for 5, the pinned plan leaves a
/// class out (`Room`), so the plan without the pinning, which keeps everything, is the one kept.
#[test]
fn a_pinning_that_costs_room_is_not_kept() {
    // Tensors: per layer `a`, then `b`; then the tail's input.
    let sizes = [(4usize, 1usize), (1, 4), (1, 1)];
    let mut tiles = Vec::new();
    for &(a, b) in &sizes {
        tiles.extend([a, b]);
    }
    tiles.push(1);
    let all: Vec<Vec<u32>> = tiles.iter().map(|&n| (0..n as u32).collect()).collect();
    let mut ops: Vec<(&str, Vec<Access>)> = vec![("head", vec![(6, 0, true, &all[6][..])])];
    for i in 0..sizes.len() {
        let (a, b) = (2 * i, 2 * i + 1);
        ops.push(("p", vec![(a, 0, true, &all[a][..])]));
        ops.push((
            "q",
            vec![(a, 0, false, &all[a][..]), (b, 0, true, &all[b][..])],
        ));
        ops.push(("s", vec![(b, 0, false, &all[b][..])]));
    }
    ops.push(("tail", vec![(6, 0, false, &all[6][..])]));
    let ops: Vec<(&str, &[Access])> = ops.iter().map(|(s, a)| (*s, a.as_slice())).collect();
    let g = graph(&tiles, &ops);
    let budget = 6 * ONE;
    let pinned = Plan::make_inner(
        &g,
        budget,
        Rows::Multicast,
        &|_, _| true,
        period(&g.ops.iter().map(|o| &o.signature).collect::<Vec<_>>()),
        LeaveOut::Longest,
    );
    assert!(
        pinned.place.contains(&Place::Gddr(Reason::Room)),
        "pinned, the classes do not fit: {:?}",
        pinned.place
    );
    let p = Plan::make_within(&g, budget, |_, _| true);
    p.check(&g).unwrap();
    assert!(!p.pinned);
    assert!(
        p.place.iter().all(|p| matches!(p, Place::Resident { .. })),
        "{:?}",
        p.place
    );
}

/// Phase 4: a small tensor read by many ops over a long life (a mask, a table every layer
/// reads) spares more a byte than a large one read once beside it, so where only one fits it
/// is the one kept, though it holds its room longer.
#[test]
fn a_short_region_keeps_what_spares_most_a_byte() {
    // Tensor 0: one tile, written by op 0, read by ops 1-8. Tensor 1: three tiles, written
    // by op 4, read by op 5. At op 4 both live: four slots against a budget of three.
    let one: &[u32] = &[0];
    let three: &[u32] = &[0, 1, 2];
    let sigs: Vec<String> = (0..9).map(|k| format!("op{k}")).collect();
    let mut ops: Vec<(&str, Vec<Access>)> = vec![(&sigs[0], vec![(0, 0, true, one)])];
    for (k, sig) in sigs.iter().enumerate().skip(1) {
        let mut a = vec![(0, 0, false, one)];
        match k {
            4 => a.push((1, 0, true, three)),
            5 => a.push((1, 0, false, three)),
            _ => {}
        }
        ops.push((sig, a));
    }
    let ops: Vec<(&str, &[Access])> = ops.iter().map(|(s, a)| (*s, a.as_slice())).collect();
    let g = graph(&[1, 3], &ops);
    let budget = 3 * ONE;
    let longest = Plan::make_inner(
        &g,
        budget,
        Rows::Multicast,
        &|_, _| true,
        None,
        LeaveOut::Longest,
    );
    assert_eq!(longest.place[0], Place::Gddr(Reason::Room));
    assert!(matches!(longest.place[1], Place::Resident { .. }));
    let p = Plan::make_within(&g, budget, |_, _| true);
    p.check(&g).unwrap();
    assert!(
        matches!(p.place[0], Place::Resident { .. }),
        "{:?}",
        p.place
    );
    assert_eq!(p.place[1], Place::Gddr(Reason::Room));
    assert!(p.gddr_avoided(&g).iter().sum::<u64>() > longest.gddr_avoided(&g).iter().sum::<u64>());
    // Deterministic.
    assert_eq!(p.place, Plan::make_within(&g, budget, |_, _| true).place);
}

#[test]
fn outputs_and_ops_without_a_path_stay_in_gddr() {
    let mut g = residual(2);
    g.tensors[10].internal = false;
    let p = Plan::make(&g, tt_isa::l1::DATA.end, |_, _| true);
    // The last `x` is the graph's output. Pinned, every `x` would share its address and stay
    // in GDDR with it; the plan without the pinning spares more, so it is the one kept.
    assert_eq!(p.place[10], Place::Gddr(Reason::Output));
    assert!(!p.pinned);
    assert!(matches!(p.place[5], Place::Resident { .. }));
    assert!(matches!(p.place[3], Place::Resident { .. }));
    p.check(&g).unwrap();
    // No L1 path for `f`: what it touches stays.
    let p = Plan::make(&g, tt_isa::l1::DATA.end, |o, _| o.signature != "f");
    assert_eq!(p.place[2], Place::Gddr(Reason::NoPath));
    assert_eq!(p.place[1], Place::Gddr(Reason::NoPath));
    assert!(matches!(p.place[4], Place::Resident { .. }));
    p.check(&g).unwrap();
}

/// A tensor an outside agent moves (a mesh exchange's partial, which a sum on the card also
/// reads, and one the E1 alone reads) stays in GDDR, its writes kept: the agent finds it
/// there. **Control:** without the mark, the first would be resident and the second's writes
/// dropped.
#[test]
fn tensors_an_agent_moves_stay_in_gddr() {
    let g = graph(
        &[1, 1, 1],
        &[
            ("p", &[(0, 0, true, &[0]), (1, 0, true, &[0])]),
            ("x", &[]),
            ("s", &[(0, 0, false, &[0]), (2, 0, true, &[0])]),
            ("o", &[(2, 0, false, &[0])]),
        ],
    );
    let unmarked = Plan::make(&g, tt_isa::l1::DATA.end, |_, _| true);
    assert!(matches!(unmarked.place[0], Place::Resident { .. }));
    assert!(unmarked.dropped.contains(&1));
    let mut marked = g.clone();
    marked.tensors[0].agent = true;
    marked.tensors[1].agent = true;
    let p = Plan::make(&marked, tt_isa::l1::DATA.end, |_, _| true);
    assert_eq!(p.place[0], Place::Gddr(Reason::Agent));
    assert_eq!(p.place[1], Place::Gddr(Reason::Agent));
    assert!(p.dropped.is_empty());
    assert!(matches!(p.place[2], Place::Resident { .. }));
    p.check(&marked).unwrap();
    // A plan that drops an agent's tensor is refused.
    assert!(matches!(
        unmarked.check(&marked),
        Err(Hazard::ReadDropped { .. })
    ));
}

/// A tensor that one op both reads and writes, or that is read before it is written, stays.
#[test]
fn in_place_and_read_first_tensors_stay_in_gddr() {
    let g = graph(
        &[1, 1],
        &[
            ("a", &[(0, 0, false, &[0]), (1, 0, true, &[0])]),
            ("b", &[(1, 0, false, &[0]), (1, 0, true, &[0])]),
            ("c", &[(1, 0, false, &[0])]),
        ],
    );
    let p = Plan::make(&g, tt_isa::l1::DATA.end, |_, _| true);
    assert_eq!(p.place[0], Place::Gddr(Reason::ReadFirst));
    assert_eq!(p.place[1], Place::Gddr(Reason::ReadAndWritten));
}
