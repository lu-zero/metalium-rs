//! A census of recorded graphs: what a plan leaves in GDDR, and why.

use super::*;

/// For the census: each tensor of `eligible` at the shallowest depth below `DATA`'s top where it
/// fits under every op it lives across (`room`, bytes from the top) and beside what is placed,
/// most GDDR bytes spared a byte of L1 an op first. Returns each placed tensor and its depth.
fn place_under(g: &Graph, eligible: &[usize], room: &[u64]) -> Vec<(usize, u64, u64)> {
    let mut order: Vec<(f64, usize)> = eligible
        .iter()
        .filter_map(|&t| {
            let (a, z) = g.tensors[t].lifetime()?;
            let spared: u64 = g.tensors[t].gddr_bytes().iter().sum();
            let cost = g.tensors[t].bytes_a_unit().max(1) as f64 * (z - a + 1) as f64;
            Some((spared as f64 / cost, t))
        })
        .collect();
    order.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    // (first op, last op, depth, depth + bytes)
    let mut placed: Vec<(usize, usize, u64, u64)> = Vec::new();
    let mut out = Vec::new();
    for (_, t) in order {
        let (a, z) = g.tensors[t].lifetime().unwrap();
        let b = g.tensors[t].bytes_a_unit().div_ceil(ALIGN) * ALIGN;
        let cap = room[a..=z].iter().copied().min().unwrap_or(0) / ALIGN * ALIGN;
        if b == 0 || b > cap {
            continue;
        }
        let mut near: Vec<(u64, u64)> = placed
            .iter()
            .filter(|p| p.0 <= z && a <= p.1)
            .map(|p| (p.2, p.3))
            .collect();
        near.sort_unstable();
        let mut d = 0;
        for (s, e) in near {
            if d + b <= s {
                break;
            }
            d = d.max(e);
        }
        if d + b <= cap {
            placed.push((a, z, d, d + b));
            out.push((t, d, b));
        }
    }
    out
}

/// The L1 dataflow plan's Phase 0 residency census (development only, host only;
/// `TT_RESIDENCY_GRAPHS=<dir>`, graphs `TT_PROBE_RESIDENCY_GRAPHS` recorded): each graph of at least
/// `TT_CENSUS_MIN_OPS` ops (100) planned at each budget x which moves may be redirected
/// ([`access`]) x rows a unit holds (1, 1/4, 1/8 of the recorded slots: a smaller chunk, its
/// layouts as recorded). The budgets: 96 KiB and 216 KiB above `DATA`, and each op's own room at
/// `DATA`'s top (`DATA.end` less its `l1_top`; an op with no planned layout leaves all of
/// `DATA`), as the plan made at the most room and at 216 KiB, each resident kept only where its
/// place fits every op it lives across (nothing placed again: a lower bound). Printed:
/// `CENSUS` a line a configuration (GDDR bytes avoided, why the rest stays, the bytes of the uses
/// with no path by the first kind of move refused, fan-out), and `CENSUS-OP` the
/// bytes each op avoids. `cargo test -p tt-kernels --release --lib census_recorded -- --ignored
/// --nocapture`.
#[test]
#[ignore = "a census over recorded graphs: TT_RESIDENCY_GRAPHS=<dir>"]
fn census_recorded_graphs() {
    use access::*;
    let Some(dir) = std::env::var_os("TT_RESIDENCY_GRAPHS") else {
        return;
    };
    let min_ops: usize = std::env::var("TT_CENSUS_MIN_OPS")
        .ok()
        .map_or(100, |v| v.parse().unwrap());
    let tiers: [(&str, u16); 4] = [
        ("plain", PLAIN),
        ("+gather A", PLAIN | GATHER_A),
        (
            "+A/B,broadcast,pad",
            PLAIN | GATHER_A | GATHER_B | BROADCAST | PAD,
        ),
        ("all internal", u16::MAX),
    ];
    let reasons = [
        Reason::Room,
        Reason::NoPath,
        Reason::Output,
        Reason::ReadFirst,
        Reason::ReadAndWritten,
        Reason::NeverRead,
        Reason::Agent,
        Reason::RepeatInGddr,
        Reason::OutlivesPeriod,
    ];
    let mut paths: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "graph"))
        .collect();
    paths.sort();
    for path in paths {
        let f = std::io::BufReader::new(std::fs::File::open(&path).unwrap());
        let (g, recorded, rows) = Graph::read_text(f).unwrap();
        if g.ops.len() < min_ops {
            continue;
        }
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let own = g.tensors.iter().fold([0u64, 0], |[r, w], t| {
            let [a, b] = t.gddr_bytes();
            [r + a, w + b]
        });
        let outside = g.ops.iter().fold([0u64, 0], |[r, w], o| {
            [r + o.external[0], w + o.external[1]]
        });
        eprintln!(
            "CENSUS-GRAPH\t{name}\t{} ops\t{} tensors\trows {rows:?}\trecorded budget {recorded}\t\
             own read {}\town written {}\toutside read {}\toutside written {}",
            g.ops.len(),
            g.tensors.len(),
            own[0],
            own[1],
            outside[0],
            outside[1]
        );
        let data = tt_isa::l1::DATA;
        let room: Vec<u64> = g
            .ops
            .iter()
            .map(|o| match o.l1_top {
                0 => data.end - data.base,
                top => data.end.saturating_sub(top),
            })
            .collect();
        let most = room.iter().copied().max().unwrap_or(0);
        // The same, where an op's layout only fills what it is given: an element-wise group is
        // sized from the arena (`tensor::sfpu_group`), so an SFPU op is taken to keep half of
        // `DATA` (a pipelined run's half); any other op its `l1_need`, the lowest arena end its
        // layouts stand at.
        let room_shrunk: Vec<u64> = g
            .ops
            .iter()
            .zip(&room)
            .map(|(o, &r)| {
                if o.what.contains("sfpu") {
                    r.max((data.end - data.base) / 2)
                } else if o.l1_need != 0 {
                    r.max(data.end.saturating_sub(o.l1_need))
                } else {
                    r
                }
            })
            .collect();
        for scale in [1u64, 4, 8] {
            let mut gs = g.clone();
            for t in &mut gs.tensors {
                t.slot_bytes = t.slot_bytes.div_ceil(scale);
            }
            for (tier, allowed) in tiers {
                let capable = |_: &Op, u: &Use| u.kinds & !allowed == 0;
                let fixed = [("96K", 96u64 << 10), ("216K", 216 << 10)];
                let mut plans: Vec<(String, Plan)> = fixed
                    .iter()
                    .map(|&(b, budget)| {
                        (b.to_string(), Plan::make_rows(&gs, budget, rows, capable))
                    })
                    .collect();
                // A placer that places again: every tensor the plan could keep (resident or left out
                // for room at a budget no op limits), under each op's own room (`place@op`) and,
                // to check it against the plan, under one room for all (`place@216K`).
                let open = Plan::make_rows(&gs, 64 << 20, rows, capable);
                let eligible: Vec<usize> = (0..open.place.len())
                    .filter(|&t| {
                        matches!(
                            open.place[t],
                            Place::Resident { .. } | Place::Gddr(Reason::Room)
                        )
                    })
                    .collect();
                for (b, under) in [
                    ("place@op", room.clone()),
                    ("place@op,shrunk", room_shrunk.clone()),
                    ("place@216K", vec![216u64 << 10; room.len()]),
                ] {
                    let mut plan = open.clone();
                    for &t in &eligible {
                        plan.place[t] = Place::Gddr(Reason::Room);
                    }
                    let mut region = 0;
                    for (t, depth, bytes) in place_under(&gs, &eligible, &under) {
                        plan.place[t] = Place::Resident {
                            class: 0,
                            offset: depth,
                            bytes,
                        };
                        region = region.max(depth + bytes);
                    }
                    plan.held
                        .retain(|t, _| matches!(plan.place[*t], Place::Resident { .. }));
                    plan.region = region;
                    plans.push((b.to_string(), plan));
                }
                // Each op's room at `DATA`'s top: what of a plan fits under every op it lives across.
                for (b, from) in [("dyn@most", most), ("dyn@216K", 216 << 10)] {
                    let mut plan = Plan::make_rows(&gs, from, rows, capable);
                    for t in 0..plan.place.len() {
                        if let Place::Resident { offset, bytes, .. } = plan.place[t] {
                            let (a, z) = gs.tensors[t].lifetime().unwrap();
                            if (a..=z).any(|k| offset + bytes > room[k]) {
                                plan.place[t] = Place::Gddr(Reason::Room);
                                plan.held.remove(&t);
                            }
                        }
                    }
                    plans.push((b.to_string(), plan));
                }
                for (budget, plan) in &plans {
                    let avoided = plan.gddr_avoided(&gs);
                    let mut why = vec![0u64; reasons.len()];
                    let mut refused = [0u64; NAMES.len()];
                    let (mut fan, mut fan_bytes) = (0, 0u64);
                    for (t, p) in plan.place.iter().enumerate() {
                        let x = &gs.tensors[t];
                        let [r, w] = x.gddr_bytes();
                        match p {
                            Place::Gddr(reason) => {
                                let i = reasons.iter().position(|q| q == reason).unwrap();
                                why[i] += r + w;
                                if *reason == Reason::NoPath {
                                    for u in &x.uses {
                                        let no = u.kinds & !allowed;
                                        if no != 0 {
                                            refused[no.trailing_zeros() as usize] +=
                                                u.bytes[0] + u.bytes[1];
                                        }
                                    }
                                }
                            }
                            Place::Resident { .. } if x.fans() => {
                                fan += 1;
                                fan_bytes += r + w;
                            }
                            Place::Resident { .. } => {}
                        }
                    }
                    let why: Vec<String> = reasons
                        .iter()
                        .zip(&why)
                        .filter(|(_, &b)| b > 0)
                        .map(|(r, b)| format!("{r:?}={b}"))
                        .collect();
                    let refused: Vec<String> = NAMES
                        .iter()
                        .zip(refused)
                        .filter(|(_, b)| *b > 0)
                        .map(|(n, b)| format!("{n}={b}"))
                        .collect();
                    eprintln!(
                        "CENSUS\t{name}\t1/{scale}\t{tier}\t{budget}\tregion {}\tresident {}\t\
                         avoided read {}\tavoided written {}\tfan-out {fan} {fan_bytes}\t{}\tno path by kind {}",
                        plan.region,
                        plan.resident().count(),
                        avoided[0],
                        avoided[1],
                        why.join(","),
                        refused.join(",")
                    );
                    let mut by_op = vec![[0u64; 2]; gs.ops.len()];
                    for t in plan.resident() {
                        for u in &gs.tensors[t].uses {
                            by_op[u.op][0] += u.bytes[0];
                            by_op[u.op][1] += u.bytes[1];
                        }
                    }
                    for (k, [r, w]) in by_op.into_iter().enumerate() {
                        if r + w > 0 {
                            eprintln!(
                                "CENSUS-OP\t{name}\t1/{scale}\t{tier}\t{budget}\t{k}\t{r}\t{w}"
                            );
                        }
                    }
                }
            }
        }
    }
}
