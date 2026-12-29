//! Grouped products' reads, writes and pages.

use crate::tensor::alloc::DramAlloc;
use crate::tensor::work::Step;
use crate::tensor::{DramTensor, Elem};

/// What a grouped product reads, by unit, at Inkling 2 Mini's shapes on one of two
/// cards (64 experts and the zero block, `ff` 1152, hidden 2304, a 128-token chunk's 96
/// pages): each page's `A` once a unit, `B` its block once. `cargo test -p tt-kernels
/// grouped_products_read -- --nocapture` prints the table.
#[test]
fn grouped_products_read_a_page_once_a_unit() {
    use crate::matmul::{Fidelity, SrcRoute};
    use tt_isa::dm::record;
    use tt_isa::format::TileFormat;
    let units = 120;
    let (hidden, ff, blocks, pages) = (2304, 1152, 65, 96);
    let bfp8 = Elem::Packed(TileFormat::BFP8);
    for mode in [super::Routed::Columns, super::Routed::Rows] {
        let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
        let (k, b) = match mode {
            super::Routed::Columns => (
                hidden,
                DramTensor::alloc_elem(&mut alloc, hidden, blocks * ff, bfp8).unwrap(),
            ),
            super::Routed::Rows => (
                ff,
                DramTensor::alloc_elem(&mut alloc, blocks * ff, hidden, bfp8).unwrap(),
            ),
        };
        let a = DramTensor::alloc(&mut alloc, pages * 32, k).unwrap();
        let pid = DramTensor::alloc_elem(&mut alloc, pages, 1, Elem::I32).unwrap();
        let route = SrcRoute::edges(a.format(), b.format()).unwrap();
        let work = super::matmul_grouped(
            &mut alloc,
            &a,
            &b,
            &pid,
            ff / 32,
            mode,
            route,
            Fidelity::HiFi2,
            units,
            0,
            crate::matmul::Out::Fp32,
            None,
            None,
        )
        .unwrap();
        // Each indexed gather as the gather its index (any valid block) makes.
        let mut per_unit = vec![crate::profile_mode::OpBytes::default(); units];
        for (j, job) in work.jobs.iter().enumerate() {
            for step in job {
                let Step::List { entries, .. } = step else {
                    continue;
                };
                let mut plain = Vec::with_capacity(entries.len());
                let mut i = 0;
                while i < entries.len() {
                    let n = record::len(entries[i][0]).max(1);
                    if entries[i][0] == record::GATHER_INDEXED {
                        let g = record::indexed_gather(&entries[i..i + n], &mut |_| 0).unwrap();
                        plain.extend_from_slice(&g);
                    } else {
                        plain.extend_from_slice(&entries[i..(i + n).min(entries.len())]);
                    }
                    i += n;
                }
                per_unit[j % units].count(&plain);
            }
        }
        let total = per_unit
            .iter()
            .fold(crate::profile_mode::OpBytes::default(), |mut t, u| {
                t.read += u.read;
                t.reads += u.reads;
                t.a += u.a;
                t.b += u.b;
                t
            });
        // `B`: each page its expert's block once, a BFP8 slot a tile. `A`: a page's tile row
        // of F32 tiles once, on the one unit it is dealt to.
        let b_tiles = (hidden / 32) * (ff / 32);
        let b_once = (pages * b_tiles) as u64 * TileFormat::BFP8.slot_bytes();
        let a_once = (pages * (k / 32)) as u64 * TileFormat::FP32.slot_bytes();
        println!(
            "{mode:?}: {} jobs, read {:.1} MB in {} reads: A {:.1} MB (once a page {:.1}), B {:.1} MB (a block a page {:.1})",
            work.jobs.len(),
            total.read as f64 / 1e6,
            total.reads,
            total.a as f64 / 1e6,
            a_once as f64 / 1e6,
            total.b as f64 / 1e6,
            b_once as f64 / 1e6,
        );
        assert_eq!(total.b, b_once, "{mode:?}: B once a page");
        assert_eq!(total.a, a_once, "{mode:?}: A once a page");
        // A page's jobs on one unit, and 96 pages on 96 units.
        for (j, job) in work.jobs.iter().enumerate() {
            assert!(
                job.is_empty() || j % units < pages,
                "{mode:?}: job {j} on an idle unit"
            );
        }
    }
}

/// What skipping the pages that hold no picks saves (`docs/guide/mixture-of-experts.md`): the three
/// products' jobs built at Inkling 2 Mini's shapes, and at twice its experts, on one of two
/// cards, each page's id as a route table of uniform and of skewed picks names it, counted unit
/// by unit (`grouped_bytes`). Beside it, R2's next design, counted and not built: runs of `W`
/// consecutive pages a unit, `B` read where a run's id changes. `--nocapture` prints the table.
#[test]
fn skipped_pages_read_no_weights() {
    use crate::matmul::{Fidelity, SrcRoute};
    use tt_isa::format::TileFormat;
    let units = 120;
    let bfp8 = Elem::Packed(TileFormat::BFP8);
    let route = SrcRoute::edges(TileFormat::FP32, TileFormat::BFP8).unwrap();
    let (hidden, ff, k) = (2304, 1152, 8);
    // A page's weights and tokens over `gate`, `up` and `down`.
    let b_page = 3 * (hidden / 32 * ff / 32) as u64 * TileFormat::BFP8.slot_bytes();
    let a_page = ((2 * hidden + ff) / 32) as u64 * TileFormat::FP32.slot_bytes();
    for (held, skewed, t) in [64usize, 128]
        .into_iter()
        .flat_map(|h| [false, true].map(|s| (h, s)))
        .flat_map(|(h, s)| [128usize, 256, 1024, 2048].map(|t| (h, s, t)))
    {
        let count = expert_picks(t, k, 2 * held, skewed);
        let pages = (t * k).div_ceil(32) + held;
        let mut pid: Vec<u32> = (0..held)
            .flat_map(|e| vec![e as u32; count[e].div_ceil(32)])
            .collect();
        let used = pid.len();
        assert!(used < pages, "the last page is unused");
        // The most pages on a unit and the most of them read, with the last page dealt in turn
        // as the rest are, and as `page_unit` deals it.
        let read_by = |unit: &dyn Fn(usize) -> usize| {
            let mut n = vec![[0u64; 2]; units];
            for p in 0..pages {
                n[unit(p)][0] += 1;
                n[unit(p)][1] += u64::from(p < used || p + 1 == pages);
            }
            n
        };
        let in_turn = read_by(&|p| p % units);
        let dealt = read_by(&|p| super::page_unit(p, pages, units));
        let top = |n: &[[u64; 2]], i: usize| n.iter().map(|u| u[i]).max().unwrap();
        assert!(top(&dealt, 0) <= top(&in_turn, 0), "{held} {skewed} {t}");
        assert!(top(&dealt, 1) <= top(&in_turn, 1), "{held} {skewed} {t}");
        pid.resize(pages, held as u32);
        for skip in [None, Some(held)] {
            let mut per_unit = vec![[0u64; 2]; units];
            for (mode, times) in [(super::Routed::Columns, 2), (super::Routed::Rows, 1)] {
                let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
                let (kk, [br, bc]) = match mode {
                    super::Routed::Columns => (hidden, [hidden, (held + 1) * ff]),
                    super::Routed::Rows => (ff, [(held + 1) * ff, hidden]),
                };
                let b = DramTensor::alloc_elem(&mut alloc, br, bc, bfp8).unwrap();
                let a = DramTensor::alloc(&mut alloc, pages * 32, kk).unwrap();
                let ids = DramTensor::alloc_elem(&mut alloc, pages, 1, Elem::I32).unwrap();
                let work = super::matmul_grouped(
                    &mut alloc,
                    &a,
                    &b,
                    &ids,
                    ff / 32,
                    mode,
                    route,
                    Fidelity::HiFi2,
                    units,
                    0,
                    crate::matmul::Out::Fp32,
                    skip,
                    None,
                )
                .unwrap();
                let counted = super::grouped_bytes(&work.jobs, units, &pid, 0);
                for (u, n) in per_unit.iter_mut().zip(counted) {
                    *u = [u[0] + times * n.a, u[1] + times * n.b];
                }
            }
            let sum = per_unit
                .iter()
                .fold([0; 2], |t, u| [t[0] + u[0], t[1] + u[1]]);
            let read = if skip.is_some() { used + 1 } else { pages } as u64;
            assert_eq!(sum, [read * a_page, read * b_page], "once a page read");
            if skip.is_some() {
                // The built jobs read what the deal says, unit by unit.
                let model = |n: &[u64; 2]| [n[1] * a_page, n[1] * b_page];
                assert_eq!(per_unit, dealt.iter().map(model).collect::<Vec<_>>());
                let mean = (used + 1) as f64 / units as f64;
                println!(
                    "{held} experts a card, skewed {skewed}, {t} tokens, {used} used of \
                     {pages}: the last page in turn, then as dealt: max / mean {:.2} -> {:.2}, \
                     pages a unit {} -> {}, read {} -> {}",
                    top(&in_turn, 1) as f64 / mean,
                    top(&dealt, 1) as f64 / mean,
                    top(&in_turn, 0),
                    top(&dealt, 0),
                    top(&in_turn, 1),
                    top(&dealt, 1),
                );
            }
            let of = |u: &[u64; 2]| (u[0] + u[1]) as f64;
            let most = per_unit.iter().map(of).fold(0.0, f64::max);
            let mb = |v: u64| v as f64 / 1e6 / t as f64;
            println!(
                "{held} experts a card, skewed {skewed}, {t} tokens, skip {}: {used} used of \
                 {pages} pages; MB a token B {:.2} A {:.2}; a unit max / mean {:.2}",
                skip.is_some(),
                mb(sum[1]),
                mb(sum[0]),
                most / (of(&sum) / units as f64),
            );
        }
        for w in 1..=4 {
            // A run ends at a tile of ids: its pages compare ids in one index slot.
            let runs: Vec<_> = pid.chunks(32).flat_map(|tile| tile.chunks(w)).collect();
            let (mut at, mut loads) = (0, 0);
            let mut per_unit = vec![[0usize; 3]; units];
            for (r, run) in runs.iter().enumerate() {
                let mut held_id = None;
                for &id in *run {
                    let unit = &mut per_unit[super::page_unit(r, runs.len(), units)];
                    unit[0] += 1;
                    // A skipped page leaves `B` as it was and never counts as holding its id.
                    if at < used || at + 1 == pages {
                        unit[1] += 1;
                        if held_id != Some(id) {
                            loads += 1;
                            unit[2] += 1;
                        }
                        held_id = Some(id);
                    }
                    at += 1;
                }
            }
            let most = |i: usize| per_unit.iter().map(|u| u[i]).max().unwrap();
            if w == 1 {
                assert_eq!(loads, used + 1, "R1's own count");
            }
            println!(
                "    runs of {w}: B {:.2} MB a token; on a unit at most {} pages, {} read, {} \
                 loads of B",
                (loads as u64 * b_page) as f64 / 1e6 / t as f64,
                most(0),
                most(1),
                most(2),
            );
        }
    }
}

/// [`super::page_unit`] against dealing every page in turn, at any number of used pages (a
/// prefix) with the last one read: every page on a unit there is, never more pages on a unit
/// nor more of them read, and the last page beside a used one only where every unit has one.
#[test]
fn the_last_page_goes_where_no_used_one_is() {
    for units in [1usize, 2, 7, 8, 64, 120] {
        for pages in 1..=3 * units + 2 {
            let unit = |p| super::page_unit(p, pages, units);
            let last = unit(pages - 1);
            let (mut turn, mut dealt) = (vec![0; units], vec![0; units]);
            for p in 0..pages {
                turn[p % units] += 1;
                dealt[unit(p)] += 1;
            }
            assert!(
                dealt.iter().max() <= turn.iter().max(),
                "{pages} on {units}"
            );
            let (mut turn, mut dealt) = (vec![0; units], vec![0; units]);
            turn[(pages - 1) % units] += 1;
            dealt[last] += 1;
            for used in 0..pages {
                assert!(
                    dealt.iter().max() <= turn.iter().max(),
                    "{used} of {pages} on {units}"
                );
                let full = dealt
                    .iter()
                    .enumerate()
                    .all(|(u, &n)| n > usize::from(u == last));
                assert!(dealt[last] == 1 || full, "{used} of {pages} on {units}");
                if used + 1 < pages {
                    turn[used % units] += 1;
                    dealt[unit(used)] += 1;
                }
            }
        }
    }
}

/// How many of `t` tokens' `k` distinct picks each of `experts` takes, from a fixed draw:
/// uniform, or weighted `1 / rank` with the ranks spread over the experts.
fn expert_picks(t: usize, k: usize, experts: usize, skewed: bool) -> Vec<usize> {
    let mut x = 0x9e37_79b9_7f4a_7c15u64 ^ t as u64;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut count = vec![0usize; experts];
    for _ in 0..t {
        let mut left: Vec<f64> = (0..experts)
            .map(|e| match skewed {
                false => 1.0,
                true => 1.0 / ((e * 37 % experts) + 1) as f64,
            })
            .collect();
        for _ in 0..k {
            let mut at = next() * left.iter().sum::<f64>();
            let e = (0..experts)
                .find(|&e| {
                    at -= left[e];
                    at < 0.0 && left[e] > 0.0
                })
                .unwrap_or_else(|| left.iter().position(|&w| w > 0.0).unwrap());
            count[e] += 1;
            left[e] = 0.0;
        }
    }
    count
}

/// What reading a by-column weight by column costs a grouped product beside reading it a tile a
/// request, at Qwen4's shapes on one of two cards (256-row chunk) and for Inkling's `down`: the
/// same L1 addresses, jobs, bytes and number of programs, of nearly the same words, for fewer
/// requests. `--nocapture` prints the table.
#[test]
fn by_column_pages_take_the_same_l1_and_programs() {
    use crate::matmul::{Fidelity, SrcRoute};
    use std::collections::BTreeSet;
    use tt_isa::dm::record;
    use tt_isa::format::TileFormat;
    let units = 120;
    let slot = TileFormat::BFP8.slot_bytes();
    let route = SrcRoute::edges(TileFormat::FP32, TileFormat::BFP8).unwrap();
    for (name, mode, held, hidden, ff, pages) in [
        ("qwen4 gate", super::Routed::Columns, 128, 2048, 512, 192),
        ("qwen4 down", super::Routed::Rows, 128, 2048, 512, 192),
        ("inkling down", super::Routed::Rows, 64, 2304, 1152, 128),
    ] {
        let pid: Vec<u32> = (0..pages).map(|p: usize| p.min(held) as u32).collect();
        let [was, now] = [super::Layout::Interleaved, super::Layout::ByColumn].map(|layout| {
            let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
            let (k, [br, bc]) = match mode {
                super::Routed::Columns => (hidden, [hidden, (held + 1) * ff]),
                super::Routed::Rows => (ff, [(held + 1) * ff, hidden]),
            };
            let elem = Elem::Packed(TileFormat::BFP8);
            let mut b = DramTensor::alloc_elem(&mut alloc, br, bc, elem).unwrap();
            b.placement = alloc.alloc_laid([br / 32, bc / 32], slot, layout).unwrap();
            let a = DramTensor::alloc(&mut alloc, pages * 32, k).unwrap();
            let ids = DramTensor::alloc_elem(&mut alloc, pages, 1, Elem::I32).unwrap();
            let out = crate::matmul::Out::Fp32;
            let (f, skip) = (Fidelity::HiFi4, Some(held));
            let work = super::matmul_grouped(
                &mut alloc,
                &a,
                &b,
                &ids,
                ff / 32,
                mode,
                route,
                f,
                units,
                0,
                out,
                skip,
                None,
            )
            .unwrap();
            let (mut programs, mut at) = (BTreeSet::new(), BTreeSet::new());
            for step in work.jobs.iter().flatten() {
                match step {
                    Step::Kernel { roles, loops, .. } => {
                        for (t, (ins, loops)) in roles.iter().zip(loops.iter()).enumerate() {
                            let code = crate::code::Code {
                                ins: ins.clone(),
                                loops: loops.clone(),
                            };
                            programs.insert((t, code.stored().unwrap().0));
                        }
                    }
                    Step::List { entries, .. } => {
                        let mut i = 0;
                        while i < entries.len() {
                            let e = entries[i];
                            if e[0] == record::GATHER_INDEXED {
                                at.insert([e[2], e[3]]);
                            }
                            i += record::len(e[0]).max(1);
                        }
                    }
                    Step::Transfer { .. } => {}
                }
            }
            let words: usize = programs.iter().map(|(_, w)| w.len()).sum();
            let jobs = work.jobs.iter().filter(|j| !j.is_empty()).count();
            let read = super::grouped_bytes(&work.jobs, units, &pid, 0);
            let sum = |f: fn(&crate::profile_mode::OpBytes) -> u64| read.iter().map(f).sum();
            let counts: [u64; 4] = [
                sum(|u| u.a),
                sum(|u| u.b),
                sum(|u| u.read),
                sum(|u| u.reads),
            ];
            println!(
                "{name}, {layout:?}: {jobs} jobs, {} programs of {} bytes, A and B at {at:x?}; \
                 reads A {} B {} ids {} bytes in {} requests",
                programs.len(),
                words * 4,
                counts[0],
                counts[1],
                counts[2] - counts[0] - counts[1],
                counts[3],
            );
            (jobs, programs.len(), words, at, counts)
        });
        assert_eq!((was.0, was.1, &was.3), (now.0, now.1, &now.3), "{name}");
        assert_eq!(was.4[..2], now.4[..2], "{name}: the operands' bytes");
        assert!(
            now.2 * 10 <= was.2 * 11,
            "{name}: {} words, {}",
            was.2,
            now.2
        );
        assert!(2 * now.4[3] < was.4[3], "{name}: fewer requests");
    }
}

/// `step350`'s many-page shapes (12 pages on 8 units): each page's later blocks hold its `A`,
/// some units run two pages one after the other, and no page's first block holds `A` (it
/// reads its own, so no pages' break is needed): what its bits check is that layout.
#[test]
fn step350s_many_pages_hold_a_a_page() {
    use crate::matmul::{Fidelity, SrcRoute};
    use tt_isa::format::TileFormat;
    let bfp8 = Elem::Packed(TileFormat::BFP8);
    for (mode, [block, k, n]) in [
        (super::Routed::Columns, [16, 768, 64]),
        (super::Routed::Rows, [24, 96, 768]),
    ] {
        let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
        let (acols, [wr, wc]) = match mode {
            super::Routed::Columns => (k, [k, 4 * block * 32]),
            super::Routed::Rows => (block * 32, [4 * block * 32, n]),
        };
        let a = DramTensor::alloc(&mut alloc, 12 * 32, acols).unwrap();
        let b = DramTensor::alloc_elem(&mut alloc, wr, wc, bfp8).unwrap();
        let pid = DramTensor::alloc_elem(&mut alloc, 12, 1, Elem::I32).unwrap();
        let route = SrcRoute::edges(a.format(), b.format()).unwrap();
        let work = super::matmul_grouped(
            &mut alloc,
            &a,
            &b,
            &pid,
            block,
            mode,
            route,
            Fidelity::HiFi4,
            8,
            0,
            crate::matmul::Out::Fp32,
            None,
            None,
        )
        .unwrap();
        let held = work.jobs.iter().filter(|j| super::holds_a(j)).count();
        let breaks = work
            .jobs
            .iter()
            .filter(|j| {
                j.iter().any(
                    |s| matches!(s, Step::List { what, .. } if *what == "grouped pages' break"),
                )
            })
            .count();
        let per_page = held / 12 + 1;
        println!(
            "{mode:?}: {} jobs, {held} holding A ({per_page} blocks a page), {breaks} breaks",
            work.jobs.len()
        );
        assert!(
            per_page > 1 && held % 12 == 0,
            "{mode:?}: a page's later blocks hold A"
        );
        assert_eq!(
            work.jobs.len(),
            8 * 2 * per_page,
            "{mode:?}: two pages on some units"
        );
        assert_eq!(breaks, 0, "{mode:?}: a page's first block reads its own A");
    }
}
