//! The deal of a thin product's columns.

use tt_isa::dm::record;
use tt_isa::dram::Dram;

use crate::tensor::alloc::DramAlloc;
use crate::tensor::work::{blocks, Job, Step};
use crate::tensor::DramTensor;

/// A thin product's columns are dealt so that the busiest unit holds the
/// fewest a balanced deal can give it, `ceil(nt / units)`, in jobs no wider
/// than the plan's block, covering every column once and in order -- and
/// never more than [`blocks`]' deal gave it. Not for `K` blocked, a
/// pipelined staging, more than one tile row, or no more columns than units.
/// [`weighted_counts`] sums to its total, in proportion, the remainder to the larger remainders
/// and then the later parts.
#[test]
fn weighted_counts_cut_a_total_in_proportion() {
    use super::weighted_counts;
    assert_eq!(weighted_counts(10, &[1, 1, 1]), [3, 3, 4]);
    assert_eq!(
        weighted_counts(10, &[0, 0, 0]),
        [3, 3, 4],
        "all zero is even"
    );
    assert_eq!(weighted_counts(6, &[1, 2, 3]), [1, 2, 3]);
    assert_eq!(weighted_counts(7, &[1, 2, 3]), [1, 2, 4]);
    assert_eq!(weighted_counts(5, &[3, 1]), [4, 1]);
    assert_eq!(weighted_counts(0, &[5, 1]), [0, 0]);
    assert_eq!(weighted_counts(4, &[]), Vec::<usize>::new());
    for total in [0, 1, 17, 272, 1000] {
        for w in [&[1u32, 7, 3, 0, 2][..], &[9; 120][..]] {
            assert_eq!(weighted_counts(total, w).iter().sum::<usize>(), total);
        }
    }
}

/// [`dealt_runs`] covers every column once, in order of rounds, at most `nc` a run: each own
/// unit's first run `nc` wide, then each unit's share by weight; a deal whose first round would
/// not fit is `None`.
#[test]
fn dealt_runs_cover_every_column_once_by_weight() {
    use super::dealt_runs;
    // The 1.7B's `gate|up`: 512 columns, 48 read ahead by 24 prefetching units (96..120), the
    // rest over 96 own units at `nc` 2.
    let deal: Vec<usize> = (0..120).collect();
    let runs = dealt_runs(48..512, 2, 96, &deal, &[]).unwrap();
    let mut cover: Vec<usize> = runs.iter().flatten().flat_map(|r| r.clone()).collect();
    cover.sort_unstable();
    assert_eq!(cover, (48..512).collect::<Vec<_>>());
    assert!(runs.iter().flatten().all(|r| !r.is_empty() && r.len() <= 2));
    // Own units: their first job of 2, then 272 in-span columns over 120: 2 each, 32 left to
    // the last 32 (units 88..120), so 88 own units read 2 in span and 8 own units 3.
    let held = |d: usize| runs[d].iter().map(|r| r.len()).sum::<usize>();
    assert!(runs[..96].iter().all(|r| r[0].len() == 2));
    assert_eq!((held(0), held(87), held(88), held(95)), (4, 4, 5, 5));
    assert_eq!((held(96), held(119)), (3, 3));
    // Round 0 in order, then rounds over every unit: the first in-span run is unit 0's.
    assert_eq!(runs[0][0], 48..50);
    assert_eq!(runs[95][0], 238..240);
    assert_eq!(runs[0][1], 240..242);
    assert_eq!(runs[96][0], 242 + 2 * 95..242 + 2 * 95 + 2);
    // Weights by unit: a unit of weight 0 takes nothing past its first job.
    let mut w = vec![1u32; 120];
    w[30] = 0;
    let weighted = dealt_runs(48..512, 2, 96, &deal, &w).unwrap();
    assert_eq!((weighted[30].len(), weighted[30][0].clone()), (1, 108..110));
    // A deal over other units' indices reads their weights.
    let other: Vec<usize> = (0..96).chain(100..124).collect();
    let mut w = vec![1u32; 124];
    w[123] = 0;
    let r = dealt_runs(48..512, 2, 96, &other, &w).unwrap();
    assert!(r[119].is_empty());
    // No room for the first round.
    assert_eq!(dealt_runs(0..191, 2, 96, &deal, &[]), None);
    assert_eq!(dealt_runs(0..512, 0, 96, &deal, &[]), None);
    assert_eq!(dealt_runs(0..512, 2, 96, &deal[..90], &[]), None);
}

/// X10's probe on the 1.7B's `gate|up` (`[1, 2048] @ [2048, 16384]`, 96 own units, 24
/// prefetching): the in-span columns go over all 120, every output column is written once, as
/// off, each prefetching unit's job read ahead stays its first, and each busy own unit's first
/// job still reads ahead.
#[test]
fn the_probe_deals_the_in_span_columns_over_the_prefetching_units_too() {
    use crate::matmul::{Fidelity, SrcRoute};
    let (units, spread, k, n) = (96, 120, 2048, 16384);
    let prefetch: Vec<usize> = (units..spread).collect();
    let busy = vec![Some(tt_isa::l1::DATA.base); units];
    let built = |deal: Option<&[u32]>| {
        let mut alloc = DramAlloc::new(&Dram::FULL);
        let a = DramTensor::alloc(&mut alloc, 1, k).unwrap();
        let b = DramTensor::alloc(&mut alloc, k, n).unwrap();
        let p = DramTensor::alloc(&mut alloc, k / 32, 32).unwrap();
        let (work, dealt) = super::matmul_dram_prefetching(
            &mut alloc,
            &a,
            false,
            &b,
            false,
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            units,
            false,
            false,
            None,
            super::Reads {
                thin: true,
                resident_a: true,
                unpack_b: false,
                packed_a: Some(&p),
                stacked_a: None,
                stream_k: false,
                stream_prefetch: false,
                prefetch_units: [usize::MAX; 2],
                block_stream: super::BlockStream::Off,
                reuse: super::Reuse::Off,
                out: crate::matmul::Out::Fp32,
            },
            &prefetch,
            spread,
            &busy,
            &[],
            deal,
        )
        .unwrap();
        assert_eq!(dealt, Some(spread));
        work.jobs
    };
    let first = |job: &Job| match job.first() {
        Some(Step::List { what, .. }) => Some(*what),
        _ => None,
    };
    // Per unit: its output columns, its jobs, and what its first job starts with.
    let per_unit = |jobs: &[Job]| {
        let mut cols = vec![Vec::new(); spread];
        let mut count = vec![0usize; spread];
        let mut starts = vec![None; spread];
        for (j, job) in jobs.iter().enumerate().filter(|(_, j)| !j.is_empty()) {
            let u = j % spread;
            if count[u] == 0 {
                starts[u] = first(job);
            }
            count[u] += 1;
            for step in job {
                let Step::List { entries, .. } = step else {
                    continue;
                };
                for e in entries.iter().filter(|e| e[0] == record::SCATTER) {
                    cols[u].extend(e[5] as usize..(e[5] + e[6]) as usize);
                }
            }
        }
        (cols, count, starts)
    };
    let (off_cols, off_count, off_starts) = per_unit(&built(None));
    let (on_cols, on_count, on_starts) = per_unit(&built(Some(&[])));
    let all = |cols: &[Vec<usize>]| {
        let mut v: Vec<usize> = cols.iter().flatten().copied().collect();
        v.sort_unstable();
        v
    };
    assert_eq!(all(&off_cols), (0..n / 32).collect::<Vec<_>>());
    assert_eq!(all(&on_cols), all(&off_cols), "every column once, as off");
    // Off: the prefetching units run their one job; on, past it, the in-span columns.
    assert!(off_count[units..].iter().all(|&c| c == 1));
    assert!(on_count[units..].iter().all(|&c| c > 1));
    let in_span = |c: &[Vec<usize>], u: usize| c[u].len() - 2;
    let most = (0..spread).map(|u| in_span(&on_cols, u)).max().unwrap();
    let least = (0..spread).map(|u| in_span(&on_cols, u)).min().unwrap();
    assert_eq!((least, most), (2, 3), "272 in-span columns over 120");
    assert_eq!(
        (0..spread).map(|u| in_span(&off_cols, u)).max().unwrap(),
        3,
        "off, 80 own units read 3 in span"
    );
    for u in 0..spread {
        let want = match u < units {
            true => Some(super::BUSY_PREFETCH),
            false => Some(super::PREFETCH),
        };
        assert_eq!(on_starts[u], want, "unit {u}");
        assert_eq!(off_starts[u], want, "unit {u}, off");
    }
    // Weights move columns: unit 30 at weight 0 keeps only its first job.
    let mut w = vec![1u32; spread];
    w[30] = 0;
    let (w_cols, ..) = per_unit(&built(Some(&w)));
    assert_eq!(w_cols[30].len(), 2);
    assert_eq!(all(&w_cols), all(&off_cols));
}

#[test]
fn a_wide_product_also_times_one_job_a_unit() {
    use super::{thin_blocks, THIN_BLOCKS};
    // Four columns a unit or fewer: the listed blocks alone.
    assert_eq!(thin_blocks([64, 384], 96), THIN_BLOCKS);
    let halves = thin_blocks([208, 136], 96);
    assert_eq!(
        halves.last(),
        Some(&[1, 104, 2]),
        "all of `K` in two chunks"
    );
    let wide = thin_blocks([512, 1248], 96);
    assert_eq!(wide[..THIN_BLOCKS.len()], THIN_BLOCKS);
    for kq in [8, 16, 32] {
        assert!(wide.contains(&[1, kq, 13]) && wide.contains(&[1, kq, 7]));
    }
}

#[test]
fn thin_runs_give_no_unit_more_than_its_share() {
    use super::thin_runs;
    use crate::matmul::Staging;
    let load = |cols: &mut dyn Iterator<Item = usize>, units: usize| {
        let mut load = vec![0; units];
        for (j, c) in cols.enumerate() {
            load[j % units] += c;
        }
        load.into_iter().max().unwrap()
    };
    for units in [1, 7, 64, 120] {
        for nc in [1, 2, 3] {
            for nt in [
                units + 1,
                units * nc,
                units * nc + 1,
                2 * units * nc + units / 2 + 1,
                1536,
            ] {
                let runs = thin_runs([1, 4, nt], [4, nc], Staging::Slots, units);
                if nt <= units {
                    assert_eq!(runs, None);
                    continue;
                }
                let runs = runs.unwrap();
                let mut next = 0;
                for r in &runs {
                    assert_eq!(r.start, next);
                    assert!(!r.is_empty() && r.len() <= nc, "{r:?} wider than {nc}");
                    next = r.end;
                }
                assert_eq!(next, nt);
                let thin = load(&mut runs.iter().map(|r| r.len()), units);
                assert_eq!(thin, nt.div_ceil(units), "nt {nt} units {units} nc {nc}");
                let [_, bn] = blocks([1, nt], [1, nc], units);
                let whole = load(&mut (0..nt).step_by(bn).map(|j| bn.min(nt - j)), units);
                assert!(whole >= thin);
            }
        }
    }
    assert_eq!(thin_runs([1, 64, 256], [2, 2], Staging::Slots, 120), None);
    assert_eq!(
        thin_runs([1, 64, 256], [64, 2], Staging::SlotsHalf, 120),
        None
    );
    assert_eq!(thin_runs([2, 64, 256], [64, 2], Staging::Slots, 120), None);
    assert_eq!(thin_runs([1, 64, 120], [64, 2], Staging::Slots, 120), None);
}
