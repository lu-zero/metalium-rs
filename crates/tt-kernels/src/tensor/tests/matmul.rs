//! What products read, and when.

use tt_isa::dm::{record, TILE_SLOT};
use tt_isa::dram::Dram;

use super::{pair, reference, same_jobs, DRAMS};
use crate::tensor::alloc::DramAlloc;
use crate::tensor::work::{Job, Step};
use crate::tensor::{DramTensor, Elem};

#[test]
fn matmul_records_expand_to_the_old_lists() {
    use crate::matmul::{Fidelity, SrcRoute};
    let cases = [
        ([64, 784], false, [784, 128], false),
        ([64, 128], false, [128, 10], false),
        ([64, 10], false, [128, 10], true),
        ([64, 128], true, [64, 10], false),
        ([37, 45], true, [37, 70], false),
        ([96, 320], false, [320, 288], false),
    ];
    for mask in DRAMS {
        let dram = Dram::from_usable_mask(mask);
        for (sa, ta, sb, tb) in cases {
            for units in [1, 3, 8] {
                let [(mut a1, t1), (mut a2, t2)] = pair(&dram, &[sa, sb]);
                let route = SrcRoute::Tf32FromFp32;
                let f = Fidelity::HiFi4;
                let got = super::matmul_dram(
                    &mut a1, &t1[0], ta, &t1[1], tb, route, f, units, false, false,
                )
                .unwrap();
                let want = reference::matmul_dram(&mut a2, &t2[0], ta, &t2[1], tb, route, f, units)
                    .unwrap();
                assert_eq!(got.out, want.out);
                same_jobs(
                    &got.jobs,
                    &want.jobs,
                    &format!("{sa:?}@{sb:?} {mask:#x} {units}"),
                );
            }
        }
    }
}

/// What a decode step's `m = 1` products ask of GDDR, from the jobs
/// `matmul_dram` builds (`docs/guide/matmul.md`): jobs, the rounds the
/// busiest unit runs, and the bytes its gathers read of `A` and of `B`.
/// `cargo test -p tt-kernels decode_products -- --nocapture` prints the table.
#[test]
fn resident_a_is_read_once_a_unit() {
    use crate::matmul::{Fidelity, SrcRoute};
    let units = 120;
    let count = |k: usize, n: usize, resident_a: bool| {
        let mut alloc = DramAlloc::new(&Dram::FULL);
        let a = DramTensor::alloc(&mut alloc, 1, k).unwrap();
        let b = DramTensor::alloc(&mut alloc, k, n).unwrap();
        let reads = super::Reads {
            thin: true,
            resident_a,
            unpack_b: false,
            packed_a: None,
            stacked_a: None,
            stream_k: false,
            stream_prefetch: false,
            prefetch_units: [usize::MAX; 2],
            block_stream: super::BlockStream::Off,
            reuse: super::Reuse::Off,
            out: crate::matmul::Out::Fp32,
        };
        let work = super::matmul_dram_limited(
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
            reads,
        )
        .unwrap();
        let mut per_unit = vec![crate::profile_mode::OpBytes::default(); units];
        for (j, job) in work.jobs.iter().enumerate() {
            for step in job {
                if let Step::List { entries, .. } = step {
                    per_unit[j % units].count(entries);
                }
            }
        }
        (work.jobs, per_unit)
    };
    // `gate|up` (three rounds on some units), `q` (one), `down` (K-blocked: never resident).
    for [k, n] in [[2048, 16384], [2048, 2048], [8192, 2048]] {
        let (jobs, off) = count(k, n, false);
        let (resident_jobs, on) = count(k, n, true);
        assert_eq!(jobs.len(), resident_jobs.len());
        // The thin `A` of `K` whole: one `1024 + 64`-byte read a tile.
        let a_once = (k as u64 / 32) * (1024 + 64);
        for u in 0..units {
            let (off, on) = (off[u], on[u]);
            assert_eq!(on.b, off.b, "[{k}, {n}] unit {u}: B unchanged");
            if k == 8192 || off.a == 0 {
                assert_eq!(on, off, "[{k}, {n}] unit {u}");
            } else {
                assert_eq!(on.a, a_once, "[{k}, {n}] unit {u}: A once");
                assert_eq!(off.reads - on.reads, (off.a - a_once) / 1088, "unit {u}");
            }
        }
    }
}

/// A packed `A` ([`super::pack_row`]) is read as its `K / 1024` packed tiles on a unit's first
/// block, and not at all on its later ones; `B` is read as before. Without it, each block
/// reads `K / 32` thin `A` tiles (once a unit with `resident_a`).
#[test]
fn a_packed_a_is_read_in_k_over_1024_tiles() {
    use crate::matmul::{Fidelity, SrcRoute};
    let units = 64;
    for (k, n, limit) in [
        (2048, 6144, None),
        (2048, 16384, None),
        (8192, 2048, Some(64)),
        (8192, 2048, None),
    ] {
        let reads_per_unit = |packed: bool| {
            let mut alloc = DramAlloc::new(&Dram::FULL);
            let a = DramTensor::alloc(&mut alloc, 1, k).unwrap();
            let b = DramTensor::alloc(&mut alloc, k, n).unwrap();
            let p = DramTensor::alloc(&mut alloc, k / 32, 32).unwrap();
            let work = super::matmul_dram_limited(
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
                limit.and_then(std::num::NonZeroUsize::new),
                super::Reads {
                    thin: true,
                    resident_a: true,
                    unpack_b: false,
                    packed_a: packed.then_some(&p),
                    stacked_a: None,
                    stream_k: false,
                    stream_prefetch: false,
                    prefetch_units: [usize::MAX; 2],
                    block_stream: super::BlockStream::Off,
                    reuse: super::Reuse::Off,
                    out: crate::matmul::Out::Fp32,
                },
            )
            .unwrap();
            let mut per_unit = vec![crate::profile_mode::OpBytes::default(); units];
            for (j, job) in work.jobs.iter().enumerate() {
                for step in job {
                    if let Step::List { entries, .. } = step {
                        per_unit[j % units].count(entries);
                    }
                }
            }
            per_unit
        };
        let (off, on) = (reads_per_unit(false), reads_per_unit(true));
        if k == 8192 && limit.is_none() {
            // Packed, `down` fits two K blocks of 128, not four of 64: its partial written
            // once and read back once, not three times.
            let kc = super::packed_k_block(256, None, SrcRoute::Tf32FromFp32, Fidelity::HiFi4);
            assert_eq!(kc.unwrap(), 128);
        }
        let kt = k as u64 / 32;
        for u in 0..units {
            let (off, on) = (off[u], on[u]);
            assert_eq!(on.b, off.b, "[{k}, {n}] unit {u}: B unchanged");
            // Thin `A`, `K` tiles (once a unit with `K` whole), against the packed tiles; and
            // each K block after the first reads its partial back (`down` unlimited: four
            // thin blocks of 64, two packed of 128).
            let (thin_blocks, packed_blocks) = match (k, limit) {
                (8192, Some(_)) => (4, 4),
                (8192, None) => (4, 2),
                _ => (1, 1),
            };
            let packed_tiles = if k == 8192 { kt / 32 } else { kt.div_ceil(32) };
            assert_eq!(
                off.reads - on.reads,
                kt - packed_tiles + (thin_blocks - packed_blocks),
                "[{k}, {n}] unit {u}"
            );
        }
    }
}

/// A BF16 `A` packed ([`super::pack_row`], roadmap W1) is read as its `K / 1024` packed tiles,
/// a [`TILE_SLOT`] each (`READ_RUN`), where unpacked it reads `K / 32` whole BF16 tiles; `B`
/// is read as before. `down`'s K blocks are the FP32 row's: the packed ring is FP32 slots
/// whatever `A`'s format.
#[test]
fn a_packed_bf16_a_is_read_in_k_over_1024_tiles() {
    use crate::matmul::{Fidelity, SrcRoute};
    use tt_isa::dm::BF16_TILE_SLOT;
    use tt_isa::format::TileFormat;
    let units = 64;
    let route = SrcRoute::edges(TileFormat::BF16, TileFormat::FP32).unwrap();
    assert_eq!(route.packed_row_bytes(), 32);
    assert_eq!(route.packed_row_slots().a, TILE_SLOT);
    let fp32 = super::packed_k_block(256, None, SrcRoute::Tf32FromFp32, Fidelity::HiFi4);
    let bf16 = super::packed_k_block(256, None, route, Fidelity::HiFi4);
    assert_eq!(bf16.unwrap(), fp32.unwrap());
    for (k, n, limit) in [
        (2048, 6144, None),
        (2048, 16384, None),
        (8192, 2048, Some(64)),
        (8192, 2048, None),
    ] {
        let reads_per_unit = |packed: bool| {
            let mut alloc = DramAlloc::new(&Dram::FULL);
            let a = DramTensor::alloc_elem(&mut alloc, 1, k, Elem::BF16).unwrap();
            let b = DramTensor::alloc(&mut alloc, k, n).unwrap();
            let p = DramTensor::alloc(&mut alloc, k / 32, 32).unwrap();
            let work = super::matmul_dram_limited(
                &mut alloc,
                &a,
                false,
                &b,
                false,
                route,
                Fidelity::HiFi4,
                units,
                false,
                false,
                limit.and_then(std::num::NonZeroUsize::new),
                super::Reads {
                    thin: false,
                    resident_a: true,
                    unpack_b: false,
                    packed_a: packed.then_some(&p),
                    stacked_a: None,
                    stream_k: false,
                    stream_prefetch: false,
                    prefetch_units: [usize::MAX; 2],
                    block_stream: super::BlockStream::Off,
                    reuse: super::Reuse::Off,
                    out: crate::matmul::Out::Fp32,
                },
            )
            .unwrap();
            let mut per_unit = vec![crate::profile_mode::OpBytes::default(); units];
            for (j, job) in work.jobs.iter().enumerate() {
                for step in job {
                    if let Step::List { entries, .. } = step {
                        per_unit[j % units].count(entries);
                    }
                }
            }
            per_unit
        };
        let (off, on) = (reads_per_unit(false), reads_per_unit(true));
        // `K` whole: the packed tiles once a unit, against the whole BF16 tiles.
        if k == 8192 {
            continue;
        }
        let packed_tiles = (k as u64 / 32).div_ceil(32);
        for u in 0..units {
            let (off, on) = (off[u], on[u]);
            assert_eq!(on.b, off.b, "[{k}, {n}] unit {u}: B unchanged");
            assert_eq!(
                on.a, 0,
                "[{k}, {n}] unit {u}: the gather leaves A to the packed row"
            );
            if off.b == 0 {
                continue;
            }
            assert_eq!(off.a % BF16_TILE_SLOT, 0, "[{k}, {n}] unit {u}");
            assert_eq!(
                on.read,
                on.b + packed_tiles * TILE_SLOT,
                "[{k}, {n}] unit {u}"
            );
            assert_eq!(
                off.reads - on.reads,
                off.a / BF16_TILE_SLOT - packed_tiles,
                "[{k}, {n}] unit {u}"
            );
        }
    }
}

/// A product of four rows streamed in blocks of one tile row: each unit's first job, and only it,
/// has its first two chunks' `B` read ahead, each chunk's record split in two (`B`'s ahead, `A`'s in
/// place) with the first waiting for both; between them the records read what they read whole.
#[test]
fn a_units_first_block_reads_two_chunks_of_its_b_ahead() {
    use crate::matmul::{Fidelity, SrcRoute};
    use tt_isa::dm::{op, WAIT_PREFETCH};
    let (units, k, n) = (4, 1024, 512);
    let mut alloc = DramAlloc::new(&Dram::FULL);
    let a = DramTensor::alloc(&mut alloc, 4, k).unwrap();
    let b = DramTensor::alloc(&mut alloc, k, n).unwrap();
    let into = DramTensor::alloc(&mut alloc, 4, n).unwrap();
    let mut jobs = |busy: &[Option<u64>]| {
        super::matmul_dram_prefetching_into(
            &mut alloc,
            &a,
            false,
            &b,
            false,
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi2,
            units,
            false,
            false,
            None,
            super::Reads {
                thin: true,
                resident_a: true,
                unpack_b: false,
                packed_a: None,
                stacked_a: None,
                stream_k: false,
                stream_prefetch: false,
                prefetch_units: [usize::MAX; 2],
                block_stream: super::BlockStream::Fixed([1, 8, 2]),
                reuse: super::Reuse::Off,
                out: crate::matmul::Out::Fp32,
            },
            &[],
            units,
            busy,
            &[],
            None,
            Some(&into),
        )
        .unwrap()
        .0
        .jobs
    };
    let data = tt_isa::l1::DATA;
    let records = |job: &Job| -> Vec<Vec<[u32; 8]>> {
        job.iter()
            .filter_map(|s| match s {
                Step::List { entries, .. } => Some(entries.clone()),
                _ => None,
            })
            .collect()
    };
    let plain = jobs(&[]);
    let ahead = jobs(&vec![Some(data.base); units]);
    assert_eq!((plain.len(), ahead.len()), (8, 8), "two blocks a unit");
    for (j, (p, q)) in plain.iter().zip(&ahead).enumerate() {
        let (p, q) = (records(p), records(q));
        if j >= units {
            assert_eq!(p[0], q[0], "job {j} is not a unit's first");
            assert_eq!(p.len(), q.len());
            continue;
        }
        assert_eq!(q.len(), p.len() + 1, "one list more");
        let early = &q[0];
        assert_eq!(early.len(), 10, "two records");
        for c in 0..2 {
            // The chunks' gathers are every other list, a chunk's scatter between them.
            let (whole, kept) = (&p[2 * c], &q[1 + 2 * c]);
            let g = whole.iter().position(|e| e[0] == record::GATHER).unwrap();
            let (mut b_only, mut a_only) = (whole[g], whole[g]);
            b_only[1] |= record::GATHER_A_RESIDENT | record::GATHER_PREFETCH;
            a_only[1] |= record::GATHER_B_RESIDENT;
            assert_eq!(early[5 * c], b_only, "job {j}, chunk {c}");
            assert_eq!(kept[g], a_only, "job {j}, chunk {c}");
            assert_eq!(early[5 * c + 1..5 * c + 5], whole[g + 1..g + 5]);
            let waits = kept.last().unwrap()[..2] == [op::WAIT, WAIT_PREFETCH];
            assert_eq!(waits, c == 0, "job {j}, chunk {c}");
        }
        assert_eq!(p[4..], q[5..], "the later chunks");
        // Both halves end at the arena's end.
        let half = u64::from(early[0][3] - early[5][3]);
        assert_eq!(u64::from(early[0][3]) + half, data.end);
    }
    // An op before that planned into the ring's lower half alone: the first chunk, in the upper, is
    // read ahead. One that planned over both halves, or one not known: neither is, the
    // records what they were.
    let lower = u64::from(records(&plain[0])[2][0][3]);
    let mut some = vec![Some(data.end); units];
    some[1] = Some(lower + 64);
    some[2] = Some(lower);
    some[3] = None;
    for (j, (p, q)) in plain.iter().zip(&jobs(&some)).enumerate() {
        let (p, q) = (records(p), records(q));
        if j == 1 {
            assert_eq!(q.len(), p.len() + 1, "job {j}");
            assert_eq!(q[0].len(), 5, "one record");
            assert!(u64::from(q[0][0][3]) >= lower + 64, "the upper half's");
            assert_eq!(q[1].last().unwrap()[..2], [op::WAIT, WAIT_PREFETCH]);
            assert_eq!(p[1..], q[2..], "the second chunk and later");
        } else if j == 2 {
            assert_eq!(q.len(), p.len() + 1, "job {j}");
            assert_eq!(q[0].len(), 10, "two records");
        } else {
            assert_eq!(p, q, "job {j}");
        }
    }
}

/// A streamed one-row product: a job a column, each its `K` in an even number of chunks
/// (at least [`super::MIN_STREAM_CHUNKS`]) in alternating halves, every chunk's gather reading
/// only `B` (its `K` range: each `B` tile once) but a unit's first, which reads the packed
/// `A`; and only each column's last chunk writes.
#[test]
fn a_units_first_job_reads_its_b_ahead_where_the_ops_before_plan_below_it() {
    use crate::matmul::{Fidelity, SrcRoute};
    use tt_isa::dm::{op, TILE_SLOT, WAIT_PREFETCH};
    let units = 8;
    let (k, n) = (2048, 1024);
    let mut alloc = DramAlloc::new(&Dram::FULL);
    let a = DramTensor::alloc(&mut alloc, 1, k).unwrap();
    let b = DramTensor::alloc(&mut alloc, k, n).unwrap();
    let bt = DramTensor::alloc(&mut alloc, n, k).unwrap();
    let p = DramTensor::alloc(&mut alloc, k / 32, 32).unwrap();
    let mut jobs = |busy: &[Option<u64>], b_transposed: bool| {
        super::matmul_dram_prefetching(
            &mut alloc,
            &a,
            false,
            if b_transposed { &bt } else { &b },
            b_transposed,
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
            &[],
            units,
            busy,
            &[],
            None,
        )
        .unwrap()
        .0
        .jobs
    };
    let ahead =
        |job: &Job| matches!(&job[0], Step::List { what, .. } if *what == super::BUSY_PREFETCH);
    let data = tt_isa::l1::DATA;
    // Every unit free below the arena's top: each unit's first job, and only it, reads ahead.
    let all = jobs(&vec![Some(data.base); units], false);
    assert!(all.len() > units, "more than a job a unit");
    for (j, job) in all.iter().enumerate() {
        assert_eq!(ahead(job), j < units, "job {j}");
        if j >= units {
            continue;
        }
        let (
            Step::List { entries: early, .. },
            Step::List {
                entries: gather, ..
            },
        ) = (&job[0], &job[1])
        else {
            unreachable!("two lists first")
        };
        assert_eq!(early.len(), 5, "the GATHER and its operands");
        assert_eq!(early[0][0], record::GATHER);
        assert_ne!(early[0][1] & record::GATHER_PREFETCH, 0, "flagged");
        assert_eq!(gather.last().unwrap()[..2], [op::WAIT, WAIT_PREFETCH]);
        assert!(gather.iter().all(|e| e[0] != record::GATHER));
        // `B`'s ring ends at the arena's end.
        let [kt, cols] = [k as u64 / 32, early[0][7] as u64];
        assert_eq!(early[0][3] as u64 + kt * cols * TILE_SLOT, data.end);
    }
    // Where an op before planned up into `B`'s ring, or is not known, or `B` is read
    // transposed by the mover: no unit reads ahead.
    let mut some = vec![Some(data.end); units];
    some[3] = Some(data.base);
    some[5] = None;
    let mixed = jobs(&some, false);
    for (j, job) in mixed.iter().enumerate() {
        assert_eq!(ahead(job), j == 3, "job {j}");
    }
    assert!(jobs(&vec![Some(data.base); units], true)
        .iter()
        .all(|j| !ahead(j)));
    assert!(jobs(&[], false).iter().all(|j| !ahead(j)));
}

#[test]
fn a_streamed_column_reads_its_k_in_chunks() {
    use crate::matmul::{Fidelity, SrcRoute};
    let units = 64;
    // `down`'s `K` (blocked anyway), and shorter ones under a block limit.
    for (k, n, limit) in [
        (8192, 2048, None),
        (2048, 6144, Some(16)),
        (1056, 200, Some(9)),
    ] {
        let mut alloc = DramAlloc::new(&Dram::FULL);
        let a = DramTensor::alloc(&mut alloc, 1, k).unwrap();
        let b = DramTensor::alloc(&mut alloc, k, n).unwrap();
        let p = DramTensor::alloc(&mut alloc, k / 32, 32).unwrap();
        let work = super::matmul_dram_limited(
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
            limit.and_then(std::num::NonZeroUsize::new),
            super::Reads {
                thin: true,
                resident_a: true,
                unpack_b: false,
                packed_a: Some(&p),
                stacked_a: None,
                stream_k: true,
                stream_prefetch: false,
                prefetch_units: [usize::MAX; 2],
                block_stream: super::BlockStream::Off,
                reuse: super::Reuse::Off,
                out: crate::matmul::Out::Fp32,
            },
        )
        .unwrap();
        let (kt, nt) = (k / 32, n.div_ceil(32));
        assert_eq!(work.jobs.len(), nt, "[{k}, {n}]: a job a column");
        let mut first_on_unit = vec![true; units];
        let mut b_tiles = 0;
        for (j, job) in work.jobs.iter().enumerate() {
            let chunks = job.len() / 3;
            assert!(
                chunks >= super::MIN_STREAM_CHUNKS && chunks % 2 == 0,
                "{chunks} chunks"
            );
            for (c, step) in job.chunks(3).enumerate() {
                let [Step::List {
                    entries: gather, ..
                }, Step::Kernel { half, .. }, Step::List {
                    entries: scatter, ..
                }] = step
                else {
                    panic!("a chunk is a gather, a kernel and a scatter");
                };
                assert_eq!(
                    *half,
                    Some((c % 2) as u8),
                    "[{k}, {n}] column {j} chunk {c}"
                );
                assert_eq!(scatter.is_empty(), c + 1 < chunks, "only the last writes");
                let reads_a = gather[0][0] == record::READ_RUN;
                assert_eq!(reads_a, std::mem::take(&mut first_on_unit[j % units]));
                let mut counted = crate::profile_mode::OpBytes::default();
                counted.count(gather);
                assert_eq!(counted.a, 0);
                b_tiles += counted.b / tt_isa::dm::TILE_SLOT;
            }
        }
        assert_eq!(b_tiles, (kt * nt) as u64, "[{k}, {n}]: every B tile once");
    }
}

#[test]
fn a_streamed_product_s_idle_units_read_their_columns_first_two_chunks_ahead() {
    use crate::matmul::{Fidelity, SrcRoute};
    let (units, spread) = (64, 120);
    let prefetch: Vec<usize> = (units..spread).collect();
    let tiles = |entries: &[[u32; 8]]| {
        let mut counted = crate::profile_mode::OpBytes::default();
        counted.count(entries);
        counted.b / tt_isa::dm::TILE_SLOT
    };
    // `down` (1.7B), and a short `K` under a block limit with fewer columns than idle units;
    // a streamed product takes at most its own count (40) of the 56.
    for (k, n, limit) in [(8192, 2048, None), (1056, 200, Some(9))] {
        for on in [true, false] {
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
                limit.and_then(std::num::NonZeroUsize::new),
                super::Reads {
                    thin: true,
                    resident_a: true,
                    unpack_b: false,
                    packed_a: Some(&p),
                    stacked_a: None,
                    stream_k: true,
                    stream_prefetch: on,
                    prefetch_units: [usize::MAX, 40],
                    block_stream: super::BlockStream::Off,
                    reuse: super::Reuse::Off,
                    out: crate::matmul::Out::Fp32,
                },
                &prefetch,
                spread,
                &[],
                &[],
                None,
            )
            .unwrap();
            let (kt, nt) = ((k / 32) as u64, n.div_ceil(32));
            let mut columns = 0;
            let mut ahead = Vec::new();
            for (slot, job) in work.jobs.iter().enumerate().filter(|(_, j)| !j.is_empty()) {
                let (pre, rest) = match job.first() {
                    Some(Step::List {
                        what: super::PREFETCH,
                        entries,
                    }) => (Some(tiles(entries)), &job[1..]),
                    _ => (None, &job[..]),
                };
                let mut read = pre.unwrap_or(0);
                let mut first_two = 0;
                for (c, step) in rest.chunks(3).enumerate() {
                    let [Step::List {
                        entries: gather, ..
                    }, Step::Kernel { half, .. }, Step::List { .. }] = step
                    else {
                        panic!("a chunk is a gather, a kernel and a scatter");
                    };
                    assert_eq!(*half, Some((c % 2) as u8), "slot {slot} chunk {c}");
                    if c < 2 {
                        first_two += tiles(gather);
                    }
                    read += tiles(gather);
                }
                assert_eq!(read, kt, "[{k}, {n}] slot {slot}: its column's B once");
                if let Some(pre) = pre {
                    assert_eq!(first_two, 0, "[{k}, {n}] slot {slot}: chunks 0-1 ahead");
                    assert!(
                        pre < kt,
                        "[{k}, {n}] slot {slot}: only the ring's two halves"
                    );
                    ahead.push(slot);
                }
                columns += 1;
            }
            assert_eq!(columns, nt, "[{k}, {n}]: a job a column");
            if on {
                assert_eq!(dealt, Some(spread));
                let want: Vec<usize> = prefetch.iter().copied().take(nt.min(40)).collect();
                assert_eq!(ahead, want, "[{k}, {n}]: the idle units' columns");
            } else {
                assert_eq!(dealt, None);
                assert!(ahead.is_empty());
            }
        }
    }
}

#[test]
fn decode_products_jobs_rounds_and_bytes() {
    use crate::matmul::{Fidelity, SrcRoute};
    use tt_isa::dm::TILE_SLOT;
    let units = 120;
    // name, [k, n], B transposed (the tied head reads the table transposed)
    let shapes = [
        ("q/k/v/o", [2048, 2048], false),
        ("gate/up", [2048, 8192], false),
        ("down", [8192, 2048], false),
        ("head", [2048, 49152], true),
        // `Llama::fused`'s products (1.7B): `q|k|v` and `gate|up` as one each.
        ("qkv", [2048, 6144], false),
        ("gate|up", [2048, 16384], false),
    ];
    let mut rows = Vec::new();
    for (name, [k, n], bt) in shapes {
        let mut alloc = DramAlloc::new(&Dram::FULL);
        let a = DramTensor::alloc(&mut alloc, 1, k).unwrap();
        let b = match bt {
            true => DramTensor::alloc(&mut alloc, n, k),
            false => DramTensor::alloc(&mut alloc, k, n),
        }
        .unwrap();
        let work = super::matmul_dram(
            &mut alloc,
            &a,
            false,
            &b,
            bt,
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            units,
            false,
            true,
        )
        .unwrap();
        let (mut a_bytes, mut b_bytes, mut gathers) = (0u64, 0u64, 0usize);
        let (mut a_whole, mut gather_reads) = (0u64, 0u64);
        // The profile mode's count of the same lists, records expanded.
        let mut counted = crate::profile_mode::OpBytes::default();
        let mut per_unit = vec![0usize; units];
        for (j, job) in work.jobs.iter().enumerate() {
            per_unit[j % units] += 1;
            for step in job {
                let Step::List { entries, .. } = step else {
                    continue;
                };
                counted.count(entries);
                for e in entries.iter().filter(|e| e[0] == record::GATHER) {
                    let kt = u64::from(record::gather_kt(e[1]));
                    let [rows, cols] = [u64::from(e[5]), u64::from(e[7])];
                    // A thin last tile row reads through row `r` of face 1.
                    let r = u64::from(e[1] >> record::GATHER_ROWS_SHIFT & 0x1f);
                    let last = if r == 0 { TILE_SLOT } else { 1024 + 64 * r };
                    a_bytes += ((rows - 1) * TILE_SLOT + last) * kt;
                    a_whole += rows * TILE_SLOT * kt;
                    b_bytes += kt * cols * TILE_SLOT;
                    gather_reads += (rows + cols) * kt;
                    gathers += 1;
                }
            }
        }
        // The counter agrees with the headers, operand by operand; the control is `A` read as
        // whole tiles, which a thin product's count must not match.
        assert_eq!((counted.a, counted.b), (a_bytes, b_bytes), "{name}");
        assert_ne!(
            counted.a, a_whole,
            "{name}: thin reads counted as whole tiles"
        );
        assert!(counted.reads >= gather_reads, "{name}");
        assert!(counted.read >= a_bytes + b_bytes, "{name}");
        let plan = crate::matmul::plan_in(
            [1, k, n],
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            crate::matmul::Staging::Slots,
        )
        .unwrap()
        .tiles;
        let busy = per_unit.iter().filter(|&&n| n > 0).count();
        let rounds = *per_unit.iter().max().unwrap();
        let two = per_unit.iter().filter(|&&n| n > 1).count();
        rows.push(format!(
            "{name:8} plan {plan:?} jobs {:4} gathers {gathers:4} busy {busy:3} rounds {rounds} \
             (units with >1 job: {two:3}) A {:6.1} MB  B {:6.1} MB  A share {:4.1}%  \
             reads {:6} written {:5.2} MB",
            work.jobs.len(),
            a_bytes as f64 / 1e6,
            b_bytes as f64 / 1e6,
            100.0 * a_bytes as f64 / (a_bytes + b_bytes) as f64,
            counted.reads,
            counted.write as f64 / 1e6,
        ));
        // `B`'s whole tiles are read once: blocks never share a column.
        assert_eq!(b_bytes, (k as u64 / 32) * (n as u64 / 32) * TILE_SLOT);
    }
    println!("{}", rows.join("\n"));
}
