//! A grouped product written as dense rows, and the entries of the combine that reads them.

use tt_isa::dm::{record, TILE_DATA, TILE_SLOT};

use crate::tensor::alloc::DramAlloc;
use crate::tensor::work::{Job, Step};
use crate::tensor::{DramTensor, Elem};

/// A grouped product written as dense rows (`RowsWrite`; `docs/guide/storage-formats.md`)
/// on the host, for both writers, at Qwen4's `down` (`[32, 512] @ [512, 2048]`, BFP8, two
/// slots a row) and a width whose runs may cross a slot (33 tile columns):
/// - its reads are the tiled product's, list for list and entry for entry, and its kernels
///   too but for the untilize's pack role;
/// - its writes, run on a host model of each job's L1 -- the run's tiles as the kernel packs
///   them, in face order (`FaceRows`) or as the untilize's row block at `128 n` bytes a row
///   (`Untilize`) -- and of GDDR, put every datum of every page's rows in its dense slot
///   (`index::dense_rows_jobs`' layout) once, from L1 the kernel wrote, and nothing else;
/// - a BF16 result is refused.
#[test]
fn dense_rows_writes_put_each_row_in_its_slot() {
    use crate::matmul::{Fidelity, SrcRoute};
    use std::collections::HashMap;
    use tt_isa::dm::op;
    use tt_isa::format::TileFormat;
    // A scatter's `(at, stride, page, j0, cols)`.
    type Run = (u64, u64, usize, usize, usize);
    let bfp8 = Elem::Packed(TileFormat::BFP8);
    for (pages, ff, n, units) in [(3usize, 512usize, 2048usize, 8usize), (2, 64, 33 * 32, 3)] {
        let blocks = 4;
        let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
        let b = DramTensor::alloc_elem(&mut alloc, blocks * ff, n, bfp8).unwrap();
        let a = DramTensor::alloc(&mut alloc, pages * 32, ff).unwrap();
        let pid = DramTensor::alloc_elem(&mut alloc, pages, 1, Elem::I32).unwrap();
        let route = SrcRoute::edges(a.format(), b.format()).unwrap();
        let work = |alloc: &mut DramAlloc, out, dense, narrow| {
            super::grouped_runs(
                alloc,
                &a,
                &b,
                &pid,
                ff / 32,
                super::Routed::Rows,
                route,
                Fidelity::HiFi2,
                units,
                0,
                out,
                None,
                dense,
                narrow,
            )
        };
        let nt = n / 32;
        let what = format!("{pages} pages of [32, {ff}] @ [{ff}, {n}] on {units} units");
        assert!(
            work(
                &mut alloc,
                crate::matmul::Out::Bf16,
                Some(super::RowsWrite::FaceRows),
                None,
            )
            .is_err(),
            "{what}: a BF16 result is refused"
        );
        // Datum `(page, r, c)` of the product, named.
        let datum = |page: usize, r: usize, c: usize| ((page * 32 + r) << 16 | c) as u32 | 1 << 31;
        for how in [super::RowsWrite::FaceRows, super::RowsWrite::Untilize] {
            // The tiled product the writer's runs are as wide as: the untilize's are today's.
            let narrow = (how == super::RowsWrite::FaceRows).then_some(super::FACE_ROWS_RUN);
            let tiled = work(&mut alloc, crate::matmul::Out::Fp32, None, narrow).unwrap();
            // Each scatter of the tiled product: its job, `(at, stride, page, j0, cols)`.
            let mut runs: Vec<Vec<Run>> = Vec::new();
            for job in &tiled.jobs {
                let mut mine = Vec::new();
                for step in job {
                    let Step::List { entries, .. } = step else {
                        continue;
                    };
                    for (i, e) in entries.iter().enumerate() {
                        if e[0] == record::SCATTER {
                            let first = record::TensorRef::decode([entries[i + 1], entries[i + 2]])
                                .unwrap()
                                .first as usize;
                            assert_eq!([e[3], e[4]], [0, 1], "{what}: one tile row a run");
                            let page = first / nt;
                            mine.push((
                                u64::from(e[1]),
                                u64::from(e[2]),
                                page,
                                e[5] as usize,
                                e[6] as usize,
                            ));
                        }
                    }
                }
                runs.push(mine);
            }
            let what = format!("{what}, {how:?}");
            // As the session builds it: `matmul_grouped` chooses the runs.
            let dense = super::matmul_grouped(
                &mut alloc,
                &a,
                &b,
                &pid,
                ff / 32,
                super::Routed::Rows,
                route,
                Fidelity::HiFi2,
                units,
                0,
                crate::matmul::Out::Fp32,
                None,
                Some(how),
            )
            .unwrap();
            let d = &dense.out;
            assert_eq!(
                d.grid(),
                [pages * 32, nt.div_ceil(32)],
                "{what}: a slot a row"
            );
            assert_eq!(dense.jobs.len(), tiled.jobs.len(), "{what}");
            let mut gddr: HashMap<(u8, u64), u32> = HashMap::new();
            for (j, (dj, tj)) in dense.jobs.iter().zip(&tiled.jobs).enumerate() {
                assert_eq!(dj.len(), tj.len(), "{what}: job {j}'s steps");
                // A block (gather, kernel, writes) fits one packet with its credits, header,
                // launch, waits and barrier (`execution_groups`, `linked_groups`).
                for w in dj.windows(3) {
                    if let [Step::List { entries: g, .. }, Step::Kernel { .. }, Step::List { entries: s, .. }] =
                        w
                    {
                        assert!(
                            g.len() + s.len() + 6 + 8 + 3 <= tt_isa::dm::LIST_MAX as usize,
                            "{what}: job {j}'s block of {} + {} entries fits a packet",
                            g.len(),
                            s.len()
                        );
                    }
                }
                let mut run = runs[j].iter();
                for (ds, ts) in dj.iter().zip(tj) {
                    match (ds, ts) {
                        (
                            Step::List { what: w, entries },
                            Step::List {
                                entries: tiles_entries,
                                ..
                            },
                        ) if !tiles_entries.iter().any(|e| e[0] == record::SCATTER) => {
                            assert_eq!(entries, tiles_entries, "{what}: job {j}'s {w}");
                        }
                        (Step::List { entries, .. }, Step::List { .. }) => {
                            let &(at, stride, page, j0, cols) = run.next().unwrap();
                            // The run's L1 as the kernel packs it.
                            let mut l1: HashMap<u64, u32> = HashMap::new();
                            for k in 0..cols {
                                for r in 0..32 {
                                    for c in 0..32 {
                                        let v = datum(page, r, 32 * (j0 + k) + c);
                                        let addr = match how {
                                            super::RowsWrite::FaceRows => {
                                                let face = 2 * (r / 16) + c / 16;
                                                at + k as u64 * stride
                                                    + 4 * (face * 256 + r % 16 * 16 + c % 16) as u64
                                            }
                                            super::RowsWrite::Untilize => {
                                                at + (r * 128 * cols + 128 * k + 4 * c) as u64
                                            }
                                        };
                                        l1.insert(addr, v);
                                    }
                                }
                            }
                            let writes = entries.len();
                            let want = match how {
                                super::RowsWrite::FaceRows => 64 * cols,
                                // A row's piece in each slot its columns reach.
                                super::RowsWrite::Untilize => {
                                    32 * ((j0 + cols - 1) / 32 - j0 / 32 + 1)
                                }
                            };
                            assert_eq!(writes, want, "{what}: job {j}'s writes");
                            for e in entries {
                                assert_eq!(e[0], op::WRITE, "{what}: job {j}: plain writes");
                                assert_eq!(e[3] % 64, e[4] % 64, "{what}: ends congruent mod 64");
                                assert!(e[5] <= 4096 && e[5] % 64 == 0, "{what}: {e:?}");
                                for w in 0..u64::from(e[5]) / 4 {
                                    let v =
                                        *l1.get(&(u64::from(e[4]) + 4 * w)).unwrap_or_else(|| {
                                            panic!("{what}: job {j} writes L1 not packed")
                                        });
                                    let at = (e[1] as u8, u64::from(e[3]) + 4 * w);
                                    assert!(
                                        gddr.insert(at, v).is_none(),
                                        "{what}: {at:?} written twice"
                                    );
                                }
                            }
                        }
                        (Step::Kernel { roles: dr, .. }, Step::Kernel { roles: tr, .. }) => {
                            let same = match how {
                                super::RowsWrite::FaceRows => 3,
                                super::RowsWrite::Untilize => 2,
                            };
                            assert_eq!(dr[..same], tr[..same], "{what}: job {j}'s kernel");
                            if how == super::RowsWrite::Untilize {
                                assert_ne!(dr[2], tr[2], "{what}: the untilize's pack");
                            }
                        }
                        _ => panic!("{what}: job {j}: steps differ in kind"),
                    }
                }
            }
            assert_eq!(gddr.len(), pages * 32 * n, "{what}: every datum once");
            for page in 0..pages {
                for r in 0..32 {
                    for c in 0..n {
                        let slot = d.tile(32 * page + r, c / 1024);
                        let at = slot.offset() + TILE_DATA + 4 * (c % 1024) as u64;
                        assert_eq!(
                            gddr.get(&(slot.channel().index(), at)),
                            Some(&datum(page, r, c)),
                            "{what}: page {page} row {r} column {c}"
                        );
                    }
                }
            }
            drop(dense.out);
            alloc.reclaim();
        }
    }
}

/// The mover entries of a Qwen4-shaped layer chunk's combine, on the busiest unit, from the
/// host's job lists with records expanded: today's (`down` tiled, eight face-row selects)
/// against the dense rows' (`down` written dense, eight dense selects). `t` 1,024, `k` 8, `H`
/// 2,048, 256 experts of `ff` 512 (pages as `route_pages` makes them: `t k / 32 + E`), 120
/// units. Card time outside products follows entries (~0.18 us an entry). Prints;
/// `cargo test -p tt-kernels --lib combine_entry_census -- --ignored --nocapture`.
#[test]
#[ignore = "a census: prints entry counts, checks nothing"]
fn combine_entry_census() {
    use crate::matmul::{Fidelity, SrcRoute};
    use tt_isa::dm::op;
    use tt_isa::format::TileFormat;
    let (t, k, h, experts, ff, units) = (1024usize, 8usize, 2048usize, 256usize, 512usize, 120);
    let pages = (t * k).div_ceil(32) + experts;
    // Per unit: B reads, B tilizes, B other entries, NC writes, kernels.
    #[derive(Default, Clone, Copy, Debug)]
    struct Count {
        reads: usize,
        tilizes: usize,
        other: usize,
        writes: usize,
        kernels: usize,
    }
    fn count_into(c: &mut Count, entries: &[[u32; 8]], side_nc: Option<bool>) {
        let mut i = 0;
        while i < entries.len() {
            let n = record::len(entries[i][0]);
            let mut one = |e: [u32; 8]| {
                match e[0] {
                    op::WRITE => c.writes += 1,
                    _ if side_nc == Some(true) => c.writes += 1,
                    op::READ => c.reads += 1,
                    op::TILIZE => c.tilizes += 1,
                    _ => c.other += 1,
                }
                Ok(())
            };
            if n == 1 {
                one(entries[i]).unwrap();
            } else {
                record::expand(&entries[i..i + n], &mut one).unwrap();
            }
            i += n;
        }
    }
    let census = |jobs: &[Job], times: usize| -> Vec<Count> {
        let width = units.min(jobs.len()).max(1);
        let mut per = vec![Count::default(); width];
        for (j, job) in jobs.iter().enumerate() {
            let c = &mut per[j % width];
            for step in job {
                match step {
                    Step::List { entries, .. } => count_into(c, entries, None),
                    Step::Kernel { .. } => c.kernels += 1,
                    Step::Transfer { batches, .. } => {
                        for b in batches {
                            count_into(c, &b.read, Some(false));
                            count_into(c, &b.write, Some(true));
                        }
                    }
                }
            }
        }
        for c in &mut per {
            *c = Count {
                reads: c.reads * times,
                tilizes: c.tilizes * times,
                other: c.other * times,
                writes: c.writes * times,
                kernels: c.kernels * times,
            };
        }
        per
    };
    let show = |what: &str, per: &[Count]| {
        let b = |c: &Count| c.reads + c.tilizes + c.other;
        let busy_b = per.iter().max_by_key(|c| b(c)).unwrap();
        let busy_nc = per.iter().max_by_key(|c| c.writes).unwrap();
        let total = per.iter().fold(Count::default(), |a, c| Count {
            reads: a.reads + c.reads,
            tilizes: a.tilizes + c.tilizes,
            other: a.other + c.other,
            writes: a.writes + c.writes,
            kernels: a.kernels + c.kernels,
        });
        println!(
            "{what}: {} units; busiest B {} (reads {}, tilizes {}, other {}), busiest NC {} \
             writes; total B reads {}, tilizes {}, other {}, NC writes {}, kernels {}",
            per.len(),
            b(busy_b),
            busy_b.reads,
            busy_b.tilizes,
            busy_b.other,
            busy_nc.writes,
            total.reads,
            total.tilizes,
            total.other,
            total.writes,
            total.kernels
        );
    };
    let mut alloc = DramAlloc::new(&tt_isa::dram::Dram::FULL);
    let bfp8 = Elem::Packed(TileFormat::BFP8);
    let b = DramTensor::alloc_elem(&mut alloc, experts * ff, h, bfp8).unwrap();
    let a = DramTensor::alloc(&mut alloc, pages * 32, ff).unwrap();
    let pid = DramTensor::alloc_elem(&mut alloc, pages, 1, Elem::I32).unwrap();
    let route = SrcRoute::edges(a.format(), b.format()).unwrap();
    let down = |alloc: &mut DramAlloc, dense| {
        super::matmul_grouped(
            alloc,
            &a,
            &b,
            &pid,
            ff / 32,
            super::Routed::Rows,
            route,
            Fidelity::HiFi2,
            units,
            0,
            crate::matmul::Out::Fp32,
            None,
            dense,
        )
        .unwrap()
    };
    let idx = DramTensor::alloc_elem(&mut alloc, 1, t, Elem::I32).unwrap();
    let out = DramTensor::alloc(&mut alloc, t, h).unwrap();
    let tiled = down(&mut alloc, None);
    show("(c) down, tiled", &census(&tiled.jobs, 1));
    let faces = crate::index::select_rows_jobs(&tiled.out, &idx, 1, &out, units).unwrap();
    show("(a) 8 face-row selects", &census(&faces, k));
    for how in [super::RowsWrite::FaceRows, super::RowsWrite::Untilize] {
        let dense = down(&mut alloc, Some(how));
        show(&format!("(c) down, dense {how:?}"), &census(&dense.jobs, 1));
        if how == super::RowsWrite::Untilize {
            let picks =
                crate::index::select_dense_jobs(&dense.out, pages * 32, &idx, &out, units).unwrap();
            show("(b) 8 dense selects", &census(&picks, k));
            let picks = DramTensor::alloc_elem(&mut alloc, t, k, Elem::I32).unwrap();
            let fused =
                super::combine_dense_jobs(&dense.out, pages * 32, &picks, None, &out, units)
                    .unwrap();
            show("(d) the fused combine", &census(&fused, 1));
            let (w, _) = super::combine_width(k).unwrap();
            let half = 2 * TILE_SLOT + (k * w) as u64 * 4096 + 64 + w as u64 * TILE_SLOT;
            let arena = crate::l1::arena();
            println!(
                "(d) blocks of up to {w} tile columns; L1 a unit {} bytes (two halves of \
                 {half}) of the arena's {}",
                2 * half,
                arena.end - arena.base
            );
        }
    }
}
