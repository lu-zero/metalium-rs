//! Blocked products' jobs, programs and plans.

use tt_isa::dm::record;
use tt_isa::dram::Dram;

use crate::matmul::{self, Fidelity, SrcRoute, Staging};
use crate::tensor::alloc::DramAlloc;
use crate::tensor::matmul_dram::block_model::blocked_paths_model;
use crate::tensor::matmul_dram::block_stream::block_stream_choice;
use crate::tensor::matmul_dram::k_blocks::k_block_size;
use crate::tensor::matmul_dram::matmul_dram_limited;
use crate::tensor::matmul_dram::reads::{BlockStream, Reads, Reuse};
use crate::tensor::work::{blocks, Step, Work};
use crate::tensor::DramTensor;

fn reads(mode: BlockStream) -> Reads<'static> {
    Reads {
        thin: true,
        resident_a: true,
        unpack_b: true,
        packed_a: None,
        stacked_a: None,
        stream_k: false,
        stream_prefetch: false,
        prefetch_units: [usize::MAX; 2],
        block_stream: mode,
        reuse: Reuse::Off,
        out: crate::matmul::Out::Fp32,
    }
}

fn work(mkn: [usize; 3], units: usize, mode: BlockStream) -> Work {
    let [m, k, n] = mkn;
    let mut alloc = DramAlloc::new(&Dram::FULL);
    let a = DramTensor::alloc(&mut alloc, m, k).unwrap();
    let b = DramTensor::alloc(&mut alloc, k, n).unwrap();
    matmul_dram_limited(
        &mut alloc,
        &a,
        false,
        &b,
        false,
        SrcRoute::Tf32FromFp32,
        Fidelity::HiFi4,
        units,
        false,
        true,
        None,
        reads(mode),
    )
    .unwrap()
}

#[test]
fn a_blocked_job_reads_its_strips_once_and_writes_its_block_once() {
    // 8 x 16 x 13 tiles, ragged along `N` against 3 x 5 blocks.
    let [mt, kt, nt] = [8, 16, 13];
    let [mb, kq, nb] = [3, 4, 5];
    let work = work(
        [mt * 32, kt * 32, nt * 32],
        7,
        BlockStream::Fixed([mb, kq, nb]),
    );
    let (row_blocks, col_blocks) = (mt.div_ceil(mb), nt.div_ceil(nb));
    assert_eq!(work.jobs.len(), row_blocks * col_blocks);
    let mut read_tiles = 0;
    let mut written = 0;
    for job in &work.jobs {
        let halves: Vec<u8> = job
            .iter()
            .filter_map(|s| match s {
                Step::Kernel { half, .. } => *half,
                _ => None,
            })
            .collect();
        assert_eq!(halves.len(), kt / kq, "a kernel a chunk");
        assert_eq!(
            halves.len() % 2,
            0,
            "chunks even, so units alternate halves"
        );
        assert!(halves.iter().enumerate().all(|(c, &h)| h as usize == c % 2));
        let (mut k_read, mut scatters, mut block) = (0, 0, None);
        for (index, step) in job.iter().enumerate() {
            let Step::List { entries, .. } = step else {
                continue;
            };
            for e in entries {
                match e[0] {
                    record::GATHER => {
                        let count = record::gather_kt(e[1]) as usize;
                        let [rows, cols] = [e[5] as usize, e[7] as usize];
                        assert!(block.is_none_or(|b| b == [rows, cols]));
                        block = Some([rows, cols]);
                        read_tiles += (rows + cols) * count;
                        k_read += count;
                    }
                    record::SCATTER => {
                        assert_eq!(index, job.len() - 1, "only the last chunk writes");
                        written += (e[4] * e[6]) as usize;
                        scatters += 1;
                    }
                    _ => {}
                }
            }
        }
        assert_eq!(k_read, kt, "the job reads its strips over `K` once");
        assert_eq!(scatters, 1);
    }
    assert_eq!(written, mt * nt);
    assert_eq!(read_tiles, (col_blocks * mt + row_blocks * nt) * kt);
}

/// Off, a `K` of one tile, and one tile row unless a block is asked for (`Auto`'s model was
/// fitted to several rows) take the other paths; one tile row in a `Fixed` block streams
/// (review D1).
#[test]
fn off_and_a_single_row_take_the_other_paths() {
    let blocked = |work: &Work| {
        work.jobs.iter().flatten().any(|s| {
            matches!(
                s,
                Step::List { what, .. } if what.starts_with("blocked")
            )
        })
    };
    for (mkn, mode) in [
        ([256, 512, 512], BlockStream::Off),
        ([1, 512, 512], BlockStream::Auto),
        ([32, 512, 512], BlockStream::Auto),
        ([256, 32, 512], BlockStream::Fixed([4, 4, 4])),
    ] {
        assert!(!blocked(&work(mkn, 8, mode)), "{mkn:?} {mode:?}");
    }
    for m in [1, 17, 32] {
        let mkn = [m, 512, 512];
        assert!(
            blocked(&work(mkn, 8, BlockStream::Fixed([1, 4, 2]))),
            "{mkn:?}: one tile row in an asked-for block streams"
        );
    }
}

/// A looped block's programs are one output's block a role, whatever the block
/// (`docs/guide/matmul.md`); unrolled, the unpack role grows ~130 words an
/// output.
#[test]
fn looped_block_programs_do_not_grow_with_the_block() {
    let stored = |tiles: [usize; 3], c: usize| -> [usize; 3] {
        let layout = matmul::block_stream_layout(tiles, matmul::Slots::FP32).unwrap();
        let (code, loops) = matmul::block_stream_kernel_looped(
            &layout,
            c,
            tiles,
            SrcRoute::Tf32FromFp32,
            Fidelity::HiFi4,
            false,
            matmul::LiveRows::All,
            crate::matmul::Out::Fp32,
        )
        .expect("the loops fit");
        std::array::from_fn(|t| {
            crate::code::Code {
                ins: code[t].clone(),
                loops: loops[t].clone(),
            }
            .stored()
            .unwrap()
            .0
            .len()
        })
    };
    for c in 0..2 {
        let small = stored([2, 2, 2], c);
        let large = stored([8, 2, 8], c);
        assert_eq!(small, large, "chunk {c}: the same words, more repeats");
        assert!(small.iter().all(|&w| w < 400), "chunk {c}: {small:?} words");
    }
}

/// The model's choices for SmolLM2-1.7B's prefill products on 120 units, against its model of
/// the other paths. Printed for the plan's record; the bound is the model's, not a measurement.
#[test]
fn the_17b_prefill_products_plan_blocks_that_read_less() {
    let units = 120;
    let cases = [
        ("gate|up", [2048, 16384]),
        ("down", [8192, 2048]),
        ("qkv", [2048, 3072]),
        ("o", [2048, 2048]),
    ];
    for m in [64, 512, 2048] {
        for (name, [k, n]) in cases {
            let tiles = [m / 32, k / 32, n / 32];
            let (shape, _) = matmul::plan_floor(
                [m, k, n],
                SrcRoute::Tf32FromFp32,
                Fidelity::HiFi4,
                Staging::Slots,
            );
            let [mc, kc, nc] = shape.unwrap().tiles;
            let kc = if kc < tiles[1] {
                k_block_size(kc, SrcRoute::Tf32FromFp32, Fidelity::HiFi4).unwrap()
            } else {
                kc
            };
            let [mc, nc] = blocks([tiles[0], tiles[2]], [mc, nc], units);
            let other = blocked_paths_model(tiles, [mc, kc, nc], units);
            let choice = block_stream_choice(
                BlockStream::Auto,
                tiles,
                units,
                other,
                SrcRoute::Tf32FromFp32,
                Fidelity::HiFi4,
            );
            println!("m {m} {name}: other [{mc}, {kc}, {nc}] {other:.0} us; blocked {choice:?}");
            if m >= 512 {
                let s = choice.expect("a long prefill's products block");
                assert!(s.us < other);
            }
        }
    }
}
