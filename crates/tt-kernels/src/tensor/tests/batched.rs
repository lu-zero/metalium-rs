//! The bound's host side (`roadmap.md`, "F4b's leftovers"): what each batched attention product
//! of a prefill chunk runs as, and whether its units could share `A` at all.

use crate::matmul::{self, Fidelity, SrcRoute, Staging};
use crate::tensor::matmul_dram::block_model::blocked_paths_model;
use crate::tensor::matmul_dram::block_stream::block_stream_plan;
use crate::tensor::matmul_dram::k_blocks::k_block_size;
use crate::tensor::matmul_dram::reads::BlockStream;
use crate::tensor::work::{blocks, pipelining_pays};

/// `cargo test -p tt-kernels batched_attention_questions -- --ignored --nocapture`
#[test]
#[ignore = "a table for the bound, not a claim"]
fn batched_attention_questions() {
    let route = SrcRoute::Tf32FromFp32;
    let fidelity = Fidelity::HiFi4;
    // (what, items, [m, k, n])
    let mut cases: Vec<(&str, usize, [usize; 3])> = Vec::new();
    for prefix in [512, 1024, 4096, 8192] {
        // SmolLM2-1.7B: 32 heads of 64, chunks of 512 attending to `prefix`.
        cases.push(("1.7B qk", 32, [512, 64, prefix]));
        cases.push(("1.7B pv", 32, [512, prefix, 64]));
        // Qwen3.5-4B's attention layers, grouped-query folded: 4 key/value heads of 256, 4
        // query heads a group, chunks of 16 (the bench's) and 512.
        for chunk in [16, 512] {
            cases.push(("Qwen3.5 qk", 4, [4 * chunk, 256, prefix]));
            cases.push(("Qwen3.5 pv", 4, [4 * chunk, prefix, 256]));
        }
    }
    println!(
        "| product | items | [m, k, n] | units | per item | path | block [mb, kq, nb] | A read x | \
         shared at per item | per item, floor | shared at floor |"
    );
    for units in [120usize, 64] {
        for &(what, batch, [m, k, n]) in &cases {
            let [mt, kt, nt] = [m.div_ceil(32), k.div_ceil(32), n.div_ceil(32)];
            let per_item = units.div_ceil(batch).max(1);
            let floor = (units / batch).max(1);
            let staging = if pipelining_pays([m, k, n], route, fidelity, per_item) {
                Staging::SlotsHalf
            } else {
                Staging::Slots
            };
            let Some(shape) = matmul::plan_in([m, k, n], route, fidelity, staging) else {
                println!(
                    "| {what} | {batch} | {:?} | {units} | fits no chunk |",
                    [m, k, n]
                );
                continue;
            };
            let [mc, kc, nc] = shape.tiles;
            let kc = if kc < kt {
                k_block_size(kc, route, fidelity).unwrap_or(kc)
            } else {
                kc
            };
            let [bmc, bnc] = blocks([mt, nt], [mc, nc], per_item);
            let other = blocked_paths_model([mt, kt, nt], [bmc, kc, bnc], per_item);
            let plan = block_stream_plan(
                BlockStream::Auto,
                [mt, kt, nt],
                per_item,
                other,
                route,
                fidelity,
            );
            let share = |u: usize, [mb, nb]: [usize; 2]| {
                crate::tile_op::distribute::shared(
                    mt.div_ceil(mb),
                    nt.div_ceil(nb),
                    u,
                    crate::tile_op::reuse::AUTO_HOLDERS,
                    None,
                )
                .is_some()
            };
            let (path, block, reads, at_item, at_floor) = match plan {
                Some((s, _)) => {
                    let [mb, kq, nb] = s.tiles;
                    (
                        "block stream",
                        format!("[{mb}, {kq}, {nb}]"),
                        nt.div_ceil(nb),
                        share(per_item, [mb, nb]),
                        share(floor, [mb, nb]),
                    )
                }
                None => (
                    "blocks",
                    format!("[{bmc}, {kc}, {bnc}]"),
                    nt.div_ceil(bnc),
                    false,
                    false,
                ),
            };
            println!(
                "| {what} | {batch} | {:?} | {units} | {per_item} | {path} | {block} | {reads} \
                 | {at_item} | {floor} | {at_floor} |",
                [m, k, n]
            );
        }
    }
}
