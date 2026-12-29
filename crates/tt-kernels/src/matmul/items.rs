//! A product's three roles as loop items, before lowering: from fresh, or continuing prior partials,
//! with the outputs packed as tiles or untilized.

use super::k_block::Reload;
#[cfg(test)]
use super::layout::{plan_layout_in, Staging};
use super::live_rows::LiveRows;
#[cfg(test)]
use super::matmul_kernel;
use super::pair_order::{pair_code, PairCode};
use super::prelude::math_prelude;
use super::probes::{skip_reload, with_throttle_override};
use super::retarget::{even_runs, even_strides, gpr_retarget, gpr_step, retarget, MIN_EVEN_RUN};
use super::src_route::SrcFormats;
use super::{Fidelity, MatmulSemaphores, Out, OutputTile, TILE_DST_ROWS};
use crate::datapath::{config_program, src_thread_config};
use crate::loops::Item;
use tt_isa::backend::{self, Before, ConfigWords};
use tt_isa::format::TileFormat;
use tt_isa::isa::generated::encode;
use tt_isa::isa::Instruction;
use tt_isa::sync::{self, Semaphore, Unit};
use tt_isa::tile::L1Format;

/// The math role's end of a group of output tiles whose `K` chains are done, at `Dst` rows `rows`
/// (`DEST_TARGET_REG_CFG_MATH_Offset` zero): a BF16 result's tiles each rounded once in `Dst` by the
/// compress's quantize (`bf16::quantize_items`), over the rows computed, once the Matrix Unit is
/// done (the caller waits for it); then `ready` for the packer, once the unit last used is.
pub(super) fn finish_output(out: Out, rows: &[u32], live: LiveRows, ready: Semaphore) -> Vec<Item> {
    let mut p = Vec::new();
    let unit = if out.quantized() {
        for &row in rows {
            p.extend(crate::bf16::quantize_items(row, live.rows()));
        }
        Unit::Sfpu
    } else {
        Unit::Matrix
    };
    p.extend(sync::post_after(unit, ready).into_iter().map(Item::I));
    p
}

/// The format `out`'s tiles are packed in.
pub(super) const fn out_tile(out: Out) -> TileFormat {
    match out {
        Out::Bf16 | Out::Bf16Unrounded => TileFormat::BF16,
        Out::Bfp8 => TileFormat::BFP8,
        Out::Fp32 | Out::Bf16AsFp32 => TileFormat::FP32,
    }
}

/// `THCON_SEC0_REG1_Out_data_format` for `out`'s pack from 32-bit `Dst`.
pub(super) fn out_format(out: Out) -> u32 {
    let code = out_tile(out).l1().code();
    code.expect("FP32's, BF16's and BFP8's codes are measured")
}

/// Key of the matmul's shared block (`crate::loops::Item::Shared`): one tile
/// pair's face block on the unpack role, where the pairs are not evenly
/// spaced.
const UNPACK_FACES: u32 = 1;

/// The three role programs of [`matmul_roles`] as loop items, before
/// lowering: each tile pair's face block -- the same words for every pair --
/// a shared block on the unpack and the math role, between the pairs' own
/// retargeting (`crate::loops`).
///
/// The face loop runs `fi`, `k`, `fj`: `Dst` face `(fi, fj)` still takes its
/// `k = 0` product before its `k = 1` one within each pair, and pairs in
/// order, so every output datum accumulates exactly as before -- but each `A`
/// face is unpacked once and read by the two `MVMUL` groups that need it,
/// released by the second. Each face is picked by `SETADCZW` alone --
/// `FirstDatum = ((W * ZDim + Z) * YDim + Y) * XDim + X`, `Z` from the issuing
/// thread's ADCs and `X`/`Y` from `ContextADC`'s, thread 0 for both on the
/// unpack role (`UNPACR_Regular.md`) -- and the `X` range is the whole
/// face throughout, so it is set once at the start rather than before every
/// unpack. A pair's block is 24 words on the
/// unpack role, which the replay buffer holds; on the math role it is 32 words
/// at LoFi, and longer, so written out, at higher fidelities.
pub fn matmul_items(
    outputs: &[OutputTile],
    sems: MatmulSemaphores,
    in_fmt: L1Format,
    out_fmt: u32,
    fidelity: Fidelity,
) -> [Vec<Item>; 3] {
    matmul_items_reloading(
        outputs,
        sems,
        SrcFormats::same(in_fmt, out_fmt),
        fidelity,
        None,
        false,
        LiveRows::All,
        Out::Fp32,
    )
}

/// [`matmul_items`], continuing a K block's accumulator from `reload`'s prior tile when given,
/// and with each `B` tile the transpose of the tile in its slot when `b_transposed`: unpacker 0
/// transposes within each face (`Haloize_mode`, [`tt_isa::unpacker::stage_transpose`]) and `B`'s
/// face `(k, fj)` is unpacked from the slot's face `(fj, k)`, so the mover reads the stored tile
/// as it lies (`record::GATHER_B_UNPACK_TRANSPOSE`). The unpack converts each datum as it does
/// untransposed, so `SrcA` holds the same values the mover's own transpose would give it. Only
/// `live`'s rows of each output tile are computed ([`LiveRows`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_items_reloading(
    outputs: &[OutputTile],
    sems: MatmulSemaphores,
    fmts: SrcFormats,
    fidelity: Fidelity,
    reload: Option<Reload>,
    b_transposed: bool,
    live: LiveRows,
    out: Out,
) -> [Vec<Item>; 3] {
    if reload.is_some() {
        assert_eq!(
            outputs.len(),
            1,
            "a K block's continuation is one output tile"
        );
    }
    let priors = reload.map(|r| [r.prior]);
    matmul_items_continuing(
        outputs,
        sems,
        fmts,
        fidelity,
        reload.zip(priors.as_ref()).map(|(r, p)| Continuation {
            priors: p,
            cleared: r.cleared,
            loaded: r.loaded,
        }),
        b_transposed,
        live,
        out,
    )
}

/// Each output tile's prior FP32 partial, in `outputs`' order, and the reset/load handshake a
/// continuation reloads them through ([`Reload`] for a block of outputs).
#[derive(Copy, Clone, Debug)]
pub(crate) struct Continuation<'a> {
    pub priors: &'a [u64],
    pub cleared: Semaphore,
    pub loaded: Semaphore,
}

/// [`matmul_items_reloading`] for any number of outputs, each continuing from its own prior when
/// `reload` is given: `Dst` is cleared before each output after the first (the first relies on
/// [`math_prelude`]'s clear, as a K block's one output does), then the output's prior is loaded
/// and its pairs accumulate onto it. One output in `Dst` at a time, as without a reload.
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_items_continuing(
    outputs: &[OutputTile],
    sems: MatmulSemaphores,
    fmts: SrcFormats,
    fidelity: Fidelity,
    reload: Option<Continuation<'_>>,
    b_transposed: bool,
    live: LiveRows,
    out: Out,
) -> [Vec<Item>; 3] {
    matmul_items_laid(
        outputs,
        sems,
        fmts,
        fidelity,
        reload,
        b_transposed,
        live,
        out,
        PackLayout::Tiles,
    )
}

/// How a product's pack role lays its output tiles in L1.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum PackLayout {
    /// Each output tile in face order at its own `out` (the tiles a scatter writes).
    #[default]
    Tiles,
    /// **Rows** (`docs/guide/storage-formats.md`): the outputs, one tile row of `n` tiles
    /// laid one slot apart from the first's `out`, packed by the packer untilize
    /// ([`crate::datapath::pack_rows_untilized_body`]) as the 32 rows of one row-major
    /// `[32, 32 n]` FP32 block from the first's `out`: row `r` at `out + r 128 n`, tile `o`'s
    /// datums of it at `+ 128 o`. Each tile is unpacked and computed as for [`PackLayout::Tiles`];
    /// only where the packer writes its datums differs, so the bits are the same. Silicon only:
    /// ttsim refuses the untilize's single-interface `PACR`s (divergence rows 111, 112).
    Rows,
}

/// The pack role's configuration and `PACR`s of output `o` of `n` under [`PackLayout::Rows`]:
/// the untilize's whole configuration (at the pitch of `n` tiles) before the first, then only its
/// first row's address (`L1_Dest_addr`, the column `o` of the block from `first`).
fn untilized_output(first: u64, o: usize, n: usize, out: Out) -> (ConfigWords, Vec<Item>) {
    let at = first + o as u64 * u64::from(crate::datapath::TILE_ROW_BYTES);
    let mut pw = ConfigWords::new();
    if o == 0 {
        let pitch = crate::datapath::TILE_ROW_BYTES * n as u32;
        crate::datapath::pack_rows_untilized_config(&mut pw, at, pitch, 0, 1)
            .expect("a row block the builder checked ([`untilized_fits`])");
        with_throttle_override(&mut pw);
        pw.set(
            tt_isa::cfg::generated::thcon::THCON_SEC0_REG1_Out_data_format,
            out_format(out),
        )
        .unwrap();
    } else {
        pw.set(
            tt_isa::cfg::generated::thcon::THCON_SEC0_REG1_L1_Dest_addr,
            crate::datapath::pack_dest_units(at),
        )
        .unwrap();
    }
    let body = crate::datapath::pack_rows_untilized_body(1)
        .into_iter()
        .map(Item::I)
        .collect();
    (pw, body)
}

/// Whether `n` output tiles from `first` (one slot apart) can be packed as [`PackLayout::Rows`]:
/// the pitch of `n` tiles within the packer's output stride and the block in L1.
pub(crate) fn untilized_fits(first: u64, n: usize) -> bool {
    let mut words = ConfigWords::new();
    n > 0
        && n as u64 * u64::from(crate::datapath::TILE_ROW_BYTES)
            <= u64::from(crate::datapath::MAX_PACK_OUT_STRIDE_BYTES)
        && crate::datapath::pack_rows_untilized_config(
            &mut words,
            first,
            crate::datapath::TILE_ROW_BYTES * n as u32,
            0,
            1,
        )
        .is_ok()
}

/// [`matmul_items_continuing`] with its outputs packed as `pack` lays them ([`PackLayout`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_items_laid(
    outputs: &[OutputTile],
    sems: MatmulSemaphores,
    fmts: SrcFormats,
    fidelity: Fidelity,
    reload: Option<Continuation<'_>>,
    b_transposed: bool,
    live: LiveRows,
    out: Out,
    pack_layout: PackLayout,
) -> [Vec<Item>; 3] {
    if pack_layout == PackLayout::Rows {
        assert!(
            reload.is_none() && out == Out::Fp32 && live == LiveRows::All,
            "an untilized pack is of whole FP32 outputs, K whole"
        );
        assert!(
            outputs
                .iter()
                .enumerate()
                .all(|(o, t)| t.out == outputs[0].out + o as u64 * tt_isa::dm::TILE_SLOT),
            "an untilized pack's outputs lie one slot apart"
        );
        assert!(
            untilized_fits(outputs[0].out, outputs.len()),
            "an untilized pack's block fits the packer's stride and L1"
        );
    }
    if let Some(r) = reload {
        assert_eq!(
            r.priors.len(),
            outputs.len(),
            "a prior for every output tile"
        );
    }
    assert!(
        outputs.iter().all(|o| !o.pairs.is_empty()),
        "every output tile needs at least one operand pair"
    );
    let (a0, b0) = outputs[0].pairs[0];
    let PairCode {
        prelude,
        words,
        ub,
        pair_math,
        math_mods,
        adc,
    } = pair_code((a0, b0), fmts, fidelity, b_transposed, live);
    fn i(v: impl IntoIterator<Item = Instruction>) -> impl Iterator<Item = Item> {
        v.into_iter().map(Item::I)
    }
    let mut unpack: Vec<Item> = i(prelude).collect();
    let mut math: Vec<Item> = i(math_prelude()).chain(i(math_mods)).collect();
    let mut pack: Vec<Item> = Vec::new();
    let mut current = (a0, b0);
    for (o, output) in outputs.iter().enumerate() {
        math.extend(i(sync::take(sems.free, Before::MATRIX)));
        // (mode, use_dst32b, addr_mod, imm10): all of `Dst`.
        if let Some(reload) = reload {
            // math_prelude clears Dst before allowing T0 to load the first prior; each later
            // output's clear comes once the packer has read the one before (`sems.free`), and
            // before T0 loads its prior, so no clear erases a loaded prior. Both handshakes
            // finish back at zero.
            let prior = reload.priors[o];
            if o > 0 {
                math.push(Item::I(encode::zeroacc(3, 0, 0, 0).unwrap()));
            }
            math.extend(i(sync::post_after(Unit::Matrix, reload.cleared)));
            math.extend(i(sync::take(reload.loaded, Before::MATRIX)));
            unpack.extend(i(sync::take(reload.cleared, Before::UNPACKER)));
            if skip_reload() {
                unpack.extend(i(sync::post_after(Unit::Unpacker0, reload.loaded)));
            } else {
                unpack.extend(i(crate::datapath::thread_config()));
                unpack.extend(i(crate::datapath::clear_unpacker0_adcs()));
                let mut prior_words = ConfigWords::new();
                crate::datapath::tile_unpack_config(&mut prior_words, prior);
                unpack.extend(i(config_program(&prior_words)));
                unpack.extend(i(crate::datapath::unpack_tile_to_dst(prior, 0)));
                unpack.extend(i(sync::post_after(Unit::Unpacker0, reload.loaded)));
                // Restore the complete Src configuration, including descriptor
                // words and ADCs; UnpackToDst leaves different state behind.
                unpack.extend(i(src_thread_config()));
                unpack.extend(i(crate::datapath::clear_unpacker0_adcs()));
                unpack.extend(i(config_program(&words)));
                unpack.extend(i(adc.iter().copied()));
                current = (u64::MAX, u64::MAX);
            }
        } else {
            math.push(Item::I(encode::zeroacc(3, 0, 0, 0).unwrap()));
        }
        let runs = even_runs(&output.pairs);
        match even_strides(&output.pairs) {
            // Pairs evenly spaced in L1 (how the gather stages them): the
            // tiles are stepped by GPR arithmetic, so every pair is the same
            // words -- one loop, which the replay buffer and the MOP take.
            Some((da, db)) => {
                let (a, b) = output.pairs[0];
                unpack.extend(i(gpr_retarget(fmts, (a, b), (da, db))));
                let body: Vec<Item> = i(ub.iter().copied()).chain(i(gpr_step())).collect();
                let n = output.pairs.len() as u32;
                unpack.push(Item::Repeat { times: n, body });
                math.push(Item::Repeat {
                    times: n,
                    body: pair_math.clone(),
                });
                // Where the last step left the bases: one stride past the last pair.
                current = (u64::MAX, u64::MAX);
            }
            // Runs of evenly spaced pairs (a packed `A`'s 16 rows a face, [`packed_a_pairs`]):
            // each run a loop of its own, from bases set once a run.
            None if runs.iter().all(|r| r.1 >= MIN_EVEN_RUN) => {
                for &(start, n, (da, db)) in &runs {
                    let (a, b) = output.pairs[start];
                    unpack.extend(i(gpr_retarget(fmts, (a, b), (da, db))));
                    let body: Vec<Item> = i(ub.iter().copied()).chain(i(gpr_step())).collect();
                    unpack.push(Item::Repeat {
                        times: n as u32,
                        body,
                    });
                }
                math.push(Item::Repeat {
                    times: output.pairs.len() as u32,
                    body: pair_math.clone(),
                });
                current = (u64::MAX, u64::MAX);
            }
            None => {
                for &(a, b) in &output.pairs {
                    if (a, b) != current {
                        unpack.extend(i(retarget(fmts, a, b)));
                        current = (a, b);
                    }
                    unpack.push(Item::Shared {
                        key: UNPACK_FACES,
                        body: ub.clone(),
                    });
                    math.extend(pair_math.iter().cloned());
                }
            }
        }
        if out.quantized() {
            math.push(Item::I(
                backend::wait_for_matrix(Before::EVERYTHING).unwrap(),
            ));
        }
        math.extend(finish_output(out, &[0], live, sems.ready));

        // The packer's whole configuration before the first output; then only where each output
        // goes, the one word that differs (`docs/guide/traced-execution.md`): every `PACR` sees what
        // a whole rewrite a tile gave it, at a few words an output instead of the configuration's
        // dozens, so a block's pack role no longer grows by those with its outputs.
        let (pw, pacrs) = match pack_layout {
            PackLayout::Tiles => {
                let mut pw = ConfigWords::new();
                if pack.is_empty() {
                    crate::datapath::pack_config(&mut pw, output.out);
                    with_throttle_override(&mut pw);
                    pw.set(
                        tt_isa::cfg::generated::thcon::THCON_SEC0_REG1_Out_data_format,
                        out_format(out),
                    )
                    .unwrap();
                } else {
                    pw.set(
                        tt_isa::cfg::generated::thcon::THCON_SEC0_REG1_L1_Dest_addr,
                        crate::datapath::pack_dest_units(output.out),
                    )
                    .unwrap();
                }
                (pw, crate::datapath::pack_rows_items(TILE_DST_ROWS))
            }
            // The previous output's `PACR`s drained before `sems.free` was posted, so its
            // configuration words land on an idle packer, as the tiles' do.
            PackLayout::Rows => untilized_output(outputs[0].out, o, outputs.len(), out),
        };
        pack.extend(i(config_program(&pw)));
        pack.extend(i(sync::take(sems.ready, Before::PACKER)));
        pack.extend(pacrs);
        pack.extend(i(sync::post_after(Unit::Packer, sems.free)));
    }
    unpack.push(Item::I(
        backend::wait_for_unpacker0(Before::EVERYTHING).unwrap(),
    ));
    unpack.push(Item::I(
        backend::wait_for_unpacker1(Before::EVERYTHING).unwrap(),
    ));
    pack.push(Item::I(
        backend::wait_for_packer(Before::EVERYTHING).unwrap(),
    ));
    [unpack, math, pack]
}

#[cfg(test)]
mod loop_tests {
    use super::*;

    /// The lowered roles are the unrolled ones, as the frontend expands them
    /// (`crate::loops::frontend_stream`), at every fidelity and over block
    /// shapes with several outputs and tile pairs; and the face blocks are
    /// shared: a pair costs one `REPLAY` on the math role at LoFi.
    #[test]
    fn the_lowered_roles_are_the_unrolled_ones() {
        for tiles in [[1usize, 1, 1], [2, 16, 3], [1, 25, 4]] {
            let layout = plan_layout_in(tiles, L1Format::Fp32, Staging::Slots).unwrap();
            for f in [Fidelity::Lo, Fidelity::HiFi2, Fidelity::HiFi4] {
                let items = matmul_items(&layout.outputs, layout.sems, L1Format::Fp32, 0, f);
                for (r, it) in items.iter().enumerate() {
                    for allow_mop in [false, true] {
                        let l = crate::loops::lower_with(it, allow_mop);
                        let got = crate::loops::frontend_stream(&l.words, l.mop.as_ref()).unwrap();
                        assert!(
                            got == Item::unrolled(it),
                            "{tiles:?} {f:?} role {r} mop {allow_mop}"
                        );
                    }
                }
                // What a GDDR kernel carries: the words with their MOP configurations.
                let (words, mop) = matmul_kernel(
                    &layout.outputs,
                    layout.sems,
                    L1Format::Fp32,
                    0,
                    f,
                    true,
                    false,
                    LiveRows::All,
                );
                for r in 0..3 {
                    let got = crate::loops::frontend_stream(&words[r], mop[r].as_ref()).unwrap();
                    assert!(
                        got == Item::unrolled(&items[r]),
                        "{tiles:?} {f:?} kernel role {r}"
                    );
                }
                if f == Fidelity::Lo && tiles[1] > 1 {
                    // A pair costs about one word on the math role at LoFi:
                    // the body recorded once, every other pair a REPLAY.
                    let math = crate::loops::lower_with(&items[1], false);
                    let pairs = tiles[0] * tiles[1] * tiles[2];
                    assert!(
                        math.words.len() < pairs + 80,
                        "{tiles:?}: {} words for {pairs} pairs",
                        math.words.len()
                    );
                }
            }
        }
    }
}
