//! A weight packed on the host and uploaded packed (`Session::upload_bfp`) is the weight the card
//! packs from an F32 upload (`Session::store_bfp`): the same bytes in every slot, laid interleaved
//! or by column, in BFP8, BFP4 and BFP2, over the card's DMA and through the BAR.
//!
//! A weight given by the block (`Session::upload_bfp_source`, `burn_tt::storage::from_source`), decoded as it is
//! packed, is the same again.
//!
//! The oracle is the card's own conversion (`bfp::compress`, measured against an independent f64
//! model in `step92_bfp_formats` and `step94_bfp_storage`). The negative control packs with a
//! truncating rounding and must differ.
use tt_kernels::{
    bfp::BfpFormat,
    session::{Session, TileChoice},
    tensor::Layout,
};
use tt_ttsim::fork_scope;
#[cfg(not(feature = "silicon"))]
type Transport<'a> = tt_ttsim::LibTtsim<'a>;
#[cfg(feature = "silicon")]
type Transport<'a> = tt_kmd::Kmd;

fn with_session(f: impl FnOnce(&mut Session<Transport<'_>>)) {
    if let Err(e) = fork_scope(|| {
        #[cfg(not(feature = "silicon"))]
        let mut sim = tt_ttsim::Simulator::open().unwrap();
        #[cfg(not(feature = "silicon"))]
        let dev = tt_device::Device::open(sim.transport()).unwrap();
        #[cfg(not(feature = "silicon"))]
        let mut s = Session::open(
            dev,
            tt_firmware_images::ROLES,
            TileChoice::Count(2),
            |_, _| Ok(None),
        )
        .unwrap();
        #[cfg(feature = "silicon")]
        let mut s = Session::open_card(
            tt_tests::backend::device_index(),
            tt_firmware_images::ROLES,
            TileChoice::Count(2),
        )
        .unwrap();
        s.enable_dram(tt_firmware_images::DM_B.1, tt_firmware_images::DM_NC.1)
            .unwrap();
        f(&mut s);
    }) {
        panic!("{e}");
    }
}

/// Values over many binades, both signs, zeros, subnormals and exact ties, so rounding and the
/// shared exponent both matter.
fn values(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
    let mut x = seed | 1;
    (0..rows * cols)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            match i % 11 {
                0 => 0.0,
                1 => -0.0,
                2 => f32::from_bits(x as u32 & 0x807f_ffff), // subnormal
                3 => 2.5 * 2f32.powi((x % 9) as i32 - 10),   // a tie under a larger peer
                _ => {
                    let e = 118 + (x >> 40) % 16;
                    f32::from_bits(
                        ((x >> 63) << 31) as u32 | (e << 23) as u32 | (x as u32 & 0x7f_ffff),
                    )
                }
            }
        })
        .collect()
}

const FORMATS: [BfpFormat; 3] = [BfpFormat::Bfp8, BfpFormat::Bfp4, BfpFormat::Bfp2];

/// Each tile's exponents and datums (the header is no one's: the card's conversion does not
/// write it).
fn slots(s: &mut Session<Transport<'_>>, t: &tt_kernels::bfp::BfpTensor) -> Vec<Vec<u8>> {
    s.download_bfp_raw(t)
        .unwrap()
        .into_iter()
        .map(|b| b[16..].to_vec())
        .collect()
}

#[test]
fn a_weight_packed_on_the_host_is_the_weight_the_card_packs() {
    with_session(|s| {
        // Ragged edges, one tile, and enough tiles that a DMA upload runs several batches on
        // each unit (`HOST_DMA_BATCH` is 64).
        for (rows, cols, seed, dma) in [
            (37, 65, 1, true),
            (32, 32, 2, true),
            (160, 1056, 3, true),
            (37, 65, 4, false),
        ] {
            // Through the card's DMA, or through the BAR a tile at a time.
            s.set_host_dma(dma);
            let v = values(rows, cols, seed);
            let input = s.upload(&v, rows, cols).unwrap();
            for format in FORMATS {
                for layout in [Layout::Interleaved, Layout::ByColumn] {
                    let card = s.bfp_from_f32_laid(&input, format, layout).unwrap();
                    let host = s.upload_bfp_laid(&v, rows, cols, format, layout).unwrap();
                    let (want, got) = (slots(s, &card), slots(s, &host));
                    assert_eq!(want.len(), got.len());
                    for (tile, (w, g)) in want.iter().zip(&got).enumerate() {
                        assert_eq!(
                            g, w,
                            "{rows}x{cols} {format:?} {layout:?} dma {dma} tile {tile}"
                        );
                    }
                    // Decoded through the card's own expansion too.
                    let (dw, dg) = (
                        s.download_bfp(&card).unwrap(),
                        s.download_bfp(&host).unwrap(),
                    );
                    assert!(
                        dw.iter().zip(&dg).all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{rows}x{cols} {format:?} {layout:?} decoded"
                    );
                    s.free_bfp(card).unwrap();
                    s.free_bfp(host).unwrap();
                }
            }
            s.free(input).unwrap();
        }
    });
}

#[test]
fn a_perturbed_packing_is_caught() {
    // The control: the same values with their BF16 bits stepped up first pack differently
    // wherever rounding mattered, so equal slots above are not equal by construction.
    with_session(|s| {
        let (rows, cols) = (64, 64);
        let v = values(rows, cols, 7);
        let input = s.upload(&v, rows, cols).unwrap();
        let card = s
            .bfp_from_f32_laid(&input, BfpFormat::Bfp8, Layout::Interleaved)
            .unwrap();
        let mutated: Vec<f32> = v
            .iter()
            .map(|x| f32::from_bits(x.to_bits().wrapping_add(0x1_0000) & !0xffff))
            .collect();
        let host = s
            .upload_bfp_laid(&mutated, rows, cols, BfpFormat::Bfp8, Layout::Interleaved)
            .unwrap();
        assert_ne!(slots(s, &card), slots(s, &host), "the mutant must differ");
        s.free_bfp(card).unwrap();
        s.free_bfp(host).unwrap();
        s.free(input).unwrap();
    });
}

/// Through Burn: a host tensor stored as BFP (`with_storage`, now packed on the host and uploaded
/// packed) decodes to the bits of the same values uploaded as F32 first and packed on the card,
/// and only the packed bytes cross PCIe.
#[test]
fn burn_storage_of_a_host_tensor_is_packed_on_the_host() {
    use burn::tensor::{Tensor, TensorData};
    use burn_tt::{
        storage::{StorageFormat as S, TensorStorageExt},
        tensor_traffic, TtBackend,
    };
    use tt_tests::burn_device::{assert_native_model, with_device, Config};
    with_device(Config::default(), |d| {
        let (rows, cols) = (70, 130);
        // Normal values only: the card-side reference is made by an op (`* 1`), which keeps them.
        let v: Vec<f32> = values(rows, cols, 11)
            .into_iter()
            .map(|x| if x.is_normal() { x } else { 1.5 })
            .collect();
        for f in [S::Bfp8, S::Bfp4, S::Bfp2] {
            let source =
                Tensor::<TtBackend, 2>::from_data(TensorData::new(v.clone(), [rows, cols]), &d);
            let before = tensor_traffic();
            let (host, report) = burn_tt::with_report(|| source.clone().with_storage(f));
            let _ = host.clone().sum().into_data();
            let moved = tensor_traffic().uploaded - before.uploaded;
            // Exactly the packed tiles' exponents and datums, fewer than the F32 values' bytes.
            let format = match f {
                S::Bfp8 => BfpFormat::Bfp8,
                S::Bfp4 => BfpFormat::Bfp4,
                _ => BfpFormat::Bfp2,
            };
            let image = tt_isa::format::TileFormat::new(format.l1_format()).data_bytes();
            let tiles = rows.div_ceil(32) * cols.div_ceil(32);
            assert_eq!(moved, (tiles * image) as u64, "{f:?}: bytes uploaded");
            assert!(moved < (rows * cols * 4) as u64, "{f:?}");
            assert_native_model(&report);
            assert_eq!(host.storage_format(), f);
            let card = source.clone().mul_scalar(1.0).with_storage(f);
            let (h, c) = (
                host.into_data().to_vec::<f32>().unwrap(),
                card.into_data().to_vec::<f32>().unwrap(),
            );
            assert!(
                h.iter().zip(&c).all(|(a, b)| a.to_bits() == b.to_bits()),
                "{f:?}: the host-packed weight decodes as the card-packed one"
            );
        }
    });
}

/// A matrix given by the block is the matrix uploaded whole, slot for slot, over the card's DMA and through the
/// BAR; through Burn it is the tensor `with_storage` makes, in F32 too (which, as BF16, takes the whole matrix).
/// The control: a source with one value changed differs.
#[test]
fn a_matrix_given_by_the_block_is_the_matrix() {
    use burn_tt::storage::{from_source, Rows, TensorStorageExt};
    use std::sync::Arc;
    let (rows, cols) = (70, 1100);
    let v = values(rows, cols, 31);
    let mut other = v.clone();
    other[37 * cols + 1033] = -7.25;
    with_session(|s| {
        for dma in [true, false] {
            s.set_host_dma(dma);
            for format in FORMATS {
                let mut of = |v: &[f32], whole: bool| {
                    let t = match whole {
                        true => s.upload_bfp(v, rows, cols, format),
                        false => s.upload_bfp_source(&Rows::new(v, [rows, cols]), format),
                    };
                    let t = t.unwrap().as_bfp().unwrap();
                    let slots = slots(s, &t);
                    s.free_bfp(t).unwrap();
                    slots
                };
                let whole = of(&v, true);
                assert!(of(&v, false) == whole, "{format:?}, DMA {dma}");
                assert!(of(&other, false) != whole, "the control, {format:?}");
            }
        }
    });
    use burn::tensor::{Tensor, TensorData};
    use burn_tt::storage::StorageFormat as F;
    use tt_tests::burn_device::{with_device, Config};
    with_device(Config::default(), |d| {
        fn both<B: burn_tt::storage::StorageBackend>(
            (v, dims): (&[f32], [usize; 2]),
            f: F,
            d: &B::Device,
        ) {
            let bits = |t: Tensor<B, 2>| -> Vec<u32> {
                assert_eq!((t.dims(), t.storage_format()), (dims, f));
                let v = t.into_data().to_vec::<f32>().unwrap();
                v.into_iter().map(f32::to_bits).collect()
            };
            let source = Arc::new(Rows::new(v.to_vec(), dims));
            let whole = Tensor::<B, 2>::from_data(TensorData::new(v.to_vec(), dims), d);
            let (got, want) = (from_source::<B>(source, f, d), whole.with_storage(f));
            assert!(bits(got) == bits(want), "{f:?}");
        }
        for f in [F::Bfp8, F::Bfp4, F::Bfp2, F::F32] {
            both::<burn_tt::TtBackend>((&v, [rows, cols]), f, &d);
            both::<burn_tt::Tt>((&v, [rows, cols]), f, &d);
        }
    });
}

/// A part of a wider matrix packed where it lies (`Session::upload_bfp_part`: a card's column half
/// of an expert matrix) is the part copied out and packed.
#[test]
fn a_part_packed_where_it_lies_is_the_part_copied_out() {
    with_session(|s| {
        let (rows, stride) = (70, 200);
        let v = values(rows, stride, 21);
        for (col0, cols) in [(0, 96), (96, 104), (37, 65)] {
            let part: Vec<f32> = (0..rows)
                .flat_map(|r| v[r * stride + col0..][..cols].iter().copied())
                .collect();
            for format in FORMATS {
                let copied = s.upload_bfp(&part, rows, cols, format).unwrap();
                let strided = s
                    .upload_bfp_part(&v, [stride, col0], rows, cols, format)
                    .unwrap();
                let (copied, strided) = (copied.as_bfp().unwrap(), strided.as_bfp().unwrap());
                assert_eq!(
                    slots(s, &strided),
                    slots(s, &copied),
                    "{format:?} columns {col0}..{}",
                    col0 + cols
                );
                s.free_bfp(copied).unwrap();
                s.free_bfp(strided).unwrap();
            }
        }
        // A part past its rows is refused by name.
        let err = s
            .upload_bfp_part(&v, [stride, 150], rows, 60, BfpFormat::Bfp8)
            .unwrap_err()
            .to_string();
        assert!(err.contains("part at column 150"), "{err}");
    });
}
