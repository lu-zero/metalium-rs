//! Weights quantized off the card (`tt-quant`) as the card holds them.
//!
//! The claim everything there rests on: a value `tt_quant::grid` or `tt_quant::gptq` chose for a
//! block-float format is stored without loss, whether the host packs it or the card does. The
//! control is the values it was chosen for, which the same storage changes.
//!
//! `a_quantized_checkpoint_agrees_with_huggingface` scores a checkpoint `tt-quant export` wrote
//! (`TT_QUANT_CHECKPOINT`: its directory) as `step269_performance_contract` scores the performance
//! contract, whose floors it is held to. A model workload over a file nothing pins, so it is run
//! by hand:
//!
//! ```text
//! TT_QUANT_CHECKPOINT=/abs/dir cargo xtask silicon --release --device 0 --include-ignored \
//!     --filter step475_quantized_checkpoint
//! ```

use burn::tensor::{Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use burn_tt::storage::{StorageFormat, TensorStorageExt};
use burn_tt::{Numerics, TtBackend};
use tt_layout::bfp::BfpFormat;
use tt_models::generate::{Shapes, TracedGenerator};
use tt_models::llama::{Llama, Precision, SMOLLM2_1_7B_INSTRUCT};
use tt_models::prompt_sets::{agreement, smollm2_1_7b::CASES};
use tt_models::quant::{QuantManifest, WeightOptions};
use tt_quant::grid::nearest_matrix;
use tt_tests::burn_device::{with_device, Config};

/// Weights a few binades apart within each group, both signs, some zeros and outliers.
fn weights(n: usize) -> Vec<f32> {
    let mut x = 0x2545_f491_4f6c_dd1du64;
    (0..n)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let u = (x >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
            match i % 41 {
                0 => 0.0,
                1 => 5.0 * u,
                _ => u * 2f32.powi((x % 4) as i32 - 7),
            }
        })
        .collect()
}

#[test]
fn chosen_values_are_stored_without_loss() {
    // Whole tiles and part of one more each way.
    let (rows, cols) = (70, 80);
    let original = weights(rows * cols);
    with_device(Config::default(), |d| {
        for (bfp, storage) in [
            (BfpFormat::Bfp8, StorageFormat::Bfp8),
            (BfpFormat::Bfp4, StorageFormat::Bfp4),
            (BfpFormat::Bfp2, StorageFormat::Bfp2),
        ] {
            let stored = |v: &[f32], on_card: bool| -> Vec<f32> {
                let data = TensorData::new(v.to_vec(), [rows, cols]);
                let t = Tensor::<TtBackend, 2>::from_data(data, &d);
                // Already on the card, its F32 values are packed there; else on the host.
                let t = if on_card { t.to_device(&d) } else { t };
                let t = t.with_storage(storage);
                assert_eq!(t.storage_format(), storage);
                t.into_data().to_vec().unwrap()
            };
            let chosen = nearest_matrix(&original, cols, bfp);
            for on_card in [false, true] {
                assert_eq!(
                    stored(&chosen, on_card),
                    chosen,
                    "{bfp:?}, on card {on_card}"
                );
                assert_ne!(
                    stored(&original, on_card),
                    original,
                    "control: {bfp:?} does not hold the values it was chosen for"
                );
            }
        }
    });
}

#[test]
#[ignore = "model workload over a checkpoint tt-quant wrote: see the module's documentation"]
fn a_quantized_checkpoint_agrees_with_huggingface() {
    let dir = std::env::var("TT_QUANT_CHECKPOINT").expect("TT_QUANT_CHECKPOINT: its directory");
    let manifest = QuantManifest::read(std::path::Path::new(&dir)).unwrap();
    // The base model's logits, for the correlation.
    let (flex, _) = Llama::<Flex>::smollm2_1_7b_instruct(
        SMOLLM2_1_7B_INSTRUCT.layers,
        Precision::F32,
        &FlexDevice,
    )
    .unwrap();
    let reference: Vec<Vec<Vec<f32>>> = CASES
        .iter()
        .map(|c| {
            let g = flex.forced(c.prompt, c.continuation, Precision::F32, &FlexDevice);
            g.logits[..c.continuation.len()].to_vec()
        })
        .collect();
    drop(flex);
    let config = Config {
        tiles: Some(burn_tt::TileChoice::All),
        ..Config::default()
    };
    with_device(config, |d| {
        // An absolute directory stands for itself under the weights' own.
        let (model, _) =
            Llama::<burn_tt::Tt>::pretrained(&SMOLLM2_1_7B_INSTRUCT, &dir, Precision::F32, &d)
                .unwrap();
        let model = model.for_inference_as(
            Numerics::Performance,
            WeightOptions::default(),
            &manifest.plan(),
        );
        const CHUNK: usize = 64;
        let longest = CASES.iter().map(|c| c.prompt.len() + c.continuation.len());
        let shapes = Shapes::new(longest.max().unwrap().next_multiple_of(CHUNK), &[CHUNK]);
        let g = TracedGenerator::<_, burn_tt::Tt>::new(&model, &shapes, &d).unwrap();
        let got: Vec<Vec<Vec<f32>>> = CASES
            .iter()
            .map(|c| {
                let mut rows = vec![g.prefill(c.prompt).unwrap()];
                let fed = &c.continuation[..c.continuation.len() - 1];
                for (i, &token) in fed.iter().enumerate() {
                    rows.push(g.decode(token, c.prompt.len() + i).unwrap());
                }
                rows
            })
            .collect();
        let a = agreement(&CASES, &got, &reference);
        println!(
            "BENCH {{\"kind\":\"agreement\",\"model\":\"smollm2-1.7b-instruct\",\"run\":\"{dir}\",\
             \"positions\":{},\"top1\":{},\"top5\":{},\"pcc_mean\":{},\"pcc_min\":{}}}",
            a.positions, a.top1, a.top5, a.pcc_mean, a.pcc_min
        );
        // `step269`'s floors: the reference contract's agreement (100%, 0.999998) less the
        // owner's margin.
        assert!(
            a.top1 >= 0.98 && a.top5 >= 0.98 && a.pcc_mean >= 0.994998,
            "{dir}: {a}"
        );
    });
}
