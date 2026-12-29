//! Muse Glimmer 1.5 on two cards against its own F32 after a long text, past what the prompt set's
//! gate reads (crates/tt-models/src/glimmer/README.md).
//!
//! `TT_GLIMMER_LONG=FILE cargo xtask bench --release --filter silicon_glimmer_agreement`, on both cards,
//! `FILE` written once by `examples/glimmer_long_reference.rs`.

#![cfg(feature = "silicon")]

use safetensors::SafeTensors;
use tt_models::glimmer::checkpoint::Checkpoint;
use tt_models::glimmer::sharded::ShardedGlimmer;
use tt_models::glimmer::traced::{card_storage, Plan, Traced, FIDELITY};
use tt_models::glimmer::MUSE_GLIMMER_1_5;
use tt_models::parallel::RingLink;
use tt_models::prompt_sets::pearson;
use tt_tests::burn_device::{with_mesh_pair, Config};

const CHUNK: usize = 960;

fn words(bytes: &[u8]) -> impl Iterator<Item = [u8; 4]> + '_ {
    bytes.chunks_exact(4).map(|b| b.try_into().unwrap())
}

/// `got`'s rows against `want`'s: the shares whose likeliest token is `want`'s, and has `want`'s among
/// its five, then the mean and least correlation.
fn against(name: &str, got: &[Vec<f32>], want: &[Vec<f32>]) -> [f64; 4] {
    assert_eq!(got.len(), want.len());
    let best = |r: &[f32]| (0..r.len()).max_by(|&a, &b| r[a].total_cmp(&r[b])).unwrap();
    let (mut top1, mut top5, mut sum, mut least) = (0, 0, 0.0, f64::INFINITY);
    for (row, (got, want)) in got.iter().zip(want).enumerate() {
        let to = best(want);
        let above = got.iter().filter(|&&x| x > got[to]).count();
        top1 += usize::from(above == 0);
        top5 += usize::from(above < 5);
        if above > 0 {
            // By how much the reference preferred its token to the one taken here.
            let took = best(got);
            println!(
                "MISS {name}, row {row}: took {took} for {to}, which the reference has {:.3} above it and the cards {:.3} below",
                want[to] - want[took],
                got[took] - got[to]
            );
        }
        let r = pearson(got, want);
        assert!(r.is_finite(), "{name}: a row that is not finite");
        sum += r;
        least = least.min(r);
    }
    let n = got.len() as f64;
    let of = [top1 as f64 / n, top5 as f64 / n, sum / n, least];
    println!(
        "AGREEMENT {name}: {n} positions: top-1 {:.2}%, top-5 {:.2}%, PCC mean {:.6} (least {:.6})",
        of[0] * 100.0,
        of[1] * 100.0,
        of[2],
        of[3]
    );
    of
}

/// The text read a chunk at a time, each chunk's last row, then its last tokens a step each from a
/// slot; and those tokens again after only the text's end. The performance contract's thresholds
/// (top-1 and top-5 0.98, PCC 0.995) are the prompt set's, where the model is sure of most tokens;
/// this text's next token often is not, so the share of likeliest tokens is reported and the
/// correlation is what is held.
#[test]
#[ignore = "a probe (both cards, ~15 minutes, a file from examples/glimmer_long_reference.rs); run with cargo xtask bench"]
fn glimmer_agrees_with_its_f32_after_a_long_text() {
    let file = std::env::var("TT_GLIMMER_LONG").expect("TT_GLIMMER_LONG names the reference");
    let bytes = std::fs::read(&file).unwrap_or_else(|e| panic!("{file}: {e}"));
    let kept = SafeTensors::deserialize(&bytes).unwrap();
    let ints = |k: &str| -> Vec<i32> {
        let t = kept.tensor(k).unwrap();
        words(t.data()).map(i32::from_le_bytes).collect()
    };
    let logits = |k: &str| -> Vec<Vec<f32>> {
        let t = kept.tensor(k).unwrap();
        let row = 4 * t.shape()[1];
        let rows = t.data().chunks(row);
        rows.map(|r| words(r).map(f32::from_le_bytes).collect())
            .collect()
    };
    let (ids, rows) = (ints("ids"), ints("rows"));
    let (want, short) = (logits("logits"), logits("short_logits"));
    let last = short.len();
    let read = ids.len() - last;
    assert_eq!(rows[0] as usize, CHUNK - 1, "the reference's chunk");
    let config = Config {
        tiles: Some(burn_tt::TileChoice::All),
        fidelity: FIDELITY,
        ..Config::default()
    };
    with_mesh_pair(config, |devices| {
        for d in devices {
            burn_tt::set_capture_reuse(d, true).unwrap();
        }
        let weights = Checkpoint::muse_glimmer_1_5(MUSE_GLIMMER_1_5.layers).unwrap();
        let model = ShardedGlimmer::<burn_tt::Tt>::new(
            &MUSE_GLIMMER_1_5,
            MUSE_GLIMMER_1_5.layers,
            &weights,
            &card_storage(),
            &devices,
            std::sync::Arc::new(RingLink),
        );
        let g = Traced::new(&model, &Plan::for_context(ids.len(), 1, &[CHUNK])).unwrap();
        println!("lengths {:?}", g.plan().lens);
        let run = |ids: &[i32], read: usize| -> [Vec<Vec<f32>>; 2] {
            let chunks = ids[..read].chunks(CHUNK).enumerate();
            let ends = chunks.map(|(i, c)| g.chunk_logits(c, i * CHUNK).unwrap());
            let ends = ends.collect();
            g.commit(0, read).unwrap();
            let steps = (read..ids.len()).map(|p| {
                let mut rows = g.step_logits(&[ids[p]], &[p]).unwrap();
                rows.remove(0)
            });
            [ends, steps.collect()]
        };
        let [ends, steps] = run(&ids, read);
        let [_, after] = run(&ids[read - 2 * CHUNK..], 2 * CHUNK);
        against(
            "a chunk's last row, over the text",
            &ends,
            &want[..ends.len()],
        );
        let long = against("steps after the text", &steps, &want[ends.len()..]);
        let control = against("the same steps after its last 1,920 tokens", &after, &short);
        println!(
            "length costs {:.6} of the mean correlation",
            control[2] - long[2]
        );
        assert!(long[2] >= 0.995 && control[2] >= 0.995);
    });
}
