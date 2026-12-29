//! How many tokens a round Muse Glimmer 1.5's DFlash-2 draft gets accepted, on the host and without
//! generating anything (`crates/tt-models/src/glimmer/README.md`):
//!
//! ```text
//! cargo run --release -p tt-models --features oracle --bin glimmer-acceptance -- \
//!     --transcripts FILE.json --keep DIR [--blocks 4,8,12,16] [--rounds FILE.jsonl] [--controls]
//! cargo run --release -p tt-models --features oracle --bin glimmer-acceptance -- --prompt-set --keep DIR
//! ```
//!
//! `FILE.json` is `[{"name": "..", "prompt": [ids], "continuation": [ids], "sampled": false}]`. A
//! continuation is what the target wrote after the prompt: greedily, or (`"sampled": true`) at
//! temperature 1.0, top-p 0.95, top-k 64, the checkpoint's `generation_config.json`.
//!
//! One pass of the target over each whole transcript (every layer read from the checkpoint once for
//! them all, ~6 minutes, F32) gives the features the draft reads and the target's likeliest tokens
//! after every position. They are kept in `DIR` (134 KB a token), so another run with other blocks
//! skips the pass. The draft then runs at the start of every round, on the context the tokens
//! before it leave, and each round starts where the one before it ended (`tt_models::acceptance`).
//!
//! `--controls` repeats block 16 with the head's logits scaled and capped as the target's own are.
//! `--taps 0,12,24,36,48` gives the draft other layers' output than its configuration names (a control
//! too; kept apart in `DIR`).

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::tensor::{DType, Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use safetensors::tensor::{Dtype, SafeTensors, TensorView};
use tt_models::acceptance::{
    agreeing, drawn, expected, histogram, replay, splitmix, tokens_a_round, Round, Sampling,
};
use tt_models::glimmer::dflash::{DFlash, DFlashDrafter, Read, MUSE_GLIMMER_1_5_DFLASH};
use tt_models::glimmer::{Glimmer, MUSE_GLIMMER_1_5};
use tt_models::llama::Precision;

type B = Flex;
const DEV: FlexDevice = FlexDevice;
/// `generation_config.json` of the target.
const SAMPLING: Sampling = Sampling {
    temperature: 1.0,
    top_p: 0.95,
    top_k: 64,
};
/// Rows of a transcript a layer takes at a time, and rows whose logits are held at once.
const ROWS: usize = 512;
const HEAD_ROWS: usize = 128;
/// Walks drawn over a sampled transcript.
const WALKS: usize = 16;

#[derive(serde::Deserialize)]
struct Case {
    name: String,
    prompt: Vec<i32>,
    continuation: Vec<i32>,
    #[serde(default)]
    sampled: bool,
}

/// What the target's pass over a transcript leaves.
struct Target {
    /// `[t, taps, hidden]`.
    taps: Tensor<B, 3>,
    /// The `top_k` likeliest tokens after each position and their logits, likeliest first.
    likeliest: Vec<Vec<(i32, f32)>>,
}

struct Args {
    cases: Vec<Case>,
    keep: PathBuf,
    blocks: Vec<usize>,
    rounds: Option<PathBuf>,
    controls: bool,
    taps: Vec<usize>,
}

fn numbers(list: &str) -> Vec<usize> {
    let number = |n: &str| n.trim().parse().unwrap_or_else(|e| panic!("{n}: {e}"));
    list.split(',').map(number).collect()
}

fn args() -> Args {
    let mut a = Args {
        cases: Vec::new(),
        keep: PathBuf::new(),
        blocks: vec![4, 8, 12, 16],
        rounds: None,
        controls: false,
        taps: MUSE_GLIMMER_1_5_DFLASH.taps.to_vec(),
    };
    let mut given = std::env::args().skip(1);
    while let Some(flag) = given.next() {
        let mut value = || {
            given
                .next()
                .unwrap_or_else(|| panic!("{flag} takes a value"))
        };
        match flag.as_str() {
            "--transcripts" => {
                let path = value();
                let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
                let read: Vec<Case> =
                    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{path}: {e}"));
                a.cases.extend(read);
            }
            "--prompt-set" => a.cases.extend(
                tt_models::prompt_sets::muse_glimmer_1_5::CASES
                    .iter()
                    .map(|c| Case {
                        name: c.chat.to_string(),
                        prompt: c.prompt.to_vec(),
                        continuation: c.continuation.to_vec(),
                        sampled: false,
                    }),
            ),
            "--keep" => a.keep = value().into(),
            "--blocks" => a.blocks = numbers(&value()),
            "--taps" => a.taps = numbers(&value()),
            "--rounds" => a.rounds = Some(value().into()),
            "--controls" => a.controls = true,
            other => panic!("unknown argument {other}; see the head of glimmer_acceptance.rs"),
        }
    }
    assert!(
        !a.cases.is_empty(),
        "--transcripts FILE.json or --prompt-set"
    );
    assert!(!a.keep.as_os_str().is_empty(), "--keep DIR");
    let vocab = MUSE_GLIMMER_1_5.vocab as i32;
    for c in &a.cases {
        assert!(
            !c.prompt.is_empty() && c.continuation.len() >= 2,
            "{}",
            c.name
        );
        let mut ids = c.prompt.iter().chain(&c.continuation);
        assert!(ids.all(|id| (0..vocab).contains(id)), "{}: a token", c.name);
    }
    a
}

/// FNV-1a over the token ids and the taps: the name of what is kept for a transcript.
fn name_of(ids: &[i32], taps: &[usize]) -> String {
    let taps = taps.iter().map(|&t| t as i32);
    let hash = ids
        .iter()
        .copied()
        .chain(taps)
        .flat_map(|id| id.to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
            (h ^ b as u64).wrapping_mul(0x0100_0000_01b3)
        });
    format!("target-{hash:016x}-{}.safetensors", ids.len())
}

fn bytes<T: Copy, const N: usize>(v: &[T], le: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    v.iter().flat_map(|&x| le(x)).collect()
}

fn write(path: &Path, ids: &[i32], t: &Target) {
    let dims = t.taps.dims();
    let taps = t.taps.clone().into_data().to_vec::<f32>().unwrap();
    let taps = bytes(&taps, f32::to_le_bytes);
    let each = t.likeliest.iter().flatten();
    let tokens: Vec<i32> = each.clone().map(|x| x.0).collect();
    let logits: Vec<f32> = each.map(|x| x.1).collect();
    let (ids_b, tokens_b) = (
        bytes(ids, i32::to_le_bytes),
        bytes(&tokens, i32::to_le_bytes),
    );
    let logits_b = bytes(&logits, f32::to_le_bytes);
    let top = vec![ids.len(), SAMPLING.top_k];
    let view = |dtype, shape, data| TensorView::new(dtype, shape, data).unwrap();
    let all = [
        ("ids", view(Dtype::I32, vec![ids.len()], &ids_b)),
        ("taps", view(Dtype::F32, dims.to_vec(), &taps)),
        ("tokens", view(Dtype::I32, top.clone(), &tokens_b)),
        ("logits", view(Dtype::F32, top, &logits_b)),
    ];
    // Under its final name only once whole.
    let part = path.with_extension("partial");
    safetensors::serialize_to_file(all, None, &part).unwrap();
    std::fs::rename(part, path).unwrap();
}

fn read(path: &Path, ids: &[i32]) -> Target {
    let data = std::fs::read(path).unwrap();
    let file = SafeTensors::deserialize(&data).unwrap();
    let words = |name: &str| -> Vec<[u8; 4]> {
        let view = file.tensor(name).unwrap();
        view.data()
            .chunks_exact(4)
            .map(|b| b.try_into().unwrap())
            .collect()
    };
    let int = |name| words(name).into_iter().map(i32::from_le_bytes);
    let float = |name| words(name).into_iter().map(f32::from_le_bytes);
    assert_eq!(int("ids").collect::<Vec<_>>(), ids, "{}", path.display());
    let shape: [usize; 3] = file.tensor("taps").unwrap().shape().try_into().unwrap();
    let likeliest: Vec<(i32, f32)> = int("tokens").zip(float("logits")).collect();
    Target {
        taps: Tensor::from_data(TensorData::new(float("taps").collect(), shape), &DEV),
        likeliest: likeliest
            .chunks(SAMPLING.top_k)
            .map(<[_]>::to_vec)
            .collect(),
    }
}

/// The target over every transcript `keep` lacks.
fn run_target(shell: &Glimmer<B>, taps: &[usize], missing: &[(PathBuf, Vec<i32>)]) {
    let sequences: Vec<&[i32]> = missing.iter().map(|(_, ids)| ids.as_slice()).collect();
    let started = Instant::now();
    let runs = shell
        .streamed_with_taps(
            &sequences,
            MUSE_GLIMMER_1_5.layers,
            taps,
            ROWS,
            DType::F32,
            &DEV,
            |i| {
                eprintln!("layer {i}, {:.0} s", started.elapsed().as_secs_f64());
                Glimmer::<B>::muse_glimmer_1_5_layer(i, Precision::F32, &DEV).map(|(l, _)| l)
            },
        )
        .unwrap();
    for ((path, ids), (x, taps)) in missing.iter().zip(runs) {
        let [_, t, h] = x.dims();
        let x = x.reshape([t, h]);
        let mut likeliest = Vec::with_capacity(t);
        for from in (0..t).step_by(HEAD_ROWS) {
            let rows = x.clone().slice([from..(from + HEAD_ROWS).min(t), 0..h]);
            let logits = shell.logits(rows);
            let vocab = logits.dims()[1];
            for row in logits.into_data().to_vec::<f32>().unwrap().chunks(vocab) {
                let mut order: Vec<i32> = (0..vocab as i32).collect();
                // Equal logits by the lower id: `torch.argmax`'s choice among them.
                let by =
                    |a: &i32, b: &i32| row[*b as usize].total_cmp(&row[*a as usize]).then(a.cmp(b));
                order.select_nth_unstable_by(SAMPLING.top_k, by);
                order.truncate(SAMPLING.top_k);
                order.sort_unstable_by(by);
                likeliest.push(order.into_iter().map(|i| (i, row[i as usize])).collect());
            }
        }
        write(path, ids, &Target { taps, likeliest });
    }
    eprintln!(
        "the target's pass: {:.0} s",
        started.elapsed().as_secs_f64()
    );
}

/// What one block length gave over one transcript.
struct Measured {
    walks: Vec<Vec<Round>>,
    /// The estimate of the drafts accepted under sampling at each of the greedy walk's rounds.
    estimates: Vec<(Round, f64)>,
    /// Sampled walks that met a token the target gives no probability.
    foreign: usize,
}

fn measure(
    drafter: &mut DFlashDrafter<'_, B>,
    c: &Case,
    ids: &[i32],
    t: &Target,
    block: usize,
) -> Measured {
    let k = block - 1;
    let greedy = !c.sampled;
    let mut estimates = HashMap::new();
    let mut foreign = 0;
    let mut state: Vec<u64> = (0..WALKS as u64).map(|w| w << 32 | block as u64).collect();
    let walks = replay(
        c.prompt.len(),
        ids.len(),
        k,
        if greedy { 1 } else { WALKS },
        |at| -> (Vec<i32>, Read) {
            let held = drafter.len();
            if at > held {
                drafter.inject(t.taps.clone().narrow(0, held, at - held));
            }
            let lattice = drafter.lattice(ids[at], k);
            (lattice.drafts(), lattice.read())
        },
        |walk, at, (drafts, read)| {
            let truth = &ids[at + 1..];
            // Place `i` follows the token at `at + i`.
            let p = |i: usize| SAMPLING.target(&t.likeliest[at + i]);
            let q = |i: usize, before: Option<i32>| read.law(i, before, &SAMPLING);
            if greedy {
                estimates.insert(at, expected(k, truth, p, q));
                agreeing(drafts, truth)
            } else {
                let (accepted, out) = drawn(k, truth, p, q, || splitmix(&mut state[walk]));
                foreign += out as usize;
                accepted
            }
        },
    );
    let estimates = match greedy {
        true => walks[0].iter().map(|r| (*r, estimates[&r.at])).collect(),
        false => Vec::new(),
    };
    Measured {
        walks,
        estimates,
        foreign,
    }
}

fn estimate(of: &[(Round, f64)]) -> Option<f64> {
    let whole: Vec<f64> = of.iter().filter(|(r, _)| r.whole).map(|x| x.1).collect();
    (!whole.is_empty()).then(|| 1.0 + whole.iter().sum::<f64>() / whole.len() as f64)
}

fn show(x: Option<f64>) -> String {
    x.map_or("-".into(), |x| format!("{x:.2}"))
}

fn table(
    cases: &[(Case, Vec<i32>, Target)],
    draft: &DFlash<B>,
    shell: &Glimmer<B>,
    blocks: &[usize],
    mut log: Option<&mut std::fs::File>,
    what: &str,
) {
    println!("\n| {what}: transcript | tokens | block | tokens a round | whole rounds | tokens / passes to its end | sampled: tokens a round | accepted drafts, rounds with 0, 1, .. |");
    println!("|---|--:|--:|--:|--:|--:|--:|---|");
    for &block in blocks {
        let (mut rounds, mut estimates, mut walks) = (Vec::new(), Vec::new(), Vec::new());
        let (mut written, mut passes) = (0, 0);
        for (c, ids, t) in cases {
            let started = Instant::now();
            let mut drafter = DFlashDrafter::new(draft, shell, &DEV);
            let m = measure(&mut drafter, c, ids, t, block);
            let all: Vec<Round> = m.walks.concat();
            // Every token after the first, which the prompt's pass gives, over the passes of a walk.
            let tokens = (c.continuation.len() - 1) * m.walks.len();
            let ends = tokens as f64 / all.len() as f64;
            let (greedy, sampled) = match c.sampled {
                false => (
                    tokens_a_round(&all),
                    estimate(&m.estimates).map(|e| format!("{e:.2} (estimate)")),
                ),
                true => (
                    None,
                    tokens_a_round(&all).map(|e| format!("{e:.2} ({WALKS} walks)")),
                ),
            };
            println!(
                "| {} | {} + {} | {block} | {} | {} | {ends:.2} | {} | {:?} |",
                c.name,
                c.prompt.len(),
                c.continuation.len(),
                show(greedy),
                all.iter().filter(|r| r.whole).count(),
                sampled.unwrap_or("-".into()),
                histogram(&all, block - 1),
            );
            if m.foreign > 0 {
                println!(
                    "{} of {WALKS} walks' rounds met a token the F32 target cannot sample",
                    m.foreign
                );
            }
            if let Some(log) = log.as_deref_mut() {
                let of: Vec<Vec<(usize, usize, bool)>> = m
                    .walks
                    .iter()
                    .map(|w| w.iter().map(|r| (r.at, r.accepted, r.whole)).collect())
                    .collect();
                let line = serde_json::json!({"what": what, "name": c.name, "block": block, "sampled": c.sampled, "prompt": c.prompt.len(), "len": ids.len(), "rounds": of});
                writeln!(log, "{line}").unwrap();
            }
            eprintln!(
                "{} block {block}: {:.1} s",
                c.name,
                started.elapsed().as_secs_f64()
            );
            match c.sampled {
                false => {
                    written += tokens;
                    passes += all.len();
                    rounds.extend(all);
                    estimates.extend(m.estimates);
                }
                true => walks.extend(all),
            }
        }
        println!(
            "| **all** | | {block} | **{}** | {} | {} | {} | {:?} |",
            show(tokens_a_round(&rounds)),
            rounds.iter().filter(|r| r.whole).count(),
            show((passes > 0).then_some(written as f64 / passes as f64)),
            match (estimate(&estimates), tokens_a_round(&walks)) {
                (e, None) => format!("{} (estimate)", show(e)),
                (e, w) => format!("{} (estimate), {} (walks)", show(e), show(w)),
            },
            histogram(&rounds, block - 1),
        );
    }
}

fn main() {
    let a = args();
    std::fs::create_dir_all(&a.keep).unwrap();
    let (shell, _) = Glimmer::<B>::muse_glimmer_1_5(0, Precision::F32, &DEV).unwrap();
    let named = |ids: &[i32]| a.keep.join(name_of(ids, &a.taps));
    let ids = |c: &Case| [&c.prompt[..], &c.continuation[..]].concat();
    let missing: Vec<(PathBuf, Vec<i32>)> = a
        .cases
        .iter()
        .map(ids)
        .map(|i| (named(&i), i))
        .filter(|(p, _)| !p.exists())
        .collect();
    if !missing.is_empty() {
        run_target(&shell, &a.taps, &missing);
    }
    let cases: Vec<(Case, Vec<i32>, Target)> = a
        .cases
        .into_iter()
        .map(|c| {
            let ids = ids(&c);
            let t = read(&a.keep.join(name_of(&ids, &a.taps)), &ids);
            (c, ids, t)
        })
        .collect();

    println!("The target's own greedy choice against the transcripts:");
    for (c, ids, t) in &cases {
        // The choice after position `i - 1` against token `i`, and how far below it the token was.
        let other: Vec<String> = (c.prompt.len()..ids.len())
            .filter_map(|i| {
                let top = &t.likeliest[i - 1];
                let below = top.iter().find(|x| x.0 == ids[i]).map(|x| top[0].1 - x.1);
                (top[0].0 != ids[i]).then(|| match below {
                    Some(b) => format!("{} ({b:.3} below)", i - c.prompt.len()),
                    None => format!(
                        "{} (past the {} likeliest)",
                        i - c.prompt.len(),
                        SAMPLING.top_k
                    ),
                })
            })
            .collect();
        println!(
            "- {}{}: {} of {} tokens differ{}{}",
            c.name,
            if c.sampled { " (sampled)" } else { "" },
            other.len(),
            c.continuation.len(),
            if other.is_empty() { "" } else { ": " },
            other.join(", ")
        );
    }

    let (draft, loaded) = DFlash::<B>::muse_glimmer_1_5(&DEV).unwrap();
    eprintln!("the draft: {} tensors", loaded.applied);
    let mut log = a.rounds.map(|p| std::fs::File::create(p).unwrap());
    table(&cases, &draft, &shell, &a.blocks, log.as_mut(), "draft");
    if a.controls {
        let of = MUSE_GLIMMER_1_5;
        let draft = draft.with_logits(of.output_multiplier, Some(of.logit_cap));
        table(
            &cases,
            &draft,
            &shell,
            &[16],
            log.as_mut(),
            "control, logits scaled and capped",
        );
    }
}
