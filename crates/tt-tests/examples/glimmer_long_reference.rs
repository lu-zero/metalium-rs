//! Muse Glimmer 1.5 in F32 after a long text, on the host, once: what
//! `silicon_glimmer_agreement` holds the cards to past the prompt set's lengths
//! (crates/tt-models/src/glimmer/README.md).
//!
//! ```text
//! cargo run --release -p tt-tests --example glimmer_long_reference -- \
//!     --text FILE --tokens 32736 --last 96 --chunk 960 --out FILE.safetensors
//! ```
//!
//! Writes `ids` (`[t]`), `rows` (`[n]`: the end of every whole `--chunk` tokens and each of the last
//! `--last` positions) and `logits` (`[n, vocab]`); then `short_logits`, those last positions again
//! where the model sees only the text's last `--short` (2,016) tokens: the control that parts what
//! length does from what the text does.
//!
//! The layers stream from the checkpoint one at a time, so it holds one layer and the two texts'
//! hidden states and keys. Its time goes with the tokens: 30B parameters, twice, a token.

use std::time::Instant;

use burn::tensor::{DType, Int, Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use safetensors::tensor::{Dtype, TensorView};
use tt_models::glimmer::{Glimmer, MUSE_GLIMMER_1_5};
use tt_models::llama::Precision;
use tt_serve::models::Model;
use tt_serve::text::Text;

const DEV: FlexDevice = FlexDevice;
/// Positions a layer takes at a time: 32 heads of `ROWS x t` scores.
const ROWS: usize = 512;

fn main() {
    let mut given = std::collections::HashMap::new();
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let value = args
            .next()
            .unwrap_or_else(|| panic!("{flag} takes a value"));
        given.insert(flag, value);
    }
    let text = |k: &str| given.get(k).unwrap_or_else(|| panic!("{k} is missing"));
    let number = |k: &str, or: usize| given.get(k).map_or(or, |v| v.parse().unwrap());
    let (tokens, last) = (number("--tokens", 32_736), number("--last", 96));
    let (chunk, short) = (number("--chunk", 960), number("--short", 2_016));
    assert!(last < short && short <= tokens && (tokens - last) % chunk == 0);

    let words = std::fs::read_to_string(text("--text")).unwrap();
    let model = Model::MuseGlimmer1_5;
    let tokenizer = Text::open(&model.dir(), model.family()).unwrap();
    let ids: Vec<i32> = tokenizer
        .raw_ids(&words)
        .unwrap()
        .iter()
        .map(|&t| t as i32)
        .collect();
    assert!(ids.len() >= tokens, "the text is {} tokens", ids.len());
    let ids = &ids[..tokens];

    let mut rows: Vec<usize> = (1..=(tokens - last) / chunk)
        .map(|i| i * chunk - 1)
        .collect();
    rows.extend(tokens - last..tokens);

    let (shell, _) = Glimmer::<Flex>::muse_glimmer_1_5(0, Precision::F32, &DEV).unwrap();
    let begun = Instant::now();
    let layer = |i| {
        println!("layer {i}, {:.0} s", begun.elapsed().as_secs_f64());
        Glimmer::<Flex>::muse_glimmer_1_5_layer(i, Precision::F32, &DEV).map(|(l, _)| l)
    };
    let depth = MUSE_GLIMMER_1_5.layers;
    let both = [ids, &ids[tokens - short..]];
    let runs = shell
        .streamed_with_taps(&both, depth, &[0], ROWS, DType::F32, &DEV, layer)
        .unwrap();

    let logits = |x: &Tensor<Flex, 3>, rows: &[usize]| -> Vec<u8> {
        let [_, t, h] = x.dims();
        let at: Vec<i32> = rows.iter().map(|&r| r as i32).collect();
        let at = Tensor::<Flex, 1, Int>::from_data(TensorData::new(at, [rows.len()]), &DEV);
        let x = shell.logits(x.clone().reshape([t, h]).select(0, at));
        let flat = x.into_data().to_vec::<f32>().unwrap();
        flat.iter().flat_map(|v| v.to_le_bytes()).collect()
    };
    let ends: Vec<usize> = (short - last..short).collect();
    let (long, control) = (logits(&runs[0].0, &rows), logits(&runs[1].0, &ends));
    let bytes = |v: Vec<i32>| -> Vec<u8> { v.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let (id_bytes, row_bytes) = (
        bytes(ids.to_vec()),
        bytes(rows.iter().map(|&r| r as i32).collect()),
    );
    let view = |t, shape: &[usize], b| TensorView::new(t, shape.to_vec(), b).unwrap();
    let vocab = MUSE_GLIMMER_1_5.vocab;
    let out = [
        ("ids", view(Dtype::I32, &[tokens], &id_bytes)),
        ("rows", view(Dtype::I32, &[rows.len()], &row_bytes)),
        ("logits", view(Dtype::F32, &[rows.len(), vocab], &long)),
        ("short_logits", view(Dtype::F32, &[last, vocab], &control)),
    ];
    safetensors::serialize_to_file(out, None, std::path::Path::new(text("--out"))).unwrap();
    println!(
        "{} rows in {:.0} s",
        rows.len(),
        begun.elapsed().as_secs_f64()
    );
}
