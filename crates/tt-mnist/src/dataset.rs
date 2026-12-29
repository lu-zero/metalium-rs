//! MNIST as the binary carries it, and what a step takes of it: a batch's labels, or a batch
//! selected on the card from the training set kept there (`--resident-data`).

use burn::backend::Autodiff;
use burn::tensor::backend::Backend;
use burn::tensor::{Int, Tensor, TensorData};
use burn_tt::{TtBackend, TtDevice};

use crate::{BATCH, PIXELS};

pub(super) struct Split {
    pub(super) images: Vec<f32>,
    pub(super) labels: Vec<u8>,
    pub(super) n: usize,
}

fn inflate(packed: &[u8]) -> Vec<u8> {
    miniz_oxide::inflate::decompress_to_vec(packed).expect("the embedded data inflates")
}

fn idx(images: &[u8], labels: &[u8]) -> Split {
    let word = |b: &[u8], i: usize| u32::from_be_bytes(b[4 * i..4 * i + 4].try_into().unwrap());
    assert_eq!(word(images, 0), 0x803, "not an IDX image file");
    assert_eq!(word(labels, 0), 0x801, "not an IDX label file");
    let n = word(images, 1) as usize;
    assert_eq!(n, word(labels, 1) as usize);
    Split {
        images: images[16..].iter().map(|&p| f32::from(p) / 255.0).collect(),
        labels: labels[8..].to_vec(),
        n,
    }
}

pub(super) fn mnist() -> (Split, Split) {
    macro_rules! embedded {
        ($name:literal) => {
            inflate(include_bytes!(concat!(
                env!("OUT_DIR"),
                "/",
                $name,
                ".deflate"
            )))
        };
    }
    (
        idx(
            &embedded!("train-images-idx3-ubyte"),
            &embedded!("train-labels-idx1-ubyte"),
        ),
        idx(
            &embedded!("t10k-images-idx3-ubyte"),
            &embedded!("t10k-labels-idx1-ubyte"),
        ),
    )
}

pub(super) fn labels<B: Backend>(
    split: &Split,
    from: usize,
    n: usize,
    device: &B::Device,
) -> Tensor<B, 1, Int> {
    let y: Vec<i32> = split.labels[from..from + n]
        .iter()
        .map(|&l| i32::from(l))
        .collect();
    Tensor::from_data(TensorData::new(y, [n]), device)
}

/// What `--resident-data` may hold on a card: the training set (~200 MB as stored) with room.
const RESIDENT_BUDGET: u64 = 512 << 20;

/// `--resident-data`: the first `samples` training images and their labels kept on `device`
/// (`burn_tt::resident`), opt-in and bounded by [`RESIDENT_BUDGET`].
pub(super) fn resident_set(
    train: &Split,
    samples: usize,
    device: &TtDevice,
) -> burn_tt::resident::ResidentSet {
    let labels: Vec<i32> = train.labels[..samples]
        .iter()
        .map(|&l| i32::from(l))
        .collect();
    burn_tt::resident::ResidentSet::upload(
        device,
        vec![
            TensorData::new(train.images[..samples * PIXELS].to_vec(), [samples, PIXELS]),
            TensorData::new(labels, [samples]),
        ],
        RESIDENT_BUDGET,
    )
    .unwrap_or_else(|e| {
        eprintln!("--resident-data: {e}");
        std::process::exit(1);
    })
}

/// Rows `[at, at + BATCH)`: a batch's indices into the resident set.
pub(super) fn rows_from(at: usize) -> Vec<u32> {
    (at..at + BATCH).map(|r| r as u32).collect()
}

/// The batch `idx` (a trace input: an I32 index tensor) names in `set`, selected on the card, as
/// the autodiff tensors a step takes.
pub(super) fn resident_batch(
    set: &burn_tt::resident::ResidentSet,
    idx: &burn_tt::TtTensor,
) -> (
    Tensor<Autodiff<TtBackend>, 2>,
    Tensor<Autodiff<TtBackend>, 1, Int>,
) {
    let idx = Tensor::<TtBackend, 1, Int>::from_primitive(idx.clone());
    let n = idx.dims()[0];
    let mut cols = set.batch(&idx).into_iter();
    let x = cols
        .next()
        .and_then(|c| c.float())
        .expect("the images column");
    let y = cols
        .next()
        .and_then(|c| c.int())
        .expect("the labels column");
    (Tensor::from_inner(x), Tensor::from_inner(y.reshape([n])))
}
