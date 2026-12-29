//! The classifiers `--model mnist` and `--model cnn` train, and their initial weights.

use burn::module::{Module, Param};
use burn::nn::Linear;
use burn::tensor::activation;
use burn::tensor::backend::Backend;
use burn::tensor::{DType, Tensor, TensorData};

use crate::{CLASSES, PIXELS};

#[derive(Module, Debug)]
struct Mlp<B: Backend> {
    layers: Vec<Linear<B>>,
    #[module(skip)]
    act: Act,
}

/// The hidden layer's activation (`--activation`): Burn's own functions, so
/// the example exercises whatever burn-tt runs of them on the card -- and
/// shows native execution and transfer costs in its timings.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Act {
    Relu,
    LeakyRelu,
    Gelu,
    Tanh,
    Sigmoid,
    Silu,
    HardSigmoid,
}

impl Act {
    pub(super) const ALL: [(&'static str, Act); 7] = [
        ("relu", Act::Relu),
        ("leaky-relu", Act::LeakyRelu),
        ("gelu", Act::Gelu),
        ("tanh", Act::Tanh),
        ("sigmoid", Act::Sigmoid),
        ("silu", Act::Silu),
        ("hard-sigmoid", Act::HardSigmoid),
    ];

    pub(super) fn name(self) -> &'static str {
        Act::ALL.iter().find(|(_, a)| *a == self).unwrap().0
    }

    fn apply<B: Backend>(self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        match self {
            Act::Relu => activation::relu(x),
            Act::LeakyRelu => activation::leaky_relu(x, 0.01),
            Act::Gelu => activation::gelu(x),
            Act::Tanh => activation::tanh(x),
            Act::Sigmoid => activation::sigmoid(x),
            Act::Silu => activation::silu(x),
            Act::HardSigmoid => activation::hard_sigmoid(x, 0.2, 0.5),
        }
    }
}

/// The initial weights, drawn once so the card and the host start the same,
/// and the activation between the layers.
pub(super) struct Init {
    pub(super) layers: Vec<(TensorData, TensorData)>,
    pub(super) act: Act,
    pub(super) dtype: DType,
    pub(super) cnn: Option<tt_mnist::cnn::Init>,
}

pub(super) fn init(hidden: &[usize]) -> Init {
    let mut s: u64 = 0x3a15;
    let mut unit = move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 33) as f64 / (1u64 << 30) as f64 - 1.0) as f32
    };
    let mut layer = |d_in: usize, d_out: usize| {
        let k = 1.0 / (d_in as f32).sqrt();
        let w: Vec<f32> = (0..d_in * d_out).map(|_| unit() * k).collect();
        let b: Vec<f32> = (0..d_out).map(|_| unit() * k).collect();
        (
            TensorData::new(w, [d_in, d_out]),
            TensorData::new(b, [d_out]),
        )
    };
    let mut layers = Vec::new();
    let mut prev = PIXELS;
    for &h in hidden {
        layers.push(layer(prev, h));
        prev = h;
    }
    layers.push(layer(prev, CLASSES));
    Init {
        layers,
        act: Act::Relu,
        dtype: DType::F32,
        cnn: None,
    }
}

impl<B: Backend> Mlp<B> {
    fn new(init: &Init, device: &B::Device) -> Self {
        let linear = |(w, b): &(TensorData, TensorData)| Linear {
            weight: Param::from_tensor(Tensor::from_data(w.clone(), (device, init.dtype))),
            bias: Some(Param::from_tensor(Tensor::from_data(
                b.clone(),
                (device, init.dtype),
            ))),
        };
        Mlp {
            layers: init.layers.iter().map(linear).collect(),
            act: init.act,
        }
    }

    fn forward(&self, mut x: Tensor<B, 2>) -> Tensor<B, 2> {
        let n = self.layers.len();
        for (i, layer) in self.layers.iter().enumerate() {
            x = layer.forward(x);
            if i + 1 < n {
                x = self.act.apply(x);
            }
        }
        x
    }
}

/// Both classifiers use the same optimizer, resident dataset and trace paths.
#[derive(Module, Debug)]
pub(super) struct Classifier<B: Backend> {
    mlp: Option<Mlp<B>>,
    cnn: Option<tt_mnist::cnn::Cnn<B>>,
}

impl<B: Backend> Classifier<B> {
    pub(super) fn new(init: &Init, device: &B::Device) -> Self {
        match &init.cnn {
            Some(cnn) => Self {
                mlp: None,
                cnn: Some(tt_mnist::cnn::Cnn::new(cnn, init.dtype, device)),
            },
            None => Self {
                mlp: Some(Mlp::new(init, device)),
                cnn: None,
            },
        }
    }

    pub(super) fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        match &self.cnn {
            Some(cnn) => cnn.forward(x),
            None => self.mlp.as_ref().expect("MLP classifier").forward(x),
        }
    }
}
