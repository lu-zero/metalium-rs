//! A model as the quantizer sees it: layers run one at a time on the host, the activations its
//! matrices read, and the matrices themselves.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use burn::backend::Autodiff;
use burn::module::{AutodiffModule, Module, ModuleMapper, ModuleVisitor, Param};
use burn::tensor::backend::{AutodiffBackend, Backend};
use burn::tensor::{Int, Tensor, TensorData};
use burn_flex::{Flex, FlexDevice};
use tt_models::llama::{ActFn, Llama};

/// A matrix to quantize.
#[derive(Clone, Debug)]
pub struct Matrix {
    /// Its parameter path: `layers.3.mlp.up_proj.weight`.
    pub name: String,
    /// What it is in every layer: `mlp.up_proj`.
    pub kind: &'static str,
    pub layer: usize,
    /// The matrix inference stores it in, fused with others or alone: one format for all of it.
    pub stored: String,
    /// The activation it multiplies, one of its layer's sites.
    pub site: &'static str,
}

/// A layer's inputs to its matrices, by site.
pub type Sites = HashMap<String, Tensor<Flex, 3>>;

/// What calibrating and rounding ask of a model: one layer at a time, so a model too large for
/// the host can read each from its checkpoint ([`crate::glimmer`]).
pub trait Stages: Sync {
    fn depth(&self) -> usize;
    fn matrices(&self) -> Vec<Matrix>;
    /// `[1, t, hidden]`.
    fn embed(&self, tokens: &[i32]) -> Tensor<Flex, 3>;
    /// Layer `index` over a whole sequence, and what each site saw.
    fn layer(&self, index: usize, x: Tensor<Flex, 3>) -> (Tensor<Flex, 3>, Sites);
    /// The matrix `name`, `[inputs, outputs]`.
    fn weight(&self, name: &str) -> Tensor<Flex, 2>;
}

/// A model held whole, which can be scored, changed and refined.
pub trait Whole: Stages + Clone {
    /// What `site` of layer `index` sees over a whole sequence, computing little beyond it.
    fn site(&self, index: usize, x: Tensor<Flex, 3>, site: &str) -> Tensor<Flex, 3>;
    /// `[t, vocab]`: the prediction after every position.
    fn logits(&self, x: Tensor<Flex, 3>) -> Tensor<Flex, 2>;
    /// The same model with these matrices in place of its own.
    fn with_weights(self, weights: HashMap<String, Tensor<Flex, 2>>) -> Self;

    /// A parameter that is no matrix to quantize: a norm's gains.
    fn values(&self, name: &str) -> Values;
    fn with_values(self, values: HashMap<String, Values>) -> Self;
    /// The norm gains layer `index` applies.
    fn gains(&self, index: usize) -> Vec<String>;
    /// Every float parameter's path.
    fn parameters(&self) -> Vec<String>;
    /// The same function with each matrix's outputs reordered and rescaled so that the 16 under
    /// one exponent are of a size ([`crate::equalize`]).
    fn equalized(self) -> Self;
    /// [`strayed`] of layer `index` over `x` `[b, t, hidden]` from `target`, and its gradient by
    /// the layer's parameters.
    fn gradients(
        &self,
        index: usize,
        x: Tensor<Flex, 3>,
        target: Tensor<Flex, 3>,
    ) -> (f64, HashMap<String, Vec<f32>>);

    /// Every position's prediction, layer after layer.
    fn run(&self, tokens: &[i32]) -> Tensor<Flex, 2> {
        let x = (0..self.depth()).fold(self.embed(tokens), |x, l| self.layer(l, x).0);
        self.logits(x)
    }
}

/// How far `y` is from `target`, both `[b, t, hidden]`: each position's squared error as a share
/// of the target's own square, which is what the next norm divides by, so that the few positions
/// with very large activations do not drown the rest.
pub fn strayed<B: Backend>(y: Tensor<B, 3>, target: Tensor<B, 3>) -> Tensor<B, 1> {
    let own = target.clone().powi_scalar(2).mean_dim(2);
    ((y - target).powi_scalar(2).mean_dim(2) / own).mean()
}

/// [`Whole::site`] on any backend.
pub fn site_of<B: Backend>(
    model: &Llama<B>,
    index: usize,
    x: Tensor<B, 3>,
    site: &str,
) -> Tensor<B, 3> {
    let seen = Arc::new(Mutex::new(None));
    let tap: ActFn<B> = {
        let (seen, site) = (seen.clone(), site.to_string());
        Arc::new(move |name, t| {
            let mut seen = seen.lock().unwrap();
            if seen.is_none() && name.rsplit('.').next() == Some(&site) {
                *seen = Some(t.clone());
            }
            // What follows is thrown away: one position of it will do, wherever the layer only
            // adds the result to its stream (which broadcasts). Attention needs them all.
            match (&*seen, name.ends_with("attn_in")) {
                (Some(_), false) => t.narrow(1, 0, 1),
                _ => t,
            }
        })
    };
    model.whole_layer(index, x, Some(&tap));
    let seen = seen.lock().unwrap().take();
    seen.unwrap_or_else(|| panic!("layer {index} has no site '{site}'"))
}

/// Tracks the gradients of one layer's parameters, then collects them by path.
struct Grads<'a> {
    path: Vec<String>,
    layer: String,
    from: Option<&'a <Autodiff<Flex> as AutodiffBackend>::Gradients>,
    found: HashMap<String, Vec<f32>>,
}

impl ModuleMapper<Autodiff<Flex>> for Grads<'_> {
    fn enter_module(&mut self, name: &str, _: &str) {
        self.path.push(name.to_string());
    }
    fn exit_module(&mut self, _: &str, _: &str) {
        self.path.pop();
    }
    fn map_float<const D: usize>(
        &mut self,
        param: Param<Tensor<Autodiff<Flex>, D>>,
    ) -> Param<Tensor<Autodiff<Flex>, D>> {
        let ours = self.path.join(".").starts_with(&self.layer);
        param.set_require_grad(ours)
    }
}

impl ModuleVisitor<Autodiff<Flex>> for Grads<'_> {
    fn enter_module(&mut self, name: &str, _: &str) {
        self.path.push(name.to_string());
    }
    fn exit_module(&mut self, _: &str, _: &str) {
        self.path.pop();
    }
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<Autodiff<Flex>, D>>) {
        let name = self.path.join(".");
        if !name.starts_with(&self.layer) {
            return;
        }
        if let Some(g) = self.from.and_then(|from| param.val().grad(from)) {
            let g = g.into_data().to_vec::<f32>().expect("an F32 gradient");
            self.found.insert(name, g);
        }
    }
}

impl Stages for Llama<Flex> {
    fn depth(&self) -> usize {
        self.config().layers
    }

    fn matrices(&self) -> Vec<Matrix> {
        (0..self.depth())
            .flat_map(|layer| {
                [
                    ("self_attn.q_proj", "self_attn.qkv", "attn_in"),
                    ("self_attn.k_proj", "self_attn.qkv", "attn_in"),
                    ("self_attn.v_proj", "self_attn.qkv", "attn_in"),
                    ("self_attn.o_proj", "self_attn.o_proj", "attn_ctx"),
                    ("mlp.gate_proj", "mlp.gate_up", "mlp_in"),
                    ("mlp.up_proj", "mlp.gate_up", "mlp_in"),
                    ("mlp.down_proj", "mlp.down_proj", "mlp_hidden"),
                ]
                .map(|(kind, stored, site)| Matrix {
                    name: format!("layers.{layer}.{kind}.weight"),
                    kind,
                    layer,
                    stored: format!("layers.{layer}.{stored}.weight"),
                    site,
                })
            })
            .collect()
    }

    fn embed(&self, tokens: &[i32]) -> Tensor<Flex, 3> {
        let ids = TensorData::new(tokens.to_vec(), [1, tokens.len()]);
        Llama::embed(self, Tensor::<Flex, 2, Int>::from_data(ids, &FlexDevice))
    }

    fn layer(&self, index: usize, x: Tensor<Flex, 3>) -> (Tensor<Flex, 3>, Sites) {
        let seen = Arc::new(Mutex::new(Sites::new()));
        let tap: ActFn<Flex> = {
            let seen = seen.clone();
            Arc::new(move |name, t| {
                let site = name.rsplit('.').next().unwrap_or(name);
                seen.lock().unwrap().insert(site.to_string(), t.clone());
                t
            })
        };
        let y = self.whole_layer(index, x, Some(&tap));
        let seen = std::mem::take(&mut *seen.lock().unwrap());
        (y, seen)
    }

    fn weight(&self, name: &str) -> Tensor<Flex, 2> {
        let (dims, v) = find(self, name);
        Tensor::from_data(TensorData::new(v, dims), &FlexDevice)
    }
}

impl Whole for Llama<Flex> {
    fn values(&self, name: &str) -> Values {
        find(self, name)
    }

    fn with_values(self, values: HashMap<String, Values>) -> Self {
        replace(self, values)
    }

    fn gains(&self, index: usize) -> Vec<String> {
        ["input_layernorm", "post_attention_layernorm"]
            .map(|n| format!("layers.{index}.{n}.gamma"))
            .to_vec()
    }

    fn parameters(&self) -> Vec<String> {
        struct Names(Vec<String>, Vec<String>);
        impl ModuleVisitor<Flex> for Names {
            fn enter_module(&mut self, name: &str, _: &str) {
                self.0.push(name.to_string());
            }
            fn exit_module(&mut self, _: &str, _: &str) {
                self.0.pop();
            }
            fn visit_float<const D: usize>(&mut self, _: &Param<Tensor<Flex, D>>) {
                self.1.push(self.0.join("."));
            }
        }
        let mut names = Names(Vec::new(), Vec::new());
        self.visit(&mut names);
        names.1
    }

    fn equalized(self) -> Self {
        crate::equalize::llama(self)
    }

    fn gradients(
        &self,
        index: usize,
        x: Tensor<Flex, 3>,
        target: Tensor<Flex, 3>,
    ) -> (f64, HashMap<String, Vec<f32>>) {
        let mut grads = Grads {
            path: Vec::new(),
            layer: format!("layers.{index}."),
            from: None,
            found: HashMap::new(),
        };
        let model = Llama::<Autodiff<Flex>>::from_inner(self.clone()).map(&mut grads);
        let y = model.whole_layer(index, Tensor::from_inner(x), None);
        let loss = strayed(y, Tensor::from_inner(target));
        let from = loss.backward();
        grads.from = Some(&from);
        model.visit(&mut grads);
        let found = std::mem::take(&mut grads.found);
        (loss.into_scalar() as f64, found)
    }

    fn site(&self, index: usize, x: Tensor<Flex, 3>, site: &str) -> Tensor<Flex, 3> {
        site_of(self, index, x, site)
    }

    fn logits(&self, x: Tensor<Flex, 3>) -> Tensor<Flex, 2> {
        self.whole_logits(x)
    }

    fn with_weights(self, weights: HashMap<String, Tensor<Flex, 2>>) -> Self {
        let values = |t: Tensor<Flex, 2>| {
            let dims = t.dims().to_vec();
            (dims, t.into_data().to_vec::<f32>().expect("an F32 matrix"))
        };
        replace(
            self,
            weights.into_iter().map(|(n, w)| (n, values(w))).collect(),
        )
    }
}

/// A parameter's shape and values.
pub type Values = (Vec<usize>, Vec<f32>);

/// The float parameter of `module` at path `name`.
pub fn find<M: Module<Flex>>(module: &M, name: &str) -> Values {
    struct Find<'a> {
        path: Vec<String>,
        name: &'a str,
        found: Option<Values>,
    }
    impl ModuleVisitor<Flex> for Find<'_> {
        fn enter_module(&mut self, name: &str, _: &str) {
            self.path.push(name.to_string());
        }
        fn exit_module(&mut self, _: &str, _: &str) {
            self.path.pop();
        }
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<Flex, D>>) {
            if self.path.join(".") == self.name {
                let t = param.val();
                let values = t.to_data().to_vec::<f32>().expect("an F32 parameter");
                self.found = Some((t.dims().to_vec(), values));
            }
        }
    }
    let mut v = Find {
        path: Vec::new(),
        name,
        found: None,
    };
    module.visit(&mut v);
    v.found.unwrap_or_else(|| panic!("no parameter '{name}'"))
}

/// `module` with each float parameter `values` names replaced; every name must be one of its own.
pub fn replace<M: Module<Flex>>(module: M, values: HashMap<String, Values>) -> M {
    struct Replace {
        path: Vec<String>,
        values: HashMap<String, Values>,
    }
    impl ModuleMapper<Flex> for Replace {
        fn enter_module(&mut self, name: &str, _: &str) {
            self.path.push(name.to_string());
        }
        fn exit_module(&mut self, _: &str, _: &str) {
            self.path.pop();
        }
        fn map_float<const D: usize>(
            &mut self,
            param: Param<Tensor<Flex, D>>,
        ) -> Param<Tensor<Flex, D>> {
            match self.values.remove(&self.path.join(".")) {
                Some((dims, v)) => param.map(|t| {
                    assert_eq!(t.dims()[..], dims[..], "a parameter of the same shape");
                    Tensor::from_data(TensorData::new(v, dims), &FlexDevice)
                }),
                None => param,
            }
        }
    }
    let mut m = Replace {
        path: Vec::new(),
        values,
    };
    let module = module.map(&mut m);
    assert!(
        m.values.is_empty(),
        "not parameters of the model: {:?}",
        m.values.keys()
    );
    module
}
