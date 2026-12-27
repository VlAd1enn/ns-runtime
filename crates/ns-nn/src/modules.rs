//! Reusable neural network building blocks (`ns-nn::modules`):
//! [`Module`], [`ModuleT`], [`Linear`], [`Embedding`], [`Dropout`], [`LayerNorm`], [`RmsNorm`],
//! [`Activation`], [`Sequential`], and [`ModuleList`].

use std::collections::BTreeMap;
use std::sync::Mutex;

use ns_autograd::{AutogradError, GradTensor, Graph, Parameter, ParameterStore};

use crate::init::{InitScheme, Rng, initialize_weights};

/// Serializable named tensor dictionary (`name -> (shape, data)`).
pub type StateDict = BTreeMap<String, (Vec<usize>, Vec<f32>)>;

/// Core trait implemented by all trainable neural network modules.
pub trait Module: std::fmt::Debug {
    /// Returns all named parameters owned by this module (preserving deterministic order).
    fn named_parameters(&self) -> Vec<(String, Parameter)>;

    /// Returns all parameters as a flat list.
    fn parameters(&self) -> Vec<Parameter> {
        self.named_parameters()
            .into_iter()
            .map(|(_, p)| p)
            .collect()
    }

    /// Builds a deduplicated [`ParameterStore`] (safely handling tied weights).
    fn param_store(&self) -> ParameterStore {
        let mut store = ParameterStore::new();
        for p in self.parameters() {
            store.register(p);
        }
        store
    }

    /// Switches between training (`true`) and evaluation (`false`) mode.
    fn set_training(&mut self, training: bool);

    /// Returns whether this module is currently in training mode.
    fn is_training(&self) -> bool;

    /// Convenience alias for `set_training(true)`.
    fn train(&mut self) {
        self.set_training(true);
    }

    /// Convenience alias for `set_training(false)`.
    fn eval(&mut self) {
        self.set_training(false);
    }

    /// Snapshots all named parameters into a [`StateDict`].
    fn state_dict(&self) -> StateDict {
        let mut map = BTreeMap::new();
        for (name, p) in self.named_parameters() {
            map.insert(name, (p.shape(), p.data_vec()));
        }
        map
    }

    /// Loads matching named parameters from a [`StateDict`], validating shapes.
    fn load_state_dict(&self, state: &StateDict) -> Result<(), AutogradError> {
        for (name, p) in self.named_parameters() {
            let Some((shape, data)) = state.get(&name) else {
                return Err(AutogradError::InvalidArgument(format!(
                    "state_dict missing required parameter '{name}'"
                )));
            };
            if *shape != p.shape() {
                return Err(AutogradError::ShapeMismatch(format!(
                    "parameter '{name}' shape mismatch: expected {:?}, got {shape:?}",
                    p.shape()
                )));
            }
            p.set_data(data.clone())?;
        }
        Ok(())
    }
}

/// Typed forward-pass trait (`Tensor -> Tensor`) for composable modules inside [`Sequential`].
pub trait ModuleT: Module {
    fn forward(&self, x: &GradTensor) -> Result<GradTensor, AutogradError>;
}

/// Fully-connected linear projection `y = x @ weight^T + bias`.
#[derive(Debug, Clone)]
pub struct Linear {
    pub weight: Parameter,
    pub bias: Option<Parameter>,
    pub in_features: usize,
    pub out_features: usize,
    training: bool,
}

impl Linear {
    pub fn new(
        name_prefix: &str,
        in_features: usize,
        out_features: usize,
        use_bias: bool,
        init: InitScheme,
        rng: &mut Rng,
    ) -> Result<Self, AutogradError> {
        let w_data = initialize_weights(&[out_features, in_features], init, rng);
        let weight = Parameter::new(
            format!("{name_prefix}.weight"),
            vec![out_features, in_features],
            w_data,
        )?;
        let bias = if use_bias {
            Some(Parameter::new(
                format!("{name_prefix}.bias"),
                vec![out_features],
                vec![0.0f32; out_features],
            )?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            in_features,
            out_features,
            training: true,
        })
    }

    /// Creates a bias-free Linear layer sharing an existing [`Parameter`] (for weight tying!).
    #[must_use]
    pub fn from_shared_weight(weight: Parameter) -> Self {
        let shape = weight.shape();
        let out_features = shape[0];
        let in_features = shape[1];
        Self {
            weight,
            bias: None,
            in_features,
            out_features,
            training: true,
        }
    }

    pub fn forward(&self, x: &GradTensor) -> Result<GradTensor, AutogradError> {
        let g = x.graph();
        let tw = g.param(&self.weight);
        let tb = self.bias.as_ref().map(|b| g.param(b));
        x.linear(&tw, tb.as_ref())
    }
}

impl Module for Linear {
    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        let mut out = vec![(self.weight.name.clone(), self.weight.clone())];
        if let Some(ref b) = self.bias {
            out.push((b.name.clone(), b.clone()));
        }
        out
    }
    fn set_training(&mut self, training: bool) {
        self.training = training;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

impl ModuleT for Linear {
    fn forward(&self, x: &GradTensor) -> Result<GradTensor, AutogradError> {
        Linear::forward(self, x)
    }
}

/// Token Embedding lookup table `[vocab_size, d_model]`.
#[derive(Debug, Clone)]
pub struct Embedding {
    pub weight: Parameter,
    pub vocab_size: usize,
    pub d_model: usize,
    training: bool,
}

impl Embedding {
    pub fn new(
        name: &str,
        vocab_size: usize,
        d_model: usize,
        init: InitScheme,
        rng: &mut Rng,
    ) -> Result<Self, AutogradError> {
        let data = initialize_weights(&[vocab_size, d_model], init, rng);
        let weight = Parameter::new(name, vec![vocab_size, d_model], data)?;
        Ok(Self {
            weight,
            vocab_size,
            d_model,
            training: true,
        })
    }

    pub fn forward(
        &self,
        graph: &Graph,
        idx_shape: &[usize],
        indices: &[usize],
    ) -> Result<GradTensor, AutogradError> {
        let tw = graph.param(&self.weight);
        GradTensor::embedding(&tw, idx_shape, indices)
    }
}

impl Module for Embedding {
    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        vec![(self.weight.name.clone(), self.weight.clone())]
    }
    fn set_training(&mut self, training: bool) {
        self.training = training;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

/// Inverted Dropout layer (active in train mode, identity in eval mode).
#[derive(Debug)]
pub struct Dropout {
    pub p: f32,
    training: bool,
    rng: Mutex<Rng>,
}

impl Clone for Dropout {
    fn clone(&self) -> Self {
        let r = self.rng.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            p: self.p,
            training: self.training,
            rng: Mutex::new(r),
        }
    }
}

impl Dropout {
    #[must_use]
    pub fn new(p: f32, seed: u64) -> Self {
        Self {
            p: p.clamp(0.0, 1.0),
            training: true,
            rng: Mutex::new(Rng::seed_from_u64(seed)),
        }
    }

    pub fn forward(&self, x: &GradTensor) -> Result<GradTensor, AutogradError> {
        if !self.training || self.p <= 0.0 {
            return Ok(x.clone());
        }
        let mask = self
            .rng
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .dropout_mask(x.numel(), self.p);
        x.dropout_with_mask(self.p, mask)
    }
}

impl Module for Dropout {
    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        Vec::new()
    }
    fn set_training(&mut self, training: bool) {
        self.training = training;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

impl ModuleT for Dropout {
    fn forward(&self, x: &GradTensor) -> Result<GradTensor, AutogradError> {
        Dropout::forward(self, x)
    }
}

/// RMSNorm over the last dimension (`weight [d]`, `eps`).
#[derive(Debug, Clone)]
pub struct RmsNorm {
    pub weight: Parameter,
    pub eps: f32,
    training: bool,
}

impl RmsNorm {
    pub fn new(name: &str, d: usize, eps: f32) -> Result<Self, AutogradError> {
        let weight = Parameter::new(name, vec![d], vec![1.0f32; d])?;
        Ok(Self {
            weight,
            eps,
            training: true,
        })
    }

    pub fn forward(&self, x: &GradTensor) -> Result<GradTensor, AutogradError> {
        let tw = x.graph().param(&self.weight);
        x.rmsnorm(&tw, self.eps)
    }
}

impl Module for RmsNorm {
    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        vec![(self.weight.name.clone(), self.weight.clone())]
    }
    fn set_training(&mut self, training: bool) {
        self.training = training;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

impl ModuleT for RmsNorm {
    fn forward(&self, x: &GradTensor) -> Result<GradTensor, AutogradError> {
        RmsNorm::forward(self, x)
    }
}

/// LayerNorm over the last dimension (`weight [d]`, optional `bias [d]`, `eps`).
#[derive(Debug, Clone)]
pub struct LayerNorm {
    pub weight: Parameter,
    pub bias: Option<Parameter>,
    pub eps: f32,
    training: bool,
}

impl LayerNorm {
    pub fn new(
        name_prefix: &str,
        d: usize,
        eps: f32,
        use_bias: bool,
    ) -> Result<Self, AutogradError> {
        let weight = Parameter::new(format!("{name_prefix}.weight"), vec![d], vec![1.0f32; d])?;
        let bias = if use_bias {
            Some(Parameter::new(
                format!("{name_prefix}.bias"),
                vec![d],
                vec![0.0f32; d],
            )?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            eps,
            training: true,
        })
    }

    pub fn forward(&self, x: &GradTensor) -> Result<GradTensor, AutogradError> {
        let g = x.graph();
        let tw = g.param(&self.weight);
        let tb = self.bias.as_ref().map(|b| g.param(b));
        x.layernorm(&tw, tb.as_ref(), self.eps)
    }
}

impl Module for LayerNorm {
    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        let mut out = vec![(self.weight.name.clone(), self.weight.clone())];
        if let Some(ref b) = self.bias {
            out.push((b.name.clone(), b.clone()));
        }
        out
    }
    fn set_training(&mut self, training: bool) {
        self.training = training;
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

impl ModuleT for LayerNorm {
    fn forward(&self, x: &GradTensor) -> Result<GradTensor, AutogradError> {
        LayerNorm::forward(self, x)
    }
}

/// Elementwise activation module.
#[derive(Debug, Clone, Copy)]
pub enum Activation {
    Relu,
    Silu,
    Gelu,
}

impl Module for Activation {
    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        Vec::new()
    }
    fn set_training(&mut self, _training: bool) {}
    fn is_training(&self) -> bool {
        true
    }
}

impl ModuleT for Activation {
    fn forward(&self, x: &GradTensor) -> Result<GradTensor, AutogradError> {
        Ok(match self {
            Self::Relu => x.relu(),
            Self::Silu => x.silu(),
            Self::Gelu => x.gelu(),
        })
    }
}

/// Sequential container applying [`ModuleT`] layers in order.
#[derive(Debug, Default)]
pub struct Sequential {
    layers: Vec<Box<dyn ModuleT>>,
    training: bool,
}

impl Sequential {
    #[must_use]
    pub fn new() -> Self {
        Self {
            layers: Vec::new(),
            training: true,
        }
    }

    pub fn push<M: ModuleT + 'static>(&mut self, module: M) {
        self.layers.push(Box::new(module));
    }

    #[must_use]
    pub fn with<M: ModuleT + 'static>(mut self, module: M) -> Self {
        self.push(module);
        self
    }

    pub fn forward(&self, x: &GradTensor) -> Result<GradTensor, AutogradError> {
        let mut cur = x.clone();
        for layer in &self.layers {
            cur = layer.forward(&cur)?;
        }
        Ok(cur)
    }
}

impl Module for Sequential {
    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        let mut out = Vec::new();
        for l in &self.layers {
            out.extend(l.named_parameters());
        }
        out
    }
    fn set_training(&mut self, training: bool) {
        self.training = training;
        for l in &mut self.layers {
            l.set_training(training);
        }
    }
    fn is_training(&self) -> bool {
        self.training
    }
}

/// Homogeneous ordered list of trainable submodules.
#[derive(Debug, Clone)]
pub struct ModuleList<M: Module> {
    pub items: Vec<M>,
    training: bool,
}

impl<M: Module> ModuleList<M> {
    #[must_use]
    pub fn new(items: Vec<M>) -> Self {
        Self {
            items,
            training: true,
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

impl<M: Module> Module for ModuleList<M> {
    fn named_parameters(&self) -> Vec<(String, Parameter)> {
        let mut out = Vec::new();
        for item in &self.items {
            out.extend(item.named_parameters());
        }
        out
    }
    fn set_training(&mut self, training: bool) {
        self.training = training;
        for item in &mut self.items {
            item.set_training(training);
        }
    }
    fn is_training(&self) -> bool {
        self.training
    }
}
