use crate::qwen3_5_layer_tensor::Qwen3_5LayerTensor;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen3_5LayerParameter {
    InputLayernorm,
    PostAttentionLayernorm,
    SelfAttnQNorm,
    SelfAttnKNorm,
    LinearAttnConv1d,
    LinearAttnDtBias,
    LinearAttnALog,
    LinearAttnNorm,
}

impl Qwen3_5LayerParameter {
    #[must_use]
    pub const fn tensor(self) -> Qwen3_5LayerTensor {
        match self {
            Self::InputLayernorm => Qwen3_5LayerTensor::InputLayernorm,
            Self::PostAttentionLayernorm => Qwen3_5LayerTensor::PostAttentionLayernorm,
            Self::SelfAttnQNorm => Qwen3_5LayerTensor::SelfAttnQNorm,
            Self::SelfAttnKNorm => Qwen3_5LayerTensor::SelfAttnKNorm,
            Self::LinearAttnConv1d => Qwen3_5LayerTensor::LinearAttnConv1d,
            Self::LinearAttnDtBias => Qwen3_5LayerTensor::LinearAttnDtBias,
            Self::LinearAttnALog => Qwen3_5LayerTensor::LinearAttnALog,
            Self::LinearAttnNorm => Qwen3_5LayerTensor::LinearAttnNorm,
        }
    }
}
