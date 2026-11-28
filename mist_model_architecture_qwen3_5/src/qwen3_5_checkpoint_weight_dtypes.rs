use mist_dense_float_dtype::dense_float_dtype::DenseFloatDtype;
use mist_dtype::dtype::Dtype;

use crate::qwen3_5_layer_tensor::Qwen3_5LayerTensor;
use crate::qwen3_5_projection_formats::Qwen3_5ProjectionFormats;

#[derive(Clone, Copy, Debug)]
pub struct Qwen3_5CheckpointWeightDtypes {
    pub embedding: DenseFloatDtype,
    pub projections: &'static dyn Dtype,
    pub projection_formats: Qwen3_5ProjectionFormats,
    pub norms: &'static dyn Dtype,
    pub convolution: &'static dyn Dtype,
    pub linear_attention_a_log: &'static dyn Dtype,
    pub linear_attention_dt_bias: &'static dyn Dtype,
    pub linear_attention_gated_norm: &'static dyn Dtype,
}

impl Qwen3_5CheckpointWeightDtypes {
    #[must_use]
    pub const fn layer_tensor_dtype(&self, tensor: Qwen3_5LayerTensor) -> &'static dyn Dtype {
        match tensor {
            Qwen3_5LayerTensor::InputLayernorm
            | Qwen3_5LayerTensor::PostAttentionLayernorm
            | Qwen3_5LayerTensor::SelfAttnQNorm
            | Qwen3_5LayerTensor::SelfAttnKNorm => self.norms,
            Qwen3_5LayerTensor::MlpGateProj
            | Qwen3_5LayerTensor::MlpUpProj
            | Qwen3_5LayerTensor::MlpDownProj
            | Qwen3_5LayerTensor::SelfAttnQProj
            | Qwen3_5LayerTensor::SelfAttnKProj
            | Qwen3_5LayerTensor::SelfAttnVProj
            | Qwen3_5LayerTensor::SelfAttnOProj
            | Qwen3_5LayerTensor::LinearAttnInProjQkv
            | Qwen3_5LayerTensor::LinearAttnInProjZ
            | Qwen3_5LayerTensor::LinearAttnInProjB
            | Qwen3_5LayerTensor::LinearAttnInProjA
            | Qwen3_5LayerTensor::LinearAttnOutProj => self.projections,
            Qwen3_5LayerTensor::LinearAttnConv1d => self.convolution,
            Qwen3_5LayerTensor::LinearAttnDtBias => self.linear_attention_dt_bias,
            Qwen3_5LayerTensor::LinearAttnALog => self.linear_attention_a_log,
            Qwen3_5LayerTensor::LinearAttnNorm => self.linear_attention_gated_norm,
        }
    }
}
