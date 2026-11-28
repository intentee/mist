use mist_dense_float_dtype::dense_float_dtype::DenseFloatDtype;
use mist_dtype::dtype::Dtype;

use crate::qwen3_5_layer_parameter::Qwen3_5LayerParameter;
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
    pub const fn layer_parameter_dtype(
        &self,
        parameter: Qwen3_5LayerParameter,
    ) -> &'static dyn Dtype {
        match parameter {
            Qwen3_5LayerParameter::InputLayernorm
            | Qwen3_5LayerParameter::PostAttentionLayernorm
            | Qwen3_5LayerParameter::SelfAttnQNorm
            | Qwen3_5LayerParameter::SelfAttnKNorm => self.norms,
            Qwen3_5LayerParameter::LinearAttnConv1d => self.convolution,
            Qwen3_5LayerParameter::LinearAttnDtBias => self.linear_attention_dt_bias,
            Qwen3_5LayerParameter::LinearAttnALog => self.linear_attention_a_log,
            Qwen3_5LayerParameter::LinearAttnNorm => self.linear_attention_gated_norm,
        }
    }
}
