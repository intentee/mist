use mist_dense_float_dtype::dense_float_dtype::DenseFloatDtype;
use mist_dtype::dtype::Dtype;

use crate::qwen3_layer_tensor::Qwen3LayerTensor;

#[derive(Clone, Copy, Debug)]
pub struct Qwen3CheckpointWeightDtypes {
    pub embedding: DenseFloatDtype,
    pub projections: &'static dyn Dtype,
    pub norms: &'static dyn Dtype,
}

impl Qwen3CheckpointWeightDtypes {
    #[must_use]
    pub const fn layer_tensor_dtype(&self, tensor: Qwen3LayerTensor) -> &'static dyn Dtype {
        match tensor {
            Qwen3LayerTensor::InputLayernorm
            | Qwen3LayerTensor::PostAttentionLayernorm
            | Qwen3LayerTensor::SelfAttnQNorm
            | Qwen3LayerTensor::SelfAttnKNorm => self.norms,
            Qwen3LayerTensor::MlpGateProj
            | Qwen3LayerTensor::MlpUpProj
            | Qwen3LayerTensor::MlpDownProj
            | Qwen3LayerTensor::SelfAttnQProj
            | Qwen3LayerTensor::SelfAttnKProj
            | Qwen3LayerTensor::SelfAttnVProj
            | Qwen3LayerTensor::SelfAttnOProj => self.projections,
        }
    }
}
