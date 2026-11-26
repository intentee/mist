use mist_dtype::dtype::Dtype;

use crate::qwen3_5_multi_token_prediction::Qwen3_5MultiTokenPrediction;
use crate::qwen3_5_vision_encoder::Qwen3_5VisionEncoder;

#[derive(Clone, Copy, Debug)]
pub enum Qwen3_5CheckpointLayout {
    ConditionalGeneration {
        vision_encoder: Qwen3_5VisionEncoder,
        multi_token_prediction: Qwen3_5MultiTokenPrediction,
        ignored_tensor_dtype: &'static dyn Dtype,
    },
    ConditionalGenerationWithoutMultiTokenPrediction {
        vision_encoder: Qwen3_5VisionEncoder,
        ignored_tensor_dtype: &'static dyn Dtype,
    },
    TextModel,
}

impl Qwen3_5CheckpointLayout {
    #[must_use]
    pub const fn language_model_prefix(&self) -> &'static str {
        match self {
            Self::ConditionalGeneration { .. }
            | Self::ConditionalGenerationWithoutMultiTokenPrediction { .. } => {
                "model.language_model."
            }
            Self::TextModel => "",
        }
    }
}
