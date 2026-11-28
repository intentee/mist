use mist_dtype::dtype::Dtype;

use crate::qwen3_5_layer_stack::Qwen3_5LayerStack;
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
    LanguageModelOfConditionalGeneration,
    TextModel,
}

impl Qwen3_5CheckpointLayout {
    #[must_use]
    pub const fn language_model_prefix(&self) -> &'static str {
        match self {
            Self::ConditionalGeneration { .. }
            | Self::ConditionalGenerationWithoutMultiTokenPrediction { .. }
            | Self::LanguageModelOfConditionalGeneration => "model.language_model.",
            Self::TextModel => "",
        }
    }

    #[must_use]
    pub fn layer_module_name(
        &self,
        stack: Qwen3_5LayerStack,
        layer_index: usize,
        module_path_in_layer: &str,
    ) -> String {
        let stack_prefix = match stack {
            Qwen3_5LayerStack::LanguageModel => self.language_model_prefix(),
            Qwen3_5LayerStack::MultiTokenPrediction => "mtp.",
        };

        format!("{stack_prefix}layers.{layer_index}.{module_path_in_layer}")
    }
}
