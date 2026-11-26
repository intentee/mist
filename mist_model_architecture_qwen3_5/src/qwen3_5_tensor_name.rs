use crate::qwen3_5_checkpoint_layout::Qwen3_5CheckpointLayout;
use crate::qwen3_5_layer_stack::Qwen3_5LayerStack;
use crate::qwen3_5_layer_tensor::Qwen3_5LayerTensor;
use crate::qwen3_5_multi_token_prediction_tensor::Qwen3_5MultiTokenPredictionTensor;
use crate::qwen3_5_vision_encoder_block_tensor::Qwen3_5VisionEncoderBlockTensor;
use crate::qwen3_5_vision_encoder_tensor::Qwen3_5VisionEncoderTensor;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen3_5TensorName {
    EmbedTokens,
    Norm,
    LmHead,
    Layer {
        stack: Qwen3_5LayerStack,
        layer_index: usize,
        tensor: Qwen3_5LayerTensor,
    },
    MultiTokenPrediction(Qwen3_5MultiTokenPredictionTensor),
    VisionEncoderBlock {
        block_index: usize,
        tensor: Qwen3_5VisionEncoderBlockTensor,
    },
    VisionEncoder(Qwen3_5VisionEncoderTensor),
}

impl Qwen3_5TensorName {
    #[must_use]
    pub fn checkpoint_name(self, checkpoint_layout: &Qwen3_5CheckpointLayout) -> String {
        let language_model = checkpoint_layout.language_model_prefix();

        match self {
            Self::EmbedTokens => format!("{language_model}embed_tokens.weight"),
            Self::Norm => format!("{language_model}norm.weight"),
            Self::LmHead => "lm_head.weight".to_owned(),
            Self::Layer {
                stack,
                layer_index,
                tensor,
            } => {
                let stack_prefix = match stack {
                    Qwen3_5LayerStack::LanguageModel => language_model,
                    Qwen3_5LayerStack::MultiTokenPrediction => "mtp.",
                };

                format!(
                    "{stack_prefix}layers.{layer_index}.{}.{}",
                    tensor.module_path_in_layer(),
                    tensor.parameter_name()
                )
            }
            Self::MultiTokenPrediction(tensor) => format!("mtp.{}", tensor.checkpoint_suffix()),
            Self::VisionEncoderBlock {
                block_index,
                tensor,
            } => format!(
                "model.visual.blocks.{block_index}.{}",
                tensor.checkpoint_suffix()
            ),
            Self::VisionEncoder(tensor) => {
                format!("model.visual.{}", tensor.checkpoint_suffix())
            }
        }
    }
}
