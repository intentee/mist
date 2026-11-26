use crate::qwen3_layer_tensor::Qwen3LayerTensor;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen3TensorName {
    EmbedTokens,
    Norm,
    Layer {
        layer_index: usize,
        tensor: Qwen3LayerTensor,
    },
}

impl Qwen3TensorName {
    #[must_use]
    pub fn checkpoint_name(self) -> String {
        match self {
            Self::EmbedTokens => "embed_tokens.weight".to_owned(),
            Self::Norm => "norm.weight".to_owned(),
            Self::Layer {
                layer_index,
                tensor,
            } => format!("layers.{layer_index}.{}", tensor.checkpoint_suffix()),
        }
    }
}
