use crate::clef_affine_parameter::ClefAffineParameter;
use crate::clef_attention_parameter::ClefAttentionParameter;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ClefEvidenceRoutingLayerTensor {
    QueryNorm(ClefAffineParameter),
    MemoryNorm(ClefAffineParameter),
    Attention(ClefAttentionParameter),
    FeedforwardNorm(ClefAffineParameter),
    FeedforwardInput(ClefAffineParameter),
    FeedforwardOutput(ClefAffineParameter),
}

impl ClefEvidenceRoutingLayerTensor {
    #[must_use]
    pub fn checkpoint_suffix(self) -> String {
        match self {
            Self::QueryNorm(parameter) => format!("query_norm.{}", parameter.checkpoint_suffix()),
            Self::MemoryNorm(parameter) => format!("memory_norm.{}", parameter.checkpoint_suffix()),
            Self::Attention(parameter) => format!("attention.{}", parameter.checkpoint_suffix()),
            Self::FeedforwardNorm(parameter) => {
                format!("feedforward_norm.{}", parameter.checkpoint_suffix())
            }
            Self::FeedforwardInput(parameter) => {
                format!("feedforward.0.{}", parameter.checkpoint_suffix())
            }
            Self::FeedforwardOutput(parameter) => {
                format!("feedforward.3.{}", parameter.checkpoint_suffix())
            }
        }
    }
}
