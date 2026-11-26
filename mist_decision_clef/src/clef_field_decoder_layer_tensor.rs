use crate::clef_affine_parameter::ClefAffineParameter;
use crate::clef_attention_parameter::ClefAttentionParameter;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ClefFieldDecoderLayerTensor {
    SelfAttention(ClefAttentionParameter),
    CrossAttention(ClefAttentionParameter),
    FeedforwardInput(ClefAffineParameter),
    FeedforwardOutput(ClefAffineParameter),
    SelfAttentionNorm(ClefAffineParameter),
    CrossAttentionNorm(ClefAffineParameter),
    FeedforwardNorm(ClefAffineParameter),
}

impl ClefFieldDecoderLayerTensor {
    #[must_use]
    pub fn checkpoint_suffix(self) -> String {
        match self {
            Self::SelfAttention(parameter) => {
                format!("self_attn.{}", parameter.checkpoint_suffix())
            }
            Self::CrossAttention(parameter) => {
                format!("multihead_attn.{}", parameter.checkpoint_suffix())
            }
            Self::FeedforwardInput(parameter) => {
                format!("linear1.{}", parameter.checkpoint_suffix())
            }
            Self::FeedforwardOutput(parameter) => {
                format!("linear2.{}", parameter.checkpoint_suffix())
            }
            Self::SelfAttentionNorm(parameter) => {
                format!("norm1.{}", parameter.checkpoint_suffix())
            }
            Self::CrossAttentionNorm(parameter) => {
                format!("norm2.{}", parameter.checkpoint_suffix())
            }
            Self::FeedforwardNorm(parameter) => format!("norm3.{}", parameter.checkpoint_suffix()),
        }
    }
}
