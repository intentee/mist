#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen3_5MultiTokenPredictionTensor {
    Fc,
    Norm,
    PreFcNormEmbedding,
    PreFcNormHidden,
}

impl Qwen3_5MultiTokenPredictionTensor {
    #[must_use]
    pub const fn checkpoint_suffix(self) -> &'static str {
        match self {
            Self::Fc => "fc.weight",
            Self::Norm => "norm.weight",
            Self::PreFcNormEmbedding => "pre_fc_norm_embedding.weight",
            Self::PreFcNormHidden => "pre_fc_norm_hidden.weight",
        }
    }
}
