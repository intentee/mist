use mist_token_sampler::finite_logits::FiniteLogits;

pub enum ModelLogits {
    HighestVocabularyLogit(FiniteLogits),
    FullLogitRow(FiniteLogits),
}

impl ModelLogits {
    pub const fn logits(&self) -> &FiniteLogits {
        match self {
            Self::HighestVocabularyLogit(logits) | Self::FullLogitRow(logits) => logits,
        }
    }
}
