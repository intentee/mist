use mist_token_sampler::finite_logits::FiniteLogits;

pub enum ModelLogits {
    RestrictedToVocabulary(FiniteLogits),
    Unrestricted(FiniteLogits),
}

impl ModelLogits {
    pub const fn logits(&self) -> &FiniteLogits {
        match self {
            Self::RestrictedToVocabulary(logits) | Self::Unrestricted(logits) => logits,
        }
    }
}
