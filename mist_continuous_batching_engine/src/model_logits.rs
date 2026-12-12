use mist_token_sampler::finite_logits::FiniteLogits;

pub enum ModelLogits {
    HighestVocabularyLogit(FiniteLogits),
    FullLogitRow(FiniteLogits),
    SampledToken(FiniteLogits),
}
