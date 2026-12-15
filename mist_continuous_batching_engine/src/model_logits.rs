use mist_token_sampler::finite_logits::FiniteLogits;
use mist_token_sampler::token_logit::TokenLogit;

pub enum ModelLogits {
    HighestVocabularyLogit(FiniteLogits),
    FullLogitRow(FiniteLogits),
    SampledToken(FiniteLogits),
    SelectedTokens {
        best: TokenLogit,
        logits: Vec<TokenLogit>,
    },
}
