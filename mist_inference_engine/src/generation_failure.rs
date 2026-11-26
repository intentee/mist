use mist_token_sampler::finite_logits_error::FiniteLogitsError;

#[derive(Debug)]
pub enum GenerationFailure<TTokenConstraintError> {
    Sampling(FiniteLogitsError),
    TokenConstraint(TTokenConstraintError),
}
