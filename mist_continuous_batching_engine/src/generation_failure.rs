use mist_speculative_verification::speculative_verification_error::SpeculativeVerificationError;
use mist_token_sampler::finite_logits_error::FiniteLogitsError;

#[derive(Debug)]
pub enum GenerationFailure<TTokenConstraintError> {
    Sampling(FiniteLogitsError),
    SpeculativeVerification(SpeculativeVerificationError),
    TokenConstraint(TTokenConstraintError),
}
