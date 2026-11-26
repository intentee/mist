use crate::generated_token::GeneratedToken;
use crate::generation_failure::GenerationFailure;

pub enum TokenSamplingOutcome<TTokenConstraintError> {
    Sampled { generated_token: GeneratedToken },
    Failed(GenerationFailure<TTokenConstraintError>),
}
