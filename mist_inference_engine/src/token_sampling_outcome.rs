use crate::generation_failure::GenerationFailure;
use crate::token_generation::TokenGeneration;

pub enum TokenSamplingOutcome<TTokenConstraintError> {
    Sampled { token_generation: TokenGeneration },
    Failed(GenerationFailure<TTokenConstraintError>),
}
