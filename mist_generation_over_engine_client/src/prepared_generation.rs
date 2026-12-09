use mist_continuous_batching_engine::generation_request::GenerationRequest;

use crate::output_validation::OutputValidation;

pub struct PreparedGeneration<TTokenConstraint> {
    pub generation_request: GenerationRequest<TTokenConstraint>,
    pub output_validation: OutputValidation,
}
