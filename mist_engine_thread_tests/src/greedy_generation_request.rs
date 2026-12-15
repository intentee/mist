use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::sync::Arc;

use mist_continuous_batching_engine::generation_request::GenerationRequest;
use mist_continuous_batching_engine::log_probability_request::LogProbabilityRequest;
use mist_continuous_batching_engine::output_constraint::OutputConstraint;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
use mist_token_sampler_greedy::greedy_sampler::GreedySampler;

#[must_use]
pub fn greedy_generation_request(
    prompt_token_ids: Vec<u32>,
    max_generated_token_count: NonZeroUsize,
) -> GenerationRequest<LlguidanceTokenConstraint> {
    GenerationRequest {
        prompt_token_ids,
        max_generated_token_count,
        stop_token_ids: BTreeSet::new(),
        disallowed_token_ids: Arc::default(),
        single_use_token_ids: BTreeSet::new(),
        sampler: Box::new(GreedySampler),
        output_constraint: OutputConstraint::Unconstrained,
        log_probability_request: LogProbabilityRequest::Omitted,
        explicit_snapshot_prefix_token_counts: Vec::new(),
    }
}
