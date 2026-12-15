use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::sync::Arc;

use mist_token_sampler::token_sampler::TokenSampler;

use crate::log_probability_request::LogProbabilityRequest;
use crate::output_constraint::OutputConstraint;

pub struct GenerationRequest<TTokenConstraint> {
    pub prompt_token_ids: Vec<u32>,
    pub max_generated_token_count: NonZeroUsize,
    pub stop_token_ids: BTreeSet<u32>,
    pub disallowed_token_ids: Arc<BTreeSet<u32>>,
    pub single_use_token_ids: BTreeSet<u32>,
    pub sampler: Box<dyn TokenSampler + Send>,
    pub output_constraint: OutputConstraint<TTokenConstraint>,
    pub log_probability_request: LogProbabilityRequest,
    pub explicit_snapshot_prefix_token_counts: Vec<usize>,
}
