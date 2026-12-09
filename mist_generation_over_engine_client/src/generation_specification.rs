use std::collections::BTreeSet;
use std::num::NonZeroUsize;

use mist_continuous_batching_engine::log_probability_request::LogProbabilityRequest;

use crate::output_format::OutputFormat;
use crate::token_sampling::TokenSampling;

#[derive(Clone, Debug, PartialEq)]
pub struct GenerationSpecification {
    pub prompt_token_ids: Vec<u32>,
    pub max_generated_token_count: NonZeroUsize,
    pub stop_token_ids: BTreeSet<u32>,
    pub token_sampling: TokenSampling,
    pub output_format: OutputFormat,
    pub log_probability_request: LogProbabilityRequest,
}
