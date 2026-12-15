use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::sync::Arc;

use serde::Deserialize;

use mist_generation_over_engine_client::generation_specification::GenerationSpecification;

use crate::native_log_probabilities::NativeLogProbabilities;
use crate::native_output_constraint::NativeOutputConstraint;
use crate::native_sampling::NativeSampling;

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct NativeGenerationRequest {
    pub prompt_token_ids: Vec<u32>,
    pub max_generated_token_count: NonZeroUsize,
    pub stop_token_ids: BTreeSet<u32>,
    pub sampling: NativeSampling,
    pub output_constraint: NativeOutputConstraint,
    pub log_probabilities: NativeLogProbabilities,
}

impl From<NativeGenerationRequest> for GenerationSpecification {
    fn from(
        NativeGenerationRequest {
            prompt_token_ids,
            max_generated_token_count,
            stop_token_ids,
            sampling,
            output_constraint,
            log_probabilities,
        }: NativeGenerationRequest,
    ) -> Self {
        Self {
            prompt_token_ids,
            max_generated_token_count,
            stop_token_ids,
            disallowed_token_ids: Arc::default(),
            single_use_token_ids: BTreeSet::new(),
            token_sampling: sampling.into(),
            output_format: output_constraint.into(),
            log_probability_request: log_probabilities.into(),
            explicit_snapshot_prefix_token_counts: Vec::new(),
        }
    }
}
