use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::sync::Arc;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_backend::sequence_readout::SequenceReadout;
use mist_token_sampler::token_sampler::TokenSampler;

use crate::generation_id::GenerationId;
use crate::log_probability_request::LogProbabilityRequest;
use crate::output_constraint::OutputConstraint;

pub struct PreemptedGeneration<TTokenConstraint> {
    pub generation_id: GenerationId,
    pub known_token_ids: Vec<u32>,
    pub prompt_token_count: usize,
    pub max_generated_token_count: NonZeroUsize,
    pub stop_token_ids: BTreeSet<u32>,
    pub disallowed_token_ids: Arc<BTreeSet<u32>>,
    pub single_use_token_ids: BTreeSet<u32>,
    pub sampler: Box<dyn TokenSampler + Send>,
    pub output_constraint: OutputConstraint<TTokenConstraint>,
    pub log_probability_request: LogProbabilityRequest,
    pub vocabulary_token_ids: Arc<AllowedTokenIdSet>,
    pub reported_grammar_capture_count: usize,
    pub sampling_readout: SequenceReadout,
}
