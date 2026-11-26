use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::num::TryFromIntError;
use std::sync::Arc;

use mist_backend::sequence_readout::SequenceReadout;
use mist_backend::sequence_readout_vectors::SequenceReadoutVectors;
use mist_kv_memory::kv_memory::KvMemory;
use mist_kv_memory::sequence_memory::SequenceMemory;
use mist_step_scheduler::sequence_token_counts::SequenceTokenCounts;
use mist_token_constraint::allowed_token_id_set::AllowedTokenIdSet;
use mist_token_constraint::token_constraint::TokenConstraint;
use mist_token_sampler::finite_logits::FiniteLogits;
use mist_token_sampler::logits_with_log_normalizer::LogitsWithLogNormalizer;
use mist_token_sampler::token_logit::TokenLogit;
use mist_token_sampler::token_sampler::TokenSampler;

use crate::engine_event::EngineEvent;
use crate::finish_reason::FinishReason;
use crate::generated_token::GeneratedToken;
use crate::generated_token_log_probabilities::GeneratedTokenLogProbabilities;
use crate::generation_failure::GenerationFailure;
use crate::generation_id::GenerationId;
use crate::generation_outcome::GenerationOutcome;
use crate::generation_request::GenerationRequest;
use crate::log_probability_request::LogProbabilityRequest;
use crate::output_constraint::OutputConstraint;
use crate::resident_sequence::ResidentSequence;
use crate::resident_sequence_step::ResidentSequenceStep;
use crate::sequence_advance::SequenceAdvance;
use crate::sequence_step_commit::SequenceStepCommit;
use crate::sequence_step_plan::SequenceStepPlan;
use crate::token_generation::TokenGeneration;
use crate::token_sampling_outcome::TokenSamplingOutcome;

pub struct AdmittedGeneration<TTokenConstraint> {
    pub generation_id: GenerationId,
    resident_sequence: ResidentSequence,
    known_token_ids: Vec<u32>,
    prompt_token_count: usize,
    max_generated_token_count: NonZeroUsize,
    stop_token_ids: BTreeSet<u32>,
    sampler: Box<dyn TokenSampler + Send>,
    output_constraint: OutputConstraint<TTokenConstraint>,
    log_probability_request: LogProbabilityRequest,
    vocabulary_token_ids: Arc<AllowedTokenIdSet>,
    reported_grammar_capture_count: usize,
}

impl<TTokenConstraint: TokenConstraint> AdmittedGeneration<TTokenConstraint> {
    pub fn new(
        generation_id: GenerationId,
        GenerationRequest {
            prompt_token_ids,
            max_generated_token_count,
            stop_token_ids,
            sampler,
            output_constraint,
            log_probability_request,
        }: GenerationRequest<TTokenConstraint>,
        sequence_memory: SequenceMemory,
        vocabulary_token_ids: Arc<AllowedTokenIdSet>,
    ) -> Self {
        Self {
            generation_id,
            resident_sequence: ResidentSequence::new(sequence_memory),
            prompt_token_count: prompt_token_ids.len(),
            known_token_ids: prompt_token_ids,
            max_generated_token_count,
            stop_token_ids,
            sampler,
            output_constraint,
            log_probability_request,
            vocabulary_token_ids,
            reported_grammar_capture_count: 0,
        }
    }

    pub fn advance(
        mut self,
        SequenceStepCommit {
            next_cached_token_count,
            next_token_position,
            planned_state_snapshots,
        }: SequenceStepCommit,
        SequenceReadoutVectors { vectors }: SequenceReadoutVectors,
        kv_memory: &mut KvMemory,
        tokens_per_kv_page: NonZeroUsize,
        events: &mut Vec<EngineEvent<TTokenConstraint::Error>>,
    ) -> SequenceAdvance<Self> {
        let generation_id = self.generation_id;

        self.resident_sequence.advance(
            next_cached_token_count,
            &self.known_token_ids,
            self.known_token_ids.len(),
            planned_state_snapshots,
            kv_memory,
            tokens_per_kv_page,
        );

        let Some(row) = vectors.into_iter().last() else {
            return SequenceAdvance::Continuing(self);
        };

        match self.sample_token_id(row, next_token_position) {
            TokenSamplingOutcome::Failed(failure) => {
                events.push(EngineEvent::Ended {
                    generation_id,
                    outcome: GenerationOutcome::Failed { failure },
                });

                SequenceAdvance::Ended(self.resident_sequence.end())
            }
            TokenSamplingOutcome::Sampled { token_generation } => {
                self.known_token_ids
                    .push(token_generation.generated_token().token_id);

                if let TokenGeneration::Output {
                    completed_grammar_captures,
                    ..
                } = &token_generation
                {
                    self.reported_grammar_capture_count = self
                        .reported_grammar_capture_count
                        .saturating_add(completed_grammar_captures.len());
                }

                let finish_reason = self.finish_reason(&token_generation);

                events.push(EngineEvent::TokenGenerated {
                    generation_id,
                    token_generation,
                });

                match finish_reason {
                    Some(finish_reason) => {
                        events.push(EngineEvent::Ended {
                            generation_id,
                            outcome: GenerationOutcome::Finished { finish_reason },
                        });

                        SequenceAdvance::Ended(self.resident_sequence.end())
                    }
                    None => SequenceAdvance::Continuing(self),
                }
            }
        }
    }

    pub fn plan_step(
        &self,
        token_count: usize,
        state_snapshot_interval_tokens: NonZeroUsize,
        kv_memory: &mut KvMemory,
    ) -> Result<SequenceStepPlan, TryFromIntError> {
        self.resident_sequence.plan_step(
            &self.known_token_ids,
            ResidentSequenceStep {
                token_count,
                cacheable_token_count: self.known_token_ids.len(),
                readout: if self
                    .resident_sequence
                    .cached_token_count()
                    .saturating_add(token_count)
                    == self.known_token_ids.len()
                {
                    SequenceReadout::LastNewTokenLogits
                } else {
                    SequenceReadout::Nothing
                },
                fork_snapshot_saves: Vec::new(),
            },
            state_snapshot_interval_tokens,
            kv_memory,
        )
    }

    pub const fn token_counts(&self) -> SequenceTokenCounts {
        SequenceTokenCounts {
            prompt: self.prompt_token_count,
            known: self.known_token_ids.len(),
            cached: self.resident_sequence.cached_token_count(),
        }
    }

    fn finish_reason(&self, token_generation: &TokenGeneration) -> Option<FinishReason> {
        match token_generation {
            TokenGeneration::Stop { .. } => Some(FinishReason::StopTokenGenerated),
            TokenGeneration::Output { .. } => (self.generated_token_count()
                >= self.max_generated_token_count.get())
            .then_some(FinishReason::MaxGeneratedTokenCountReached),
        }
    }

    const fn generated_token_count(&self) -> usize {
        self.known_token_ids
            .len()
            .saturating_sub(self.prompt_token_count)
    }

    fn log_probabilities_of(
        &self,
        model_logits: &FiniteLogits,
        sampled_token_logit: TokenLogit,
    ) -> GeneratedTokenLogProbabilities {
        match self.log_probability_request {
            LogProbabilityRequest::Omitted => GeneratedTokenLogProbabilities::Omitted,
            LogProbabilityRequest::Included { top_count } => {
                let logits_with_log_normalizer = LogitsWithLogNormalizer::new(model_logits);

                GeneratedTokenLogProbabilities::Included {
                    sampled: logits_with_log_normalizer.log_probability(sampled_token_logit),
                    top: logits_with_log_normalizer.top_log_probabilities(top_count),
                }
            }
        }
    }

    fn sample_token_id(
        &mut self,
        row: Vec<f64>,
        sampled_token_position: u32,
    ) -> TokenSamplingOutcome<TTokenConstraint::Error> {
        let vocabulary_token_ids = Arc::clone(&self.vocabulary_token_ids);

        FiniteLogits::new(row)
            .map_err(GenerationFailure::Sampling)
            .and_then(|model_logits| {
                model_logits
                    .retaining(|token_id| vocabulary_token_ids.contains(token_id))
                    .map_err(GenerationFailure::Sampling)
                    .and_then(|vocabulary_logits| match &mut self.output_constraint {
                        OutputConstraint::Unconstrained => Ok(vocabulary_logits),
                        OutputConstraint::Constrained { token_constraint } => token_constraint
                            .compute_allowed_token_ids()
                            .map_err(GenerationFailure::TokenConstraint)
                            .and_then(|allowed_token_ids| {
                                vocabulary_logits
                                    .retaining(|token_id| allowed_token_ids.contains(token_id))
                                    .map_err(GenerationFailure::Sampling)
                            }),
                    })
                    .map(|sampling_logits| {
                        let sampled_token_logit = self
                            .sampler
                            .sample(&sampling_logits, sampled_token_position);

                        GeneratedToken {
                            token_id: sampled_token_logit.token_id,
                            log_probabilities: self
                                .log_probabilities_of(&model_logits, sampled_token_logit),
                        }
                    })
            })
            .and_then(|generated_token| {
                if self.stop_token_ids.contains(&generated_token.token_id) {
                    return Ok(TokenGeneration::Stop { generated_token });
                }

                match &mut self.output_constraint {
                    OutputConstraint::Constrained { token_constraint } => token_constraint
                        .consume_token_id(generated_token.token_id)
                        .map(|()| TokenGeneration::Output {
                            generated_token,
                            completed_grammar_captures: token_constraint
                                .captures_after(self.reported_grammar_capture_count),
                        })
                        .map_err(GenerationFailure::TokenConstraint),
                    OutputConstraint::Unconstrained => Ok(TokenGeneration::Output {
                        generated_token,
                        completed_grammar_captures: Vec::new(),
                    }),
                }
            })
            .map_or_else(TokenSamplingOutcome::Failed, |token_generation| {
                TokenSamplingOutcome::Sampled { token_generation }
            })
    }
}
