use std::convert::Infallible;
use std::num::NonZeroU64;
use std::sync::Arc;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_backend::backend::Backend;
use mist_backend::backend_profile::BackendProfile;
use mist_backend::backend_step::BackendStep;
use mist_backend::backend_step_output::BackendStepOutput;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend::sequence_readout::SequenceReadout;
use mist_backend::sequence_readout_output::SequenceReadoutOutput;
use mist_serving_capacity_plan_tests::tiny_byte_level_backend_profile::tiny_byte_level_backend_profile;
use mist_token_sampler::highest_logit::HighestLogit;
use mist_token_sampler::sampled_token_logit::SampledTokenLogit;
use mist_token_sampler::token_logit::TokenLogit;

/// Fault-injecting backend that omits selected logits to verify `DecisionApi` contract errors.
#[derive(Debug)]
pub struct FaultySelectedLogitBackend {
    pub vocabulary_token_ids: Arc<AllowedTokenIdSet>,
}

impl Backend for FaultySelectedLogitBackend {
    type Error = Infallible;
    type PendingStep = BackendStepOutput;

    fn complete_step(
        &mut self,
        pending_step: Self::PendingStep,
    ) -> Result<BackendStepOutput, Self::Error> {
        Ok(pending_step)
    }

    fn embedding_row_count(&self) -> u32 {
        272
    }

    fn enqueue_step(
        &mut self,
        BackendStep { sequences }: &BackendStep,
    ) -> Result<Self::PendingStep, Self::Error> {
        Ok(BackendStepOutput {
            sequences: sequences
                .iter()
                .map(|ScheduledSequence { readout, .. }| match readout {
                    SequenceReadout::Nothing => SequenceReadoutOutput {
                        vectors: Vec::new(),
                        highest_vocabulary_logits: Vec::new(),
                        sampled_token_logits: Vec::new(),
                        selected_token_logit_rows: Vec::new(),
                    },
                    SequenceReadout::LastNewTokenSelectedLogits { .. }
                    | SequenceReadout::LastNewTokenHighestVocabularyLogit
                    | SequenceReadout::LastNewTokenFilteredArgmaxAndLogit { .. } => {
                        SequenceReadoutOutput {
                            vectors: Vec::new(),
                            highest_vocabulary_logits: vec![HighestLogit::Finite(TokenLogit {
                                token_id: 65,
                                logit: 1.0,
                            })],
                            sampled_token_logits: Vec::new(),
                            selected_token_logit_rows: Vec::new(),
                        }
                    }
                    SequenceReadout::LastNewTokenSampled { .. }
                    | SequenceReadout::EveryNewTokenSpeculativeVerify { .. } => {
                        SequenceReadoutOutput {
                            vectors: Vec::new(),
                            highest_vocabulary_logits: Vec::new(),
                            sampled_token_logits: vec![SampledTokenLogit::Sampled(TokenLogit {
                                token_id: 65,
                                logit: 1.0,
                            })],
                            selected_token_logit_rows: Vec::new(),
                        }
                    }
                    SequenceReadout::LastNewTokenLogits | SequenceReadout::EveryNewTokenLogits => {
                        SequenceReadoutOutput {
                            vectors: vec![vec![1.0; 272]],
                            highest_vocabulary_logits: Vec::new(),
                            sampled_token_logits: Vec::new(),
                            selected_token_logit_rows: Vec::new(),
                        }
                    }
                })
                .collect(),
        })
    }

    fn profile(&self) -> BackendProfile {
        let mut profile = tiny_byte_level_backend_profile();
        profile.max_kv_pages_per_sequence = 64;
        profile.step_token_budget = NonZeroU64::new(512).unwrap_or(NonZeroU64::MIN);
        profile
    }

    fn vocabulary_token_ids(&self) -> &Arc<AllowedTokenIdSet> {
        &self.vocabulary_token_ids
    }
}
