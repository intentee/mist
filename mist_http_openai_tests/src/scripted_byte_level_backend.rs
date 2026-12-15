use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::convert::Infallible;
use std::sync::Arc;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_backend::backend::Backend;
use mist_backend::backend_profile::BackendProfile;
use mist_backend::backend_step::BackendStep;
use mist_backend::backend_step_output::BackendStepOutput;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend::sequence_readout::SequenceReadout;
use mist_backend::sequence_readout_output::SequenceReadoutOutput;
use mist_backend::speculative_verify_row::SpeculativeVerifyRow;
use mist_serving_capacity_plan_tests::tiny_byte_level_backend_profile::tiny_byte_level_backend_profile;
use mist_token_sampler::highest_logit::HighestLogit;
use mist_token_sampler::sampled_token_logit::SampledTokenLogit;
use mist_token_sampler::token_logit::TokenLogit;

const EMBEDDING_ROW_COUNT: u32 = 272;
const END_OF_TURN_TOKEN_ID: u32 = 257;

#[derive(Debug)]
pub struct ScriptedByteLevelBackend {
    scripted_token_ids: Vec<u32>,
    vocabulary_token_ids: Arc<AllowedTokenIdSet>,
    next_output_index_by_slot: BTreeMap<u32, usize>,
}

impl ScriptedByteLevelBackend {
    #[must_use]
    pub const fn new(
        scripted_token_ids: Vec<u32>,
        vocabulary_token_ids: Arc<AllowedTokenIdSet>,
    ) -> Self {
        Self {
            scripted_token_ids,
            vocabulary_token_ids,
            next_output_index_by_slot: BTreeMap::new(),
        }
    }

    fn next_scripted_token_id(&mut self, sequence_slot: u32) -> u32 {
        let next_index = self
            .next_output_index_by_slot
            .entry(sequence_slot)
            .or_insert(0);
        let token_id = self
            .scripted_token_ids
            .get(*next_index)
            .copied()
            .unwrap_or(END_OF_TURN_TOKEN_ID);

        *next_index = next_index.saturating_add(1);
        token_id
    }

    fn run_scripted_sequence(
        &mut self,
        ScheduledSequence {
            sequence_slot,
            first_new_token_position,
            new_token_ids,
            readout,
            ..
        }: &ScheduledSequence,
    ) -> SequenceReadoutOutput {
        if *first_new_token_position == 0 {
            self.next_output_index_by_slot.insert(*sequence_slot, 0);
        }

        match readout {
            SequenceReadout::Nothing => SequenceReadoutOutput {
                vectors: Vec::new(),
                highest_vocabulary_logits: Vec::new(),
                sampled_token_logits: Vec::new(),
                selected_token_logit_rows: Vec::new(),
            },
            SequenceReadout::LastNewTokenFilteredArgmaxAndLogit {
                disallowed_token_ids,
            } => {
                let scripted_token_id = self.next_scripted_token_id(*sequence_slot);
                let token_id = if disallowed_token_ids.contains(&scripted_token_id) {
                    (0..EMBEDDING_ROW_COUNT)
                        .find(|candidate| {
                            self.vocabulary_token_ids.contains(*candidate)
                                && !disallowed_token_ids.contains(candidate)
                        })
                        .unwrap_or(END_OF_TURN_TOKEN_ID)
                } else {
                    scripted_token_id
                };
                SequenceReadoutOutput {
                    vectors: Vec::new(),
                    highest_vocabulary_logits: vec![HighestLogit::Finite(TokenLogit {
                        token_id,
                        logit: 10.0,
                    })],
                    sampled_token_logits: Vec::new(),
                    selected_token_logit_rows: Vec::new(),
                }
            }
            SequenceReadout::LastNewTokenHighestVocabularyLogit => {
                let token_id = self.next_scripted_token_id(*sequence_slot);
                SequenceReadoutOutput {
                    vectors: Vec::new(),
                    highest_vocabulary_logits: vec![HighestLogit::Finite(TokenLogit {
                        token_id,
                        logit: 10.0,
                    })],
                    sampled_token_logits: Vec::new(),
                    selected_token_logit_rows: Vec::new(),
                }
            }
            SequenceReadout::LastNewTokenSampled {
                allowed_token_mask,
                disallowed_token_ids,
                ..
            } => self.scripted_sampled_output(
                *sequence_slot,
                allowed_token_mask.as_deref(),
                disallowed_token_ids,
            ),
            SequenceReadout::EveryNewTokenSpeculativeVerify { rows } => {
                let sampled_token_logits = rows
                    .iter()
                    .flat_map(
                        |SpeculativeVerifyRow {
                             allowed_token_mask,
                             disallowed_token_ids,
                             ..
                         }| {
                            self.scripted_sampled_output(
                                *sequence_slot,
                                allowed_token_mask.as_deref(),
                                disallowed_token_ids,
                            )
                            .sampled_token_logits
                        },
                    )
                    .collect();
                SequenceReadoutOutput {
                    vectors: Vec::new(),
                    highest_vocabulary_logits: Vec::new(),
                    sampled_token_logits,
                    selected_token_logit_rows: Vec::new(),
                }
            }
            SequenceReadout::LastNewTokenSelectedLogits { token_ids } => {
                self.scripted_selected_logits(*sequence_slot, token_ids)
            }
            SequenceReadout::LastNewTokenLogits | SequenceReadout::EveryNewTokenLogits => {
                let vector_count = if matches!(readout, SequenceReadout::EveryNewTokenLogits) {
                    new_token_ids.len()
                } else {
                    1
                };
                self.scripted_logit_vectors(*sequence_slot, vector_count)
            }
        }
    }

    fn scripted_logit_vectors(
        &mut self,
        sequence_slot: u32,
        vector_count: usize,
    ) -> SequenceReadoutOutput {
        let vectors = (0..vector_count)
            .map(|_| {
                let token_id = self.next_scripted_token_id(sequence_slot);
                let mut logits = vec![0.0_f64; usize::try_from(EMBEDDING_ROW_COUNT).unwrap_or(0)];
                if let Some(target_logit) = usize::try_from(token_id)
                    .ok()
                    .and_then(|index| logits.get_mut(index))
                {
                    *target_logit = 10.0;
                }
                logits
            })
            .collect();
        SequenceReadoutOutput {
            vectors,
            highest_vocabulary_logits: Vec::new(),
            sampled_token_logits: Vec::new(),
            selected_token_logit_rows: Vec::new(),
        }
    }

    fn scripted_sampled_output(
        &mut self,
        sequence_slot: u32,
        allowed_token_mask: Option<&AllowedTokenIdSet>,
        disallowed_token_ids: &BTreeSet<u32>,
    ) -> SequenceReadoutOutput {
        let scripted_token_id = self.next_scripted_token_id(sequence_slot);
        let is_allowed = |candidate: u32| {
            self.vocabulary_token_ids.contains(candidate)
                && allowed_token_mask.is_none_or(|mask| mask.contains(candidate))
                && !disallowed_token_ids.contains(&candidate)
        };
        let sampled = if is_allowed(scripted_token_id) {
            SampledTokenLogit::Sampled(TokenLogit {
                token_id: scripted_token_id,
                logit: 10.0,
            })
        } else if let Some(fallback) =
            (0..EMBEDDING_ROW_COUNT).find(|&candidate| is_allowed(candidate))
        {
            SampledTokenLogit::Sampled(TokenLogit {
                token_id: fallback,
                logit: 10.0,
            })
        } else {
            SampledTokenLogit::NoAllowedTokenId
        };
        SequenceReadoutOutput {
            vectors: Vec::new(),
            highest_vocabulary_logits: Vec::new(),
            sampled_token_logits: vec![sampled],
            selected_token_logit_rows: Vec::new(),
        }
    }

    fn scripted_selected_logits(
        &mut self,
        sequence_slot: u32,
        token_ids: &[u32],
    ) -> SequenceReadoutOutput {
        let target_token_id = self.next_scripted_token_id(sequence_slot);
        SequenceReadoutOutput {
            vectors: Vec::new(),
            highest_vocabulary_logits: Vec::new(),
            sampled_token_logits: Vec::new(),
            selected_token_logit_rows: vec![
                token_ids
                    .iter()
                    .map(|&token_id| TokenLogit {
                        token_id,
                        logit: if token_id == target_token_id {
                            10.0
                        } else {
                            0.0
                        },
                    })
                    .collect(),
            ],
        }
    }
}

impl Backend for ScriptedByteLevelBackend {
    type Error = Infallible;
    type PendingStep = BackendStepOutput;

    fn complete_step(
        &mut self,
        pending_step: Self::PendingStep,
    ) -> Result<BackendStepOutput, Self::Error> {
        Ok(pending_step)
    }

    fn embedding_row_count(&self) -> u32 {
        EMBEDDING_ROW_COUNT
    }

    fn enqueue_step(
        &mut self,
        BackendStep { sequences }: &BackendStep,
    ) -> Result<Self::PendingStep, Infallible> {
        let sequences = sequences
            .iter()
            .map(|scheduled| self.run_scripted_sequence(scheduled))
            .collect();

        Ok(BackendStepOutput { sequences })
    }

    fn profile(&self) -> BackendProfile {
        tiny_byte_level_backend_profile()
    }

    fn vocabulary_token_ids(&self) -> &Arc<AllowedTokenIdSet> {
        &self.vocabulary_token_ids
    }
}
