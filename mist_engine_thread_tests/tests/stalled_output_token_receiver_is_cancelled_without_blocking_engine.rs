use std::convert::Infallible;
use std::num::NonZeroUsize;
use std::sync::Arc;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_backend::backend::Backend;
use mist_backend::backend_profile::BackendProfile;
use mist_backend::backend_step::BackendStep;
use mist_backend::backend_step_output::BackendStepOutput;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend::sequence_readout::SequenceReadout;
use mist_backend::sequence_readout_output::SequenceReadoutOutput;
use mist_continuous_batching_engine::generation_outcome::GenerationOutcome;
use mist_continuous_batching_engine::inference_engine::InferenceEngine;
use mist_continuous_batching_engine::inference_engine_plan::InferenceEnginePlan;
use mist_engine_thread::engine_thread::EngineThread;
use mist_engine_thread::engine_warmup::EngineWarmup;
use mist_engine_thread_tests::greedy_generation_request::greedy_generation_request;
use mist_serving_capacity_plan_tests::tiny_byte_level_backend_profile::tiny_byte_level_backend_profile;
use mist_serving_capacity_plan_tests::tiny_byte_level_capacity_plan::tiny_byte_level_capacity_plan;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
use mist_token_sampler::highest_logit::HighestLogit;
use mist_token_sampler::sampled_token_logit::SampledTokenLogit;
use mist_token_sampler::token_logit::TokenLogit;

#[derive(Debug)]
struct ConstantTokenBackend {
    vocabulary_token_ids: Arc<AllowedTokenIdSet>,
}

impl Backend for ConstantTokenBackend {
    type Error = Infallible;
    type PendingStep = BackendStepOutput;

    fn complete_step(
        &mut self,
        pending_step: Self::PendingStep,
    ) -> Result<BackendStepOutput, Self::Error> {
        Ok(pending_step)
    }

    fn embedding_row_count(&self) -> u32 {
        2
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
                    SequenceReadout::LastNewTokenFilteredArgmaxAndLogit { .. }
                    | SequenceReadout::LastNewTokenHighestVocabularyLogit => {
                        SequenceReadoutOutput {
                            vectors: Vec::new(),
                            highest_vocabulary_logits: vec![HighestLogit::Finite(TokenLogit {
                                token_id: 1,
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
                                token_id: 1,
                                logit: 1.0,
                            })],
                            selected_token_logit_rows: Vec::new(),
                        }
                    }
                    SequenceReadout::LastNewTokenSelectedLogits { token_ids } => {
                        SequenceReadoutOutput {
                            vectors: Vec::new(),
                            highest_vocabulary_logits: Vec::new(),
                            sampled_token_logits: Vec::new(),
                            selected_token_logit_rows: vec![
                                token_ids
                                    .iter()
                                    .map(|&token_id| TokenLogit {
                                        token_id,
                                        logit: 1.0,
                                    })
                                    .collect(),
                            ],
                        }
                    }
                    SequenceReadout::LastNewTokenLogits | SequenceReadout::EveryNewTokenLogits => {
                        SequenceReadoutOutput {
                            vectors: vec![vec![0.0, 1.0]],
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
        tiny_byte_level_backend_profile()
    }

    fn vocabulary_token_ids(&self) -> &Arc<AllowedTokenIdSet> {
        &self.vocabulary_token_ids
    }
}

#[tokio::test]
async fn stalled_output_token_receiver_is_cancelled_without_blocking_engine() {
    let profile = tiny_byte_level_backend_profile();
    let capacity_plan = tiny_byte_level_capacity_plan();
    let plan = InferenceEnginePlan::new::<Infallible>(&capacity_plan, &profile).unwrap();
    let engine = InferenceEngine::<_, LlguidanceTokenConstraint>::new(
        ConstantTokenBackend {
            vocabulary_token_ids: Arc::new(AllowedTokenIdSet {
                bit_words: vec![0b11],
            }),
        },
        &plan,
    )
    .unwrap();
    let engine_thread = EngineThread::start(
        engine,
        EngineWarmup::Generation(greedy_generation_request(
            vec![1],
            NonZeroUsize::new(1).unwrap(),
        )),
    )
    .unwrap()
    .until_ready()
    .await
    .unwrap();
    let client = engine_thread.client();

    let stalled = client
        .submit_generation(greedy_generation_request(
            vec![1],
            NonZeroUsize::new(300).unwrap(),
        ))
        .await
        .unwrap();

    assert!(stalled.outcome.await.is_err());

    let stalled_on_final_token = client
        .submit_generation(greedy_generation_request(
            vec![1],
            NonZeroUsize::new(257).unwrap(),
        ))
        .await
        .unwrap();

    assert!(stalled_on_final_token.outcome.await.is_err());
    drop(stalled_on_final_token.output_tokens);

    let mut healthy = client
        .submit_generation(greedy_generation_request(
            vec![1],
            NonZeroUsize::new(2).unwrap(),
        ))
        .await
        .unwrap();
    let mut healthy_tokens = Vec::new();
    while let Some(output_token) = healthy.output_tokens.recv().await {
        healthy_tokens.push(output_token.generated_token.token_id);
    }
    assert_eq!(healthy_tokens, vec![1, 1]);
    assert!(matches!(
        healthy.outcome.await.unwrap(),
        GenerationOutcome::Finished { .. }
    ));

    let occupancy = client.occupancy().await.unwrap();
    assert_eq!(
        [occupancy.admitted_generations, occupancy.queued_requests],
        [0, 0]
    );
    drop(stalled.output_tokens);
    engine_thread.shutdown().unwrap();
}
