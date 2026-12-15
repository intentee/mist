use std::convert::Infallible;
use std::num::NonZeroU32;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::mpsc;

use tokio::task;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_backend::backend::Backend;
use mist_backend::backend_profile::BackendProfile;
use mist_backend::backend_step::BackendStep;
use mist_backend::backend_step_output::BackendStepOutput;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend::sequence_readout_output::SequenceReadoutOutput;
use mist_continuous_batching_engine::inference_engine::InferenceEngine;
use mist_continuous_batching_engine::inference_engine_plan::InferenceEnginePlan;
use mist_engine_thread::engine_thread::EngineThread;
use mist_engine_thread::engine_warmup::EngineWarmup;
use mist_engine_thread_tests::greedy_generation_request::greedy_generation_request;
use mist_serving_capacity_plan_tests::tiny_byte_level_backend_profile::tiny_byte_level_backend_profile;
use mist_serving_capacity_plan_tests::tiny_byte_level_capacity_plan::tiny_byte_level_capacity_plan;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
use mist_token_sampler::highest_logit::HighestLogit;
use mist_token_sampler::token_logit::TokenLogit;

#[derive(Debug)]
struct ServingStepsBarrierBackend {
    vocabulary_token_ids: Arc<AllowedTokenIdSet>,
    profile: BackendProfile,
    completed_steps: usize,
    step_completed_tx: mpsc::SyncSender<()>,
    release_rx: mpsc::Receiver<()>,
}

impl Backend for ServingStepsBarrierBackend {
    type Error = Infallible;
    type PendingStep = BackendStepOutput;

    fn complete_step(
        &mut self,
        pending_step: Self::PendingStep,
    ) -> Result<BackendStepOutput, Self::Error> {
        self.completed_steps = self.completed_steps.saturating_add(1);
        if matches!(self.completed_steps, 2..=4) {
            let _: Result<(), _> = self.step_completed_tx.send(());
            let _: Result<(), _> = self.release_rx.recv();
        }
        Ok(pending_step)
    }

    fn embedding_row_count(&self) -> u32 {
        4
    }

    fn enqueue_step(
        &mut self,
        BackendStep { sequences }: &BackendStep,
    ) -> Result<Self::PendingStep, Self::Error> {
        Ok(BackendStepOutput {
            sequences: sequences
                .iter()
                .map(|ScheduledSequence { .. }| SequenceReadoutOutput {
                    vectors: Vec::new(),
                    highest_vocabulary_logits: vec![HighestLogit::Finite(TokenLogit {
                        token_id: 1,
                        logit: 2.0,
                    })],
                    sampled_token_logits: Vec::new(),
                    selected_token_logit_rows: Vec::new(),
                })
                .collect(),
        })
    }

    fn profile(&self) -> BackendProfile {
        self.profile
    }

    fn vocabulary_token_ids(&self) -> &Arc<AllowedTokenIdSet> {
        &self.vocabulary_token_ids
    }
}

#[tokio::test]
async fn abandoning_generation_while_previous_step_events_are_buffered_flushes_cleanly() {
    let (step_completed_tx, step_completed_rx) = mpsc::sync_channel(1);
    let (release_tx, release_rx) = mpsc::sync_channel(1);
    let profile = tiny_byte_level_backend_profile();
    let backend = ServingStepsBarrierBackend {
        vocabulary_token_ids: Arc::new(AllowedTokenIdSet::every_token_id_below(
            NonZeroU32::new(4).unwrap(),
        )),
        profile,
        completed_steps: 0,
        step_completed_tx,
        release_rx,
    };
    let plan =
        InferenceEnginePlan::new::<Infallible>(&tiny_byte_level_capacity_plan(), &profile).unwrap();
    let engine = InferenceEngine::<_, LlguidanceTokenConstraint>::new(backend, &plan).unwrap();
    let engine_thread = EngineThread::start(
        engine,
        EngineWarmup::Generation(greedy_generation_request(vec![0], NonZeroUsize::MIN)),
    )
    .unwrap();
    let engine_thread = engine_thread.until_ready().await.unwrap();

    let client = engine_thread.client();
    let first = client
        .submit_generation(greedy_generation_request(
            vec![0],
            NonZeroUsize::new(6).unwrap(),
        ))
        .await
        .unwrap();

    step_completed_rx.recv().unwrap();
    let second_client = client.clone();
    let second_task = tokio::spawn(async move {
        second_client
            .submit_generation(greedy_generation_request(
                vec![0],
                NonZeroUsize::new(6).unwrap(),
            ))
            .await
            .unwrap()
    });
    task::yield_now().await;
    release_tx.send(()).unwrap();
    let second = second_task.await.unwrap();

    step_completed_rx.recv().unwrap();
    drop(first);
    release_tx.send(()).unwrap();

    step_completed_rx.recv().unwrap();
    drop(second);
    release_tx.send(()).unwrap();

    let occupancy = client.occupancy().await.unwrap();
    assert_eq!(
        [occupancy.admitted_generations, occupancy.queued_requests],
        [0, 0]
    );
    engine_thread.shutdown().unwrap();
}
