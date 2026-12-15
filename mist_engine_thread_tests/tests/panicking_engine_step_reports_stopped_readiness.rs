use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::panic::resume_unwind;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use tokio::sync::mpsc;
use tokio::sync::watch;

use mist_backend_reference::reference_backend::ReferenceBackend;
use mist_continuous_batching_engine::generation_request::GenerationRequest;
use mist_continuous_batching_engine::log_probability_request::LogProbabilityRequest;
use mist_continuous_batching_engine::output_constraint::OutputConstraint;
use mist_engine_client::engine_client::EngineClient;
use mist_engine_client::engine_readiness::EngineReadiness;
use mist_engine_thread::engine_thread_error::EngineThreadError;
use mist_engine_thread_tests::tiny_engine_thread_parts::TinyEngineThreadParts;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
use mist_token_sampler::finite_logits::FiniteLogits;
use mist_token_sampler::sampler_logit_readout::SamplerLogitReadout;
use mist_token_sampler::token_logit::TokenLogit;
use mist_token_sampler::token_sampler::TokenSampler;

struct PanickingSampler;

impl TokenSampler for PanickingSampler {
    fn logit_readout(&self) -> SamplerLogitReadout {
        SamplerLogitReadout::EveryLogit
    }

    fn sample(&self, _logits: &FiniteLogits, _sequence_position: u32) -> TokenLogit {
        resume_unwind(Box::new("simulated sampler panic"))
    }
}

#[tokio::test(flavor = "current_thread")]
async fn panicking_engine_step_reports_stopped_readiness() {
    let (command_sender, command_receiver) = mpsc::channel(1);
    let (_readiness_sender, readiness_receiver) = watch::channel(EngineReadiness::Ready);
    let closed_client: EngineClient<ReferenceBackend, LlguidanceTokenConstraint> =
        EngineClient::new(
            command_sender,
            readiness_receiver,
            Arc::new(AtomicBool::new(false)),
            64,
        );
    assert_eq!(closed_client.readiness(), EngineReadiness::Ready);
    drop(command_receiver);
    assert_eq!(closed_client.readiness(), EngineReadiness::Stopped);

    let engine_thread = TinyEngineThreadParts::load().unwrap().start().unwrap();
    let mut client = engine_thread.client();

    assert_eq!(client.until_ready().await, EngineReadiness::Ready);

    let generation_receiver = client
        .submit_generation(GenerationRequest {
            prompt_token_ids: vec![1],
            max_generated_token_count: NonZeroUsize::new(1).unwrap(),
            stop_token_ids: BTreeSet::new(),
            disallowed_token_ids: Arc::default(),
            single_use_token_ids: BTreeSet::new(),
            sampler: Box::new(PanickingSampler),
            output_constraint: OutputConstraint::Unconstrained,
            log_probability_request: LogProbabilityRequest::Omitted,
            explicit_snapshot_prefix_token_counts: Vec::new(),
        })
        .await
        .unwrap();

    assert!(generation_receiver.outcome.await.is_err());
    assert_eq!(client.readiness(), EngineReadiness::Stopped);
    assert!(matches!(
        engine_thread.shutdown(),
        Err(EngineThreadError::ThreadPanicked(_))
    ));
}
