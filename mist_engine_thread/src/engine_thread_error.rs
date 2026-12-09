use std::any::Any;
use std::io;

use thiserror::Error;

use mist_backend::backend::Backend;
use mist_continuous_batching_engine::decision_id::DecisionId;
use mist_continuous_batching_engine::generation_failure::GenerationFailure;
use mist_continuous_batching_engine::generation_id::GenerationId;
use mist_continuous_batching_engine::inference_engine_error::InferenceEngineError;

#[derive(Debug, Error)]
pub enum EngineThreadError<TBackend: Backend<Error: 'static>, TTokenConstraintError> {
    #[error("the engine reported decision {decision_id:?}, which no command submitted")]
    EventOfUnsubmittedDecision { decision_id: DecisionId },
    #[error("the engine reported generation {generation_id:?}, which no command submitted")]
    EventOfUnsubmittedGeneration { generation_id: GenerationId },
    #[error("the engine was shut down on request before its readiness was observed")]
    ShutDownBeforeReadinessObserved,
    #[error("the engine failed and stopped")]
    InferenceEngineFailed(#[source] InferenceEngineError<TBackend::Error>),
    #[error("the engine thread panicked")]
    ThreadPanicked(Box<dyn Any + Send>),
    #[error("the engine thread was already joined")]
    ThreadAlreadyJoined,
    #[error("the engine thread cannot be spawned")]
    ThreadNotSpawnable(#[source] io::Error),
    #[error("the warm-up generation failed, so the engine is not warmed up")]
    WarmupGenerationFailed {
        failure: GenerationFailure<TTokenConstraintError>,
    },
}
