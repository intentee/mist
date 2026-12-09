use thiserror::Error;

use mist_backend_reference::reference_backend_error::ReferenceBackendError;
use mist_continuous_batching_engine::inference_engine_error::InferenceEngineError;

#[derive(Debug, Error)]
pub enum TinyDecisionEngineError<TDecisionCodecError> {
    #[error("the tiny decision engine cannot render the decision")]
    DecisionNotRenderable(#[source] TDecisionCodecError),
    #[error("the tiny engine failed a step")]
    EngineStepFailed(#[source] InferenceEngineError<ReferenceBackendError>),
    #[error("the engine failed while the decision rows were submitted")]
    EngineFailedOnSubmission(#[source] InferenceEngineError<ReferenceBackendError>),
    #[error("the tiny decision engine cannot score the questions")]
    QuestionScoresNotComputable(#[source] TDecisionCodecError),
    #[error("the engine rejected the decision rows")]
    SubmissionRejected(#[source] InferenceEngineError<ReferenceBackendError>),
}
