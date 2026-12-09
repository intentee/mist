use thiserror::Error;
use tokio::sync::oneshot::error::RecvError;

use mist_backend::backend::Backend;
use mist_continuous_batching_engine::inference_engine_error::InferenceEngineError;

#[derive(Debug, Error)]
pub enum EngineClientError<TBackend: Backend<Error: 'static>> {
    #[error("the engine has stopped and answers no more requests")]
    EngineStopped(#[source] RecvError),
    #[error("the engine rejected the request")]
    SubmissionRejected(#[source] InferenceEngineError<TBackend::Error>),
}
