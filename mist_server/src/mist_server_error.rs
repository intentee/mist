use std::io;

use thiserror::Error;
use tokio::task::JoinError;

use mist_backend::backend::Backend;
use mist_engine_thread::engine_thread_error::EngineThreadError;

#[derive(Debug, Error)]
pub enum MistServerError<TBackend: Backend<Error: 'static>, TTokenConstraintError> {
    #[error("the task that shut the engine down was aborted")]
    EngineShutdownTaskAborted(#[source] JoinError),
    #[error("the engine thread ended with a failure")]
    EngineThreadEndedWithFailure(#[source] EngineThreadError<TBackend, TTokenConstraintError>),
    #[error(
        "the server could not serve ({serving_failure}), and its engine thread ended with a failure too"
    )]
    ServingAndEngineThreadFailed {
        serving_failure: Box<Self>,
        #[source]
        engine_thread_failure: Box<Self>,
    },
    #[error("the HTTP server failed while serving")]
    ServingFailed(#[source] io::Error),
    #[error("the serving address cannot be announced")]
    ServingNotAnnounced(#[source] io::Error),
}
