use std::io;

use thiserror::Error;
use tokio::task::JoinError;

use mist_backend::backend::Backend;
use mist_engine_driver::engine_driver_error::EngineDriverError;

#[derive(Debug, Error)]
pub enum MistServerError<TBackend: Backend<Error: 'static>, TTokenConstraintError> {
    #[error("the engine failed while it shut down")]
    EngineShutdownFailed(#[source] EngineDriverError<TBackend, TTokenConstraintError>),
    #[error("the task that shut the engine down was aborted")]
    EngineShutdownTaskAborted(#[source] JoinError),
    #[error("the HTTP server failed while serving")]
    ServingFailed(#[source] io::Error),
}
