use std::error::Error;
use std::io;

use thiserror::Error;
use tokio::task::JoinError;

use mist_backend::backend::Backend;
use mist_engine_thread::engine_thread_error::EngineThreadError;

#[derive(Debug, Error)]
pub enum MistServerError<
    TBackend: Backend<Error: 'static> + 'static,
    TTokenConstraintError: Error + 'static,
> {
    #[error("the engine failed while it shut down")]
    EngineShutdownFailed(#[source] EngineThreadError<TBackend, TTokenConstraintError>),
    #[error("the task that shut the engine down was aborted")]
    EngineShutdownTaskAborted(#[source] JoinError),
    #[error(
        "serving ended in a failure ({serving_failure_message}), and then shutting the engine down failed too"
    )]
    ServingAndEngineShutdownFailed {
        serving_failure_message: String,
        #[source]
        engine_shutdown_failure: Box<Self>,
    },
    #[error("the HTTP server failed while serving")]
    ServingFailed(#[source] io::Error),
    #[error("the serving address cannot be announced")]
    ServingNotAnnounced(#[source] io::Error),
}
