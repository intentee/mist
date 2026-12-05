use std::error::Error;
use std::io;

use thiserror::Error;
use tokio::task::JoinError;

use mist_backend::backend::Backend;
use mist_engine_thread::engine_thread_error::EngineThreadError;
use mist_error_chain_message::error_chain_message::error_chain_message;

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
        "the server failed while serving ({}), and then its engine did not shut down",
        error_chain_message(serving_failure.as_ref())
    )]
    ServingAndEngineShutdownFailed {
        serving_failure: Box<Self>,
        #[source]
        engine_shutdown_failure: Box<Self>,
    },
    #[error("the HTTP server failed while serving")]
    ServingFailed(#[source] io::Error),
    #[error("the serving address cannot be announced")]
    ServingNotAnnounced(#[source] io::Error),
}
