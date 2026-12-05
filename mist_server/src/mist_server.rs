use std::future::Future;
use std::future::IntoFuture;
use std::io;

use axum::Router;
use futures_util::TryFutureExt;
use futures_util::future;
use tokio::net::TcpListener;
use tokio::task;

use mist_backend::backend::Backend;
use mist_engine_thread::engine_thread::EngineThread;
use mist_error_chain_message::error_chain_message::error_chain_message;
use mist_token_constraint::token_constraint::TokenConstraint;

use crate::mist_server_error::MistServerError;

pub struct MistServer<
    TBackend: Backend<Error: Send + Sync + 'static> + Send + Sync + 'static,
    TTokenConstraint: TokenConstraint<Error: Send + 'static> + Send + 'static,
> {
    pub engine_thread: EngineThread<TBackend, TTokenConstraint>,
    pub router: Router,
}

impl<TBackend, TTokenConstraint> MistServer<TBackend, TTokenConstraint>
where
    TBackend: Backend<Error: Send + Sync + 'static> + Send + Sync + 'static,
    TTokenConstraint: TokenConstraint<Error: Send + 'static> + Send + 'static,
{
    /// # Errors
    ///
    /// Returns the [`MistServerError`] of a serving address that cannot be announced, of an engine that fails while it shuts down or whose shutdown task is aborted, of a serving failure followed by such an engine failure, or of an HTTP server that fails while serving, which axum documents it never does.
    pub async fn serve(
        self,
        listener: TcpListener,
        announce_serving: impl FnOnce() -> io::Result<()>,
        shutdown_signal: impl Future<Output = ()> + Send + 'static,
    ) -> Result<TBackend, MistServerError<TBackend, TTokenConstraint::Error>> {
        let Self {
            engine_thread,
            router,
        } = self;
        let serving =
            future::ready(announce_serving().map_err(MistServerError::ServingNotAnnounced))
                .and_then(|()| {
                    axum::serve(listener, router)
                        .with_graceful_shutdown(shutdown_signal)
                        .into_future()
                        .map_err(MistServerError::ServingFailed)
                })
                .await;
        let engine_shutdown = task::spawn_blocking(move || engine_thread.shutdown())
            .await
            .map_err(MistServerError::EngineShutdownTaskAborted)
            .and_then(|engine_shutdown_outcome| {
                engine_shutdown_outcome.map_err(MistServerError::EngineShutdownFailed)
            });

        match serving {
            Ok(()) => engine_shutdown,
            Err(serving_failure) => Err(match engine_shutdown {
                Ok(_backend_of_a_server_that_failed) => serving_failure,
                Err(engine_shutdown_failure) => MistServerError::ServingAndEngineShutdownFailed {
                    serving_failure_message: error_chain_message(&serving_failure),
                    engine_shutdown_failure: Box::new(engine_shutdown_failure),
                },
            }),
        }
    }
}
