use std::future::Future;

use axum::Router;
use tokio::net::TcpListener;
use tokio::task;

use mist_backend::backend::Backend;
use mist_engine_thread::engine_thread::EngineThread;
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
    /// Returns the [`MistServerError`] of a server that fails while serving, or of an engine that fails while it shuts down.
    pub async fn serve(
        self,
        listener: TcpListener,
        shutdown_signal: impl Future<Output = ()> + Send + 'static,
    ) -> Result<TBackend, MistServerError<TBackend, TTokenConstraint::Error>> {
        let Self {
            engine_thread,
            router,
        } = self;
        let serving = axum::serve(listener, router)
            .with_graceful_shutdown(shutdown_signal)
            .await;
        let engine_shutdown = task::spawn_blocking(move || engine_thread.shutdown()).await;

        serving
            .map_err(MistServerError::ServingFailed)
            .and_then(|()| {
                engine_shutdown
                    .map_err(MistServerError::EngineShutdownTaskAborted)
                    .and_then(|engine_shutdown_outcome| {
                        engine_shutdown_outcome.map_err(MistServerError::EngineShutdownFailed)
                    })
            })
    }
}
