use std::future::Future;
use std::io;

use tokio::net::TcpListener;

use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_http_node_lifecycle::mist_server::MistServer;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;

use crate::cuda_model_server_error::CudaModelServerError;

pub struct StartedCudaModelServer {
    mist_server: MistServer<CudaBackend, LlguidanceTokenConstraint>,
}

impl StartedCudaModelServer {
    pub(crate) const fn new(
        mist_server: MistServer<CudaBackend, LlguidanceTokenConstraint>,
    ) -> Self {
        Self { mist_server }
    }

    /// # Errors
    ///
    /// Returns [`CudaModelServerError::ServerEndedWithFailure`] when the announcement that the server serves cannot be written, the HTTP server fails while serving, the engine thread ended with a failure or the task that shuts it down cannot be joined, with every failure the server saw, or [`CudaModelServerError::BackendNotClosed`] when the server ended cleanly but its backend cannot be closed.
    pub async fn serve_until(
        self,
        listener: TcpListener,
        announce_serving: impl FnOnce() -> io::Result<()>,
        shutdown_signal: impl Future<Output = ()> + Send + 'static,
    ) -> Result<(), CudaModelServerError> {
        self.mist_server
            .serve(listener, announce_serving, shutdown_signal)
            .await
            .map_err(CudaModelServerError::ServerEndedWithFailure)
            .and_then(|backend| {
                backend
                    .close()
                    .map_err(CudaModelServerError::BackendNotClosed)
            })
    }
}
