use std::future::Future;

use tokio::net::TcpListener;

use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_server::mist_server::MistServer;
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
    /// Returns [`CudaModelServerError::ServingFailed`] when the server fails while serving, or [`CudaModelServerError::BackendNotClosed`] when its backend cannot be closed after it.
    pub async fn serve_until(
        self,
        listener: TcpListener,
        shutdown_signal: impl Future<Output = ()> + Send + 'static,
    ) -> Result<(), CudaModelServerError> {
        self.mist_server
            .serve(listener, shutdown_signal)
            .await
            .map_err(CudaModelServerError::ServingFailed)
            .and_then(|backend| {
                backend
                    .close()
                    .map_err(CudaModelServerError::BackendNotClosed)
            })
    }
}
