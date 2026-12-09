use std::net::SocketAddr;
use std::sync::Arc;

use tokio::net::TcpListener;
use tokio::sync::Notify;
use tokio::task::JoinHandle;

use mist_cuda_catalogued_model_http_server::cuda_model_server::CudaModelServer;
use mist_cuda_catalogued_model_http_server::cuda_model_server_error::CudaModelServerError;
use mist_cuda_opened_device_with_kernels::cuda_serving_device::CudaServingDevice;
use mist_cuda_primary_context_leak_check::device_release_verified_after::device_release_verified_after;
use mist_cuda_primary_context_leak_check::device_release_verified_after_failure::device_release_verified_after_failure;
use mist_resolved_checkpoint_files::checkpoint_file_paths::CheckpointFilePaths;
use mist_supported_devices::supported_devices::SupportedDevices;
use mist_supported_models::supported_model::SupportedModel;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;

use crate::served_model_error::ServedModelError;

pub struct ServedModel {
    pub address: SocketAddr,
    shutdown_request: Arc<Notify>,
    serving: JoinHandle<Result<(), CudaModelServerError>>,
}

impl ServedModel {
    /// # Errors
    ///
    /// Returns the [`ServedModelError`] of a local port that cannot be bound or whose address cannot be read, of a device that cannot be opened, or of a server that cannot start, together with the release of the device when it cannot be verified afterwards.
    pub async fn start(
        supported_model: &SupportedModel,
        checkpoint_file_paths: CheckpointFilePaths,
        tokenizer: OpenedTokenizer,
    ) -> Result<Self, ServedModelError> {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .map_err(ServedModelError::ListenerNotBound)?;
        let address = listener
            .local_addr()
            .map_err(ServedModelError::ListeningAddressNotRead)?;
        let supported_devices = SupportedDevices::default();
        let CudaServingDevice {
            kernels,
            device_profile,
        } = CudaServingDevice::open(&supported_devices)
            .map_err(ServedModelError::DeviceNotOpenable)?;
        let started_server = device_release_verified_after_failure(
            Box::pin(
                CudaModelServer {
                    supported_model,
                    device_profile,
                    checkpoint_file_paths,
                    tokenizer,
                }
                .start(kernels),
            )
            .await
            .map_err(ServedModelError::ServerNotStartable),
            ServedModelError::DeviceReleaseNotVerified,
        )?;
        let shutdown_request = Arc::new(Notify::new());
        let awaited_shutdown_request = Arc::clone(&shutdown_request);
        let serving = tokio::spawn(started_server.serve_until(listener, || Ok(()), async move {
            awaited_shutdown_request.notified().await;
        }));

        Ok(Self {
            address,
            shutdown_request,
            serving,
        })
    }

    /// # Errors
    ///
    /// Returns [`ServedModelError::ServerNotShutDownCleanly`] when the server ended with a failure or its backend cannot be closed, [`ServedModelError::ServingTaskNotJoined`] when its serving task cannot be joined, or [`ServedModelError::DeviceReleaseNotVerified`] when the release of the device cannot be verified afterwards.
    pub async fn shut_down(self) -> Result<(), ServedModelError> {
        let Self {
            address: _,
            shutdown_request,
            serving,
        } = self;

        shutdown_request.notify_one();

        device_release_verified_after(
            serving
                .await
                .map_err(ServedModelError::ServingTaskNotJoined)
                .and_then(|served| served.map_err(ServedModelError::ServerNotShutDownCleanly)),
            ServedModelError::DeviceReleaseNotVerified,
        )
    }
}
