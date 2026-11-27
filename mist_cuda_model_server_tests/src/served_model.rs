use std::net::SocketAddr;

use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_checkpoint_file_paths::checkpoint_file_paths::CheckpointFilePaths;
use mist_cuda_model_server::cuda_model_server::CudaModelServer;
use mist_cuda_serving_device::cuda_serving_device::CudaServingDevice;
use mist_server::mist_server_error::MistServerError;
use mist_supported_devices::supported_devices::SupportedDevices;
use mist_supported_models::supported_model::SupportedModel;
use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;

use crate::served_model_error::ServedModelError;

pub struct ServedModel {
    pub address: SocketAddr,
    shutdown_sender: oneshot::Sender<()>,
    serving: JoinHandle<
        Result<CudaBackend, MistServerError<CudaBackend, LlguidanceTokenConstraintError>>,
    >,
}

impl ServedModel {
    /// # Errors
    ///
    /// Returns the [`ServedModelError`] of a device that cannot be opened, or a server that cannot start or listen.
    pub async fn start(
        supported_model: &SupportedModel,
        checkpoint_file_paths: CheckpointFilePaths,
    ) -> Result<Self, ServedModelError> {
        let supported_devices = SupportedDevices::default();
        let CudaServingDevice {
            kernels,
            device_profile,
        } = CudaServingDevice::open(&supported_devices)
            .map_err(ServedModelError::DeviceNotOpenable)?;
        let mist_server = CudaModelServer {
            supported_model,
            device_profile,
            checkpoint_file_paths,
        }
        .start(kernels)
        .await
        .map_err(ServedModelError::ServerNotStartable)?;
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .map_err(ServedModelError::ListenerNotBound)?;
        let address = listener
            .local_addr()
            .map_err(ServedModelError::ListeningAddressNotReported)?;
        let (shutdown_sender, shutdown_receiver) = oneshot::channel::<()>();
        let serving = tokio::spawn(mist_server.serve(listener, async move {
            drop(shutdown_receiver.await);
        }));

        Ok(Self {
            address,
            shutdown_sender,
            serving,
        })
    }

    /// # Errors
    ///
    /// Returns the [`ServedModelError`] of a server that stopped before its shutdown or failed while serving, or of a backend that cannot be closed.
    pub async fn shut_down(self) -> Result<(), ServedModelError> {
        let Self {
            address: _,
            shutdown_sender,
            serving,
        } = self;

        shutdown_sender
            .send(())
            .map_err(|()| ServedModelError::ServerStoppedBeforeShutdown)?;

        serving
            .await
            .map_err(ServedModelError::ServingTaskNotJoined)?
            .map_err(ServedModelError::ServingFailed)
            .and_then(|backend| backend.close().map_err(ServedModelError::BackendNotClosed))
    }
}
