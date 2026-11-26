use std::io;
use std::io::Write;
use std::net::SocketAddr;

use futures_util::TryFutureExt;
use futures_util::future;
use tokio::net::TcpListener;
use tokio::runtime::Builder;
use tokio::signal::unix;
use tokio::signal::unix::SignalKind;

use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_checkpoint_file_paths::checkpoint_file_paths::CheckpointFilePaths;
use mist_cuda_model_server::cuda_model_server::CudaModelServer;
use mist_cuda_serving_device::cuda_serving_device::CudaServingDevice;
use mist_supported_devices::supported_devices::SupportedDevices;
use mist_supported_models::supported_model::SupportedModel;
use mist_supported_models::supported_models::SupportedModels;

use crate::mist_command_error::MistCommandError;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MistServe<'command> {
    pub served_model_id: &'command str,
    pub listen_address: SocketAddr,
}

impl MistServe<'_> {
    /// # Errors
    ///
    /// Returns the [`MistCommandError`] of a model that is not supported or not cached, of a device that cannot serve it, or of a server that cannot start, listen or serve.
    pub fn run(&self) -> Result<(), MistCommandError> {
        let supported_models = SupportedModels::default();
        let supported_devices = SupportedDevices::default();

        supported_models
            .model(self.served_model_id)
            .map_err(|source| MistCommandError::ModelLookup { source })
            .and_then(|supported_model| {
                CheckpointFilePaths::find_cached(&supported_model.variant().checkpoint_pins())
                    .map_err(MistCommandError::CheckpointNotLocated)
                    .and_then(|checkpoint_file_paths| {
                        CudaServingDevice::open(&supported_devices)
                            .map_err(MistCommandError::ServingDeviceNotOpenable)
                            .and_then(|serving_device| {
                                Builder::new_multi_thread()
                                    .enable_all()
                                    .build()
                                    .map_err(MistCommandError::RuntimeNotBuildable)
                                    .and_then(|runtime| {
                                        runtime.block_on(self.serve(
                                            supported_model,
                                            checkpoint_file_paths,
                                            serving_device,
                                        ))
                                    })
                            })
                    })
            })
    }

    async fn serve(
        &self,
        supported_model: &SupportedModel,
        checkpoint_file_paths: CheckpointFilePaths,
        CudaServingDevice {
            kernels,
            device_profile,
        }: CudaServingDevice<'_>,
    ) -> Result<(), MistCommandError> {
        CudaModelServer {
            supported_model,
            device_profile,
            checkpoint_file_paths,
        }
        .start(kernels)
        .map_err(MistCommandError::ServerNotStartable)
        .and_then(|mist_server| {
            TcpListener::bind(self.listen_address)
                .map_err(MistCommandError::ListenerNotBound)
                .and_then(|listener| {
                    future::ready(
                        unix::signal(SignalKind::interrupt())
                            .map_err(MistCommandError::InterruptHandlerNotInstalled)
                            .and_then(|interrupts| {
                                listener
                                    .local_addr()
                                    .and_then(|local_address| {
                                        writeln!(
                                            io::stdout(),
                                            "mist serves {} at {local_address}",
                                            supported_model.variant().served_model_id()
                                        )
                                    })
                                    .map_err(MistCommandError::ListeningAddressNotReported)
                                    .map(|()| interrupts)
                            }),
                    )
                    .and_then(|mut interrupts| {
                        mist_server
                            .serve(listener, async move {
                                interrupts.recv().await;
                            })
                            .map_err(MistCommandError::ServingFailed)
                    })
                })
                .and_then(|backend| {
                    future::ready(
                        CudaBackend::close(backend).map_err(MistCommandError::BackendNotClosed),
                    )
                })
        })
        .await
    }
}
