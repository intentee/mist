use std::io;
use std::io::Write;
use std::net::SocketAddr;

use futures_util::TryFutureExt;
use futures_util::future;
use tokio::net::TcpListener;
use tokio::runtime::Builder;
use tokio::signal::unix;
use tokio::signal::unix::SignalKind;

use mist_checkpoint_location::checkpoint_location::CheckpointLocation;
use mist_cli_machine_readable_status_lines::mist_command_announcement::MistCommandAnnouncement;
use mist_cuda_catalogued_model_http_server::cuda_model_server::CudaModelServer;
use mist_cuda_opened_device_with_kernels::cuda_serving_device::CudaServingDevice;
use mist_cuda_primary_context_leak_check::device_release_verified_after::device_release_verified_after;
use mist_huggingface_pinned_repository::checkpoint_file_role::CheckpointFileRole;
use mist_resolved_checkpoint_files::checkpoint_file_paths::CheckpointFilePaths;
use mist_supported_devices::supported_devices::SupportedDevices;
use mist_supported_models::supported_model::SupportedModel;
use mist_supported_models::supported_models::SupportedModels;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;

use crate::mist_command_error::MistCommandError;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MistServe<'command> {
    pub served_model_id: &'command str,
    pub listen_address: SocketAddr,
    pub checkpoint_location: CheckpointLocation,
}

impl MistServe<'_> {
    /// # Errors
    ///
    /// Returns the [`MistCommandError`] of a model that is not supported, of a checkpoint that cannot be located, of a served tokenizer that cannot be located or opened, of a serving device that cannot be opened, of a runtime that cannot be built, of a listener that cannot be bound or whose address cannot be read, of interrupts that cannot be observed, of a loading announcement that cannot be written, of a server that cannot start, or of a server whose serving or shutdown fails; or [`MistCommandError::ServingDeviceReleaseNotVerified`] when the release of the opened device cannot be verified after everything that uses it ends, successfully or not, carrying that failure if there was one.
    pub fn run(&self) -> Result<(), MistCommandError> {
        let supported_models = SupportedModels::default();
        let supported_devices = SupportedDevices::default();

        supported_models
            .model(self.served_model_id)
            .map_err(|source| MistCommandError::ModelLookup { source })
            .and_then(|supported_model| {
                self.checkpoint_location
                    .checkpoint_file_paths(&supported_model.variant().checkpoint())
                    .map_err(|source| MistCommandError::CheckpointNotLocated {
                        served_model_id: self.served_model_id.to_owned(),
                        source,
                    })
                    .and_then(|checkpoint_file_paths| {
                        checkpoint_file_paths
                            .single_path_for_role(CheckpointFileRole::Tokenizer)
                            .map_err(MistCommandError::ServedTokenizerNotLocated)
                            .and_then(|tokenizer_path| {
                                OpenedTokenizer::open(&tokenizer_path)
                                    .map_err(MistCommandError::ServedTokenizerNotOpened)
                            })
                            .and_then(|tokenizer| {
                                CudaServingDevice::open(&supported_devices)
                                    .map_err(MistCommandError::ServingDeviceNotOpenable)
                                    .and_then(|serving_device| {
                                        device_release_verified_after(
                                            Builder::new_multi_thread()
                                                .enable_all()
                                                .build()
                                                .map_err(MistCommandError::RuntimeNotBuildable)
                                                .and_then(|runtime| {
                                                    runtime.block_on(self.serve(
                                                        supported_model,
                                                        checkpoint_file_paths,
                                                        tokenizer,
                                                        serving_device,
                                                    ))
                                                }),
                                            MistCommandError::ServingDeviceReleaseNotVerified,
                                        )
                                    })
                            })
                    })
            })
    }

    async fn serve(
        &self,
        supported_model: &SupportedModel,
        checkpoint_file_paths: CheckpointFilePaths,
        tokenizer: OpenedTokenizer,
        CudaServingDevice {
            kernels,
            device_profile,
        }: CudaServingDevice<'_>,
    ) -> Result<(), MistCommandError> {
        TcpListener::bind(self.listen_address)
            .map_err(MistCommandError::ListenerNotBound)
            .and_then(|listener| {
                future::ready(
                    listener
                        .local_addr()
                        .map_err(MistCommandError::ListeningAddressNotRead),
                )
                .and_then(|local_address| {
                    future::ready(
                        unix::signal(SignalKind::interrupt())
                            .map_err(MistCommandError::InterruptHandlerNotInstalled)
                            .and_then(|interrupts| {
                                writeln!(
                                    io::stdout(),
                                    "{}",
                                    MistCommandAnnouncement::Loads {
                                        served_model_id: supported_model
                                            .variant()
                                            .served_model_id(),
                                    }
                                )
                                .map_err(MistCommandError::LoadingNotAnnounced)
                                .map(|()| interrupts)
                            }),
                    )
                    .and_then(move |mut interrupts| {
                        Box::pin(
                            CudaModelServer {
                                supported_model,
                                device_profile,
                                checkpoint_file_paths,
                                tokenizer,
                            }
                            .start(kernels),
                        )
                        .map_err(MistCommandError::ServerNotStartable)
                        .and_then(move |started_server| {
                            started_server
                                .serve_until(
                                    listener,
                                    move || {
                                        writeln!(
                                            io::stdout(),
                                            "{}",
                                            MistCommandAnnouncement::Serves {
                                                served_model_id: supported_model
                                                    .variant()
                                                    .served_model_id(),
                                                address: local_address,
                                            }
                                        )
                                    },
                                    async move {
                                        interrupts.recv().await;
                                    },
                                )
                                .map_err(MistCommandError::ServingOrShutdownFailed)
                        })
                    })
                })
            })
            .await
    }
}
