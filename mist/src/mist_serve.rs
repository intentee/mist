use std::io;
use std::io::Write;
use std::net::SocketAddr;

use futures_util::TryFutureExt;
use futures_util::future;
use tokio::net::TcpListener;
use tokio::runtime::Builder;
use tokio::signal;

use mist_cuda_generation_server::cuda_generation_server::CudaGenerationServer;
use mist_cuda_generation_server::generation_checkpoint_files::GenerationCheckpointFiles;
use mist_cuda_serving_device::cuda_serving_device::CudaServingDevice;
use mist_huggingface_cache_lookup::huggingface_cache_lookup::HuggingFaceCacheLookup;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_huggingface_hub_client::local_checkpoint_files::LocalCheckpointFiles;
use mist_model_variant::generation_model_variant::GenerationModelVariant;
use mist_supported_devices::supported_devices::SupportedDevices;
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
    /// Returns the [`MistCommandError`] of a model that is not a supported generation model or not cached, of a device that cannot serve it, or of a server that cannot start, listen or serve.
    pub fn run(&self) -> Result<(), MistCommandError> {
        let supported_models = SupportedModels::default();
        let supported_devices = SupportedDevices::default();

        supported_models
            .generation_variant(self.served_model_id)
            .map_err(|source| MistCommandError::ModelLookup { source })
            .and_then(|variant| {
                Self::checkpoint_files(variant).and_then(|checkpoint_files| {
                    CudaServingDevice::open(&supported_devices)
                        .map_err(MistCommandError::ServingDeviceNotOpenable)
                        .and_then(|serving_device| {
                            Builder::new_multi_thread()
                                .enable_all()
                                .build()
                                .map_err(MistCommandError::RuntimeNotBuildable)
                                .and_then(|runtime| {
                                    runtime.block_on(self.serve(
                                        variant,
                                        serving_device,
                                        checkpoint_files,
                                    ))
                                })
                        })
                })
            })
    }

    fn checkpoint_files(
        variant: &dyn GenerationModelVariant,
    ) -> Result<GenerationCheckpointFiles, MistCommandError> {
        variant
            .checkpoint_pins()
            .iter()
            .map(|checkpoint_pin| {
                HuggingFaceCacheLookup::default()
                    .find_cached_checkpoint_files(checkpoint_pin)
                    .map_err(MistCommandError::CheckpointNotCached)
            })
            .collect::<Result<Vec<LocalCheckpointFiles>, MistCommandError>>()
            .and_then(|local_checkpoint_files| {
                let paths_for_role = |role| {
                    local_checkpoint_files
                        .iter()
                        .flat_map(|files| files.local_paths_for_role(role))
                        .map(ToOwned::to_owned)
                        .collect::<Vec<_>>()
                };
                let tokenizer_paths = paths_for_role(CheckpointFileRole::Tokenizer);
                let tokenizer_not_one_file = MistCommandError::TokenizerNotExactlyOneFile {
                    file_count: tokenizer_paths.len(),
                };

                <[_; 1]>::try_from(tokenizer_paths)
                    .ok()
                    .ok_or(tokenizer_not_one_file)
                    .map(|[tokenizer_path]| GenerationCheckpointFiles {
                        weight_shard_paths: paths_for_role(CheckpointFileRole::WeightsShard),
                        tokenizer_path,
                    })
            })
    }

    async fn serve(
        &self,
        variant: &dyn GenerationModelVariant,
        CudaServingDevice {
            kernels,
            device_profile,
        }: CudaServingDevice<'_>,
        checkpoint_files: GenerationCheckpointFiles,
    ) -> Result<(), MistCommandError> {
        CudaGenerationServer {
            variant,
            device_profile,
            checkpoint_files,
        }
        .start(kernels)
        .map_err(MistCommandError::ServerNotStartable)
        .and_then(|mist_server| {
            TcpListener::bind(self.listen_address)
                .map_err(MistCommandError::ListenerNotBound)
                .and_then(|listener| {
                    future::ready(
                        listener
                            .local_addr()
                            .and_then(|local_address| {
                                writeln!(
                                    io::stdout(),
                                    "mist serves {} at {local_address}",
                                    variant.served_model_id()
                                )
                            })
                            .map(|()| listener)
                            .map_err(MistCommandError::ListeningAddressNotReported),
                    )
                })
                .and_then(|listener| {
                    mist_server
                        .serve(listener, async {
                            drop(signal::ctrl_c().await);
                        })
                        .map_err(MistCommandError::ServingFailed)
                })
        })
        .await
    }
}
