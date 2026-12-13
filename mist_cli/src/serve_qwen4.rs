use std::io;
use std::io::Write;
use std::io::stdout;
use std::net::SocketAddr;
use std::num::NonZeroU32;

use futures_util::future;
use futures_util::future::TryFutureExt;
use tokio::net::TcpListener;
use tokio::runtime::Builder;
use tokio::signal::unix::Signal;
use tokio::signal::unix::SignalKind;
use tokio::signal::unix::signal;

use mist_backend_qwen4_cuda::qwen4_cuda_backend::Qwen4CudaBackend;
use mist_backend_qwen4_cuda::qwen4_model_dimensions::Qwen4ModelDimensions;
use mist_checkpoint_location::checkpoint_location::CheckpointLocation;
use mist_cli_machine_readable_status_lines::mist_command_announcement::MistCommandAnnouncement;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_generation_http_server::cuda_generation_server_specification::CudaGenerationServerSpecification;
use mist_cuda_opened_device_with_kernels::cuda_serving_device::CudaServingDevice;
use mist_http_node_lifecycle::mist_server::MistServer;
use mist_huggingface_download::huggingface_downloader::HuggingFaceDownloader;
use mist_huggingface_pinned_repository::checkpoint_file_role::CheckpointFileRole;
use mist_qwen4_checkpoint_schema::constants::MAX_CONTEXT_TOKENS;
use mist_qwen4_checkpoint_schema::constants::SERVED_MODEL_ID;
use mist_qwen4_checkpoint_schema::qwen4_checkpoint_precision::Qwen4CheckpointPrecision;
use mist_qwen4_checkpoint_schema::qwen4_nvfp4_repository_pin::qwen4_nvfp4_repository_pin;
use mist_supported_devices::supported_devices::SupportedDevices;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;

use crate::mist_command_error::MistCommandError;

fn announce(announcement: MistCommandAnnouncement<'_>) -> io::Result<()> {
    let mut handle = stdout().lock();
    writeln!(handle, "{announcement}").and_then(|()| handle.flush())
}

async fn serve_on_bound_listener(
    bound_listener: TcpListener,
    address: SocketAddr,
    mut sigint: Signal,
    mut sigterm: Signal,
    mist_server: MistServer<Qwen4CudaBackend, LlguidanceTokenConstraint>,
) -> Result<(), MistCommandError> {
    mist_server
        .serve(
            bound_listener,
            move || {
                announce(MistCommandAnnouncement::Serves {
                    served_model_id: SERVED_MODEL_ID,
                    address,
                })
            },
            async move {
                let _: future::Either<_, _> =
                    future::select(Box::pin(sigint.recv()), Box::pin(sigterm.recv())).await;
            },
        )
        .await
        .map_err(Box::new)
        .map_err(MistCommandError::Server)
        .and_then(|backend| {
            backend
                .unload()
                .map_err(Box::new)
                .map_err(MistCommandError::Backend)
        })
        .and_then(|kernels| kernels.unload().map_err(MistCommandError::CudaKernels))
        .and_then(|device| {
            device
                .close()
                .and_then(|()| CudaDevice::verify_only_visible_released())
                .map_err(MistCommandError::CudaDriver)
        })
}

async fn serve_async(
    listen: SocketAddr,
    max_active_slots: Option<NonZeroU32>,
) -> Result<(), MistCommandError> {
    TcpListener::bind(listen)
        .map_err(MistCommandError::Io)
        .and_then(move |bound_listener| {
            future::ready(
                bound_listener
                    .local_addr()
                    .and_then(|address| {
                        signal(SignalKind::interrupt()).and_then(|sigint| {
                            signal(SignalKind::terminate())
                                .map(|sigterm| (bound_listener, address, sigint, sigterm))
                        })
                    })
                    .map_err(MistCommandError::Io),
            )
        })
        .and_then(
            move |(bound_listener, address, sigint, sigterm)| async move {
                start_qwen4_server(max_active_slots)
                    .and_then(move |mist_server| {
                        serve_on_bound_listener(
                            bound_listener,
                            address,
                            sigint,
                            sigterm,
                            mist_server,
                        )
                    })
                    .await
            },
        )
        .await
}

async fn start_qwen4_server(
    max_active_slots: Option<NonZeroU32>,
) -> Result<MistServer<Qwen4CudaBackend, LlguidanceTokenConstraint>, MistCommandError> {
    let supported_devices = SupportedDevices::default();
    let prepared = announce(MistCommandAnnouncement::Loads {
        served_model_id: SERVED_MODEL_ID,
    })
    .map_err(MistCommandError::Io)
    .and_then(|()| {
        HuggingFaceDownloader::new()
            .and_then(|downloader| downloader.download_into_cache(&qwen4_nvfp4_repository_pin()))
            .map_err(MistCommandError::Download)
    })
    .and_then(|local_checkpoint| {
        let file_paths =
            CheckpointLocation::file_paths_of_local_checkpoint_files(vec![local_checkpoint]);
        file_paths
            .single_path_for_role(CheckpointFileRole::Tokenizer)
            .map_err(MistCommandError::CheckpointFiles)
            .and_then(|tokenizer_path| {
                OpenedTokenizer::open(&tokenizer_path).map_err(MistCommandError::Tokenizer)
            })
            .map(|tokenizer| (file_paths, tokenizer))
    })
    .and_then(|(file_paths, tokenizer)| {
        CudaServingDevice::open(&supported_devices)
            .map_err(Box::new)
            .map_err(MistCommandError::CudaServingDevice)
            .and_then(|serving_device| {
                Qwen4CudaBackend::qwen4_35b_a3b_capacity_for_memory_budget_with_max_active_slots(
                    serving_device.device_profile.memory_budget_bytes(),
                    max_active_slots,
                )
                .map_err(Box::new)
                .map_err(MistCommandError::Backend)
                .map(|capacity| (file_paths, tokenizer, serving_device, capacity))
            })
    });

    future::ready(prepared)
        .and_then(
            |(
                file_paths,
                tokenizer,
                CudaServingDevice {
                    kernels,
                    device_profile,
                },
                capacity,
            )| async move {
                let precision = Qwen4CheckpointPrecision::Nvfp4Mixed;
                Box::pin(
                    CudaGenerationServerSpecification {
                        served_model_id: SERVED_MODEL_ID,
                        max_context_tokens: MAX_CONTEXT_TOKENS,
                        primary_end_of_generation_token_text: "<|im_end|>",
                        further_end_of_generation_token_texts: &["<|endoftext|>"],
                        warmup_token_text: "<|im_start|>",
                        dimensions: Qwen4ModelDimensions::qwen4_35b_a3b(),
                        precision,
                        capacity,
                        tensor_schemas: precision.tensor_schemas(),
                        device_profile,
                        weight_shard_paths: file_paths
                            .paths_for_role(CheckpointFileRole::WeightsShard),
                        tokenizer,
                    }
                    .start(kernels),
                )
                .await
                .map_err(Box::new)
                .map_err(MistCommandError::ServerStart)
            },
        )
        .await
}

pub fn serve_qwen4(
    listen: SocketAddr,
    max_active_slots: Option<NonZeroU32>,
) -> Result<(), MistCommandError> {
    Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(MistCommandError::Io)
        .and_then(|runtime| runtime.block_on(serve_async(listen, max_active_slots)))
}
