use std::io;
use std::io::Write;
use std::io::stderr;
use std::io::stdout;
use std::net::SocketAddr;
use std::num::NonZeroU32;
use std::path::Path;

use futures_util::future;
use futures_util::future::TryFutureExt;
use tokio::net::TcpListener;
use tokio::runtime::Builder;
use tokio::signal::unix::Signal;
use tokio::signal::unix::SignalKind;
use tokio::signal::unix::signal;

use mist_backend_qwen4_cuda::qwen4_backend_capacity::Qwen4BackendCapacity;
use mist_backend_qwen4_cuda::qwen4_cuda_backend::Qwen4CudaBackend;
use mist_backend_qwen4_cuda::qwen4_model_dimensions::Qwen4ModelDimensions;
use mist_cli_machine_readable_status_lines::mist_command_announcement::MistCommandAnnouncement;
use mist_continuous_batching_engine::decision_scheduling_policy::DecisionSchedulingPolicy;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_generation_http_server::cuda_generation_server_specification::CudaGenerationServerSpecification;
use mist_cuda_opened_device_with_kernels::cuda_serving_device::CudaServingDevice;
use mist_device_profile::device_profile_origin::DeviceProfileOrigin;
use mist_device_profile::resolved_device_profile::ResolvedDeviceProfile;
use mist_http_node_lifecycle::mist_server::MistServer;
use mist_huggingface_pinned_repository::checkpoint_file_role::CheckpointFileRole;
use mist_qwen4_checkpoint_schema::constants::MAX_CONTEXT_TOKENS;
use mist_qwen4_checkpoint_schema::constants::SERVED_MODEL_ID;
use mist_qwen4_checkpoint_schema::qwen4_checkpoint_precision::Qwen4CheckpointPrecision;
use mist_qwen4_checkpoint_schema::qwen4_nvfp4_repository_pin::qwen4_nvfp4_repository_pin;
use mist_serving_capacity_plan::serving_sla_contract::ServingSlaContract;
use mist_serving_capacity_plan::sla_compliance_warning::SlaComplianceWarning;
use mist_serving_capacity_plan::startup_execution_planner::StartupExecutionPlanner;
use mist_supported_devices::supported_devices::SupportedDevices;
use mist_systemd_notify::systemd_notifier::SystemdNotifier;
use mist_systemd_notify::systemd_notify_error::SystemdNotifyError;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;

use crate::mist_command_error::MistCommandError;
use crate::serve_checkpoint_source::ServeCheckpointSource;

fn announce(announcement: MistCommandAnnouncement<'_>) -> io::Result<()> {
    let mut handle = stdout().lock();
    writeln!(handle, "{announcement}").and_then(|()| handle.flush())
}

async fn serve_on_bound_listener(
    bound_listener: TcpListener,
    address: SocketAddr,
    mut sigint: Signal,
    mut sigterm: Signal,
    systemd_notifier: SystemdNotifier,
    mist_server: MistServer<Qwen4CudaBackend, LlguidanceTokenConstraint>,
) -> Result<(), MistCommandError> {
    let stopping_notifier = systemd_notifier.clone();
    mist_server
        .serve(
            bound_listener,
            move || {
                announce(MistCommandAnnouncement::Serves {
                    served_model_id: SERVED_MODEL_ID,
                    address,
                })
                .and_then(|()| systemd_notifier.notify_ready().map_err(io::Error::other))
            },
            async move {
                let _: future::Either<_, _> =
                    future::select(Box::pin(sigint.recv()), Box::pin(sigterm.recv())).await;
                let _: Result<(), SystemdNotifyError> = stopping_notifier.notify_stopping();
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
    active_slots: Option<NonZeroU32>,
    decision_scheduling_policy: DecisionSchedulingPolicy,
    checkpoint_source: &ServeCheckpointSource,
) -> Result<(), MistCommandError> {
    let systemd_notifier = SystemdNotifier::from_environment();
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
                start_qwen4_server(active_slots, decision_scheduling_policy, checkpoint_source)
                    .and_then(move |mist_server| {
                        serve_on_bound_listener(
                            bound_listener,
                            address,
                            sigint,
                            sigterm,
                            systemd_notifier,
                            mist_server,
                        )
                    })
                    .await
            },
        )
        .await
}

fn release_serving_device(
    CudaServingDevice { kernels, .. }: CudaServingDevice,
) -> Result<(), MistCommandError> {
    kernels
        .unload()
        .map_err(MistCommandError::CudaKernels)
        .and_then(|device| {
            device
                .close()
                .and_then(|()| CudaDevice::verify_only_visible_released())
                .map_err(MistCommandError::CudaDriver)
        })
}

async fn start_qwen4_server(
    active_slots: Option<NonZeroU32>,
    decision_scheduling_policy: DecisionSchedulingPolicy,
    checkpoint_source: &ServeCheckpointSource,
) -> Result<MistServer<Qwen4CudaBackend, LlguidanceTokenConstraint>, MistCommandError> {
    let supported_devices = SupportedDevices::default();
    let prepared = announce(MistCommandAnnouncement::Loads {
        served_model_id: SERVED_MODEL_ID,
    })
    .map_err(MistCommandError::Io)
    .and_then(|()| checkpoint_source.resolve(&qwen4_nvfp4_repository_pin()))
    .and_then(|file_paths| {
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
                warn_if_unverified_device(&serving_device.device_profile);
                let plan_res = Qwen4CudaBackend::qwen4_35b_a3b_startup_execution_profile()
                    .map_err(Box::new)
                    .map_err(MistCommandError::Backend)
                    .and_then(|profile| {
                        StartupExecutionPlanner::new(
                            profile,
                            ServingSlaContract::qwen4_interactive(),
                        )
                        .plan_for_requested_or_max_active_slots(
                            active_slots,
                            &serving_device.hardware_capabilities,
                        )
                        .map_err(MistCommandError::CapacityPlan)
                    });
                match plan_res {
                    Ok(startup_plan) => {
                        warn_if_outside_sla(startup_plan.sla_warning);
                        let capacity =
                            Qwen4BackendCapacity::from_startup_execution_plan(&startup_plan);
                        Ok((
                            file_paths,
                            tokenizer,
                            serving_device,
                            capacity,
                            startup_plan,
                        ))
                    }
                    Err(error) => {
                        let _: Result<(), MistCommandError> =
                            release_serving_device(serving_device);
                        Err(error)
                    }
                }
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
                    ..
                },
                capacity,
                startup_plan,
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
                        startup_execution_plan: Some(startup_plan),
                        decision_scheduling_policy,
                        tensor_schemas: precision.tensor_schemas(),
                        device_profile: &device_profile,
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

fn warn_if_outside_sla(sla_warning: Option<SlaComplianceWarning>) {
    if let Some(warning) = sla_warning {
        let mut handle = stderr().lock();
        let _: io::Result<()> = writeln!(handle, "warning: {warning}");
    }
}

fn warn_if_unverified_device(
    ResolvedDeviceProfile {
        device_name,
        device_memory_budget_bytes,
        origin,
        ..
    }: &ResolvedDeviceProfile,
) {
    if *origin == DeviceProfileOrigin::ProbedHardwareProfile {
        let mut handle = stderr().lock();
        let _: io::Result<()> = writeln!(
            handle,
            "warning: {device_name} is an unverified compute capability 12.0 GPU; using probed VRAM budget ({device_memory_budget_bytes} bytes) and SM-scaled estimates",
        );
    }
}

pub fn serve_qwen4(
    listen: SocketAddr,
    active_slots: Option<NonZeroU32>,
    decision_scheduling_policy: DecisionSchedulingPolicy,
    checkpoint_dir: Option<&Path>,
) -> Result<(), MistCommandError> {
    let checkpoint_source = ServeCheckpointSource::from_optional_directory(checkpoint_dir);
    Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(MistCommandError::Io)
        .and_then(|runtime| {
            runtime.block_on(serve_async(
                listen,
                active_slots,
                decision_scheduling_policy,
                &checkpoint_source,
            ))
        })
}

#[cfg(test)]
mod tests {
    use mist_device_profile::device_profile_origin::DeviceProfileOrigin;
    use mist_device_profile::resolved_device_profile::ResolvedDeviceProfile;
    use mist_serving_capacity_plan::sla_compliance_warning::SlaComplianceWarning;

    use crate::serve_qwen4::warn_if_outside_sla;
    use crate::serve_qwen4::warn_if_unverified_device;

    #[test]
    fn warn_if_outside_sla_handles_none_and_some() {
        warn_if_outside_sla(None);
        warn_if_outside_sla(Some(SlaComplianceWarning {
            served_model_id: "qwen4-35b-a3b",
            active_slots: 64,
            max_sla_compliant_active_slots: 32,
            predicted_decode_millitokens_per_second_per_slot: 74_916,
            required_decode_millitokens_per_second_per_slot: 100_000,
            guaranteed_unshared_tokens_per_slot: 2_176,
            required_guaranteed_unshared_tokens_per_slot: 8_192,
            served_context_tokens: 65_536,
            required_served_context_tokens: 32_768,
            max_prompt_tokens: 65_472,
            required_max_prompt_tokens: 16_384,
        }));
    }

    #[test]
    fn warn_if_unverified_device_handles_verified_and_unverified() {
        warn_if_unverified_device(&ResolvedDeviceProfile {
            device_name: "NVIDIA GeForce RTX 5090".to_owned(),
            device_memory_budget_bytes: 32_749_125_632,
            host_pinned_memory_budget_bytes: 23_622_320_128,
            origin: DeviceProfileOrigin::VerifiedStaticProfile,
        });
        warn_if_unverified_device(&ResolvedDeviceProfile {
            device_name: "NVIDIA RTX PRO 6000 Blackwell Workstation Edition".to_owned(),
            device_memory_budget_bytes: 98_164_000_000,
            host_pinned_memory_budget_bytes: 60_800_000_000,
            origin: DeviceProfileOrigin::ProbedHardwareProfile,
        });
    }
}
