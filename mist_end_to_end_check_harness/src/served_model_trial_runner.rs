use std::num::NonZeroU32;
use std::panic::AssertUnwindSafe;
use std::time::Duration;
use std::time::Instant;

use futures_util::FutureExt;
use tokio::net::TcpListener;
use tokio::runtime::Builder;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;
use tokio::time;

use mist_backend_qwen4_cuda::qwen4_backend_capacity::Qwen4BackendCapacity;
use mist_backend_qwen4_cuda::qwen4_cuda_backend::Qwen4CudaBackend;
use mist_backend_qwen4_cuda::qwen4_model_dimensions::Qwen4ModelDimensions;
use mist_continuous_batching_engine::decision_scheduling_policy::DecisionSchedulingPolicy;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_generation_http_server::cuda_generation_server_specification::CudaGenerationServerSpecification;
use mist_cuda_opened_device_with_kernels::cuda_serving_device::CudaServingDevice;
use mist_http_node_lifecycle::mist_server_error::MistServerError;
use mist_huggingface_pinned_repository::checkpoint_file_role::CheckpointFileRole;
use mist_qwen4_checkpoint_schema::constants::MAX_CONTEXT_TOKENS;
use mist_qwen4_checkpoint_schema::qwen4_checkpoint_precision::Qwen4CheckpointPrecision;
use mist_serving_capacity_plan::serving_sla_contract::ServingSlaContract;
use mist_serving_capacity_plan::startup_execution_planner::StartupExecutionPlanner;
use mist_supported_devices::supported_devices::SupportedDevices;
use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;

use crate::failed_trial::FailedTrial;
use crate::fixture_trial::ServedTrialFn;
use crate::model_trials_error::ModelTrialsError;
use crate::named_trial::NamedTrial;
use crate::provisioned_checkpoint::ProvisionedCheckpoint;
use crate::served_model::ServedModel;
use crate::trial_outcome::TrialOutcome;

/// Per-trial time limit for served inference trials (applied strictly after model load and warmup).
const SERVED_TRIAL_TIME_LIMIT: Duration = Duration::from_secs(120);

type ServerJoinHandle = JoinHandle<
    Result<Qwen4CudaBackend, MistServerError<Qwen4CudaBackend, LlguidanceTokenConstraintError>>,
>;

pub struct ServedModelTrialRunner {
    pub checkpoint: ProvisionedCheckpoint,
    pub served_trials: Vec<NamedTrial<ServedTrialFn>>,
}

impl ServedModelTrialRunner {
    pub fn run(self) -> Result<Vec<FailedTrial>, ModelTrialsError> {
        let Self {
            checkpoint,
            mut served_trials,
        } = self;

        if served_trials.is_empty() {
            return Ok(Vec::new());
        }

        served_trials.sort_by_key(|&NamedTrial { trial_name, .. }| trial_name);

        let runtime = Builder::new_multi_thread()
            .enable_all()
            .build()
            .map_err(|source| ModelTrialsError::TokioRuntimeNotCreated { source })?;

        runtime.block_on(Self::run_async(checkpoint, &served_trials))
    }

    async fn run_async(
        ProvisionedCheckpoint {
            served_model_id,
            file_paths,
            tokenizer,
        }: ProvisionedCheckpoint,
        served_trials: &[NamedTrial<ServedTrialFn>],
    ) -> Result<Vec<FailedTrial>, ModelTrialsError> {
        let load_started = Instant::now();
        let supported_devices = SupportedDevices::default();
        let CudaServingDevice {
            kernels,
            device_profile,
            hardware_capabilities,
        } = CudaServingDevice::open(&supported_devices).map_err(|source| {
            ModelTrialsError::CudaServingDeviceNotOpened {
                source: Box::new(source),
            }
        })?;
        let plan_result = Qwen4CudaBackend::qwen4_35b_a3b_startup_execution_profile()
            .map_err(|source| ModelTrialsError::BackendCapacityNotDerived {
                served_model_id,
                source: Box::new(source),
            })
            .and_then(|startup_profile| {
                StartupExecutionPlanner::new(
                    startup_profile,
                    ServingSlaContract::qwen4_interactive(),
                )
                .plan(NonZeroU32::MIN.saturating_add(31), &hardware_capabilities)
                .map_err(|source| ModelTrialsError::CapacityPlanRejected {
                    served_model_id,
                    source,
                })
            });
        let startup_plan = match plan_result {
            Ok(plan) => plan,
            Err(error) => {
                if let Ok(device) = kernels.unload() {
                    let _: Result<(), _> = device.close();
                }
                return Err(error);
            }
        };
        let capacity = Qwen4BackendCapacity::from_startup_execution_plan(&startup_plan);
        let precision = Qwen4CheckpointPrecision::Nvfp4Mixed;
        let model_tokenizer = tokenizer.model_tokenizer.clone();
        let mist_server = Box::pin(
            CudaGenerationServerSpecification {
                served_model_id,
                max_context_tokens: MAX_CONTEXT_TOKENS,
                primary_end_of_generation_token_text: "<|im_end|>",
                further_end_of_generation_token_texts: &["<|endoftext|>"],
                warmup_token_text: "<|im_start|>",
                dimensions: Qwen4ModelDimensions::qwen4_35b_a3b(),
                precision,
                capacity,
                startup_execution_plan: Some(startup_plan),
                decision_scheduling_policy: DecisionSchedulingPolicy::default(),
                tensor_schemas: precision.tensor_schemas(),
                device_profile: &device_profile,
                weight_shard_paths: file_paths.paths_for_role(CheckpointFileRole::WeightsShard),
                tokenizer,
            }
            .start(kernels),
        )
        .await
        .map_err(|source| ModelTrialsError::ServerNotStarted {
            served_model_id,
            source: Box::new(source),
        })?;

        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .map_err(|source| ModelTrialsError::ListenerNotBound { source })?;
        let address = listener
            .local_addr()
            .map_err(|source| ModelTrialsError::ListenerNotBound { source })?;
        let (shutdown_sender, shutdown_receiver) = oneshot::channel::<()>();
        let server_task = tokio::spawn(async move {
            mist_server
                .serve(listener, || Ok(()), async move {
                    let _: Result<(), oneshot::error::RecvError> = shutdown_receiver.await;
                })
                .await
        });

        println!(
            "{served_model_id}: served in-process at {address} in {:.2?} ({} active slots, {} KV pages)",
            load_started.elapsed(),
            capacity.recurrent_state_slot_count.get(),
            capacity.kv_page_count.get(),
        );

        let served_model = ServedModel {
            model_id: served_model_id,
            address,
            model_tokenizer,
        };
        let trials_result = Self::run_served_trials(&served_model, served_trials).await;
        let _: Result<(), ()> = shutdown_sender.send(());

        Self::shutdown_and_release_device(served_model_id, server_task)
            .await
            .and(trials_result)
    }

    async fn run_served_trials(
        served_model: &ServedModel,
        served_trials: &[NamedTrial<ServedTrialFn>],
    ) -> Result<Vec<FailedTrial>, ModelTrialsError> {
        let served_model_id = served_model.model_id;
        let mut failed_trials = Vec::new();

        for &NamedTrial { trial_name, run } in served_trials {
            let started = Instant::now();
            let outcome = match time::timeout(
                SERVED_TRIAL_TIME_LIMIT,
                AssertUnwindSafe(run(served_model)).catch_unwind(),
            )
            .await
            {
                Err(_) => TrialOutcome::OverTimeLimit,
                Ok(Err(_panic_payload)) => TrialOutcome::Panicked {
                    elapsed: started.elapsed(),
                },
                Ok(Ok(())) => TrialOutcome::Passed {
                    elapsed: started.elapsed(),
                },
            };

            match outcome {
                TrialOutcome::OverTimeLimit => {
                    return Err(ModelTrialsError::TrialOverTimeLimit {
                        served_model_id,
                        trial_name,
                        time_limit: SERVED_TRIAL_TIME_LIMIT,
                    });
                }
                TrialOutcome::Panicked { elapsed } => {
                    println!("{served_model_id}: {trial_name} FAILED in {elapsed:.2?}");
                    failed_trials.push(FailedTrial {
                        served_model_id,
                        trial_name,
                    });
                }
                TrialOutcome::Passed { elapsed } => {
                    println!("{served_model_id}: {trial_name} ok in {elapsed:.2?}");
                }
            }
        }

        Ok(failed_trials)
    }

    async fn shutdown_and_release_device(
        served_model_id: &'static str,
        server_task: ServerJoinHandle,
    ) -> Result<(), ModelTrialsError> {
        server_task
            .await
            .map_err(|source| ModelTrialsError::ServerTaskNotJoined {
                served_model_id,
                source,
            })
            .and_then(|serve_outcome| {
                serve_outcome.map_err(|source| ModelTrialsError::ServerFailed {
                    served_model_id,
                    source: Box::new(source),
                })
            })
            .and_then(|backend| {
                backend
                    .unload()
                    .map_err(|source| ModelTrialsError::BackendNotUnloaded {
                        served_model_id,
                        source: Box::new(source),
                    })
            })
            .and_then(|kernels| {
                kernels
                    .unload()
                    .map_err(|source| ModelTrialsError::CudaKernelsNotUnloaded { source })
            })
            .and_then(|device| {
                device
                    .close()
                    .and_then(|()| CudaDevice::verify_only_visible_released())
                    .map_err(|source| ModelTrialsError::CudaDeviceNotReleased { source })
            })
    }
}
