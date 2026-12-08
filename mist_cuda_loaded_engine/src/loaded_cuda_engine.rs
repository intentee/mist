use std::collections::BTreeSet;
use std::sync::Arc;

use futures_util::TryFutureExt;
use futures_util::future;

use mist_backend::backend::Backend;
use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_backend_cuda::cuda_backend_step_capacity::CudaBackendStepCapacity;
use mist_backend_cuda::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_backend_cuda::cuda_model_weights::CudaModelWeights;
use mist_backend_cuda::planned_cuda_backend::PlannedCudaBackend;
use mist_backend_cuda::reserved_cuda_backend::ReservedCudaBackend;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_device_profile::device_profile::DeviceProfile;
use mist_engine_thread::engine_thread::EngineThread;
use mist_engine_thread::engine_warmup::EngineWarmup;
use mist_http_native::native_status_api::NativeStatusApi;
use mist_inference_engine::inference_engine::InferenceEngine;
use mist_inference_engine::inference_engine_plan::InferenceEnginePlan;
use mist_model_variant::model_variant::ModelVariant;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_token_byte_table::token_byte_table::TokenByteTable;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
use mist_tokenizer_json::tokenizer_json::TokenizerJson;
use mist_weight_upload_encodings::weight_upload_encodings::WeightUploadEncodings;

use crate::loaded_cuda_engine_error::LoadedCudaEngineError;
use crate::ready_cuda_engine::ReadyCudaEngine;

pub struct LoadedCudaEngine {
    pub backend: CudaBackend,
    pub capacity_plan: CapacityPlan,
    pub token_byte_table: TokenByteTable,
}

impl LoadedCudaEngine {
    /// # Errors
    ///
    /// Returns the [`LoadedCudaEngineError`] of embedding rows past usize, of a token byte table that cannot be read, or of a step capacity, cache capacity or backend that cannot be derived, reserved, planned or loaded.
    pub fn load(
        variant: &dyn ModelVariant,
        device_profile: &dyn DeviceProfile,
        CudaModelWeights {
            decoder_layout,
            checkpoint,
        }: &CudaModelWeights,
        tokenizer_json: &TokenizerJson,
        kernels: CudaKernels,
        logit_readout: CudaLogitReadout,
        hidden_state_readout: &CudaHiddenStateReadout,
    ) -> Result<Self, LoadedCudaEngineError> {
        usize::try_from(decoder_layout.embedding.row_count.get())
            .map_err(LoadedCudaEngineError::EmbeddingRowsExceedUsize)
            .and_then(|logit_count| {
                TokenByteTable::new(tokenizer_json, logit_count)
                    .map_err(LoadedCudaEngineError::TokenByteTableNotReadable)
            })
            .and_then(|token_byte_table| {
                CudaBackendStepCapacity::of_max_context_tokens(variant.max_context_tokens())
                    .map_err(LoadedCudaEngineError::StepCapacityNotDerived)
                    .and_then(|step_capacity| {
                        ReservedCudaBackend::reserve(
                            kernels,
                            decoder_layout,
                            logit_readout,
                            hidden_state_readout,
                            device_profile.memory_budget_bytes(),
                            &step_capacity,
                            CudaForwardPassPurpose::Serving,
                        )
                        .map_err(LoadedCudaEngineError::BackendMemoryNotReserved)
                        .and_then(|reserved_backend| {
                            PlannedCudaBackend::new(reserved_backend, variant, device_profile)
                                .map_err(LoadedCudaEngineError::BackendCapacityNotPlanned)
                        })
                    })
                    .and_then(
                        |PlannedCudaBackend {
                             reserved_backend,
                             capacity_plan,
                         }| {
                            CudaBackend::cache_capacity_of_plan(&capacity_plan)
                                .map_err(LoadedCudaEngineError::CacheCapacityNotDerived)
                                .and_then(|cache_capacity| {
                                    CudaBackend::load(
                                        reserved_backend,
                                        checkpoint,
                                        cache_capacity,
                                        Arc::new(token_byte_table.vocabulary_token_ids()),
                                        &mut WeightUploadEncodings::of_tensors_identical_in_every_loaded_checkpoint(BTreeSet::new()),
                                    )
                                    .map_err(LoadedCudaEngineError::BackendNotLoadable)
                                })
                            .map(|backend| Self {
                                backend,
                                capacity_plan,
                                token_byte_table,
                            })
                        },
                    )
            })
    }

    /// # Errors
    ///
    /// Returns the [`LoadedCudaEngineError`] of a capacity plan that cannot be serialized, of an engine that cannot be planned, built or started, or of an engine that stops while it warms up.
    pub async fn start(
        self,
        warmup: EngineWarmup<LlguidanceTokenConstraint>,
    ) -> Result<ReadyCudaEngine, LoadedCudaEngineError> {
        let Self {
            backend,
            capacity_plan,
            token_byte_table,
        } = self;

        future::ready(
            capacity_plan
                .json()
                .map_err(LoadedCudaEngineError::CapacityPlanNotSerializable),
        )
        .and_then(|capacity_plan_json| {
            future::ready(
                InferenceEnginePlan::new(&capacity_plan, &backend.profile())
                    .map_err(LoadedCudaEngineError::EngineNotPlanned)
                    .and_then(|engine_plan| {
                        InferenceEngine::new(backend, &engine_plan)
                            .map_err(LoadedCudaEngineError::EngineNotBuildable)
                    })
                    .and_then(|engine| {
                        EngineThread::start(engine, warmup)
                            .map_err(LoadedCudaEngineError::EngineNotStartable)
                    }),
            )
            .and_then(|engine_thread| {
                engine_thread
                    .until_ready()
                    .map_err(LoadedCudaEngineError::EngineStoppedWhileWarmingUp)
            })
            .map_ok(|engine_thread| ReadyCudaEngine {
                status_router: NativeStatusApi {
                    engine_client: engine_thread.client(),
                    capacity_plan_json,
                }
                .into_router(),
                engine_thread,
                token_byte_table,
            })
        })
        .await
    }
}
