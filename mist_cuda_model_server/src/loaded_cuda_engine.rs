use futures_util::TryFutureExt;
use futures_util::future;

use mist_backend::backend::Backend;
use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_backend_cuda::cuda_model_weights::CudaModelWeights;
use mist_backend_cuda::reserved_cuda_backend::ReservedCudaBackend;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_device_profile::device_profile::DeviceProfile;
use mist_engine_client::engine_readiness::EngineReadiness;
use mist_engine_driver::engine_driver::EngineDriver;
use mist_engine_driver::engine_warmup::EngineWarmup;
use mist_http_native::native_status_api::NativeStatusApi;
use mist_inference_engine::inference_engine::InferenceEngine;
use mist_model_variant::model_variant::ModelVariant;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_token_byte_table::token_byte_table::TokenByteTable;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
use mist_tokenizer_json::tokenizer_json::TokenizerJson;

use crate::cuda_model_server_error::CudaModelServerError;
use crate::ready_cuda_engine::ReadyCudaEngine;

pub struct LoadedCudaEngine {
    pub backend: CudaBackend,
    pub capacity_plan: CapacityPlan,
    pub token_byte_table: TokenByteTable,
}

impl LoadedCudaEngine {
    pub fn load(
        variant: &dyn ModelVariant,
        device_profile: &dyn DeviceProfile,
        model_weights: &CudaModelWeights,
        tokenizer_json: &TokenizerJson,
        kernels: CudaKernels,
        logit_readout: CudaLogitReadout,
        hidden_state_readout: &CudaHiddenStateReadout,
    ) -> Result<Self, CudaModelServerError> {
        ReservedCudaBackend::reserve(
            kernels,
            &model_weights.decoder_layout,
            logit_readout,
            hidden_state_readout,
            device_profile.memory_budget_bytes(),
            variant.max_context_tokens(),
        )
        .map_err(CudaModelServerError::BackendMemoryNotReserved)
        .and_then(|reserved_backend| {
            CapacityPlan::with_most_state_slots(variant, device_profile, &reserved_backend.profile)
                .map_err(CudaModelServerError::CapacityPlanNotFitting)
                .and_then(|capacity_plan| {
                    CudaBackend::load(reserved_backend, model_weights, &capacity_plan)
                        .map_err(CudaModelServerError::BackendNotLoadable)
                        .and_then(|backend| {
                            usize::try_from(backend.embedding_row_count())
                                .map_err(CudaModelServerError::EmbeddingRowsExceedUsize)
                                .and_then(|logit_count| {
                                    TokenByteTable::new(tokenizer_json, logit_count)
                                        .map_err(CudaModelServerError::TokenByteTableNotReadable)
                                })
                                .map(|token_byte_table| Self {
                                    backend,
                                    capacity_plan,
                                    token_byte_table,
                                })
                        })
                })
        })
    }

    pub async fn start(
        self,
        warmup: EngineWarmup<LlguidanceTokenConstraint>,
    ) -> Result<ReadyCudaEngine, CudaModelServerError> {
        let Self {
            backend,
            capacity_plan,
            token_byte_table,
        } = self;

        future::ready(
            InferenceEngine::new(
                backend,
                &capacity_plan,
                token_byte_table.vocabulary_token_ids(),
            )
            .map_err(CudaModelServerError::EngineNotBuildable)
            .and_then(|engine| {
                EngineDriver::start(engine, warmup)
                    .map_err(CudaModelServerError::EngineNotStartable)
            }),
        )
        .and_then(|engine_driver| async move {
            let mut engine_client = engine_driver.client();
            let readiness = engine_client.until_ready().await;

            (readiness == EngineReadiness::Ready)
                .then_some(ReadyCudaEngine {
                    status_router: NativeStatusApi {
                        engine_client,
                        capacity_plan,
                    }
                    .into_router(),
                    engine_driver,
                    token_byte_table,
                })
                .ok_or(CudaModelServerError::EngineNotReady { readiness })
        })
        .await
    }
}
