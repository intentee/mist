use std::collections::BTreeSet;
use std::sync::Arc;

use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_backend_cuda::cuda_backend_step_capacity::CudaBackendStepCapacity;
use mist_backend_cuda::cuda_model_weights::CudaModelWeights;
use mist_backend_cuda::planned_cuda_backend::PlannedCudaBackend;
use mist_backend_cuda::reserved_cuda_backend::ReservedCudaBackend;
use mist_cuda_arena_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_arena_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_forward_pass_builder::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_device_profile::device_profile::DeviceProfile;
use mist_model_variant::model_variant::ModelVariant;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_token_byte_table::token_byte_table::TokenByteTable;
use mist_tokenizer_json_file::tokenizer_json::TokenizerJson;
use mist_weight_upload_encoder::weight_upload_encoder::WeightUploadEncoder;

use crate::loaded_cuda_engine_error::LoadedCudaEngineError;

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
        kernels: KernelFamilies,
        logit_readout: CudaLogitReadout,
        hidden_state_readout: &CudaHiddenStateReadout,
    ) -> Result<Self, LoadedCudaEngineError> {
        let row_count = decoder_layout.embedding.row_count.get();

        usize::try_from(row_count)
            .ok()
            .ok_or(LoadedCudaEngineError::EmbeddingRowCountExceedsUsize { row_count })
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
                                        &mut WeightUploadEncoder::reusing_tensors_identical_in_every_loaded_checkpoint(BTreeSet::new()),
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
}
