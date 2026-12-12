use std::sync::Arc;

use mist_backend::backend::Backend;
use mist_backend_qwen4_cuda::qwen4_cuda_backend::Qwen4CudaBackend;
use mist_backend_qwen4_cuda::qwen4_cuda_backend_error::Qwen4CudaBackendError;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_device_profile::device_profile::DeviceProfile;
use mist_host_memory_probe::host_memory_info::HostMemoryInfo;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_serving_capacity_plan::capacity_plan::CapacityPlan;
use mist_token_byte_table::token_byte_table::TokenByteTable;
use mist_tokenizer_json_file::tokenizer_json::TokenizerJson;

use crate::loaded_cuda_engine_error::LoadedCudaEngineError;
use crate::loaded_cuda_engine_specification::LoadedCudaEngineSpecification;

pub struct LoadedCudaEngine {
    pub backend: Qwen4CudaBackend,
    pub capacity_plan: CapacityPlan,
    pub token_byte_table: TokenByteTable,
}

impl LoadedCudaEngine {
    /// Loads `Qwen4CudaBackend`, probes host memory, and derives the bounded serving [`CapacityPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`LoadedCudaEngineError`] if the tokenizer, host memory probe, backend load, or capacity plan fails. On capacity-plan failure the backend is unloaded cleanly before returning.
    pub fn load(
        LoadedCudaEngineSpecification {
            served_model_id,
            max_context_tokens,
            dimensions,
            precision,
            capacity,
        }: LoadedCudaEngineSpecification,
        device_profile: &dyn DeviceProfile,
        checkpoint: &ValidatedSafetensorsCheckpoint,
        tokenizer_json: &TokenizerJson,
        kernels: KernelFamilies,
    ) -> Result<Self, LoadedCudaEngineError> {
        let vocabulary_size = dimensions.vocabulary_size.get();

        usize::try_from(vocabulary_size)
            .ok()
            .ok_or(LoadedCudaEngineError::VocabularySizeExceedsUsize { vocabulary_size })
            .and_then(|logit_count| {
                TokenByteTable::new(tokenizer_json, logit_count)
                    .map_err(LoadedCudaEngineError::TokenByteTableNotBuildable)
            })
            .and_then(|token_byte_table| {
                HostMemoryInfo::read_proc_meminfo()
                    .map_err(LoadedCudaEngineError::HostMemoryProbeFailed)
                    .map(|host_memory| (token_byte_table, host_memory))
            })
            .and_then(|(token_byte_table, host_memory)| {
                let vocabulary_token_ids = Arc::new(token_byte_table.vocabulary_token_ids());

                Qwen4CudaBackend::load(
                    kernels,
                    checkpoint,
                    dimensions,
                    precision,
                    capacity,
                    vocabulary_token_ids,
                )
                .map_err(LoadedCudaEngineError::BackendNotLoadable)
                .and_then(|backend| {
                    let host_pinned_budget_bytes = device_profile
                        .host_pinned_memory_budget_bytes()
                        .min(host_memory.total_bytes);
                    let backend_profile = backend.profile();

                    match CapacityPlan::new(
                        served_model_id,
                        max_context_tokens,
                        device_profile.memory_budget_bytes(),
                        host_pinned_budget_bytes,
                        &backend_profile,
                    ) {
                        Ok(mut capacity_plan) => {
                            let allocated_kv_pages = u64::from(capacity.kv_page_count.get());
                            let tokens_per_kv_page = u64::from(capacity.tokens_per_kv_page.get());

                            capacity_plan.kv_page_count =
                                capacity_plan.kv_page_count.min(allocated_kv_pages);
                            capacity_plan.max_kv_pages_per_sequence = capacity_plan
                                .max_kv_pages_per_sequence
                                .min(capacity_plan.kv_page_count);
                            capacity_plan.served_context_tokens =
                                capacity_plan.served_context_tokens.min(
                                    capacity_plan
                                        .max_kv_pages_per_sequence
                                        .saturating_mul(tokens_per_kv_page),
                                );

                            Ok(Self {
                                backend,
                                capacity_plan,
                                token_byte_table,
                            })
                        }
                        Err(error) => {
                            let _: Result<KernelFamilies, Qwen4CudaBackendError> = backend.unload();
                            Err(LoadedCudaEngineError::CapacityPlanRejected(error))
                        }
                    }
                })
            })
    }
}
