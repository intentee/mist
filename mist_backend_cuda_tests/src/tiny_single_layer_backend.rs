use std::collections::BTreeSet;
use std::num::NonZeroU32;
use std::sync::Arc;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_backend_cuda::cuda_backend_step_capacity::CudaBackendStepCapacity;
use mist_backend_cuda::cuda_model_weights::CudaModelWeights;
use mist_backend_cuda::reserved_cuda_backend::ReservedCudaBackend;
use mist_cuda_arena_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_arena_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_forward_pass_builder::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_weight_upload_encoder::weight_upload_encoder::WeightUploadEncoder;

use crate::constants::TINY_MAX_CONTEXT_TOKENS;
use crate::cuda_backend_tests_error::CudaBackendTestsError;
use crate::tiny_capacity_plan::tiny_capacity_plan;

/// # Errors
///
/// Returns the [`CudaBackendTestsError`] of a layer outside the decoder, or of a single-layer backend that cannot be reserved or loaded.
pub fn tiny_single_layer_backend(
    kernels: KernelFamilies,
    CudaModelWeights {
        decoder_layout,
        checkpoint,
    }: &CudaModelWeights,
    layer_index: usize,
    activation_row_count: NonZeroU32,
    forward_pass_purpose: CudaForwardPassPurpose,
) -> Result<CudaBackend, CudaBackendTestsError> {
    let single_layer_layout = decoder_layout
        .single_layer(layer_index, activation_row_count)
        .ok_or(CudaBackendTestsError::LayerOutsideTheDecoder { layer_index })?;

    CudaBackendStepCapacity::of_max_context_tokens(TINY_MAX_CONTEXT_TOKENS)
        .map_err(CudaBackendTestsError::StepCapacityNotDerived)
        .and_then(|step_capacity| {
            ReservedCudaBackend::reserve(
                kernels,
                &single_layer_layout,
                CudaLogitReadout::Disabled,
                &CudaHiddenStateReadout::FinalHiddenStates,
                Rtx5090.memory_budget_bytes(),
                &step_capacity,
                forward_pass_purpose,
            )
            .map_err(CudaBackendTestsError::BackendMemoryNotReserved)
        })
        .and_then(|reserved_backend| {
            CudaBackend::cache_capacity_of_plan(&tiny_capacity_plan(
                &reserved_backend.fixed_memory.profile,
            ))
            .map_err(CudaBackendTestsError::CacheCapacityNotDerived)
            .and_then(|cache_capacity| {
                CudaBackend::load(
                    reserved_backend,
                    checkpoint,
                    cache_capacity,
                    Arc::new(AllowedTokenIdSet::every_token_id_below(
                        activation_row_count,
                    )),
                    &mut WeightUploadEncoder::reusing_tensors_identical_in_every_loaded_checkpoint(
                        BTreeSet::new(),
                    ),
                )
                .map_err(CudaBackendTestsError::BackendNotLoaded)
            })
        })
}
