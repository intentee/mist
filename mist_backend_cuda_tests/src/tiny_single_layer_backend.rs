use std::num::NonZeroU32;
use std::sync::Arc;

use mist_backend_cuda::cuda_backend::CudaBackend;
use mist_backend_cuda::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_backend_cuda::cuda_model_weights::CudaModelWeights;
use mist_backend_cuda::reserved_cuda_backend::ReservedCudaBackend;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;

use crate::constants::TINY_MAX_CONTEXT_TOKENS;
use crate::cuda_backend_tests_error::CudaBackendTestsError;
use crate::every_token_id::every_token_id;
use crate::tiny_capacity_plan::tiny_capacity_plan;

/// # Errors
///
/// Returns the [`CudaBackendTestsError`] of a layer outside the decoder, or of a single-layer backend that cannot be reserved or loaded.
pub fn tiny_single_layer_backend(
    kernels: CudaKernels,
    CudaModelWeights {
        decoder_layout,
        checkpoints,
    }: &CudaModelWeights,
    layer_index: usize,
    activation_row_count: NonZeroU32,
    forward_pass_purpose: CudaForwardPassPurpose,
) -> Result<CudaBackend, CudaBackendTestsError> {
    let single_layer_weights = decoder_layout
        .single_layer(layer_index, activation_row_count)
        .map(|window_layout| CudaModelWeights {
            decoder_layout: window_layout,
            checkpoints: checkpoints.clone(),
        })
        .ok_or(CudaBackendTestsError::LayerOutsideTheDecoder { layer_index })?;

    ReservedCudaBackend::reserve(
        kernels,
        &single_layer_weights.decoder_layout,
        CudaLogitReadout::Disabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
        Rtx5090.memory_budget_bytes(),
        TINY_MAX_CONTEXT_TOKENS,
        forward_pass_purpose,
    )
    .map_err(CudaBackendTestsError::BackendMemoryNotReserved)
    .and_then(|reserved_backend| {
        let capacity_plan = tiny_capacity_plan(&reserved_backend.fixed_memory.profile);

        CudaBackend::load(
            reserved_backend,
            &single_layer_weights,
            &capacity_plan,
            Arc::new(every_token_id(activation_row_count)),
        )
        .map_err(CudaBackendTestsError::BackendNotLoaded)
    })
}
