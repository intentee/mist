use mist_backend_cuda::cuda_backend_step_capacity::CudaBackendStepCapacity;
use mist_backend_cuda::planned_cuda_backend::PlannedCudaBackend;
use mist_backend_cuda::reserved_cuda_backend::ReservedCudaBackend;
use mist_cuda_arena_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_arena_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_forward_pass_builder::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_device_profile::device_profile::DeviceProfile;
use mist_device_profile_rtx_5090::rtx5090::Rtx5090;
use mist_model_variant::model_variant::ModelVariant;
use mist_transformer_decoder_tensor_inventory::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;

use crate::cuda_backend_tests_error::CudaBackendTestsError;

/// # Errors
///
/// Returns the [`CudaBackendTestsError`] of a device, kernels, decoder layout, memory reservation or capacity plan the variant cannot have on the RTX 5090.
pub fn rtx5090_planned_cuda_backend(
    variant: &dyn ModelVariant,
    logit_readout: CudaLogitReadout,
    hidden_state_readout: &CudaHiddenStateReadout,
) -> Result<PlannedCudaBackend, CudaBackendTestsError> {
    let DecoderLayoutAndTensorSchemas { decoder_layout, .. } = variant
        .architecture()
        .decoder_layout_and_tensor_schemas()
        .map_err(CudaBackendTestsError::DecoderLayoutAndTensorSchemasNotDerivable)?;
    let kernels = CudaDevice::open(0)
        .map_err(CudaBackendTestsError::DeviceNotOpened)
        .and_then(|device| {
            KernelFamilies::load(device).map_err(CudaBackendTestsError::KernelsNotLoaded)
        })?;

    CudaBackendStepCapacity::of_max_context_tokens(variant.max_context_tokens())
        .map_err(CudaBackendTestsError::StepCapacityNotDerived)
        .and_then(|step_capacity| {
            ReservedCudaBackend::reserve(
                kernels,
                &decoder_layout,
                logit_readout,
                hidden_state_readout,
                Rtx5090.memory_budget_bytes(),
                &step_capacity,
                CudaForwardPassPurpose::Serving,
            )
            .map_err(CudaBackendTestsError::BackendMemoryNotReserved)
        })
        .and_then(|reserved_backend| {
            PlannedCudaBackend::new(reserved_backend, variant, &Rtx5090)
                .map_err(CudaBackendTestsError::BackendCapacityNotPlanned)
        })
}
