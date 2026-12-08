use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_backend_cuda::cuda_backend_step_capacity::CudaBackendStepCapacity;
use mist_backend_cuda::reserved_cuda_backend::ReservedCudaBackend;
use mist_backend_cuda_tests::constants::TINY_MAX_CONTEXT_TOKENS;
use mist_backend_cuda_tests::tiny_cuda_qwen3_5_architecture::tiny_cuda_qwen3_5_architecture;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_properties::CudaDeviceProperties;
use mist_cuda_forward_pass_builder::cuda_forward_pass_purpose::CudaForwardPassPurpose;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_model_architecture::model_architecture::ModelArchitecture;

#[test]
fn memory_budget_larger_than_the_device_is_not_allocated() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let CudaDeviceProperties {
        total_memory_bytes, ..
    } = kernels.device().properties().unwrap();
    let memory_budget_bytes = u64::try_from(total_memory_bytes).unwrap().saturating_add(1);

    assert!(matches!(
        ReservedCudaBackend::reserve(
            kernels,
            &tiny_cuda_qwen3_5_architecture()
                .checked_decoder_layout_and_tensor_schemas()
                .unwrap()
                .decoder_layout,
            CudaLogitReadout::Enabled,
            &CudaHiddenStateReadout::FinalHiddenStates,
            memory_budget_bytes,
            &CudaBackendStepCapacity::of_max_context_tokens(TINY_MAX_CONTEXT_TOKENS).unwrap(),
            CudaForwardPassPurpose::Serving,
        ),
        Err(CudaBackendError::ArenaNotAllocated { .. })
    ));
}
