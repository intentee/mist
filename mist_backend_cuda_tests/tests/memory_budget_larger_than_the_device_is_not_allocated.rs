use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_backend_cuda::cuda_backend_step_capacity::CudaBackendStepCapacity;
use mist_backend_cuda::reserved_cuda_backend::ReservedCudaBackend;
use mist_backend_cuda_tests::constants::TINY_MAX_CONTEXT_TOKENS;
use mist_backend_cuda_tests::tiny_cuda_hybrid_decoder::tiny_cuda_hybrid_decoder;
use mist_cuda_arena_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_properties::CudaDeviceProperties;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;

#[test]
fn memory_budget_larger_than_the_device_is_not_allocated() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let CudaDeviceProperties {
        total_memory_bytes, ..
    } = kernels.device().properties().unwrap();
    let memory_budget_bytes = u64::try_from(total_memory_bytes).unwrap().saturating_add(1);

    assert!(matches!(
        ReservedCudaBackend::reserve(
            kernels,
            &tiny_cuda_hybrid_decoder()
                .decoder_layout_and_tensor_schemas()
                .unwrap()
                .decoder_layout,
            CudaLogitReadout::Enabled,
            memory_budget_bytes,
            &CudaBackendStepCapacity::of_max_context_tokens(TINY_MAX_CONTEXT_TOKENS).unwrap(),
        ),
        Err(CudaBackendError::ArenaNotAllocated { .. })
    ));
}
