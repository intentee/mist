use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_backend_cuda::cuda_model_weights::CudaModelWeights;
use mist_backend_cuda::reserved_cuda_backend::ReservedCudaBackend;
use mist_backend_cuda_tests::tiny_cuda_qwen3_5_architecture::tiny_cuda_qwen3_5_architecture;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_properties::CudaDeviceProperties;
use mist_cuda_kernels::cuda_kernels::CudaKernels;

#[test]
fn memory_budget_larger_than_the_device_is_not_allocated() {
    let architecture = tiny_cuda_qwen3_5_architecture();
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let CudaDeviceProperties {
        total_memory_bytes, ..
    } = kernels.device().properties().unwrap();
    let memory_budget_bytes = u64::try_from(total_memory_bytes).unwrap().saturating_add(1);

    assert!(matches!(
        ReservedCudaBackend::reserve(
            kernels,
            &CudaModelWeights::of_architecture(&architecture, Vec::new()).unwrap(),
            memory_budget_bytes,
            128,
        ),
        Err(CudaBackendError::ArenaNotAllocated { .. })
    ));
}
