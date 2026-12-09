use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_status::CudaStatus;
use mist_cuda_loaded_kernels::loaded_cuda_kernels::LoadedCudaKernels;
use mist_cuda_loaded_kernels::loaded_cuda_kernels_error::LoadedCudaKernelsError;
use mist_cuda_loaded_kernels_tests::kernel_without_dynamic_shared_memory_bytes::KernelWithoutDynamicSharedMemoryBytes;

#[test]
fn a_kernel_sized_by_a_symbol_absent_from_its_module_is_not_loaded() {
    assert!(matches!(
        LoadedCudaKernels::<KernelWithoutDynamicSharedMemoryBytes>::load(
            &CudaDevice::open(0).unwrap()
        ),
        Err(
            LoadedCudaKernelsError::DynamicSharedMemoryBytesSymbolNotFound {
                kernel: KernelWithoutDynamicSharedMemoryBytes::SizedByAnAbsentSymbol,
                source: CudaDriverError::ModuleGlobalNotFound(CudaStatus { code: 500 })
            }
        )
    ));
}
