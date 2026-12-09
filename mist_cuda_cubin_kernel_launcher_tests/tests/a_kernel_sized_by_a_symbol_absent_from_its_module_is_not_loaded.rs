use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family::LoadedCudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family_error::LoadedCudaKernelFamilyError;
use mist_cuda_cubin_kernel_launcher_tests::kernel_without_dynamic_shared_memory_bytes::KernelWithoutDynamicSharedMemoryBytes;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_status::CudaStatus;

#[test]
fn a_kernel_sized_by_a_symbol_absent_from_its_module_is_not_loaded() {
    assert!(matches!(
        LoadedCudaKernelFamily::<KernelWithoutDynamicSharedMemoryBytes>::load(
            &CudaDevice::open(0).unwrap()
        ),
        Err(
            LoadedCudaKernelFamilyError::DynamicSharedMemoryBytesSymbolNotFound {
                kernel: KernelWithoutDynamicSharedMemoryBytes::SizedByAnAbsentSymbol,
                source: CudaDriverError::ModuleGlobalNotFound(CudaStatus { code: 500 })
            }
        )
    ));
}
