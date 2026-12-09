use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_status::CudaStatus;
use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family::LoadedCudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family_error::LoadedCudaKernelFamilyError;
use mist_cuda_cubin_kernel_launcher_tests::kernel_with_dynamic_shared_memory_bytes_past_the_device::KernelWithDynamicSharedMemoryBytesPastTheDevice;

#[test]
fn a_kernel_sized_past_the_device_is_not_loaded() {
    assert!(matches!(
        LoadedCudaKernelFamily::<KernelWithDynamicSharedMemoryBytesPastTheDevice>::load(
            &CudaDevice::open(0).unwrap()
        ),
        Err(
            LoadedCudaKernelFamilyError::DynamicSharedMemoryLimitNotRaised {
                kernel: KernelWithDynamicSharedMemoryBytesPastTheDevice::SizedPastTheDevice,
                bytes: 1_048_576,
                source: CudaDriverError::FunctionDynamicSharedMemoryLimitNotSet(CudaStatus {
                    code: 1
                })
            }
        )
    ));
}
