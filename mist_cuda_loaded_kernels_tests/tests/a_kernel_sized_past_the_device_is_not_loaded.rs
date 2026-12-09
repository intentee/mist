use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_status::CudaStatus;
use mist_cuda_loaded_kernels::loaded_cuda_kernels::LoadedCudaKernels;
use mist_cuda_loaded_kernels::loaded_cuda_kernels_error::LoadedCudaKernelsError;
use mist_cuda_loaded_kernels_tests::kernel_with_dynamic_shared_memory_bytes_past_the_device::KernelWithDynamicSharedMemoryBytesPastTheDevice;

#[test]
fn a_kernel_sized_past_the_device_is_not_loaded() {
    assert!(matches!(
        LoadedCudaKernels::<KernelWithDynamicSharedMemoryBytesPastTheDevice>::load(
            &CudaDevice::open(0).unwrap()
        ),
        Err(LoadedCudaKernelsError::DynamicSharedMemoryLimitNotRaised {
            kernel: KernelWithDynamicSharedMemoryBytesPastTheDevice::SizedPastTheDevice,
            bytes: 1_048_576,
            source: CudaDriverError::FunctionDynamicSharedMemoryLimitNotSet(CudaStatus { code: 1 })
        })
    ));
}
