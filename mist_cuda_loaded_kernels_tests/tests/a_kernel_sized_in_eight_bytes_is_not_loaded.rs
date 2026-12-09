use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_loaded_kernels::loaded_cuda_kernels::LoadedCudaKernels;
use mist_cuda_loaded_kernels::loaded_cuda_kernels_error::LoadedCudaKernelsError;
use mist_cuda_loaded_kernels_tests::kernel_with_dynamic_shared_memory_bytes_stored_in_eight_bytes::KernelWithDynamicSharedMemoryBytesStoredInEightBytes;

#[test]
fn a_kernel_sized_in_eight_bytes_is_not_loaded() {
    assert!(matches!(
        LoadedCudaKernels::<KernelWithDynamicSharedMemoryBytesStoredInEightBytes>::load(
            &CudaDevice::open(0).unwrap()
        ),
        Err(
            LoadedCudaKernelsError::DynamicSharedMemoryBytesSymbolStorageSizeMismatch {
                kernel: KernelWithDynamicSharedMemoryBytesStoredInEightBytes::SizedInEightBytes,
                symbol_storage_byte_count: 8,
                expected_symbol_storage_byte_count: 4
            }
        )
    ));
}
