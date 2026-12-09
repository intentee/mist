use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family::LoadedCudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family_error::LoadedCudaKernelFamilyError;
use mist_cuda_cubin_kernel_launcher_tests::kernel_with_dynamic_shared_memory_bytes_stored_in_eight_bytes::KernelWithDynamicSharedMemoryBytesStoredInEightBytes;

#[test]
fn a_kernel_sized_in_eight_bytes_is_not_loaded() {
    assert!(matches!(
        LoadedCudaKernelFamily::<KernelWithDynamicSharedMemoryBytesStoredInEightBytes>::load(
            &CudaDevice::open(0).unwrap()
        ),
        Err(
            LoadedCudaKernelFamilyError::DynamicSharedMemoryBytesSymbolStorageSizeMismatch {
                kernel: KernelWithDynamicSharedMemoryBytesStoredInEightBytes::SizedInEightBytes,
                symbol_storage_byte_count: 8,
                expected_symbol_storage_byte_count: 4
            }
        )
    ));
}
