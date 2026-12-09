use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family::LoadedCudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family_error::LoadedCudaKernelFamilyError;
use mist_cuda_cubin_kernel_launcher_tests::kernel_with_dynamic_shared_memory_bytes_past_an_attribute_value::KernelWithDynamicSharedMemoryBytesPastAnAttributeValue;

#[test]
fn a_kernel_sized_past_an_attribute_value_is_not_loaded() {
    assert!(matches!(
        LoadedCudaKernelFamily::<KernelWithDynamicSharedMemoryBytesPastAnAttributeValue>::load(
            &CudaDevice::open(0).unwrap()
        ),
        Err(LoadedCudaKernelFamilyError::DynamicSharedMemoryBytesNotRepresentableAsAttributeValue {
            kernel: KernelWithDynamicSharedMemoryBytesPastAnAttributeValue::SizedPastAnAttributeValue,
            bytes: 2_147_483_648
        })
    ));
}
