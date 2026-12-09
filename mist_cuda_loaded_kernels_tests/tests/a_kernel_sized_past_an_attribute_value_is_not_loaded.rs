use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_loaded_kernels::loaded_cuda_kernels::LoadedCudaKernels;
use mist_cuda_loaded_kernels::loaded_cuda_kernels_error::LoadedCudaKernelsError;
use mist_cuda_loaded_kernels_tests::kernel_with_dynamic_shared_memory_bytes_past_an_attribute_value::KernelWithDynamicSharedMemoryBytesPastAnAttributeValue;

#[test]
fn a_kernel_sized_past_an_attribute_value_is_not_loaded() {
    assert!(matches!(
        LoadedCudaKernels::<KernelWithDynamicSharedMemoryBytesPastAnAttributeValue>::load(
            &CudaDevice::open(0).unwrap()
        ),
        Err(LoadedCudaKernelsError::DynamicSharedMemoryBytesNotRepresentableAsAttributeValue {
            kernel: KernelWithDynamicSharedMemoryBytesPastAnAttributeValue::SizedPastAnAttributeValue,
            bytes: 2_147_483_648
        })
    ));
}
