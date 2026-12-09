use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_status::CudaStatus;
use mist_cuda_kernel_family::loaded_cuda_kernel_family::LoadedCudaKernelFamily;
use mist_cuda_kernel_family::loaded_cuda_kernel_family_error::LoadedCudaKernelFamilyError;
use mist_cuda_kernel_family_tests::kernel_named_after_a_function_absent_from_its_module::KernelNamedAfterAFunctionAbsentFromItsModule;

#[test]
fn a_kernel_named_after_a_function_absent_from_its_module_is_not_loaded() {
    assert!(matches!(
        LoadedCudaKernelFamily::<KernelNamedAfterAFunctionAbsentFromItsModule>::load(
            &CudaDevice::open(0).unwrap()
        ),
        Err(LoadedCudaKernelFamilyError::FunctionNotFound {
            kernel: KernelNamedAfterAFunctionAbsentFromItsModule::NamedAfterTheTrapFunction,
            source: CudaDriverError::ModuleFunctionNotFound(CudaStatus { code: 500 })
        })
    ));
}
