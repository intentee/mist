use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_status::CudaStatus;
use mist_cuda_loaded_kernels::loaded_cuda_kernels::LoadedCudaKernels;
use mist_cuda_loaded_kernels::loaded_cuda_kernels_error::LoadedCudaKernelsError;
use mist_cuda_loaded_kernels_tests::kernel_named_after_a_function_absent_from_its_module::KernelNamedAfterAFunctionAbsentFromItsModule;

#[test]
fn a_kernel_named_after_a_function_absent_from_its_module_is_not_loaded() {
    assert!(matches!(
        LoadedCudaKernels::<KernelNamedAfterAFunctionAbsentFromItsModule>::load(
            &CudaDevice::open(0).unwrap()
        ),
        Err(LoadedCudaKernelsError::FunctionNotFound {
            kernel: KernelNamedAfterAFunctionAbsentFromItsModule::NamedAfterTheTrapFunction,
            source: CudaDriverError::ModuleFunctionNotFound(CudaStatus { code: 500 })
        })
    ));
}
