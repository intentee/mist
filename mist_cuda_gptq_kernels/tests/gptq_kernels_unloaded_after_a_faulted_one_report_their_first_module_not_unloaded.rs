use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_status::CudaStatus;
use mist_cuda_gptq_kernels::cuda_gptq_kernels::CudaGptqKernels;
use mist_cuda_gptq_kernels::cuda_gptq_kernels_error::CudaGptqKernelsError;
use mist_cuda_gptq_kernels::gptq_kernel::GptqKernel;
use mist_cuda_gptq_kernels::round_doubles_to_floats::RoundDoublesToFloats;

#[test]
fn gptq_kernels_unloaded_after_a_faulted_one_report_their_first_module_not_unloaded() {
    let device = CudaDevice::open(0).unwrap();
    let kernels = CudaGptqKernels::load(&device).unwrap();
    let floats = device.allocate_memory(4).unwrap();

    kernels
        .round_doubles_to_floats(
            &device,
            RoundDoublesToFloats {
                doubles: CudaDeviceRegion {
                    device_pointer: 0,
                    byte_count: 8,
                },
                element_count: NonZeroU32::MIN,
                floats: *floats,
            },
        )
        .unwrap_err();

    assert!(matches!(
        kernels.unload(&device),
        Err(CudaGptqKernelsError::KernelModuleNotUnloaded {
            kernel,
            source: CudaDriverError::ModuleNotUnloaded(CudaStatus { code: 700 })
        }) if kernel == GptqKernel::all()[0]
    ));
}
