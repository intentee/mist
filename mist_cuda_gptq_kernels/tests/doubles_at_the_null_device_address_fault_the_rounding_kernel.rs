use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family_error::LoadedCudaKernelFamilyError;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_status::CudaStatus;
use mist_cuda_gptq_kernels::cuda_gptq_kernels::CudaGptqKernels;
use mist_cuda_gptq_kernels::cuda_gptq_kernels_error::CudaGptqKernelsError;
use mist_cuda_gptq_kernels::gptq_kernel::GptqKernel;
use mist_cuda_gptq_kernels::round_doubles_to_floats::RoundDoublesToFloats;

#[test]
fn doubles_at_the_null_device_address_fault_the_rounding_kernel() {
    let device = CudaDevice::open(0).unwrap();
    let kernels = CudaGptqKernels::load(&device).unwrap();
    let floats = device.allocate_memory(4).unwrap();

    assert!(matches!(
        kernels.round_doubles_to_floats(
            &device,
            RoundDoublesToFloats {
                doubles: CudaDeviceRegion {
                    device_pointer: 0,
                    byte_count: 8,
                },
                element_count: NonZeroU32::MIN,
                floats: *floats,
            }
        ),
        Err(CudaGptqKernelsError::KernelNotRun(
            LoadedCudaKernelFamilyError::KernelNotCompleted {
                kernel: GptqKernel::RoundDoublesToFloats,
                source: CudaDriverError::ContextNotSynchronized(CudaStatus { code: 700 })
            }
        ))
    ));
}
