use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_gptq_kernels::cuda_gptq_kernels::CudaGptqKernels;
use mist_cuda_gptq_kernels::cuda_gptq_kernels_error::CudaGptqKernelsError;
use mist_cuda_gptq_kernels::round_doubles_to_floats::RoundDoublesToFloats;

#[test]
fn doubles_that_are_not_f64_aligned_are_not_rounded() {
    let device = CudaDevice::open(0).unwrap();
    let kernels = CudaGptqKernels::load(&device).unwrap();
    let allocation = device.allocate_memory(12).unwrap();
    let doubles = allocation.sub_region(4, 8).unwrap();

    assert!(matches!(
        kernels.round_doubles_to_floats(&device, RoundDoublesToFloats {
            doubles,
            element_count: NonZeroU32::MIN,
            floats: *allocation,
        }),
        Err(CudaGptqKernelsError::RoundDoublesToFloatsDoublesNotF64Aligned { device_pointer })
            if device_pointer == doubles.device_pointer
    ));
}
