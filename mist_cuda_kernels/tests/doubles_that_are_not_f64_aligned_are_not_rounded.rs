use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::round_doubles_to_floats::RoundDoublesToFloats;

#[test]
fn doubles_that_are_not_f64_aligned_are_not_rounded() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let allocation = kernels.device().allocate_memory(12).unwrap();
    let doubles = allocation.sub_region(4, 8).unwrap();

    assert!(matches!(
        kernels.round_doubles_to_floats(RoundDoublesToFloats {
            doubles,
            element_count: NonZeroU32::MIN,
            floats: *allocation,
        }),
        Err(CudaKernelsError::RoundDoublesToFloatsDoublesNotF64Aligned { device_pointer })
            if device_pointer == doubles.device_pointer
    ));
}
