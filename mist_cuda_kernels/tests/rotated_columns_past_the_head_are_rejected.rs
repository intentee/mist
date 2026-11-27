use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::rotate_heads::RotateHeads;

#[test]
fn rotated_columns_past_the_head_are_rejected() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let device = kernels.device();
    let allocation = device.allocate_memory(8).unwrap();

    assert!(matches!(
        kernels.rotate_heads(RotateHeads {
            heads: *allocation,
            positions: *allocation,
            inverse_frequencies: *allocation,
            token_count: NonZeroU32::MIN,
            head_count: NonZeroU32::MIN,
            head_column_count: NonZeroU32::new(63).unwrap(),
            rotated_pair_count: NonZeroU32::new(32).unwrap(),
        }),
        Err(CudaKernelsError::RotateHeadsRotatedColumnsPastHead {
            rotated_pair_count: 32,
            head_column_count: 63
        })
    ));
}
