use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cholesky_block::CholeskyBlock;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;

#[test]
fn cholesky_panel_of_the_last_block_is_rejected() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let allocation = kernels.device().allocate_memory(16).unwrap();

    assert!(matches!(
        kernels.solve_cholesky_panel(CholeskyBlock {
            matrix: *allocation,
            column_count: NonZeroU32::new(2).unwrap(),
            block_start: 0,
            block_end: NonZeroU32::new(2).unwrap(),
        }),
        Err(CudaKernelsError::CholeskyBlockWithoutTrailingColumns { block_end: 2 })
    ));
}
