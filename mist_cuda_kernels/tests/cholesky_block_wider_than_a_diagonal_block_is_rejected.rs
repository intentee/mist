use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cholesky_block::CholeskyBlock;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::factor_cholesky_diagonal_block::FactorCholeskyDiagonalBlock;

#[test]
fn cholesky_block_wider_than_a_diagonal_block_is_rejected() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let allocation = kernels.device().allocate_memory(4).unwrap();

    assert!(matches!(
        kernels.factor_cholesky_diagonal_block(FactorCholeskyDiagonalBlock {
            block: CholeskyBlock {
                matrix: *allocation,
                column_count: NonZeroU32::new(128).unwrap(),
                block_start: 0,
                block_end: NonZeroU32::new(65).unwrap(),
            },
            failed_pivot_row: *allocation,
        }),
        Err(CudaKernelsError::CholeskyBlockOutsideMatrix {
            block_start: 0,
            block_end: 65,
            column_count: 128,
            block_columns: 64,
        })
    ));
}
