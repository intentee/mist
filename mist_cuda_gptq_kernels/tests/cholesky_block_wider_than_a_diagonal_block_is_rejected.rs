use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_gptq_kernels::cholesky_block::CholeskyBlock;
use mist_cuda_gptq_kernels::cuda_gptq_kernels::CudaGptqKernels;
use mist_cuda_gptq_kernels::cuda_gptq_kernels_error::CudaGptqKernelsError;
use mist_cuda_gptq_kernels::factor_cholesky_diagonal_block::FactorCholeskyDiagonalBlock;

#[test]
fn cholesky_block_wider_than_a_diagonal_block_is_rejected() {
    let device = CudaDevice::open(0).unwrap();
    let kernels = CudaGptqKernels::load(&device).unwrap();
    let allocation = device.allocate_memory(4).unwrap();

    assert!(matches!(
        kernels.factor_cholesky_diagonal_block(
            &device,
            FactorCholeskyDiagonalBlock {
                block: CholeskyBlock {
                    matrix: *allocation,
                    column_count: NonZeroU32::new(128).unwrap(),
                    block_start: 0,
                    block_end: NonZeroU32::new(65).unwrap(),
                },
                failed_pivot_row: *allocation,
            }
        ),
        Err(CudaGptqKernelsError::CholeskyBlockOutsideMatrix {
            block_start: 0,
            block_end: 65,
            column_count: 128,
            block_columns: 64,
        })
    ));
}
