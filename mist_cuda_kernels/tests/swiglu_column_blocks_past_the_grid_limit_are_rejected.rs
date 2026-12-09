use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::swiglu_rows::SwigluRows;

#[test]
fn swiglu_column_blocks_past_the_grid_limit_are_rejected() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let allocation = kernels.device().allocate_memory(8).unwrap();
    let column_count = NonZeroU32::new((65_535 * 128 + 1) * 8).unwrap();
    let columns = TokenRowColumns {
        rows: *allocation,
        row_column_count: column_count,
        first_column: 0,
    };

    assert!(matches!(
        kernels.swiglu_rows(SwigluRows {
            gate: columns,
            up: columns,
            token_count: NonZeroU32::MIN,
            column_count,
            output_rows: *allocation,
        }),
        Err(CudaKernelsError::SwigluRowsColumnBlocksPastGridLimit {
            column_block_count: 65_536,
            ..
        })
    ));
}
