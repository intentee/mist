use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::l2_normalize_rows::L2NormalizeRows;
use mist_cuda_kernels::token_row_columns::TokenRowColumns;

#[test]
fn l2_normalized_rows_per_token_past_the_grid_limit_are_rejected() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let allocation = kernels.device().allocate_memory(8).unwrap();

    assert!(matches!(
        kernels.l2_normalize_rows(L2NormalizeRows {
            input_columns: TokenRowColumns {
                rows: *allocation,
                row_column_count: NonZeroU32::MIN,
                first_column: 0,
            },
            token_count: NonZeroU32::MIN,
            rows_per_token: NonZeroU32::new(65_536).unwrap(),
            column_count: NonZeroU32::MIN,
            epsilon: 1e-6,
            scale: 1.0,
            output_rows: *allocation,
        }),
        Err(CudaKernelsError::L2NormalizeRowsRowsPerTokenPastGridLimit {
            rows_per_token: 65_536,
            ..
        })
    ));
}
