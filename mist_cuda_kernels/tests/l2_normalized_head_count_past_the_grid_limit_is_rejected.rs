use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::l2_normalize_heads::L2NormalizeHeads;
use mist_cuda_kernels::token_row_columns::TokenRowColumns;

#[test]
fn l2_normalized_head_count_past_the_grid_limit_is_rejected() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let allocation = kernels.device().allocate_memory(8).unwrap();

    assert!(matches!(
        kernels.l2_normalize_heads(L2NormalizeHeads {
            input_columns: TokenRowColumns {
                rows: *allocation,
                row_column_count: NonZeroU32::MIN,
                first_column: 0,
            },
            token_count: NonZeroU32::MIN,
            head_count: NonZeroU32::new(65_536).unwrap(),
            head_column_count: NonZeroU32::MIN,
            epsilon: 1e-6,
            scale: 1.0,
            output_heads: *allocation,
        }),
        Err(CudaKernelsError::L2NormalizeHeadsHeadCountPastGridLimit {
            head_count: 65_536,
            ..
        })
    ));
}
