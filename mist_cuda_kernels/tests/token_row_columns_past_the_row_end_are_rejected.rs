use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::kernel_buffer_argument::KernelBufferArgument;
use mist_cuda_kernels::l2_normalize_heads::L2NormalizeHeads;
use mist_cuda_kernels::token_row_columns::TokenRowColumns;

#[test]
fn token_row_columns_past_the_row_end_are_rejected() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let allocation = kernels.device().allocate_memory(1_024).unwrap();

    assert!(matches!(
        kernels.l2_normalize_heads(L2NormalizeHeads {
            input_columns: TokenRowColumns {
                rows: *allocation,
                row_column_count: NonZeroU32::new(256).unwrap(),
                first_column: 160,
            },
            token_count: NonZeroU32::MIN,
            head_count: NonZeroU32::MIN,
            head_column_count: NonZeroU32::new(128).unwrap(),
            epsilon: 1e-6,
            scale: 1.0,
            output_heads: *allocation,
        }),
        Err(CudaKernelsError::TokenRowColumnsPastRowEnd {
            argument: KernelBufferArgument::L2NormalizeHeadsInputRows,
            first_column: 160,
            column_count: 128,
            ..
        })
    ));
}
