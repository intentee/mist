use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;
use mist_cuda_swiglu_kernels::swiglu_kernels::SwigluKernels;
use mist_cuda_swiglu_kernels::swiglu_kernels_error::SwigluKernelsError;
use mist_cuda_swiglu_kernels::swiglu_rows::SwigluRows;

#[test]
fn swiglu_rows_whose_column_count_is_not_whole_vectors_are_rejected() {
    let device = CudaDevice::open(0).unwrap();
    let kernels = SwigluKernels::load(&device).unwrap();
    let allocation = device.allocate_memory(64).unwrap();
    let columns = TokenRowColumns {
        rows: *allocation,
        row_column_count: NonZeroU32::new(16).unwrap(),
        first_column: 0,
    };

    assert!(matches!(
        kernels.swiglu_rows(
            &device,
            SwigluRows {
                gate: columns,
                up: columns,
                token_count: NonZeroU32::MIN,
                column_count: NonZeroU32::new(12).unwrap(),
                output_rows: *allocation,
            }
        ),
        Err(SwigluKernelsError::SwigluRowsColumnCountNotWholeVectors {
            column_count: 12,
            columns_per_vector: 8,
        })
    ));
}
