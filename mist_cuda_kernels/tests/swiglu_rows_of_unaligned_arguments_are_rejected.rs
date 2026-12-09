use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::kernel_buffer_argument::KernelBufferArgument;
use mist_cuda_kernels::swiglu_rows::SwigluRows;

#[test]
fn swiglu_rows_of_unaligned_arguments_are_rejected() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let allocation = kernels.device().allocate_memory(64).unwrap();
    let aligned_columns = TokenRowColumns {
        rows: *allocation,
        row_column_count: NonZeroU32::new(16).unwrap(),
        first_column: 0,
    };
    let columns_from_an_unaligned_first_column = TokenRowColumns {
        first_column: 1,
        ..aligned_columns
    };
    let rejected_argument =
        |gate: TokenRowColumns, up: TokenRowColumns, output_rows: CudaDeviceRegion| match kernels
            .swiglu_rows(SwigluRows {
                gate,
                up,
                token_count: NonZeroU32::MIN,
                column_count: NonZeroU32::new(8).unwrap(),
                output_rows,
            }) {
            Err(CudaKernelsError::SwigluRowsArgumentNotVectorAligned { argument }) => {
                Some(argument)
            }
            _ => None,
        };

    assert_eq!(
        [
            rejected_argument(
                columns_from_an_unaligned_first_column,
                aligned_columns,
                *allocation
            ),
            rejected_argument(
                aligned_columns,
                columns_from_an_unaligned_first_column,
                *allocation
            ),
            rejected_argument(
                aligned_columns,
                aligned_columns,
                allocation.sub_region(2, 32).unwrap()
            ),
        ],
        [
            Some(KernelBufferArgument::SwigluRowsGateRows),
            Some(KernelBufferArgument::SwigluRowsUpRows),
            Some(KernelBufferArgument::SwigluRowsOutputRows),
        ]
    );
}
