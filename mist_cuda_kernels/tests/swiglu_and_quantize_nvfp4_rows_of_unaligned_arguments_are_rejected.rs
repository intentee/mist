use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::kernel_buffer_argument::KernelBufferArgument;
use mist_cuda_kernels::swiglu_and_quantize_nvfp4_rows::SwigluAndQuantizeNvfp4Rows;
use mist_cuda_quantized_activation_row_formats::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

#[test]
fn swiglu_and_quantize_nvfp4_rows_of_unaligned_arguments_are_rejected() {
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
    let aligned_quantized_rows = Nvfp4ActivationRowsAndBlockScales {
        packed_code_rows: *allocation,
        block_scale_rows: *allocation,
    };
    let rejected_argument =
        |gate: TokenRowColumns,
         up: TokenRowColumns,
         quantized_rows: Nvfp4ActivationRowsAndBlockScales| {
            match kernels.swiglu_and_quantize_nvfp4_rows(SwigluAndQuantizeNvfp4Rows {
                gate,
                up,
                token_count: NonZeroU32::MIN,
                row_bytes: Nvfp4RowBytes::of_input_columns(NonZeroU32::new(16).unwrap()).unwrap(),
                input_global_scale: *allocation,
                quantized_rows,
            }) {
                Err(CudaKernelsError::SwigluAndQuantizeNvfp4RowsArgumentNotVectorAligned {
                    argument,
                }) => Some(argument),
                _ => None,
            }
        };

    assert_eq!(
        [
            rejected_argument(
                columns_from_an_unaligned_first_column,
                aligned_columns,
                aligned_quantized_rows
            ),
            rejected_argument(
                aligned_columns,
                columns_from_an_unaligned_first_column,
                aligned_quantized_rows
            ),
            rejected_argument(
                aligned_columns,
                aligned_columns,
                Nvfp4ActivationRowsAndBlockScales {
                    packed_code_rows: allocation.sub_region(8, 8).unwrap(),
                    ..aligned_quantized_rows
                }
            ),
        ],
        [
            Some(KernelBufferArgument::SwigluAndQuantizeNvfp4RowsGateRows),
            Some(KernelBufferArgument::SwigluAndQuantizeNvfp4RowsUpRows),
            Some(KernelBufferArgument::SwigluAndQuantizeNvfp4RowsPackedCodeRows),
        ]
    );
}
