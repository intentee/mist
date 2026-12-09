use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;
use mist_cuda_quantized_activation_row_formats::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;
use mist_cuda_routed_experts_kernels::expert_routing::ExpertRouting;
use mist_cuda_routed_experts_kernels::expert_tiles::ExpertTiles;
use mist_cuda_routed_experts_kernels::routed_experts_buffer_argument::RoutedExpertsBufferArgument;
use mist_cuda_routed_experts_kernels::routed_experts_kernels::RoutedExpertsKernels;
use mist_cuda_routed_experts_kernels::routed_experts_kernels_error::RoutedExpertsKernelsError;
use mist_cuda_routed_experts_kernels::swiglu_and_quantize_nvfp4_grouped_rows::SwigluAndQuantizeNvfp4GroupedRows;
use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

#[test]
fn swiglu_and_quantize_nvfp4_grouped_rows_of_unaligned_arguments_are_rejected() {
    let device = CudaDevice::open(0).unwrap();
    let kernels = RoutedExpertsKernels::load(&device).unwrap();
    let allocation = device.allocate_memory(64).unwrap();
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
            match kernels.swiglu_and_quantize_nvfp4_grouped_rows(&device, SwigluAndQuantizeNvfp4GroupedRows {
                    gate,
                    up,
                    row_bytes: Nvfp4RowBytes::of_input_columns(NonZeroU32::new(16).unwrap())
                        .unwrap(),
                    expert_down_input_global_scales: *allocation,
                    routing: ExpertRouting {
                        expert_count: NonZeroU32::MIN,
                        experts_per_token: NonZeroU32::MIN,
                    },
                    expert_tiles: ExpertTiles {
                        experts: *allocation,
                        first_rows: *allocation,
                        row_counts: *allocation,
                        count: *allocation,
                    },
                    assignment_count: NonZeroU32::MIN,
                    quantized_rows,
                },
            ) {
                Err(
                    RoutedExpertsKernelsError::SwigluAndQuantizeNvfp4GroupedRowsArgumentNotVectorAligned {
                        argument,
                    },
                ) => Some(argument),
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
            Some(RoutedExpertsBufferArgument::SwigluAndQuantizeNvfp4GroupedRowsGateRows),
            Some(RoutedExpertsBufferArgument::SwigluAndQuantizeNvfp4GroupedRowsUpRows),
            Some(RoutedExpertsBufferArgument::SwigluAndQuantizeNvfp4GroupedRowsPackedCodeRows),
        ]
    );
}
