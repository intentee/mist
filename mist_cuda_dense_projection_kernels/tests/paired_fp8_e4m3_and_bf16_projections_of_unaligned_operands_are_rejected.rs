use std::num::NonZeroU32;

use mist_cuda_dense_projection_kernels::dense_projection_kernel::DenseProjectionKernel;
use mist_cuda_dense_projection_kernels::dense_projection_kernels::DenseProjectionKernels;
use mist_cuda_dense_projection_kernels::dense_projection_kernels_error::DenseProjectionKernelsError;
use mist_cuda_dense_projection_kernels::fp8_e4m3_split_output_linear_rows::Fp8E4m3SplitOutputLinearRows;
use mist_cuda_dense_projection_kernels::fp8_e4m3_weight::Fp8E4m3Weight;
use mist_cuda_dense_projection_kernels::paired_bf16_projection::PairedBf16Projection;
use mist_cuda_dense_projection_kernels::paired_fp8_e4m3_and_bf16_projections::PairedFp8E4m3AndBf16Projections;
use mist_cuda_dense_projection_kernels::projection_output_segment::ProjectionOutputSegment;
use mist_cuda_dense_projection_kernels::projection_output_segments::ProjectionOutputSegments;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_quantized_activation_row_formats::fp8_e4m3_activation_rows_and_row_scales::Fp8E4m3ActivationRowsAndRowScales;

#[test]
fn paired_fp8_e4m3_and_bf16_projections_of_unaligned_operands_are_rejected() {
    let device = CudaDevice::open(0).unwrap();
    let kernels = DenseProjectionKernels::load(&device).unwrap();
    let allocation = device.allocate_memory(2).unwrap();
    let segment = ProjectionOutputSegment {
        output_column_count: NonZeroU32::MIN,
        output_rows: *allocation,
    };

    assert!(matches!(
        kernels.paired_fp8_e4m3_and_bf16_projections(
            &device,
            PairedFp8E4m3AndBf16Projections {
                fp8_e4m3: Fp8E4m3SplitOutputLinearRows {
                    input_rows: Fp8E4m3ActivationRowsAndRowScales {
                        code_rows: *allocation,
                        row_scales: *allocation,
                    },
                    weight: Fp8E4m3Weight {
                        code_rows: *allocation,
                        output_channel_scales: *allocation,
                    },
                    row_count: NonZeroU32::MIN,
                    input_column_count: NonZeroU32::MIN,
                    output_segments: ProjectionOutputSegments::Two([segment, segment]),
                },
                bf16: PairedBf16Projection {
                    input_rows: *allocation,
                    weight: *allocation,
                    output_column_count: NonZeroU32::MIN,
                    output_rows: *allocation,
                },
            }
        ),
        Err(DenseProjectionKernelsError::MmaOperandsNotVectorAligned {
            kernel: DenseProjectionKernel::PairedFp8E4m3AndBf16ProjectionsMmaShortTiles
        })
    ));
}
