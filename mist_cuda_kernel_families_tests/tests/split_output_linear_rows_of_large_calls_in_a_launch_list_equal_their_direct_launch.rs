use std::num::NonZeroU32;

use mist_batch_dimension_expressions::forward_pass_count_expression::ForwardPassCountExpression;
use mist_batch_dimension_expressions::forward_pass_counts::ForwardPassCounts;
use mist_cuda_dense_projection_kernels::dense_projection_launch::DenseProjectionLaunch;
use mist_cuda_dense_projection_kernels::split_output_linear_rows::SplitOutputLinearRows;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::kernel_families_tests_error::KernelFamiliesTestsError;
use mist_cuda_kernel_families_tests::linear_rows_case::LinearRowsCase;
use mist_cuda_kernel_families_tests::output_segment_column_counts::OutputSegmentColumnCounts;
use mist_cuda_kernel_families_tests::split_output_linear_rows_case::SplitOutputLinearRowsCase;
use mist_cuda_launch_list::kernel_launch::KernelLaunch;
use mist_cuda_launch_list::launch_list_recorder::LaunchListRecorder;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;

#[test]
fn split_output_linear_rows_of_large_calls_in_a_launch_list_equal_their_direct_launch() {
    let segment_column_counts = OutputSegmentColumnCounts {
        column_counts: [1024, 512, 256, 256]
            .map(|width| NonZeroU32::new(width).unwrap())
            .to_vec(),
    };
    let case = SplitOutputLinearRowsCase {
        projection: LinearRowsCase::seeded(
            &Bf16Dtype,
            &Bf16Dtype,
            NonZeroU32::new(1024).unwrap(),
            NonZeroU32::new(2048).unwrap(),
            segment_column_counts.output_column_count().unwrap(),
        )
        .unwrap(),
        segment_column_counts,
    };
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };

    assert_eq!(
        case.split_output_rows_launched_by(case_device_memory, |split_output_linear_rows| {
            let counts = ForwardPassCounts {
                tokens: split_output_linear_rows.row_count,
                sequences: NonZeroU32::MIN,
                attention_query_tiles: NonZeroU32::MIN,
                attention_key_split_thread_blocks_per_token: NonZeroU32::MIN,
                delta_rule_chunks: NonZeroU32::MIN,
                convolution_token_chunks: NonZeroU32::MIN,
            };
            let mut launch_list_recorder = LaunchListRecorder::new(counts);

            launch_list_recorder
                .push(KernelLaunch::DenseProjection(Box::new(
                    DenseProjectionLaunch::SplitOutputLinearRows(SplitOutputLinearRows {
                        row_count: ForwardPassCountExpression::TokensMultipliedBy(NonZeroU32::MIN),
                        input_rows: split_output_linear_rows.input_rows,
                        weight: split_output_linear_rows.weight,
                        input_column_count: split_output_linear_rows.input_column_count,
                        output_segments: split_output_linear_rows.output_segments,
                    }),
                )))
                .and_then(|()| {
                    launch_list_recorder
                        .finish()
                        .launch_all_and_await(&kernels, counts)
                })
                .map_err(KernelFamiliesTestsError::LaunchListNotRun)
        })
        .unwrap(),
        case.split_output_rows(case_device_memory, &kernels)
            .unwrap()
    );
}
