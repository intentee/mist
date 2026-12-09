use std::num::NonZeroU32;

use mist_batch_dimension_expressions::forward_pass_count_expression::ForwardPassCountExpression;
use mist_batch_dimension_expressions::forward_pass_counts::ForwardPassCounts;
use mist_cuda_dense_projection_kernels::dense_projection_launch::DenseProjectionLaunch;
use mist_cuda_dense_projection_kernels::linear_rows::LinearRows;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::kernel_families_tests_error::KernelFamiliesTestsError;
use mist_cuda_kernel_families_tests::linear_rows_case::LinearRowsCase;
use mist_cuda_launch_list::kernel_launch::KernelLaunch;
use mist_cuda_launch_list::launch_list_recorder::LaunchListRecorder;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;

#[test]
fn linear_rows_of_large_calls_in_a_launch_list_equal_their_direct_launch() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let case = LinearRowsCase::seeded(
        &Bf16Dtype,
        &Bf16Dtype,
        NonZeroU32::new(1024).unwrap(),
        NonZeroU32::new(2048).unwrap(),
        NonZeroU32::new(2048).unwrap(),
    )
    .unwrap();

    assert_eq!(
        case.kernel_output_bytes(case_device_memory, &Bf16Dtype, |linear_rows| {
            let counts = ForwardPassCounts {
                tokens: linear_rows.row_count,
                sequences: NonZeroU32::MIN,
                attention_query_tiles: NonZeroU32::MIN,
                attention_key_split_thread_blocks_per_token: NonZeroU32::MIN,
                delta_rule_chunks: NonZeroU32::MIN,
                convolution_token_chunks: NonZeroU32::MIN,
            };
            let mut launch_list_recorder = LaunchListRecorder::new(counts);

            launch_list_recorder
                .push(KernelLaunch::DenseProjection(Box::new(
                    DenseProjectionLaunch::LinearRows(LinearRows {
                        row_count: ForwardPassCountExpression::TokensMultipliedBy(NonZeroU32::MIN),
                        input_rows: linear_rows.input_rows,
                        weight: linear_rows.weight,
                        input_column_count: linear_rows.input_column_count,
                        output_column_count: linear_rows.output_column_count,
                        output_rows: linear_rows.output_rows,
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
        case.kernel_output_bytes(case_device_memory, &Bf16Dtype, |linear_rows| {
            kernels
                .dense_projection()
                .linear_rows(kernels.device(), linear_rows)
                .map_err(KernelFamiliesTestsError::DenseProjectionKernelNotRun)
        })
        .unwrap()
    );
}
