use std::num::NonZeroU32;

use mist_batch_dimension_expressions::forward_pass_count_expression::ForwardPassCountExpression;
use mist_batch_dimension_expressions::forward_pass_counts::ForwardPassCounts;
use mist_cuda_dense_projection_kernels::dense_projection_launch::DenseProjectionLaunch;
use mist_cuda_dense_projection_kernels::nvfp4_linear_rows::Nvfp4LinearRows;
use mist_cuda_dense_projection_kernels::nvfp4_weight::Nvfp4Weight;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::nvfp4_linear_rows_case::Nvfp4LinearRowsCase;
use mist_cuda_launch_list::kernel_launch::KernelLaunch;
use mist_cuda_launch_list::launch_list_recorder::LaunchListRecorder;
use mist_dtype::dtype::Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;

#[test]
fn nvfp4_linear_rows_sharing_their_input_in_a_launch_list_equal_their_tensor_core_emulation() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let row_count = NonZeroU32::new(75).unwrap();
    let input_column_count = NonZeroU32::new(1280).unwrap();
    let first_case =
        Nvfp4LinearRowsCase::seeded(row_count, input_column_count, NonZeroU32::new(40).unwrap())
            .unwrap();
    let second_case = Nvfp4LinearRowsCase {
        token_rows: first_case.token_rows.clone(),
        ..Nvfp4LinearRowsCase::seeded(row_count, input_column_count, NonZeroU32::new(80).unwrap())
            .unwrap()
    };
    let shared_input = first_case
        .token_rows
        .kernel_quantized_rows(case_device_memory, &kernels)
        .unwrap();
    let counts = ForwardPassCounts {
        tokens: row_count,
        sequences: NonZeroU32::MIN,
        attention_query_tiles: NonZeroU32::MIN,
        attention_key_split_thread_blocks_per_token: NonZeroU32::MIN,
        delta_rule_chunks: NonZeroU32::MIN,
        convolution_token_chunks: NonZeroU32::MIN,
    };
    let mut launch_list_recorder = LaunchListRecorder::new(counts);
    let launched_allocations = [&first_case, &second_case].map(
        |Nvfp4LinearRowsCase {
             token_rows,
             weight,
             accumulator_scales,
             output_columns_per_accumulator_scale,
             output_column_count,
         }| {
            let packed_rows = case_device_memory.uploaded(&weight.packed_rows).unwrap();
            let block_scale_rows = case_device_memory
                .uploaded(&weight.block_scale_rows)
                .unwrap();
            let accumulator_scale_values = case_device_memory
                .uploaded(&F32Dtype.encode_from_f32(accumulator_scales))
                .unwrap();
            let output_rows = case_device_memory
                .allocated(
                    usize::try_from(row_count.get() * output_column_count.get()).unwrap()
                        * size_of::<u16>(),
                )
                .unwrap();

            launch_list_recorder
                .push(KernelLaunch::DenseProjection(Box::new(
                    DenseProjectionLaunch::Nvfp4LinearRows(Nvfp4LinearRows {
                        input_rows: shared_input.regions(),
                        weight: Nvfp4Weight {
                            packed_rows: *packed_rows,
                            block_scale_rows: *block_scale_rows,
                        },
                        accumulator_scales: *accumulator_scale_values,
                        output_columns_per_accumulator_scale: *output_columns_per_accumulator_scale,
                        row_count: ForwardPassCountExpression::TokensMultipliedBy(NonZeroU32::MIN),
                        input_row_bytes: token_rows.row_bytes,
                        output_column_count: *output_column_count,
                        output_rows: *output_rows,
                    }),
                )))
                .unwrap();

            [
                packed_rows,
                block_scale_rows,
                accumulator_scale_values,
                output_rows,
            ]
        },
    );

    launch_list_recorder
        .finish()
        .launch_all_and_await(&kernels, counts)
        .unwrap();

    assert_eq!(
        launched_allocations
            .iter()
            .map(|[.., output_rows]| case_device_memory.downloaded_bytes(output_rows).unwrap())
            .collect::<Vec<Vec<u8>>>(),
        [&first_case, &second_case]
            .map(|case| case.tensor_core_output_bytes().unwrap())
            .to_vec()
    );
}
