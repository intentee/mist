use std::num::NonZeroU32;

use mist_batch_dimension_expressions::batch_dimension::BatchDimension;
use mist_batch_dimension_expressions::batch_dimension_expressions_error::BatchDimensionExpressionsError;
use mist_batch_dimension_expressions::forward_pass_count_expression::ForwardPassCountExpression;
use mist_batch_dimension_expressions::forward_pass_counts::ForwardPassCounts;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::kernel_launch_list_builder::KernelLaunchListBuilder;

#[test]
fn a_round_whose_tokens_exceed_the_step_capacity_is_rejected_by_the_launch_list() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let kernel_launch_list =
        KernelLaunchListBuilder::<ForwardPassCountExpression>::new(ForwardPassCounts {
            tokens: NonZeroU32::new(4).unwrap(),
            sequences: NonZeroU32::new(2).unwrap(),
            attention_query_tiles: NonZeroU32::new(4).unwrap(),
            attention_key_split_thread_blocks_per_token: NonZeroU32::MIN,
            delta_rule_chunks: NonZeroU32::MIN,
            convolution_token_chunks: NonZeroU32::MIN,
        })
        .finish();

    assert!(matches!(
        kernel_launch_list.launch_all_and_await(
            &kernels,
            ForwardPassCounts {
                tokens: NonZeroU32::new(5).unwrap(),
                sequences: NonZeroU32::new(2).unwrap(),
                attention_query_tiles: NonZeroU32::new(4).unwrap(),
                attention_key_split_thread_blocks_per_token: NonZeroU32::MIN,
                delta_rule_chunks: NonZeroU32::MIN,
                convolution_token_chunks: NonZeroU32::MIN,
            },
        ),
        Err(CudaKernelsError::RoundCountsAboveStepCapacity(
            BatchDimensionExpressionsError::CountAboveCapacity {
                dimension: BatchDimension::ForwardPassTokens,
                ..
            }
        ))
    ));
}
