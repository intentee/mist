use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::forward_pass_count_expression::ForwardPassCountExpression;
use mist_cuda_kernels::forward_pass_counts::ForwardPassCounts;
use mist_cuda_kernels::kernel_launch_list_builder::KernelLaunchListBuilder;

#[test]
fn forward_pass_attention_key_split_thread_blocks_per_token_exceeding_the_step_capacity_are_rejected()
 {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let kernel_launch_list =
        KernelLaunchListBuilder::<ForwardPassCountExpression>::new(ForwardPassCounts {
            tokens: NonZeroU32::new(4).unwrap(),
            sequences: NonZeroU32::new(2).unwrap(),
            attention_query_tiles: NonZeroU32::new(2).unwrap(),
            attention_key_split_thread_blocks_per_token: NonZeroU32::new(2).unwrap(),
            delta_rule_chunks: NonZeroU32::MIN,
            convolution_token_chunks: NonZeroU32::MIN,
        })
        .finish();

    assert!(matches!(
        kernel_launch_list.launch_all_and_await(
            &kernels,
            ForwardPassCounts {
                tokens: NonZeroU32::new(4).unwrap(),
                sequences: NonZeroU32::new(2).unwrap(),
                attention_query_tiles: NonZeroU32::new(2).unwrap(),
                attention_key_split_thread_blocks_per_token: NonZeroU32::new(3).unwrap(),
                delta_rule_chunks: NonZeroU32::MIN,
                convolution_token_chunks: NonZeroU32::MIN,
            },
        ),
        Err(
            CudaKernelsError::ForwardPassAttentionKeySplitThreadBlocksPerTokenExceedStepCapacity { .. }
        )
    ));
}
