use std::num::NonZeroU32;

use mist_batch_dimension_expressions::forward_pass_count_expression::ForwardPassCountExpression;
use mist_batch_dimension_expressions::forward_pass_counts::ForwardPassCounts;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_buffer_argument::EmbeddingLookupBufferArgument;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_kernels_error::EmbeddingLookupKernelsError;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_launch::EmbeddingLookupLaunch;
use mist_cuda_embedding_lookup_kernels::gather_embedding_rows::GatherEmbeddingRows;
use mist_cuda_kernel_buffer_argument_checks::kernel_buffer_argument_check_error::KernelBufferArgumentCheckError;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::kernel_launch::KernelLaunch;
use mist_cuda_kernels::kernel_launch_list_builder::KernelLaunchListBuilder;

#[test]
fn kernel_launch_whose_buffers_cannot_hold_the_step_capacity_is_rejected() {
    let mut launch_list_builder = KernelLaunchListBuilder::new(ForwardPassCounts {
        tokens: NonZeroU32::new(3).unwrap(),
        sequences: NonZeroU32::MIN,
        attention_query_tiles: NonZeroU32::new(3).unwrap(),
        attention_key_split_thread_blocks_per_token: NonZeroU32::MIN,
        delta_rule_chunks: NonZeroU32::MIN,
        convolution_token_chunks: NonZeroU32::MIN,
    });

    assert!(matches!(
        launch_list_builder.push(KernelLaunch::EmbeddingLookup(
            EmbeddingLookupLaunch::GatherEmbeddingRows(GatherEmbeddingRows {
                embedding_rows: CudaDeviceRegion {
                    device_pointer: 0,
                    byte_count: 24,
                },
                embedding_row_count: ForwardPassCountExpression::Fixed(NonZeroU32::new(4).unwrap()),
                column_count: NonZeroU32::new(3).unwrap(),
                token_ids: CudaDeviceRegion {
                    device_pointer: 0,
                    byte_count: 12,
                },
                token_count: ForwardPassCountExpression::TokensMultipliedBy(NonZeroU32::MIN),
                gathered_rows: CudaDeviceRegion {
                    device_pointer: 0,
                    byte_count: 17,
                },
            })
        )),
        Err(
            CudaKernelsError::EmbeddingLookupLaunchInvalidAtStepCapacity(
                EmbeddingLookupKernelsError::BufferArgumentRejected(
                    KernelBufferArgumentCheckError::BufferTooSmall {
                        argument: EmbeddingLookupBufferArgument::GatherEmbeddingRowsGatheredRows,
                        required_byte_count: 18,
                        allocation_byte_count: 17
                    }
                )
            )
        )
    ));
}
