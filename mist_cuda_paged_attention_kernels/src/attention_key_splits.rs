use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::constants::ATTENTION_TILING;
use crate::paged_attention_buffer_argument::PagedAttentionBufferArgument;
use crate::paged_attention_kernels_error::PagedAttentionKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AttentionKeySplits<TCount = NonZeroU32> {
    pub partial_weighted_values: CudaDeviceRegion,
    pub partial_score_maxima: CudaDeviceRegion,
    pub partial_weight_sums: CudaDeviceRegion,
    pub fold_counters: CudaDeviceRegion,
    pub token_key_split_offsets: CudaDeviceRegion,
    pub record_capacity: NonZeroU32,
    pub key_split_thread_blocks_per_token: TCount,
}

impl<TCount: CountExpression> AttentionKeySplits<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> AttentionKeySplits {
        let Self {
            partial_weighted_values,
            partial_score_maxima,
            partial_weight_sums,
            fold_counters,
            token_key_split_offsets,
            record_capacity,
            key_split_thread_blocks_per_token,
        } = self;

        AttentionKeySplits {
            partial_weighted_values,
            partial_score_maxima,
            partial_weight_sums,
            fold_counters,
            token_key_split_offsets,
            record_capacity,
            key_split_thread_blocks_per_token: key_split_thread_blocks_per_token.resolve(counts),
        }
    }
}

impl AttentionKeySplits {
    pub(crate) fn ensure_buffers(
        &self,
        token_count: NonZeroU32,
        query_head_count: NonZeroU32,
        key_value_head_count: NonZeroU32,
        head_dimension: NonZeroU32,
    ) -> Result<(), PagedAttentionKernelsError> {
        let &Self {
            partial_weighted_values,
            partial_score_maxima,
            partial_weight_sums,
            fold_counters,
            token_key_split_offsets,
            record_capacity,
            key_split_thread_blocks_per_token,
        } = self;
        let record_head_byte_count = checked_region_byte_count(
            &[record_capacity.get(), query_head_count.get()],
            size_of::<f32>(),
        );

        (key_split_thread_blocks_per_token <= record_capacity)
            .then_some(())
            .ok_or(
                PagedAttentionKernelsError::AttendHeadsKeySplitThreadBlocksPerTokenPastRecordCapacity {
                    key_split_thread_blocks_per_token,
                    record_capacity,
                },
            )
            .and_then(|()| {
                [
                    BufferArgumentRequiredBytes {
                        argument: PagedAttentionBufferArgument::AttendHeadsKeySplitPartialWeightedValues,
                        allocation: partial_weighted_values,
                        required_byte_count: checked_region_byte_count(
                            &[
                                record_capacity.get(),
                                query_head_count.get(),
                                head_dimension.get(),
                            ],
                            size_of::<f32>(),
                        ),
                    },
                    BufferArgumentRequiredBytes {
                        argument: PagedAttentionBufferArgument::AttendHeadsKeySplitPartialScoreMaxima,
                        allocation: partial_score_maxima,
                        required_byte_count: record_head_byte_count,
                    },
                    BufferArgumentRequiredBytes {
                        argument: PagedAttentionBufferArgument::AttendHeadsKeySplitPartialWeightSums,
                        allocation: partial_weight_sums,
                        required_byte_count: record_head_byte_count,
                    },
                    BufferArgumentRequiredBytes {
                        argument: PagedAttentionBufferArgument::AttendHeadsKeySplitFoldCounters,
                        allocation: fold_counters,
                        required_byte_count: checked_region_byte_count(
                            &[
                                token_count.get(),
                                key_value_head_count.get(),
                                ATTENTION_TILING.row_blocks_per_query_tile_and_key_value_head(
                                    1,
                                    query_head_count,
                                    key_value_head_count,
                                ),
                            ],
                            size_of::<u32>(),
                        ),
                    },
                    BufferArgumentRequiredBytes {
                        argument: PagedAttentionBufferArgument::AttendHeadsTokenKeySplitOffsets,
                        allocation: token_key_split_offsets,
                        required_byte_count: checked_region_byte_count(
                            &[token_count.get()],
                            size_of::<u32>(),
                        ),
                    },
                ]
                .into_iter()
                .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
                .map_err(PagedAttentionKernelsError::BufferArgumentRejected)
            })
    }
}

impl<TCount> WithoutBuffers for AttentionKeySplits<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            partial_weighted_values: self.partial_weighted_values.without_buffers(),
            partial_score_maxima: self.partial_score_maxima.without_buffers(),
            partial_weight_sums: self.partial_weight_sums.without_buffers(),
            fold_counters: self.fold_counters.without_buffers(),
            token_key_split_offsets: self.token_key_split_offsets.without_buffers(),
            ..self
        }
    }
}
