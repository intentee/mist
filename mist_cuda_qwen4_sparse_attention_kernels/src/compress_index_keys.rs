use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::checked_strided_bf16_pages_bytes::checked_strided_bf16_pages_bytes;
use crate::constants::QWEN4_SPARSE_ATTENTION_MAX_COMPRESS_RATIO;
use crate::constants::QWEN4_SPARSE_ATTENTION_MAX_INDEXER_HEAD_DIM;
use crate::constants::QWEN4_SPARSE_ATTENTION_MAX_INDEXER_QUERY_HEAD_COUNT;
use crate::qwen4_sparse_attention_buffer_argument::Qwen4SparseAttentionBufferArgument;
use crate::qwen4_sparse_attention_kernels_error::Qwen4SparseAttentionKernelsError;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompressIndexKeys {
    pub index_qk_rows: CudaDeviceRegion,
    pub key_norm_weight: CudaDeviceRegion,
    pub rotary_inv_freq: CudaDeviceRegion,
    pub epsilon: f64,
    pub compression_tail_states: CudaDeviceRegion,
    pub compressed_key_pages: CudaDeviceRegion,
    pub page_tables: CudaDeviceRegion,
    pub sequence_slots: CudaDeviceRegion,
    pub sequence_page_table_offsets: CudaDeviceRegion,
    pub sequence_token_starts: CudaDeviceRegion,
    pub sequence_token_counts: CudaDeviceRegion,
    pub sequence_past_lengths: CudaDeviceRegion,
    pub indexer_query_head_count: NonZeroU32,
    pub indexer_head_dim: NonZeroU32,
    pub rotary_dim: NonZeroU32,
    pub compress_ratio: NonZeroU32,
    pub key_blocks_per_page: NonZeroU32,
    pub compressed_key_page_stride_elements: NonZeroU32,
    pub page_count: NonZeroU32,
    pub slot_count: NonZeroU32,
    pub sequence_count: NonZeroU32,
    pub total_token_count: NonZeroU32,
    pub defer_tail_update: bool,
    pub kv_position_offset: u32,
}

impl CompressIndexKeys {
    pub(crate) fn validate(&self) -> Result<(), Qwen4SparseAttentionKernelsError> {
        if self.indexer_query_head_count.get() > QWEN4_SPARSE_ATTENTION_MAX_INDEXER_QUERY_HEAD_COUNT
            || self.indexer_head_dim.get() > QWEN4_SPARSE_ATTENTION_MAX_INDEXER_HEAD_DIM
            || self.rotary_dim.get() > self.indexer_head_dim.get()
            || !self.rotary_dim.get().is_multiple_of(2)
            || self.compress_ratio.get() < 2
            || self.compress_ratio.get() > QWEN4_SPARSE_ATTENTION_MAX_COMPRESS_RATIO
        {
            return Err(Qwen4SparseAttentionKernelsError::GeometryUnsupported {
                reason: "invalid indexer key compression geometry",
            });
        }

        self.buffer_checks()
            .into_iter()
            .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
            .map_err(Qwen4SparseAttentionKernelsError::BufferArgumentRejected)
    }

    fn buffer_checks(
        &self,
    ) -> [BufferArgumentRequiredBytes<Qwen4SparseAttentionBufferArgument>; 11] {
        let qk_heads = self.indexer_query_head_count.get().saturating_add(1);
        let tail_len = self.compress_ratio.get().saturating_sub(1);
        let sequence_meta =
            checked_region_byte_count(&[self.sequence_count.get()], size_of::<u32>());
        let compressed_pages_bytes = self
            .key_blocks_per_page
            .get()
            .checked_mul(self.indexer_head_dim.get())
            .and_then(|page_elements| {
                checked_strided_bf16_pages_bytes(
                    self.page_count,
                    self.compressed_key_page_stride_elements,
                    page_elements,
                )
            });
        let check = |argument, allocation, required_byte_count| BufferArgumentRequiredBytes {
            argument,
            allocation,
            required_byte_count,
        };
        [
            check(
                Qwen4SparseAttentionBufferArgument::IndexQkRows,
                self.index_qk_rows,
                checked_region_byte_count(
                    &[
                        self.total_token_count.get(),
                        qk_heads,
                        self.indexer_head_dim.get(),
                    ],
                    size_of::<u16>(),
                ),
            ),
            check(
                Qwen4SparseAttentionBufferArgument::IndexerKeyNormWeight,
                self.key_norm_weight,
                checked_region_byte_count(&[self.indexer_head_dim.get()], size_of::<u16>()),
            ),
            check(
                Qwen4SparseAttentionBufferArgument::RotaryInvFreq,
                self.rotary_inv_freq,
                checked_region_byte_count(&[self.rotary_dim.get() >> 1], size_of::<f32>()),
            ),
            check(
                Qwen4SparseAttentionBufferArgument::CompressionTailStates,
                self.compression_tail_states,
                checked_region_byte_count(
                    &[self.slot_count.get(), tail_len, self.indexer_head_dim.get()],
                    size_of::<u16>(),
                ),
            ),
            check(
                Qwen4SparseAttentionBufferArgument::CompressedKeyPages,
                self.compressed_key_pages,
                compressed_pages_bytes,
            ),
            check(
                Qwen4SparseAttentionBufferArgument::PageTables,
                self.page_tables,
                checked_region_byte_count(&[1], size_of::<u32>()),
            ),
            check(
                Qwen4SparseAttentionBufferArgument::SequenceSlots,
                self.sequence_slots,
                sequence_meta,
            ),
            check(
                Qwen4SparseAttentionBufferArgument::SequencePageTableOffsets,
                self.sequence_page_table_offsets,
                sequence_meta,
            ),
            check(
                Qwen4SparseAttentionBufferArgument::SequenceTokenStarts,
                self.sequence_token_starts,
                sequence_meta,
            ),
            check(
                Qwen4SparseAttentionBufferArgument::SequenceTokenCounts,
                self.sequence_token_counts,
                sequence_meta,
            ),
            check(
                Qwen4SparseAttentionBufferArgument::SequencePastLengths,
                self.sequence_past_lengths,
                sequence_meta,
            ),
        ]
    }
}
