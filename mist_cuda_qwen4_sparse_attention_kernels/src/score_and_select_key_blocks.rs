use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::checked_strided_bf16_pages_bytes::checked_strided_bf16_pages_bytes;
use crate::constants::QWEN4_SPARSE_ATTENTION_MAX_INDEXER_HEAD_DIM;
use crate::constants::QWEN4_SPARSE_ATTENTION_MAX_INDEXER_QUERY_HEAD_COUNT;
use crate::constants::QWEN4_SPARSE_ATTENTION_MAX_KEY_BLOCK_BUDGET;
use crate::qwen4_sparse_attention_buffer_argument::Qwen4SparseAttentionBufferArgument;
use crate::qwen4_sparse_attention_kernels_error::Qwen4SparseAttentionKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScoreAndSelectKeyBlocks {
    pub prepared_indexer_queries: CudaDeviceRegion,
    pub compressed_key_pages: CudaDeviceRegion,
    pub page_tables: CudaDeviceRegion,
    pub token_page_table_offsets: CudaDeviceRegion,
    pub token_positions: CudaDeviceRegion,
    pub indexer_query_head_count: NonZeroU32,
    pub indexer_head_dim: NonZeroU32,
    pub compress_ratio: NonZeroU32,
    pub key_block_budget: NonZeroU32,
    pub key_blocks_per_page: NonZeroU32,
    pub compressed_key_page_stride_elements: NonZeroU32,
    pub page_count: NonZeroU32,
    pub token_count: NonZeroU32,
    pub selected_key_block_counts: CudaDeviceRegion,
    pub selected_key_block_indices: CudaDeviceRegion,
    pub kv_position_offset: u32,
}

impl ScoreAndSelectKeyBlocks {
    pub(crate) fn validate(&self) -> Result<(), Qwen4SparseAttentionKernelsError> {
        let &Self {
            prepared_indexer_queries,
            compressed_key_pages,
            page_tables,
            token_page_table_offsets,
            token_positions,
            indexer_query_head_count,
            indexer_head_dim,
            key_block_budget,
            key_blocks_per_page,
            compressed_key_page_stride_elements,
            page_count,
            token_count,
            selected_key_block_counts,
            selected_key_block_indices,
            ..
        } = self;

        if indexer_query_head_count.get() > QWEN4_SPARSE_ATTENTION_MAX_INDEXER_QUERY_HEAD_COUNT
            || indexer_head_dim.get() > QWEN4_SPARSE_ATTENTION_MAX_INDEXER_HEAD_DIM
            || key_block_budget.get() > QWEN4_SPARSE_ATTENTION_MAX_KEY_BLOCK_BUDGET
        {
            return Err(Qwen4SparseAttentionKernelsError::GeometryUnsupported {
                reason: "invalid indexer key-block selection geometry",
            });
        }

        let token_u32_bytes = checked_region_byte_count(&[token_count.get()], size_of::<u32>());

        [
            BufferArgumentRequiredBytes {
                argument: Qwen4SparseAttentionBufferArgument::PreparedIndexerQueries,
                allocation: prepared_indexer_queries,
                required_byte_count: checked_region_byte_count(
                    &[
                        token_count.get(),
                        indexer_query_head_count.get(),
                        indexer_head_dim.get(),
                    ],
                    size_of::<u16>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4SparseAttentionBufferArgument::CompressedKeyPages,
                allocation: compressed_key_pages,
                required_byte_count: key_blocks_per_page
                    .get()
                    .checked_mul(indexer_head_dim.get())
                    .and_then(|page_elements| {
                        checked_strided_bf16_pages_bytes(
                            page_count,
                            compressed_key_page_stride_elements,
                            page_elements,
                        )
                    }),
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4SparseAttentionBufferArgument::PageTables,
                allocation: page_tables,
                required_byte_count: checked_region_byte_count(&[1], size_of::<u32>()),
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4SparseAttentionBufferArgument::TokenPageTableOffsets,
                allocation: token_page_table_offsets,
                required_byte_count: token_u32_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4SparseAttentionBufferArgument::TokenPositions,
                allocation: token_positions,
                required_byte_count: token_u32_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4SparseAttentionBufferArgument::SelectedKeyBlockCounts,
                allocation: selected_key_block_counts,
                required_byte_count: token_u32_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4SparseAttentionBufferArgument::SelectedKeyBlockIndices,
                allocation: selected_key_block_indices,
                required_byte_count: checked_region_byte_count(
                    &[token_count.get(), key_block_budget.get()],
                    size_of::<u32>(),
                ),
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(Qwen4SparseAttentionKernelsError::BufferArgumentRejected)
    }
}
