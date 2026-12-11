use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::constants::QSA_MAX_GROUP_BUDGET;
use crate::constants::QSA_MAX_INDEX_HEAD_DIM;
use crate::constants::QSA_MAX_INDEX_HEADS;
use crate::qwen4_sparse_attention_buffer_argument::Qwen4SparseAttentionBufferArgument;
use crate::qwen4_sparse_attention_kernels_error::Qwen4SparseAttentionKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct QsaScoreAndSelectGroups {
    pub indexed_queries: CudaDeviceRegion,
    pub compressed_key_pages: CudaDeviceRegion,
    pub page_tables: CudaDeviceRegion,
    pub token_page_table_offsets: CudaDeviceRegion,
    pub token_positions: CudaDeviceRegion,
    pub index_n_heads: NonZeroU32,
    pub index_head_dim: NonZeroU32,
    pub compress_ratio: NonZeroU32,
    pub group_budget: NonZeroU32,
    pub groups_per_page: NonZeroU32,
    pub page_count: NonZeroU32,
    pub token_count: NonZeroU32,
    pub selected_group_counts: CudaDeviceRegion,
    pub selected_group_indices: CudaDeviceRegion,
}

impl QsaScoreAndSelectGroups {
    pub(crate) fn validate(&self) -> Result<(), Qwen4SparseAttentionKernelsError> {
        let &Self {
            indexed_queries,
            compressed_key_pages,
            page_tables,
            token_page_table_offsets,
            token_positions,
            index_n_heads,
            index_head_dim,
            group_budget,
            groups_per_page,
            page_count,
            token_count,
            selected_group_counts,
            selected_group_indices,
            ..
        } = self;

        if index_n_heads.get() > QSA_MAX_INDEX_HEADS
            || index_head_dim.get() > QSA_MAX_INDEX_HEAD_DIM
            || group_budget.get() > QSA_MAX_GROUP_BUDGET
        {
            return Err(Qwen4SparseAttentionKernelsError::GeometryUnsupported {
                reason: "invalid indexer group selection geometry",
            });
        }

        let token_u32_bytes = checked_region_byte_count(&[token_count.get()], size_of::<u32>());

        [
            BufferArgumentRequiredBytes {
                argument: Qwen4SparseAttentionBufferArgument::IndexedQueries,
                allocation: indexed_queries,
                required_byte_count: checked_region_byte_count(
                    &[token_count.get(), index_n_heads.get(), index_head_dim.get()],
                    size_of::<u16>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4SparseAttentionBufferArgument::CompressedKeyPages,
                allocation: compressed_key_pages,
                required_byte_count: checked_region_byte_count(
                    &[
                        page_count.get(),
                        groups_per_page.get(),
                        index_head_dim.get(),
                    ],
                    size_of::<u16>(),
                ),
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
                argument: Qwen4SparseAttentionBufferArgument::SelectedGroupCounts,
                allocation: selected_group_counts,
                required_byte_count: token_u32_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4SparseAttentionBufferArgument::SelectedGroupIndices,
                allocation: selected_group_indices,
                required_byte_count: checked_region_byte_count(
                    &[token_count.get(), group_budget.get()],
                    size_of::<u32>(),
                ),
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(Qwen4SparseAttentionKernelsError::BufferArgumentRejected)
    }
}
