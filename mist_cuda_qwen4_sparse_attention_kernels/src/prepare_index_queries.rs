use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::constants::QWEN4_SPARSE_ATTENTION_MAX_INDEXER_HEAD_DIM;
use crate::constants::QWEN4_SPARSE_ATTENTION_MAX_INDEXER_QUERY_HEAD_COUNT;
use crate::qwen4_sparse_attention_buffer_argument::Qwen4SparseAttentionBufferArgument;
use crate::qwen4_sparse_attention_kernels_error::Qwen4SparseAttentionKernelsError;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrepareIndexQueries {
    pub index_qk_rows: CudaDeviceRegion,
    pub query_norm_weight: CudaDeviceRegion,
    pub rotary_inv_freq: CudaDeviceRegion,
    pub token_positions: CudaDeviceRegion,
    pub epsilon: f64,
    pub indexer_query_head_count: NonZeroU32,
    pub indexer_head_dim: NonZeroU32,
    pub rotary_dim: NonZeroU32,
    pub token_count: NonZeroU32,
    pub prepared_indexer_queries: CudaDeviceRegion,
}

impl PrepareIndexQueries {
    pub(crate) fn validate(&self) -> Result<u32, Qwen4SparseAttentionKernelsError> {
        let &Self {
            index_qk_rows,
            query_norm_weight,
            rotary_inv_freq,
            token_positions,
            indexer_query_head_count,
            indexer_head_dim,
            rotary_dim,
            token_count,
            prepared_indexer_queries,
            ..
        } = self;

        if indexer_query_head_count.get() > QWEN4_SPARSE_ATTENTION_MAX_INDEXER_QUERY_HEAD_COUNT
            || indexer_head_dim.get() > QWEN4_SPARSE_ATTENTION_MAX_INDEXER_HEAD_DIM
            || rotary_dim.get() > indexer_head_dim.get()
            || !rotary_dim.get().is_multiple_of(2)
        {
            return Err(Qwen4SparseAttentionKernelsError::GeometryUnsupported {
                reason: "invalid indexer query head or rotary dimension",
            });
        }

        let total_heads = token_count
            .get()
            .checked_mul(indexer_query_head_count.get())
            .ok_or(Qwen4SparseAttentionKernelsError::GeometryUnsupported {
                reason: "indexer query grid count overflow",
            })?;
        let qk_heads = indexer_query_head_count.get().saturating_add(1);

        [
            BufferArgumentRequiredBytes {
                argument: Qwen4SparseAttentionBufferArgument::IndexQkRows,
                allocation: index_qk_rows,
                required_byte_count: checked_region_byte_count(
                    &[token_count.get(), qk_heads, indexer_head_dim.get()],
                    size_of::<u16>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4SparseAttentionBufferArgument::IndexerQueryNormWeight,
                allocation: query_norm_weight,
                required_byte_count: checked_region_byte_count(
                    &[indexer_head_dim.get()],
                    size_of::<u16>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4SparseAttentionBufferArgument::RotaryInvFreq,
                allocation: rotary_inv_freq,
                required_byte_count: checked_region_byte_count(
                    &[rotary_dim.get() >> 1],
                    size_of::<f32>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4SparseAttentionBufferArgument::TokenPositions,
                allocation: token_positions,
                required_byte_count: checked_region_byte_count(
                    &[token_count.get()],
                    size_of::<u32>(),
                ),
            },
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
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(Qwen4SparseAttentionKernelsError::BufferArgumentRejected)
        .map(|()| total_heads)
    }
}
