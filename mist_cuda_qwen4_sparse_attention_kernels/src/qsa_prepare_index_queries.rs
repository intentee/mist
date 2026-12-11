use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::constants::QSA_MAX_INDEX_HEAD_DIM;
use crate::constants::QSA_MAX_INDEX_HEADS;
use crate::qwen4_sparse_attention_buffer_argument::Qwen4SparseAttentionBufferArgument;
use crate::qwen4_sparse_attention_kernels_error::Qwen4SparseAttentionKernelsError;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QsaPrepareIndexQueries {
    pub index_qk_rows: CudaDeviceRegion,
    pub q_norm_weight: CudaDeviceRegion,
    pub rotary_inv_freq: CudaDeviceRegion,
    pub token_positions: CudaDeviceRegion,
    pub epsilon: f64,
    pub index_n_heads: NonZeroU32,
    pub index_head_dim: NonZeroU32,
    pub rotary_dim: NonZeroU32,
    pub token_count: NonZeroU32,
    pub indexed_queries: CudaDeviceRegion,
}

impl QsaPrepareIndexQueries {
    pub(crate) fn validate(&self) -> Result<u32, Qwen4SparseAttentionKernelsError> {
        let &Self {
            index_qk_rows,
            q_norm_weight,
            rotary_inv_freq,
            token_positions,
            index_n_heads,
            index_head_dim,
            rotary_dim,
            token_count,
            indexed_queries,
            ..
        } = self;

        if index_n_heads.get() > QSA_MAX_INDEX_HEADS
            || index_head_dim.get() > QSA_MAX_INDEX_HEAD_DIM
            || rotary_dim.get() > index_head_dim.get()
            || !rotary_dim.get().is_multiple_of(2)
        {
            return Err(Qwen4SparseAttentionKernelsError::GeometryUnsupported {
                reason: "invalid indexer query head or rotary dimension",
            });
        }

        let total_heads = token_count.get().checked_mul(index_n_heads.get()).ok_or(
            Qwen4SparseAttentionKernelsError::GeometryUnsupported {
                reason: "indexer query grid count overflow",
            },
        )?;
        let qk_heads = index_n_heads.get().saturating_add(1);

        [
            BufferArgumentRequiredBytes {
                argument: Qwen4SparseAttentionBufferArgument::IndexQkRows,
                allocation: index_qk_rows,
                required_byte_count: checked_region_byte_count(
                    &[token_count.get(), qk_heads, index_head_dim.get()],
                    size_of::<u16>(),
                ),
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4SparseAttentionBufferArgument::QueryNormWeight,
                allocation: q_norm_weight,
                required_byte_count: checked_region_byte_count(
                    &[index_head_dim.get()],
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
                argument: Qwen4SparseAttentionBufferArgument::IndexedQueries,
                allocation: indexed_queries,
                required_byte_count: checked_region_byte_count(
                    &[token_count.get(), index_n_heads.get(), index_head_dim.get()],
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
