use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::constants::QWEN4_SPARSE_ATTENTION_MAX_COMPRESS_RATIO;
use crate::constants::QWEN4_SPARSE_ATTENTION_MAX_INDEXER_HEAD_DIM;
use crate::constants::QWEN4_SPARSE_ATTENTION_MAX_INDEXER_QUERY_HEAD_COUNT;
use crate::qwen4_sparse_attention_buffer_argument::Qwen4SparseAttentionBufferArgument;
use crate::qwen4_sparse_attention_kernels_error::Qwen4SparseAttentionKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CommitQsaTailHistory {
    pub saved_index_qk_rows: CudaDeviceRegion,
    pub compression_tail_states: CudaDeviceRegion,
    pub sequence_slots: CudaDeviceRegion,
    pub sequence_token_starts: CudaDeviceRegion,
    pub accepted_token_counts: CudaDeviceRegion,
    pub sequence_past_lengths: CudaDeviceRegion,
    pub indexer_query_head_count: NonZeroU32,
    pub indexer_head_dim: NonZeroU32,
    pub compress_ratio: NonZeroU32,
    pub qk_layer_stride_elements: u64,
    pub tail_layer_stride_elements: u64,
    pub slot_count: NonZeroU32,
    pub sequence_count: NonZeroU32,
    pub layer_count: NonZeroU32,
    pub total_token_count: NonZeroU32,
}

impl CommitQsaTailHistory {
    pub(crate) fn validate(&self) -> Result<(), Qwen4SparseAttentionKernelsError> {
        if self.indexer_query_head_count.get() > QWEN4_SPARSE_ATTENTION_MAX_INDEXER_QUERY_HEAD_COUNT
            || self.indexer_head_dim.get() > QWEN4_SPARSE_ATTENTION_MAX_INDEXER_HEAD_DIM
            || self.compress_ratio.get() < 2
            || self.compress_ratio.get() > QWEN4_SPARSE_ATTENTION_MAX_COMPRESS_RATIO
        {
            return Err(Qwen4SparseAttentionKernelsError::GeometryUnsupported {
                reason: "invalid QSA tail history commit geometry",
            });
        }

        let qk_heads = self.indexer_query_head_count.get().saturating_add(1);
        let tail_len = self.compress_ratio.get().saturating_sub(1);
        let single_layer_qk_elements = u64::from(self.total_token_count.get())
            .checked_mul(u64::from(qk_heads))
            .and_then(|value| value.checked_mul(u64::from(self.indexer_head_dim.get())));
        let single_layer_tail_elements = u64::from(self.slot_count.get())
            .checked_mul(u64::from(tail_len))
            .and_then(|value| value.checked_mul(u64::from(self.indexer_head_dim.get())));
        let extra_layers = u64::from(self.layer_count.get().saturating_sub(1));
        let qk_bytes = single_layer_qk_elements
            .and_then(|last_elements| {
                extra_layers
                    .checked_mul(self.qk_layer_stride_elements)
                    .and_then(|prefix| prefix.checked_add(last_elements))
            })
            .and_then(|elements| usize::try_from(elements).ok())
            .and_then(|elements| elements.checked_mul(size_of::<u16>()));
        let tail_bytes = single_layer_tail_elements
            .and_then(|last_elements| {
                extra_layers
                    .checked_mul(self.tail_layer_stride_elements)
                    .and_then(|prefix| prefix.checked_add(last_elements))
            })
            .and_then(|elements| usize::try_from(elements).ok())
            .and_then(|elements| elements.checked_mul(size_of::<u16>()));
        let sequence_meta =
            checked_region_byte_count(&[self.sequence_count.get()], size_of::<u32>());

        [
            BufferArgumentRequiredBytes {
                argument: Qwen4SparseAttentionBufferArgument::IndexQkRows,
                allocation: self.saved_index_qk_rows,
                required_byte_count: qk_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4SparseAttentionBufferArgument::CompressionTailStates,
                allocation: self.compression_tail_states,
                required_byte_count: tail_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4SparseAttentionBufferArgument::SequenceSlots,
                allocation: self.sequence_slots,
                required_byte_count: sequence_meta,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4SparseAttentionBufferArgument::SequenceTokenStarts,
                allocation: self.sequence_token_starts,
                required_byte_count: sequence_meta,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4SparseAttentionBufferArgument::SequenceTokenCounts,
                allocation: self.accepted_token_counts,
                required_byte_count: sequence_meta,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4SparseAttentionBufferArgument::SequencePastLengths,
                allocation: self.sequence_past_lengths,
                required_byte_count: sequence_meta,
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(Qwen4SparseAttentionKernelsError::BufferArgumentRejected)
    }
}
