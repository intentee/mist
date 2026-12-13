use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::checked_strided_bf16_pages_bytes::checked_strided_bf16_pages_bytes;
use crate::constants::QWEN4_SPARSE_ATTENTION_GQA8_COMPRESS_RATIO;
use crate::constants::QWEN4_SPARSE_ATTENTION_GQA8_HEAD_DIM;
use crate::constants::QWEN4_SPARSE_ATTENTION_GQA8_HEADS_PER_KV;
use crate::constants::QWEN4_SPARSE_ATTENTION_GQA8_SPLIT_K;
use crate::constants::QWEN4_SPARSE_ATTENTION_GQA8_SPLIT_K_STRIDE_ELEMENTS;
use crate::constants::QWEN4_SPARSE_ATTENTION_MAX_HEAD_DIM;
use crate::qwen4_sparse_attention_buffer_argument::Qwen4SparseAttentionBufferArgument;
use crate::qwen4_sparse_attention_kernels_error::Qwen4SparseAttentionKernelsError;

const UINT4_ALIGNMENT_BYTES: u64 = 16;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SparseAttendAndGate {
    pub prepared_queries: CudaDeviceRegion,
    pub attention_gate_rows: CudaDeviceRegion,
    pub key_pages: CudaDeviceRegion,
    pub value_pages: CudaDeviceRegion,
    pub page_tables: CudaDeviceRegion,
    pub token_page_table_offsets: CudaDeviceRegion,
    pub token_positions: CudaDeviceRegion,
    pub selected_key_block_counts: CudaDeviceRegion,
    pub selected_key_block_indices: CudaDeviceRegion,
    pub split_k_scratch: CudaDeviceRegion,
    pub query_head_count: NonZeroU32,
    pub kv_head_count: NonZeroU32,
    pub head_dim: NonZeroU32,
    pub compress_ratio: NonZeroU32,
    pub key_block_budget: NonZeroU32,
    pub tokens_per_page: NonZeroU32,
    pub kv_page_stride_elements: NonZeroU32,
    pub page_count: NonZeroU32,
    pub token_count: NonZeroU32,
    pub attention_output: CudaDeviceRegion,
    pub kv_position_offset: u32,
}

impl SparseAttendAndGate {
    pub(crate) fn uses_gqa8_split_k(&self) -> bool {
        let heads_per_kv = self
            .query_head_count
            .get()
            .checked_div(self.kv_head_count.get())
            .unwrap_or(0);
        heads_per_kv == QWEN4_SPARSE_ATTENTION_GQA8_HEADS_PER_KV
            && self.head_dim.get() == QWEN4_SPARSE_ATTENTION_GQA8_HEAD_DIM
            && self.compress_ratio.get() == QWEN4_SPARSE_ATTENTION_GQA8_COMPRESS_RATIO
            && self.kv_page_stride_elements.get().is_multiple_of(8)
            && self
                .prepared_queries
                .device_pointer
                .is_multiple_of(UINT4_ALIGNMENT_BYTES)
            && self
                .key_pages
                .device_pointer
                .is_multiple_of(UINT4_ALIGNMENT_BYTES)
            && self
                .value_pages
                .device_pointer
                .is_multiple_of(UINT4_ALIGNMENT_BYTES)
            && self
                .split_k_scratch
                .device_pointer
                .is_multiple_of(UINT4_ALIGNMENT_BYTES)
    }

    pub(crate) fn validate(&self) -> Result<u32, Qwen4SparseAttentionKernelsError> {
        let total_heads = self
            .token_count
            .get()
            .checked_mul(self.query_head_count.get())
            .filter(|_| {
                self.head_dim.get() <= QWEN4_SPARSE_ATTENTION_MAX_HEAD_DIM
                    && self
                        .query_head_count
                        .get()
                        .is_multiple_of(self.kv_head_count.get())
            })
            .ok_or(Qwen4SparseAttentionKernelsError::GeometryUnsupported {
                reason: "invalid sparse attention head or grid geometry",
            })?;

        self.validate_buffers().map(|()| total_heads)
    }

    fn required_split_k_scratch_bytes(&self) -> Option<usize> {
        if self.uses_gqa8_split_k() {
            checked_region_byte_count(
                &[
                    self.token_count.get(),
                    self.query_head_count.get(),
                    QWEN4_SPARSE_ATTENTION_GQA8_SPLIT_K,
                    QWEN4_SPARSE_ATTENTION_GQA8_SPLIT_K_STRIDE_ELEMENTS,
                ],
                size_of::<f32>(),
            )
        } else {
            Some(0)
        }
    }

    fn validate_buffers(&self) -> Result<(), Qwen4SparseAttentionKernelsError> {
        let tokens = self.token_count.get();
        let query_bytes = checked_region_byte_count(
            &[tokens, self.query_head_count.get(), self.head_dim.get()],
            size_of::<u16>(),
        );
        let kv_pages_bytes = self
            .kv_head_count
            .get()
            .checked_mul(self.tokens_per_page.get())
            .and_then(|rows| rows.checked_mul(self.head_dim.get()))
            .and_then(|page_elements| {
                checked_strided_bf16_pages_bytes(
                    self.page_count,
                    self.kv_page_stride_elements,
                    page_elements,
                )
            });
        let token_u32 = checked_region_byte_count(&[tokens], size_of::<u32>());
        let checks = [
            (
                Qwen4SparseAttentionBufferArgument::PreparedQueries,
                self.prepared_queries,
                query_bytes,
            ),
            (
                Qwen4SparseAttentionBufferArgument::AttentionGateRows,
                self.attention_gate_rows,
                query_bytes,
            ),
            (
                Qwen4SparseAttentionBufferArgument::KeyPages,
                self.key_pages,
                kv_pages_bytes,
            ),
            (
                Qwen4SparseAttentionBufferArgument::ValuePages,
                self.value_pages,
                kv_pages_bytes,
            ),
            (
                Qwen4SparseAttentionBufferArgument::PageTables,
                self.page_tables,
                checked_region_byte_count(&[1], size_of::<u32>()),
            ),
            (
                Qwen4SparseAttentionBufferArgument::TokenPageTableOffsets,
                self.token_page_table_offsets,
                token_u32,
            ),
            (
                Qwen4SparseAttentionBufferArgument::TokenPositions,
                self.token_positions,
                token_u32,
            ),
            (
                Qwen4SparseAttentionBufferArgument::SelectedKeyBlockCounts,
                self.selected_key_block_counts,
                token_u32,
            ),
            (
                Qwen4SparseAttentionBufferArgument::SelectedKeyBlockIndices,
                self.selected_key_block_indices,
                checked_region_byte_count(&[tokens, self.key_block_budget.get()], size_of::<u32>()),
            ),
            (
                Qwen4SparseAttentionBufferArgument::SplitKScratch,
                self.split_k_scratch,
                self.required_split_k_scratch_bytes(),
            ),
            (
                Qwen4SparseAttentionBufferArgument::AttentionOutput,
                self.attention_output,
                query_bytes,
            ),
        ];

        checks
            .into_iter()
            .try_for_each(|(argument, allocation, required_byte_count)| {
                BufferArgumentRequiredBytes {
                    argument,
                    allocation,
                    required_byte_count,
                }
                .ensure_satisfied()
            })
            .map_err(Qwen4SparseAttentionKernelsError::BufferArgumentRejected)
    }
}
