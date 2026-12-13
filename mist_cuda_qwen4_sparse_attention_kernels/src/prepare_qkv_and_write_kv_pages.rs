use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::checked_strided_bf16_pages_bytes::checked_strided_bf16_pages_bytes;
use crate::constants::QWEN4_SPARSE_ATTENTION_MAX_HEAD_DIM;
use crate::qwen4_sparse_attention_buffer_argument::Qwen4SparseAttentionBufferArgument;
use crate::qwen4_sparse_attention_kernels_error::Qwen4SparseAttentionKernelsError;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrepareQkvAndWriteKvPages {
    pub query_gate_rows: CudaDeviceRegion,
    pub raw_keys: CudaDeviceRegion,
    pub raw_values: CudaDeviceRegion,
    pub query_norm_weight: CudaDeviceRegion,
    pub key_norm_weight: CudaDeviceRegion,
    pub rotary_inv_freq: CudaDeviceRegion,
    pub page_tables: CudaDeviceRegion,
    pub token_page_table_offsets: CudaDeviceRegion,
    pub token_positions: CudaDeviceRegion,
    pub epsilon: f64,
    pub query_head_count: NonZeroU32,
    pub kv_head_count: NonZeroU32,
    pub head_dim: NonZeroU32,
    pub rotary_dim: NonZeroU32,
    pub tokens_per_page: NonZeroU32,
    pub kv_page_stride_elements: NonZeroU32,
    pub page_count: NonZeroU32,
    pub token_count: NonZeroU32,
    pub prepared_queries: CudaDeviceRegion,
    pub attention_gate_rows: CudaDeviceRegion,
    pub key_pages: CudaDeviceRegion,
    pub value_pages: CudaDeviceRegion,
    pub kv_position_offset: u32,
}

impl PrepareQkvAndWriteKvPages {
    pub(crate) fn validate(&self) -> Result<u32, Qwen4SparseAttentionKernelsError> {
        let total_blocks = self
            .query_head_count
            .get()
            .checked_add(self.kv_head_count.get())
            .and_then(|heads| self.token_count.get().checked_mul(heads))
            .filter(|_| {
                self.head_dim.get() <= QWEN4_SPARSE_ATTENTION_MAX_HEAD_DIM
                    && self.rotary_dim.get() <= self.head_dim.get()
                    && self.rotary_dim.get().is_multiple_of(2)
            })
            .ok_or(Qwen4SparseAttentionKernelsError::GeometryUnsupported {
                reason: "invalid QKV preparation head, rotary, or grid geometry",
            })?;

        self.buffer_checks()
            .into_iter()
            .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
            .map_err(Qwen4SparseAttentionKernelsError::BufferArgumentRejected)
            .map(|()| total_blocks)
    }

    fn buffer_checks(
        &self,
    ) -> [BufferArgumentRequiredBytes<Qwen4SparseAttentionBufferArgument>; 13] {
        let tokens = self.token_count.get();
        let q_heads = self.query_head_count.get();
        let kv_heads = self.kv_head_count.get();
        let dim = self.head_dim.get();
        let query_bytes = checked_region_byte_count(&[tokens, q_heads, dim], size_of::<u16>());
        let q_gate_bytes =
            checked_region_byte_count(&[tokens, q_heads, dim.saturating_mul(2)], size_of::<u16>());
        let kv_input_bytes = checked_region_byte_count(&[tokens, kv_heads, dim], size_of::<u16>());
        let norm_bytes = checked_region_byte_count(&[dim], size_of::<u16>());
        let kv_page_elements = kv_heads
            .checked_mul(self.tokens_per_page.get())
            .and_then(|rows| rows.checked_mul(dim));
        let kv_pages_bytes = kv_page_elements.and_then(|page_elements| {
            checked_strided_bf16_pages_bytes(
                self.page_count,
                self.kv_page_stride_elements,
                page_elements,
            )
        });
        let token_u32 = checked_region_byte_count(&[tokens], size_of::<u32>());
        let check = |argument, allocation, required_byte_count| BufferArgumentRequiredBytes {
            argument,
            allocation,
            required_byte_count,
        };

        [
            check(
                Qwen4SparseAttentionBufferArgument::QueryGateRows,
                self.query_gate_rows,
                q_gate_bytes,
            ),
            check(
                Qwen4SparseAttentionBufferArgument::RawKeys,
                self.raw_keys,
                kv_input_bytes,
            ),
            check(
                Qwen4SparseAttentionBufferArgument::RawValues,
                self.raw_values,
                kv_input_bytes,
            ),
            check(
                Qwen4SparseAttentionBufferArgument::QueryNormWeight,
                self.query_norm_weight,
                norm_bytes,
            ),
            check(
                Qwen4SparseAttentionBufferArgument::KeyNormWeight,
                self.key_norm_weight,
                norm_bytes,
            ),
            check(
                Qwen4SparseAttentionBufferArgument::RotaryInvFreq,
                self.rotary_inv_freq,
                checked_region_byte_count(&[self.rotary_dim.get() >> 1], size_of::<f32>()),
            ),
            check(
                Qwen4SparseAttentionBufferArgument::PageTables,
                self.page_tables,
                checked_region_byte_count(&[1], size_of::<u32>()),
            ),
            check(
                Qwen4SparseAttentionBufferArgument::TokenPageTableOffsets,
                self.token_page_table_offsets,
                token_u32,
            ),
            check(
                Qwen4SparseAttentionBufferArgument::TokenPositions,
                self.token_positions,
                token_u32,
            ),
            check(
                Qwen4SparseAttentionBufferArgument::PreparedQueries,
                self.prepared_queries,
                query_bytes,
            ),
            check(
                Qwen4SparseAttentionBufferArgument::AttentionGateRows,
                self.attention_gate_rows,
                query_bytes,
            ),
            check(
                Qwen4SparseAttentionBufferArgument::KeyPages,
                self.key_pages,
                kv_pages_bytes,
            ),
            check(
                Qwen4SparseAttentionBufferArgument::ValuePages,
                self.value_pages,
                kv_pages_bytes,
            ),
        ]
    }
}
