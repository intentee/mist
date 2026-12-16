use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;

use crate::constants::QWEN4_SPARSE_ATTENTION_MAX_HEAD_DIM;
use crate::qwen4_sparse_attention_buffer_argument::Qwen4SparseAttentionBufferArgument;
use crate::qwen4_sparse_attention_kernels_error::Qwen4SparseAttentionKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AttendKvRingAndGate {
    pub prepared_queries: CudaDeviceRegion,
    pub attention_gate_rows: CudaDeviceRegion,
    pub key_ring: CudaDeviceRegion,
    pub value_ring: CudaDeviceRegion,
    pub token_slots: CudaDeviceRegion,
    pub token_positions: CudaDeviceRegion,
    pub slot_min_valid_kv_positions: CudaDeviceRegion,
    pub query_head_count: NonZeroU32,
    pub kv_head_count: NonZeroU32,
    pub head_dim: NonZeroU32,
    pub slot_count: NonZeroU32,
    pub ring_capacity: NonZeroU32,
    pub effective_window: NonZeroU32,
    pub token_count: NonZeroU32,
    pub attention_output: CudaDeviceRegion,
    pub kv_position_offset: u32,
}

impl AttendKvRingAndGate {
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
                    && self.effective_window.get() <= self.ring_capacity.get()
            })
            .ok_or(Qwen4SparseAttentionKernelsError::GeometryUnsupported {
                reason: "invalid KV ring attention head, window, or grid geometry",
            })?;

        self.validate_buffers().map(|()| total_heads)
    }

    fn validate_buffers(&self) -> Result<(), Qwen4SparseAttentionKernelsError> {
        let tokens = self.token_count.get();
        let query_bytes = checked_region_byte_count(
            &[tokens, self.query_head_count.get(), self.head_dim.get()],
            size_of::<u16>(),
        );
        let kv_ring_bytes = checked_region_byte_count(
            &[
                self.slot_count.get(),
                self.kv_head_count.get(),
                self.ring_capacity.get(),
                self.head_dim.get(),
            ],
            size_of::<u16>(),
        );
        let token_u32 = checked_region_byte_count(&[tokens], size_of::<u32>());
        let slot_u32 = checked_region_byte_count(&[self.slot_count.get()], size_of::<u32>());

        [
            BufferArgumentRequiredBytes {
                argument: Qwen4SparseAttentionBufferArgument::PreparedQueries,
                allocation: self.prepared_queries,
                required_byte_count: query_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4SparseAttentionBufferArgument::AttentionGateRows,
                allocation: self.attention_gate_rows,
                required_byte_count: query_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4SparseAttentionBufferArgument::KeyRing,
                allocation: self.key_ring,
                required_byte_count: kv_ring_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4SparseAttentionBufferArgument::ValueRing,
                allocation: self.value_ring,
                required_byte_count: kv_ring_bytes,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4SparseAttentionBufferArgument::TokenSlots,
                allocation: self.token_slots,
                required_byte_count: token_u32,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4SparseAttentionBufferArgument::TokenPositions,
                allocation: self.token_positions,
                required_byte_count: token_u32,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4SparseAttentionBufferArgument::SlotMinValidKvPositions,
                allocation: self.slot_min_valid_kv_positions,
                required_byte_count: slot_u32,
            },
            BufferArgumentRequiredBytes {
                argument: Qwen4SparseAttentionBufferArgument::AttentionOutput,
                allocation: self.attention_output,
                required_byte_count: query_bytes,
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
        .map_err(Qwen4SparseAttentionKernelsError::BufferArgumentRejected)
    }
}
