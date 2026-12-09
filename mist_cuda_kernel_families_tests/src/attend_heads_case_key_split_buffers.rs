use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_paged_attention_kernels::attend_heads::AttendHeads;
use mist_cuda_paged_attention_kernels::attention_key_splits::AttentionKeySplits;

use crate::attend_heads_case_key_splitting::AttendHeadsCaseKeySplitting;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
use crate::kernel_families_tests_error::KernelFamiliesTestsError;

pub struct AttendHeadsCaseKeySplitBuffers {
    pub partial_weighted_values: CudaDeviceAllocation,
    pub partial_score_maxima: CudaDeviceAllocation,
    pub partial_weight_sums: CudaDeviceAllocation,
    pub fold_counters: CudaDeviceAllocation,
    pub token_key_split_offsets: CudaDeviceAllocation,
    pub record_capacity: NonZeroU32,
    pub key_split_thread_blocks_per_token: NonZeroU32,
}

impl AttendHeadsCaseKeySplitBuffers {
    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of buffer sizes that overflow, or of device memory that cannot be allocated or written.
    pub fn new(
        case_device_memory: KernelCaseDeviceMemory<'_>,
        token_positions: &[u32],
        query_head_count: NonZeroU32,
        head_dimension: NonZeroU32,
        key_splitting: AttendHeadsCaseKeySplitting,
    ) -> Result<Self, KernelFamiliesTestsError> {
        let token_key_split_counts: Vec<NonZeroU32> = token_positions
            .iter()
            .map(|&position| AttendHeads::key_split_count_of_position(position))
            .collect();
        let token_key_split_offsets: Vec<u32> = token_key_split_counts
            .iter()
            .scan(0_u32, |next_offset, count| {
                let offset = *next_offset;

                *next_offset = next_offset.saturating_add(count.get());

                Some(offset)
            })
            .collect();
        let record_capacity = token_key_split_counts
            .iter()
            .try_fold(0_u32, |total, count| total.checked_add(count.get()))
            .and_then(NonZeroU32::new)
            .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)?;
        let key_split_thread_blocks_per_token = match key_splitting {
            AttendHeadsCaseKeySplitting::WithinBlocks => NonZeroU32::MIN,
            AttendHeadsCaseKeySplitting::AcrossBlocks => token_key_split_counts
                .iter()
                .fold(NonZeroU32::MIN, |most, &count| most.max(count)),
        };
        let byte_count = |dimensions: &[u32]| {
            dimensions
                .iter()
                .try_fold(size_of::<f32>(), |bytes, &dimension| {
                    usize::try_from(dimension)
                        .ok()
                        .and_then(|dimension| bytes.checked_mul(dimension))
                })
                .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)
        };
        let token_count = u32::try_from(token_positions.len())
            .ok()
            .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)?;
        let zeroed = |bytes: usize| case_device_memory.uploaded(&vec![0_u8; bytes]);
        let offset_bytes: Vec<u8> = token_key_split_offsets
            .iter()
            .flat_map(|offset| offset.to_le_bytes())
            .collect();

        Ok(Self {
            partial_weighted_values: zeroed(byte_count(&[
                record_capacity.get(),
                query_head_count.get(),
                head_dimension.get(),
            ])?)?,
            partial_score_maxima: zeroed(byte_count(&[
                record_capacity.get(),
                query_head_count.get(),
            ])?)?,
            partial_weight_sums: zeroed(byte_count(&[
                record_capacity.get(),
                query_head_count.get(),
            ])?)?,
            fold_counters: zeroed(byte_count(&[token_count, query_head_count.get()])?)?,
            token_key_split_offsets: case_device_memory.uploaded(&offset_bytes)?,
            record_capacity,
            key_split_thread_blocks_per_token,
        })
    }

    #[must_use]
    pub fn key_splits(&self) -> AttentionKeySplits {
        AttentionKeySplits {
            partial_weighted_values: *self.partial_weighted_values,
            partial_score_maxima: *self.partial_score_maxima,
            partial_weight_sums: *self.partial_weight_sums,
            fold_counters: *self.fold_counters,
            token_key_split_offsets: *self.token_key_split_offsets,
            record_capacity: self.record_capacity,
            key_split_thread_blocks_per_token: self.key_split_thread_blocks_per_token,
        }
    }
}
