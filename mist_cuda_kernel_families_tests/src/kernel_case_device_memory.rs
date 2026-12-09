use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_gated_delta_rule_kernels::causal_convolve_channels::CausalConvolveChannels;
use mist_cuda_gated_delta_rule_kernels::mid_segment_snapshot_saves::MidSegmentSnapshotSaves;
use mist_cuda_gated_delta_rule_kernels::normalize_delta_rule_heads_and_derive_chunk_coefficients::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients;
use mist_cuda_gated_delta_rule_kernels::recurrent_state_fragments::RecurrentStateFragments;
use mist_cuda_gated_delta_rule_kernels::segment_chunks::SegmentChunks;
use mist_cuda_gated_delta_rule_kernels::slotted_sequences::SlottedSequences;
use mist_dtype::dtype::Dtype;
use mist_segment_chunk::segment_chunk::SegmentChunk;

use crate::delta_rule_case_sequence::DeltaRuleCaseSequence;
use crate::kernel_families_tests_error::KernelFamiliesTestsError;

#[derive(Clone, Copy, Debug)]
pub struct KernelCaseDeviceMemory<'device> {
    pub device: &'device CudaDevice,
}

impl KernelCaseDeviceMemory<'_> {
    /// # Errors
    ///
    /// Returns [`KernelFamiliesTestsError::DeviceMemoryNotAllocated`] when the device cannot allocate the bytes.
    pub fn allocated(
        self,
        byte_count: usize,
    ) -> Result<CudaDeviceAllocation, KernelFamiliesTestsError> {
        self.device
            .allocate_memory(byte_count)
            .map_err(KernelFamiliesTestsError::DeviceMemoryNotAllocated)
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of device memory that cannot be read or of bytes that are not whole values of the dtype.
    pub fn downloaded(
        self,
        allocation: &CudaDeviceAllocation,
        dtype: &dyn Dtype,
    ) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        self.downloaded_bytes(allocation).and_then(|bytes| {
            dtype
                .decode_to_f64(&bytes)
                .ok_or(KernelFamiliesTestsError::DownloadedByteCountNotDtypeMultiple)
        })
    }

    /// # Errors
    ///
    /// Returns [`KernelFamiliesTestsError::DeviceMemoryNotRead`] when the device memory cannot be read.
    pub fn downloaded_bytes(
        self,
        allocation: &CudaDeviceAllocation,
    ) -> Result<Vec<u8>, KernelFamiliesTestsError> {
        let mut bytes = vec![0_u8; allocation.byte_count];

        self.device
            .copy_from_device(allocation, 0, &mut bytes)
            .map_err(KernelFamiliesTestsError::DeviceMemoryNotRead)
            .map(|()| bytes)
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of device memory that cannot be read or of bytes that are not whole `u32` values.
    pub fn downloaded_u32s(
        self,
        allocation: &CudaDeviceAllocation,
    ) -> Result<Vec<u32>, KernelFamiliesTestsError> {
        self.downloaded_bytes(allocation).and_then(|bytes| {
            let (words, remainder) = bytes.as_chunks::<4>();

            remainder
                .is_empty()
                .then(|| words.iter().map(|&word| u32::from_le_bytes(word)).collect())
                .ok_or(KernelFamiliesTestsError::DownloadedByteCountNotDtypeMultiple)
        })
    }

    /// # Errors
    ///
    /// Returns [`KernelFamiliesTestsError::DeviceMemoryNotRead`] when the device cannot allocate or write the bytes.
    pub fn uploaded(self, bytes: &[u8]) -> Result<CudaDeviceAllocation, KernelFamiliesTestsError> {
        self.allocated(bytes.len()).and_then(|allocation| {
            self.device
                .copy_to_device(&allocation, 0, bytes)
                .map(|()| allocation)
                .map_err(KernelFamiliesTestsError::DeviceMemoryNotWritten)
        })
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of fragment addresses that overflow, or of device memory that cannot be allocated or written.
    pub fn uploaded_contiguous_recurrent_state_fragments(
        self,
        states: &CudaDeviceAllocation,
        sequence_slot_count: NonZeroU32,
        fragments_per_sequence_slot: NonZeroU32,
        fragment_byte_count: usize,
    ) -> Result<RecurrentStateFragments, KernelFamiliesTestsError> {
        let fragment_count = sequence_slot_count
            .checked_mul(fragments_per_sequence_slot)
            .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)?;
        let fragment_byte_count = u64::try_from(fragment_byte_count)
            .map_err(KernelFamiliesTestsError::FragmentByteCountExceedsU64)?;
        let address_bytes = (0..u64::from(fragment_count.get()))
            .map(|fragment| {
                fragment
                    .checked_mul(fragment_byte_count)
                    .and_then(|byte_offset| states.device_pointer.checked_add(byte_offset))
                    .map(u64::to_le_bytes)
                    .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)
            })
            .collect::<Result<Vec<[u8; 8]>, KernelFamiliesTestsError>>()?
            .concat();
        let addresses = self.uploaded(&address_bytes)?;

        Ok(RecurrentStateFragments {
            addresses: *addresses,
            sequence_slot_count,
            fragments_per_sequence_slot,
            first_fragment: 0,
        })
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of a sequence count or chunk count that does not fit `u32` or is zero, or of device memory that cannot be allocated or written.
    pub fn uploaded_convolution_token_chunks(
        self,
        sequences: &[DeltaRuleCaseSequence],
    ) -> Result<SegmentChunks, KernelFamiliesTestsError> {
        self.uploaded_sequence_chunks(
            sequences,
            |sequence, &DeltaRuleCaseSequence { token_count, .. }| {
                CausalConvolveChannels::token_chunks_of_segment(sequence, token_count).collect()
            },
        )
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of a sequence count or chunk count that does not fit `u32` or is zero, or of device memory that cannot be allocated or written.
    pub fn uploaded_delta_rule_chunks(
        self,
        sequences: &[DeltaRuleCaseSequence],
    ) -> Result<SegmentChunks, KernelFamiliesTestsError> {
        self.uploaded_sequence_chunks(
            sequences,
            |sequence,
             &DeltaRuleCaseSequence {
                 first_position,
                 token_count,
                 ..
             }| {
                NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients::chunks_of_segment(
                    sequence,
                    first_position,
                    token_count,
                )
                .collect()
            },
        )
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of a fragment table that does not fit `usize`, or of device memory that cannot be allocated or written.
    pub fn uploaded_empty_mid_segment_snapshot_saves(
        self,
        sequences: &[DeltaRuleCaseSequence],
        fragments_per_snapshot: NonZeroU32,
    ) -> Result<MidSegmentSnapshotSaves, KernelFamiliesTestsError> {
        let fragment_addresses = self.allocated(
            usize::try_from(fragments_per_snapshot.get())
                .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?
                .saturating_mul(size_of::<u64>()),
        )?;

        self.uploaded_mid_segment_snapshot_saves(
            &vec![Vec::new(); sequences.len()],
            *fragment_addresses,
        )
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of a snapshot count that does not fit `u32`, or of device memory that cannot be allocated or written.
    pub fn uploaded_mid_segment_snapshot_saves(
        self,
        sequence_snapshot_token_counts_in_segment: &[Vec<u32>],
        fragment_addresses: CudaDeviceRegion,
    ) -> Result<MidSegmentSnapshotSaves, KernelFamiliesTestsError> {
        let words = |values: &[u32]| -> Vec<u8> {
            values.iter().copied().flat_map(u32::to_le_bytes).collect()
        };
        let counts = sequence_snapshot_token_counts_in_segment
            .iter()
            .map(|snapshot_token_counts_in_segment| {
                u32::try_from(snapshot_token_counts_in_segment.len())
            })
            .collect::<Result<Vec<u32>, _>>()
            .map_err(KernelFamiliesTestsError::MidSegmentSnapshotCountExceedsU32)?;
        let first_snapshots: Vec<u32> = counts
            .iter()
            .scan(0_u32, |next_first, &count| {
                let first = *next_first;

                *next_first = next_first.saturating_add(count);

                Some(first)
            })
            .collect();
        let mut snapshot_token_counts_in_segment =
            sequence_snapshot_token_counts_in_segment.concat();
        let snapshot_capacity = u32::try_from(snapshot_token_counts_in_segment.len())
            .map_err(KernelFamiliesTestsError::MidSegmentSnapshotCountExceedsU32)
            .map(|count| NonZeroU32::MIN.saturating_add(count.saturating_sub(1)))?;

        snapshot_token_counts_in_segment.resize(
            usize::try_from(snapshot_capacity.get())
                .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?,
            0,
        );

        Ok(MidSegmentSnapshotSaves {
            sequence_snapshot_starts: *self.uploaded(&words(&first_snapshots))?,
            sequence_snapshot_counts: *self.uploaded(&words(&counts))?,
            snapshot_token_counts_in_segment: *self
                .uploaded(&words(&snapshot_token_counts_in_segment))?,
            fragment_addresses,
            snapshot_capacity,
        })
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of a sequence count that is zero or does not fit `u32`, or of device memory that cannot be allocated or written.
    pub fn uploaded_slotted_sequences(
        self,
        sequences: &[DeltaRuleCaseSequence],
    ) -> Result<SlottedSequences, KernelFamiliesTestsError> {
        let sequence_field = |field: fn(&DeltaRuleCaseSequence) -> u32| -> Vec<u8> {
            sequences
                .iter()
                .flat_map(|sequence| field(sequence).to_le_bytes())
                .collect()
        };
        let sequence_count = u32::try_from(sequences.len())
            .ok()
            .and_then(NonZeroU32::new)
            .ok_or(KernelFamiliesTestsError::ElementCountNotNonZeroU32)?;
        let token_starts = self.uploaded(&sequence_field(
            |&DeltaRuleCaseSequence { token_start, .. }| token_start,
        ))?;
        let token_counts = self.uploaded(&sequence_field(
            |&DeltaRuleCaseSequence { token_count, .. }| token_count,
        ))?;
        let sequence_slots = self.uploaded(&sequence_field(
            |&DeltaRuleCaseSequence { sequence_slot, .. }| sequence_slot,
        ))?;

        Ok(SlottedSequences {
            token_starts: *token_starts,
            token_counts: *token_counts,
            sequence_slots: *sequence_slots,
            sequence_count,
        })
    }

    fn uploaded_sequence_chunks(
        self,
        sequences: &[DeltaRuleCaseSequence],
        chunks_of_segment: impl Fn(u32, &DeltaRuleCaseSequence) -> Vec<SegmentChunk>,
    ) -> Result<SegmentChunks, KernelFamiliesTestsError> {
        let chunks = (0_u32..)
            .zip(sequences)
            .flat_map(|(sequence, case_sequence)| chunks_of_segment(sequence, case_sequence))
            .collect::<Vec<SegmentChunk>>();
        let chunk_count = u32::try_from(chunks.len())
            .ok()
            .and_then(NonZeroU32::new)
            .ok_or(KernelFamiliesTestsError::ElementCountNotNonZeroU32)?;
        let uploaded_chunks = self.uploaded(
            &chunks
                .iter()
                .flat_map(|chunk| chunk.to_device_words())
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<u8>>(),
        )?;

        Ok(SegmentChunks {
            chunks: *uploaded_chunks,
            chunk_count,
        })
    }
}
