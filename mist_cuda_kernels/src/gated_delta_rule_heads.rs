use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_delta_rule_token_gate::delta_rule_token_gate::DeltaRuleTokenGate;

use crate::buffer_requirement::BufferRequirement;
use crate::constants::DELTA_RULE_BLOCK_COLUMNS;
use crate::constants::DELTA_RULE_COLUMN_PART_ROWS;
use crate::constants::DELTA_RULE_STAGED_STATE_MAX_KEY_DIMENSION;
use crate::constants::MAX_GRID_BLOCK_COUNT_Y;
use crate::constants::MAX_THREADS_PER_BLOCK;
use crate::constants::PROJECTION_TILE;
use crate::constants::THREADS_PER_WARP;
use crate::count_expression::CountExpression;
use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::delta_rule_chunk_coefficients::DeltaRuleChunkCoefficients;
use crate::delta_rule_states::DeltaRuleStates;
use crate::delta_rule_token_inputs::DeltaRuleTokenInputs;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::mid_segment_snapshot_save_buffer_arguments::MidSegmentSnapshotSaveBufferArguments;
use crate::mid_segment_snapshot_saves::MidSegmentSnapshotSaves;
use crate::slotted_sequences::SlottedSequences;
use crate::without_buffers::WithoutBuffers;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GatedDeltaRuleHeads<TCount = NonZeroU32> {
    pub token_inputs: DeltaRuleTokenInputs<TCount>,
    pub chunk_coefficients: DeltaRuleChunkCoefficients,
    pub sequences: SlottedSequences<TCount>,
    pub states: DeltaRuleStates,
    pub mid_segment_snapshot_saves: MidSegmentSnapshotSaves,
    pub outputs: CudaDeviceRegion,
}

impl<TCount: CountExpression> GatedDeltaRuleHeads<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> GatedDeltaRuleHeads {
        let Self {
            token_inputs,
            chunk_coefficients,
            sequences,
            states,
            mid_segment_snapshot_saves,
            outputs,
        } = self;

        GatedDeltaRuleHeads {
            token_inputs: token_inputs.resolve(counts),
            chunk_coefficients,
            sequences: sequences.resolve(counts),
            states,
            mid_segment_snapshot_saves,
            outputs,
        }
    }
}

impl GatedDeltaRuleHeads {
    pub(crate) fn kernel(&self) -> CudaKernel {
        if self.token_inputs.token_count == self.sequences.sequence_count {
            CudaKernel::GatedDeltaRuleHeadsOfOneNewTokenPerSequence
        } else {
            CudaKernel::GatedDeltaRuleHeads
        }
    }

    pub(crate) fn validate(&self) -> Result<(), CudaKernelsError> {
        self.ensure_key_dimension()
            .and_then(|()| self.ensure_column_blocks())
            .and_then(|()| self.ensure_buffers())
    }

    fn ensure_buffers(&self) -> Result<(), CudaKernelsError> {
        self.ensure_token_buffers()
            .and_then(|()| self.ensure_state_buffers())
    }

    fn ensure_column_blocks(&self) -> Result<(), CudaKernelsError> {
        let &Self {
            states:
                DeltaRuleStates {
                    value_head_count,
                    query_key_head_count,
                    key_dimension,
                    value_dimension,
                    ..
                },
            ..
        } = self;
        let [
            value_head_count,
            query_key_head_count,
            key_dimension,
            value_dimension,
        ] = [
            value_head_count.get(),
            query_key_head_count.get(),
            key_dimension.get(),
            value_dimension.get(),
        ];
        let parts_per_column = key_dimension.div_ceil(DELTA_RULE_COLUMN_PART_ROWS);
        let block_columns = NonZeroU32::min(self.states.value_dimension, DELTA_RULE_BLOCK_COLUMNS);
        let block_column_count = block_columns.get();
        let column_blocks_per_head = value_dimension / block_columns;
        let floats_per_vector = Self::floats_per_vector();

        value_dimension
            .is_multiple_of(block_column_count)
            .then_some(())
            .ok_or(
                CudaKernelsError::GatedDeltaRuleHeadsValueDimensionNotWholeColumnBlocks {
                    value_dimension,
                    block_column_count,
                },
            )
            .and_then(|()| {
                Self::whole_f32_vectors(block_column_count)
                    .then_some(())
                    .ok_or(
                        CudaKernelsError::GatedDeltaRuleHeadsBlockColumnsNotWholeVectors {
                            block_column_count,
                            floats_per_vector,
                        },
                    )
            })
            .and_then(|()| {
                (block_column_count.saturating_mul(parts_per_column) <= MAX_THREADS_PER_BLOCK)
                    .then_some(())
                    .ok_or(
                        CudaKernelsError::GatedDeltaRuleHeadsColumnPartThreadsPastBlockLimit {
                            block_column_count,
                            parts_per_column,
                            max_threads_per_block: MAX_THREADS_PER_BLOCK,
                        },
                    )
            })
            .and_then(|()| {
                value_head_count
                    .checked_mul(column_blocks_per_head)
                    .is_some_and(|column_block_count| column_block_count <= MAX_GRID_BLOCK_COUNT_Y)
                    .then_some(())
                    .ok_or(
                        CudaKernelsError::GatedDeltaRuleHeadsColumnBlocksPastGridLimit {
                            value_head_count,
                            column_blocks_per_head,
                            max_grid_block_count_y: MAX_GRID_BLOCK_COUNT_Y,
                        },
                    )
            })
            .and_then(|()| {
                value_head_count
                    .is_multiple_of(query_key_head_count)
                    .then_some(())
                    .ok_or(
                        CudaKernelsError::GatedDeltaRuleHeadsValueHeadsNotGroupedByQueryKeyHeads {
                            value_head_count,
                            query_key_head_count,
                        },
                    )
            })
    }

    fn ensure_key_dimension(&self) -> Result<(), CudaKernelsError> {
        let key_dimension = self.states.key_dimension.get();
        let parts_per_column = key_dimension.div_ceil(DELTA_RULE_COLUMN_PART_ROWS);
        let floats_per_vector = Self::floats_per_vector();

        Self::whole_f32_vectors(key_dimension)
            .then_some(())
            .ok_or(
                CudaKernelsError::GatedDeltaRuleHeadsKeyDimensionNotWholeVectors {
                    key_dimension,
                    floats_per_vector,
                },
            )
            .and_then(|()| {
                (key_dimension <= DELTA_RULE_STAGED_STATE_MAX_KEY_DIMENSION)
                    .then_some(())
                    .ok_or(
                        CudaKernelsError::GatedDeltaRuleHeadsKeyDimensionAboveStagedStateMax {
                            key_dimension,
                            max_key_dimension: DELTA_RULE_STAGED_STATE_MAX_KEY_DIMENSION,
                        },
                    )
            })
            .and_then(|()| {
                THREADS_PER_WARP
                    .is_multiple_of(parts_per_column)
                    .then_some(())
                    .ok_or(
                        CudaKernelsError::GatedDeltaRuleHeadsColumnPartsNotDividingWarpSize {
                            parts_per_column,
                            column_part_rows: DELTA_RULE_COLUMN_PART_ROWS,
                            threads_per_warp: THREADS_PER_WARP,
                        },
                    )
            })
    }

    fn ensure_state_buffers(&self) -> Result<(), CudaKernelsError> {
        let &Self {
            sequences:
                SlottedSequences {
                    token_starts,
                    token_counts,
                    sequence_slots,
                    sequence_count,
                },
            states,
            mid_segment_snapshot_saves,
            ..
        } = self;
        let sequence_byte_count =
            checked_region_byte_count(&[sequence_count.get()], size_of::<u32>());

        [
            BufferRequirement {
                argument: KernelBufferArgument::GatedDeltaRuleHeadsSequenceTokenStarts,
                allocation: token_starts,
                required_byte_count: sequence_byte_count,
            },
            BufferRequirement {
                argument: KernelBufferArgument::GatedDeltaRuleHeadsSequenceTokenCounts,
                allocation: token_counts,
                required_byte_count: sequence_byte_count,
            },
            BufferRequirement {
                argument: KernelBufferArgument::GatedDeltaRuleHeadsSequenceSlots,
                allocation: sequence_slots,
                required_byte_count: sequence_byte_count,
            },
        ]
        .into_iter()
        .try_for_each(BufferRequirement::ensure_satisfied)
        .and_then(|()| {
            states.validate_fragments([
                KernelBufferArgument::GatedDeltaRuleHeadsStateFragmentAddresses,
                KernelBufferArgument::GatedDeltaRuleHeadsOpenChunkRowsFragmentAddresses,
                KernelBufferArgument::GatedDeltaRuleHeadsOpenChunkKeysFragmentAddresses,
            ])
        })
        .and_then(|()| {
            mid_segment_snapshot_saves.validate(
                sequence_count.get(),
                states.fragments.fragments_per_sequence_slot,
                MidSegmentSnapshotSaveBufferArguments {
                    sequence_snapshot_starts:
                        KernelBufferArgument::GatedDeltaRuleHeadsSequenceMidSegmentSnapshotStarts,
                    sequence_snapshot_counts:
                        KernelBufferArgument::GatedDeltaRuleHeadsSequenceMidSegmentSnapshotCounts,
                    snapshot_token_counts_in_segment:
                        KernelBufferArgument::GatedDeltaRuleHeadsMidSegmentSnapshotTokenCountsInSegment,
                    fragment_addresses:
                        KernelBufferArgument::GatedDeltaRuleHeadsMidSegmentSnapshotFragmentAddresses,
                },
            )
        })
    }

    fn ensure_token_buffers(&self) -> Result<(), CudaKernelsError> {
        let &Self {
            token_inputs:
                DeltaRuleTokenInputs {
                    queries,
                    keys,
                    values,
                    token_gates,
                    token_positions,
                    token_count,
                },
            chunk_coefficients,
            states:
                DeltaRuleStates {
                    value_head_count,
                    query_key_head_count,
                    key_dimension,
                    value_dimension,
                    ..
                },
            outputs,
            ..
        } = self;
        let query_key_byte_count = checked_region_byte_count(
            &[
                token_count.get(),
                query_key_head_count.get(),
                key_dimension.get(),
            ],
            size_of::<u16>(),
        );

        values
            .ensure_holds(
                KernelBufferArgument::GatedDeltaRuleHeadsValues,
                token_count,
                u64::from(value_head_count.get()).saturating_mul(u64::from(value_dimension.get())),
                size_of::<u16>(),
            )
            .and_then(|()| {
                [
                    BufferRequirement {
                        argument: KernelBufferArgument::GatedDeltaRuleHeadsQueries,
                        allocation: queries,
                        required_byte_count: query_key_byte_count,
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::GatedDeltaRuleHeadsKeys,
                        allocation: keys,
                        required_byte_count: query_key_byte_count,
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::GatedDeltaRuleHeadsOutputs,
                        allocation: outputs,
                        required_byte_count: checked_region_byte_count(
                            &[
                                token_count.get(),
                                value_head_count.get(),
                                value_dimension.get(),
                            ],
                            size_of::<u16>(),
                        ),
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::GatedDeltaRuleHeadsTokenGates,
                        allocation: token_gates,
                        required_byte_count: checked_region_byte_count(
                            &[token_count.get(), value_head_count.get()],
                            size_of::<DeltaRuleTokenGate>(),
                        ),
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::GatedDeltaRuleHeadsTokenPositions,
                        allocation: token_positions,
                        required_byte_count: checked_region_byte_count(
                            &[token_count.get()],
                            size_of::<u32>(),
                        ),
                    },
                ]
                .into_iter()
                .chain(chunk_coefficients.buffer_requirements(
                    token_count,
                    value_head_count,
                    [
                        KernelBufferArgument::GatedDeltaRuleHeadsKeyCoefficients,
                        KernelBufferArgument::GatedDeltaRuleHeadsQueryCoefficients,
                        KernelBufferArgument::GatedDeltaRuleHeadsDecaysToChunkEnd,
                        KernelBufferArgument::GatedDeltaRuleHeadsDecaysSinceChunkStart,
                    ],
                ))
                .try_for_each(BufferRequirement::ensure_satisfied)
            })
    }

    fn floats_per_vector() -> usize {
        usize::from(PROJECTION_TILE.vector_load_bytes).div_euclid(size_of::<f32>())
    }

    fn whole_f32_vectors(element_count: u32) -> bool {
        checked_region_byte_count(&[element_count], size_of::<f32>()).is_some_and(|byte_count| {
            byte_count.is_multiple_of(usize::from(PROJECTION_TILE.vector_load_bytes))
        })
    }
}

impl<TCount> WithoutBuffers for GatedDeltaRuleHeads<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            token_inputs: self.token_inputs.without_buffers(),
            chunk_coefficients: self.chunk_coefficients.without_buffers(),
            sequences: self.sequences.without_buffers(),
            states: self.states.without_buffers(),
            mid_segment_snapshot_saves: self.mid_segment_snapshot_saves.without_buffers(),
            outputs: self.outputs.without_buffers(),
        }
    }
}
