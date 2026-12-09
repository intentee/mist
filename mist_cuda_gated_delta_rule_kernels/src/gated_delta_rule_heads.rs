use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::constants::MAX_GRID_BLOCK_COUNT_Y;
use mist_cuda_cubin_kernel_launcher::constants::THREADS_PER_WARP;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::row_tiling::RowTiling;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;
use mist_delta_rule_token_gate::delta_rule_token_gate::DeltaRuleTokenGate;

use crate::constants::DELTA_RULE_BF16_PER_SMALLEST_STAGED_COPY;
use crate::constants::DELTA_RULE_LARGEST_STAGED_COPY_BYTES;
use crate::constants::DELTA_RULE_MAX_KEY_DIMENSION;
use crate::constants::DELTA_RULE_TILE_COLUMNS;
use crate::constants::DELTA_RULE_WARPS_PER_TILE;
use crate::delta_rule_chunk_coefficients::DeltaRuleChunkCoefficients;
use crate::delta_rule_states::DeltaRuleStates;
use crate::delta_rule_token_inputs::DeltaRuleTokenInputs;
use crate::gated_delta_rule_buffer_argument::GatedDeltaRuleBufferArgument;
use crate::gated_delta_rule_kernel::GatedDeltaRuleKernel;
use crate::gated_delta_rule_kernels_error::GatedDeltaRuleKernelsError;
use crate::mid_segment_snapshot_save_buffer_arguments::MidSegmentSnapshotSaveBufferArguments;
use crate::mid_segment_snapshot_saves::MidSegmentSnapshotSaves;
use crate::slotted_sequences::SlottedSequences;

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
    pub(crate) const fn fixed_launch_shape(&self) -> FixedLaunchShape {
        let DeltaRuleStates {
            value_head_count,
            value_dimension,
            ..
        } = self.states;

        FixedLaunchShape {
            block_count_y: value_head_count.get().saturating_mul(
                value_dimension
                    .get()
                    .div_ceil(DELTA_RULE_TILE_COLUMNS.get()),
            ),
            threads_per_block: DELTA_RULE_WARPS_PER_TILE
                .get()
                .saturating_mul(THREADS_PER_WARP),
            row_tiling: RowTiling::Unavailable,
        }
    }

    pub(crate) fn kernel(&self) -> GatedDeltaRuleKernel {
        if self.token_inputs.token_count == self.sequences.sequence_count {
            GatedDeltaRuleKernel::GatedDeltaRuleHeadsOfOneNewTokenPerSequence
        } else {
            GatedDeltaRuleKernel::GatedDeltaRuleHeads
        }
    }

    pub(crate) fn validate(&self) -> Result<(), GatedDeltaRuleKernelsError> {
        self.ensure_key_dimension()
            .and_then(|()| self.ensure_value_dimension())
            .and_then(|()| self.ensure_value_heads_and_tiles())
            .and_then(|()| self.ensure_staged_rows_on_copy_boundaries())
            .and_then(|()| self.ensure_buffers())
    }

    fn ensure_buffers(&self) -> Result<(), GatedDeltaRuleKernelsError> {
        self.ensure_token_buffers()
            .and_then(|()| self.ensure_state_buffers())
    }

    fn ensure_key_dimension(&self) -> Result<(), GatedDeltaRuleKernelsError> {
        let key_dimension = self.states.key_dimension.get();
        let bf16_per_smallest_staged_copy = DELTA_RULE_BF16_PER_SMALLEST_STAGED_COPY;

        key_dimension
            .is_multiple_of(bf16_per_smallest_staged_copy)
            .then_some(())
            .ok_or(
                GatedDeltaRuleKernelsError::GatedDeltaRuleHeadsKeyDimensionNotWholeStagedCopies {
                    key_dimension,
                    bf16_per_smallest_staged_copy,
                },
            )
            .and_then(|()| {
                (key_dimension <= DELTA_RULE_MAX_KEY_DIMENSION)
                    .then_some(())
                    .ok_or(
                        GatedDeltaRuleKernelsError::GatedDeltaRuleHeadsKeyDimensionAboveMax {
                            key_dimension,
                            max_key_dimension: DELTA_RULE_MAX_KEY_DIMENSION,
                        },
                    )
            })
    }

    fn ensure_staged_rows_on_copy_boundaries(&self) -> Result<(), GatedDeltaRuleKernelsError> {
        let &Self {
            token_inputs:
                DeltaRuleTokenInputs {
                    queries,
                    keys,
                    values:
                        TokenRowColumns {
                            rows: value_rows,
                            row_column_count,
                            first_column,
                        },
                    ..
                },
            ..
        } = self;
        let row_column_count = row_column_count.get();
        let bf16_per_smallest_staged_copy = DELTA_RULE_BF16_PER_SMALLEST_STAGED_COPY;

        Self::ensure_starts_on_staged_copy_boundary(
            GatedDeltaRuleBufferArgument::GatedDeltaRuleHeadsQueries,
            queries,
        )
        .and_then(|()| {
            Self::ensure_starts_on_staged_copy_boundary(
                GatedDeltaRuleBufferArgument::GatedDeltaRuleHeadsKeys,
                keys,
            )
        })
        .and_then(|()| {
            Self::ensure_starts_on_staged_copy_boundary(
                GatedDeltaRuleBufferArgument::GatedDeltaRuleHeadsValues,
                value_rows,
            )
        })
        .and_then(|()| {
            (row_column_count.is_multiple_of(bf16_per_smallest_staged_copy)
                && first_column.is_multiple_of(bf16_per_smallest_staged_copy))
            .then_some(())
            .ok_or(
                GatedDeltaRuleKernelsError::GatedDeltaRuleHeadsValueRowsNotOnStagedCopyBoundaries {
                    row_column_count,
                    first_column,
                    bf16_per_smallest_staged_copy,
                },
            )
        })
    }

    fn ensure_starts_on_staged_copy_boundary(
        argument: GatedDeltaRuleBufferArgument,
        CudaDeviceRegion { device_pointer, .. }: CudaDeviceRegion,
    ) -> Result<(), GatedDeltaRuleKernelsError> {
        let largest_staged_copy_bytes = u64::from(DELTA_RULE_LARGEST_STAGED_COPY_BYTES);

        device_pointer
            .is_multiple_of(largest_staged_copy_bytes)
            .then_some(())
            .ok_or(
                GatedDeltaRuleKernelsError::GatedDeltaRuleHeadsArgumentNotOnStagedCopyBoundary {
                    argument,
                    largest_staged_copy_bytes,
                },
            )
    }

    fn ensure_state_buffers(&self) -> Result<(), GatedDeltaRuleKernelsError> {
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
            BufferArgumentRequiredBytes {
                argument: GatedDeltaRuleBufferArgument::GatedDeltaRuleHeadsSequenceTokenStarts,
                allocation: token_starts,
                required_byte_count: sequence_byte_count,
            },
            BufferArgumentRequiredBytes {
                argument: GatedDeltaRuleBufferArgument::GatedDeltaRuleHeadsSequenceTokenCounts,
                allocation: token_counts,
                required_byte_count: sequence_byte_count,
            },
            BufferArgumentRequiredBytes {
                argument: GatedDeltaRuleBufferArgument::GatedDeltaRuleHeadsSequenceSlots,
                allocation: sequence_slots,
                required_byte_count: sequence_byte_count,
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
.map_err(GatedDeltaRuleKernelsError::BufferArgumentRejected)
        .and_then(|()| {
            states.validate_fragments([
                GatedDeltaRuleBufferArgument::GatedDeltaRuleHeadsStateFragmentAddresses,
                GatedDeltaRuleBufferArgument::GatedDeltaRuleHeadsOpenChunkRowsFragmentAddresses,
                GatedDeltaRuleBufferArgument::GatedDeltaRuleHeadsOpenChunkKeysFragmentAddresses,
            ])
        })
        .and_then(|()| {
            mid_segment_snapshot_saves.validate(
                sequence_count.get(),
                states.fragments.fragments_per_sequence_slot,
                MidSegmentSnapshotSaveBufferArguments {
                    sequence_snapshot_starts:
                        GatedDeltaRuleBufferArgument::GatedDeltaRuleHeadsSequenceMidSegmentSnapshotStarts,
                    sequence_snapshot_counts:
                        GatedDeltaRuleBufferArgument::GatedDeltaRuleHeadsSequenceMidSegmentSnapshotCounts,
                    snapshot_token_counts_in_segment:
                        GatedDeltaRuleBufferArgument::GatedDeltaRuleHeadsMidSegmentSnapshotTokenCountsInSegment,
                    fragment_addresses:
                        GatedDeltaRuleBufferArgument::GatedDeltaRuleHeadsMidSegmentSnapshotFragmentAddresses,
                },
            )
        })
    }

    fn ensure_token_buffers(&self) -> Result<(), GatedDeltaRuleKernelsError> {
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
                GatedDeltaRuleBufferArgument::GatedDeltaRuleHeadsValues,
                token_count,
                u64::from(value_head_count.get()).saturating_mul(u64::from(value_dimension.get())),
                size_of::<u16>(),
            )
            .map_err(GatedDeltaRuleKernelsError::BufferArgumentRejected)
            .and_then(|()| {
                [
                    BufferArgumentRequiredBytes {
                        argument: GatedDeltaRuleBufferArgument::GatedDeltaRuleHeadsQueries,
                        allocation: queries,
                        required_byte_count: query_key_byte_count,
                    },
                    BufferArgumentRequiredBytes {
                        argument: GatedDeltaRuleBufferArgument::GatedDeltaRuleHeadsKeys,
                        allocation: keys,
                        required_byte_count: query_key_byte_count,
                    },
                    BufferArgumentRequiredBytes {
                        argument: GatedDeltaRuleBufferArgument::GatedDeltaRuleHeadsOutputs,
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
                    BufferArgumentRequiredBytes {
                        argument: GatedDeltaRuleBufferArgument::GatedDeltaRuleHeadsTokenGates,
                        allocation: token_gates,
                        required_byte_count: checked_region_byte_count(
                            &[token_count.get(), value_head_count.get()],
                            size_of::<DeltaRuleTokenGate>(),
                        ),
                    },
                    BufferArgumentRequiredBytes {
                        argument: GatedDeltaRuleBufferArgument::GatedDeltaRuleHeadsTokenPositions,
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
                        GatedDeltaRuleBufferArgument::GatedDeltaRuleHeadsResidualWeights,
                        GatedDeltaRuleBufferArgument::GatedDeltaRuleHeadsQueryCoefficients,
                        GatedDeltaRuleBufferArgument::GatedDeltaRuleHeadsDecaysToChunkEnd,
                        GatedDeltaRuleBufferArgument::GatedDeltaRuleHeadsDecaysSinceChunkStart,
                    ],
                ))
                .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
                .map_err(GatedDeltaRuleKernelsError::BufferArgumentRejected)
            })
    }

    fn ensure_value_dimension(&self) -> Result<(), GatedDeltaRuleKernelsError> {
        let value_dimension = self.states.value_dimension.get();
        let bf16_per_smallest_staged_copy = DELTA_RULE_BF16_PER_SMALLEST_STAGED_COPY;

        value_dimension
            .is_multiple_of(bf16_per_smallest_staged_copy)
            .then_some(())
            .ok_or(
                GatedDeltaRuleKernelsError::GatedDeltaRuleHeadsValueDimensionNotWholeStagedCopies {
                    value_dimension,
                    bf16_per_smallest_staged_copy,
                },
            )
    }

    fn ensure_value_heads_and_tiles(&self) -> Result<(), GatedDeltaRuleKernelsError> {
        let &Self {
            states:
                DeltaRuleStates {
                    value_head_count,
                    query_key_head_count,
                    value_dimension,
                    ..
                },
            ..
        } = self;
        let [value_head_count, query_key_head_count, value_dimension] = [
            value_head_count.get(),
            query_key_head_count.get(),
            value_dimension.get(),
        ];
        let tiles_per_head = value_dimension.div_ceil(DELTA_RULE_TILE_COLUMNS.get());

        value_head_count
            .checked_mul(tiles_per_head)
            .is_some_and(|tile_count| tile_count <= MAX_GRID_BLOCK_COUNT_Y)
            .then_some(())
            .ok_or(GatedDeltaRuleKernelsError::GatedDeltaRuleHeadsTilesPastGridLimit {
                value_head_count,
                tiles_per_head,
                tile_columns: DELTA_RULE_TILE_COLUMNS.get(),
                max_grid_block_count_y: MAX_GRID_BLOCK_COUNT_Y,
            })
            .and_then(|()| {
                value_head_count
                    .is_multiple_of(query_key_head_count)
                    .then_some(())
                    .ok_or(
                        GatedDeltaRuleKernelsError::GatedDeltaRuleHeadsValueHeadsNotGroupedByQueryKeyHeads {
                            value_head_count,
                            query_key_head_count,
                        },
                    )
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
