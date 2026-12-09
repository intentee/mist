use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::constants::MAX_GRID_BLOCK_COUNT_Y;
use mist_cuda_cubin_kernel_launcher::constants::THREADS_PER_WARP;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_cubin_kernel_launcher::row_tiling::RowTiling;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_cuda_kernel_buffer_argument_checks::constants::VECTOR_ACCESS_BYTES;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;
use mist_delta_rule_token_gate::delta_rule_token_gate::DeltaRuleTokenGate;
use mist_segment_chunk::segment_chunk::SegmentChunk;

use crate::constants::DELTA_RULE_CHUNK_TOKENS;
use crate::constants::DELTA_RULE_MAX_KEY_DIMENSION;
use crate::constants::DELTA_RULE_VALUE_HEADS_PER_QUERY_KEY_HEAD_CAPACITY;
use crate::delta_rule_chunk_coefficients::DeltaRuleChunkCoefficients;
use crate::delta_rule_head_normalization::DeltaRuleHeadNormalization;
use crate::delta_rule_states::DeltaRuleStates;
use crate::gated_delta_rule_buffer_argument::GatedDeltaRuleBufferArgument;
use crate::gated_delta_rule_kernel::GatedDeltaRuleKernel;
use crate::gated_delta_rule_kernels_error::GatedDeltaRuleKernelsError;
use crate::segment_chunks::SegmentChunks;
use crate::slotted_sequences::SlottedSequences;

const fn delta_rule_chunk_warps_fixed_launch_shape(
    query_key_head_count: NonZeroU32,
) -> FixedLaunchShape {
    FixedLaunchShape {
        block_count_y: query_key_head_count.get(),
        threads_per_block: DELTA_RULE_CHUNK_TOKENS
            .get()
            .saturating_mul(THREADS_PER_WARP),
        row_tiling: RowTiling::Unavailable,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients<TCount = NonZeroU32> {
    pub query_columns: TokenRowColumns,
    pub first_key_column: u32,
    pub token_gates: CudaDeviceRegion,
    pub token_positions: CudaDeviceRegion,
    pub token_count: TCount,
    pub sequences: SlottedSequences<TCount>,
    pub chunks: SegmentChunks<TCount>,
    pub states: DeltaRuleStates,
    pub normalization: DeltaRuleHeadNormalization,
    pub normalized_queries: CudaDeviceRegion,
    pub normalized_keys: CudaDeviceRegion,
    pub chunk_coefficients: DeltaRuleChunkCoefficients,
}

impl<TCount: CountExpression> NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients<TCount> {
    #[must_use]
    pub fn resolve(
        self,
        counts: &TCount::RoundCounts,
    ) -> NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients {
        let Self {
            query_columns,
            first_key_column,
            token_gates,
            token_positions,
            token_count,
            sequences,
            chunks,
            states,
            normalization,
            normalized_queries,
            normalized_keys,
            chunk_coefficients,
        } = self;

        NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients {
            query_columns,
            first_key_column,
            token_gates,
            token_positions,
            token_count: token_count.resolve(counts),
            sequences: sequences.resolve(counts),
            chunks: chunks.resolve(counts),
            states,
            normalization,
            normalized_queries,
            normalized_keys,
            chunk_coefficients,
        }
    }
}

impl NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients {
    pub fn chunks_of_segment(
        sequence: u32,
        first_token_position: u32,
        token_count: u32,
    ) -> impl Iterator<Item = SegmentChunk> {
        (0..(first_token_position % DELTA_RULE_CHUNK_TOKENS)
            .saturating_add(token_count)
            .div_ceil(DELTA_RULE_CHUNK_TOKENS.get()))
            .map(move |chunk_of_segment| SegmentChunk {
                sequence,
                chunk_of_segment,
            })
    }

    pub(crate) const fn fixed_launch_shape(&self) -> FixedLaunchShape {
        delta_rule_chunk_warps_fixed_launch_shape(self.states.query_key_head_count)
    }

    pub(crate) const fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch<GatedDeltaRuleKernel> {
        fixed_shape.planned_launch(
            GatedDeltaRuleKernel::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients,
            self.chunks.chunk_count.get(),
        )
    }

    pub(crate) fn validate(&self) -> Result<(), GatedDeltaRuleKernelsError> {
        self.ensure_shape()
            .and_then(|()| self.ensure_token_buffers())
            .and_then(|()| self.ensure_sequence_and_state_buffers())
    }

    fn ensure_sequence_and_state_buffers(&self) -> Result<(), GatedDeltaRuleKernelsError> {
        let &Self {
            sequences:
                SlottedSequences {
                    token_starts,
                    token_counts,
                    sequence_slots,
                    sequence_count,
                },
            chunks,
            states,
            ..
        } = self;
        let sequence_byte_count =
            checked_region_byte_count(&[sequence_count.get()], size_of::<u32>());

        [
            BufferArgumentRequiredBytes {
                argument: GatedDeltaRuleBufferArgument::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsSequenceTokenStarts,
                allocation: token_starts,
                required_byte_count: sequence_byte_count,
            },
            BufferArgumentRequiredBytes {
                argument: GatedDeltaRuleBufferArgument::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsSequenceTokenCounts,
                allocation: token_counts,
                required_byte_count: sequence_byte_count,
            },
            BufferArgumentRequiredBytes {
                argument: GatedDeltaRuleBufferArgument::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsSequenceSlots,
                allocation: sequence_slots,
                required_byte_count: sequence_byte_count,
            },
        ]
        .into_iter()
        .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
.map_err(GatedDeltaRuleKernelsError::BufferArgumentRejected)
        .and_then(|()| {
            chunks.ensure_region_holds_chunk_count(
                GatedDeltaRuleBufferArgument::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsSegmentChunks,
            )
        })
        .and_then(|()| {
            states.validate_chunk_fragments([
                GatedDeltaRuleBufferArgument::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsOpenChunkRowsFragmentAddresses,
                GatedDeltaRuleBufferArgument::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsOpenChunkKeysFragmentAddresses,
            ])
        })
    }

    fn ensure_shape(&self) -> Result<(), GatedDeltaRuleKernelsError> {
        let DeltaRuleStates {
            value_head_count,
            query_key_head_count,
            key_dimension,
            ..
        } = self.states;
        let floats_per_vector = usize::from(VECTOR_ACCESS_BYTES).div_euclid(size_of::<f32>());
        let [value_head_count, query_key_head_count, key_dimension] = [
            value_head_count.get(),
            query_key_head_count.get(),
            key_dimension.get(),
        ];

        (query_key_head_count <= MAX_GRID_BLOCK_COUNT_Y)
            .then_some(())
            .ok_or(
                GatedDeltaRuleKernelsError::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsQueryKeyHeadsPastGridLimit {
                    query_key_head_count,
                    max_grid_block_count_y: MAX_GRID_BLOCK_COUNT_Y,
                },
            )
            .and_then(|()| {
                checked_region_byte_count(&[key_dimension], size_of::<f32>())
                    .is_some_and(|byte_count| {
                        byte_count.is_multiple_of(usize::from(VECTOR_ACCESS_BYTES))
                    })
                    .then_some(())
                    .ok_or(
                        GatedDeltaRuleKernelsError::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsKeyDimensionNotWholeVectors {
                            key_dimension,
                            floats_per_vector,
                        },
                    )
            })
            .and_then(|()| {
                (key_dimension <= DELTA_RULE_MAX_KEY_DIMENSION)
                    .then_some(())
                    .ok_or(
                        GatedDeltaRuleKernelsError::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsKeyDimensionAboveStagedMax {
                            key_dimension,
                            max_key_dimension: DELTA_RULE_MAX_KEY_DIMENSION,
                        },
                    )
            })
            .and_then(|()| {
                value_head_count
                    .is_multiple_of(query_key_head_count)
                    .then_some(())
                    .ok_or(
                        GatedDeltaRuleKernelsError::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsValueHeadsNotGroupedByQueryKeyHeads {
                            value_head_count,
                            query_key_head_count,
                        },
                    )
            })
            .and_then(|()| {
                (value_head_count / self.states.query_key_head_count <= DELTA_RULE_VALUE_HEADS_PER_QUERY_KEY_HEAD_CAPACITY)
                    .then_some(())
                    .ok_or(
                        GatedDeltaRuleKernelsError::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsValueHeadsPerQueryKeyHeadPastStagingCapacity {
                            value_heads_per_query_key_head: value_head_count
                                / self.states.query_key_head_count,
                            value_heads_per_query_key_head_capacity: DELTA_RULE_VALUE_HEADS_PER_QUERY_KEY_HEAD_CAPACITY,
                        },
                    )
            })
    }

    fn ensure_token_buffers(&self) -> Result<(), GatedDeltaRuleKernelsError> {
        let &Self {
            query_columns,
            first_key_column,
            token_gates,
            token_positions,
            token_count,
            states:
                DeltaRuleStates {
                    value_head_count,
                    query_key_head_count,
                    key_dimension,
                    ..
                },
            normalized_queries,
            normalized_keys,
            chunk_coefficients,
            ..
        } = self;
        let head_column_count =
            u64::from(query_key_head_count.get()).saturating_mul(u64::from(key_dimension.get()));
        let normalized_byte_count = checked_region_byte_count(
            &[
                token_count.get(),
                query_key_head_count.get(),
                key_dimension.get(),
            ],
            size_of::<u16>(),
        );

        query_columns
            .ensure_holds(
                GatedDeltaRuleBufferArgument::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsInputRows,
                token_count,
                head_column_count,
                size_of::<u16>(),
            )
.map_err(GatedDeltaRuleKernelsError::BufferArgumentRejected)
            .and_then(|()| {
                TokenRowColumns {
                    first_column: first_key_column,
                    ..query_columns
                }
                .ensure_holds(
                    GatedDeltaRuleBufferArgument::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsInputRows,
                    token_count,
                    head_column_count,
                    size_of::<u16>(),
                )
.map_err(GatedDeltaRuleKernelsError::BufferArgumentRejected)
            })
            .and_then(|()| {
                [
                    BufferArgumentRequiredBytes {
                        argument: GatedDeltaRuleBufferArgument::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsTokenGates,
                        allocation: token_gates,
                        required_byte_count: checked_region_byte_count(
                            &[token_count.get(), value_head_count.get()],
                            size_of::<DeltaRuleTokenGate>(),
                        ),
                    },
                    BufferArgumentRequiredBytes {
                        argument:
                            GatedDeltaRuleBufferArgument::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsTokenPositions,
                        allocation: token_positions,
                        required_byte_count: checked_region_byte_count(
                            &[token_count.get()],
                            size_of::<u32>(),
                        ),
                    },
                    BufferArgumentRequiredBytes {
                        argument:
                            GatedDeltaRuleBufferArgument::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsNormalizedQueries,
                        allocation: normalized_queries,
                        required_byte_count: normalized_byte_count,
                    },
                    BufferArgumentRequiredBytes {
                        argument:
                            GatedDeltaRuleBufferArgument::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsNormalizedKeys,
                        allocation: normalized_keys,
                        required_byte_count: normalized_byte_count,
                    },
                ]
                .into_iter()
                .chain(chunk_coefficients.buffer_requirements(
                    token_count,
                    value_head_count,
                    [
                        GatedDeltaRuleBufferArgument::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsResidualWeights,
                        GatedDeltaRuleBufferArgument::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsQueryCoefficients,
                        GatedDeltaRuleBufferArgument::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsDecaysToChunkEnd,
                        GatedDeltaRuleBufferArgument::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsDecaysSinceChunkStart,
                    ],
                ))
                .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
.map_err(GatedDeltaRuleKernelsError::BufferArgumentRejected)
            })
    }
}

impl<TCount> WithoutBuffers for NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            query_columns: self.query_columns.without_buffers(),
            token_gates: self.token_gates.without_buffers(),
            token_positions: self.token_positions.without_buffers(),
            sequences: self.sequences.without_buffers(),
            chunks: self.chunks.without_buffers(),
            states: self.states.without_buffers(),
            normalized_queries: self.normalized_queries.without_buffers(),
            normalized_keys: self.normalized_keys.without_buffers(),
            chunk_coefficients: self.chunk_coefficients.without_buffers(),
            ..self
        }
    }
}
