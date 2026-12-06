use std::ffi::c_uint;
use std::num::NonZeroU32;

use crate::causal_convolve_channels::CausalConvolveChannels;
use crate::constants::DELTA_RULE_CHUNK_TOKENS;
use crate::constants::MAX_GRID_BLOCK_COUNT_Y;
use crate::constants::THREADS_PER_WARP;
use crate::convolution_states::ConvolutionStates;
use crate::convolve_channels_and_derive_token_gates::ConvolveChannelsAndDeriveTokenGates;
use crate::count_expression::CountExpression;
use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::delta_rule_states::DeltaRuleStates;
use crate::fixed_launch_shape::FixedLaunchShape;
use crate::normalize_delta_rule_heads_and_derive_chunk_coefficients::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients;
use crate::planned_kernel_launch::PlannedKernelLaunch;
use crate::row_tiling::RowTiling;
use crate::token_row_columns::TokenRowColumns;

#[derive(Clone, Copy, Debug)]
pub struct ConvolveDeltaNetInputsAndDeriveChunkCoefficients<TCount = NonZeroU32> {
    pub convolution_and_token_gates: ConvolveChannelsAndDeriveTokenGates<TCount>,
    pub chunk_coefficients: NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients<TCount>,
}

impl<TCount: CountExpression> ConvolveDeltaNetInputsAndDeriveChunkCoefficients<TCount> {
    #[must_use]
    pub fn resolve(
        self,
        counts: TCount::Counts,
    ) -> ConvolveDeltaNetInputsAndDeriveChunkCoefficients {
        let Self {
            convolution_and_token_gates,
            chunk_coefficients,
        } = self;

        ConvolveDeltaNetInputsAndDeriveChunkCoefficients {
            convolution_and_token_gates: convolution_and_token_gates.resolve(counts),
            chunk_coefficients: chunk_coefficients.resolve(counts),
        }
    }
}

impl ConvolveDeltaNetInputsAndDeriveChunkCoefficients {
    pub(crate) const fn fixed_launch_shape(&self) -> FixedLaunchShape {
        let channel_threads = Self::channel_threads();
        let DeltaRuleStates {
            query_key_head_count,
            ..
        } = self.chunk_coefficients.states;

        FixedLaunchShape {
            block_count_y: query_key_head_count
                .get()
                .saturating_add(self.value_channel_count().div_ceil(channel_threads)),
            threads_per_block: channel_threads.saturating_add(THREADS_PER_WARP),
            row_tiling: RowTiling::Unavailable,
        }
    }

    pub(crate) const fn holds_one_new_token_per_sequence(&self) -> bool {
        self.chunk_coefficients.token_count.get()
            == self.chunk_coefficients.sequences.sequence_count.get()
    }

    pub(crate) const fn planned_launch(
        &self,
        fixed_shape: FixedLaunchShape,
    ) -> PlannedKernelLaunch {
        fixed_shape.planned_launch(
            CudaKernel::ConvolveDeltaNetInputsAndDeriveChunkCoefficientsOfOneNewTokenPerSequence,
            self.chunk_coefficients.sequences.sequence_count.get(),
        )
    }

    pub(crate) fn validate(&self, fixed_shape: FixedLaunchShape) -> Result<(), CudaKernelsError> {
        self.ensure_parts_read_each_other()
            .and_then(|()| self.ensure_query_and_key_channels_lead())
            .and_then(|()| Self::ensure_blocks_within_grid(fixed_shape))
            .and_then(|()| {
                self.convolution_and_token_gates
                    .convolution
                    .ensure_buffers()
            })
            .and_then(|()| self.convolution_and_token_gates.token_gates.validate())
            .and_then(|()| self.chunk_coefficients.validate())
    }

    const fn channel_threads() -> c_uint {
        DELTA_RULE_CHUNK_TOKENS
            .get()
            .saturating_mul(THREADS_PER_WARP)
    }

    fn ensure_blocks_within_grid(
        FixedLaunchShape { block_count_y, .. }: FixedLaunchShape,
    ) -> Result<(), CudaKernelsError> {
        (block_count_y <= MAX_GRID_BLOCK_COUNT_Y)
            .then_some(())
            .ok_or(
            CudaKernelsError::ConvolveDeltaNetInputsAndDeriveChunkCoefficientsBlocksPastGridLimit {
                block_count_y,
                max_grid_block_count_y: MAX_GRID_BLOCK_COUNT_Y,
            },
        )
    }

    fn ensure_parts_read_each_other(&self) -> Result<(), CudaKernelsError> {
        let ConvolveChannelsAndDeriveTokenGates {
            convolution:
                CausalConvolveChannels {
                    token_count: convolution_token_count,
                    sequences: convolution_sequences,
                    states: ConvolutionStates { channel_count, .. },
                    outputs,
                    ..
                },
            token_gates: derived_token_gates,
        } = self.convolution_and_token_gates;
        let NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients {
            query_columns:
                TokenRowColumns {
                    rows: coefficient_input_rows,
                    row_column_count: coefficient_input_row_column_count,
                    ..
                },
            token_gates: coefficient_token_gates,
            token_count: coefficient_token_count,
            sequences: coefficient_sequences,
            states: DeltaRuleStates {
                value_head_count, ..
            },
            ..
        } = self.chunk_coefficients;

        (coefficient_input_rows == outputs && coefficient_input_row_column_count == channel_count)
            .then_some(())
            .ok_or(
                CudaKernelsError::ConvolveDeltaNetInputsAndDeriveChunkCoefficientsInputsNotConvolutionOutputs {
                    coefficient_input_rows,
                    convolution_outputs: outputs,
                    coefficient_input_row_column_count,
                    convolution_channel_count: channel_count,
                },
            )
            .and_then(|()| {
                (coefficient_token_count == convolution_token_count
                    && coefficient_sequences.sequence_count == convolution_sequences.sequence_count)
                    .then_some(())
                    .ok_or(
                        CudaKernelsError::ConvolveDeltaNetInputsAndDeriveChunkCoefficientsSequenceCountsNotConvolutionCounts {
                            coefficient_token_count,
                            convolution_token_count,
                            coefficient_sequence_count: coefficient_sequences.sequence_count,
                            convolution_sequence_count: convolution_sequences.sequence_count,
                        },
                    )
            })
            .and_then(|()| {
                (coefficient_sequences.token_starts == convolution_sequences.token_starts)
                    .then_some(())
                    .ok_or(
                        CudaKernelsError::ConvolveDeltaNetInputsAndDeriveChunkCoefficientsSequenceTokenStartsNotConvolutionTokenStarts {
                            coefficient_token_starts: coefficient_sequences.token_starts,
                            convolution_token_starts: convolution_sequences.token_starts,
                        },
                    )
            })
            .and_then(|()| {
                (coefficient_sequences.token_counts == convolution_sequences.token_counts)
                    .then_some(())
                    .ok_or(
                        CudaKernelsError::ConvolveDeltaNetInputsAndDeriveChunkCoefficientsSequenceTokenCountsNotConvolutionTokenCounts {
                            coefficient_token_counts: coefficient_sequences.token_counts,
                            convolution_token_counts: convolution_sequences.token_counts,
                        },
                    )
            })
            .and_then(|()| {
                (coefficient_sequences.sequence_slots == convolution_sequences.sequence_slots)
                    .then_some(())
                    .ok_or(
                        CudaKernelsError::ConvolveDeltaNetInputsAndDeriveChunkCoefficientsSequenceSlotsNotConvolutionSequenceSlots {
                            coefficient_sequence_slots: coefficient_sequences.sequence_slots,
                            convolution_sequence_slots: convolution_sequences.sequence_slots,
                        },
                    )
            })
            .and_then(|()| {
                (coefficient_token_gates == derived_token_gates.token_gates
                    && value_head_count == derived_token_gates.value_head_count)
                    .then_some(())
                    .ok_or(
                        CudaKernelsError::ConvolveDeltaNetInputsAndDeriveChunkCoefficientsGatesNotDerivedGates {
                            coefficient_token_gates,
                            derived_token_gates: derived_token_gates.token_gates,
                            coefficient_value_head_count: value_head_count,
                            derived_value_head_count: derived_token_gates.value_head_count,
                        },
                    )
            })
    }

    fn ensure_query_and_key_channels_lead(&self) -> Result<(), CudaKernelsError> {
        let NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients {
            query_columns:
                TokenRowColumns {
                    first_column: first_query_column,
                    ..
                },
            first_key_column,
            states:
                DeltaRuleStates {
                    query_key_head_count,
                    key_dimension,
                    ..
                },
            ..
        } = self.chunk_coefficients;
        let channel_count = self
            .convolution_and_token_gates
            .convolution
            .states
            .channel_count
            .get();
        let query_key_width = query_key_head_count
            .get()
            .saturating_mul(key_dimension.get());
        let channel_threads = Self::channel_threads();

        (first_query_column == 0
            && first_key_column == query_key_width
            && query_key_width.saturating_mul(2) <= channel_count)
            .then_some(())
            .ok_or(
                CudaKernelsError::ConvolveDeltaNetInputsAndDeriveChunkCoefficientsQueryAndKeyChannelsNotLeading {
                    first_query_column,
                    first_key_column,
                    query_key_width,
                    channel_count,
                },
            )
            .and_then(|()| {
                (key_dimension.get().saturating_mul(2) <= channel_threads)
                    .then_some(())
                    .ok_or(
                        CudaKernelsError::ConvolveDeltaNetInputsAndDeriveChunkCoefficientsHeadChannelsPastBlockThreads {
                            key_dimension,
                            channel_threads,
                        },
                    )
            })
    }

    const fn value_channel_count(&self) -> c_uint {
        let DeltaRuleStates {
            query_key_head_count,
            key_dimension,
            ..
        } = self.chunk_coefficients.states;

        self.convolution_and_token_gates
            .convolution
            .states
            .channel_count
            .get()
            .saturating_sub(
                query_key_head_count
                    .get()
                    .saturating_mul(key_dimension.get())
                    .saturating_mul(2),
            )
    }
}
