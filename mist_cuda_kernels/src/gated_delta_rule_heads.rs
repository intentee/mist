use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::buffer_requirement::BufferRequirement;
use crate::constants::DELTA_RULE_COLUMN_PART_ROWS;
use crate::constants::MAX_GRID_BLOCK_COUNT_Y;
use crate::constants::MAX_THREADS_PER_BLOCK;
use crate::constants::THREADS_PER_WARP;
use crate::count_expression::CountExpression;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::delta_rule_gate_parameters::DeltaRuleGateParameters;
use crate::delta_rule_states::DeltaRuleStates;
use crate::delta_rule_token_inputs::DeltaRuleTokenInputs;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::state_slot_sequences::StateSlotSequences;

#[derive(Clone, Copy, Debug)]
pub struct GatedDeltaRuleHeads<TCount = NonZeroU32> {
    pub token_inputs: DeltaRuleTokenInputs<TCount>,
    pub gate_parameters: DeltaRuleGateParameters,
    pub sequences: StateSlotSequences<TCount>,
    pub states: DeltaRuleStates,
    pub outputs: CudaDeviceRegion,
}

impl<TCount: CountExpression> GatedDeltaRuleHeads<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Counts) -> GatedDeltaRuleHeads {
        let Self {
            token_inputs,
            gate_parameters,
            sequences,
            states,
            outputs,
        } = self;

        GatedDeltaRuleHeads {
            token_inputs: token_inputs.resolve(counts),
            gate_parameters,
            sequences: sequences.resolve(counts),
            states,
            outputs,
        }
    }
}

impl GatedDeltaRuleHeads {
    pub(crate) fn validate(&self) -> Result<(), CudaKernelsError> {
        self.ensure_shape().and_then(|()| self.ensure_buffers())
    }

    fn ensure_buffers(&self) -> Result<(), CudaKernelsError> {
        self.ensure_token_buffers()
            .and_then(|()| self.ensure_state_buffers())
    }

    fn ensure_shape(&self) -> Result<(), CudaKernelsError> {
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

        THREADS_PER_WARP
            .is_multiple_of(parts_per_column)
            .then_some(())
            .ok_or(
                CudaKernelsError::GatedDeltaRuleHeadsColumnPartsNotDividingAWarp {
                    parts_per_column,
                    column_part_rows: DELTA_RULE_COLUMN_PART_ROWS,
                    threads_per_warp: THREADS_PER_WARP,
                },
            )
            .and_then(|()| {
                value_dimension
                    .checked_mul(parts_per_column)
                    .is_some_and(|thread_count| thread_count <= MAX_THREADS_PER_BLOCK)
                    .then_some(())
                    .ok_or(
                        CudaKernelsError::GatedDeltaRuleHeadsColumnPartThreadsPastBlockLimit {
                            value_dimension,
                            parts_per_column,
                            max_threads_per_block: MAX_THREADS_PER_BLOCK,
                        },
                    )
            })
            .and_then(|()| {
                (value_head_count <= MAX_GRID_BLOCK_COUNT_Y)
                    .then_some(())
                    .ok_or(
                        CudaKernelsError::GatedDeltaRuleHeadsValueHeadCountPastGridLimit {
                            value_head_count,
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

    fn ensure_state_buffers(&self) -> Result<(), CudaKernelsError> {
        let &Self {
            gate_parameters: DeltaRuleGateParameters { a_logs, dt_biases },
            sequences:
                StateSlotSequences {
                    token_starts,
                    token_counts,
                    state_slots,
                    sequence_count,
                },
            states:
                DeltaRuleStates {
                    states,
                    state_slot_count,
                    value_head_count,
                    key_dimension,
                    value_dimension,
                    ..
                },
            ..
        } = self;
        let gate_parameter_byte_count =
            checked_region_byte_count(&[value_head_count.get()], size_of::<f64>());
        let sequence_byte_count =
            checked_region_byte_count(&[sequence_count.get()], size_of::<u32>());

        [
            BufferRequirement {
                argument: KernelBufferArgument::GatedDeltaRuleHeadsALogs,
                allocation: a_logs,
                required_byte_count: gate_parameter_byte_count,
            },
            BufferRequirement {
                argument: KernelBufferArgument::GatedDeltaRuleHeadsDtBiases,
                allocation: dt_biases,
                required_byte_count: gate_parameter_byte_count,
            },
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
                argument: KernelBufferArgument::GatedDeltaRuleHeadsSequenceStateSlots,
                allocation: state_slots,
                required_byte_count: sequence_byte_count,
            },
            BufferRequirement {
                argument: KernelBufferArgument::GatedDeltaRuleHeadsStates,
                allocation: states,
                required_byte_count: checked_region_byte_count(
                    &[
                        state_slot_count.get(),
                        value_head_count.get(),
                        key_dimension.get(),
                        value_dimension.get(),
                    ],
                    size_of::<f32>(),
                ),
            },
        ]
        .into_iter()
        .try_for_each(BufferRequirement::ensure_satisfied)
    }

    fn ensure_token_buffers(&self) -> Result<(), CudaKernelsError> {
        let &Self {
            token_inputs:
                DeltaRuleTokenInputs {
                    queries,
                    keys,
                    values,
                    decay_inputs,
                    beta_inputs,
                    token_count,
                },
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
        let [token_count, value_head_count, value_dimension] = [
            token_count.get(),
            value_head_count.get(),
            value_dimension.get(),
        ];
        let query_key_byte_count = checked_region_byte_count(
            &[token_count, query_key_head_count.get(), key_dimension.get()],
            size_of::<u16>(),
        );
        let value_byte_count = checked_region_byte_count(
            &[token_count, value_head_count, value_dimension],
            size_of::<u16>(),
        );
        let gate_input_byte_count =
            checked_region_byte_count(&[token_count, value_head_count], size_of::<u16>());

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
                argument: KernelBufferArgument::GatedDeltaRuleHeadsValues,
                allocation: values,
                required_byte_count: value_byte_count,
            },
            BufferRequirement {
                argument: KernelBufferArgument::GatedDeltaRuleHeadsOutputs,
                allocation: outputs,
                required_byte_count: value_byte_count,
            },
            BufferRequirement {
                argument: KernelBufferArgument::GatedDeltaRuleHeadsDecayInputs,
                allocation: decay_inputs,
                required_byte_count: gate_input_byte_count,
            },
            BufferRequirement {
                argument: KernelBufferArgument::GatedDeltaRuleHeadsBetaInputs,
                allocation: beta_inputs,
                required_byte_count: gate_input_byte_count,
            },
        ]
        .into_iter()
        .try_for_each(BufferRequirement::ensure_satisfied)
    }
}
