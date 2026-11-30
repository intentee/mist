use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_kernels::convolve_channels_and_derive_token_gates::ConvolveChannelsAndDeriveTokenGates;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::delta_rule_states::DeltaRuleStates;
use mist_cuda_kernels::delta_rule_token_inputs::DeltaRuleTokenInputs;
use mist_cuda_kernels::gated_delta_rule_heads::GatedDeltaRuleHeads;
use mist_cuda_kernels::token_row_columns::TokenRowColumns;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_reference_transformer::delta_rule_decay_factor::delta_rule_decay_factor;
use mist_reference_transformer::gated_delta_rule_head_state::GatedDeltaRuleHeadState;
use mist_vector_operations::sigmoid::sigmoid;

use crate::bf16_rounding::Bf16Rounding;
use crate::convolution_case::ConvolutionCase;
use crate::cuda_kernels_tests_error::CudaKernelsTestsError;
use crate::delta_rule_case_sequence::DeltaRuleCaseSequence;
use crate::delta_rule_reference::DeltaRuleReference;
use crate::delta_rule_rounding_bound::DeltaRuleRoundingBound;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
use crate::rounding_error_bound::RoundingErrorBound;
use crate::token_gate_case::TokenGateCase;
use crate::token_gate_input_placement::TokenGateInputPlacement;

#[derive(Clone, Debug, PartialEq)]
pub struct GatedDeltaRuleCase {
    pub queries: Vec<f32>,
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
    pub token_gates: TokenGateCase,
    pub sequences: Vec<DeltaRuleCaseSequence>,
    pub token_count: NonZeroU32,
    pub sequence_slot_count: NonZeroU32,
    pub query_key_head_count: NonZeroU32,
    pub key_dimension: NonZeroU32,
    pub value_dimension: NonZeroU32,
}

impl GatedDeltaRuleCase {
    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of a sequence count that is zero or does not fit `u32`, of device memory that cannot be allocated, written or read, or of a kernel that does not run.
    pub fn kernel_outputs(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &CudaKernels,
        states: &CudaDeviceAllocation,
    ) -> Result<Vec<f64>, CudaKernelsTestsError> {
        let value_head_count = self.token_gates.value_head_count;
        let value_bytes = Bf16Dtype.encode_from_f32(&self.values);
        let queries = case_device_memory.uploaded(&Bf16Dtype.encode_from_f32(&self.queries))?;
        let keys = case_device_memory.uploaded(&Bf16Dtype.encode_from_f32(&self.keys))?;
        let query_or_key_width = self
            .query_key_head_count
            .checked_mul(self.key_dimension)
            .ok_or(CudaKernelsTestsError::CaseArithmeticOverflow)?;
        let value_width = value_head_count
            .checked_mul(self.value_dimension)
            .ok_or(CudaKernelsTestsError::CaseArithmeticOverflow)?;
        let first_value_column = query_or_key_width
            .checked_add(query_or_key_width.get())
            .ok_or(CudaKernelsTestsError::CaseArithmeticOverflow)?;
        let query_key_value_rows =
            case_device_memory
                .uploaded(&Bf16Dtype.encode_from_f32(
                    &self.query_key_value_rows(query_or_key_width, value_width)?,
                ))?;
        let companion_convolution = ConvolutionCase::zeroed_with_one_channel(
            self.token_count,
            self.sequences.clone(),
            self.sequence_slot_count,
        )?;
        let companion_convolution_states =
            companion_convolution.zeroed_states(case_device_memory)?;
        let token_gates = self
            .token_gates
            .uploaded_derivation(case_device_memory, TokenGateInputPlacement::SeparateRows)?;
        let outputs = case_device_memory.allocated(value_bytes.len())?;

        kernels
            .convolve_channels_and_derive_token_gates(ConvolveChannelsAndDeriveTokenGates {
                convolution: companion_convolution
                    .uploaded_convolution(case_device_memory, &companion_convolution_states)?,
                token_gates,
            })
            .map_err(CudaKernelsTestsError::KernelNotRun)?;
        kernels
            .gated_delta_rule_heads(GatedDeltaRuleHeads {
                token_inputs: DeltaRuleTokenInputs {
                    queries: *queries,
                    keys: *keys,
                    values: TokenRowColumns {
                        rows: *query_key_value_rows,
                        row_column_count: first_value_column
                            .checked_add(value_width.get())
                            .ok_or(CudaKernelsTestsError::CaseArithmeticOverflow)?,
                        first_column: first_value_column.get(),
                    },
                    token_gates: token_gates.token_gates,
                    token_count: self.token_count,
                },
                sequences: case_device_memory.uploaded_slotted_sequences(&self.sequences)?,
                states: DeltaRuleStates {
                    fragments: case_device_memory.uploaded_contiguous_recurrent_state_fragments(
                        states,
                        self.sequence_slot_count,
                        value_head_count,
                        self.delta_rule_head_state_byte_count()?,
                    )?,
                    value_head_count,
                    query_key_head_count: self.query_key_head_count,
                    key_dimension: self.key_dimension,
                    value_dimension: self.value_dimension,
                },
                outputs: *outputs,
            })
            .map_err(CudaKernelsTestsError::KernelNotRun)?;

        case_device_memory.downloaded(&outputs, &Bf16Dtype)
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of operands that are not whole BF16 values, of dimensions that do not fit `usize`, of a sequence token or head past the operands, or of arithmetic that overflows.
    pub fn reference(&self) -> Result<DeltaRuleReference, CudaKernelsTestsError> {
        let dimension = |value: NonZeroU32| {
            usize::try_from(value.get()).map_err(CudaKernelsTestsError::DimensionExceedsUsize)
        };
        let value_head_count = dimension(self.token_gates.value_head_count)?;
        let query_key_head_count = dimension(self.query_key_head_count)?;
        let key_dimension = dimension(self.key_dimension)?;
        let value_dimension = dimension(self.value_dimension)?;
        let operands = [
            Bf16Rounding::rounded_values(&self.queries)?,
            Bf16Rounding::rounded_values(&self.keys)?,
            Bf16Rounding::rounded_values(&self.values)?,
            Bf16Rounding::rounded_values(&self.token_gates.decay_inputs)?,
            Bf16Rounding::rounded_values(&self.token_gates.beta_inputs)?,
        ];
        let value_heads_per_query_key_head = value_head_count
            .checked_div(query_key_head_count)
            .ok_or(CudaKernelsTestsError::CaseArithmeticOverflow)?;
        let [_, _, values, _, _] = &operands;
        let mut outputs = vec![0.0; values.len()];
        let mut tolerances = vec![0.0; values.len()];

        for sequence in &self.sequences {
            for head in 0..value_head_count {
                let query_key_head = head
                    .checked_div(value_heads_per_query_key_head)
                    .ok_or(CudaKernelsTestsError::CaseArithmeticOverflow)?;

                self.replay_head(
                    sequence,
                    [head, query_key_head],
                    [
                        key_dimension,
                        value_dimension,
                        value_head_count,
                        query_key_head_count,
                    ],
                    &operands,
                    [&mut outputs, &mut tolerances],
                )?;
            }
        }

        Ok(DeltaRuleReference {
            outputs,
            tolerances,
        })
    }

    /// # Errors
    ///
    /// Returns [`CudaKernelsTestsError::DeviceMemoryNotAllocated`] or [`CudaKernelsTestsError::DeviceMemoryNotWritten`] when zeroed states cannot be placed on the device, or [`CudaKernelsTestsError::CaseArithmeticOverflow`] when their size overflows.
    pub fn zeroed_states(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
    ) -> Result<CudaDeviceAllocation, CudaKernelsTestsError> {
        self.delta_rule_head_state_byte_count()
            .and_then(|byte_count| {
                [
                    self.sequence_slot_count.get(),
                    self.token_gates.value_head_count.get(),
                ]
                .into_iter()
                .try_fold(byte_count, |byte_count, count| {
                    usize::try_from(count)
                        .ok()
                        .and_then(|count| byte_count.checked_mul(count))
                })
                .ok_or(CudaKernelsTestsError::CaseArithmeticOverflow)
            })
            .and_then(|byte_count| case_device_memory.uploaded(&vec![0; byte_count]))
    }

    fn delta_rule_head_state_byte_count(&self) -> Result<usize, CudaKernelsTestsError> {
        [self.key_dimension.get(), self.value_dimension.get()]
            .into_iter()
            .try_fold(size_of::<f32>(), |byte_count, dimension| {
                usize::try_from(dimension)
                    .ok()
                    .and_then(|dimension| byte_count.checked_mul(dimension))
            })
            .ok_or(CudaKernelsTestsError::CaseArithmeticOverflow)
    }

    fn query_key_value_rows(
        &self,
        query_or_key_width: NonZeroU32,
        value_width: NonZeroU32,
    ) -> Result<Vec<f32>, CudaKernelsTestsError> {
        let width = |width: NonZeroU32| {
            usize::try_from(width.get()).map_err(CudaKernelsTestsError::DimensionExceedsUsize)
        };
        let query_or_key_width = width(query_or_key_width)?;
        let value_width = width(value_width)?;
        let token_part = |elements: &[f32], width: usize, token_index: usize| {
            token_index
                .checked_mul(width)
                .and_then(|start| elements.get(start..start.checked_add(width)?))
                .map(<[f32]>::to_vec)
                .ok_or(CudaKernelsTestsError::TokenOperandMissing { token_index })
        };

        (0..width(self.token_count)?)
            .map(|token| {
                Ok([
                    token_part(&self.queries, query_or_key_width, token)?,
                    token_part(&self.keys, query_or_key_width, token)?,
                    token_part(&self.values, value_width, token)?,
                ]
                .concat())
            })
            .collect::<Result<Vec<Vec<f32>>, CudaKernelsTestsError>>()
            .map(|token_rows| token_rows.concat())
    }

    fn replay_head(
        &self,
        &DeltaRuleCaseSequence {
            token_start,
            token_count,
            ..
        }: &DeltaRuleCaseSequence,
        [head, query_key_head]: [usize; 2],
        [
            key_dimension,
            value_dimension,
            value_head_count,
            query_key_head_count,
        ]: [usize; 4],
        [queries, keys, values, decay_inputs, beta_inputs]: &[Vec<f64>; 5],
        [outputs, tolerances]: [&mut Vec<f64>; 2],
    ) -> Result<(), CudaKernelsTestsError> {
        let bf16_unit_roundoff = RoundingErrorBound::bf16_unit_roundoff();
        let f32_unit_roundoff = RoundingErrorBound::f32_unit_roundoff();
        let DeltaRuleRoundingBound {
            step_error_gamma,
            output_error_gamma,
        } = DeltaRuleRoundingBound::new(key_dimension)?;
        let mut state = GatedDeltaRuleHeadState::zeroed(key_dimension, value_dimension);
        let mut column_errors = vec![0.0; value_dimension];
        let vector = |values: &[f64],
                      index: usize,
                      width: usize|
         -> Result<Vec<f64>, CudaKernelsTestsError> {
            values
                .chunks_exact(width)
                .nth(index)
                .map(<[f64]>::to_vec)
                .ok_or(CudaKernelsTestsError::SlotHeadMissing { slot_head: index })
        };
        let scalar = |values: &[f64], index: usize| -> Result<f64, CudaKernelsTestsError> {
            values
                .get(index)
                .copied()
                .ok_or(CudaKernelsTestsError::SlotHeadMissing { slot_head: index })
        };

        (token_start..token_start.saturating_add(token_count)).try_for_each(|token| {
            let token =
                usize::try_from(token).map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;
            let query_key_index = token
                .checked_mul(query_key_head_count)
                .and_then(|index| index.checked_add(query_key_head))
                .ok_or(CudaKernelsTestsError::CaseArithmeticOverflow)?;
            let head_index = token
                .checked_mul(value_head_count)
                .and_then(|index| index.checked_add(head))
                .ok_or(CudaKernelsTestsError::CaseArithmeticOverflow)?;
            let query = vector(queries, query_key_index, key_dimension)?;
            let key = vector(keys, query_key_index, key_dimension)?;
            let value = vector(values, head_index, value_dimension)?;
            let decay = delta_rule_decay_factor(
                scalar(&self.token_gates.a_logs, head)?,
                scalar(&self.token_gates.dt_biases, head)?,
                scalar(decay_inputs, head_index)?,
            );
            let beta = sigmoid(scalar(beta_inputs, head_index)?);
            let key_norm = key
                .iter()
                .map(|element| element * element)
                .sum::<f64>()
                .sqrt();
            let query_norm = query
                .iter()
                .map(|element| element * element)
                .sum::<f64>()
                .sqrt();
            let norms_before = state.column_norms();
            let output = state.step(&query, &key, &value, decay, beta);
            let norms_after = state.column_norms();

            column_errors
                .iter_mut()
                .zip(norms_before.iter().zip(&norms_after).zip(&value))
                .for_each(|(column_error, ((norm_before, norm_after), value))| {
                    let computed_norm_before = norm_before + *column_error;
                    let step_error = step_error_gamma
                        * key_norm.mul_add(
                            computed_norm_before.mul_add(key_norm, value.abs()),
                            computed_norm_before,
                        );

                    *column_error = f32_unit_roundoff.mul_add(
                        norm_after + *column_error + step_error,
                        *column_error + step_error,
                    );
                });

            output
                .iter()
                .zip(column_errors.iter().zip(&norms_after))
                .enumerate()
                .try_for_each(|(column, (output_value, (column_error, norm_after)))| {
                    let index = head_index
                        .checked_mul(value_dimension)
                        .and_then(|index| index.checked_add(column))
                        .ok_or(CudaKernelsTestsError::CaseArithmeticOverflow)?;

                    outputs
                        .get_mut(index)
                        .zip(tolerances.get_mut(index))
                        .map(|(output_slot, tolerance_slot)| {
                            *output_slot = *output_value;
                            *tolerance_slot = bf16_unit_roundoff.mul_add(
                                output_value.abs(),
                                (1.0 + bf16_unit_roundoff)
                                    * query_norm
                                    * output_error_gamma
                                        .mul_add(norm_after + column_error, *column_error),
                            );
                        })
                        .ok_or(CudaKernelsTestsError::SlotHeadMissing { slot_head: index })
                })
        })
    }
}
