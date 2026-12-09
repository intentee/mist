use std::num::NonZeroU32;

use mist_cuda_gated_delta_rule_kernels::delta_rule_decay_parameters::DeltaRuleDecayParameters;
use mist_cuda_gated_delta_rule_kernels::delta_rule_token_gate_inputs::DeltaRuleTokenGateInputs;
use mist_cuda_gated_delta_rule_kernels::derive_delta_rule_token_gates::DeriveDeltaRuleTokenGates;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;
use mist_delta_rule_token_gate::delta_rule_token_gate::DeltaRuleTokenGate;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;

use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
use crate::kernel_families_tests_error::KernelFamiliesTestsError;
use crate::token_gate_input_placement::TokenGateInputPlacement;

#[derive(Clone, Debug, PartialEq)]
pub struct TokenGateCase {
    pub decay_inputs: Vec<f32>,
    pub beta_inputs: Vec<f32>,
    pub a_logs: Vec<f64>,
    pub dt_biases: Vec<f64>,
    pub value_head_count: NonZeroU32,
}

impl TokenGateCase {
    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of a token gate count that overflows `usize`.
    pub fn zeroed(
        token_count: NonZeroU32,
        value_head_count: NonZeroU32,
    ) -> Result<Self, KernelFamiliesTestsError> {
        let head_count = usize::try_from(value_head_count.get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;
        let gate_count = usize::try_from(token_count.get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?
            .checked_mul(head_count)
            .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)?;

        Ok(Self {
            decay_inputs: vec![0.0; gate_count],
            beta_inputs: vec![0.0; gate_count],
            a_logs: vec![0.0; head_count],
            dt_biases: vec![0.0; head_count],
            value_head_count,
        })
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of device memory that cannot be allocated or written, or of a token gate count that overflows.
    pub fn uploaded_derivation(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        placement: TokenGateInputPlacement,
    ) -> Result<DeriveDeltaRuleTokenGates, KernelFamiliesTestsError> {
        let token_count = self.token_count()?;
        let gate_inputs = self.uploaded_gate_inputs(case_device_memory, placement)?;
        let decay_rates = case_device_memory.uploaded(&Self::f64_bytes(
            &self
                .a_logs
                .iter()
                .map(|a_log| a_log.exp())
                .collect::<Vec<f64>>(),
        ))?;
        let dt_biases = case_device_memory.uploaded(&Self::f64_bytes(&self.dt_biases))?;
        let token_gates = case_device_memory.allocated(
            self.decay_inputs
                .len()
                .checked_mul(size_of::<DeltaRuleTokenGate>())
                .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)?,
        )?;

        Ok(DeriveDeltaRuleTokenGates {
            gate_inputs,
            decay_parameters: DeltaRuleDecayParameters {
                decay_rates: *decay_rates,
                dt_biases: *dt_biases,
            },
            token_count,
            value_head_count: self.value_head_count,
            token_gates: *token_gates,
        })
    }

    fn f64_bytes(values: &[f64]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    fn token_count(&self) -> Result<NonZeroU32, KernelFamiliesTestsError> {
        let head_count = usize::try_from(self.value_head_count.get())
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;
        let whole_tokens = |inputs: &[f32]| {
            inputs
                .len()
                .is_multiple_of(head_count)
                .then(|| inputs.len().checked_div(head_count))
                .flatten()
                .ok_or_else(|| KernelFamiliesTestsError::TokenGateInputsNotWholeTokens {
                    input_count: inputs.len(),
                    value_head_count: self.value_head_count.get(),
                })
        };
        let decay_token_count = whole_tokens(&self.decay_inputs)?;
        let beta_token_count = whole_tokens(&self.beta_inputs)?;

        if decay_token_count != beta_token_count {
            return Err(KernelFamiliesTestsError::TokenGateInputTokenCountsDiffer {
                decay_token_count,
                beta_token_count,
            });
        }

        u32::try_from(decay_token_count)
            .ok()
            .and_then(NonZeroU32::new)
            .ok_or(KernelFamiliesTestsError::TokenCountNotNonZeroU32)
    }

    fn uploaded_gate_inputs(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        placement: TokenGateInputPlacement,
    ) -> Result<DeltaRuleTokenGateInputs, KernelFamiliesTestsError> {
        let value_head_count = self.value_head_count;

        match placement {
            TokenGateInputPlacement::SeparateRows => {
                let decay_rows =
                    case_device_memory.uploaded(&Bf16Dtype.encode_from_f32(&self.decay_inputs))?;
                let beta_rows =
                    case_device_memory.uploaded(&Bf16Dtype.encode_from_f32(&self.beta_inputs))?;

                Ok(DeltaRuleTokenGateInputs {
                    decay_inputs: TokenRowColumns {
                        rows: *decay_rows,
                        row_column_count: value_head_count,
                        first_column: 0,
                    },
                    beta_inputs: TokenRowColumns {
                        rows: *beta_rows,
                        row_column_count: value_head_count,
                        first_column: 0,
                    },
                })
            }
            TokenGateInputPlacement::BetaThenDecayColumnsOfOneRow => {
                let head_count = usize::try_from(value_head_count.get())
                    .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)?;
                let row_column_count = value_head_count
                    .checked_add(value_head_count.get())
                    .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)?;
                let rows = case_device_memory.uploaded(
                    &Bf16Dtype.encode_from_f32(
                        &self
                            .beta_inputs
                            .chunks(head_count)
                            .zip(self.decay_inputs.chunks(head_count))
                            .flat_map(|(token_beta_inputs, token_decay_inputs)| {
                                token_beta_inputs.iter().chain(token_decay_inputs)
                            })
                            .copied()
                            .collect::<Vec<f32>>(),
                    ),
                )?;

                Ok(DeltaRuleTokenGateInputs {
                    decay_inputs: TokenRowColumns {
                        rows: *rows,
                        row_column_count,
                        first_column: value_head_count.get(),
                    },
                    beta_inputs: TokenRowColumns {
                        rows: *rows,
                        row_column_count,
                        first_column: 0,
                    },
                })
            }
        }
    }
}
