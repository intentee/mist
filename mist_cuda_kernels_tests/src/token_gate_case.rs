use std::num::NonZeroU32;

use mist_cuda_kernels::delta_rule_decay_parameters::DeltaRuleDecayParameters;
use mist_cuda_kernels::derive_delta_rule_token_gates::DeriveDeltaRuleTokenGates;
use mist_delta_rule_token_gate::delta_rule_token_gate::DeltaRuleTokenGate;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;

use crate::cuda_kernels_tests_error::CudaKernelsTestsError;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;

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
    /// Returns the [`CudaKernelsTestsError`] of a token gate count that overflows `usize`.
    pub fn zeroed(
        token_count: NonZeroU32,
        value_head_count: NonZeroU32,
    ) -> Result<Self, CudaKernelsTestsError> {
        let head_count = usize::try_from(value_head_count.get())
            .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;
        let gate_count = usize::try_from(token_count.get())
            .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?
            .checked_mul(head_count)
            .ok_or(CudaKernelsTestsError::CaseArithmeticOverflow)?;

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
    /// Returns the [`CudaKernelsTestsError`] of device memory that cannot be allocated or written, or of a token gate count that overflows.
    pub fn uploaded_derivation(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
    ) -> Result<DeriveDeltaRuleTokenGates, CudaKernelsTestsError> {
        let token_count = self.token_count()?;
        let decay_inputs =
            case_device_memory.uploaded(&Bf16Dtype.encode_from_f32(&self.decay_inputs))?;
        let beta_inputs =
            case_device_memory.uploaded(&Bf16Dtype.encode_from_f32(&self.beta_inputs))?;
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
                .ok_or(CudaKernelsTestsError::CaseArithmeticOverflow)?,
        )?;

        Ok(DeriveDeltaRuleTokenGates {
            decay_inputs: *decay_inputs,
            beta_inputs: *beta_inputs,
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

    fn token_count(&self) -> Result<NonZeroU32, CudaKernelsTestsError> {
        let head_count = usize::try_from(self.value_head_count.get())
            .map_err(CudaKernelsTestsError::DimensionExceedsUsize)?;
        let whole_tokens = |inputs: &[f32]| {
            inputs
                .len()
                .is_multiple_of(head_count)
                .then(|| inputs.len().checked_div(head_count))
                .flatten()
                .ok_or_else(|| CudaKernelsTestsError::TokenGateInputsNotWholeTokens {
                    input_count: inputs.len(),
                    value_head_count: self.value_head_count.get(),
                })
        };
        let decay_token_count = whole_tokens(&self.decay_inputs)?;
        let beta_token_count = whole_tokens(&self.beta_inputs)?;

        if decay_token_count != beta_token_count {
            return Err(CudaKernelsTestsError::TokenGateInputTokenCountsDiffer {
                decay_token_count,
                beta_token_count,
            });
        }

        u32::try_from(decay_token_count)
            .ok()
            .and_then(NonZeroU32::new)
            .ok_or(CudaKernelsTestsError::TokenCountNotNonZeroU32)
    }
}
