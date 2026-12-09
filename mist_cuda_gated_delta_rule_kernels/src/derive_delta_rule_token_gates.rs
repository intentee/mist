use std::num::NonZeroU32;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::without_buffers::WithoutBuffers;
use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_kernel_buffer_argument_checks::buffer_argument_required_bytes::BufferArgumentRequiredBytes;
use mist_delta_rule_token_gate::delta_rule_token_gate::DeltaRuleTokenGate;

use crate::delta_rule_decay_parameters::DeltaRuleDecayParameters;
use crate::delta_rule_token_gate_inputs::DeltaRuleTokenGateInputs;
use crate::gated_delta_rule_buffer_argument::GatedDeltaRuleBufferArgument;
use crate::gated_delta_rule_kernels_error::GatedDeltaRuleKernelsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeriveDeltaRuleTokenGates<TCount = NonZeroU32> {
    pub gate_inputs: DeltaRuleTokenGateInputs,
    pub decay_parameters: DeltaRuleDecayParameters,
    pub token_count: TCount,
    pub value_head_count: NonZeroU32,
    pub token_gates: CudaDeviceRegion,
}

impl<TCount: CountExpression> DeriveDeltaRuleTokenGates<TCount> {
    #[must_use]
    pub fn resolve(self, counts: &TCount::RoundCounts) -> DeriveDeltaRuleTokenGates {
        let Self {
            gate_inputs,
            decay_parameters,
            token_count,
            value_head_count,
            token_gates,
        } = self;

        DeriveDeltaRuleTokenGates {
            gate_inputs,
            decay_parameters,
            token_count: token_count.resolve(counts),
            value_head_count,
            token_gates,
        }
    }
}

impl DeriveDeltaRuleTokenGates {
    pub(crate) const fn saturating_token_gate_count(&self) -> u32 {
        self.token_count
            .get()
            .saturating_mul(self.value_head_count.get())
    }

    pub(crate) fn validate(&self) -> Result<(), GatedDeltaRuleKernelsError> {
        let &Self {
            gate_inputs:
                DeltaRuleTokenGateInputs {
                    decay_inputs,
                    beta_inputs,
                },
            decay_parameters:
                DeltaRuleDecayParameters {
                    decay_rates,
                    dt_biases,
                },
            token_count,
            value_head_count,
            token_gates,
        } = self;
        let gate_parameter_byte_count =
            checked_region_byte_count(&[value_head_count.get()], size_of::<f64>());
        let token_gate_count_overflow =
            GatedDeltaRuleKernelsError::DeriveDeltaRuleTokenGatesTokenGateCountExceedsU32 {
                token_count: token_count.get(),
                value_head_count: value_head_count.get(),
            };

        token_count
            .get()
            .checked_mul(value_head_count.get())
            .map(|_| ())
            .ok_or(token_gate_count_overflow)
            .and_then(|()| {
                decay_inputs
                    .ensure_holds(
                        GatedDeltaRuleBufferArgument::DeriveDeltaRuleTokenGatesDecayInputs,
                        token_count,
                        u64::from(value_head_count.get()),
                        size_of::<u16>(),
                    )
                    .map_err(GatedDeltaRuleKernelsError::BufferArgumentRejected)
            })
            .and_then(|()| {
                beta_inputs
                    .ensure_holds(
                        GatedDeltaRuleBufferArgument::DeriveDeltaRuleTokenGatesBetaInputs,
                        token_count,
                        u64::from(value_head_count.get()),
                        size_of::<u16>(),
                    )
                    .map_err(GatedDeltaRuleKernelsError::BufferArgumentRejected)
            })
            .and_then(|()| {
                [
                    BufferArgumentRequiredBytes {
                        argument: GatedDeltaRuleBufferArgument::DeriveDeltaRuleTokenGatesDecayRates,
                        allocation: decay_rates,
                        required_byte_count: gate_parameter_byte_count,
                    },
                    BufferArgumentRequiredBytes {
                        argument: GatedDeltaRuleBufferArgument::DeriveDeltaRuleTokenGatesDtBiases,
                        allocation: dt_biases,
                        required_byte_count: gate_parameter_byte_count,
                    },
                    BufferArgumentRequiredBytes {
                        argument: GatedDeltaRuleBufferArgument::DeriveDeltaRuleTokenGatesTokenGates,
                        allocation: token_gates,
                        required_byte_count: checked_region_byte_count(
                            &[token_count.get(), value_head_count.get()],
                            size_of::<DeltaRuleTokenGate>(),
                        ),
                    },
                ]
                .into_iter()
                .try_for_each(BufferArgumentRequiredBytes::ensure_satisfied)
                .map_err(GatedDeltaRuleKernelsError::BufferArgumentRejected)
            })
    }
}

impl<TCount> WithoutBuffers for DeriveDeltaRuleTokenGates<TCount> {
    fn without_buffers(self) -> Self {
        Self {
            gate_inputs: self.gate_inputs.without_buffers(),
            decay_parameters: self.decay_parameters.without_buffers(),
            token_gates: self.token_gates.without_buffers(),
            ..self
        }
    }
}
