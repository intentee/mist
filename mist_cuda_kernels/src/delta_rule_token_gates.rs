use std::num::NonZeroU32;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_delta_rule_token_gate::delta_rule_token_gate::DeltaRuleTokenGate;

use crate::buffer_requirement::BufferRequirement;
use crate::count_expression::CountExpression;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::delta_rule_gate_parameters::DeltaRuleGateParameters;
use crate::kernel_buffer_argument::KernelBufferArgument;

#[derive(Clone, Copy, Debug)]
pub struct DeltaRuleTokenGates<TCount = NonZeroU32> {
    pub decay_inputs: CudaDeviceRegion,
    pub beta_inputs: CudaDeviceRegion,
    pub gate_parameters: DeltaRuleGateParameters,
    pub token_count: TCount,
    pub value_head_count: NonZeroU32,
    pub token_gates: CudaDeviceRegion,
}

impl<TCount: CountExpression> DeltaRuleTokenGates<TCount> {
    #[must_use]
    pub fn resolve(self, counts: TCount::Counts) -> DeltaRuleTokenGates {
        let Self {
            decay_inputs,
            beta_inputs,
            gate_parameters,
            token_count,
            value_head_count,
            token_gates,
        } = self;

        DeltaRuleTokenGates {
            decay_inputs,
            beta_inputs,
            gate_parameters,
            token_count: token_count.resolve(counts),
            value_head_count,
            token_gates,
        }
    }
}

impl DeltaRuleTokenGates {
    pub(crate) const fn saturating_token_head_count(&self) -> u32 {
        self.token_count
            .get()
            .saturating_mul(self.value_head_count.get())
    }

    pub(crate) fn validate(&self) -> Result<(), CudaKernelsError> {
        let &Self {
            decay_inputs,
            beta_inputs,
            gate_parameters: DeltaRuleGateParameters { a_logs, dt_biases },
            token_count,
            value_head_count,
            token_gates,
        } = self;
        let [token_count, value_head_count] = [token_count.get(), value_head_count.get()];
        let gate_input_byte_count =
            checked_region_byte_count(&[token_count, value_head_count], size_of::<u16>());
        let gate_parameter_byte_count =
            checked_region_byte_count(&[value_head_count], size_of::<f64>());

        token_count
            .checked_mul(value_head_count)
            .map(|_| ())
            .ok_or(
                CudaKernelsError::DeltaRuleTokenGatesTokenHeadCountExceedsU32 {
                    token_count,
                    value_head_count,
                },
            )
            .and_then(|()| {
                [
                    BufferRequirement {
                        argument: KernelBufferArgument::DeltaRuleTokenGatesDecayInputs,
                        allocation: decay_inputs,
                        required_byte_count: gate_input_byte_count,
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::DeltaRuleTokenGatesBetaInputs,
                        allocation: beta_inputs,
                        required_byte_count: gate_input_byte_count,
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::DeltaRuleTokenGatesALogs,
                        allocation: a_logs,
                        required_byte_count: gate_parameter_byte_count,
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::DeltaRuleTokenGatesDtBiases,
                        allocation: dt_biases,
                        required_byte_count: gate_parameter_byte_count,
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::DeltaRuleTokenGatesTokenGates,
                        allocation: token_gates,
                        required_byte_count: checked_region_byte_count(
                            &[token_count, value_head_count],
                            size_of::<DeltaRuleTokenGate>(),
                        ),
                    },
                ]
                .into_iter()
                .try_for_each(BufferRequirement::ensure_satisfied)
            })
    }
}
