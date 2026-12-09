use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;

use crate::gated_delta_rule_kernel::GatedDeltaRuleKernel;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeltaRuleInputPlannedLaunches {
    ConvolutionThenChunkCoefficients {
        convolution_and_token_gates: PlannedKernelLaunch<GatedDeltaRuleKernel>,
        head_normalization_and_chunk_coefficients: PlannedKernelLaunch<GatedDeltaRuleKernel>,
    },
    OneNewTokenPerSequence(PlannedKernelLaunch<GatedDeltaRuleKernel>),
}
