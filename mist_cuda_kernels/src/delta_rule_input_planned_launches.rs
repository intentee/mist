use crate::planned_kernel_launch::PlannedKernelLaunch;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeltaRuleInputPlannedLaunches {
    ConvolutionThenChunkCoefficients {
        convolution_and_token_gates: PlannedKernelLaunch,
        head_normalization_and_chunk_coefficients: PlannedKernelLaunch,
    },
    OneNewTokenPerSequence(PlannedKernelLaunch),
}
