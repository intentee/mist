use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;

use crate::cuda_kernel::CudaKernel;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeltaRuleInputPlannedLaunches {
    ConvolutionThenChunkCoefficients {
        convolution_and_token_gates: PlannedKernelLaunch<CudaKernel>,
        head_normalization_and_chunk_coefficients: PlannedKernelLaunch<CudaKernel>,
    },
    OneNewTokenPerSequence(PlannedKernelLaunch<CudaKernel>),
}
