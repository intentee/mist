use mist_cuda_loaded_kernels::planned_kernel_launch::PlannedKernelLaunch;

use crate::cuda_kernel::CudaKernel;
use crate::delta_rule_input_planned_launches::DeltaRuleInputPlannedLaunches;

#[derive(Clone, Debug)]
pub struct RoundPlannedLaunches {
    pub delta_rule_inputs: Vec<DeltaRuleInputPlannedLaunches>,
    pub single_launches: Vec<PlannedKernelLaunch<CudaKernel>>,
}
