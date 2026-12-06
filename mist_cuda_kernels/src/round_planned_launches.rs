use crate::delta_rule_input_planned_launches::DeltaRuleInputPlannedLaunches;
use crate::planned_kernel_launch::PlannedKernelLaunch;

#[derive(Clone, Debug)]
pub struct RoundPlannedLaunches {
    pub delta_rule_inputs: Vec<DeltaRuleInputPlannedLaunches>,
    pub single_launches: Vec<PlannedKernelLaunch>,
}
