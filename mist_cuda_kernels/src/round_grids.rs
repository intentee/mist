use crate::delta_rule_input_grids::DeltaRuleInputGrids;
use crate::planned_kernel_launch::PlannedKernelLaunch;

#[derive(Clone, Debug)]
pub struct RoundGrids {
    pub delta_rule_inputs: Vec<DeltaRuleInputGrids>,
    pub launches: Vec<PlannedKernelLaunch>,
}
