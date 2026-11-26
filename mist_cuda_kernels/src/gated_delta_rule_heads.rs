use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::delta_rule_gate_parameters::DeltaRuleGateParameters;
use crate::delta_rule_states::DeltaRuleStates;
use crate::delta_rule_token_inputs::DeltaRuleTokenInputs;
use crate::state_slot_sequences::StateSlotSequences;

#[derive(Clone, Copy, Debug)]
pub struct GatedDeltaRuleHeads<'allocations> {
    pub token_inputs: DeltaRuleTokenInputs<'allocations>,
    pub gate_parameters: DeltaRuleGateParameters<'allocations>,
    pub sequences: StateSlotSequences<'allocations>,
    pub states: DeltaRuleStates<'allocations>,
    pub outputs: &'allocations CudaDeviceRegion,
}
