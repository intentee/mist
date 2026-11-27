use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::delta_rule_gate_parameters::DeltaRuleGateParameters;
use mist_cuda_kernels::delta_rule_states::DeltaRuleStates;
use mist_cuda_kernels::delta_rule_token_inputs::DeltaRuleTokenInputs;
use mist_cuda_kernels::gated_delta_rule_heads::GatedDeltaRuleHeads;
use mist_cuda_kernels::state_slot_sequences::StateSlotSequences;

#[test]
fn delta_rule_value_dimension_not_split_into_whole_column_blocks_is_rejected() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let device = kernels.device();
    let allocation = device.allocate_memory(8).unwrap();

    assert!(matches!(
        kernels.gated_delta_rule_heads(GatedDeltaRuleHeads {
            token_inputs: DeltaRuleTokenInputs {
                queries: *allocation,
                keys: *allocation,
                values: *allocation,
                decay_inputs: *allocation,
                beta_inputs: *allocation,
                token_count: NonZeroU32::MIN,
            },
            gate_parameters: DeltaRuleGateParameters {
                a_logs: *allocation,
                dt_biases: *allocation,
            },
            sequences: StateSlotSequences {
                token_starts: *allocation,
                token_counts: *allocation,
                state_slots: *allocation,
                sequence_count: NonZeroU32::MIN,
            },
            states: DeltaRuleStates {
                states: *allocation,
                state_slot_count: NonZeroU32::MIN,
                value_head_count: NonZeroU32::MIN,
                query_key_head_count: NonZeroU32::MIN,
                key_dimension: NonZeroU32::new(32).unwrap(),
                value_dimension: NonZeroU32::new(1025).unwrap(),
            },
            outputs: *allocation,
        }),
        Err(
            CudaKernelsError::GatedDeltaRuleHeadsValueDimensionNotWholeColumnBlocks {
                value_dimension: 1025,
                ..
            }
        )
    ));
}
