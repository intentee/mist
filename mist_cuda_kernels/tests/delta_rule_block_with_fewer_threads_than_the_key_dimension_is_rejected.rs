use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::delta_rule_states::DeltaRuleStates;
use mist_cuda_kernels::delta_rule_token_inputs::DeltaRuleTokenInputs;
use mist_cuda_kernels::gated_delta_rule_heads::GatedDeltaRuleHeads;
use mist_cuda_kernels::recurrent_state_fragments::RecurrentStateFragments;
use mist_cuda_kernels::slotted_sequences::SlottedSequences;
use mist_cuda_kernels::token_row_columns::TokenRowColumns;

#[test]
fn delta_rule_block_with_fewer_threads_than_the_key_dimension_is_rejected() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let device = kernels.device();
    let allocation = device.allocate_memory(8).unwrap();

    assert!(matches!(
        kernels.gated_delta_rule_heads(GatedDeltaRuleHeads {
            token_inputs: DeltaRuleTokenInputs {
                queries: *allocation,
                keys: *allocation,
                values: TokenRowColumns {
                    rows: *allocation,
                    row_column_count: NonZeroU32::MIN,
                    first_column: 0,
                },
                token_gates: *allocation,
                token_count: NonZeroU32::MIN,
            },
            sequences: SlottedSequences {
                token_starts: *allocation,
                token_counts: *allocation,
                sequence_slots: *allocation,
                sequence_count: NonZeroU32::MIN,
            },
            states: DeltaRuleStates {
                fragments: RecurrentStateFragments {
                    addresses: *allocation,
                    sequence_slot_count: NonZeroU32::MIN,
                    fragments_per_sequence_slot: NonZeroU32::MIN,
                    first_fragment: 0,
                },
                value_head_count: NonZeroU32::MIN,
                query_key_head_count: NonZeroU32::MIN,
                key_dimension: NonZeroU32::new(128).unwrap(),
                value_dimension: NonZeroU32::new(4).unwrap(),
            },
            outputs: *allocation,
        }),
        Err(
            CudaKernelsError::GatedDeltaRuleHeadsBlockThreadsFewerThanKeyDimension {
                block_thread_count: 32,
                key_dimension: 128,
            }
        )
    ));
}
