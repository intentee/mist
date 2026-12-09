use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_gated_delta_rule_kernels::delta_rule_head_normalization::DeltaRuleHeadNormalization;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::delta_rule_case_sequence::DeltaRuleCaseSequence;
use mist_cuda_kernel_families_tests::gated_delta_rule_case::GatedDeltaRuleCase;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::token_gate_case::TokenGateCase;

#[test]
fn delta_rule_mid_segment_snapshots_equal_the_states_of_launches_ending_at_them() {
    let spread = |count: u32, multiplier: u32, scale: f32| -> Vec<f32> {
        (0..count)
            .map(|index| {
                (f32::from(u16::try_from(index.wrapping_mul(multiplier) % 2001).unwrap()) / 1000.0
                    - 1.0)
                    * scale
            })
            .collect()
    };
    let queries = spread(93 * 32, 7919, 1.0);
    let keys = spread(93 * 32, 104_729, 1.0);
    let values = spread(93 * 64, 1_299_709, 1.0);
    let decay_inputs = spread(93 * 2, 15_485_863, 3.0);
    let beta_inputs = spread(93 * 2, 32_452_843, 3.0);
    let case_of = |first_token: u32, token_count: u32, sequence_slot_count: u32| {
        let token_range = |values: &[f32], per_token: u32| -> Vec<f32> {
            values
                .get(
                    (first_token * per_token) as usize
                        ..((first_token + token_count) * per_token) as usize,
                )
                .unwrap()
                .to_vec()
        };

        GatedDeltaRuleCase {
            queries: token_range(&queries, 32),
            keys: token_range(&keys, 32),
            values: token_range(&values, 64),
            token_gates: TokenGateCase {
                decay_inputs: token_range(&decay_inputs, 2),
                beta_inputs: token_range(&beta_inputs, 2),
                a_logs: vec![-4.0, -3.0],
                dt_biases: vec![0.2, -0.1],
                value_head_count: NonZeroU32::new(2).unwrap(),
            },
            normalization: DeltaRuleHeadNormalization {
                epsilon: 1e-6,
                query_scale: 0.25,
            },
            sequences: vec![DeltaRuleCaseSequence {
                first_position: 3 + first_token,
                token_start: 0,
                token_count,
                sequence_slot: 0,
            }],
            token_count: NonZeroU32::new(token_count).unwrap(),
            sequence_slot_count: NonZeroU32::new(sequence_slot_count).unwrap(),
            query_key_head_count: NonZeroU32::MIN,
            key_dimension: NonZeroU32::new(32).unwrap(),
            value_dimension: NonZeroU32::new(32).unwrap(),
        }
    };
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let state_after_first_tokens = |token_count: u32| -> Vec<u8> {
        let case = case_of(0, token_count, 1);
        let states = case.zeroed_states(case_device_memory).unwrap();

        case.run_kernels(case_device_memory, &kernels, &states)
            .unwrap();

        case.state_matrix_bytes(case_device_memory, &states)
            .unwrap()
    };
    let states = case_of(0, 1, 1).zeroed_states(case_device_memory).unwrap();
    let snapshot_states_of_launch = |first_token: u32, token_count: u32, offsets: Vec<u32>| {
        let snapshot_case = case_of(0, 1, u32::try_from(offsets.len()).unwrap());
        let snapshot_states = snapshot_case.zeroed_states(case_device_memory).unwrap();

        case_of(first_token, token_count, 1)
            .run_kernels_saving_mid_segment_snapshots(
                case_device_memory,
                &kernels,
                &states,
                case_device_memory
                    .uploaded_mid_segment_snapshot_saves(
                        &[offsets],
                        snapshot_states.fragments.addresses,
                    )
                    .unwrap(),
            )
            .unwrap();

        snapshot_case
            .state_matrix_bytes(case_device_memory, &snapshot_states)
            .unwrap()
    };

    assert_eq!(
        [
            snapshot_states_of_launch(0, 29, vec![13]),
            snapshot_states_of_launch(29, 48, vec![16, 32]),
        ]
        .concat(),
        [
            state_after_first_tokens(13),
            state_after_first_tokens(45),
            state_after_first_tokens(61),
        ]
        .concat()
    );
}
