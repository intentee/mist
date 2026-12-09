use std::iter;
use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_gated_delta_rule_kernels::delta_rule_head_normalization::DeltaRuleHeadNormalization;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::delta_rule_case_sequence::DeltaRuleCaseSequence;
use mist_cuda_kernel_families_tests::gated_delta_rule_case::GatedDeltaRuleCase;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::token_gate_case::TokenGateCase;

#[test]
fn gated_delta_rule_heads_output_is_identical_when_a_sequence_is_split_across_launches() {
    let spread = |count: u32, multiplier: u32, scale: f32| -> Vec<f32> {
        (0..count)
            .map(|index| {
                (f32::from(u16::try_from(index.wrapping_mul(multiplier) % 2001).unwrap()) / 1000.0
                    - 1.0)
                    * scale
            })
            .collect()
    };
    let total_tokens: u32 = 61;
    let queries = spread(total_tokens * 32, 7919, 1.0);
    let keys = spread(total_tokens * 32, 104_729, 1.0);
    let values = spread(total_tokens * 64, 1_299_709, 1.0);
    let decay_inputs = spread(total_tokens * 2, 15_485_863, 3.0);
    let beta_inputs = spread(total_tokens * 2, 32_452_843, 3.0);
    let case_of = |first_token: u32, token_count: u32| {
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
            sequence_slot_count: NonZeroU32::MIN,
            query_key_head_count: NonZeroU32::MIN,
            key_dimension: NonZeroU32::new(32).unwrap(),
            value_dimension: NonZeroU32::new(32).unwrap(),
        }
    };
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let outputs_and_state_of_launches = |launch_token_counts: &[u32]| -> Vec<u64> {
        let states = case_of(0, 1).zeroed_states(case_device_memory).unwrap();
        let mut observations: Vec<u64> = Vec::new();
        let mut first_token = 0;

        for &token_count in launch_token_counts
            .iter()
            .chain(iter::once(&(total_tokens - 29)))
        {
            observations.extend(
                case_of(first_token, token_count)
                    .run_kernels(case_device_memory, &kernels, &states)
                    .unwrap()
                    .outputs
                    .into_iter()
                    .map(f64::to_bits),
            );
            first_token += token_count;
        }

        observations.extend(
            case_of(0, 1)
                .state_matrix_bytes(case_device_memory, &states)
                .unwrap()
                .into_iter()
                .map(u64::from),
        );

        observations
    };
    let whole = outputs_and_state_of_launches(&[29]);

    assert_eq!(
        [
            outputs_and_state_of_launches(&[1; 29]),
            outputs_and_state_of_launches(&[13, 2, 6, 8]),
        ],
        [whole.clone(), whole]
    );
}
