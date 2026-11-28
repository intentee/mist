use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels_tests::delta_rule_case_sequence::DeltaRuleCaseSequence;
use mist_cuda_kernels_tests::gated_delta_rule_case::GatedDeltaRuleCase;
use mist_cuda_kernels_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernels_tests::token_gate_case::TokenGateCase;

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
    let queries = spread(160, 7919, 0.2);
    let keys = spread(160, 104_729, 0.2);
    let values = spread(320, 1_299_709, 1.0);
    let decay_inputs = spread(10, 15_485_863, 3.0);
    let beta_inputs = spread(10, 32_452_843, 3.0);
    let case_of = |first_token: usize, token_count: u32| {
        let token_range = |values: &[f32], per_token: usize| -> Vec<f32> {
            values
                .get(first_token * per_token..(first_token + token_count as usize) * per_token)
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
                a_logs: vec![0.1, -0.5],
                dt_biases: vec![0.2, -0.1],
                value_head_count: NonZeroU32::new(2).unwrap(),
            },
            sequences: vec![DeltaRuleCaseSequence {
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
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let device = kernels.device();
    let case_device_memory = KernelCaseDeviceMemory { device };
    let whole_case = case_of(0, 5);
    let whole_states = whole_case.zeroed_states(case_device_memory).unwrap();
    let whole = whole_case
        .kernel_outputs(case_device_memory, &kernels, &whole_states)
        .unwrap();
    let split_states = whole_case.zeroed_states(case_device_memory).unwrap();
    let split = [case_of(0, 2), case_of(2, 3)]
        .iter()
        .flat_map(|case| {
            case.kernel_outputs(case_device_memory, &kernels, &split_states)
                .unwrap()
        })
        .collect::<Vec<f64>>();

    assert_eq!(
        split
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<u64>>(),
        whole
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<u64>>()
    );
}
