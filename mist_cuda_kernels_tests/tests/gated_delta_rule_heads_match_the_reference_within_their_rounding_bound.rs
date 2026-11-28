use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels_tests::delta_rule_case_sequence::DeltaRuleCaseSequence;
use mist_cuda_kernels_tests::gated_delta_rule_case::GatedDeltaRuleCase;
use mist_cuda_kernels_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernels_tests::token_gate_case::TokenGateCase;

#[test]
fn gated_delta_rule_heads_match_the_reference_within_their_rounding_bound() {
    let spread = |count: u32, multiplier: u32, scale: f32| -> Vec<f32> {
        (0..count)
            .map(|index| {
                (f32::from(u16::try_from(index.wrapping_mul(multiplier) % 2001).unwrap()) / 1000.0
                    - 1.0)
                    * scale
            })
            .collect()
    };
    let normalized_heads = |count: u32, multiplier: u32| -> Vec<f32> {
        spread(count, multiplier, 1.0)
            .as_chunks::<128>()
            .0
            .iter()
            .flat_map(|head| {
                let norm = head.iter().map(|value| value * value).sum::<f32>().sqrt();

                head.iter()
                    .map(move |value| value / norm)
                    .collect::<Vec<f32>>()
            })
            .collect()
    };
    let case = GatedDeltaRuleCase {
        queries: normalized_heads(1024, 7919),
        keys: normalized_heads(1024, 104_729),
        values: spread(512, 1_299_709, 1.0),
        token_gates: TokenGateCase {
            decay_inputs: spread(16, 15_485_863, 3.0),
            beta_inputs: spread(16, 32_452_843, 3.0),
            a_logs: vec![0.1, -0.5],
            dt_biases: vec![0.2, -0.1],
            value_head_count: NonZeroU32::new(2).unwrap(),
        },
        sequences: vec![
            DeltaRuleCaseSequence {
                token_start: 0,
                token_count: 3,
                sequence_slot: 1,
            },
            DeltaRuleCaseSequence {
                token_start: 3,
                token_count: 5,
                sequence_slot: 0,
            },
        ],
        token_count: NonZeroU32::new(8).unwrap(),
        sequence_slot_count: NonZeroU32::new(2).unwrap(),
        query_key_head_count: NonZeroU32::MIN,
        key_dimension: NonZeroU32::new(128).unwrap(),
        value_dimension: NonZeroU32::new(32).unwrap(),
    };
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let device = kernels.device();
    let case_device_memory = KernelCaseDeviceMemory { device };
    let states = case.zeroed_states(case_device_memory).unwrap();
    let kernel_outputs = case
        .kernel_outputs(case_device_memory, &kernels, &states)
        .unwrap();
    let reference = case.reference().unwrap();

    assert_eq!(
        kernel_outputs
            .iter()
            .zip(reference.outputs.iter().zip(&reference.tolerances))
            .enumerate()
            .filter(|(_, (kernel_value, (reference_value, tolerance)))| {
                (*kernel_value - *reference_value).abs() > **tolerance
            })
            .map(|(index, _)| index)
            .collect::<Vec<usize>>(),
        Vec::<usize>::new()
    );
}
