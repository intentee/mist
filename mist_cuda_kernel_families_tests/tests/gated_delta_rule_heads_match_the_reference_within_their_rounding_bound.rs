use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_gated_delta_rule_kernels::delta_rule_head_normalization::DeltaRuleHeadNormalization;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::delta_rule_case_sequence::DeltaRuleCaseSequence;
use mist_cuda_kernel_families_tests::gated_delta_rule_case::GatedDeltaRuleCase;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::token_gate_case::TokenGateCase;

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
    let token_count: u32 = 67;
    let case = GatedDeltaRuleCase {
        queries: spread(token_count * 2 * 128, 7919, 1.0),
        keys: spread(token_count * 2 * 128, 104_729, 1.0),
        values: spread(token_count * 4 * 64, 1_299_709, 1.0),
        token_gates: TokenGateCase {
            decay_inputs: spread(token_count * 4, 15_485_863, 3.0),
            beta_inputs: spread(token_count * 4, 32_452_843, 3.0),
            a_logs: vec![-4.0, 0.1, -3.0, -0.5],
            dt_biases: vec![0.2, -0.1, 0.0, 0.3],
            value_head_count: NonZeroU32::new(4).unwrap(),
        },
        normalization: DeltaRuleHeadNormalization {
            epsilon: 1e-6,
            query_scale: 1.0 / 128.0_f64.sqrt(),
        },
        sequences: vec![
            DeltaRuleCaseSequence {
                first_position: 0,
                token_start: 0,
                token_count: 40,
                sequence_slot: 1,
            },
            DeltaRuleCaseSequence {
                first_position: 5,
                token_start: 40,
                token_count: 27,
                sequence_slot: 0,
            },
        ],
        token_count: NonZeroU32::new(token_count).unwrap(),
        sequence_slot_count: NonZeroU32::new(2).unwrap(),
        query_key_head_count: NonZeroU32::new(2).unwrap(),
        key_dimension: NonZeroU32::new(128).unwrap(),
        value_dimension: NonZeroU32::new(64).unwrap(),
    };
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let states = case.zeroed_states(case_device_memory).unwrap();
    let run = case
        .run_kernels(case_device_memory, &kernels, &states)
        .unwrap();
    let reference = case.recurrence_reference(&run).unwrap();

    assert_eq!(
        run.outputs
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
