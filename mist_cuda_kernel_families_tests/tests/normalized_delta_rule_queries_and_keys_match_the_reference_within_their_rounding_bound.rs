use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_gated_delta_rule_kernels::delta_rule_head_normalization::DeltaRuleHeadNormalization;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::delta_rule_case_sequence::DeltaRuleCaseSequence;
use mist_cuda_kernel_families_tests::gated_delta_rule_case::GatedDeltaRuleCase;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::token_gate_case::TokenGateCase;

#[test]
fn normalized_delta_rule_queries_and_keys_match_the_reference_within_their_rounding_bound() {
    let spread = |count: u32, multiplier: u32, scale: f32| -> Vec<f32> {
        (0..count)
            .map(|index| {
                (f32::from(u16::try_from(index.wrapping_mul(multiplier) % 2001).unwrap()) / 1000.0
                    - 1.0)
                    * scale
            })
            .collect()
    };
    let case = GatedDeltaRuleCase {
        queries: spread(20 * 2 * 64, 7919, 3.0),
        keys: spread(20 * 2 * 64, 104_729, 0.5),
        values: spread(20 * 2 * 32, 1_299_709, 1.0),
        token_gates: TokenGateCase::zeroed(
            NonZeroU32::new(20).unwrap(),
            NonZeroU32::new(2).unwrap(),
        )
        .unwrap(),
        normalization: DeltaRuleHeadNormalization {
            epsilon: 1e-6,
            query_scale: 0.125,
        },
        sequences: vec![DeltaRuleCaseSequence {
            first_position: 12,
            token_start: 0,
            token_count: 20,
            sequence_slot: 0,
        }],
        token_count: NonZeroU32::new(20).unwrap(),
        sequence_slot_count: NonZeroU32::MIN,
        query_key_head_count: NonZeroU32::new(2).unwrap(),
        key_dimension: NonZeroU32::new(64).unwrap(),
        value_dimension: NonZeroU32::new(32).unwrap(),
    };
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let states = case.zeroed_states(case_device_memory).unwrap();
    let run = case
        .run_kernels(case_device_memory, &kernels, &states)
        .unwrap();
    let reference = case.normalized_query_key_reference().unwrap();

    assert_eq!(
        run.normalized_queries
            .iter()
            .chain(&run.normalized_keys)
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
