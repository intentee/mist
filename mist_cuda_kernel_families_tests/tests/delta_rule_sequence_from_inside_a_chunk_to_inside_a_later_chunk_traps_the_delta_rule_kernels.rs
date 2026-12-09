use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family_error::LoadedCudaKernelFamilyError;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_status::CudaStatus;
use mist_cuda_gated_delta_rule_kernels::delta_rule_head_normalization::DeltaRuleHeadNormalization;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_kernel::GatedDeltaRuleKernel;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_kernels_error::GatedDeltaRuleKernelsError;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::delta_rule_case_sequence::DeltaRuleCaseSequence;
use mist_cuda_kernel_families_tests::gated_delta_rule_case::GatedDeltaRuleCase;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::kernel_families_tests_error::KernelFamiliesTestsError;
use mist_cuda_kernel_families_tests::token_gate_case::TokenGateCase;

#[test]
fn delta_rule_sequence_from_inside_a_chunk_to_inside_a_later_chunk_traps_the_delta_rule_kernels() {
    let token_count: u32 = 18;
    let case = GatedDeltaRuleCase {
        queries: vec![0.5; 18 * 32],
        keys: vec![0.25; 18 * 32],
        values: vec![1.0; 18 * 64],
        token_gates: TokenGateCase {
            decay_inputs: vec![0.1; 18 * 2],
            beta_inputs: vec![0.2; 18 * 2],
            a_logs: vec![-4.0, -3.0],
            dt_biases: vec![0.2, -0.1],
            value_head_count: NonZeroU32::new(2).unwrap(),
        },
        normalization: DeltaRuleHeadNormalization {
            epsilon: 1e-6,
            query_scale: 0.25,
        },
        sequences: vec![DeltaRuleCaseSequence {
            first_position: 3,
            token_start: 0,
            token_count,
            sequence_slot: 0,
        }],
        token_count: NonZeroU32::new(token_count).unwrap(),
        sequence_slot_count: NonZeroU32::MIN,
        query_key_head_count: NonZeroU32::MIN,
        key_dimension: NonZeroU32::new(32).unwrap(),
        value_dimension: NonZeroU32::new(32).unwrap(),
    };
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let states = case.zeroed_states(case_device_memory).unwrap();

    let ran = case.run_kernels(case_device_memory, &kernels, &states);

    assert!(
        matches!(
            &ran,
            Err(KernelFamiliesTestsError::GatedDeltaRuleKernelNotRun(
                GatedDeltaRuleKernelsError::KernelNotRun(
                    LoadedCudaKernelFamilyError::KernelNotCompleted {
                        kernel:
                            GatedDeltaRuleKernel::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients,
                        source: CudaDriverError::ContextNotSynchronized(CudaStatus { code: 719 })
                    }
                )
            ))
        ),
        "{ran:?}"
    );
}
