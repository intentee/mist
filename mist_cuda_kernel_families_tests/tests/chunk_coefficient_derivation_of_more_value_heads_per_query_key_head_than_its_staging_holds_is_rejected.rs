use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_gated_delta_rule_kernels::delta_rule_states::DeltaRuleStates;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_kernels_error::GatedDeltaRuleKernelsError;
use mist_cuda_gated_delta_rule_kernels::normalize_delta_rule_heads_and_derive_chunk_coefficients::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::delta_rule_launch_shape::DeltaRuleLaunchShape;

#[test]
fn chunk_coefficient_derivation_of_more_value_heads_per_query_key_head_than_its_staging_holds_is_rejected()
 {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let allocation = kernels.device().allocate_memory(8).unwrap();
    let launch = DeltaRuleLaunchShape {
        placeholder_buffer: *allocation,
        token_row_columns: TokenRowColumns {
            rows: *allocation,
            row_column_count: NonZeroU32::MIN,
            first_column: 0,
        },
        key_dimension: NonZeroU32::new(32).unwrap(),
        value_dimension: NonZeroU32::new(32).unwrap(),
    }
    .normalize_delta_rule_heads_and_derive_chunk_coefficients();

    assert!(matches!(
        kernels.gated_delta_rule().normalize_delta_rule_heads_and_derive_chunk_coefficients(kernels.device(),
            &NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients {
                states: DeltaRuleStates {
                    value_head_count: NonZeroU32::new(4).unwrap(),
                    ..launch.states
                },
                ..launch
            }
        ),
        Err(
            GatedDeltaRuleKernelsError::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsValueHeadsPerQueryKeyHeadPastStagingCapacity {
                value_heads_per_query_key_head: 4,
                value_heads_per_query_key_head_capacity: 3
            }
        )
    ));
}
