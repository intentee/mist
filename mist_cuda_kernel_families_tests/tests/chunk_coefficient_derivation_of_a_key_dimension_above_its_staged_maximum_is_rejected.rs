use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_kernels_error::GatedDeltaRuleKernelsError;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::delta_rule_launch_shape::DeltaRuleLaunchShape;

#[test]
fn chunk_coefficient_derivation_of_a_key_dimension_above_its_staged_maximum_is_rejected() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let allocation = kernels.device().allocate_memory(8).unwrap();
    let launches = DeltaRuleLaunchShape {
        placeholder_buffer: *allocation,
        token_row_columns: TokenRowColumns {
            rows: *allocation,
            row_column_count: NonZeroU32::MIN,
            first_column: 0,
        },
        key_dimension: NonZeroU32::new(160).unwrap(),
        value_dimension: NonZeroU32::new(32).unwrap(),
    };

    assert!(matches!(
        kernels.gated_delta_rule().normalize_delta_rule_heads_and_derive_chunk_coefficients(kernels.device(),
            &launches.normalize_delta_rule_heads_and_derive_chunk_coefficients()
        ),
        Err(
            GatedDeltaRuleKernelsError::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsKeyDimensionAboveStagedMax {
                key_dimension: 160,
                max_key_dimension: 128
            }
        )
    ));
}
