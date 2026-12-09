use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_kernels_error::GatedDeltaRuleKernelsError;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::delta_rule_launch_shape::DeltaRuleLaunchShape;

#[test]
fn gated_delta_rule_values_whose_first_column_is_not_on_a_staged_copy_boundary_are_rejected() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let allocation = kernels.device().allocate_memory(8).unwrap();
    let launches = DeltaRuleLaunchShape {
        placeholder_buffer: *allocation,
        token_row_columns: TokenRowColumns {
            rows: *allocation,
            row_column_count: NonZeroU32::new(64).unwrap(),
            first_column: 2,
        },
        key_dimension: NonZeroU32::new(32).unwrap(),
        value_dimension: NonZeroU32::new(32).unwrap(),
    };

    assert!(matches!(
        kernels
            .gated_delta_rule()
            .gated_delta_rule_heads(kernels.device(), &launches.gated_delta_rule_heads()),
        Err(
            GatedDeltaRuleKernelsError::GatedDeltaRuleHeadsValueRowsNotOnStagedCopyBoundaries {
                row_column_count: 64,
                first_column: 2,
                bf16_per_smallest_staged_copy: 4
            }
        )
    ));
}
