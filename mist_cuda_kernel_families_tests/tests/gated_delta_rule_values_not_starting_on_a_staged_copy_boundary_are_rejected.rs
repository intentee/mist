use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_buffer_argument::GatedDeltaRuleBufferArgument;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_kernels_error::GatedDeltaRuleKernelsError;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::delta_rule_launch_shape::DeltaRuleLaunchShape;

#[test]
fn gated_delta_rule_values_not_starting_on_a_staged_copy_boundary_are_rejected() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let allocation = kernels.device().allocate_memory(64).unwrap();
    let launches = DeltaRuleLaunchShape {
        placeholder_buffer: *allocation,
        token_row_columns: TokenRowColumns {
            rows: CudaDeviceRegion {
                device_pointer: allocation.device_pointer + 8,
                byte_count: 56,
            },
            row_column_count: NonZeroU32::new(64).unwrap(),
            first_column: 0,
        },
        key_dimension: NonZeroU32::new(32).unwrap(),
        value_dimension: NonZeroU32::new(32).unwrap(),
    };

    assert!(matches!(
        kernels
            .gated_delta_rule()
            .gated_delta_rule_heads(kernels.device(), &launches.gated_delta_rule_heads()),
        Err(
            GatedDeltaRuleKernelsError::GatedDeltaRuleHeadsArgumentNotOnStagedCopyBoundary {
                argument: GatedDeltaRuleBufferArgument::GatedDeltaRuleHeadsValues,
                largest_staged_copy_bytes: 16
            }
        )
    ));
}
