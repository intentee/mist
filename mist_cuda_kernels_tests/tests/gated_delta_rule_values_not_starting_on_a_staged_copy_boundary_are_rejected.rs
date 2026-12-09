use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::kernel_buffer_argument::KernelBufferArgument;
use mist_cuda_kernels_tests::delta_rule_launch_shape::DeltaRuleLaunchShape;

#[test]
fn gated_delta_rule_values_not_starting_on_a_staged_copy_boundary_are_rejected() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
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
        kernels.gated_delta_rule_heads(&launches.gated_delta_rule_heads()),
        Err(
            CudaKernelsError::GatedDeltaRuleHeadsArgumentNotOnStagedCopyBoundary {
                argument: KernelBufferArgument::GatedDeltaRuleHeadsValues,
                largest_staged_copy_bytes: 16
            }
        )
    ));
}
