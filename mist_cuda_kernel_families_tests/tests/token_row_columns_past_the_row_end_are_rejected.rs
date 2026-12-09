use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_buffer_argument::GatedDeltaRuleBufferArgument;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_kernels_error::GatedDeltaRuleKernelsError;
use mist_cuda_kernel_buffer_argument_checks::kernel_buffer_argument_check_error::KernelBufferArgumentCheckError;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::delta_rule_launch_shape::DeltaRuleLaunchShape;

#[test]
fn token_row_columns_past_the_row_end_are_rejected() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let allocation = kernels.device().allocate_memory(1_024).unwrap();
    let launches = DeltaRuleLaunchShape {
        placeholder_buffer: *allocation,
        token_row_columns: TokenRowColumns {
            rows: *allocation,
            row_column_count: NonZeroU32::new(256).unwrap(),
            first_column: 160,
        },
        key_dimension: NonZeroU32::new(128).unwrap(),
        value_dimension: NonZeroU32::new(32).unwrap(),
    };

    assert!(matches!(
        kernels.gated_delta_rule().normalize_delta_rule_heads_and_derive_chunk_coefficients(kernels.device(),
            &launches.normalize_delta_rule_heads_and_derive_chunk_coefficients()
        ),
        Err(GatedDeltaRuleKernelsError::BufferArgumentRejected(
            KernelBufferArgumentCheckError::ColumnsPastRowEnd {
                argument:
                    GatedDeltaRuleBufferArgument::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsInputRows,
                first_column: 160,
                column_count: 128,
                ..
            }
        ))
    ));
}
