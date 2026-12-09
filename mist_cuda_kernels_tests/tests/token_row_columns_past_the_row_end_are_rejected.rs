use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_buffer_argument_checks::kernel_buffer_argument_check_error::KernelBufferArgumentCheckError;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::kernel_buffer_argument::KernelBufferArgument;
use mist_cuda_kernels_tests::delta_rule_launch_shape::DeltaRuleLaunchShape;

#[test]
fn token_row_columns_past_the_row_end_are_rejected() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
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
        kernels.normalize_delta_rule_heads_and_derive_chunk_coefficients(
            &launches.normalize_delta_rule_heads_and_derive_chunk_coefficients()
        ),
        Err(CudaKernelsError::BufferArgumentRejected(
            KernelBufferArgumentCheckError::ColumnsPastRowEnd {
                argument:
                    KernelBufferArgument::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficientsInputRows,
                first_column: 160,
                column_count: 128,
                ..
            }
        ))
    ));
}
