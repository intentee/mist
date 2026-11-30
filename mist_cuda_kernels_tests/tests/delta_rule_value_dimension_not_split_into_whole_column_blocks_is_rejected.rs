use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::token_row_columns::TokenRowColumns;

use mist_cuda_kernels_tests::delta_rule_launch_shape::DeltaRuleLaunchShape;

#[test]
fn delta_rule_value_dimension_not_split_into_whole_column_blocks_is_rejected() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let allocation = kernels.device().allocate_memory(8).unwrap();
    let launches = DeltaRuleLaunchShape {
        placeholder_buffer: *allocation,
        query_columns: TokenRowColumns {
            rows: *allocation,
            row_column_count: NonZeroU32::MIN,
            first_column: 0,
        },
        key_dimension: NonZeroU32::new(32).unwrap(),
        value_dimension: NonZeroU32::new(40).unwrap(),
    };

    assert!(matches!(
        kernels.gated_delta_rule_heads(&launches.gated_delta_rule_heads()),
        Err(
            CudaKernelsError::GatedDeltaRuleHeadsValueDimensionNotWholeColumnBlocks {
                value_dimension: 40,
                block_column_count: 16
            }
        )
    ));
}
