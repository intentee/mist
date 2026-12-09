use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_gated_delta_rule_kernels::delta_rule_states::DeltaRuleStates;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_heads::GatedDeltaRuleHeads;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_kernels_error::GatedDeltaRuleKernelsError;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::delta_rule_launch_shape::DeltaRuleLaunchShape;

#[test]
fn gated_delta_rule_tiles_past_the_grid_limit_are_rejected() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let allocation = kernels.device().allocate_memory(8).unwrap();
    let launch = DeltaRuleLaunchShape {
        placeholder_buffer: *allocation,
        token_row_columns: TokenRowColumns {
            rows: *allocation,
            row_column_count: NonZeroU32::new(64).unwrap(),
            first_column: 0,
        },
        key_dimension: NonZeroU32::new(32).unwrap(),
        value_dimension: NonZeroU32::new(32).unwrap(),
    }
    .gated_delta_rule_heads();

    assert!(matches!(
        kernels.gated_delta_rule().gated_delta_rule_heads(
            kernels.device(),
            &GatedDeltaRuleHeads {
                states: DeltaRuleStates {
                    value_head_count: NonZeroU32::new(32_768).unwrap(),
                    ..launch.states
                },
                ..launch
            }
        ),
        Err(
            GatedDeltaRuleKernelsError::GatedDeltaRuleHeadsTilesPastGridLimit {
                value_head_count: 32_768,
                tiles_per_head: 2,
                tile_columns: 16,
                max_grid_block_count_y: 65_535
            }
        )
    ));
}
