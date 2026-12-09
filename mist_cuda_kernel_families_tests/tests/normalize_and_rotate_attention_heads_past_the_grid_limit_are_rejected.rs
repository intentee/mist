use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::attention_head_rotation_shape::AttentionHeadRotationShape;
use mist_cuda_paged_attention_kernels::paged_attention_kernels_error::PagedAttentionKernelsError;

#[test]
fn normalize_and_rotate_attention_heads_past_the_grid_limit_are_rejected() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let allocation = kernels.device().allocate_memory(8).unwrap();

    assert!(matches!(
        kernels
            .paged_attention()
            .normalize_and_rotate_attention_heads(
                kernels.device(),
                AttentionHeadRotationShape {
                    query_heads: NonZeroU32::new(65_535).unwrap(),
                    key_value_heads: NonZeroU32::new(1).unwrap(),
                    head_columns: NonZeroU32::new(64).unwrap(),
                    rotated_pairs: NonZeroU32::new(32).unwrap(),
                }
                .with_every_buffer_in(*allocation)
            ),
        Err(
            PagedAttentionKernelsError::NormalizeAndRotateAttentionHeadsHeadsPastGridLimit {
                query_head_count: 65_535,
                key_value_head_count: 1,
                max_grid_block_count_y: 65_535
            }
        )
    ));
}
