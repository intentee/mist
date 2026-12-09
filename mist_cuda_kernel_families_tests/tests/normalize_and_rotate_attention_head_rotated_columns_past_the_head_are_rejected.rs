use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::attention_head_rotation_shape::AttentionHeadRotationShape;
use mist_cuda_paged_attention_kernels::paged_attention_kernels_error::PagedAttentionKernelsError;

#[test]
fn normalize_and_rotate_attention_head_rotated_columns_past_the_head_are_rejected() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let allocation = kernels.device().allocate_memory(8).unwrap();

    assert!(matches!(
        kernels
            .paged_attention()
            .normalize_and_rotate_attention_heads(
                kernels.device(),
                AttentionHeadRotationShape {
                    query_heads: NonZeroU32::new(1).unwrap(),
                    key_value_heads: NonZeroU32::new(1).unwrap(),
                    head_columns: NonZeroU32::new(63).unwrap(),
                    rotated_pairs: NonZeroU32::new(32).unwrap(),
                }
                .with_every_buffer_in(*allocation)
            ),
        Err(
            PagedAttentionKernelsError::NormalizeAndRotateAttentionHeadsRotatedColumnsPastHead {
                rotated_pair_count: 32,
                head_column_count: 63
            }
        )
    ));
}
