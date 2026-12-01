use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels_tests::attention_head_rotation_shape::AttentionHeadRotationShape;

#[test]
fn normalize_and_rotate_attention_head_rotated_pairs_past_their_staged_maximum_are_rejected() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let allocation = kernels.device().allocate_memory(8).unwrap();

    assert!(matches!(
        kernels.normalize_and_rotate_attention_heads(
            AttentionHeadRotationShape {
                query_heads: NonZeroU32::new(1).unwrap(),
                key_value_heads: NonZeroU32::new(1).unwrap(),
                head_columns: NonZeroU32::new(1024).unwrap(),
                rotated_pairs: NonZeroU32::new(129).unwrap(),
            }
            .with_every_buffer_in(*allocation)
        ),
        Err(
            CudaKernelsError::NormalizeAndRotateAttentionHeadsRotatedPairsPastStagedMax {
                rotated_pair_count: 129,
                max_rotated_pair_count: 128
            }
        )
    ));
}
