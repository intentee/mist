use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_paged_attention_kernels::attention_head_normalization::AttentionHeadNormalization;
use mist_cuda_paged_attention_kernels::normalize_and_rotate_attention_heads::NormalizeAndRotateAttentionHeads;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AttentionHeadRotationShape {
    pub query_heads: NonZeroU32,
    pub key_value_heads: NonZeroU32,
    pub head_columns: NonZeroU32,
    pub rotated_pairs: NonZeroU32,
}

impl AttentionHeadRotationShape {
    #[must_use]
    pub fn with_every_buffer_in(
        self,
        allocation: CudaDeviceRegion,
    ) -> NormalizeAndRotateAttentionHeads {
        let Self {
            query_heads,
            key_value_heads,
            head_columns,
            rotated_pairs,
        } = self;
        let head_normalization = |head_count: NonZeroU32| AttentionHeadNormalization {
            input_rows: allocation,
            scale: allocation,
            epsilon: 0.0,
            head_count,
            output_rows: allocation,
        };

        NormalizeAndRotateAttentionHeads {
            query_heads: head_normalization(query_heads),
            key_heads: head_normalization(key_value_heads),
            rotary_cosines: allocation,
            rotary_sines: allocation,
            token_count: NonZeroU32::MIN,
            head_column_count: head_columns,
            rotated_pair_count: rotated_pairs,
        }
    }
}
