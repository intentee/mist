use mist_decoder_layout::full_attention_layout::FullAttentionLayout;

use crate::arena_array::ArenaArray;
use crate::cuda_attention_weight_regions::CudaAttentionWeightRegions;
use crate::cuda_key_value_regions::CudaKeyValueRegions;
use crate::cuda_projection_weights::CudaProjectionWeights;

#[derive(Clone, Debug, PartialEq)]
pub struct CudaFullAttentionRegions<TCacheArray = ArenaArray> {
    pub layout: Box<FullAttentionLayout>,
    pub query: CudaProjectionWeights<1>,
    pub weights: CudaAttentionWeightRegions,
    pub cache: CudaKeyValueRegions<TCacheArray>,
}
