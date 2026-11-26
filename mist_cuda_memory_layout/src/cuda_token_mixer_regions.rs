use mist_decoder_layout::full_attention_layout::FullAttentionLayout;
use mist_decoder_layout::gated_delta_net_layout::GatedDeltaNetLayout;

use crate::arena_array::ArenaArray;
use crate::cuda_attention_weight_regions::CudaAttentionWeightRegions;
use crate::cuda_delta_net_weight_regions::CudaDeltaNetWeightRegions;
use crate::cuda_key_value_regions::CudaKeyValueRegions;
use crate::cuda_projection_weights::CudaProjectionWeights;
use crate::cuda_recurrent_state_regions::CudaRecurrentStateRegions;

#[derive(Clone, Debug, PartialEq)]
pub enum CudaTokenMixerRegions<TCacheArray = ArenaArray> {
    FullAttention {
        layout: Box<FullAttentionLayout>,
        query: CudaProjectionWeights<1>,
        weights: CudaAttentionWeightRegions,
        cache: CudaKeyValueRegions<TCacheArray>,
    },
    GatedDeltaNet {
        layout: Box<GatedDeltaNetLayout>,
        weights: CudaDeltaNetWeightRegions,
        cache: CudaRecurrentStateRegions<TCacheArray>,
    },
    GatedFullAttention {
        layout: Box<FullAttentionLayout>,
        query_and_gate: CudaProjectionWeights<2>,
        weights: CudaAttentionWeightRegions,
        cache: CudaKeyValueRegions<TCacheArray>,
    },
}
