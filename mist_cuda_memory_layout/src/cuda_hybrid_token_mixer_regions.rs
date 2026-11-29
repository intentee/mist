use mist_decoder_layout::full_attention_layout::FullAttentionLayout;
use mist_decoder_layout::gated_delta_net_layout::GatedDeltaNetLayout;

use crate::cuda_attention_weight_regions::CudaAttentionWeightRegions;
use crate::cuda_delta_net_weight_regions::CudaDeltaNetWeightRegions;
use crate::cuda_key_value_regions::CudaKeyValueRegions;
use crate::cuda_projection_weights::CudaProjectionWeights;
use crate::cuda_recurrent_state_fragment_indices::CudaRecurrentStateFragmentIndices;
use crate::layer_key_or_value_slice_of_every_kv_page::LayerKeyOrValueSliceOfEveryKvPage;

#[derive(Clone, Debug, PartialEq)]
pub enum CudaHybridTokenMixerRegions<
    TLayerKeyOrValueSliceOfEveryKvPage = LayerKeyOrValueSliceOfEveryKvPage,
> {
    GatedDeltaNet {
        layout: Box<GatedDeltaNetLayout>,
        weights: CudaDeltaNetWeightRegions,
        state_fragments: CudaRecurrentStateFragmentIndices,
    },
    GatedFullAttention {
        layout: Box<FullAttentionLayout>,
        query_and_gate: CudaProjectionWeights<2>,
        weights: Box<CudaAttentionWeightRegions>,
        cache: CudaKeyValueRegions<TLayerKeyOrValueSliceOfEveryKvPage>,
    },
}
