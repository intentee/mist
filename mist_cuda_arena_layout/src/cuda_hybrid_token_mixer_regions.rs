use mist_transformer_decoder_tensor_inventory::full_attention_layout::FullAttentionLayout;
use mist_transformer_decoder_tensor_inventory::gated_delta_net_layout::GatedDeltaNetLayout;

use crate::cuda_attention_norm_and_output_weight_regions::CudaAttentionNormAndOutputWeightRegions;
use crate::cuda_delta_net_weight_regions::CudaDeltaNetWeightRegions;
use crate::cuda_gated_attention_input_projections::CudaGatedAttentionInputProjections;
use crate::cuda_key_value_regions::CudaKeyValueRegions;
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
        input_projections: CudaGatedAttentionInputProjections,
        weights: Box<CudaAttentionNormAndOutputWeightRegions>,
        cache: CudaKeyValueRegions<TLayerKeyOrValueSliceOfEveryKvPage>,
    },
}
