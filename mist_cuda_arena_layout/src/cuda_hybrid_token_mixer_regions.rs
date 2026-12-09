use mist_transformer_decoder_tensor_inventory::full_attention_layout::FullAttentionLayout;
use mist_transformer_decoder_tensor_inventory::gated_delta_net_layout::GatedDeltaNetLayout;
use mist_transformer_decoder_tensor_inventory::map_tensor_names::MapTensorNames;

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

impl<TLayerKeyOrValueSliceOfEveryKvPage> MapTensorNames
    for CudaHybridTokenMixerRegions<TLayerKeyOrValueSliceOfEveryKvPage>
{
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        match self {
            Self::GatedDeltaNet {
                layout,
                weights,
                state_fragments,
            } => layout
                .with_mapped_tensor_names(map)
                .map(|layout| Self::GatedDeltaNet {
                    layout,
                    weights,
                    state_fragments,
                }),
            Self::GatedFullAttention {
                layout,
                input_projections,
                weights,
                cache,
            } => layout
                .with_mapped_tensor_names(map)
                .map(|layout| Self::GatedFullAttention {
                    layout,
                    input_projections,
                    weights,
                    cache,
                }),
        }
    }
}
