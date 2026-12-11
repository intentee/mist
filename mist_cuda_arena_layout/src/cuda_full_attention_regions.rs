use mist_transformer_decoder_tensor_inventory::full_attention_layout::FullAttentionLayout;

use crate::cuda_attention_norm_and_output_weight_regions::CudaAttentionNormAndOutputWeightRegions;
use crate::cuda_key_value_regions::CudaKeyValueRegions;
use crate::cuda_projection_weights::CudaProjectionWeights;
use crate::cuda_separate_attention_input_projections::CudaSeparateAttentionInputProjections;
use crate::layer_key_or_value_slice_of_every_kv_page::LayerKeyOrValueSliceOfEveryKvPage;

#[derive(Clone, Debug, PartialEq)]
pub struct CudaFullAttentionRegions<
    TLayerKeyOrValueSliceOfEveryKvPage = LayerKeyOrValueSliceOfEveryKvPage,
> {
    pub layout: Box<FullAttentionLayout>,
    pub input_projections: CudaSeparateAttentionInputProjections<CudaProjectionWeights<1>>,
    pub weights: CudaAttentionNormAndOutputWeightRegions,
    pub cache: CudaKeyValueRegions<TLayerKeyOrValueSliceOfEveryKvPage>,
}
