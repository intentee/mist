use mist_decoder_layout::full_attention_layout::FullAttentionLayout;

use crate::cuda_attention_weight_regions::CudaAttentionWeightRegions;
use crate::cuda_key_value_regions::CudaKeyValueRegions;
use crate::cuda_projection_weights::CudaProjectionWeights;
use crate::layer_key_or_value_slice_of_every_kv_page::LayerKeyOrValueSliceOfEveryKvPage;

#[derive(Clone, Debug, PartialEq)]
pub struct CudaFullAttentionRegions<
    TLayerKeyOrValueSliceOfEveryKvPage = LayerKeyOrValueSliceOfEveryKvPage,
> {
    pub layout: Box<FullAttentionLayout>,
    pub query: CudaProjectionWeights<1>,
    pub weights: CudaAttentionWeightRegions,
    pub cache: CudaKeyValueRegions<TLayerKeyOrValueSliceOfEveryKvPage>,
}
