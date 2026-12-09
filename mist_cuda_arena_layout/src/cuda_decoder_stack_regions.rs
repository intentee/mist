use mist_transformer_decoder_tensor_inventory::map_tensor_names::MapTensorNames;

use crate::cuda_full_attention_regions::CudaFullAttentionRegions;
use crate::cuda_hybrid_stack_regions::CudaHybridStackRegions;
use crate::cuda_layer_regions::CudaLayerRegions;
use crate::layer_key_or_value_slice_of_every_kv_page::LayerKeyOrValueSliceOfEveryKvPage;

#[derive(Clone, Debug, PartialEq)]
pub enum CudaDecoderStackRegions<
    TLayerKeyOrValueSliceOfEveryKvPage = LayerKeyOrValueSliceOfEveryKvPage,
> {
    FullAttention(
        Vec<CudaLayerRegions<CudaFullAttentionRegions<TLayerKeyOrValueSliceOfEveryKvPage>>>,
    ),
    Hybrid(CudaHybridStackRegions<TLayerKeyOrValueSliceOfEveryKvPage>),
}

impl<TLayerKeyOrValueSliceOfEveryKvPage> MapTensorNames
    for CudaDecoderStackRegions<TLayerKeyOrValueSliceOfEveryKvPage>
{
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        match self {
            Self::FullAttention(full_attention) => full_attention
                .with_mapped_tensor_names(map)
                .map(Self::FullAttention),
            Self::Hybrid(hybrid) => hybrid.with_mapped_tensor_names(map).map(Self::Hybrid),
        }
    }
}
