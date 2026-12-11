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
