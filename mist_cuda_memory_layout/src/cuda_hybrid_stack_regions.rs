use crate::cuda_delta_net_regions::CudaDeltaNetRegions;
use crate::cuda_hybrid_token_mixer_regions::CudaHybridTokenMixerRegions;
use crate::cuda_layer_regions::CudaLayerRegions;
use crate::layer_key_or_value_slice_of_every_kv_page::LayerKeyOrValueSliceOfEveryKvPage;

#[derive(Clone, Debug, PartialEq)]
pub struct CudaHybridStackRegions<
    TLayerKeyOrValueSliceOfEveryKvPage = LayerKeyOrValueSliceOfEveryKvPage,
> {
    pub delta_net: Box<CudaDeltaNetRegions>,
    pub layers:
        Vec<CudaLayerRegions<CudaHybridTokenMixerRegions<TLayerKeyOrValueSliceOfEveryKvPage>>>,
}
