use mist_transformer_decoder_tensor_inventory::map_tensor_names::MapTensorNames;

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

impl<TLayerKeyOrValueSliceOfEveryKvPage> MapTensorNames
    for CudaHybridStackRegions<TLayerKeyOrValueSliceOfEveryKvPage>
{
    fn with_mapped_tensor_names<TError>(
        self,
        map: &impl Fn(String) -> Result<String, TError>,
    ) -> Result<Self, TError> {
        Ok(self).and_then(|value| {
            value
                .layers
                .with_mapped_tensor_names(map)
                .map(|layers| Self { layers, ..value })
        })
    }
}
