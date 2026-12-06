use crate::decoder_layer_layout::DecoderLayerLayout;
use crate::hybrid_token_mixer_layout::HybridTokenMixerLayout;
use crate::map_tensor_names::MapTensorNames;
use crate::shared_delta_net_layout::SharedDeltaNetLayout;

#[derive(Clone, Debug, PartialEq)]
pub struct HybridStackLayout {
    pub delta_net: SharedDeltaNetLayout,
    pub layers: Vec<DecoderLayerLayout<HybridTokenMixerLayout>>,
}

impl MapTensorNames for HybridStackLayout {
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
