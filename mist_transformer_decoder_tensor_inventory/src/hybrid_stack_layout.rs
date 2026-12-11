use crate::decoder_layer_layout::DecoderLayerLayout;
use crate::hybrid_token_mixer_layout::HybridTokenMixerLayout;
use crate::shared_delta_net_layout::SharedDeltaNetLayout;

#[derive(Clone, Debug, PartialEq)]
pub struct HybridStackLayout {
    pub delta_net: SharedDeltaNetLayout,
    pub layers: Vec<DecoderLayerLayout<HybridTokenMixerLayout>>,
}
