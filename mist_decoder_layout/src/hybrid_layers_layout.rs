use crate::decoder_layer_layout::DecoderLayerLayout;
use crate::delta_net_layout::DeltaNetLayout;
use crate::hybrid_token_mixer_layout::HybridTokenMixerLayout;

#[derive(Clone, Debug, PartialEq)]
pub struct HybridLayersLayout {
    pub delta_net: DeltaNetLayout,
    pub layers: Vec<DecoderLayerLayout<HybridTokenMixerLayout>>,
}
