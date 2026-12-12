use crate::attention_layer_weights::AttentionLayerWeights;
use crate::hyper_connection_weights::HyperConnectionWeights;
use crate::moe_layer_weights::MoeLayerWeights;
use crate::ple_layer_weights::PleLayerWeights;

#[derive(Clone, Copy, Debug)]
pub struct DecoderLayerWeights {
    pub attn_hc: HyperConnectionWeights,
    pub attention: AttentionLayerWeights,
    pub mlp_hc: HyperConnectionWeights,
    pub moe: MoeLayerWeights,
    pub ple: Option<PleLayerWeights>,
}
