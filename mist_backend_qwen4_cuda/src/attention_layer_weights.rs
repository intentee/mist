use crate::gdn_layer_weights::GdnLayerWeights;
use crate::qsa_layer_weights::QsaLayerWeights;

#[derive(Clone, Copy, Debug)]
pub enum AttentionLayerWeights {
    Gdn {
        gdn_layer_index: usize,
        weights: GdnLayerWeights,
    },
    Qsa {
        qsa_layer_index: usize,
        weights: QsaLayerWeights,
    },
}
