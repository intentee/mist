use crate::qwen4_reference_dimensions::Qwen4ReferenceDimensions;
use crate::reference_gdn_layer::ReferenceGdnLayer;
use crate::reference_qsa_layer::ReferenceQsaLayer;

/// Attention sublayer variant in a Qwen4 decoder layer (`Gdn` or `Qsa`).
pub enum ReferenceAttentionLayer {
    Gdn(ReferenceGdnLayer),
    Qsa(ReferenceQsaLayer),
}

impl ReferenceAttentionLayer {
    pub fn forward(&self, inputs: &[Vec<f64>], dims: &Qwen4ReferenceDimensions) -> Vec<Vec<f64>> {
        match self {
            Self::Gdn(gdn) => gdn.forward(inputs, dims),
            Self::Qsa(qsa) => qsa.forward(inputs, dims),
        }
    }
}
