use mist_transformer_decoder_tensor_inventory::full_attention_layout::FullAttentionLayout;
use mist_transformer_decoder_tensor_inventory::hybrid_token_mixer_layout::HybridTokenMixerLayout;

use crate::full_attention::FullAttention;
use crate::gated_delta_net::GatedDeltaNet;
use crate::gated_full_attention::GatedFullAttention;
use crate::reference_attention_heads::ReferenceAttentionHeads;
use crate::reference_delta_rule_heads::ReferenceDeltaRuleHeads;
use crate::reference_tensor_values::ReferenceTensorValues;
use crate::reference_transformer_error::ReferenceTransformerError;

#[derive(Clone, Debug, PartialEq)]
pub enum TokenMixer {
    FullAttention(FullAttention),
    GatedDeltaNet(GatedDeltaNet),
    GatedFullAttention(GatedFullAttention),
}

impl TokenMixer {
    /// # Errors
    ///
    /// Returns the [`ReferenceTransformerError`] of a tensor that is missing, or of a dimension that does not fit `usize`.
    pub fn read_full_attention(
        layout: &FullAttentionLayout,
        attention_heads: &ReferenceAttentionHeads,
        tensor_values: &mut ReferenceTensorValues,
    ) -> Result<Self, ReferenceTransformerError> {
        FullAttention::read(layout, attention_heads, tensor_values).map(Self::FullAttention)
    }

    /// # Errors
    ///
    /// Returns the [`ReferenceTransformerError`] of a tensor that is missing, or of a dimension that does not fit `usize`.
    pub fn read_hybrid(
        layout: &HybridTokenMixerLayout,
        attention_heads: &ReferenceAttentionHeads,
        delta_rule_heads: ReferenceDeltaRuleHeads,
        tensor_values: &mut ReferenceTensorValues,
    ) -> Result<Self, ReferenceTransformerError> {
        match layout {
            HybridTokenMixerLayout::GatedDeltaNet(delta_net) => {
                GatedDeltaNet::read(delta_net, delta_rule_heads, tensor_values)
                    .map(Self::GatedDeltaNet)
            }
            HybridTokenMixerLayout::GatedFullAttention(attention) => {
                FullAttention::read(attention, attention_heads, tensor_values).map(
                    |FullAttention {
                         q_proj,
                         o_proj,
                         attention,
                     }| {
                        Self::GatedFullAttention(GatedFullAttention {
                            q_proj,
                            o_proj,
                            attention,
                        })
                    },
                )
            }
        }
    }

    #[must_use]
    pub const fn carries_recurrent_state(&self) -> bool {
        match self {
            Self::GatedDeltaNet(_) => true,
            Self::FullAttention(_) | Self::GatedFullAttention(_) => false,
        }
    }

    #[must_use]
    pub fn mix_sequence(&self, hidden_states: &[Vec<f64>]) -> Vec<Vec<f64>> {
        match self {
            Self::FullAttention(attention) => attention.mix_sequence(hidden_states),
            Self::GatedDeltaNet(delta_net) => delta_net.mix_sequence(hidden_states),
            Self::GatedFullAttention(attention) => attention.mix_sequence(hidden_states),
        }
    }
}
