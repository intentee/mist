use mist_transformer_decoder_tensor_inventory::decoder_layout::DecoderLayout;
use mist_transformer_decoder_tensor_inventory::decoder_stack_layout::DecoderStackLayout;
use mist_transformer_decoder_tensor_inventory::embedding_layout::EmbeddingLayout;
use mist_transformer_decoder_tensor_inventory::hybrid_stack_layout::HybridStackLayout;
use mist_transformer_decoder_tensor_inventory::lm_head_layout::LmHeadLayout;

use crate::decoder_layer::DecoderLayer;
use crate::dense_matrix::DenseMatrix;
use crate::reference_attention_heads::ReferenceAttentionHeads;
use crate::reference_delta_rule_heads::ReferenceDeltaRuleHeads;
use crate::reference_dimension::reference_dimension;
use crate::reference_tensor_values::ReferenceTensorValues;
use crate::reference_transformer_error::ReferenceTransformerError;
use crate::rms_norm::RmsNorm;
use crate::token_mixer::TokenMixer;

#[derive(Clone, Debug, PartialEq)]
pub struct ReferenceTransformer {
    pub embed_tokens: DenseMatrix,
    pub lm_head: DenseMatrix,
    pub layers: Vec<DecoderLayer>,
    pub norm: RmsNorm,
}

impl ReferenceTransformer {
    /// # Errors
    ///
    /// Returns the [`ReferenceTransformerError`] of a tensor of the layout that is missing, or of a dimension that does not fit `usize`.
    pub fn from_decoder_layout(
        DecoderLayout {
            embedding: EmbeddingLayout {
                tensor_name, width, ..
            },
            attention,
            layers,
            final_norm,
            lm_head,
        }: &DecoderLayout,
        mut tensor_values: ReferenceTensorValues,
    ) -> Result<Self, ReferenceTransformerError> {
        let width = reference_dimension(*width)?;
        let embed_tokens = tensor_values.take_matrix(tensor_name.clone(), width)?;
        let lm_head = match lm_head {
            LmHeadLayout::NotInModel => return Err(ReferenceTransformerError::LmHeadNotInModel),
            LmHeadLayout::TiedToEmbedding => embed_tokens.clone(),
            LmHeadLayout::Untied { tensor_name } => {
                tensor_values.take_matrix(tensor_name.clone(), width)?
            }
        };
        let attention_heads = ReferenceAttentionHeads::new(attention)?;
        let layers = match layers {
            DecoderStackLayout::FullAttention(layers) => layers
                .iter()
                .map(|layer| {
                    DecoderLayer::read(
                        layer,
                        &|token_mixer, tensor_values| {
                            TokenMixer::read_full_attention(
                                token_mixer,
                                &attention_heads,
                                tensor_values,
                            )
                        },
                        &mut tensor_values,
                    )
                })
                .collect::<Result<Vec<DecoderLayer>, ReferenceTransformerError>>(),
            DecoderStackLayout::Hybrid(HybridStackLayout { delta_net, layers }) => {
                let delta_rule_heads = ReferenceDeltaRuleHeads::new(delta_net)?;

                layers
                    .iter()
                    .map(|layer| {
                        DecoderLayer::read(
                            layer,
                            &|token_mixer, tensor_values| {
                                TokenMixer::read_hybrid(
                                    token_mixer,
                                    &attention_heads,
                                    delta_rule_heads,
                                    tensor_values,
                                )
                            },
                            &mut tensor_values,
                        )
                    })
                    .collect::<Result<Vec<DecoderLayer>, ReferenceTransformerError>>()
            }
        }?;

        Ok(Self {
            embed_tokens,
            lm_head,
            layers,
            norm: tensor_values.take_rms_norm(final_norm)?,
        })
    }

    #[must_use]
    pub fn carries_recurrent_state(&self) -> bool {
        self.layers
            .iter()
            .any(|DecoderLayer { token_mixer, .. }| token_mixer.carries_recurrent_state())
    }

    #[must_use]
    pub const fn embedding_row_count(&self) -> usize {
        self.embed_tokens.row_count()
    }

    /// # Errors
    ///
    /// Returns [`ReferenceTransformerError::TokenIdOutsideEmbedding`] when a token id has no embedding row.
    pub fn final_hidden_states(
        &self,
        token_ids: &[u32],
    ) -> Result<Vec<Vec<f64>>, ReferenceTransformerError> {
        let embeddings = token_ids
            .iter()
            .map(|&token_id| {
                usize::try_from(token_id)
                    .map_err(|source| ReferenceTransformerError::TokenIdExceedsUsize {
                        token_id,
                        source,
                    })
                    .and_then(|row| {
                        self.embed_tokens
                            .row(row)
                            .map(<[f64]>::to_vec)
                            .ok_or_else(|| ReferenceTransformerError::TokenIdOutsideEmbedding {
                                token_id,
                                embedding_row_count: self.embedding_row_count(),
                            })
                    })
            })
            .collect::<Result<Vec<Vec<f64>>, ReferenceTransformerError>>()?;

        Ok(self
            .layers
            .iter()
            .fold(embeddings, |hidden_states, layer| {
                layer.forward_sequence(&hidden_states)
            })
            .iter()
            .map(|hidden| self.norm.normalize(hidden))
            .collect())
    }

    #[must_use]
    pub fn logits_of_final_hidden_state(&self, final_hidden_state: &[f64]) -> Vec<f64> {
        self.lm_head.multiply_vector(final_hidden_state)
    }

    /// # Errors
    ///
    /// Returns [`ReferenceTransformerError::TokenIdOutsideEmbedding`] when a token id has no embedding row.
    pub fn logits_per_position(
        &self,
        token_ids: &[u32],
    ) -> Result<Vec<Vec<f64>>, ReferenceTransformerError> {
        self.final_hidden_states(token_ids)
            .map(|final_hidden_states| {
                final_hidden_states
                    .iter()
                    .map(|final_hidden_state| self.logits_of_final_hidden_state(final_hidden_state))
                    .collect()
            })
    }
}
