use mist_decoder_layout::full_attention_layout::FullAttentionLayout;
use mist_decoder_layout::rotary_position_embedding_layout::RotaryPositionEmbeddingLayout;

use crate::dense_matrix::DenseMatrix;
use crate::reference_dimension::reference_dimension;
use crate::reference_tensor_values::ReferenceTensorValues;
use crate::reference_transformer_error::ReferenceTransformerError;
use crate::rms_norm::RmsNorm;
use crate::rotary_position_embedding::RotaryPositionEmbedding;
use crate::scaled_dot_product_attention::ScaledDotProductAttention;

#[derive(Clone, Debug, PartialEq)]
pub struct GroupedQueryAttention {
    pub k_proj: DenseMatrix,
    pub v_proj: DenseMatrix,
    pub q_norm: RmsNorm,
    pub k_norm: RmsNorm,
    pub rotary_position_embedding: RotaryPositionEmbedding,
    pub head_dimension: usize,
    pub key_value_head_count: usize,
    pub query_heads_per_key_value_head: usize,
    pub attention_scale: f64,
}

impl GroupedQueryAttention {
    /// # Errors
    ///
    /// Returns the [`ReferenceTransformerError`] of a projection or norm whose tensor is missing, or of a dimension that does not fit `usize`.
    pub fn read(
        FullAttentionLayout {
            key_projection,
            value_projection,
            query_norm,
            key_norm,
            heads,
            rotary_position_embedding:
                RotaryPositionEmbeddingLayout {
                    base,
                    rotated_dimensions_per_head,
                },
            ..
        }: &FullAttentionLayout,
        tensor_values: &mut ReferenceTensorValues,
    ) -> Result<Self, ReferenceTransformerError> {
        Ok(Self {
            k_proj: tensor_values.take_projection(key_projection)?,
            v_proj: tensor_values.take_projection(value_projection)?,
            q_norm: tensor_values.take_rms_norm(query_norm)?,
            k_norm: tensor_values.take_rms_norm(key_norm)?,
            rotary_position_embedding: RotaryPositionEmbedding::new(
                *base,
                rotated_dimensions_per_head.get(),
            ),
            head_dimension: reference_dimension(heads.head_dimension)?,
            key_value_head_count: reference_dimension(heads.key_value_head_count)?,
            query_heads_per_key_value_head: usize::try_from(heads.query_heads_per_key_value_head())
                .map_err(ReferenceTransformerError::DimensionExceedsUsize)?,
            attention_scale: heads.score_scale(),
        })
    }

    #[must_use]
    pub fn attend_sequence(
        &self,
        hidden_states: &[Vec<f64>],
        projected_queries: &[Vec<f64>],
    ) -> Vec<Vec<f64>> {
        let mut cached_keys: Vec<Vec<Vec<f64>>> = vec![Vec::new(); self.key_value_head_count];
        let mut cached_values: Vec<Vec<Vec<f64>>> = vec![Vec::new(); self.key_value_head_count];

        hidden_states
            .iter()
            .zip(projected_queries)
            .zip(0_u32..)
            .map(|((hidden, projected_query), position)| {
                let queries: Vec<Vec<f64>> = projected_query
                    .chunks_exact(self.head_dimension)
                    .map(|query| {
                        self.rotary_position_embedding
                            .rotate(&self.q_norm.normalize(query), position)
                    })
                    .collect();

                self.k_proj
                    .multiply_vector(hidden)
                    .chunks_exact(self.head_dimension)
                    .zip(&mut cached_keys)
                    .for_each(|(key, cache)| {
                        cache.push(
                            self.rotary_position_embedding
                                .rotate(&self.k_norm.normalize(key), position),
                        );
                    });
                self.v_proj
                    .multiply_vector(hidden)
                    .chunks_exact(self.head_dimension)
                    .zip(&mut cached_values)
                    .for_each(|(value, cache)| cache.push(value.to_vec()));

                queries
                    .chunks(self.query_heads_per_key_value_head)
                    .zip(cached_keys.iter().zip(&cached_values))
                    .flat_map(|(group, (keys, values))| {
                        group
                            .iter()
                            .flat_map(|query| self.attend(query, keys, values))
                            .collect::<Vec<f64>>()
                    })
                    .collect()
            })
            .collect()
    }

    fn attend(&self, query: &[f64], keys: &[Vec<f64>], values: &[Vec<f64>]) -> Vec<f64> {
        ScaledDotProductAttention {
            scale: self.attention_scale,
            head_dimension: self.head_dimension,
        }
        .attend(query, keys, values)
    }
}
