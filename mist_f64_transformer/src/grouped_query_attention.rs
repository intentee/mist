use mist_transformer_decoder_tensor_inventory::full_attention_layout::FullAttentionLayout;

use crate::dense_matrix::DenseMatrix;
use crate::reference_attention_heads::ReferenceAttentionHeads;
use crate::reference_tensor_values::ReferenceTensorValues;
use crate::reference_transformer_error::ReferenceTransformerError;
use crate::rms_norm::RmsNorm;
use crate::scaled_dot_product_attention::ScaledDotProductAttention;

#[derive(Clone, Debug, PartialEq)]
pub struct GroupedQueryAttention {
    pub k_proj: DenseMatrix,
    pub v_proj: DenseMatrix,
    pub q_norm: RmsNorm,
    pub k_norm: RmsNorm,
    pub heads: ReferenceAttentionHeads,
}

impl GroupedQueryAttention {
    /// # Errors
    ///
    /// Returns the [`ReferenceTransformerError`] of a projection or norm whose tensor is missing.
    pub fn read(
        FullAttentionLayout {
            key_projection,
            value_projection,
            query_norm,
            key_norm,
            ..
        }: &FullAttentionLayout,
        heads: &ReferenceAttentionHeads,
        tensor_values: &mut ReferenceTensorValues,
    ) -> Result<Self, ReferenceTransformerError> {
        Ok(Self {
            k_proj: tensor_values.take_projection(key_projection)?,
            v_proj: tensor_values.take_projection(value_projection)?,
            q_norm: tensor_values.take_rms_norm(query_norm)?,
            k_norm: tensor_values.take_rms_norm(key_norm)?,
            heads: heads.clone(),
        })
    }

    #[must_use]
    pub fn attend_sequence(
        &self,
        hidden_states: &[Vec<f64>],
        projected_queries: &[Vec<f64>],
    ) -> Vec<Vec<f64>> {
        let mut cached_keys: Vec<Vec<Vec<f64>>> = vec![Vec::new(); self.heads.key_value_head_count];
        let mut cached_values: Vec<Vec<Vec<f64>>> =
            vec![Vec::new(); self.heads.key_value_head_count];

        hidden_states
            .iter()
            .zip(projected_queries)
            .zip(0_u32..)
            .map(|((hidden, projected_query), position)| {
                let queries: Vec<Vec<f64>> = projected_query
                    .chunks_exact(self.heads.head_dimension)
                    .map(|query| {
                        self.heads
                            .rotary_position_embedding
                            .rotate(&self.q_norm.normalize(query), position)
                    })
                    .collect();

                self.k_proj
                    .multiply_vector(hidden)
                    .chunks_exact(self.heads.head_dimension)
                    .zip(&mut cached_keys)
                    .for_each(|(key, cache)| {
                        cache.push(
                            self.heads
                                .rotary_position_embedding
                                .rotate(&self.k_norm.normalize(key), position),
                        );
                    });
                self.v_proj
                    .multiply_vector(hidden)
                    .chunks_exact(self.heads.head_dimension)
                    .zip(&mut cached_values)
                    .for_each(|(value, cache)| cache.push(value.to_vec()));

                queries
                    .chunks(self.heads.query_heads_per_key_value_head)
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
            scale: self.heads.attention_scale,
            head_dimension: self.heads.head_dimension,
        }
        .attend(query, keys, values)
    }
}
