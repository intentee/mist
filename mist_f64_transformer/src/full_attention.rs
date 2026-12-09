use mist_transformer_decoder_tensor_inventory::full_attention_layout::FullAttentionLayout;

use crate::dense_matrix::DenseMatrix;
use crate::grouped_query_attention::GroupedQueryAttention;
use crate::reference_attention_heads::ReferenceAttentionHeads;
use crate::reference_tensor_values::ReferenceTensorValues;
use crate::reference_transformer_error::ReferenceTransformerError;

#[derive(Clone, Debug, PartialEq)]
pub struct FullAttention {
    pub q_proj: DenseMatrix,
    pub o_proj: DenseMatrix,
    pub attention: GroupedQueryAttention,
}

impl FullAttention {
    /// # Errors
    ///
    /// Returns the [`ReferenceTransformerError`] of a projection or norm whose tensor is missing, or of a dimension that does not fit `usize`.
    pub fn read(
        layout: &FullAttentionLayout,
        heads: &ReferenceAttentionHeads,
        tensor_values: &mut ReferenceTensorValues,
    ) -> Result<Self, ReferenceTransformerError> {
        Ok(Self {
            q_proj: tensor_values.take_projection(&layout.query_projection)?,
            o_proj: tensor_values.take_projection(&layout.output_projection)?,
            attention: GroupedQueryAttention::read(layout, heads, tensor_values)?,
        })
    }

    #[must_use]
    pub fn mix_sequence(&self, hidden_states: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let queries: Vec<Vec<f64>> = hidden_states
            .iter()
            .map(|hidden| self.q_proj.multiply_vector(hidden))
            .collect();

        self.attention
            .attend_sequence(hidden_states, &queries)
            .iter()
            .map(|outputs| self.o_proj.multiply_vector(outputs))
            .collect()
    }
}
