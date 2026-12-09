use mist_transformer_decoder_tensor_inventory::swiglu_mlp_layout::SwigluMlpLayout;

use crate::dense_matrix::DenseMatrix;
use crate::reference_tensor_values::ReferenceTensorValues;
use crate::reference_transformer_error::ReferenceTransformerError;
use crate::silu::silu;

#[derive(Clone, Debug, PartialEq)]
pub struct SwiGluMlp {
    pub gate: DenseMatrix,
    pub up: DenseMatrix,
    pub down: DenseMatrix,
}

impl SwiGluMlp {
    /// # Errors
    ///
    /// Returns the [`ReferenceTransformerError`] of a projection whose tensor is missing.
    pub fn read(
        SwigluMlpLayout { gate, up, down }: &SwigluMlpLayout,
        tensor_values: &mut ReferenceTensorValues,
    ) -> Result<Self, ReferenceTransformerError> {
        Ok(Self {
            gate: tensor_values.take_projection(gate)?,
            up: tensor_values.take_projection(up)?,
            down: tensor_values.take_projection(down)?,
        })
    }

    #[must_use]
    pub fn apply(&self, hidden: &[f64]) -> Vec<f64> {
        let activated: Vec<f64> = self
            .gate
            .multiply_vector(hidden)
            .into_iter()
            .zip(self.up.multiply_vector(hidden))
            .map(|(gate, up)| silu(gate) * up)
            .collect();

        self.down.multiply_vector(&activated)
    }
}
