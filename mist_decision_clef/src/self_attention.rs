use mist_f64_affine_layer::affine_map::AffineMap;

use crate::multi_head_attention::MultiHeadAttention;

pub struct SelfAttention {
    pub attention: MultiHeadAttention,
    pub key_projection: AffineMap,
    pub value_projection: AffineMap,
}

impl SelfAttention {
    pub fn attend(&self, inputs: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let keys: Vec<Vec<f64>> = inputs
            .iter()
            .map(|input| self.key_projection.apply(input))
            .collect();
        let values: Vec<Vec<f64>> = inputs
            .iter()
            .map(|input| self.value_projection.apply(input))
            .collect();

        self.attention.attend(inputs, &keys, &values)
    }
}
