use mist_vector_operations::dot_product::dot_product;
use mist_vector_operations::softmax::softmax;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScaledDotProductAttention {
    pub scale: f64,
    pub head_dimension: usize,
}

impl ScaledDotProductAttention {
    #[must_use]
    pub fn attend(&self, query: &[f64], keys: &[Vec<f64>], values: &[Vec<f64>]) -> Vec<f64> {
        let scores: Vec<f64> = keys
            .iter()
            .map(|key| dot_product(query, key) * self.scale)
            .collect();

        values.iter().zip(softmax(&scores)).fold(
            vec![0.0; self.head_dimension],
            |output, (value, weight)| {
                output
                    .iter()
                    .zip(value)
                    .map(|(sum, value)| weight.mul_add(*value, *sum))
                    .collect()
            },
        )
    }
}
