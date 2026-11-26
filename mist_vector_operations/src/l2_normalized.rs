use crate::dot_product::dot_product;

#[must_use]
pub fn l2_normalized(vector: &[f64]) -> Vec<f64> {
    let norm = dot_product(vector, vector).sqrt().max(1e-12);

    vector.iter().map(|value| value / norm).collect()
}
