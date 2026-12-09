use mist_f64_vector_math::dot_product::dot_product;

#[must_use]
pub fn l2_normalize(vector: &[f64], epsilon: f64) -> Vec<f64> {
    let scale = 1.0 / (dot_product(vector, vector) + epsilon).sqrt();

    vector.iter().map(|value| value * scale).collect()
}
