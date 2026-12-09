#[must_use]
pub fn inverse_root_mean_square(vector: &[f64], epsilon: f64) -> f64 {
    let sum_of_squares = vector
        .iter()
        .fold(0.0, |sum, value| value.mul_add(*value, sum));
    let count: f64 = vector.iter().map(|_| 1.0).sum();

    1.0 / (sum_of_squares / count + epsilon).sqrt()
}
