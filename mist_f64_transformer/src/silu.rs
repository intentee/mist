use mist_f64_vector_math::sigmoid::sigmoid;

#[must_use]
pub fn silu(value: f64) -> f64 {
    value * sigmoid(value)
}
