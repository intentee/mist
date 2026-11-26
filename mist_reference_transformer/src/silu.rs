use mist_vector_operations::sigmoid::sigmoid;

#[must_use]
pub fn silu(value: f64) -> f64 {
    value * sigmoid(value)
}
