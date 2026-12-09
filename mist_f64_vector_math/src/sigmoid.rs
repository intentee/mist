#[must_use]
pub fn sigmoid(value: f64) -> f64 {
    1.0 / (1.0 + (-value).exp())
}
