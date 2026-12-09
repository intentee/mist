use std::f64::consts::FRAC_1_SQRT_2;

#[must_use]
pub fn exact_gelu(value: f64) -> f64 {
    0.5 * value * (1.0 + libm::erf(value * FRAC_1_SQRT_2))
}
