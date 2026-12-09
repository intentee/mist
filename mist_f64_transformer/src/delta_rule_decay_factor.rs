use crate::softplus::softplus;

#[must_use]
pub fn delta_rule_decay_factor(a_log: f64, dt_bias: f64, decay_input: f64) -> f64 {
    (-a_log.exp() * softplus(decay_input + dt_bias)).exp()
}
