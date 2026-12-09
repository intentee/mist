#[must_use]
pub fn softplus(value: f64) -> f64 {
    if value > 20.0 {
        value
    } else {
        value.exp().ln_1p()
    }
}

#[cfg(test)]
mod tests {
    use super::softplus;

    #[test]
    fn softplus_is_linear_above_the_pytorch_threshold() {
        assert_eq!(
            [softplus(30.0), softplus(0.0)],
            [30.0, std::f64::consts::LN_2]
        );
    }
}
