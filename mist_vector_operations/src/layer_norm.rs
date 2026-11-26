#[derive(Clone, Debug, PartialEq)]
pub struct LayerNorm {
    pub weight: Vec<f64>,
    pub bias: Vec<f64>,
    pub epsilon: f64,
    pub width: f64,
}

impl LayerNorm {
    #[must_use]
    pub fn normalize(&self, input: &[f64]) -> Vec<f64> {
        let mean = input.iter().sum::<f64>() / self.width;
        let variance = input
            .iter()
            .map(|value| (value - mean).powi(2))
            .sum::<f64>()
            / self.width;
        let inverse_deviation = (variance + self.epsilon).sqrt().recip();

        input
            .iter()
            .zip(self.weight.iter().zip(&self.bias))
            .map(|(value, (weight, bias))| {
                ((value - mean) * inverse_deviation).mul_add(*weight, *bias)
            })
            .collect()
    }
}
