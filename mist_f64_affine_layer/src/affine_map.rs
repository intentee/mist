use std::num::NonZeroUsize;

#[derive(Clone, Debug, PartialEq)]
pub struct AffineMap {
    pub weight: Vec<f64>,
    pub bias: Vec<f64>,
    pub input_width: NonZeroUsize,
}

impl AffineMap {
    #[must_use]
    pub fn apply(&self, input: &[f64]) -> Vec<f64> {
        self.weight
            .chunks_exact(self.input_width.get())
            .zip(&self.bias)
            .map(|(weight_row, bias)| {
                weight_row
                    .iter()
                    .zip(input)
                    .fold(*bias, |sum, (weight, value)| weight.mul_add(*value, sum))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use super::AffineMap;

    #[test]
    fn affine_map_adds_its_bias_to_the_weighted_input() {
        assert_eq!(
            AffineMap {
                weight: vec![1.0, 2.0, 3.0, 4.0],
                bias: vec![0.5, -1.0],
                input_width: NonZeroUsize::MIN.saturating_add(1),
            }
            .apply(&[1.0, 1.0]),
            vec![3.5, 6.0]
        );
    }
}
