use crate::inverse_root_mean_square::inverse_root_mean_square;

#[derive(Clone, Debug, PartialEq)]
pub struct RmsNorm {
    pub weight: Vec<f64>,
    pub epsilon: f64,
}

impl RmsNorm {
    #[must_use]
    pub fn normalize(&self, vector: &[f64]) -> Vec<f64> {
        let scale = inverse_root_mean_square(vector, self.epsilon);

        vector
            .iter()
            .zip(&self.weight)
            .map(|(value, weight)| value * scale * weight)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::RmsNorm;

    #[test]
    fn weights_scale_the_vector_divided_by_its_root_mean_square() {
        let norm = RmsNorm {
            weight: vec![1.0, 2.0],
            epsilon: 0.0,
        };

        let scale = 1.0 / 12.5_f64.sqrt();

        assert_eq!(
            norm.normalize(&[3.0, 4.0]),
            [3.0 * scale, 4.0 * scale * 2.0]
        );
    }
}
