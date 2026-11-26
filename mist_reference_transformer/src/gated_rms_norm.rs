use crate::rms_norm::RmsNorm;
use crate::silu::silu;

#[derive(Clone, Debug, PartialEq)]
pub struct GatedRmsNorm {
    pub norm: RmsNorm,
}

impl GatedRmsNorm {
    #[must_use]
    pub fn normalize(&self, vector: &[f64], gate: &[f64]) -> Vec<f64> {
        self.norm
            .normalize(vector)
            .into_iter()
            .zip(gate)
            .map(|(normalized, gate)| normalized * silu(*gate))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::GatedRmsNorm;
    use crate::rms_norm::RmsNorm;
    use crate::silu::silu;

    #[test]
    fn plain_weight_and_silu_gate_scale_the_normalized_vector() {
        let norm = GatedRmsNorm {
            norm: RmsNorm {
                weight: vec![2.0, 1.0],
                epsilon: 0.0,
            },
        };
        let scale = 1.0 / 12.5_f64.sqrt();

        assert_eq!(
            norm.normalize(&[3.0, 4.0], &[1.0, 0.0]),
            [3.0 * scale * 2.0 * silu(1.0), 0.0]
        );
    }
}
