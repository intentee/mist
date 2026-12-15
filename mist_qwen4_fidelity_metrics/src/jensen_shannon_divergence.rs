use crate::logit_row_statistics::LogitRowStatistics;
use crate::qwen4_fidelity_metrics_error::Qwen4FidelityMetricsError;

const PROBABILITY_SUM_TOLERANCE: f64 = 1e-5;

/// Symmetric, bounded Jensen-Shannon divergence (in nats, `[0, ln(2)]`) between two discrete distributions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JensenShannonDivergence {
    pub divergence_nats: f64,
}

impl JensenShannonDivergence {
    /// Computes Jensen-Shannon divergence directly from full-vocabulary logit slices.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4FidelityMetricsError`] if inputs are empty, differ in length, or contain non-finite logits.
    pub fn compute_from_logits(
        reference_logits: &[f64],
        served_logits: &[f64],
    ) -> Result<Self, Qwen4FidelityMetricsError> {
        if reference_logits.is_empty() {
            return Err(Qwen4FidelityMetricsError::EmptyObservations);
        }
        if reference_logits.len() != served_logits.len() {
            return Err(Qwen4FidelityMetricsError::LengthMismatch {
                reference_len: reference_logits.len(),
                served_len: served_logits.len(),
            });
        }

        let LogitRowStatistics {
            log_normalizer: reference_log_z,
            ..
        } = LogitRowStatistics::compute(reference_logits)?;
        let LogitRowStatistics {
            log_normalizer: served_log_z,
            ..
        } = LogitRowStatistics::compute(served_logits)?;

        let mut divergence = 0.0_f64;
        for (&ref_logit, &served_logit) in reference_logits.iter().zip(served_logits) {
            let ref_p = (ref_logit - reference_log_z).exp();
            let served_p = (served_logit - served_log_z).exp();
            divergence += Self::term(ref_p, served_p);
        }

        Ok(Self {
            divergence_nats: (0.5 * divergence).max(0.0),
        })
    }

    /// Computes Jensen-Shannon divergence directly from validated probability vectors.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4FidelityMetricsError`] if inputs are empty, differ in length, or are not valid simplices.
    pub fn compute_from_probabilities(
        reference_probabilities: &[f64],
        served_probabilities: &[f64],
    ) -> Result<Self, Qwen4FidelityMetricsError> {
        if reference_probabilities.is_empty() {
            return Err(Qwen4FidelityMetricsError::EmptyObservations);
        }
        if reference_probabilities.len() != served_probabilities.len() {
            return Err(Qwen4FidelityMetricsError::LengthMismatch {
                reference_len: reference_probabilities.len(),
                served_len: served_probabilities.len(),
            });
        }
        Self::validate_simplex(reference_probabilities)?;
        Self::validate_simplex(served_probabilities)?;

        let mut divergence = 0.0_f64;
        for (&ref_p, &served_p) in reference_probabilities.iter().zip(served_probabilities) {
            divergence += Self::term(ref_p, served_p);
        }

        Ok(Self {
            divergence_nats: (0.5 * divergence).max(0.0),
        })
    }

    fn term(ref_p: f64, served_p: f64) -> f64 {
        let mid_p = f64::midpoint(ref_p, served_p);
        if mid_p <= 0.0 {
            return 0.0;
        }
        let left = if ref_p > 0.0 {
            ref_p * (ref_p / mid_p).ln()
        } else {
            0.0
        };
        let right = if served_p > 0.0 {
            served_p * (served_p / mid_p).ln()
        } else {
            0.0
        };
        left + right
    }

    fn validate_simplex(probabilities: &[f64]) -> Result<(), Qwen4FidelityMetricsError> {
        let mut sum = 0.0_f64;
        for &prob in probabilities {
            if !prob.is_finite() || !(0.0..=1.0).contains(&prob) {
                return Err(Qwen4FidelityMetricsError::InvalidProbabilityDistribution {
                    reason: "probabilities must be finite and within [0, 1]",
                });
            }
            sum += prob;
        }
        if (sum - 1.0).abs() > PROBABILITY_SUM_TOLERANCE {
            return Err(Qwen4FidelityMetricsError::InvalidProbabilityDistribution {
                reason: "probabilities must sum to 1",
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::LN_2;

    use super::JensenShannonDivergence;
    use crate::qwen4_fidelity_metrics_error::Qwen4FidelityMetricsError;

    #[test]
    fn identical_and_orthogonal_distributions_match_analytic_bounds() {
        let identical =
            JensenShannonDivergence::compute_from_logits(&[2.0, 0.5, -1.0], &[2.0, 0.5, -1.0])
                .expect("identical logits");
        assert!(identical.divergence_nats < 1e-12);

        let orthogonal =
            JensenShannonDivergence::compute_from_probabilities(&[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0])
                .expect("orthogonal probabilities");
        assert!((orthogonal.divergence_nats - LN_2).abs() < 1e-12);

        let symmetric_a =
            JensenShannonDivergence::compute_from_probabilities(&[0.8, 0.2], &[0.3, 0.7])
                .expect("a");
        let symmetric_b =
            JensenShannonDivergence::compute_from_probabilities(&[0.3, 0.7], &[0.8, 0.2])
                .expect("b");
        assert!((symmetric_a.divergence_nats - symmetric_b.divergence_nats).abs() < 1e-12);
    }

    #[test]
    fn rejects_invalid_inputs() {
        assert_eq!(
            JensenShannonDivergence::compute_from_logits(&[], &[]),
            Err(Qwen4FidelityMetricsError::EmptyObservations)
        );
        assert_eq!(
            JensenShannonDivergence::compute_from_logits(&[1.0], &[1.0, 2.0]),
            Err(Qwen4FidelityMetricsError::LengthMismatch {
                reference_len: 1,
                served_len: 2,
            })
        );
        assert_eq!(
            JensenShannonDivergence::compute_from_probabilities(&[], &[]),
            Err(Qwen4FidelityMetricsError::EmptyObservations)
        );
        assert_eq!(
            JensenShannonDivergence::compute_from_probabilities(&[1.0], &[0.5, 0.5]),
            Err(Qwen4FidelityMetricsError::LengthMismatch {
                reference_len: 1,
                served_len: 2,
            })
        );
        assert!(matches!(
            JensenShannonDivergence::compute_from_probabilities(&[-0.1, 1.1], &[0.5, 0.5]),
            Err(Qwen4FidelityMetricsError::InvalidProbabilityDistribution { .. })
        ));
        assert!(matches!(
            JensenShannonDivergence::compute_from_probabilities(&[0.4, 0.4], &[0.5, 0.5]),
            Err(Qwen4FidelityMetricsError::InvalidProbabilityDistribution { .. })
        ));
    }
}
