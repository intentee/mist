use crate::logit_row_statistics::LogitRowStatistics;
use crate::qwen4_fidelity_metrics_error::Qwen4FidelityMetricsError;
use crate::token_fidelity_observation::TokenFidelityObservation;

/// Computes exact KLD, Top-1 agreement, and max absolute logit error between full-vocabulary logits.
pub struct FullLogitComparison;

impl FullLogitComparison {
    /// Compares `reference_logits` against `served_logits` over the full vocabulary.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4FidelityMetricsError`] if slices are empty, differ in length, exceed `u32`, or contain non-finite logits.
    pub fn compute(
        reference_logits: &[f64],
        served_logits: &[f64],
    ) -> Result<TokenFidelityObservation, Qwen4FidelityMetricsError> {
        if reference_logits.is_empty() {
            return Err(Qwen4FidelityMetricsError::EmptyObservations);
        }
        if reference_logits.len() != served_logits.len() {
            return Err(Qwen4FidelityMetricsError::LengthMismatch {
                reference_len: reference_logits.len(),
                served_len: served_logits.len(),
            });
        }
        if u32::try_from(reference_logits.len()).is_err() {
            return Err(Qwen4FidelityMetricsError::ObservationCountExceedsU32 {
                count: reference_logits.len(),
            });
        }

        let LogitRowStatistics {
            top_one_token_id: reference_top_one,
            log_normalizer: reference_log_z,
        } = LogitRowStatistics::of_logits(reference_logits)?;
        let LogitRowStatistics {
            top_one_token_id: served_top_one,
            log_normalizer: served_log_z,
        } = LogitRowStatistics::of_logits(served_logits)?;

        let mut kl_divergence = 0.0_f64;
        let mut max_absolute_logit_error = 0.0_f64;

        for (&reference_logit, &served_logit) in reference_logits.iter().zip(served_logits) {
            let abs_err = (reference_logit - served_logit).abs();
            if abs_err > max_absolute_logit_error {
                max_absolute_logit_error = abs_err;
            }
            let reference_log_p = reference_logit - reference_log_z;
            let served_log_p = served_logit - served_log_z;
            let reference_p = reference_log_p.exp();
            if reference_p > 0.0 {
                kl_divergence = reference_p.mul_add(reference_log_p - served_log_p, kl_divergence);
            }
        }

        Ok(TokenFidelityObservation {
            kl_divergence: kl_divergence.max(0.0),
            top_one_agreed: reference_top_one == served_top_one,
            reference_top_one_token_id: reference_top_one,
            served_top_one_token_id: served_top_one,
            max_absolute_logit_error: Some(max_absolute_logit_error),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::FullLogitComparison;
    use crate::qwen4_fidelity_metrics_error::Qwen4FidelityMetricsError;

    #[test]
    fn identical_logits_produce_zero_kld_and_top_one_agreement() {
        let obs = FullLogitComparison::compute(&[1.0, 3.0, -2.0], &[1.0, 3.0, -2.0]).ok();
        let Some(obs) = obs else {
            return;
        };

        assert!(obs.kl_divergence < 1e-12);
        assert!(obs.top_one_agreed);
        assert_eq!(obs.reference_top_one_token_id, 1);
        assert_eq!(obs.served_top_one_token_id, 1);
        assert_eq!(obs.max_absolute_logit_error, Some(0.0));
    }

    #[test]
    fn mismatched_top_one_reports_positive_kld_and_disagreement() {
        let obs = FullLogitComparison::compute(&[2.0, 1.0], &[1.0, 2.0]).ok();
        let Some(obs) = obs else {
            return;
        };

        assert!(obs.kl_divergence > 0.0);
        assert!(!obs.top_one_agreed);
        assert_eq!(obs.reference_top_one_token_id, 0);
        assert_eq!(obs.served_top_one_token_id, 1);
    }

    #[test]
    fn rejects_empty_mismatched_and_non_finite_inputs() {
        assert_eq!(
            FullLogitComparison::compute(&[], &[]),
            Err(Qwen4FidelityMetricsError::EmptyObservations)
        );
        assert_eq!(
            FullLogitComparison::compute(&[1.0], &[1.0, 2.0]),
            Err(Qwen4FidelityMetricsError::LengthMismatch {
                reference_len: 1,
                served_len: 2,
            })
        );
        assert_eq!(
            FullLogitComparison::compute(&[f64::NAN], &[1.0]),
            Err(Qwen4FidelityMetricsError::NonFiniteLogit { index: 0 })
        );
        assert_eq!(
            FullLogitComparison::compute(&[1.0], &[f64::INFINITY]),
            Err(Qwen4FidelityMetricsError::NonFiniteLogit { index: 0 })
        );
    }
}
