use crate::logit_row_statistics::LogitRowStatistics;
use crate::qwen4_fidelity_metrics_error::Qwen4FidelityMetricsError;

/// Probability mass that the served distribution places inside the reference distribution's top-p nucleus.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReferenceNucleusMassCapture {
    pub reference_nucleus_token_count: usize,
    pub served_mass_in_reference_nucleus: f64,
    pub clamped_mass_capture_ratio: f64,
}

impl ReferenceNucleusMassCapture {
    /// Measures how much probability mass the served distribution places inside the reference distribution's top-p nucleus.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4FidelityMetricsError`] if inputs are empty, mismatched, non-finite, or `nucleus_mass` is outside `(0, 1]`.
    pub fn compute(
        reference_logits: &[f64],
        served_logits: &[f64],
        nucleus_mass: f64,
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
        if !nucleus_mass.is_finite() || nucleus_mass <= 0.0 || nucleus_mass > 1.0 {
            return Err(Qwen4FidelityMetricsError::InvalidNucleusMass);
        }

        let LogitRowStatistics {
            log_normalizer: reference_log_z,
            ..
        } = LogitRowStatistics::compute(reference_logits)?;
        let LogitRowStatistics {
            log_normalizer: served_log_z,
            ..
        } = LogitRowStatistics::compute(served_logits)?;

        let mut indexed_reference: Vec<(usize, f64)> = reference_logits
            .iter()
            .enumerate()
            .map(|(index, &logit)| (index, (logit - reference_log_z).exp()))
            .collect();
        indexed_reference
            .sort_by(|&(_, left_prob), &(_, right_prob)| right_prob.total_cmp(&left_prob));

        let mut cumulative_reference_mass = 0.0_f64;
        let mut served_mass_in_nucleus = 0.0_f64;
        let mut nucleus_token_count = 0_usize;

        for &(token_index, ref_prob) in &indexed_reference {
            cumulative_reference_mass += ref_prob;
            nucleus_token_count = nucleus_token_count.saturating_add(1);
            let served_prob = served_logits
                .get(token_index)
                .map_or(0.0, |&logit| (logit - served_log_z).exp());
            served_mass_in_nucleus += served_prob;
            if cumulative_reference_mass >= nucleus_mass {
                break;
            }
        }

        let clamped_mass_capture_ratio = if cumulative_reference_mass > 0.0 {
            (served_mass_in_nucleus / cumulative_reference_mass).min(1.0)
        } else {
            0.0
        };

        Ok(Self {
            reference_nucleus_token_count: nucleus_token_count,
            served_mass_in_reference_nucleus: served_mass_in_nucleus,
            clamped_mass_capture_ratio,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::ReferenceNucleusMassCapture;
    use crate::qwen4_fidelity_metrics_error::Qwen4FidelityMetricsError;

    #[test]
    fn identical_and_shifted_distributions_report_expected_nucleus_capture() {
        let reference = [4.0_f64, 1.0, -5.0, -6.0];
        let identical =
            ReferenceNucleusMassCapture::compute(&reference, &reference, 0.9).expect("identical");
        assert_eq!(identical.reference_nucleus_token_count, 1);
        assert!((identical.clamped_mass_capture_ratio - 1.0).abs() < 1e-12);

        let flipped = [-6.0_f64, -5.0, 1.0, 4.0];
        let disjoint =
            ReferenceNucleusMassCapture::compute(&reference, &flipped, 0.9).expect("flipped");
        assert!(disjoint.clamped_mass_capture_ratio < 1e-3);
    }

    #[test]
    fn rejects_invalid_inputs() {
        assert_eq!(
            ReferenceNucleusMassCapture::compute(&[], &[], 0.9),
            Err(Qwen4FidelityMetricsError::EmptyObservations)
        );
        assert_eq!(
            ReferenceNucleusMassCapture::compute(&[1.0], &[1.0, 2.0], 0.9),
            Err(Qwen4FidelityMetricsError::LengthMismatch {
                reference_len: 1,
                served_len: 2,
            })
        );
        assert_eq!(
            ReferenceNucleusMassCapture::compute(&[1.0], &[1.0], 0.0),
            Err(Qwen4FidelityMetricsError::InvalidNucleusMass)
        );
        assert_eq!(
            ReferenceNucleusMassCapture::compute(&[1.0], &[1.0], 1.5),
            Err(Qwen4FidelityMetricsError::InvalidNucleusMass)
        );
    }
}
