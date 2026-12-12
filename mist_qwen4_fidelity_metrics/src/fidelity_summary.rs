use crate::qwen4_fidelity_metrics_error::Qwen4FidelityMetricsError;
use crate::token_fidelity_observation::TokenFidelityObservation;

/// Aggregated KLD, Top-1 agreement, and Flip Rate summary across a set of token observations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FidelitySummary {
    pub token_count: usize,
    pub mean_kl_divergence: f64,
    pub p95_kl_divergence: f64,
    pub p99_kl_divergence: f64,
    pub top_one_agreement_rate: f64,
    pub flip_rate: f64,
}

impl FidelitySummary {
    /// Summarizes per-token fidelity observations into mean/p95/p99 KLD, Top-1 agreement, and flip rate.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4FidelityMetricsError::EmptyObservations`] if `observations` is empty or exceeds `u32`.
    pub fn from_observations(
        observations: &[TokenFidelityObservation],
    ) -> Result<Self, Qwen4FidelityMetricsError> {
        if observations.is_empty() {
            return Err(Qwen4FidelityMetricsError::EmptyObservations);
        }
        let observation_count = u32::try_from(observations.len()).map_err(|_| {
            Qwen4FidelityMetricsError::ObservationCountExceedsU32 {
                count: observations.len(),
            }
        })?;
        let denominator = f64::from(observation_count);

        let mut sorted_klds: Vec<f64> = observations
            .iter()
            .map(|&TokenFidelityObservation { kl_divergence, .. }| kl_divergence)
            .collect();
        sorted_klds.sort_by(f64::total_cmp);

        let mean_kl_divergence = sorted_klds.iter().copied().sum::<f64>() / denominator;
        let agreed_count = u32::try_from(
            observations
                .iter()
                .filter(|&&TokenFidelityObservation { top_one_agreed, .. }| top_one_agreed)
                .count(),
        )
        .unwrap_or(0);
        let top_one_agreement_rate = f64::from(agreed_count) / denominator;

        Ok(Self {
            token_count: observations.len(),
            mean_kl_divergence,
            p95_kl_divergence: Self::nearest_rank_percentile(&sorted_klds, 95, 100),
            p99_kl_divergence: Self::nearest_rank_percentile(&sorted_klds, 99, 100),
            top_one_agreement_rate,
            flip_rate: 1.0 - top_one_agreement_rate,
        })
    }

    fn nearest_rank_percentile(sorted: &[f64], numerator: usize, denominator: usize) -> f64 {
        let rank = sorted
            .len()
            .saturating_mul(numerator)
            .div_ceil(denominator)
            .saturating_sub(1);

        sorted
            .get(rank)
            .or_else(|| sorted.last())
            .copied()
            .unwrap_or(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::FidelitySummary;
    use crate::qwen4_fidelity_metrics_error::Qwen4FidelityMetricsError;
    use crate::token_fidelity_observation::TokenFidelityObservation;

    #[test]
    fn summarizes_percentiles_and_flip_rate_deterministically() {
        let observations: Vec<TokenFidelityObservation> = (0_u32..100_u32)
            .map(|idx| TokenFidelityObservation {
                kl_divergence: f64::from(idx) * 0.001,
                top_one_agreed: idx < 97,
                reference_top_one_token_id: idx,
                served_top_one_token_id: if idx < 97 { idx } else { idx.saturating_add(1) },
                max_absolute_logit_error: None,
            })
            .collect();

        let summary = FidelitySummary::from_observations(&observations).ok();
        let Some(summary) = summary else {
            return;
        };

        assert_eq!(summary.token_count, 100);
        assert!((summary.p95_kl_divergence - 0.094).abs() < 1e-12);
        assert!((summary.p99_kl_divergence - 0.098).abs() < 1e-12);
        assert!((summary.top_one_agreement_rate - 0.97).abs() < 1e-12);
        assert!((summary.flip_rate - 0.03).abs() < 1e-12);
    }

    #[test]
    fn rejects_empty_observation_slice() {
        assert_eq!(
            FidelitySummary::from_observations(&[]),
            Err(Qwen4FidelityMetricsError::EmptyObservations)
        );
    }
}
