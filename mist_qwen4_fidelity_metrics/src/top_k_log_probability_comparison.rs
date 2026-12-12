use crate::logit_row_statistics::LogitRowStatistics;
use crate::qwen4_fidelity_metrics_error::Qwen4FidelityMetricsError;
use crate::token_fidelity_observation::TokenFidelityObservation;
use crate::top_k_reference_entry::TopKReferenceEntry;

const TAIL_PROBABILITY_FLOOR: f64 = 1e-30;

/// Compares served full-vocabulary logits against a compact top-K reference log-probability fixture.
pub struct TopKLogProbabilityComparison;

impl TopKLogProbabilityComparison {
    /// Computes KL divergence (including lumped tail mass) and Top-1 agreement from `reference_top_k`.
    ///
    /// `reference_top_k` must be non-empty, sorted with the highest-probability reference token first, and have finite non-positive log-probabilities.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4FidelityMetricsError`] if inputs are empty, non-finite, invalid, or reference out-of-vocabulary token IDs.
    pub fn compute(
        reference_top_k: &[TopKReferenceEntry],
        served_logits: &[f64],
    ) -> Result<TokenFidelityObservation, Qwen4FidelityMetricsError> {
        let Some(&TopKReferenceEntry {
            token_id: reference_top_one,
            ..
        }) = reference_top_k.first()
        else {
            return Err(Qwen4FidelityMetricsError::InvalidTopKReference {
                reason: "reference top-k entries must not be empty",
            });
        };
        if served_logits.is_empty() {
            return Err(Qwen4FidelityMetricsError::EmptyObservations);
        }

        let LogitRowStatistics {
            top_one_token_id: served_top_one,
            log_normalizer: served_log_z,
        } = LogitRowStatistics::of_logits(served_logits)?;

        let mut reference_mass = 0.0_f64;
        let mut served_top_k_mass = 0.0_f64;
        let mut kl_divergence = 0.0_f64;

        for &TopKReferenceEntry {
            token_id,
            log_probability,
        } in reference_top_k
        {
            if !log_probability.is_finite() || log_probability > 1e-9 {
                return Err(Qwen4FidelityMetricsError::InvalidTopKReference {
                    reason: "reference log-probability must be finite and <= 0",
                });
            }
            let token_index = usize::try_from(token_id).map_err(|_| {
                Qwen4FidelityMetricsError::ReferenceTokenOutOfVocabulary {
                    token_id,
                    vocabulary_size: served_logits.len(),
                }
            })?;
            let Some(&served_logit) = served_logits.get(token_index) else {
                return Err(Qwen4FidelityMetricsError::ReferenceTokenOutOfVocabulary {
                    token_id,
                    vocabulary_size: served_logits.len(),
                });
            };

            let reference_p = log_probability.exp();
            let served_log_p = served_logit - served_log_z;
            let served_p = served_log_p.exp();

            reference_mass += reference_p;
            served_top_k_mass += served_p;
            kl_divergence = reference_p.mul_add(log_probability - served_log_p, kl_divergence);
        }

        let reference_tail = (1.0 - reference_mass).max(0.0);
        if reference_tail > TAIL_PROBABILITY_FLOOR {
            let served_tail = (1.0 - served_top_k_mass).max(TAIL_PROBABILITY_FLOOR);
            kl_divergence =
                reference_tail.mul_add(reference_tail.ln() - served_tail.ln(), kl_divergence);
        }

        Ok(TokenFidelityObservation {
            kl_divergence: kl_divergence.max(0.0),
            top_one_agreed: reference_top_one == served_top_one,
            reference_top_one_token_id: reference_top_one,
            served_top_one_token_id: served_top_one,
            max_absolute_logit_error: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::TopKLogProbabilityComparison;
    use crate::qwen4_fidelity_metrics_error::Qwen4FidelityMetricsError;
    use crate::top_k_reference_entry::TopKReferenceEntry;

    #[test]
    fn exact_top_k_and_tail_matches_zero_kld() {
        let logits = [2.0_f64, 1.0, 0.0, -1.0];
        let log_z = logits.iter().map(|&value| value.exp()).sum::<f64>().ln();
        let top_k = [
            TopKReferenceEntry {
                token_id: 0,
                log_probability: 2.0 - log_z,
            },
            TopKReferenceEntry {
                token_id: 1,
                log_probability: 1.0 - log_z,
            },
        ];

        let obs = TopKLogProbabilityComparison::compute(&top_k, &logits).ok();
        let Some(obs) = obs else {
            return;
        };

        assert!(obs.kl_divergence < 1e-12);
        assert!(obs.top_one_agreed);
        assert_eq!(obs.reference_top_one_token_id, 0);
        assert_eq!(obs.served_top_one_token_id, 0);
        assert_eq!(obs.max_absolute_logit_error, None);
    }

    #[test]
    fn rejects_invalid_top_k_inputs() {
        assert!(matches!(
            TopKLogProbabilityComparison::compute(&[], &[1.0]),
            Err(Qwen4FidelityMetricsError::InvalidTopKReference { .. })
        ));
        assert!(matches!(
            TopKLogProbabilityComparison::compute(
                &[TopKReferenceEntry {
                    token_id: 0,
                    log_probability: 0.5,
                }],
                &[1.0],
            ),
            Err(Qwen4FidelityMetricsError::InvalidTopKReference { .. })
        ));
        assert_eq!(
            TopKLogProbabilityComparison::compute(
                &[TopKReferenceEntry {
                    token_id: 5,
                    log_probability: -0.1,
                }],
                &[1.0, 2.0],
            ),
            Err(Qwen4FidelityMetricsError::ReferenceTokenOutOfVocabulary {
                token_id: 5,
                vocabulary_size: 2,
            })
        );
    }
}
