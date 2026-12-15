use crate::logit_row_statistics::LogitRowStatistics;
use crate::qwen4_fidelity_metrics_error::Qwen4FidelityMetricsError;
use crate::token_fidelity_observation::TokenFidelityObservation;
use crate::top_k_log_probability_entry::TopKLogProbabilityEntry;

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
    pub fn compute_from_full_logits(
        reference_top_k: &[TopKLogProbabilityEntry],
        served_logits: &[f64],
    ) -> Result<TokenFidelityObservation, Qwen4FidelityMetricsError> {
        let Some(&TopKLogProbabilityEntry {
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
        } = LogitRowStatistics::compute(served_logits)?;

        let mut reference_mass = 0.0_f64;
        let mut served_top_k_mass = 0.0_f64;
        let mut kl_divergence = 0.0_f64;

        for &TopKLogProbabilityEntry {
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

    /// Computes KL divergence (with lumped tail mass) and Top-1 agreement from two top-K log-probability lists.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4FidelityMetricsError`] if either slice is empty or contains invalid log-probabilities.
    pub fn compute_from_top_k(
        reference_top_k: &[TopKLogProbabilityEntry],
        served_top_k: &[TopKLogProbabilityEntry],
    ) -> Result<TokenFidelityObservation, Qwen4FidelityMetricsError> {
        let Some(&TopKLogProbabilityEntry {
            token_id: reference_top_one,
            ..
        }) = reference_top_k.first()
        else {
            return Err(Qwen4FidelityMetricsError::InvalidTopKReference {
                reason: "reference top-k entries must not be empty",
            });
        };
        let Some(&TopKLogProbabilityEntry {
            token_id: served_top_one,
            ..
        }) = served_top_k.first()
        else {
            return Err(Qwen4FidelityMetricsError::EmptyObservations);
        };

        let mut served_total_mass = 0.0_f64;
        let mut min_served_p = 1.0_f64;
        for &TopKLogProbabilityEntry {
            log_probability, ..
        } in served_top_k
        {
            if !log_probability.is_finite() || log_probability > 1e-9 {
                return Err(Qwen4FidelityMetricsError::InvalidTopKReference {
                    reason: "served log-probability must be finite and <= 0",
                });
            }
            let prob = log_probability.exp();
            served_total_mass += prob;
            min_served_p = min_served_p.min(prob);
        }
        let served_missing_p = (1.0 - served_total_mass)
            .max(TAIL_PROBABILITY_FLOOR)
            .min(min_served_p.max(TAIL_PROBABILITY_FLOOR));
        let served_missing_log_p = served_missing_p.ln();

        let mut reference_mass = 0.0_f64;
        let mut served_accounted_mass = 0.0_f64;
        let mut kl_divergence = 0.0_f64;

        for &TopKLogProbabilityEntry {
            token_id,
            log_probability,
        } in reference_top_k
        {
            if !log_probability.is_finite() || log_probability > 1e-9 {
                return Err(Qwen4FidelityMetricsError::InvalidTopKReference {
                    reason: "reference log-probability must be finite and <= 0",
                });
            }
            let reference_p = log_probability.exp();
            reference_mass += reference_p;

            let (served_log_p, served_p) = served_top_k
                .iter()
                .find(|&&TopKLogProbabilityEntry { token_id: sid, .. }| sid == token_id)
                .map_or(
                    (served_missing_log_p, served_missing_p),
                    |&TopKLogProbabilityEntry {
                         log_probability: served_lp,
                         ..
                     }| (served_lp, served_lp.exp()),
                );
            served_accounted_mass += served_p;
            kl_divergence = reference_p.mul_add(log_probability - served_log_p, kl_divergence);
        }

        let reference_tail = (1.0 - reference_mass).max(0.0);
        if reference_tail > TAIL_PROBABILITY_FLOOR {
            let served_tail = (1.0 - served_accounted_mass).max(TAIL_PROBABILITY_FLOOR);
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
    use crate::top_k_log_probability_entry::TopKLogProbabilityEntry;

    #[test]
    fn exact_top_k_and_tail_matches_zero_kld() {
        let logits = [2.0_f64, 1.0, 0.0, -1.0];
        let log_z = logits.iter().map(|&value| value.exp()).sum::<f64>().ln();
        let top_k = [
            TopKLogProbabilityEntry {
                token_id: 0,
                log_probability: 2.0 - log_z,
            },
            TopKLogProbabilityEntry {
                token_id: 1,
                log_probability: 1.0 - log_z,
            },
        ];

        let obs = TopKLogProbabilityComparison::compute_from_full_logits(&top_k, &logits).ok();
        let Some(obs) = obs else {
            return;
        };

        assert!(obs.kl_divergence < 1e-12);
        assert!(obs.top_one_agreed);
        assert_eq!(obs.reference_top_one_token_id, 0);
        assert_eq!(obs.served_top_one_token_id, 0);
        assert_eq!(obs.max_absolute_logit_error, None);

        let top_k_obs = TopKLogProbabilityComparison::compute_from_top_k(&top_k, &top_k).ok();
        assert!(matches!(
            top_k_obs,
            Some(ref value) if value.kl_divergence < 1e-12 && value.top_one_agreed
        ));
    }

    #[test]
    fn rejects_invalid_top_k_inputs() {
        assert!(matches!(
            TopKLogProbabilityComparison::compute_from_full_logits(&[], &[1.0]),
            Err(Qwen4FidelityMetricsError::InvalidTopKReference { .. })
        ));
        assert!(matches!(
            TopKLogProbabilityComparison::compute_from_full_logits(
                &[TopKLogProbabilityEntry {
                    token_id: 0,
                    log_probability: 0.5,
                }],
                &[1.0],
            ),
            Err(Qwen4FidelityMetricsError::InvalidTopKReference { .. })
        ));
        assert_eq!(
            TopKLogProbabilityComparison::compute_from_full_logits(
                &[TopKLogProbabilityEntry {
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

    #[test]
    fn disjoint_top_k_accounts_for_missing_token_mass_before_tail() {
        let reference = [TopKLogProbabilityEntry {
            token_id: 1,
            log_probability: 0.6_f64.ln(),
        }];
        let served = [TopKLogProbabilityEntry {
            token_id: 2,
            log_probability: 0.9_f64.ln(),
        }];
        let obs = TopKLogProbabilityComparison::compute_from_top_k(&reference, &served)
            .expect("disjoint top-k");
        assert!(!obs.top_one_agreed);
        let expected = 0.6_f64.mul_add((0.6_f64 / 0.1).ln(), 0.4 * (0.4_f64 / 0.9).ln());
        assert!((obs.kl_divergence - expected).abs() < 1e-12);
    }
}
