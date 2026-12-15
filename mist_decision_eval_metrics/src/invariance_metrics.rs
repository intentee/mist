use std::collections::BTreeMap;

use serde::Serialize;

use crate::decision_eval_error::DecisionEvalError;
use crate::decision_eval_observation::DecisionEvalObservation;
use crate::distribution_divergence::DistributionDivergence;
use crate::saturating_usize_to_u32_f64::saturating_usize_to_u32_f64;

/// Structural invariance metrics across option permutations and paraphrases.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct InvarianceMetrics {
    pub paired_comparison_count: usize,
    pub prediction_flip_rate: f64,
    pub mean_jensen_shannon_divergence_nats: f64,
    pub mean_total_variation_distance: f64,
    pub paraphrase_group_count: usize,
    pub paraphrase_consistency: Option<f64>,
}

impl InvarianceMetrics {
    /// Computes permutation/swap invariance between aligned baseline and perturbed observations,
    /// plus within-group paraphrase agreement over `baseline`.
    ///
    /// # Errors
    ///
    /// Returns [`DecisionEvalError`] when slice lengths or paired probability vector lengths differ.
    pub fn compute(
        baseline: &[DecisionEvalObservation],
        perturbed: &[DecisionEvalObservation],
    ) -> Result<Self, DecisionEvalError> {
        if baseline.len() != perturbed.len() {
            return Err(DecisionEvalError::PairedLengthMismatch {
                left_len: baseline.len(),
                right_len: perturbed.len(),
            });
        }
        let pair_count = baseline.len();
        let mut flips = 0_usize;
        let mut js_sum = 0.0;
        let mut tv_sum = 0.0;

        for (index, (left, right)) in baseline.iter().zip(perturbed).enumerate() {
            if left.probabilities.len() != right.probabilities.len() {
                return Err(DecisionEvalError::ProbabilityLengthMismatch {
                    index,
                    left_len: left.probabilities.len(),
                    right_len: right.probabilities.len(),
                });
            }
            if left.predicted_index != right.predicted_index {
                flips = flips.saturating_add(1);
            }
            let DistributionDivergence {
                jensen_shannon_nats,
                total_variation,
            } = DistributionDivergence::compute(&left.probabilities, &right.probabilities);
            js_sum += jensen_shannon_nats;
            tv_sum += total_variation;
        }

        let (
            prediction_flip_rate,
            mean_jensen_shannon_divergence_nats,
            mean_total_variation_distance,
        ) = if pair_count == 0 {
            (0.0, 0.0, 0.0)
        } else {
            let denom = saturating_usize_to_u32_f64(pair_count);
            (
                saturating_usize_to_u32_f64(flips) / denom,
                js_sum / denom,
                tv_sum / denom,
            )
        };

        let mut grouped: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for DecisionEvalObservation {
            group_id,
            predicted_index,
            ..
        } in baseline
        {
            grouped
                .entry(group_id.as_str())
                .or_default()
                .push(*predicted_index);
        }

        let mut multi_item_groups = 0_usize;
        let mut consistent_groups = 0_usize;
        for predictions in grouped.values() {
            if predictions.len() >= 2 {
                multi_item_groups = multi_item_groups.saturating_add(1);
                if predictions
                    .first()
                    .is_some_and(|&first| predictions.iter().all(|&pred| pred == first))
                {
                    consistent_groups = consistent_groups.saturating_add(1);
                }
            }
        }
        let paraphrase_consistency = if multi_item_groups == 0 {
            None
        } else {
            Some(
                saturating_usize_to_u32_f64(consistent_groups)
                    / saturating_usize_to_u32_f64(multi_item_groups),
            )
        };

        Ok(Self {
            paired_comparison_count: pair_count,
            prediction_flip_rate,
            mean_jensen_shannon_divergence_nats,
            mean_total_variation_distance,
            paraphrase_group_count: multi_item_groups,
            paraphrase_consistency,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::InvarianceMetrics;
    use crate::decision_eval_error::DecisionEvalError;
    use crate::decision_eval_observation::DecisionEvalObservation;

    fn obs(group_id: &str, probs: Vec<f64>, predicted: usize) -> DecisionEvalObservation {
        DecisionEvalObservation {
            group_id: group_id.to_owned(),
            confidence: probs.iter().copied().fold(0.0_f64, f64::max),
            probabilities: probs,
            predicted_index: predicted,
            true_index: 0,
            is_abstention_case: false,
            abstention_option_index: None,
            option_scores: None,
            soft_target_probabilities: None,
        }
    }

    #[test]
    fn measures_flip_rate_js_tv_and_paraphrase_consistency() {
        let empty = InvarianceMetrics::compute(&[], &[]).unwrap();
        assert_eq!(empty.paired_comparison_count, 0);
        assert_eq!(empty.paraphrase_consistency, None);

        let base = vec![
            obs("g1", vec![0.8, 0.2], 0),
            obs("g1", vec![0.7, 0.3], 0),
            obs("g2", vec![0.6, 0.4], 0),
            obs("g2", vec![0.3, 0.7], 1),
            obs("solo", vec![1.0, 0.0], 0),
        ];
        let perm = vec![
            obs("g1", vec![0.8, 0.2], 0),
            obs("g1", vec![0.4, 0.6], 1),
            obs("g2", vec![0.6, 0.4], 0),
            obs("g2", vec![0.3, 0.7], 1),
            obs("solo", vec![0.0, 1.0], 1),
        ];
        let metrics = InvarianceMetrics::compute(&base, &perm).unwrap();
        assert_eq!(metrics.paired_comparison_count, 5);
        assert!((metrics.prediction_flip_rate - 0.4).abs() < 1e-12);
        assert!(metrics.mean_jensen_shannon_divergence_nats > 0.0);
        assert!(metrics.mean_total_variation_distance > 0.0);
        assert_eq!(metrics.paraphrase_group_count, 2);
        assert_eq!(metrics.paraphrase_consistency, Some(0.5));

        assert!(matches!(
            InvarianceMetrics::compute(&base, &[]),
            Err(DecisionEvalError::PairedLengthMismatch {
                left_len: 5,
                right_len: 0
            })
        ));
        assert!(matches!(
            InvarianceMetrics::compute(
                &[obs("g1", vec![0.5, 0.5], 0)],
                &[obs("g1", vec![0.3, 0.3, 0.4], 0)],
            ),
            Err(DecisionEvalError::ProbabilityLengthMismatch {
                index: 0,
                left_len: 2,
                right_len: 3,
            })
        ));
    }
}
