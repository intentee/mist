use std::collections::BTreeMap;

use serde::Serialize;

use crate::abstention_metrics::AbstentionMetrics;
use crate::calibration_metrics::CalibrationMetrics;
use crate::decision_eval_error::DecisionEvalError;
use crate::decision_eval_observation::DecisionEvalObservation;
use crate::saturating_usize_to_u32_f64::saturating_usize_to_u32_f64;
use crate::selective_prediction_metrics::SelectivePredictionMetrics;
use crate::soft_label_metrics::SoftLabelMetrics;

const MIN_PROBABILITY: f64 = 1e-15;
const PROBABILITY_SUM_TOLERANCE: f64 = 1e-4;

/// Unified 9-axis decision evaluation summary across accuracy, proper scoring, calibration,
/// selective prediction, abstention, ordinal utility, and soft-label alignment.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct DecisionEvalSummary {
    pub item_count: usize,
    pub accuracy: f64,
    pub chance_corrected_accuracy: f64,
    pub macro_accuracy: f64,
    pub expected_option_score_mean_absolute_error: Option<f64>,
    pub mean_negative_log_likelihood: f64,
    pub mean_brier_score: f64,
    pub brier_skill_score: f64,
    pub calibration: CalibrationMetrics,
    pub selective_prediction: SelectivePredictionMetrics,
    pub abstention: AbstentionMetrics,
    pub soft_labels: Option<SoftLabelMetrics>,
}

impl DecisionEvalSummary {
    /// Validates observations and computes all core decision evaluation axes.
    ///
    /// # Errors
    ///
    /// Returns [`DecisionEvalError`] when observations are empty or contain invalid probabilities or indices.
    pub fn from_observations(
        observations: &[DecisionEvalObservation],
    ) -> Result<Self, DecisionEvalError> {
        if observations.is_empty() {
            return Err(DecisionEvalError::EmptyObservations);
        }

        let mut correct_count = 0_usize;
        let mut intelligence_sum = 0.0;
        let mut nll_sum = 0.0;
        let mut brier_sum = 0.0;
        let mut uniform_brier_sum = 0.0;
        let mut ordinal_mae_sum = 0.0;
        let mut ordinal_count = 0_usize;
        let mut per_class_totals: BTreeMap<usize, (usize, usize)> = BTreeMap::new();

        for (index, observation) in observations.iter().enumerate() {
            Self::validate_observation(index, observation)?;
            let DecisionEvalObservation {
                probabilities,
                predicted_index,
                true_index,
                option_scores,
                ..
            } = observation;
            let option_count = probabilities.len();
            let option_count_f64 = saturating_usize_to_u32_f64(option_count);
            let is_correct = *predicted_index == *true_index;
            if is_correct {
                correct_count = correct_count.saturating_add(1);
            }
            let chance = 1.0 / option_count_f64;
            let indicator = if is_correct { 1.0 } else { 0.0 };
            intelligence_sum += (indicator - chance) / (1.0 - chance);

            let class_entry = per_class_totals.entry(*true_index).or_insert((0, 0));
            class_entry.0 = class_entry.0.saturating_add(usize::from(is_correct));
            class_entry.1 = class_entry.1.saturating_add(1);

            let true_prob = probabilities
                .get(*true_index)
                .copied()
                .unwrap_or(MIN_PROBABILITY)
                .max(MIN_PROBABILITY);
            nll_sum += -true_prob.ln();

            let brier: f64 = probabilities
                .iter()
                .enumerate()
                .map(|(class_index, &prob)| {
                    let target = if class_index == *true_index { 1.0 } else { 0.0 };
                    let diff = prob - target;
                    diff * diff
                })
                .sum();
            brier_sum += brier;
            uniform_brier_sum += 1.0 - 1.0 / option_count_f64;

            if let Some(scores) = option_scores {
                let true_score = scores.get(*true_index).copied().unwrap_or(0.0);
                let expected_value: f64 = probabilities
                    .iter()
                    .zip(scores)
                    .map(|(&prob, &score)| prob * score)
                    .sum();
                ordinal_mae_sum += (expected_value - true_score).abs();
                ordinal_count = ordinal_count.saturating_add(1);
            }
        }

        let count_f64 = saturating_usize_to_u32_f64(observations.len());
        let macro_accuracy = per_class_totals
            .values()
            .map(|&(hits, total)| {
                saturating_usize_to_u32_f64(hits) / saturating_usize_to_u32_f64(total)
            })
            .sum::<f64>()
            / saturating_usize_to_u32_f64(per_class_totals.len());
        let mean_brier_score = brier_sum / count_f64;
        let mean_uniform_brier = uniform_brier_sum / count_f64;
        let brier_skill_score = 1.0 - mean_brier_score / mean_uniform_brier;
        let expected_option_score_mean_absolute_error = if ordinal_count == 0 {
            None
        } else {
            Some(ordinal_mae_sum / saturating_usize_to_u32_f64(ordinal_count))
        };

        Ok(Self {
            item_count: observations.len(),
            accuracy: saturating_usize_to_u32_f64(correct_count) / count_f64,
            chance_corrected_accuracy: intelligence_sum / count_f64,
            macro_accuracy,
            expected_option_score_mean_absolute_error,
            mean_negative_log_likelihood: nll_sum / count_f64,
            mean_brier_score,
            brier_skill_score,
            calibration: CalibrationMetrics::compute(observations),
            selective_prediction: SelectivePredictionMetrics::compute(observations),
            abstention: AbstentionMetrics::compute(observations),
            soft_labels: SoftLabelMetrics::compute(observations),
        })
    }

    fn is_normalized_probability_distribution(values: &[f64]) -> bool {
        if values.iter().any(|&prob| !prob.is_finite() || prob < 0.0) {
            return false;
        }
        let sum: f64 = values.iter().sum();
        (sum - 1.0).abs() <= PROBABILITY_SUM_TOLERANCE
    }

    fn validate_observation(
        index: usize,
        DecisionEvalObservation {
            probabilities,
            predicted_index,
            true_index,
            confidence,
            option_scores,
            soft_target_probabilities,
            ..
        }: &DecisionEvalObservation,
    ) -> Result<(), DecisionEvalError> {
        let option_count = probabilities.len();
        if option_count < 2 {
            return Err(DecisionEvalError::InsufficientOptions {
                index,
                option_count,
            });
        }
        if !Self::is_normalized_probability_distribution(probabilities) {
            return Err(DecisionEvalError::InvalidProbabilities { index });
        }
        if !confidence.is_finite() || !(0.0..=1.0).contains(confidence) {
            return Err(DecisionEvalError::InvalidConfidence { index });
        }
        if *predicted_index >= option_count {
            return Err(DecisionEvalError::LabelIndexOutOfRange {
                index,
                label_index: *predicted_index,
                option_count,
            });
        }
        if *true_index >= option_count {
            return Err(DecisionEvalError::LabelIndexOutOfRange {
                index,
                label_index: *true_index,
                option_count,
            });
        }
        if let Some(scores) = option_scores
            && (scores.len() != option_count || scores.iter().any(|score| !score.is_finite()))
        {
            return Err(DecisionEvalError::InvalidOptionScores { index });
        }
        if let Some(target) = soft_target_probabilities {
            if target.len() != option_count {
                return Err(DecisionEvalError::SoftTargetLengthMismatch {
                    index,
                    target_len: target.len(),
                    option_count,
                });
            }
            if !Self::is_normalized_probability_distribution(target) {
                return Err(DecisionEvalError::InvalidSoftTargetProbabilities { index });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::DecisionEvalSummary;
    use crate::decision_eval_error::DecisionEvalError;
    use crate::decision_eval_observation::DecisionEvalObservation;

    fn valid_obs(probs: Vec<f64>, pred: usize, truth: usize) -> DecisionEvalObservation {
        DecisionEvalObservation {
            group_id: "g".to_owned(),
            confidence: probs.iter().copied().fold(0.0_f64, f64::max),
            probabilities: probs,
            predicted_index: pred,
            true_index: truth,
            is_abstention_case: false,
            abstention_option_index: None,
            option_scores: Some(vec![0.0, 1.0]),
            soft_target_probabilities: Some(vec![0.9, 0.1]),
        }
    }

    #[test]
    fn summarizes_all_axes_and_validates_inputs() {
        assert!(matches!(
            DecisionEvalSummary::from_observations(&[]),
            Err(DecisionEvalError::EmptyObservations)
        ));

        let summary = DecisionEvalSummary::from_observations(&[
            valid_obs(vec![0.9, 0.1], 0, 0),
            valid_obs(vec![0.2, 0.8], 1, 1),
        ])
        .unwrap();
        assert_eq!(summary.item_count, 2);
        assert!((summary.accuracy - 1.0).abs() < 1e-12);
        assert!((summary.chance_corrected_accuracy - 1.0).abs() < 1e-12);
        assert!((summary.macro_accuracy - 1.0).abs() < 1e-12);
        assert!(summary.brier_skill_score > 0.8);
        assert!(summary.expected_option_score_mean_absolute_error.unwrap() < 0.2);
        assert!(summary.soft_labels.is_some());

        let without_scores = DecisionEvalObservation {
            option_scores: None,
            soft_target_probabilities: None,
            ..valid_obs(vec![0.4, 0.6], 1, 0)
        };
        let wrong_summary = DecisionEvalSummary::from_observations(&[without_scores]).unwrap();
        assert_eq!(
            wrong_summary.expected_option_score_mean_absolute_error,
            None
        );
        assert!((wrong_summary.accuracy - 0.0).abs() < 1e-12);

        let mut bad_options = valid_obs(vec![1.0], 0, 0);
        bad_options.option_scores = None;
        bad_options.soft_target_probabilities = None;
        assert!(matches!(
            DecisionEvalSummary::from_observations(&[bad_options]),
            Err(DecisionEvalError::InsufficientOptions { .. })
        ));
        assert!(matches!(
            DecisionEvalSummary::from_observations(&[valid_obs(vec![-0.1, 1.1], 0, 0)]),
            Err(DecisionEvalError::InvalidProbabilities { .. })
        ));
        assert!(matches!(
            DecisionEvalSummary::from_observations(&[valid_obs(vec![0.5, 0.2], 0, 0)]),
            Err(DecisionEvalError::InvalidProbabilities { .. })
        ));
        let mut bad_conf = valid_obs(vec![0.5, 0.5], 0, 0);
        bad_conf.confidence = 1.5;
        assert!(matches!(
            DecisionEvalSummary::from_observations(&[bad_conf]),
            Err(DecisionEvalError::InvalidConfidence { index: 0 })
        ));
        let mut bad_scores = valid_obs(vec![0.5, 0.5], 0, 0);
        bad_scores.option_scores = Some(vec![0.0, f64::NAN]);
        assert!(matches!(
            DecisionEvalSummary::from_observations(&[bad_scores]),
            Err(DecisionEvalError::InvalidOptionScores { index: 0 })
        ));
        assert!(matches!(
            DecisionEvalSummary::from_observations(&[valid_obs(vec![0.5, 0.5], 5, 0)]),
            Err(DecisionEvalError::LabelIndexOutOfRange { .. })
        ));
        assert!(matches!(
            DecisionEvalSummary::from_observations(&[valid_obs(vec![0.5, 0.5], 0, 5)]),
            Err(DecisionEvalError::LabelIndexOutOfRange { .. })
        ));
        let mut bad_soft = valid_obs(vec![0.5, 0.5], 0, 0);
        bad_soft.soft_target_probabilities = Some(vec![1.0]);
        assert!(matches!(
            DecisionEvalSummary::from_observations(&[bad_soft]),
            Err(DecisionEvalError::SoftTargetLengthMismatch { .. })
        ));
        let mut bad_soft_sum = valid_obs(vec![0.5, 0.5], 0, 0);
        bad_soft_sum.soft_target_probabilities = Some(vec![0.2, 0.2]);
        assert!(matches!(
            DecisionEvalSummary::from_observations(&[bad_soft_sum]),
            Err(DecisionEvalError::InvalidSoftTargetProbabilities { index: 0 })
        ));
    }
}
