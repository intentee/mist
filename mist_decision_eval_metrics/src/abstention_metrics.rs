use serde::Serialize;

use crate::decision_eval_observation::DecisionEvalObservation;
use crate::saturating_usize_to_u32_f64::saturating_usize_to_u32_f64;

fn ratio(numerator: usize, denominator: usize) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        saturating_usize_to_u32_f64(numerator) / saturating_usize_to_u32_f64(denominator)
    }
}

/// Abstention precision, recall, false-abstention rate, and F1 over items with an abstention option.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct AbstentionMetrics {
    pub ground_truth_abstention_count: usize,
    pub recall: f64,
    pub false_abstention_rate: f64,
    pub f1: f64,
}

impl AbstentionMetrics {
    #[must_use]
    pub fn compute(observations: &[DecisionEvalObservation]) -> Self {
        let mut true_positives = 0_usize;
        let mut false_negatives = 0_usize;
        let mut false_positives = 0_usize;
        let mut true_negatives = 0_usize;

        for &DecisionEvalObservation {
            predicted_index,
            is_abstention_case,
            abstention_option_index,
            ..
        } in observations
        {
            let Some(abstain_idx) = abstention_option_index else {
                continue;
            };
            let predicted_abstain = predicted_index == abstain_idx;
            match (is_abstention_case, predicted_abstain) {
                (true, true) => true_positives = true_positives.saturating_add(1),
                (true, false) => false_negatives = false_negatives.saturating_add(1),
                (false, true) => false_positives = false_positives.saturating_add(1),
                (false, false) => true_negatives = true_negatives.saturating_add(1),
            }
        }

        let positives = true_positives.saturating_add(false_negatives);
        let negatives = false_positives.saturating_add(true_negatives);
        let recall = ratio(true_positives, positives);
        let false_abstention_rate = ratio(false_positives, negatives);
        let predicted_positives = true_positives.saturating_add(false_positives);
        let precision = ratio(true_positives, predicted_positives);
        let f1 = if precision + recall > 0.0 {
            2.0 * precision * recall / (precision + recall)
        } else {
            0.0
        };

        Self {
            ground_truth_abstention_count: positives,
            recall,
            false_abstention_rate,
            f1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::AbstentionMetrics;
    use crate::decision_eval_observation::DecisionEvalObservation;

    fn obs(
        predicted: usize,
        is_abstention_case: bool,
        abstention_option_index: Option<usize>,
    ) -> DecisionEvalObservation {
        DecisionEvalObservation {
            group_id: "g".to_owned(),
            probabilities: vec![0.5, 0.5],
            predicted_index: predicted,
            true_index: usize::from(is_abstention_case),
            confidence: 0.5,
            is_abstention_case,
            abstention_option_index,
            option_scores: None,
            soft_target_probabilities: None,
        }
    }

    #[test]
    fn computes_abstention_recall_far_and_f1() {
        let none = AbstentionMetrics::compute(&[obs(0, false, None)]);
        assert_eq!(none.ground_truth_abstention_count, 0);
        assert!((none.f1 - 0.0).abs() < 1e-12);

        let metrics = AbstentionMetrics::compute(&[
            obs(1, true, Some(1)),
            obs(0, true, Some(1)),
            obs(1, false, Some(1)),
            obs(0, false, Some(1)),
        ]);
        assert_eq!(metrics.ground_truth_abstention_count, 2);
        assert!((metrics.recall - 0.5).abs() < 1e-12);
        assert!((metrics.false_abstention_rate - 0.5).abs() < 1e-12);
        assert!((metrics.f1 - 0.5).abs() < 1e-12);
    }
}
