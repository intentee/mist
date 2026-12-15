use serde::Serialize;

use crate::decision_eval_observation::DecisionEvalObservation;
use crate::distribution_divergence::DistributionDivergence;
use crate::saturating_usize_to_u32_f64::saturating_usize_to_u32_f64;

const MIN_PROBABILITY: f64 = 1e-15;

/// Distributional alignment against soft teacher/annotator probabilities (KL, JSD, TV).
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct SoftLabelMetrics {
    pub evaluated_count: usize,
    pub mean_target_to_predicted_kl_divergence_nats: f64,
    pub mean_jensen_shannon_divergence_nats: f64,
    pub mean_total_variation_distance: f64,
}

impl SoftLabelMetrics {
    #[must_use]
    pub fn compute(observations: &[DecisionEvalObservation]) -> Option<Self> {
        let mut count = 0_usize;
        let mut kl_sum = 0.0;
        let mut js_sum = 0.0;
        let mut tv_sum = 0.0;

        for DecisionEvalObservation {
            probabilities,
            soft_target_probabilities,
            ..
        } in observations
        {
            let Some(target) = soft_target_probabilities else {
                continue;
            };
            count = count.saturating_add(1);
            let mut kl = 0.0;
            for (&predicted_p, &target_q) in probabilities.iter().zip(target) {
                let clamped_p = predicted_p.max(MIN_PROBABILITY);
                let clamped_q = target_q.max(0.0);
                if clamped_q > 0.0 {
                    kl = clamped_q.mul_add((clamped_q / clamped_p).ln(), kl);
                }
            }
            let DistributionDivergence {
                jensen_shannon_nats,
                total_variation,
            } = DistributionDivergence::compute(probabilities, target);
            kl_sum += kl.max(0.0);
            js_sum += jensen_shannon_nats;
            tv_sum += total_variation;
        }

        if count == 0 {
            return None;
        }
        let count_f64 = saturating_usize_to_u32_f64(count);
        Some(Self {
            evaluated_count: count,
            mean_target_to_predicted_kl_divergence_nats: kl_sum / count_f64,
            mean_jensen_shannon_divergence_nats: js_sum / count_f64,
            mean_total_variation_distance: tv_sum / count_f64,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::slice;

    use super::SoftLabelMetrics;
    use crate::decision_eval_observation::DecisionEvalObservation;

    #[test]
    fn identical_and_shifted_soft_labels_report_exact_kl_js_and_tv() {
        let base = DecisionEvalObservation {
            group_id: "g".to_owned(),
            probabilities: vec![0.8, 0.2],
            predicted_index: 0,
            true_index: 0,
            confidence: 0.8,
            is_abstention_case: false,
            abstention_option_index: None,
            option_scores: None,
            soft_target_probabilities: None,
        };
        assert_eq!(SoftLabelMetrics::compute(slice::from_ref(&base)), None);

        let exact = DecisionEvalObservation {
            soft_target_probabilities: Some(vec![0.8, 0.2]),
            ..base.clone()
        };
        let identical = SoftLabelMetrics::compute(&[exact]).unwrap();
        assert_eq!(identical.evaluated_count, 1);
        assert!(identical.mean_target_to_predicted_kl_divergence_nats < 1e-12);
        assert!(identical.mean_jensen_shannon_divergence_nats < 1e-12);
        assert!(identical.mean_total_variation_distance < 1e-12);

        let shifted = DecisionEvalObservation {
            probabilities: vec![1.0, 0.0],
            soft_target_probabilities: Some(vec![0.0, 1.0]),
            ..base
        };
        let diff = SoftLabelMetrics::compute(&[shifted]).unwrap();
        assert!(diff.mean_target_to_predicted_kl_divergence_nats > 1.0);
        assert!(diff.mean_jensen_shannon_divergence_nats > 0.5);
        assert!((diff.mean_total_variation_distance - 1.0).abs() < 1e-12);
    }
}
