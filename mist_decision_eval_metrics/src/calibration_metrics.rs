use std::f64::consts::TAU;

use serde::Serialize;

use crate::decision_eval_observation::DecisionEvalObservation;
use crate::saturating_usize_to_u32_f64::saturating_usize_to_u32_f64;

const ECE_BIN_COUNT: usize = 10;
const SMOOTH_ECE_GRID_POINTS: usize = 101;
const SMOOTH_ECE_BANDWIDTH: f64 = 0.05;

struct ConfidenceOutcome {
    confidence: f64,
    correct: f64,
}

/// Calibration metrics: 10-bin ECE, equal-mass ACE, classwise SCE, and reflected-kernel `SmoothECE`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct CalibrationMetrics {
    pub expected_calibration_error_10_bin: f64,
    pub adaptive_calibration_error: f64,
    pub static_classwise_calibration_error: f64,
    pub smooth_expected_calibration_error: f64,
}

impl CalibrationMetrics {
    #[must_use]
    pub fn compute(observations: &[DecisionEvalObservation]) -> Self {
        let count = observations.len();
        if count == 0 {
            return Self {
                expected_calibration_error_10_bin: 0.0,
                adaptive_calibration_error: 0.0,
                static_classwise_calibration_error: 0.0,
                smooth_expected_calibration_error: 0.0,
            };
        }
        let count_f64 = saturating_usize_to_u32_f64(count);
        let pairs: Vec<ConfidenceOutcome> = observations
            .iter()
            .map(
                |&DecisionEvalObservation {
                     confidence,
                     predicted_index,
                     true_index,
                     ..
                 }| ConfidenceOutcome {
                    confidence: confidence.clamp(0.0, 1.0),
                    correct: if predicted_index == true_index {
                        1.0
                    } else {
                        0.0
                    },
                },
            )
            .collect();

        Self {
            expected_calibration_error_10_bin: Self::compute_equal_width_ece(&pairs, count_f64),
            adaptive_calibration_error: Self::compute_ace(&pairs, count_f64),
            static_classwise_calibration_error: Self::compute_sce(observations),
            smooth_expected_calibration_error: Self::compute_smooth_ece(&pairs, count_f64),
        }
    }

    fn compute_ace(pairs: &[ConfidenceOutcome], count_f64: f64) -> f64 {
        let mut sorted: Vec<(f64, f64)> = pairs
            .iter()
            .map(
                |&ConfidenceOutcome {
                     confidence,
                     correct,
                 }| (confidence, correct),
            )
            .collect();
        sorted.sort_by(|&(left_conf, _), &(right_conf, _)| left_conf.total_cmp(&right_conf));
        let bin_count = ECE_BIN_COUNT.min(sorted.len());
        let mut total_error = 0.0;
        for bin_index in 0..bin_count {
            let start = bin_index
                .saturating_mul(sorted.len())
                .checked_div(bin_count)
                .unwrap_or(0);
            let end = bin_index
                .saturating_add(1)
                .saturating_mul(sorted.len())
                .checked_div(bin_count)
                .unwrap_or(sorted.len());
            let slice = sorted.get(start..end).unwrap_or(&[]);
            let bin_len = saturating_usize_to_u32_f64(slice.len());
            let avg_conf = slice.iter().map(|&(conf, _)| conf).sum::<f64>() / bin_len;
            let avg_acc = slice.iter().map(|&(_, acc)| acc).sum::<f64>() / bin_len;
            total_error = (bin_len / count_f64).mul_add((avg_conf - avg_acc).abs(), total_error);
        }
        total_error
    }

    fn compute_equal_width_ece(pairs: &[ConfidenceOutcome], count_f64: f64) -> f64 {
        let mut conf_sums = [0.0_f64; ECE_BIN_COUNT];
        let mut acc_sums = [0.0_f64; ECE_BIN_COUNT];
        let mut counts = [0_usize; ECE_BIN_COUNT];

        for &ConfidenceOutcome {
            confidence,
            correct,
        } in pairs
        {
            let bin_index = (0..ECE_BIN_COUNT)
                .take_while(|&bin| {
                    confidence >= saturating_usize_to_u32_f64(bin.saturating_add(1)) / 10.0
                })
                .count()
                .min(ECE_BIN_COUNT.saturating_sub(1));
            for (idx, ((conf_slot, acc_slot), count_slot)) in conf_sums
                .iter_mut()
                .zip(acc_sums.iter_mut())
                .zip(counts.iter_mut())
                .enumerate()
            {
                if idx == bin_index {
                    *conf_slot += confidence;
                    *acc_slot += correct;
                    *count_slot = count_slot.saturating_add(1);
                }
            }
        }

        conf_sums
            .into_iter()
            .zip(acc_sums)
            .zip(counts)
            .filter(|&((_, _), bin_count)| bin_count > 0)
            .map(|((conf_sum, acc_sum), bin_count)| {
                let bin_f64 = saturating_usize_to_u32_f64(bin_count);
                (bin_f64 / count_f64) * ((conf_sum / bin_f64) - (acc_sum / bin_f64)).abs()
            })
            .sum()
    }

    fn compute_sce(observations: &[DecisionEvalObservation]) -> f64 {
        let max_classes = observations
            .iter()
            .map(|DecisionEvalObservation { probabilities, .. }| probabilities.len())
            .max()
            .unwrap_or(0);
        if max_classes == 0 {
            return 0.0;
        }
        let mut class_ece_sum = 0.0;
        for class_index in 0..max_classes {
            let class_pairs: Vec<ConfidenceOutcome> = observations
                .iter()
                .filter_map(
                    |DecisionEvalObservation {
                         probabilities,
                         true_index,
                         ..
                     }| {
                        probabilities
                            .get(class_index)
                            .map(|&prob| ConfidenceOutcome {
                                confidence: prob.clamp(0.0, 1.0),
                                correct: if *true_index == class_index { 1.0 } else { 0.0 },
                            })
                    },
                )
                .collect();
            class_ece_sum += Self::compute_equal_width_ece(
                &class_pairs,
                saturating_usize_to_u32_f64(class_pairs.len()),
            );
        }
        class_ece_sum / saturating_usize_to_u32_f64(max_classes)
    }

    fn compute_smooth_ece(pairs: &[ConfidenceOutcome], count_f64: f64) -> f64 {
        let mut integral = 0.0;
        let denom = 2.0 * SMOOTH_ECE_BANDWIDTH * SMOOTH_ECE_BANDWIDTH;
        let normalizer = (TAU.sqrt() * SMOOTH_ECE_BANDWIDTH).recip();
        let last_grid_index = SMOOTH_ECE_GRID_POINTS.saturating_sub(1);
        let grid_denom = saturating_usize_to_u32_f64(last_grid_index);
        let step = 1.0 / grid_denom;

        for grid_index in 0..SMOOTH_ECE_GRID_POINTS {
            let center = saturating_usize_to_u32_f64(grid_index) / grid_denom;
            let residual_sum: f64 = pairs
                .iter()
                .map(
                    |&ConfidenceOutcome {
                         confidence,
                         correct,
                     }| {
                        let direct = confidence - center;
                        let left_reflected = confidence + center;
                        let right_reflected = 2.0 - confidence - center;
                        let reflected_kernel = normalizer
                            * ((-(direct * direct) / denom).exp()
                                + (-(left_reflected * left_reflected) / denom).exp()
                                + (-(right_reflected * right_reflected) / denom).exp());
                        reflected_kernel * (correct - confidence)
                    },
                )
                .sum();
            let trap_weight = if grid_index == 0 || grid_index == last_grid_index {
                0.5 * step
            } else {
                step
            };
            integral = trap_weight.mul_add(residual_sum.abs() / count_f64, integral);
        }
        integral
    }
}

#[cfg(test)]
mod tests {
    use super::CalibrationMetrics;
    use crate::decision_eval_observation::DecisionEvalObservation;

    fn obs(prob_a: f64, predicted: usize, truth: usize) -> DecisionEvalObservation {
        DecisionEvalObservation {
            group_id: "g".to_owned(),
            probabilities: vec![prob_a, 1.0 - prob_a],
            predicted_index: predicted,
            true_index: truth,
            confidence: prob_a.max(1.0 - prob_a),
            is_abstention_case: false,
            abstention_option_index: None,
            option_scores: None,
            soft_target_probabilities: None,
        }
    }

    #[test]
    fn perfect_and_overconfident_predictions_produce_expected_calibration_errors() {
        let empty = CalibrationMetrics::compute(&[]);
        assert!((empty.expected_calibration_error_10_bin - 0.0).abs() < 1e-12);

        let empty_probs = DecisionEvalObservation {
            probabilities: Vec::new(),
            ..obs(1.0, 0, 0)
        };
        assert!(
            CalibrationMetrics::compute(&[empty_probs])
                .static_classwise_calibration_error
                .abs()
                < 1e-12
        );

        let perfect = CalibrationMetrics::compute(&[obs(1.0, 0, 0), obs(0.0, 1, 1)]);
        assert!(perfect.expected_calibration_error_10_bin < 1e-12);
        assert!(perfect.adaptive_calibration_error < 1e-12);
        assert!(perfect.static_classwise_calibration_error < 1e-12);
        assert!(perfect.smooth_expected_calibration_error < 1e-12);

        let maximally_wrong = CalibrationMetrics::compute(&[obs(1.0, 0, 1)]);
        assert!((maximally_wrong.smooth_expected_calibration_error - 1.0).abs() < 1e-2);

        let miscalibrated = CalibrationMetrics::compute(&[
            obs(0.95, 0, 1),
            obs(0.90, 0, 1),
            obs(0.85, 0, 0),
            obs(0.60, 0, 1),
        ]);
        assert!(miscalibrated.expected_calibration_error_10_bin > 0.4);
        assert!(miscalibrated.adaptive_calibration_error > 0.4);
        assert!(miscalibrated.static_classwise_calibration_error > 0.4);
        assert!(miscalibrated.smooth_expected_calibration_error > 0.4);
    }
}
