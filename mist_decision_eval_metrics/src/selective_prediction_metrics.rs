use std::cmp::Ordering;

use serde::Serialize;

use crate::decision_eval_observation::DecisionEvalObservation;
use crate::saturating_usize_to_u32_f64::saturating_usize_to_u32_f64;

struct RankedOutcome {
    confidence: f64,
    is_error: bool,
}

struct RiskCoverageCurveSummary {
    area_under_risk_coverage_curve: f64,
    overall_risk: f64,
    risk_at_50_percent_coverage: f64,
    coverage_at_2_percent_risk: f64,
}

/// Selective prediction metrics governing confidence-based escalation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct SelectivePredictionMetrics {
    pub area_under_risk_coverage_curve: f64,
    pub excess_area_under_risk_coverage_curve: f64,
    pub error_detection_auroc: f64,
    pub risk_at_50_percent_coverage: f64,
    pub coverage_at_2_percent_risk: f64,
    pub error_rate_at_90_percent_confidence: Option<f64>,
}

impl SelectivePredictionMetrics {
    #[must_use]
    pub fn compute(observations: &[DecisionEvalObservation]) -> Self {
        let count = observations.len();
        if count == 0 {
            return Self {
                area_under_risk_coverage_curve: 0.0,
                excess_area_under_risk_coverage_curve: 0.0,
                error_detection_auroc: 0.5,
                risk_at_50_percent_coverage: 0.0,
                coverage_at_2_percent_risk: 0.0,
                error_rate_at_90_percent_confidence: None,
            };
        }

        let mut ranked: Vec<RankedOutcome> = observations
            .iter()
            .map(
                |&DecisionEvalObservation {
                     confidence,
                     predicted_index,
                     true_index,
                     ..
                 }| RankedOutcome {
                    confidence,
                    is_error: predicted_index != true_index,
                },
            )
            .collect();
        ranked.sort_by(
            |&RankedOutcome {
                 confidence: left_conf,
                 ..
             },
             &RankedOutcome {
                 confidence: right_conf,
                 ..
             }| right_conf.total_cmp(&left_conf),
        );

        let RiskCoverageCurveSummary {
            area_under_risk_coverage_curve,
            overall_risk,
            risk_at_50_percent_coverage,
            coverage_at_2_percent_risk,
        } = Self::compute_risk_coverage_summary(&ranked);
        let oracle_aurc = if overall_risk > 0.0 && overall_risk < 1.0 {
            (1.0 - overall_risk).mul_add((1.0 - overall_risk).ln(), overall_risk)
        } else {
            overall_risk
        };
        let excess_area_under_risk_coverage_curve =
            (area_under_risk_coverage_curve - oracle_aurc).max(0.0);

        let high_conf: Vec<bool> = ranked
            .iter()
            .filter(|&&RankedOutcome { confidence, .. }| confidence >= 0.90)
            .map(|&RankedOutcome { is_error, .. }| is_error)
            .collect();
        let error_rate_at_90_percent_confidence = if high_conf.is_empty() {
            None
        } else {
            let err_count = high_conf.iter().filter(|&&is_err| is_err).count();
            Some(
                saturating_usize_to_u32_f64(err_count)
                    / saturating_usize_to_u32_f64(high_conf.len()),
            )
        };

        Self {
            area_under_risk_coverage_curve,
            excess_area_under_risk_coverage_curve,
            error_detection_auroc: Self::compute_error_auroc(&ranked),
            risk_at_50_percent_coverage,
            coverage_at_2_percent_risk,
            error_rate_at_90_percent_confidence,
        }
    }

    fn compute_error_auroc(ranked: &[RankedOutcome]) -> f64 {
        let mut error_uncertainties = Vec::new();
        let mut correct_uncertainties = Vec::new();
        for &RankedOutcome {
            confidence,
            is_error,
        } in ranked
        {
            let uncertainty = 1.0 - confidence;
            if is_error {
                error_uncertainties.push(uncertainty);
            } else {
                correct_uncertainties.push(uncertainty);
            }
        }
        if error_uncertainties.is_empty() || correct_uncertainties.is_empty() {
            return 0.5;
        }
        let mut wins = 0.0;
        for &err_u in &error_uncertainties {
            for &cor_u in &correct_uncertainties {
                match err_u.total_cmp(&cor_u) {
                    Ordering::Greater => wins += 1.0,
                    Ordering::Equal => wins += 0.5,
                    Ordering::Less => {}
                }
            }
        }
        let total_pairs = saturating_usize_to_u32_f64(error_uncertainties.len())
            * saturating_usize_to_u32_f64(correct_uncertainties.len());
        wins / total_pairs
    }

    fn compute_risk_coverage_summary(ranked: &[RankedOutcome]) -> RiskCoverageCurveSummary {
        let count = ranked.len();
        let count_f64 = saturating_usize_to_u32_f64(count);
        let mut cumulative_errors = 0.0_f64;
        let mut aurc_sum = 0.0;
        let half_index = count.div_ceil(2);
        let mut risk_at_50_percent_coverage = 0.0;
        let mut coverage_at_2_percent_risk = 0.0;
        let mut covered_before_group = 0_usize;

        let mut group_start = 0_usize;
        while let Some(&RankedOutcome {
            confidence: group_conf,
            ..
        }) = ranked.get(group_start)
        {
            let mut group_end = group_start.saturating_add(1);
            while let Some(&RankedOutcome { confidence, .. }) = ranked.get(group_end) {
                if confidence.to_bits() == group_conf.to_bits() {
                    group_end = group_end.saturating_add(1);
                } else {
                    break;
                }
            }
            let group_slice = ranked.get(group_start..group_end).unwrap_or(&[]);
            let group_len = group_slice.len();
            let group_errors = group_slice
                .iter()
                .filter(|&&RankedOutcome { is_error, .. }| is_error)
                .count();
            let tie_error_rate =
                saturating_usize_to_u32_f64(group_errors) / saturating_usize_to_u32_f64(group_len);
            for offset in 1..=group_len {
                let covered = covered_before_group.saturating_add(offset);
                let expected_errors =
                    saturating_usize_to_u32_f64(offset).mul_add(tie_error_rate, cumulative_errors);
                let risk = expected_errors / saturating_usize_to_u32_f64(covered);
                aurc_sum += risk;
                if covered == half_index {
                    risk_at_50_percent_coverage = risk;
                }
                if risk <= 0.02 {
                    coverage_at_2_percent_risk = saturating_usize_to_u32_f64(covered) / count_f64;
                }
            }
            cumulative_errors += saturating_usize_to_u32_f64(group_errors);
            covered_before_group = covered_before_group.saturating_add(group_len);
            group_start = group_end;
        }

        RiskCoverageCurveSummary {
            area_under_risk_coverage_curve: aurc_sum / count_f64,
            overall_risk: cumulative_errors / count_f64,
            risk_at_50_percent_coverage,
            coverage_at_2_percent_risk,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SelectivePredictionMetrics;
    use crate::decision_eval_observation::DecisionEvalObservation;

    fn obs(conf: f64, is_correct: bool) -> DecisionEvalObservation {
        DecisionEvalObservation {
            group_id: "g".to_owned(),
            probabilities: vec![conf, 1.0 - conf],
            predicted_index: 0,
            true_index: usize::from(!is_correct),
            confidence: conf,
            is_abstention_case: false,
            abstention_option_index: None,
            option_scores: None,
            soft_target_probabilities: None,
        }
    }

    #[test]
    fn ideal_confidence_ranking_achieves_unit_auroc_and_zero_risk_at_half_coverage() {
        let empty = SelectivePredictionMetrics::compute(&[]);
        assert!((empty.error_detection_auroc - 0.5).abs() < 1e-12);

        let all_correct = SelectivePredictionMetrics::compute(&[obs(0.95, true), obs(0.80, true)]);
        assert!((all_correct.area_under_risk_coverage_curve - 0.0).abs() < 1e-12);
        assert!((all_correct.error_detection_auroc - 0.5).abs() < 1e-12);
        assert_eq!(all_correct.error_rate_at_90_percent_confidence, Some(0.0));

        let forward_tied = [
            obs(0.95, true),
            obs(0.85, true),
            obs(0.75, true),
            obs(0.60, false),
            obs(0.60, true),
            obs(0.40, false),
        ];
        let reversed_tied = [
            obs(0.40, false),
            obs(0.60, true),
            obs(0.60, false),
            obs(0.75, true),
            obs(0.85, true),
            obs(0.95, true),
        ];
        let mixed = SelectivePredictionMetrics::compute(&forward_tied);
        let mixed_reversed = SelectivePredictionMetrics::compute(&reversed_tied);
        assert_eq!(mixed, mixed_reversed);
        assert!(mixed.error_detection_auroc > 0.85);
        assert!(mixed.risk_at_50_percent_coverage < 1e-12);
        assert!(mixed.coverage_at_2_percent_risk >= 0.5);
        assert_eq!(mixed.error_rate_at_90_percent_confidence, Some(0.0));
        assert!(mixed.excess_area_under_risk_coverage_curve >= 0.0);

        let low_conf_only = SelectivePredictionMetrics::compute(&[obs(0.55, false)]);
        assert_eq!(low_conf_only.error_rate_at_90_percent_confidence, None);
    }
}
