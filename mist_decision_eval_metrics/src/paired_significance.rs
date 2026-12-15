use serde::Serialize;

use crate::decision_eval_error::DecisionEvalError;
use crate::saturating_usize_to_u32_f64::saturating_usize_to_u32_f64;

fn binomial_lower_tail_half(trials: usize, max_successes: usize) -> f64 {
    let trials_f64 = saturating_usize_to_u32_f64(trials);
    let log_half = 0.5_f64.ln();
    let mut sum = 0.0_f64;
    let mut log_binom = 0.0_f64;
    for successes in 0..=max_successes {
        if successes > 0 {
            let k_f64 = saturating_usize_to_u32_f64(successes);
            log_binom += (trials_f64 - k_f64).ln_1p() - k_f64.ln();
        }
        sum += trials_f64.mul_add(log_half, log_binom).exp();
    }
    sum
}

/// Exact two-sided `McNemar` test result and Holm–Bonferroni multiple-comparison adjustment.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct PairedSignificance {
    pub baseline_only_correct: usize,
    pub candidate_only_correct: usize,
    pub exact_mcnemar_p_value: f64,
}

impl PairedSignificance {
    /// Computes the exact two-sided `McNemar` binomial test on paired correctness outcomes.
    ///
    /// # Errors
    ///
    /// Returns [`DecisionEvalError::PairedLengthMismatch`] when the slices differ in length.
    pub fn exact_mcnemar(
        baseline_correct: &[bool],
        candidate_correct: &[bool],
    ) -> Result<Self, DecisionEvalError> {
        if baseline_correct.len() != candidate_correct.len() {
            return Err(DecisionEvalError::PairedLengthMismatch {
                left_len: baseline_correct.len(),
                right_len: candidate_correct.len(),
            });
        }
        let mut baseline_only = 0_usize;
        let mut candidate_only = 0_usize;
        for (&base, &cand) in baseline_correct.iter().zip(candidate_correct) {
            match (base, cand) {
                (true, false) => baseline_only = baseline_only.saturating_add(1),
                (false, true) => candidate_only = candidate_only.saturating_add(1),
                (true, true) | (false, false) => {}
            }
        }
        let discordant = baseline_only.saturating_add(candidate_only);
        let exact_mcnemar_p_value = if discordant == 0 {
            1.0
        } else {
            let tail_k = baseline_only.min(candidate_only);
            let one_sided = binomial_lower_tail_half(discordant, tail_k);
            (2.0 * one_sided).min(1.0)
        };
        Ok(Self {
            baseline_only_correct: baseline_only,
            candidate_only_correct: candidate_only,
            exact_mcnemar_p_value,
        })
    }

    /// Applies Holm–Bonferroni step-down family-wise error correction to raw $p$-values.
    #[must_use]
    pub fn holm_bonferroni_adjust(raw_p_values: &[f64]) -> Vec<f64> {
        let count = raw_p_values.len();
        let mut indexed: Vec<(usize, f64)> = raw_p_values
            .iter()
            .copied()
            .enumerate()
            .map(|(index, p_value)| {
                let sanitized = if p_value.is_finite() {
                    p_value.clamp(0.0, 1.0)
                } else {
                    1.0
                };
                (index, sanitized)
            })
            .collect();
        indexed.sort_by(|&(_, left_p), &(_, right_p)| left_p.total_cmp(&right_p));

        let mut adjusted = vec![1.0_f64; count];
        let mut running_max = 0.0_f64;
        for (rank, &(original_index, p_value)) in indexed.iter().enumerate() {
            let multiplier = saturating_usize_to_u32_f64(count.saturating_sub(rank));
            let scaled = (p_value * multiplier).min(1.0);
            running_max = running_max.max(scaled);
            for (idx, slot) in adjusted.iter_mut().enumerate() {
                if idx == original_index {
                    *slot = running_max;
                }
            }
        }
        adjusted
    }
}

#[cfg(test)]
mod tests {
    use super::PairedSignificance;
    use crate::decision_eval_error::DecisionEvalError;

    #[test]
    fn exact_mcnemar_and_holm_bonferroni_match_analytical_values() {
        let identical = PairedSignificance::exact_mcnemar(&[true, false], &[true, false]).unwrap();
        assert!((identical.exact_mcnemar_p_value - 1.0).abs() < 1e-12);

        let base = vec![false; 12];
        let cand = vec![true; 12];
        let sig = PairedSignificance::exact_mcnemar(&base, &cand).unwrap();
        assert_eq!(sig.baseline_only_correct, 0);
        assert_eq!(sig.candidate_only_correct, 12);
        let expected = 2.0 * 0.5_f64.powi(12);
        assert!((sig.exact_mcnemar_p_value - expected).abs() < 1e-12);

        let mixed = PairedSignificance::exact_mcnemar(
            &[true, true, false, false],
            &[false, true, true, false],
        )
        .unwrap();
        assert_eq!(mixed.baseline_only_correct, 1);
        assert_eq!(mixed.candidate_only_correct, 1);
        assert!((mixed.exact_mcnemar_p_value - 1.0).abs() < 1e-12);

        let adjusted = PairedSignificance::holm_bonferroni_adjust(&[0.04, 0.01, 0.03]);
        assert!((adjusted.get(1).copied().unwrap_or(0.0) - 0.03).abs() < 1e-12);
        assert!((adjusted.get(2).copied().unwrap_or(0.0) - 0.06).abs() < 1e-12);
        assert!((adjusted.first().copied().unwrap_or(0.0) - 0.06).abs() < 1e-12);

        let with_nan = PairedSignificance::holm_bonferroni_adjust(&[0.01, f64::NAN, 0.03]);
        assert!((with_nan.first().copied().unwrap_or(0.0) - 0.03).abs() < 1e-12);
        assert!((with_nan.get(1).copied().unwrap_or(0.0) - 1.0).abs() < 1e-12);
        assert!((with_nan.get(2).copied().unwrap_or(0.0) - 0.06).abs() < 1e-12);

        assert!(matches!(
            PairedSignificance::exact_mcnemar(&[true], &[]),
            Err(DecisionEvalError::PairedLengthMismatch {
                left_len: 1,
                right_len: 0
            })
        ));
    }
}
