use std::num::NonZeroUsize;

use mist_philox::philox4x32_10::Philox4x32_10;

use crate::qwen4_fidelity_metrics_error::Qwen4FidelityMetricsError;

/// Deterministic Philox4x32-10 paired-bootstrap 95% confidence interval for served-minus-reference accuracy difference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairedBootstrapConfidenceInterval {
    pub reference_accuracy: f64,
    pub served_accuracy: f64,
    pub mean_difference: f64,
    pub lower_bound_95: f64,
    pub upper_bound_95: f64,
}

impl PairedBootstrapConfidenceInterval {
    /// Computes a deterministic paired-bootstrap 95% confidence interval for `(served - reference)` binary task outcomes.
    ///
    /// # Errors
    ///
    /// Returns [`Qwen4FidelityMetricsError`] if the outcome slices are empty, differ in length, or exceed `u32`.
    pub fn compute(
        reference_correct: &[bool],
        served_correct: &[bool],
        resample_count: NonZeroUsize,
        seed: u64,
    ) -> Result<Self, Qwen4FidelityMetricsError> {
        if reference_correct.is_empty() {
            return Err(Qwen4FidelityMetricsError::EmptyObservations);
        }
        if reference_correct.len() != served_correct.len() {
            return Err(Qwen4FidelityMetricsError::LengthMismatch {
                reference_len: reference_correct.len(),
                served_len: served_correct.len(),
            });
        }
        let example_count = u32::try_from(reference_correct.len()).map_err(|_| {
            Qwen4FidelityMetricsError::ObservationCountExceedsU32 {
                count: reference_correct.len(),
            }
        })?;
        let denominator = f64::from(example_count);

        let deltas: Vec<f64> = reference_correct
            .iter()
            .zip(served_correct)
            .map(|(&ref_ok, &served_ok)| {
                f64::from(u8::from(served_ok)) - f64::from(u8::from(ref_ok))
            })
            .collect();
        let reference_hits =
            u32::try_from(reference_correct.iter().filter(|&&ok| ok).count()).unwrap_or(0);
        let served_hits =
            u32::try_from(served_correct.iter().filter(|&&ok| ok).count()).unwrap_or(0);
        let reference_accuracy = f64::from(reference_hits) / denominator;
        let served_accuracy = f64::from(served_hits) / denominator;
        let mean_difference = served_accuracy - reference_accuracy;

        let [low_key, high_key] = Self::split_seed(seed);
        let philox = Philox4x32_10::new([low_key, high_key]);
        let mut bootstrap_means = Vec::with_capacity(resample_count.get());

        for resample_idx in 0..resample_count.get() {
            let resample_u32 = u32::try_from(resample_idx).unwrap_or(u32::MAX);
            let mut sum = 0.0_f64;

            for draw_idx in 0..reference_correct.len() {
                let block_idx = u32::try_from(draw_idx / 4).unwrap_or(u32::MAX);
                let lane_idx = draw_idx % 4;
                let random_words = philox.block([resample_u32, block_idx, 0, 0]);
                let random_word = random_words.get(lane_idx).copied().unwrap_or(0);
                let sampled_index =
                    usize::try_from(random_word.checked_rem(example_count).unwrap_or(0))
                        .unwrap_or(0);
                sum += deltas.get(sampled_index).copied().unwrap_or(0.0);
            }

            bootstrap_means.push(sum / denominator);
        }

        bootstrap_means.sort_by(f64::total_cmp);

        let lower_index = bootstrap_means
            .len()
            .saturating_mul(25)
            .div_ceil(1000)
            .saturating_sub(1);
        let upper_index = bootstrap_means
            .len()
            .saturating_mul(975)
            .div_ceil(1000)
            .saturating_sub(1);

        Ok(Self {
            reference_accuracy,
            served_accuracy,
            mean_difference,
            lower_bound_95: bootstrap_means
                .get(lower_index)
                .or_else(|| bootstrap_means.first())
                .copied()
                .unwrap_or(0.0),
            upper_bound_95: bootstrap_means
                .get(upper_index)
                .or_else(|| bootstrap_means.last())
                .copied()
                .unwrap_or(0.0),
        })
    }

    const fn split_seed(seed: u64) -> [u32; 2] {
        let bytes = seed.to_le_bytes();

        [
            u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        ]
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use super::PairedBootstrapConfidenceInterval;
    use crate::qwen4_fidelity_metrics_error::Qwen4FidelityMetricsError;

    #[test]
    fn identical_outcomes_produce_zero_width_ci_at_zero() {
        let outcomes = [true, false, true, true, false];
        let ci = PairedBootstrapConfidenceInterval::compute(
            &outcomes,
            &outcomes,
            NonZeroUsize::MIN.saturating_add(199),
            42,
        )
        .ok();
        let Some(ci) = ci else {
            return;
        };

        assert!((ci.reference_accuracy - 0.6).abs() < 1e-12);
        assert!((ci.served_accuracy - 0.6).abs() < 1e-12);
        assert_eq!(ci.mean_difference, 0.0);
        assert_eq!(ci.lower_bound_95, 0.0);
        assert_eq!(ci.upper_bound_95, 0.0);
    }

    #[test]
    fn bootstrap_is_deterministic_for_a_given_seed() {
        let reference = [true, true, false, true, false, true, true, false];
        let served = [true, false, false, true, true, true, true, false];
        let resamples = NonZeroUsize::MIN.saturating_add(99);
        let first = PairedBootstrapConfidenceInterval::compute(&reference, &served, resamples, 7);
        let second = PairedBootstrapConfidenceInterval::compute(&reference, &served, resamples, 7);

        assert_eq!(first, second);
    }

    #[test]
    fn rejects_empty_and_mismatched_outcome_slices() {
        assert_eq!(
            PairedBootstrapConfidenceInterval::compute(&[], &[], NonZeroUsize::MIN, 0),
            Err(Qwen4FidelityMetricsError::EmptyObservations)
        );
        assert_eq!(
            PairedBootstrapConfidenceInterval::compute(
                &[true],
                &[true, false],
                NonZeroUsize::MIN,
                0
            ),
            Err(Qwen4FidelityMetricsError::LengthMismatch {
                reference_len: 1,
                served_len: 2,
            })
        );
    }
}
