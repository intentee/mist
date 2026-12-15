use std::collections::HashSet;

use serde::Deserialize;
use serde::Serialize;

use crate::constants::DEFAULT_MAX_LOOP_PERIOD;
use crate::constants::DEFAULT_MIN_LOOP_PERIOD;
use crate::generation_stability_error::GenerationStabilityError;
use crate::periodic_token_cycle::PeriodicTokenCycle;

const NGRAM_4_ORDER: usize = 4;
const NGRAM_16_ORDER: usize = 16;
const NGRAM_32_ORDER: usize = 32;

/// Deterministic token-ID repetition metrics for one generated response.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
pub struct SequenceRepetitionMetrics {
    /// Total generated token count evaluated.
    pub token_count: usize,
    /// `1 - unique_4grams / total_4grams` in `[0.0, 1.0]`.
    pub ngram_4_repetition_rate: f64,
    /// `1 - unique_16grams / total_16grams` in `[0.0, 1.0]`.
    pub ngram_16_repetition_rate: f64,
    /// `1 - unique_32grams / total_32grams` in `[0.0, 1.0]`.
    pub ngram_32_repetition_rate: f64,
    /// Most-repeated contiguous periodic token cycle ranked by `(full_cycles, span_tokens)`.
    pub most_repeated_periodic_cycle: Option<PeriodicTokenCycle>,
}

impl SequenceRepetitionMetrics {
    /// Combines separately measured response sections by summing token counts and taking per-metric maxima.
    ///
    /// # Errors
    ///
    /// Returns [`GenerationStabilityError::EmptyTokenSequence`] if `sections` is empty.
    pub fn combine_sections(sections: &[Self]) -> Result<Self, GenerationStabilityError> {
        if sections.is_empty() {
            return Err(GenerationStabilityError::EmptyTokenSequence);
        }

        let mut token_count: usize = 0;
        let mut max_ngram_4 = 0.0_f64;
        let mut max_ngram_16 = 0.0_f64;
        let mut max_ngram_32 = 0.0_f64;
        let mut worst_cycle: Option<PeriodicTokenCycle> = None;

        for &Self {
            token_count: section_tokens,
            ngram_4_repetition_rate,
            ngram_16_repetition_rate,
            ngram_32_repetition_rate,
            most_repeated_periodic_cycle,
        } in sections
        {
            token_count = token_count.saturating_add(section_tokens);
            max_ngram_4 = max_ngram_4.max(ngram_4_repetition_rate);
            max_ngram_16 = max_ngram_16.max(ngram_16_repetition_rate);
            max_ngram_32 = max_ngram_32.max(ngram_32_repetition_rate);
            if let Some(candidate) = most_repeated_periodic_cycle
                && worst_cycle.is_none_or(|current| candidate.is_more_repeated_than(current))
            {
                worst_cycle = Some(candidate);
            }
        }

        Ok(Self {
            token_count,
            ngram_4_repetition_rate: max_ngram_4,
            ngram_16_repetition_rate: max_ngram_16,
            ngram_32_repetition_rate: max_ngram_32,
            most_repeated_periodic_cycle: worst_cycle,
        })
    }

    /// Computes deterministic n-gram and periodic cycle metrics over generated token IDs.
    ///
    /// # Errors
    ///
    /// Returns [`GenerationStabilityError::EmptyTokenSequence`] if `tokens` is empty.
    pub fn from_tokens(tokens: &[u32]) -> Result<Self, GenerationStabilityError> {
        let ngram_4_repetition_rate = Self::ngram_repetition_rate(tokens, NGRAM_4_ORDER)?;
        let ngram_16_repetition_rate = Self::ngram_repetition_rate(tokens, NGRAM_16_ORDER)?;
        let ngram_32_repetition_rate = Self::ngram_repetition_rate(tokens, NGRAM_32_ORDER)?;
        let most_repeated_periodic_cycle = Self::most_repeated_periodic_cycle(
            tokens,
            DEFAULT_MIN_LOOP_PERIOD,
            DEFAULT_MAX_LOOP_PERIOD,
        )?;
        Ok(Self {
            token_count: tokens.len(),
            ngram_4_repetition_rate,
            ngram_16_repetition_rate,
            ngram_32_repetition_rate,
            most_repeated_periodic_cycle,
        })
    }

    /// Returns whether a periodic cycle reaches at least `min_full_cycles` repetitions.
    #[must_use]
    pub const fn has_periodic_loop(&self, min_full_cycles: usize) -> bool {
        match self.most_repeated_periodic_cycle {
            Some(PeriodicTokenCycle { full_cycles, .. }) => full_cycles >= min_full_cycles,
            None => false,
        }
    }

    /// Finds the periodic cycle maximizing `(full_cycles, span_tokens)` across `[min_period..=max_period]`.
    ///
    /// # Errors
    ///
    /// Returns [`GenerationStabilityError::EmptyTokenSequence`] if `tokens` is empty, or
    /// [`GenerationStabilityError::InvalidPeriodRange`] if `min_period == 0` or `min_period > max_period`.
    pub fn most_repeated_periodic_cycle(
        tokens: &[u32],
        min_period: usize,
        max_period: usize,
    ) -> Result<Option<PeriodicTokenCycle>, GenerationStabilityError> {
        if tokens.is_empty() {
            return Err(GenerationStabilityError::EmptyTokenSequence);
        }
        if min_period == 0 || min_period > max_period {
            return Err(GenerationStabilityError::InvalidPeriodRange {
                min_period,
                max_period,
            });
        }

        let upper_period = max_period.min(tokens.len() / 2);
        let mut best: Option<PeriodicTokenCycle> = None;

        for period_tokens in min_period..=upper_period {
            let mut match_len: usize = 0;
            let limit = tokens.len().saturating_sub(period_tokens);
            for offset in 0..limit {
                let left = tokens.get(offset);
                let right = tokens.get(offset.saturating_add(period_tokens));
                if left == right {
                    match_len = match_len.saturating_add(1);
                } else {
                    Self::record_cycle_run(&mut best, period_tokens, match_len);
                    match_len = 0;
                }
            }
            Self::record_cycle_run(&mut best, period_tokens, match_len);
        }

        Ok(best)
    }

    /// Computes exact token-ID n-gram repetition rate `1.0 - unique_ngrams / total_ngrams`.
    ///
    /// # Errors
    ///
    /// Returns [`GenerationStabilityError::EmptyTokenSequence`] if `tokens` is empty, or
    /// [`GenerationStabilityError::ZeroNgramOrder`] if `ngram_order == 0`.
    pub fn ngram_repetition_rate(
        tokens: &[u32],
        ngram_order: usize,
    ) -> Result<f64, GenerationStabilityError> {
        if tokens.is_empty() {
            return Err(GenerationStabilityError::EmptyTokenSequence);
        }
        if ngram_order == 0 {
            return Err(GenerationStabilityError::ZeroNgramOrder);
        }
        if tokens.len() < ngram_order {
            return Ok(0.0);
        }

        let total_windows = tokens.len().saturating_sub(ngram_order).saturating_add(1);
        let mut unique_windows: HashSet<&[u32]> = HashSet::with_capacity(total_windows);
        for window in tokens.windows(ngram_order) {
            unique_windows.insert(window);
        }
        let unique_count = f64::from(u32::try_from(unique_windows.len()).unwrap_or(u32::MAX));
        let total_count = f64::from(u32::try_from(total_windows).unwrap_or(u32::MAX));
        Ok(1.0 - (unique_count / total_count))
    }

    const fn record_cycle_run(
        best: &mut Option<PeriodicTokenCycle>,
        period_tokens: usize,
        match_len: usize,
    ) {
        if match_len < period_tokens {
            return;
        }
        let span_tokens = match_len.saturating_add(period_tokens);
        if let Some(full_cycles) = span_tokens.checked_div(period_tokens) {
            let candidate = PeriodicTokenCycle {
                period_tokens,
                full_cycles,
                span_tokens,
            };
            let replaces = match *best {
                None => true,
                Some(current) => candidate.is_more_repeated_than(current),
            };
            if replaces {
                *best = Some(candidate);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::constants::DEFAULT_MIN_LOOP_FULL_CYCLES;
    use crate::generation_stability_error::GenerationStabilityError;
    use crate::periodic_token_cycle::PeriodicTokenCycle;
    use crate::sequence_repetition_metrics::SequenceRepetitionMetrics;

    #[test]
    fn unique_sequence_has_zero_repetition_and_no_cycle() {
        let tokens: Vec<u32> = (1..=64).collect();
        let metrics = SequenceRepetitionMetrics::from_tokens(&tokens);
        assert!(matches!(
            metrics,
            Ok(SequenceRepetitionMetrics {
                token_count: 64,
                ngram_4_repetition_rate,
                ngram_16_repetition_rate,
                ngram_32_repetition_rate,
                most_repeated_periodic_cycle: None,
            }) if ngram_4_repetition_rate.abs() < 1e-12
                && ngram_16_repetition_rate.abs() < 1e-12
                && ngram_32_repetition_rate.abs() < 1e-12
        ));
        if let Ok(value) = metrics {
            assert!(!value.has_periodic_loop(DEFAULT_MIN_LOOP_FULL_CYCLES));
        }
    }

    #[test]
    fn periodic_loop_is_detected_with_exact_period_and_cycles() {
        let pattern = [10_u32, 20, 30, 40, 50];
        let mut tokens = vec![1_u32, 2, 3];
        for _ in 0..5 {
            tokens.extend_from_slice(&pattern);
        }
        tokens.extend_from_slice(&[99, 100]);

        let metrics = SequenceRepetitionMetrics::from_tokens(&tokens);
        assert!(matches!(
            metrics,
            Ok(SequenceRepetitionMetrics {
                most_repeated_periodic_cycle: Some(PeriodicTokenCycle {
                    period_tokens: 5,
                    full_cycles: 5,
                    span_tokens: 25,
                }),
                ..
            })
        ));
        if let Ok(value) = metrics {
            assert!(value.has_periodic_loop(DEFAULT_MIN_LOOP_FULL_CYCLES));
            assert!(value.ngram_4_repetition_rate > 0.5);
        }
    }

    #[test]
    fn periodic_cycle_at_tail_of_sequence_is_recorded() {
        let tokens = [1_u32, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4];
        let cycle = SequenceRepetitionMetrics::most_repeated_periodic_cycle(&tokens, 4, 8);
        assert_eq!(
            cycle,
            Ok(Some(PeriodicTokenCycle {
                period_tokens: 4,
                full_cycles: 3,
                span_tokens: 12,
            }))
        );
    }

    #[test]
    fn combine_sections_sums_tokens_and_selects_most_repeated_cycle() {
        let low = SequenceRepetitionMetrics {
            token_count: 10,
            ngram_4_repetition_rate: 0.1,
            ngram_16_repetition_rate: 0.02,
            ngram_32_repetition_rate: 0.0,
            most_repeated_periodic_cycle: Some(PeriodicTokenCycle {
                period_tokens: 4,
                full_cycles: 2,
                span_tokens: 8,
            }),
        };
        let high = SequenceRepetitionMetrics {
            token_count: 20,
            ngram_4_repetition_rate: 0.05,
            ngram_16_repetition_rate: 0.04,
            ngram_32_repetition_rate: 0.01,
            most_repeated_periodic_cycle: Some(PeriodicTokenCycle {
                period_tokens: 5,
                full_cycles: 3,
                span_tokens: 15,
            }),
        };
        let combined = SequenceRepetitionMetrics::combine_sections(&[low, high]);
        assert_eq!(
            combined,
            Ok(SequenceRepetitionMetrics {
                token_count: 30,
                ngram_4_repetition_rate: 0.1,
                ngram_16_repetition_rate: 0.04,
                ngram_32_repetition_rate: 0.01,
                most_repeated_periodic_cycle: Some(PeriodicTokenCycle {
                    period_tokens: 5,
                    full_cycles: 3,
                    span_tokens: 15,
                }),
            })
        );
        assert_eq!(
            SequenceRepetitionMetrics::combine_sections(&[]),
            Err(GenerationStabilityError::EmptyTokenSequence)
        );
    }

    #[test]
    fn short_sequence_returns_zero_for_larger_ngram_order() {
        assert_eq!(
            SequenceRepetitionMetrics::ngram_repetition_rate(&[1, 2, 3], 4),
            Ok(0.0)
        );
    }

    #[test]
    fn invalid_inputs_return_typed_errors() {
        assert_eq!(
            SequenceRepetitionMetrics::from_tokens(&[]),
            Err(GenerationStabilityError::EmptyTokenSequence)
        );
        assert_eq!(
            SequenceRepetitionMetrics::ngram_repetition_rate(&[], 4),
            Err(GenerationStabilityError::EmptyTokenSequence)
        );
        assert_eq!(
            SequenceRepetitionMetrics::ngram_repetition_rate(&[1, 2], 0),
            Err(GenerationStabilityError::ZeroNgramOrder)
        );
        assert_eq!(
            SequenceRepetitionMetrics::most_repeated_periodic_cycle(&[], 4, 8),
            Err(GenerationStabilityError::EmptyTokenSequence)
        );
        assert_eq!(
            SequenceRepetitionMetrics::most_repeated_periodic_cycle(&[1, 2, 3, 4], 0, 4),
            Err(GenerationStabilityError::InvalidPeriodRange {
                min_period: 0,
                max_period: 4,
            })
        );
        assert_eq!(
            SequenceRepetitionMetrics::most_repeated_periodic_cycle(&[1, 2, 3, 4], 8, 4),
            Err(GenerationStabilityError::InvalidPeriodRange {
                min_period: 8,
                max_period: 4,
            })
        );
    }
}
