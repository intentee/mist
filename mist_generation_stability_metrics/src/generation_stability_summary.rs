use serde::Deserialize;
use serde::Serialize;

use crate::generation_stability_error::GenerationStabilityError;
use crate::generation_stability_observation::GenerationStabilityObservation;
use crate::periodic_token_cycle::PeriodicTokenCycle;

/// Aggregate stability metrics across a prompt suite.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
pub struct GenerationStabilitySummary {
    /// Number of prompt observations aggregated.
    pub observation_count: usize,
    /// Fraction of observations with no periodic loop reaching the cycle threshold.
    pub loop_free_rate: f64,
    /// Fraction of observations that terminated naturally (`stop` or `tool_calls`).
    pub natural_completion_rate: f64,
    /// Fraction of observations that closed thinking mode and emitted content or tool calls.
    pub closed_thinking_rate: f64,
    /// 95th percentile of 16-gram repetition rate across observations.
    pub p95_ngram_16_repetition_rate: f64,
    /// Maximum `full_cycles` observed across all responses (`0` if none).
    pub max_periodic_full_cycles: usize,
    /// Median thinking token count across observations.
    pub median_thinking_tokens: usize,
    /// Maximum thinking token count across observations.
    pub max_thinking_tokens: usize,
}

impl GenerationStabilitySummary {
    /// Summarizes stability observations using `min_loop_full_cycles` (`>= 2`) as the loop threshold.
    ///
    /// # Errors
    ///
    /// Returns [`GenerationStabilityError::InvalidMinLoopFullCycles`] if `min_loop_full_cycles < 2`,
    /// or [`GenerationStabilityError::EmptyObservations`] if `observations` is empty.
    pub fn from_observations(
        observations: &[GenerationStabilityObservation],
        min_loop_full_cycles: usize,
    ) -> Result<Self, GenerationStabilityError> {
        if min_loop_full_cycles < 2 {
            return Err(GenerationStabilityError::InvalidMinLoopFullCycles {
                min_full_cycles: min_loop_full_cycles,
            });
        }
        if observations.is_empty() {
            return Err(GenerationStabilityError::EmptyObservations);
        }

        let observation_count = observations.len();
        let mut loop_free_count: usize = 0;
        let mut natural_completion_count: usize = 0;
        let mut closed_thinking_count: usize = 0;
        let mut max_periodic_full_cycles: usize = 0;
        let mut ngram_16_rates = Vec::with_capacity(observation_count);
        let mut thinking_counts = Vec::with_capacity(observation_count);

        for GenerationStabilityObservation {
            repetition,
            completed_naturally,
            closed_thinking,
            thinking_token_count,
            ..
        } in observations
        {
            if !repetition.has_periodic_loop(min_loop_full_cycles) {
                loop_free_count = loop_free_count.saturating_add(1);
            }
            if *completed_naturally {
                natural_completion_count = natural_completion_count.saturating_add(1);
            }
            if *closed_thinking {
                closed_thinking_count = closed_thinking_count.saturating_add(1);
            }
            if let Some(PeriodicTokenCycle { full_cycles, .. }) =
                repetition.most_repeated_periodic_cycle
            {
                max_periodic_full_cycles = max_periodic_full_cycles.max(full_cycles);
            }
            ngram_16_rates.push(repetition.ngram_16_repetition_rate);
            thinking_counts.push(*thinking_token_count);
        }

        ngram_16_rates.sort_by(f64::total_cmp);
        thinking_counts.sort_unstable();

        let p95_index = observation_count
            .saturating_mul(95)
            .saturating_add(99)
            .saturating_div(100)
            .saturating_sub(1)
            .min(observation_count.saturating_sub(1));
        let p95_ngram_16_repetition_rate = ngram_16_rates.get(p95_index).copied().unwrap_or(0.0);
        let median_thinking_tokens = thinking_counts
            .get(observation_count / 2)
            .copied()
            .unwrap_or(0);
        let max_thinking_tokens = thinking_counts.last().copied().unwrap_or(0);

        let denom = f64::from(u32::try_from(observation_count).unwrap_or(u32::MAX));
        let loop_free_rate = f64::from(u32::try_from(loop_free_count).unwrap_or(u32::MAX)) / denom;
        let natural_completion_rate =
            f64::from(u32::try_from(natural_completion_count).unwrap_or(u32::MAX)) / denom;
        let closed_thinking_rate =
            f64::from(u32::try_from(closed_thinking_count).unwrap_or(u32::MAX)) / denom;

        Ok(Self {
            observation_count,
            loop_free_rate,
            natural_completion_rate,
            closed_thinking_rate,
            p95_ngram_16_repetition_rate,
            max_periodic_full_cycles,
            median_thinking_tokens,
            max_thinking_tokens,
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::constants::DEFAULT_MIN_LOOP_FULL_CYCLES;
    use crate::generation_stability_error::GenerationStabilityError;
    use crate::generation_stability_observation::GenerationStabilityObservation;
    use crate::generation_stability_summary::GenerationStabilitySummary;
    use crate::periodic_token_cycle::PeriodicTokenCycle;
    use crate::sequence_repetition_metrics::SequenceRepetitionMetrics;

    #[test]
    fn summary_aggregates_rates_percentiles_and_thinking_budget() {
        let observations = vec![
            GenerationStabilityObservation {
                prompt_name: "clean".to_owned(),
                repetition: SequenceRepetitionMetrics {
                    token_count: 100,
                    ngram_4_repetition_rate: 0.05,
                    ngram_16_repetition_rate: 0.01,
                    ngram_32_repetition_rate: 0.0,
                    most_repeated_periodic_cycle: None,
                },
                completed_naturally: true,
                closed_thinking: true,
                thinking_token_count: 120,
            },
            GenerationStabilityObservation {
                prompt_name: "looped".to_owned(),
                repetition: SequenceRepetitionMetrics {
                    token_count: 500,
                    ngram_4_repetition_rate: 0.80,
                    ngram_16_repetition_rate: 0.70,
                    ngram_32_repetition_rate: 0.65,
                    most_repeated_periodic_cycle: Some(PeriodicTokenCycle {
                        period_tokens: 12,
                        full_cycles: 8,
                        span_tokens: 96,
                    }),
                },
                completed_naturally: false,
                closed_thinking: false,
                thinking_token_count: 480,
            },
        ];

        let summary = GenerationStabilitySummary::from_observations(
            &observations,
            DEFAULT_MIN_LOOP_FULL_CYCLES,
        );
        assert!(matches!(
            summary,
            Ok(GenerationStabilitySummary {
                observation_count: 2,
                loop_free_rate,
                natural_completion_rate,
                closed_thinking_rate,
                p95_ngram_16_repetition_rate,
                max_periodic_full_cycles: 8,
                median_thinking_tokens: 480,
                max_thinking_tokens: 480,
            }) if (loop_free_rate - 0.5).abs() < 1e-12
                && (natural_completion_rate - 0.5).abs() < 1e-12
                && (closed_thinking_rate - 0.5).abs() < 1e-12
                && (p95_ngram_16_repetition_rate - 0.70).abs() < 1e-12
        ));
    }

    #[test]
    fn empty_observations_and_low_threshold_are_rejected() {
        assert_eq!(
            GenerationStabilitySummary::from_observations(&[], DEFAULT_MIN_LOOP_FULL_CYCLES),
            Err(GenerationStabilityError::EmptyObservations)
        );
        assert_eq!(
            GenerationStabilitySummary::from_observations(&[], 1),
            Err(GenerationStabilityError::InvalidMinLoopFullCycles { min_full_cycles: 1 })
        );
    }
}
