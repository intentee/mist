use std::cmp::Ordering;
use std::collections::BTreeMap;

use mist_token_sampler::token_logit::TokenLogit;

use crate::decision_branch_logits::DecisionBranchLogits;
use crate::decision_codec_error::DecisionCodecError;
use crate::decision_question_result::DecisionQuestionResult;
use crate::option_label_entry::OptionLabelEntry;

/// Aggregates centered option logits across permutation branches into calibrated probabilities.
#[derive(Clone, Copy, Debug)]
pub struct DecisionProbabilityAggregator;

impl DecisionProbabilityAggregator {
    /// Aggregates per-branch selected token logits into calibrated option probabilities.
    ///
    /// # Errors
    ///
    /// Returns a [`DecisionCodecError`] when temperature, permutations, or returned logits are invalid.
    pub fn aggregate(
        options: &[String],
        label_entries: &[OptionLabelEntry],
        branch_logits: &[DecisionBranchLogits<'_>],
        temperature: f64,
        option_scores: Option<&[f64]>,
    ) -> Result<DecisionQuestionResult, DecisionCodecError> {
        let option_count = options.len();
        if option_count < 2 {
            return Err(DecisionCodecError::InsufficientOptions {
                question_index: 0,
                option_count,
            });
        }
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(DecisionCodecError::InvalidTemperature);
        }
        if branch_logits.is_empty() {
            return Err(DecisionCodecError::NoBranches);
        }
        if label_entries.len() < option_count {
            return Err(DecisionCodecError::InsufficientLabelEntries {
                provided: label_entries.len(),
                required: option_count,
            });
        }

        let mut summed_centered_logits = vec![0.0_f64; option_count];
        for &branch in branch_logits {
            Self::accumulate_branch_logits(
                branch,
                label_entries,
                option_count,
                &mut summed_centered_logits,
            )?;
        }

        let branch_count_f64 = f64::from(u32::try_from(branch_logits.len()).unwrap_or(u32::MAX));
        let scaled_logits: Vec<f64> = summed_centered_logits
            .into_iter()
            .map(|summed| {
                let scaled = (summed / branch_count_f64) / temperature;
                if scaled.is_finite() {
                    Ok(scaled)
                } else {
                    Err(DecisionCodecError::InvalidTemperature)
                }
            })
            .collect::<Result<Vec<f64>, DecisionCodecError>>()?;
        let probabilities = Self::softmax(&scaled_logits);

        let (selected_option_index, confidence) = probabilities.iter().copied().enumerate().fold(
            (0_usize, f64::NEG_INFINITY),
            |(best_index, best_prob), (index, prob)| match prob.total_cmp(&best_prob) {
                Ordering::Greater => (index, prob),
                Ordering::Less | Ordering::Equal => (best_index, best_prob),
            },
        );
        let entropy_nats = -probabilities
            .iter()
            .copied()
            .filter(|&prob| prob > 0.0)
            .map(|prob| prob * prob.ln())
            .sum::<f64>();
        let expected_option_score = option_scores.map(|scores| {
            probabilities
                .iter()
                .zip(scores)
                .map(|(&prob, &score)| prob * score)
                .sum()
        });
        let selected_option = options
            .get(selected_option_index)
            .cloned()
            .unwrap_or_default();

        Ok(DecisionQuestionResult {
            selected_option_index,
            selected_option,
            probabilities,
            confidence,
            entropy_nats,
            expected_option_score,
        })
    }

    fn accumulate_branch_logits(
        DecisionBranchLogits {
            displayed_option_indices,
            token_logits,
        }: DecisionBranchLogits<'_>,
        label_entries: &[OptionLabelEntry],
        option_count: usize,
        summed_centered_logits: &mut [f64],
    ) -> Result<(), DecisionCodecError> {
        if displayed_option_indices.len() != option_count {
            return Err(DecisionCodecError::PermutationLengthMismatch {
                order_length: displayed_option_indices.len(),
                option_count,
            });
        }
        let lookup = Self::finite_logit_lookup(token_logits)?;
        let mut display_logits = Vec::with_capacity(option_count);
        for OptionLabelEntry {
            primary_token_id,
            leading_space_token_id,
            ..
        } in label_entries.iter().take(option_count)
        {
            let primary =
                *lookup
                    .get(primary_token_id)
                    .ok_or(DecisionCodecError::MissingSelectedLogit {
                        token_id: *primary_token_id,
                    })?;
            let combined = match leading_space_token_id {
                Some(spaced_id) => {
                    let spaced =
                        *lookup
                            .get(spaced_id)
                            .ok_or(DecisionCodecError::MissingSelectedLogit {
                                token_id: *spaced_id,
                            })?;
                    Self::log_sum_exp(primary, spaced)
                }
                None => primary,
            };
            display_logits.push(combined);
        }

        let count_f64 = f64::from(u32::try_from(option_count).unwrap_or(u32::MAX));
        let mean = display_logits.iter().sum::<f64>() / count_f64;
        let mut branch_deltas: Vec<Option<f64>> = vec![None; option_count];
        for (&original_index, display_logit) in displayed_option_indices.iter().zip(display_logits)
        {
            let Some(delta_slot) = branch_deltas.get_mut(original_index) else {
                return Err(DecisionCodecError::PermutationIndexOutOfRange {
                    index: original_index,
                    option_count,
                });
            };
            if delta_slot.is_some() {
                return Err(DecisionCodecError::DuplicatePermutationIndex {
                    index: original_index,
                });
            }
            *delta_slot = Some(display_logit - mean);
        }
        for (sum_slot, delta) in summed_centered_logits.iter_mut().zip(branch_deltas) {
            *sum_slot += delta.unwrap_or(0.0);
        }
        Ok(())
    }

    fn finite_logit_lookup(
        token_logits: &[TokenLogit],
    ) -> Result<BTreeMap<u32, f64>, DecisionCodecError> {
        let mut lookup = BTreeMap::new();
        for &TokenLogit { token_id, logit } in token_logits {
            if !logit.is_finite() {
                return Err(DecisionCodecError::NonFiniteLogit { token_id });
            }
            lookup.insert(token_id, logit);
        }
        Ok(lookup)
    }

    fn log_sum_exp(first: f64, second: f64) -> f64 {
        let maximum = first.max(second);
        maximum
            + (first - maximum)
                .exp()
                .mul_add(1.0, (second - maximum).exp())
                .ln()
    }

    fn softmax(logits: &[f64]) -> Vec<f64> {
        let max_logit = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = logits
            .iter()
            .map(|&logit| (logit - max_logit).exp())
            .collect();
        let total: f64 = weights.iter().sum();
        weights.into_iter().map(|weight| weight / total).collect()
    }
}

#[cfg(test)]
mod tests {
    use mist_token_sampler::token_logit::TokenLogit;

    use super::DecisionProbabilityAggregator;
    use crate::decision_branch_logits::DecisionBranchLogits;
    use crate::decision_codec_error::DecisionCodecError;
    use crate::option_label_entry::OptionLabelEntry;

    fn sample_entries() -> Vec<OptionLabelEntry> {
        vec![
            OptionLabelEntry {
                label: "A".to_owned(),
                primary_token_id: 10,
                leading_space_token_id: Some(110),
            },
            OptionLabelEntry {
                label: "B".to_owned(),
                primary_token_id: 11,
                leading_space_token_id: None,
            },
        ]
    }

    #[test]
    fn averages_centered_permuted_logits_and_computes_ordinal_ev() {
        let options = vec!["low".to_owned(), "high".to_owned()];
        let entries = sample_entries();
        let order_fwd = [0_usize, 1];
        let order_rev = [1_usize, 0];
        let logits_fwd = [
            TokenLogit {
                token_id: 10,
                logit: 1.0,
            },
            TokenLogit {
                token_id: 110,
                logit: 1.0,
            },
            TokenLogit {
                token_id: 11,
                logit: 4.0,
            },
        ];
        let logits_rev = [
            TokenLogit {
                token_id: 10,
                logit: 4.0,
            },
            TokenLogit {
                token_id: 110,
                logit: 3.0,
            },
            TokenLogit {
                token_id: 11,
                logit: 1.0,
            },
        ];
        let result = DecisionProbabilityAggregator::aggregate(
            &options,
            &entries,
            &[
                DecisionBranchLogits {
                    displayed_option_indices: &order_fwd,
                    token_logits: &logits_fwd,
                },
                DecisionBranchLogits {
                    displayed_option_indices: &order_rev,
                    token_logits: &logits_rev,
                },
            ],
            2.0,
            Some(&[0.0, 1.0]),
        )
        .unwrap();
        assert_eq!(result.selected_option_index, 1);
        assert_eq!(result.selected_option, "high");
        assert!((result.probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(result.entropy_nats > 0.0);
        assert!((result.expected_option_score.unwrap() - result.confidence).abs() < 1e-12);
    }

    #[test]
    fn rejects_invalid_inputs_and_missing_or_non_finite_logits() {
        let options = vec!["a".to_owned(), "b".to_owned()];
        let entries = sample_entries();
        let order = [0_usize, 1];
        let valid_logits = [
            TokenLogit {
                token_id: 10,
                logit: 1.0,
            },
            TokenLogit {
                token_id: 110,
                logit: 0.5,
            },
            TokenLogit {
                token_id: 11,
                logit: 2.0,
            },
        ];
        assert!(matches!(
            DecisionProbabilityAggregator::aggregate(
                &["only".to_owned()],
                &entries,
                &[],
                1.0,
                None
            ),
            Err(DecisionCodecError::InsufficientOptions { .. })
        ));
        assert!(matches!(
            DecisionProbabilityAggregator::aggregate(
                &options,
                &entries,
                &[DecisionBranchLogits {
                    displayed_option_indices: &order,
                    token_logits: &valid_logits,
                }],
                0.0,
                None
            ),
            Err(DecisionCodecError::InvalidTemperature)
        ));
        assert!(matches!(
            DecisionProbabilityAggregator::aggregate(
                &options,
                &entries,
                &[DecisionBranchLogits {
                    displayed_option_indices: &order,
                    token_logits: &valid_logits,
                }],
                1e-310,
                None
            ),
            Err(DecisionCodecError::InvalidTemperature)
        ));
        assert!(matches!(
            DecisionProbabilityAggregator::aggregate(&options, &entries, &[], 1.0, None),
            Err(DecisionCodecError::NoBranches)
        ));
        assert!(matches!(
            DecisionProbabilityAggregator::aggregate(
                &options,
                entries.get(..1).unwrap(),
                &[DecisionBranchLogits {
                    displayed_option_indices: &order,
                    token_logits: &valid_logits,
                }],
                1.0,
                None
            ),
            Err(DecisionCodecError::InsufficientLabelEntries {
                provided: 1,
                required: 2,
            })
        ));
    }

    #[test]
    fn rejects_invalid_branch_permutations() {
        let options = vec!["a".to_owned(), "b".to_owned()];
        let entries = sample_entries();
        let valid_logits = [
            TokenLogit {
                token_id: 10,
                logit: 1.0,
            },
            TokenLogit {
                token_id: 110,
                logit: 0.5,
            },
            TokenLogit {
                token_id: 11,
                logit: 2.0,
            },
        ];
        assert!(matches!(
            DecisionProbabilityAggregator::aggregate(
                &options,
                &entries,
                &[DecisionBranchLogits {
                    displayed_option_indices: &[0],
                    token_logits: &valid_logits,
                }],
                1.0,
                None
            ),
            Err(DecisionCodecError::PermutationLengthMismatch { .. })
        ));
        assert!(matches!(
            DecisionProbabilityAggregator::aggregate(
                &options,
                &entries,
                &[DecisionBranchLogits {
                    displayed_option_indices: &[0, 0],
                    token_logits: &valid_logits,
                }],
                1.0,
                None
            ),
            Err(DecisionCodecError::DuplicatePermutationIndex { index: 0 })
        ));
        assert!(matches!(
            DecisionProbabilityAggregator::aggregate(
                &options,
                &entries,
                &[DecisionBranchLogits {
                    displayed_option_indices: &[0, 9],
                    token_logits: &valid_logits,
                }],
                1.0,
                None
            ),
            Err(DecisionCodecError::PermutationIndexOutOfRange {
                index: 9,
                option_count: 2
            })
        ));
    }

    #[test]
    fn rejects_missing_or_non_finite_selected_logits() {
        let options = vec!["a".to_owned(), "b".to_owned()];
        let entries = sample_entries();
        let order = [0_usize, 1];
        assert!(matches!(
            DecisionProbabilityAggregator::aggregate(
                &options,
                &entries,
                &[DecisionBranchLogits {
                    displayed_option_indices: &order,
                    token_logits: &[TokenLogit {
                        token_id: 10,
                        logit: f64::NAN
                    }],
                }],
                1.0,
                None
            ),
            Err(DecisionCodecError::NonFiniteLogit { token_id: 10 })
        ));
        assert!(matches!(
            DecisionProbabilityAggregator::aggregate(
                &options,
                &entries,
                &[DecisionBranchLogits {
                    displayed_option_indices: &order,
                    token_logits: &[TokenLogit {
                        token_id: 10,
                        logit: 1.0
                    }],
                }],
                1.0,
                None
            ),
            Err(DecisionCodecError::MissingSelectedLogit { token_id: 110 })
        ));
        assert!(matches!(
            DecisionProbabilityAggregator::aggregate(
                &options,
                &entries,
                &[DecisionBranchLogits {
                    displayed_option_indices: &order,
                    token_logits: &[TokenLogit {
                        token_id: 11,
                        logit: 1.0
                    }],
                }],
                1.0,
                None
            ),
            Err(DecisionCodecError::MissingSelectedLogit { token_id: 10 })
        ));
    }
}
