use std::collections::BTreeMap;

use mist_philox::philox4x32_10::Philox4x32_10;
use mist_token_sampler::finite_logits::FiniteLogits;
use mist_token_sampler::sampled_token_logit::SampledTokenLogit;
use mist_token_sampler::token_logit::TokenLogit;
use mist_token_sampler::top_k_top_p_spec::TopKTopPSpec;

use crate::draft_distribution_row::DraftDistributionRow;
use crate::speculative_verification_error::SpeculativeVerificationError;
use crate::speculative_verification_outcome::SpeculativeVerificationOutcome;
use crate::token_probability::TokenProbability;

/// Lossless speculative decoding verifier supporting exact greedy and Leviathan et al. stochastic verification.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpeculativeVerifier;

impl SpeculativeVerifier {
    /// Computes the normalized temperature/top-k/top-p probability distribution for `logits` under `spec`.
    #[must_use]
    pub fn filtered_distribution(
        logits: &FiniteLogits,
        spec: TopKTopPSpec,
    ) -> Vec<TokenProbability> {
        let temperature = spec.temperature();
        let top_p = spec.top_p();
        let kept_token_count = spec.top_k().get() as usize;
        let ranking = |TokenLogit {
                           token_id: left_token_id,
                           logit: left_logit,
                       }: &TokenLogit,
                       TokenLogit {
                           token_id: right_token_id,
                           logit: right_logit,
                       }: &TokenLogit| {
            right_logit
                .total_cmp(left_logit)
                .then(left_token_id.cmp(right_token_id))
        };
        let mut ranked: Vec<TokenLogit> = logits.token_logits().collect();
        if kept_token_count < ranked.len() {
            ranked.select_nth_unstable_by(kept_token_count, ranking);
            ranked.truncate(kept_token_count);
        }
        ranked.sort_by(ranking);

        let highest_logit = ranked
            .iter()
            .fold(f64::NEG_INFINITY, |best, &TokenLogit { logit, .. }| {
                best.max(logit)
            });
        let weighted: Vec<(TokenLogit, f64)> = ranked
            .into_iter()
            .map(|token_logit| {
                (
                    token_logit,
                    ((token_logit.logit - highest_logit) / temperature).exp(),
                )
            })
            .collect();
        let total_weight: f64 = weighted.iter().map(|&(_, weight)| weight).sum();
        let nucleus_mass = top_p * total_weight;
        let mut preceding = 0.0;
        let nucleus: Vec<(TokenLogit, f64)> = weighted
            .into_iter()
            .take_while(|&(_, weight)| {
                let inside = preceding < nucleus_mass;
                preceding += weight;
                inside
            })
            .collect();
        let nucleus_total: f64 = nucleus.iter().map(|&(_, weight)| weight).sum();
        nucleus
            .into_iter()
            .map(|(token_logit, weight)| TokenProbability {
                token_logit,
                probability: weight / nucleus_total,
            })
            .collect()
    }

    /// Resolves `k + 1` GPU-verified [`SampledTokenLogit`] rows into confirmed tokens, stopping at
    /// the first rejected draft or returning all `k` drafts plus the final bonus token.
    ///
    /// # Errors
    ///
    /// Returns [`SpeculativeVerificationError::VerificationRowCountMismatch`] when
    /// `verified_rows.len() != draft_count + 1`, [`SpeculativeVerificationError::NonFiniteLogits`]
    /// when a verified row reports non-finite logits, or
    /// [`SpeculativeVerificationError::NoAllowedTokenId`] when a verified row has no allowed token.
    pub fn resolve_sampled_verification_rows(
        draft_count: usize,
        verified_rows: &[SampledTokenLogit],
    ) -> Result<SpeculativeVerificationOutcome, SpeculativeVerificationError> {
        let expected_verification_rows = draft_count.saturating_add(1);
        let Some((&bonus_row, draft_rows)) = verified_rows
            .split_last()
            .filter(|(_, rows)| rows.len() == draft_count)
        else {
            return Err(SpeculativeVerificationError::VerificationRowCountMismatch {
                draft_token_count: draft_count,
                expected_verification_rows,
                actual_verification_rows: verified_rows.len(),
            });
        };

        let mut emitted_tokens = Vec::with_capacity(expected_verification_rows);
        for (draft_index, &row) in draft_rows.iter().enumerate() {
            match row {
                SampledTokenLogit::AcceptedDraft(token_logit) => emitted_tokens.push(token_logit),
                SampledTokenLogit::Sampled(token_logit) => {
                    emitted_tokens.push(token_logit);
                    return Ok(SpeculativeVerificationOutcome {
                        accepted_draft_count: draft_index,
                        emitted_tokens,
                    });
                }
                SampledTokenLogit::NonFinite {
                    lowest_non_finite_token_id,
                } => {
                    return Err(SpeculativeVerificationError::NonFiniteLogit {
                        row_index: draft_index,
                        token_id: lowest_non_finite_token_id,
                    });
                }
                SampledTokenLogit::NoAllowedTokenId => {
                    return Err(SpeculativeVerificationError::NoAllowedTokenId {
                        row_index: draft_index,
                    });
                }
            }
        }

        match bonus_row {
            SampledTokenLogit::AcceptedDraft(token_logit)
            | SampledTokenLogit::Sampled(token_logit) => emitted_tokens.push(token_logit),
            SampledTokenLogit::NonFinite {
                lowest_non_finite_token_id,
            } => {
                return Err(SpeculativeVerificationError::NonFiniteLogit {
                    row_index: draft_count,
                    token_id: lowest_non_finite_token_id,
                });
            }
            SampledTokenLogit::NoAllowedTokenId => {
                return Err(SpeculativeVerificationError::NoAllowedTokenId {
                    row_index: draft_count,
                });
            }
        }

        Ok(SpeculativeVerificationOutcome {
            accepted_draft_count: draft_count,
            emitted_tokens,
        })
    }

    /// Samples one speculative draft token from `logits` using Philox word `w1` at `sequence_position`.
    #[must_use]
    pub fn sample_draft_row(
        logits: &FiniteLogits,
        spec: TopKTopPSpec,
        sequence_position: u32,
    ) -> DraftDistributionRow {
        let distribution = Self::filtered_distribution(logits, spec);
        let [_, draft_word, _, _] = Self::philox_block(spec.seed(), sequence_position);
        let draft_token = Self::sample_from_distribution(
            &distribution,
            Self::unit_uniform(draft_word),
            logits.first(),
        );

        DraftDistributionRow {
            draft_token,
            distribution,
        }
    }

    /// Verifies greedy draft tokens against target greedy tokens, emitting 1 to `k + 1` exact tokens.
    ///
    /// # Errors
    ///
    /// Returns [`SpeculativeVerificationError::VerificationRowCountMismatch`] when
    /// `target_tokens.len() != draft_token_ids.len() + 1`.
    pub fn verify_greedy(
        draft_token_ids: &[u32],
        target_tokens: &[TokenLogit],
    ) -> Result<SpeculativeVerificationOutcome, SpeculativeVerificationError> {
        let expected_verification_rows = draft_token_ids.len().saturating_add(1);
        let Some((&bonus_token, draft_targets)) = target_tokens
            .split_last()
            .filter(|(_, rows)| rows.len() == draft_token_ids.len())
        else {
            return Err(SpeculativeVerificationError::VerificationRowCountMismatch {
                draft_token_count: draft_token_ids.len(),
                expected_verification_rows,
                actual_verification_rows: target_tokens.len(),
            });
        };

        let mut emitted_tokens = Vec::with_capacity(expected_verification_rows);
        for (draft_index, (&draft_id, &target_token)) in
            draft_token_ids.iter().zip(draft_targets).enumerate()
        {
            emitted_tokens.push(target_token);
            if target_token.token_id != draft_id {
                return Ok(SpeculativeVerificationOutcome {
                    accepted_draft_count: draft_index,
                    emitted_tokens,
                });
            }
        }

        emitted_tokens.push(bonus_token);

        Ok(SpeculativeVerificationOutcome {
            accepted_draft_count: draft_token_ids.len(),
            emitted_tokens,
        })
    }

    /// Verifies a single point-mass draft token (`q = delta_{draft_token_id}`) against `target_logits`
    /// using Philox words `w2` (acceptance) and `w3` (residual), matching the GPU kernel bit-for-bit.
    #[must_use]
    pub fn verify_point_mass_stochastic_row(
        target_logits: &FiniteLogits,
        spec: TopKTopPSpec,
        sequence_position: u32,
        draft_token_id: u32,
    ) -> SampledTokenLogit {
        let [_, _, accept_word, residual_word] = Self::philox_block(spec.seed(), sequence_position);
        let target_distribution = Self::filtered_distribution(target_logits, spec);
        let draft_entry = target_distribution
            .iter()
            .find(
                |&&TokenProbability {
                     token_logit: TokenLogit { token_id, .. },
                     ..
                 }| token_id == draft_token_id,
            )
            .copied();

        if let Some(accepted) = draft_entry
            && accepted.probability > 0.0
            && Self::unit_uniform(accept_word) < accepted.probability
        {
            return SampledTokenLogit::AcceptedDraft(accepted.token_logit);
        }

        let point_draft = [TokenProbability {
            token_logit: TokenLogit {
                token_id: draft_token_id,
                logit: 0.0,
            },
            probability: 1.0,
        }];
        let resampled = Self::sample_residual(
            &target_distribution,
            &point_draft,
            Self::unit_uniform(residual_word),
            target_logits.first(),
        );
        SampledTokenLogit::Sampled(resampled)
    }

    /// Verifies stochastic draft tokens via exact Leviathan et al. rejection and residual sampling.
    ///
    /// Uses independent Philox words `[w0, w1, w2, w3]` per sequence position: `w0` for direct or
    /// bonus sampling, `w1` for drafting, `w2` for acceptance, and `w3` for residual resampling.
    ///
    /// # Errors
    ///
    /// Returns [`SpeculativeVerificationError::VerificationRowCountMismatch`] when
    /// `target_logits.len() != drafts.len() + 1`.
    pub fn verify_stochastic(
        spec: TopKTopPSpec,
        first_draft_position: u32,
        drafts: &[DraftDistributionRow],
        target_logits: &[&FiniteLogits],
    ) -> Result<SpeculativeVerificationOutcome, SpeculativeVerificationError> {
        let expected_verification_rows = drafts.len().saturating_add(1);
        let Some((&bonus_logits, draft_target_logits)) = target_logits
            .split_last()
            .filter(|(_, rows)| rows.len() == drafts.len())
        else {
            return Err(SpeculativeVerificationError::VerificationRowCountMismatch {
                draft_token_count: drafts.len(),
                expected_verification_rows,
                actual_verification_rows: target_logits.len(),
            });
        };

        let mut emitted_tokens = Vec::with_capacity(expected_verification_rows);
        for (
            draft_index,
            (
                DraftDistributionRow {
                    draft_token,
                    distribution: draft_distribution,
                },
                &target_row,
            ),
        ) in drafts.iter().zip(draft_target_logits).enumerate()
        {
            let position =
                first_draft_position.saturating_add(u32::try_from(draft_index).unwrap_or(u32::MAX));
            let [_, _, accept_word, residual_word] = Self::philox_block(spec.seed(), position);
            let target_distribution = Self::filtered_distribution(target_row, spec);
            let target_entry = target_distribution
                .iter()
                .find(
                    |&&TokenProbability {
                         token_logit: TokenLogit { token_id, .. },
                         ..
                     }| token_id == draft_token.token_id,
                )
                .copied();
            let draft_probability = draft_distribution
                .iter()
                .find(
                    |&&TokenProbability {
                         token_logit: TokenLogit { token_id, .. },
                         ..
                     }| token_id == draft_token.token_id,
                )
                .map_or(0.0, |&TokenProbability { probability, .. }| probability);
            let target_probability =
                target_entry.map_or(0.0, |TokenProbability { probability, .. }| probability);

            if let Some(accepted) = target_entry
                && target_probability > 0.0
                && Self::unit_uniform(accept_word) * draft_probability < target_probability
            {
                emitted_tokens.push(accepted.token_logit);
            } else {
                let resampled = Self::sample_residual(
                    &target_distribution,
                    draft_distribution,
                    Self::unit_uniform(residual_word),
                    target_row.first(),
                );
                emitted_tokens.push(resampled);
                return Ok(SpeculativeVerificationOutcome {
                    accepted_draft_count: draft_index,
                    emitted_tokens,
                });
            }
        }

        let bonus_position =
            first_draft_position.saturating_add(u32::try_from(drafts.len()).unwrap_or(u32::MAX));
        let [bonus_word, _, _, _] = Self::philox_block(spec.seed(), bonus_position);
        let bonus_distribution = Self::filtered_distribution(bonus_logits, spec);
        let bonus_token = Self::sample_from_distribution(
            &bonus_distribution,
            Self::unit_uniform(bonus_word),
            bonus_logits.first(),
        );
        emitted_tokens.push(bonus_token);

        Ok(SpeculativeVerificationOutcome {
            accepted_draft_count: drafts.len(),
            emitted_tokens,
        })
    }

    fn philox_block(seed: u64, sequence_position: u32) -> [u32; 4] {
        let [first, second, third, fourth, fifth, sixth, seventh, eighth] = seed.to_le_bytes();
        Philox4x32_10::new([
            u32::from_le_bytes([first, second, third, fourth]),
            u32::from_le_bytes([fifth, sixth, seventh, eighth]),
        ])
        .block([sequence_position, 0, 0, 0])
    }

    fn sample_from_distribution(
        distribution: &[TokenProbability],
        uniform_draw: f64,
        fallback: TokenLogit,
    ) -> TokenLogit {
        let mut selected = fallback;
        let mut cumulative = 0.0;
        for &TokenProbability {
            token_logit,
            probability,
        } in distribution
        {
            selected = token_logit;
            cumulative += probability;
            if uniform_draw < cumulative {
                break;
            }
        }
        selected
    }

    fn sample_residual(
        target_distribution: &[TokenProbability],
        draft_distribution: &[TokenProbability],
        uniform_draw: f64,
        fallback: TokenLogit,
    ) -> TokenLogit {
        let draft_map: BTreeMap<u32, f64> = draft_distribution
            .iter()
            .map(
                |&TokenProbability {
                     token_logit: TokenLogit { token_id, .. },
                     probability,
                 }| (token_id, probability),
            )
            .collect();
        let raw_residual: Vec<(TokenLogit, f64)> = target_distribution
            .iter()
            .filter_map(
                |&TokenProbability {
                     token_logit,
                     probability,
                 }| {
                    let excess =
                        probability - draft_map.get(&token_logit.token_id).copied().unwrap_or(0.0);
                    (excess > 0.0).then_some((token_logit, excess))
                },
            )
            .collect();
        let residual_mass: f64 = raw_residual.iter().map(|&(_, excess)| excess).sum();
        if residual_mass <= 0.0 {
            return Self::sample_from_distribution(target_distribution, uniform_draw, fallback);
        }
        let normalized_residual: Vec<TokenProbability> = raw_residual
            .into_iter()
            .map(|(token_logit, excess)| TokenProbability {
                token_logit,
                probability: excess / residual_mass,
            })
            .collect();
        Self::sample_from_distribution(&normalized_residual, uniform_draw, fallback)
    }

    fn unit_uniform(word: u32) -> f64 {
        f64::from(word) / (f64::from(u32::MAX) + 1.0)
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;
    use std::slice;

    use mist_token_sampler::finite_logits::FiniteLogits;
    use mist_token_sampler::sampled_token_logit::SampledTokenLogit;
    use mist_token_sampler::token_logit::TokenLogit;
    use mist_token_sampler::top_k_top_p_spec::TopKTopPSpec;

    use super::SpeculativeVerifier;
    use crate::draft_distribution_row::DraftDistributionRow;
    use crate::speculative_verification_error::SpeculativeVerificationError;
    use crate::speculative_verification_outcome::SpeculativeVerificationOutcome;
    use crate::token_probability::TokenProbability;

    fn token(token_id: u32, logit: f64) -> TokenLogit {
        TokenLogit { token_id, logit }
    }

    fn finite_logits(values: &[f64]) -> FiniteLogits {
        FiniteLogits::new(values.to_vec()).unwrap()
    }

    fn sampling_spec(temperature: f64, top_k: u32, top_p: f64, seed: u64) -> TopKTopPSpec {
        TopKTopPSpec::new(temperature, NonZeroU32::new(top_k).unwrap(), top_p, seed).unwrap()
    }

    #[test]
    fn greedy_verification_accepts_matches_and_emits_bonus_or_first_correction() {
        let all_match = SpeculativeVerifier::verify_greedy(
            &[4, 9, 2],
            &[token(4, 1.0), token(9, 2.0), token(2, 3.0), token(7, 4.0)],
        )
        .unwrap();
        assert_eq!(
            all_match,
            SpeculativeVerificationOutcome {
                accepted_draft_count: 3,
                emitted_tokens: vec![token(4, 1.0), token(9, 2.0), token(2, 3.0), token(7, 4.0),],
            }
        );

        let mid_reject = SpeculativeVerifier::verify_greedy(
            &[4, 9, 2],
            &[token(4, 1.0), token(5, 2.5), token(2, 3.0), token(7, 4.0)],
        )
        .unwrap();
        assert_eq!(
            mid_reject,
            SpeculativeVerificationOutcome {
                accepted_draft_count: 1,
                emitted_tokens: vec![token(4, 1.0), token(5, 2.5)],
            }
        );

        let zero_drafts = SpeculativeVerifier::verify_greedy(&[], &[token(3, 0.5)]).unwrap();
        assert_eq!(
            zero_drafts,
            SpeculativeVerificationOutcome {
                accepted_draft_count: 0,
                emitted_tokens: vec![token(3, 0.5)],
            }
        );

        assert_eq!(
            SpeculativeVerifier::verify_greedy(&[1, 2], &[token(1, 0.0)]),
            Err(SpeculativeVerificationError::VerificationRowCountMismatch {
                draft_token_count: 2,
                expected_verification_rows: 3,
                actual_verification_rows: 1,
            })
        );
    }

    #[test]
    fn stochastic_verification_accepts_identical_distributions_and_rejects_zero_target_probability()
    {
        let target = finite_logits(&[2.0, 1.0, 0.0, -1.0]);
        let spec = sampling_spec(0.8, 3, 0.95, 42);
        let draft = SpeculativeVerifier::sample_draft_row(&target, spec, 10);
        let outcome =
            SpeculativeVerifier::verify_stochastic(spec, 10, &[draft], &[&target, &target])
                .unwrap();
        assert_eq!(outcome.accepted_draft_count, 1);
        assert_eq!(outcome.emitted_tokens.len(), 2);

        let masked_target = FiniteLogits::new(vec![2.0, 1.0, 0.0, -1.0])
            .unwrap()
            .retaining(|token_id| token_id != 0)
            .unwrap();
        let forced_zero_target_draft = DraftDistributionRow {
            draft_token: token(0, 2.0),
            distribution: vec![TokenProbability {
                token_logit: token(0, 2.0),
                probability: 1.0,
            }],
        };
        for seed in 0..64 {
            let check_spec = sampling_spec(0.8, 4, 1.0, seed);
            let rejected = SpeculativeVerifier::verify_stochastic(
                check_spec,
                0,
                slice::from_ref(&forced_zero_target_draft),
                &[&masked_target, &masked_target],
            )
            .unwrap();
            assert_eq!(rejected.accepted_draft_count, 0);
            assert_eq!(rejected.emitted_tokens.len(), 1);
            assert_ne!(rejected.emitted_tokens.first().unwrap().token_id, 0);
        }

        let fallback = SpeculativeVerifier::sample_residual(
            &SpeculativeVerifier::filtered_distribution(&target, spec),
            &SpeculativeVerifier::filtered_distribution(&target, spec),
            0.999_999_999_999_9,
            target.first(),
        );
        assert!(fallback.token_id < 4);

        assert_eq!(
            SpeculativeVerifier::verify_stochastic(
                spec,
                0,
                &[forced_zero_target_draft],
                &[&target]
            ),
            Err(SpeculativeVerificationError::VerificationRowCountMismatch {
                draft_token_count: 1,
                expected_verification_rows: 2,
                actual_verification_rows: 1,
            })
        );
    }

    #[test]
    fn stochastic_verification_matches_exact_target_marginal_distribution_across_twenty_thousand_draws()
     {
        let draft_logits = finite_logits(&[2.2, 0.1, -0.4, 1.5, -2.0]);
        let target_logits = finite_logits(&[0.5, 1.9, 1.1, -0.3, 0.2]);
        let base_spec = sampling_spec(0.9, 4, 0.92, 0);
        let expected = SpeculativeVerifier::filtered_distribution(&target_logits, base_spec);
        let mut expected_probs = [0.0_f64; 5];
        for TokenProbability {
            token_logit: TokenLogit { token_id, .. },
            probability,
        } in expected
        {
            if let Some(slot) = expected_probs.get_mut(token_id as usize) {
                *slot = probability;
            }
        }

        let draws = 20_000_u32;
        let mut counts = [0_u32; 5];
        for seed in 0..u64::from(draws) {
            let spec = sampling_spec(0.9, 4, 0.92, seed);
            let draft = SpeculativeVerifier::sample_draft_row(&draft_logits, spec, 7);
            let outcome = SpeculativeVerifier::verify_stochastic(
                spec,
                7,
                &[draft],
                &[&target_logits, &target_logits],
            )
            .unwrap();
            let emitted = outcome.emitted_tokens.first().unwrap().token_id as usize;
            if let Some(slot) = counts.get_mut(emitted) {
                *slot = slot.saturating_add(1);
            }
        }

        let total_variation: f64 = counts
            .iter()
            .zip(expected_probs)
            .map(|(&count, expected_prob)| {
                let empirical = f64::from(count) / f64::from(draws);
                (empirical - expected_prob).abs()
            })
            .sum::<f64>()
            * 0.5;
        assert!(
            total_variation < 0.015,
            "stochastic verification marginal diverged from exact target p: tv={total_variation:.5} counts={counts:?} expected={expected_probs:?}"
        );
    }

    #[test]
    fn point_mass_verification_preserves_exact_target_marginal_distribution() {
        let target_logits = finite_logits(&[0.5, 1.9, 1.1, -0.3, 0.2]);
        let base_spec = sampling_spec(0.9, 4, 0.92, 0);
        let expected = SpeculativeVerifier::filtered_distribution(&target_logits, base_spec);
        let mut expected_probs = [0.0_f64; 5];
        for TokenProbability {
            token_logit: TokenLogit { token_id, .. },
            probability,
        } in expected
        {
            if let Some(slot) = expected_probs.get_mut(token_id as usize) {
                *slot = probability;
            }
        }

        let draws = 20_000_u32;
        let mut counts = [0_u32; 5];
        for seed in 0..u64::from(draws) {
            let spec = sampling_spec(0.9, 4, 0.92, seed);
            let row =
                SpeculativeVerifier::verify_point_mass_stochastic_row(&target_logits, spec, 5, 1);
            let token_id = match row {
                SampledTokenLogit::AcceptedDraft(tok) | SampledTokenLogit::Sampled(tok) => {
                    tok.token_id as usize
                }
                SampledTokenLogit::NonFinite { .. } | SampledTokenLogit::NoAllowedTokenId => {
                    usize::MAX
                }
            };
            if let Some(slot) = counts.get_mut(token_id) {
                *slot = slot.saturating_add(1);
            }
        }
        let tv: f64 = counts
            .iter()
            .zip(expected_probs)
            .map(|(&count, expected_prob)| {
                (f64::from(count) / f64::from(draws) - expected_prob).abs()
            })
            .sum::<f64>()
            * 0.5;
        assert!(
            tv < 0.015,
            "point-mass verification marginal diverged: tv={tv:.5}"
        );
    }

    #[test]
    fn resolving_sampled_verification_records_emits_accepted_prefix_and_reports_errors() {
        let all_accepted = SpeculativeVerifier::resolve_sampled_verification_rows(
            2,
            &[
                SampledTokenLogit::AcceptedDraft(token(1, 1.0)),
                SampledTokenLogit::AcceptedDraft(token(2, 2.0)),
                SampledTokenLogit::Sampled(token(3, 3.0)),
            ],
        )
        .unwrap();
        assert_eq!(all_accepted.accepted_draft_count, 2);
        assert_eq!(
            all_accepted.emitted_tokens,
            vec![token(1, 1.0), token(2, 2.0), token(3, 3.0)]
        );

        let rejected = SpeculativeVerifier::resolve_sampled_verification_rows(
            2,
            &[
                SampledTokenLogit::AcceptedDraft(token(1, 1.0)),
                SampledTokenLogit::Sampled(token(9, 4.0)),
                SampledTokenLogit::Sampled(token(3, 3.0)),
            ],
        )
        .unwrap();
        assert_eq!(rejected.accepted_draft_count, 1);
        assert_eq!(rejected.emitted_tokens, vec![token(1, 1.0), token(9, 4.0)]);

        assert_eq!(
            SpeculativeVerifier::resolve_sampled_verification_rows(
                1,
                &[SampledTokenLogit::Sampled(token(1, 0.0))],
            ),
            Err(SpeculativeVerificationError::VerificationRowCountMismatch {
                draft_token_count: 1,
                expected_verification_rows: 2,
                actual_verification_rows: 1,
            })
        );
        assert_eq!(
            SpeculativeVerifier::resolve_sampled_verification_rows(
                1,
                &[
                    SampledTokenLogit::NonFinite {
                        lowest_non_finite_token_id: 4,
                    },
                    SampledTokenLogit::Sampled(token(1, 0.0)),
                ],
            ),
            Err(SpeculativeVerificationError::NonFiniteLogit {
                row_index: 0,
                token_id: 4,
            })
        );
        assert_eq!(
            SpeculativeVerifier::resolve_sampled_verification_rows(
                1,
                &[
                    SampledTokenLogit::NoAllowedTokenId,
                    SampledTokenLogit::Sampled(token(1, 0.0)),
                ],
            ),
            Err(SpeculativeVerificationError::NoAllowedTokenId { row_index: 0 })
        );
        assert_eq!(
            SpeculativeVerifier::resolve_sampled_verification_rows(
                0,
                &[SampledTokenLogit::NonFinite {
                    lowest_non_finite_token_id: 7,
                }],
            ),
            Err(SpeculativeVerificationError::NonFiniteLogit {
                row_index: 0,
                token_id: 7,
            })
        );
        assert_eq!(
            SpeculativeVerifier::resolve_sampled_verification_rows(
                0,
                &[SampledTokenLogit::NoAllowedTokenId],
            ),
            Err(SpeculativeVerificationError::NoAllowedTokenId { row_index: 0 })
        );
    }
}
