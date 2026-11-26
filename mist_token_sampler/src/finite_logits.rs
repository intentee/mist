use std::iter;

use crate::finite_logits_error::FiniteLogitsError;
use crate::token_log_probability::TokenLogProbability;
use crate::token_logit::TokenLogit;

#[derive(Clone, Debug, PartialEq)]
pub struct FiniteLogits {
    first: TokenLogit,
    rest: Vec<TokenLogit>,
}

impl FiniteLogits {
    /// # Errors
    ///
    /// Returns [`FiniteLogitsError::EmptyLogits`], [`FiniteLogitsError::NonFiniteLogit`] or [`FiniteLogitsError::VocabularyExceedsU32`] for logits that cannot be sampled from.
    pub fn new(logits: Vec<f64>) -> Result<Self, FiniteLogitsError> {
        u32::try_from(logits.len())
            .map_err(FiniteLogitsError::VocabularyExceedsU32)
            .and_then(|_| Self::from_u32_indexable(logits))
    }

    fn from_u32_indexable(logits: Vec<f64>) -> Result<Self, FiniteLogitsError> {
        if let Some(token_id) = (0_u32..)
            .zip(&logits)
            .find_map(|(token_id, logit)| (!logit.is_finite()).then_some(token_id))
        {
            return Err(FiniteLogitsError::NonFiniteLogit { token_id });
        }

        let mut token_logits = (0_u32..)
            .zip(logits)
            .map(|(token_id, logit)| TokenLogit { token_id, logit });

        token_logits
            .next()
            .map(|first| Self {
                first,
                rest: token_logits.collect(),
            })
            .ok_or(FiniteLogitsError::EmptyLogits)
    }

    #[must_use]
    pub fn highest(&self) -> TokenLogit {
        self.token_logits().fold(self.first, |highest, candidate| {
            if candidate.logit > highest.logit {
                candidate
            } else {
                highest
            }
        })
    }

    #[must_use]
    pub fn log_normalizer(&self) -> f64 {
        let highest_logit = self.highest().logit;

        highest_logit
            + self
                .token_logits()
                .map(|TokenLogit { logit, .. }| (logit - highest_logit).exp())
                .sum::<f64>()
                .ln()
    }

    pub fn log_probabilities(&self) -> impl Iterator<Item = TokenLogProbability> {
        let log_normalizer = self.log_normalizer();

        self.token_logits()
            .map(move |TokenLogit { token_id, logit }| TokenLogProbability {
                token_id,
                log_probability: logit - log_normalizer,
            })
    }

    /// # Errors
    ///
    /// Returns [`FiniteLogitsError::NoAllowedTokenId`] when no token is allowed.
    pub fn retaining(&self, is_allowed: impl Fn(u32) -> bool) -> Result<Self, FiniteLogitsError> {
        let mut allowed_token_logits = self
            .token_logits()
            .filter(|TokenLogit { token_id, .. }| is_allowed(*token_id));

        allowed_token_logits
            .next()
            .map(|first| Self {
                first,
                rest: allowed_token_logits.collect(),
            })
            .ok_or(FiniteLogitsError::NoAllowedTokenId)
    }

    pub fn token_logits(&self) -> impl Iterator<Item = TokenLogit> {
        iter::once(self.first).chain(self.rest.iter().copied())
    }

    #[must_use]
    pub fn top_log_probabilities(&self, count: usize) -> Vec<TokenLogProbability> {
        let mut log_probabilities: Vec<TokenLogProbability> = self.log_probabilities().collect();

        log_probabilities.sort_by(
            |TokenLogProbability {
                 token_id: left_token_id,
                 log_probability: left_log_probability,
             },
             TokenLogProbability {
                 token_id: right_token_id,
                 log_probability: right_log_probability,
             }| {
                right_log_probability
                    .total_cmp(left_log_probability)
                    .then(left_token_id.cmp(right_token_id))
            },
        );
        log_probabilities.truncate(count);

        log_probabilities
    }
}

#[cfg(test)]
mod tests {
    use super::FiniteLogits;
    use crate::finite_logits_error::FiniteLogitsError;
    use crate::token_log_probability::TokenLogProbability;
    use crate::token_logit::TokenLogit;

    #[test]
    fn non_finite_logit_is_rejected_with_its_token_id() {
        assert!(matches!(
            FiniteLogits::new(vec![0.5, f64::NAN, 1.0]),
            Err(FiniteLogitsError::NonFiniteLogit { token_id: 1 })
        ));
    }

    #[test]
    fn empty_logits_are_rejected() {
        assert!(matches!(
            FiniteLogits::new(Vec::new()),
            Err(FiniteLogitsError::EmptyLogits)
        ));
    }

    #[test]
    fn equal_logits_share_their_probability() {
        assert_eq!(
            FiniteLogits::new(vec![0.0, 0.0])
                .unwrap()
                .log_probabilities()
                .map(
                    |TokenLogProbability {
                         log_probability, ..
                     }| log_probability
                )
                .collect::<Vec<f64>>(),
            [-(2.0_f64.ln()), -(2.0_f64.ln())]
        );
    }

    #[test]
    fn top_log_probabilities_are_ordered_from_the_most_likely() {
        assert_eq!(
            FiniteLogits::new(vec![1.0, 3.0, 2.0])
                .unwrap()
                .top_log_probabilities(2)
                .into_iter()
                .map(|TokenLogProbability { token_id, .. }| token_id)
                .collect::<Vec<u32>>(),
            [1, 2]
        );
    }

    #[test]
    fn retaining_keeps_only_the_allowed_tokens() {
        assert_eq!(
            FiniteLogits::new(vec![0.5, 2.0, 1.0])
                .unwrap()
                .retaining(|token_id| token_id != 1)
                .unwrap()
                .token_logits()
                .collect::<Vec<TokenLogit>>(),
            [
                TokenLogit {
                    token_id: 0,
                    logit: 0.5
                },
                TokenLogit {
                    token_id: 2,
                    logit: 1.0
                }
            ]
        );
    }

    #[test]
    fn retaining_no_token_is_rejected() {
        assert!(matches!(
            FiniteLogits::new(vec![0.5]).unwrap().retaining(|_| false),
            Err(FiniteLogitsError::NoAllowedTokenId)
        ));
    }
}
