use std::iter;

use crate::finite_logits_error::FiniteLogitsError;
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

    /// # Errors
    ///
    /// Returns [`FiniteLogitsError::NonFiniteLogit`] for a logit that is not finite.
    pub const fn of_single_token(token_logit: TokenLogit) -> Result<Self, FiniteLogitsError> {
        if token_logit.logit.is_finite() {
            Ok(Self {
                first: token_logit,
                rest: Vec::new(),
            })
        } else {
            Err(FiniteLogitsError::NonFiniteLogit {
                token_id: token_logit.token_id,
            })
        }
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
    pub const fn first(&self) -> TokenLogit {
        self.first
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
}

#[cfg(test)]
mod tests {
    use super::FiniteLogits;
    use crate::finite_logits_error::FiniteLogitsError;
    use crate::token_logit::TokenLogit;

    #[test]
    fn non_finite_logit_is_rejected_with_its_token_id() {
        assert!(matches!(
            FiniteLogits::new(vec![0.5, f64::NAN, 1.0]),
            Err(FiniteLogitsError::NonFiniteLogit { token_id: 1 })
        ));
    }

    #[test]
    fn single_token_with_a_non_finite_logit_is_rejected_with_its_token_id() {
        assert!(matches!(
            FiniteLogits::of_single_token(TokenLogit {
                token_id: 7,
                logit: f64::INFINITY,
            }),
            Err(FiniteLogitsError::NonFiniteLogit { token_id: 7 })
        ));
    }

    #[test]
    fn single_token_holds_only_its_logit() {
        let token_logit = TokenLogit {
            token_id: 7,
            logit: 0.5,
        };

        assert_eq!(
            FiniteLogits::of_single_token(token_logit)
                .unwrap()
                .token_logits()
                .collect::<Vec<TokenLogit>>(),
            [token_logit]
        );
    }

    #[test]
    fn empty_logits_are_rejected() {
        assert!(matches!(
            FiniteLogits::new(Vec::new()),
            Err(FiniteLogitsError::EmptyLogits)
        ));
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
