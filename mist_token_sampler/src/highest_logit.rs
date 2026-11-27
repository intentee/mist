use crate::finite_logits::FiniteLogits;
use crate::finite_logits_error::FiniteLogitsError;
use crate::token_logit::TokenLogit;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HighestLogit {
    Finite(TokenLogit),
    NonFinite { lowest_non_finite_token_id: u32 },
}

impl HighestLogit {
    /// # Errors
    ///
    /// Returns the [`FiniteLogitsError`] of logits that are empty, that 32-bit token ids cannot number, or of which no token is allowed.
    pub fn of_logits(
        logits: Vec<f64>,
        is_allowed: impl Fn(u32) -> bool,
    ) -> Result<Self, FiniteLogitsError> {
        match FiniteLogits::new(logits) {
            Ok(model_logits) => model_logits
                .retaining(is_allowed)
                .map(|allowed_logits| Self::Finite(allowed_logits.highest())),
            Err(FiniteLogitsError::NonFiniteLogit { token_id }) => Ok(Self::NonFinite {
                lowest_non_finite_token_id: token_id,
            }),
            Err(error) => Err(error),
        }
    }

    /// # Errors
    ///
    /// Returns [`FiniteLogitsError::NonFiniteLogit`] for a row whose lowest non-finite logit is reported, or for a highest logit that is not finite.
    pub const fn into_finite_logits(self) -> Result<FiniteLogits, FiniteLogitsError> {
        match self {
            Self::Finite(token_logit) => FiniteLogits::of_single_token(token_logit),
            Self::NonFinite {
                lowest_non_finite_token_id,
            } => Err(FiniteLogitsError::NonFiniteLogit {
                token_id: lowest_non_finite_token_id,
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::HighestLogit;
    use crate::finite_logits_error::FiniteLogitsError;
    use crate::token_logit::TokenLogit;

    #[test]
    fn highest_allowed_logit_is_found_with_ties_going_to_the_lowest_token_id() {
        assert_eq!(
            HighestLogit::of_logits(vec![9.0, 2.0, 5.0, 5.0], |token_id| token_id != 0).unwrap(),
            HighestLogit::Finite(TokenLogit {
                token_id: 2,
                logit: 5.0
            })
        );
    }

    #[test]
    fn lowest_non_finite_logit_is_reported() {
        assert_eq!(
            HighestLogit::of_logits(vec![1.0, f64::NAN, f64::INFINITY], |_| true).unwrap(),
            HighestLogit::NonFinite {
                lowest_non_finite_token_id: 1
            }
        );
    }

    #[test]
    fn empty_logits_are_rejected() {
        assert!(matches!(
            HighestLogit::of_logits(Vec::new(), |_| true),
            Err(FiniteLogitsError::EmptyLogits)
        ));
    }

    #[test]
    fn logits_with_no_allowed_token_are_rejected() {
        assert!(matches!(
            HighestLogit::of_logits(vec![1.0], |_| false),
            Err(FiniteLogitsError::NoAllowedTokenId)
        ));
    }

    #[test]
    fn reported_non_finite_logit_converts_to_its_error() {
        assert!(matches!(
            HighestLogit::NonFinite {
                lowest_non_finite_token_id: 4
            }
            .into_finite_logits(),
            Err(FiniteLogitsError::NonFiniteLogit { token_id: 4 })
        ));
    }
}
