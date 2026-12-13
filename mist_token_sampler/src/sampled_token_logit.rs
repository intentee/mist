use crate::finite_logits::FiniteLogits;
use crate::finite_logits_error::FiniteLogitsError;
use crate::token_logit::TokenLogit;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SampledTokenLogit {
    AcceptedDraft(TokenLogit),
    Sampled(TokenLogit),
    NonFinite { lowest_non_finite_token_id: u32 },
    NoAllowedTokenId,
}

impl SampledTokenLogit {
    /// # Errors
    ///
    /// Returns [`FiniteLogitsError::NonFiniteLogit`] when the row contained a non-finite logit or
    /// [`FiniteLogitsError::NoAllowedTokenId`] when no vocabulary token satisfied the active mask.
    pub const fn into_finite_logits(self) -> Result<FiniteLogits, FiniteLogitsError> {
        match self {
            Self::AcceptedDraft(token_logit) | Self::Sampled(token_logit) => {
                FiniteLogits::of_single_token(token_logit)
            }
            Self::NonFinite {
                lowest_non_finite_token_id,
            } => Err(FiniteLogitsError::NonFiniteLogit {
                token_id: lowest_non_finite_token_id,
            }),
            Self::NoAllowedTokenId => Err(FiniteLogitsError::NoAllowedTokenId),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SampledTokenLogit;
    use crate::finite_logits_error::FiniteLogitsError;
    use crate::token_logit::TokenLogit;

    #[test]
    fn sampled_token_logit_variants_convert_to_expected_finite_logits_results() {
        let accepted = SampledTokenLogit::AcceptedDraft(TokenLogit {
            token_id: 9,
            logit: 2.0,
        })
        .into_finite_logits()
        .unwrap();
        assert_eq!(
            accepted.first(),
            TokenLogit {
                token_id: 9,
                logit: 2.0,
            }
        );

        let sampled = SampledTokenLogit::Sampled(TokenLogit {
            token_id: 5,
            logit: 1.5,
        })
        .into_finite_logits()
        .unwrap();
        assert_eq!(
            sampled.first(),
            TokenLogit {
                token_id: 5,
                logit: 1.5,
            }
        );

        assert!(matches!(
            SampledTokenLogit::NonFinite {
                lowest_non_finite_token_id: 3,
            }
            .into_finite_logits(),
            Err(FiniteLogitsError::NonFiniteLogit { token_id: 3 })
        ));
        assert!(matches!(
            SampledTokenLogit::NoAllowedTokenId.into_finite_logits(),
            Err(FiniteLogitsError::NoAllowedTokenId)
        ));
    }
}
