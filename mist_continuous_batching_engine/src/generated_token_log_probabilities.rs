use serde::Serialize;

use mist_token_sampler::token_log_probability::TokenLogProbability;
use mist_token_sampler::token_logit::TokenLogit;

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GeneratedTokenLogProbabilities {
    Omitted,
    Included {
        sampled: TokenLogProbability,
        top: Vec<TokenLogProbability>,
    },
    SelectedLogits {
        logits: Vec<TokenLogit>,
    },
}

impl GeneratedTokenLogProbabilities {
    /// Extracts the selected target logits when this token carried a `SelectedLogits` payload.
    #[must_use]
    pub fn into_selected_logits(self) -> Option<Vec<TokenLogit>> {
        match self {
            Self::SelectedLogits { logits } => Some(logits),
            Self::Omitted | Self::Included { .. } => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use mist_token_sampler::token_log_probability::TokenLogProbability;
    use mist_token_sampler::token_logit::TokenLogit;

    use super::GeneratedTokenLogProbabilities;

    #[test]
    fn into_selected_logits_returns_logits_only_for_selected_variant() {
        let logits = vec![TokenLogit {
            token_id: 7,
            logit: 1.5,
        }];
        assert_eq!(
            GeneratedTokenLogProbabilities::SelectedLogits {
                logits: logits.clone(),
            }
            .into_selected_logits(),
            Some(logits)
        );
        assert_eq!(
            GeneratedTokenLogProbabilities::Omitted.into_selected_logits(),
            None
        );
        assert_eq!(
            GeneratedTokenLogProbabilities::Included {
                sampled: TokenLogProbability {
                    token_id: 7,
                    log_probability: -0.1,
                },
                top: Vec::new(),
            }
            .into_selected_logits(),
            None
        );
    }
}
