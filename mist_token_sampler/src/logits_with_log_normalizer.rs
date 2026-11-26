use crate::finite_logits::FiniteLogits;
use crate::token_log_probability::TokenLogProbability;
use crate::token_logit::TokenLogit;

pub struct LogitsWithLogNormalizer<'logits> {
    pub logits: &'logits FiniteLogits,
    pub log_normalizer: f64,
}

impl<'logits> LogitsWithLogNormalizer<'logits> {
    #[must_use]
    pub fn new(logits: &'logits FiniteLogits) -> Self {
        let highest_logit = logits.highest().logit;

        Self {
            logits,
            log_normalizer: highest_logit
                + logits
                    .token_logits()
                    .map(|TokenLogit { logit, .. }| (logit - highest_logit).exp())
                    .sum::<f64>()
                    .ln(),
        }
    }

    pub fn log_probabilities(&self) -> impl Iterator<Item = TokenLogProbability> {
        self.logits
            .token_logits()
            .map(|token_logit| self.log_probability(token_logit))
    }

    #[must_use]
    pub fn log_probability(
        &self,
        TokenLogit { token_id, logit }: TokenLogit,
    ) -> TokenLogProbability {
        TokenLogProbability {
            token_id,
            log_probability: logit - self.log_normalizer,
        }
    }

    #[must_use]
    pub fn top_log_probabilities(&self, count: usize) -> Vec<TokenLogProbability> {
        let ranking = |TokenLogProbability {
                           token_id: left_token_id,
                           log_probability: left_log_probability,
                       }: &TokenLogProbability,
                       TokenLogProbability {
                           token_id: right_token_id,
                           log_probability: right_log_probability,
                       }: &TokenLogProbability| {
            right_log_probability
                .total_cmp(left_log_probability)
                .then(left_token_id.cmp(right_token_id))
        };
        let mut log_probabilities: Vec<TokenLogProbability> = self.log_probabilities().collect();

        if count < log_probabilities.len() {
            log_probabilities.select_nth_unstable_by(count, ranking);
            log_probabilities.truncate(count);
        }

        log_probabilities.sort_by(ranking);

        log_probabilities
    }
}

#[cfg(test)]
mod tests {
    use super::LogitsWithLogNormalizer;
    use crate::finite_logits::FiniteLogits;
    use crate::token_log_probability::TokenLogProbability;

    #[test]
    fn equal_logits_share_their_probability() {
        assert_eq!(
            LogitsWithLogNormalizer::new(&FiniteLogits::new(vec![0.0, 0.0]).unwrap())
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
    fn top_log_probabilities_of_more_tokens_than_exist_rank_every_token() {
        assert_eq!(
            LogitsWithLogNormalizer::new(&FiniteLogits::new(vec![1.0, 3.0, 3.0]).unwrap())
                .top_log_probabilities(5)
                .into_iter()
                .map(|TokenLogProbability { token_id, .. }| token_id)
                .collect::<Vec<u32>>(),
            [1, 2, 0]
        );
    }

    #[test]
    fn top_log_probabilities_are_ordered_from_the_most_likely() {
        assert_eq!(
            LogitsWithLogNormalizer::new(&FiniteLogits::new(vec![1.0, 3.0, 2.0]).unwrap())
                .top_log_probabilities(2)
                .into_iter()
                .map(|TokenLogProbability { token_id, .. }| token_id)
                .collect::<Vec<u32>>(),
            [1, 2]
        );
    }
}
