use std::collections::BTreeMap;

use serde::Serialize;

use mist_inference_engine::generated_token::GeneratedToken;
use mist_inference_engine::generated_token_log_probabilities::GeneratedTokenLogProbabilities;
use mist_inference_engine::log_probability_request::LogProbabilityRequest;
use mist_token_sampler::token_log_probability::TokenLogProbability;

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct OpenAiCompletionLogProbabilities {
    pub tokens: Vec<String>,
    pub token_logprobs: Vec<f64>,
    pub top_logprobs: Vec<BTreeMap<String, f64>>,
    pub text_offset: Vec<usize>,
}

impl OpenAiCompletionLogProbabilities {
    #[must_use]
    pub fn if_requested(
        log_probability_request: LogProbabilityRequest,
        generated_tokens: &[GeneratedToken],
        text_pieces: &[String],
        first_text_offset: usize,
    ) -> Option<Self> {
        let log_probabilities = Self::of_tokens(generated_tokens, text_pieces, first_text_offset);

        match log_probability_request {
            LogProbabilityRequest::Included { .. } => Some(log_probabilities),
            LogProbabilityRequest::Omitted => None,
        }
    }

    fn of_tokens(
        generated_tokens: &[GeneratedToken],
        text_pieces: &[String],
        first_text_offset: usize,
    ) -> Self {
        let mut log_probabilities = Self {
            tokens: Vec::new(),
            token_logprobs: Vec::new(),
            top_logprobs: Vec::new(),
            text_offset: Vec::new(),
        };
        let mut text_offset = first_text_offset;

        for (
            GeneratedToken {
                token_id,
                log_probabilities: token_log_probabilities,
            },
            text_piece,
        ) in generated_tokens.iter().zip(text_pieces)
        {
            if let GeneratedTokenLogProbabilities::Included { sampled, top } =
                token_log_probabilities
            {
                log_probabilities.tokens.push(Self::token_name(*token_id));
                log_probabilities
                    .token_logprobs
                    .push(sampled.log_probability);
                log_probabilities.top_logprobs.push(
                    top.iter()
                        .map(
                            |TokenLogProbability {
                                 token_id,
                                 log_probability,
                             }| {
                                (Self::token_name(*token_id), *log_probability)
                            },
                        )
                        .collect(),
                );
                log_probabilities.text_offset.push(text_offset);
            }

            text_offset = text_offset.saturating_add(text_piece.chars().count());
        }

        log_probabilities
    }

    fn token_name(token_id: u32) -> String {
        format!("token_id:{token_id}")
    }
}
