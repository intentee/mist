use std::num::NonZeroU32;

use clap::Subcommand;
use serde_json::Value;
use serde_json::json;

use crate::mist_bench_command_error::MistBenchCommandError;

#[derive(Clone, Debug, Eq, PartialEq, Subcommand)]
pub enum BenchApi {
    MistGenerate,
    #[command(name = "openai-completions")]
    OpenAiCompletions {
        #[arg(long)]
        model: String,
    },
}

impl BenchApi {
    /// # Errors
    ///
    /// Returns the [`MistBenchCommandError`] of a response that does not report its generated tokens, or reports another count than requested.
    pub(crate) fn ensure_generated_token_count_matches_requested(
        &self,
        response_body: Value,
        requested_output_token_count: NonZeroU32,
    ) -> Result<(), MistBenchCommandError> {
        match self {
            Self::MistGenerate => {
                let generated_token_count = response_body
                    .get("generated_tokens")
                    .and_then(Value::as_array)
                    .map(|generated_tokens| generated_tokens.iter().map(|_| 1_u64).sum::<u64>());

                generated_token_count.ok_or(
                    MistBenchCommandError::MistResponseWithoutGeneratedTokensArray {
                        response_body,
                    },
                )
            }
            Self::OpenAiCompletions { .. } => {
                let completion_token_count = response_body
                    .pointer("/usage/completion_tokens")
                    .and_then(Value::as_u64);

                completion_token_count.ok_or(
                    MistBenchCommandError::OpenAiResponseWithoutCompletionTokensCount {
                        response_body,
                    },
                )
            }
        }
        .and_then(|generated_token_count| {
            let requested_output_token_count = requested_output_token_count.get();

            (generated_token_count == u64::from(requested_output_token_count))
                .then_some(())
                .ok_or(MistBenchCommandError::GeneratedTokenCountMismatch {
                    generated_token_count,
                    requested_output_token_count,
                })
        })
    }

    #[must_use]
    pub(crate) fn request_body(
        &self,
        prompt_token_ids: &[u32],
        requested_output_token_count: NonZeroU32,
    ) -> Value {
        match self {
            Self::MistGenerate => json!({
                "prompt_token_ids": prompt_token_ids,
                "max_generated_token_count": requested_output_token_count.get(),
                "stop_token_ids": [],
                "sampling": "greedy",
                "output_constraint": "unconstrained",
                "log_probabilities": "omitted",
            }),
            Self::OpenAiCompletions { model } => json!({
                "model": model,
                "prompt": prompt_token_ids,
                "max_tokens": requested_output_token_count.get(),
                "temperature": 0.0,
                "ignore_eos": true,
            }),
        }
    }

    #[must_use]
    pub(crate) const fn request_path(&self) -> &'static str {
        match self {
            Self::MistGenerate => "/v1/generate",
            Self::OpenAiCompletions { .. } => "/v1/completions",
        }
    }
}
