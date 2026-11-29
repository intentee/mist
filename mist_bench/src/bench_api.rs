use std::num::NonZeroU32;

use clap::Subcommand;
use serde_json::Value;
use serde_json::json;

use crate::mist_bench_command_error::MistBenchCommandError;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Subcommand)]
pub enum BenchApi {
    MistGenerate,
    OpenAiCompletions,
}

impl BenchApi {
    /// # Errors
    ///
    /// Returns the [`MistBenchCommandError`] of a response that does not report its generated tokens, or reports another count than requested.
    pub(crate) fn ensure_generated_token_count(
        self,
        response_body: &Value,
        output_token_count: NonZeroU32,
    ) -> Result<(), MistBenchCommandError> {
        match self {
            Self::MistGenerate => response_body
                .get("generated_tokens")
                .and_then(Value::as_array)
                .map(|generated_tokens| generated_tokens.iter().map(|_| 1_u64).sum::<u64>())
                .ok_or(MistBenchCommandError::MistGeneratedTokensMissing),
            Self::OpenAiCompletions => response_body
                .pointer("/usage/completion_tokens")
                .and_then(Value::as_u64)
                .ok_or(MistBenchCommandError::OpenAiCompletionTokensMissing),
        }
        .and_then(|generated_token_count| {
            let output_token_count = output_token_count.get();

            (generated_token_count == u64::from(output_token_count))
                .then_some(())
                .ok_or(MistBenchCommandError::GeneratedTokenCountMismatch {
                    generated_token_count,
                    output_token_count,
                })
        })
    }

    #[must_use]
    pub(crate) fn request_body(
        self,
        model: &str,
        prompt_token_ids: &[u32],
        output_token_count: NonZeroU32,
    ) -> Value {
        match self {
            Self::MistGenerate => json!({
                "prompt_token_ids": prompt_token_ids,
                "max_generated_token_count": output_token_count.get(),
                "stop_token_ids": [],
                "sampling": "greedy",
                "output_constraint": "unconstrained",
                "log_probabilities": "omitted",
            }),
            Self::OpenAiCompletions => json!({
                "model": model,
                "prompt": prompt_token_ids,
                "max_tokens": output_token_count.get(),
                "temperature": 0.0,
                "ignore_eos": true,
            }),
        }
    }

    #[must_use]
    pub(crate) const fn request_path(self) -> &'static str {
        match self {
            Self::MistGenerate => "/v1/generate",
            Self::OpenAiCompletions => "/v1/completions",
        }
    }
}
