use std::fmt::Write;
use std::num::NonZeroU32;

use clap::Subcommand;
use serde_json::Value;
use serde_json::json;

use crate::mist_bench_command_error::MistBenchCommandError;

#[derive(Clone, Debug, Eq, PartialEq, Subcommand)]
pub enum BenchApi {
    MistGenerate,
    #[command(name = "mist-systemone")]
    MistSystemOne {
        #[arg(long)]
        model: String,
        #[arg(long, default_value = "balanced")]
        mode: String,
        #[arg(long, default_value_t = NonZeroU32::MIN)]
        questions: NonZeroU32,
        #[arg(long, default_value_t = NonZeroU32::MIN.saturating_add(3))]
        options: NonZeroU32,
    },
    #[command(name = "openai-completions")]
    OpenAiCompletions {
        #[arg(long)]
        model: String,
        #[arg(long)]
        stream: bool,
    },
}

impl BenchApi {
    /// # Errors
    ///
    /// Returns the [`MistBenchCommandError`] of a response that does not report its generated tokens or decisions, or reports another count than requested.
    pub(crate) fn ensure_response_output_count_matches_requested(
        &self,
        response_body: Value,
        requested_output_token_count: NonZeroU32,
    ) -> Result<(), MistBenchCommandError> {
        match self {
            Self::MistGenerate => {
                let generated_token_count = response_body
                    .get("generated_tokens")
                    .and_then(Value::as_array)
                    .map(|generated_tokens| generated_tokens.iter().map(|_| 1_u64).sum::<u64>())
                    .ok_or(
                        MistBenchCommandError::MistResponseWithoutGeneratedTokensArray {
                            response_body,
                        },
                    )?;
                (generated_token_count == u64::from(requested_output_token_count.get()))
                    .then_some(())
                    .ok_or(MistBenchCommandError::GeneratedTokenCountMismatch {
                        generated_token_count,
                        requested_output_token_count: requested_output_token_count.get(),
                    })
            }
            Self::MistSystemOne { questions, .. } => {
                let returned_decision_count = response_body
                    .get("decisions")
                    .and_then(Value::as_array)
                    .map(|decisions| decisions.iter().map(|_| 1_u64).sum::<u64>())
                    .ok_or(
                        MistBenchCommandError::MistSystemOneResponseWithoutDecisionsArray {
                            response_body,
                        },
                    )?;
                (returned_decision_count == u64::from(questions.get()))
                    .then_some(())
                    .ok_or(MistBenchCommandError::DecisionCountMismatch {
                        returned_decision_count,
                        requested_question_count: questions.get(),
                    })
            }
            Self::OpenAiCompletions { .. } => {
                let generated_token_count = response_body
                    .pointer("/usage/completion_tokens")
                    .and_then(Value::as_u64)
                    .ok_or(
                        MistBenchCommandError::OpenAiResponseWithoutCompletionTokensCount {
                            response_body,
                        },
                    )?;
                (generated_token_count == u64::from(requested_output_token_count.get()))
                    .then_some(())
                    .ok_or(MistBenchCommandError::GeneratedTokenCountMismatch {
                        generated_token_count,
                        requested_output_token_count: requested_output_token_count.get(),
                    })
            }
        }
    }

    #[must_use]
    pub(crate) const fn is_streaming(&self) -> bool {
        matches!(self, Self::OpenAiCompletions { stream: true, .. })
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
            Self::MistSystemOne {
                model,
                mode,
                questions,
                options,
            } => {
                let mut state = String::with_capacity(prompt_token_ids.len().saturating_mul(6));
                for (index, token_id) in prompt_token_ids.iter().enumerate() {
                    if index > 0 {
                        state.push(' ');
                    }
                    let _: Result<(), _> = write!(&mut state, "e{token_id}");
                }
                let option_labels: Vec<String> = (1..=options.get())
                    .map(|option_number| format!("Option {option_number}"))
                    .collect();
                let question_items: Vec<Value> = (1..=questions.get())
                    .map(|question_number| {
                        json!({
                            "criterion": format!("Select the best option for criterion {question_number}"),
                            "options": option_labels,
                        })
                    })
                    .collect();
                json!({
                    "model": model,
                    "mode": mode,
                    "state": state,
                    "questions": question_items,
                })
            }
            Self::OpenAiCompletions { model, stream } => {
                if *stream {
                    json!({
                        "model": model,
                        "prompt": prompt_token_ids,
                        "max_tokens": requested_output_token_count.get(),
                        "temperature": 0.0,
                        "ignore_eos": true,
                        "stream": true,
                        "stream_options": {"include_usage": true},
                    })
                } else {
                    json!({
                        "model": model,
                        "prompt": prompt_token_ids,
                        "max_tokens": requested_output_token_count.get(),
                        "temperature": 0.0,
                        "ignore_eos": true,
                    })
                }
            }
        }
    }

    #[must_use]
    pub(crate) const fn request_path(&self) -> &'static str {
        match self {
            Self::MistGenerate => "/v1/generate",
            Self::MistSystemOne { .. } => "/v1/systemone",
            Self::OpenAiCompletions { .. } => "/v1/completions",
        }
    }
}
