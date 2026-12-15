use std::error::Error;
use std::num::NonZeroUsize;
use std::time::SystemTimeError;

use axum::Json;
use axum::extract::rejection::JsonRejection;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::response::Response;
use serde_json::Value;
use serde_json::json;
use thiserror::Error;

use mist_backend::backend::Backend;
use mist_chat_output_splitter::chat_output_error::ChatOutputError;
use mist_chat_prompt::chat_prompt_error::ChatPromptError;
use mist_error_chain_message::error_chain_message::error_chain_message;
use mist_generation_over_engine_client::generation_gateway_error::GenerationGatewayError;
use mist_output_validator_json_schema::json_schema_output_validator_error::JsonSchemaOutputValidatorError;
use mist_token_byte_table::token_byte_table_error::TokenByteTableError;
use mist_tokenizer::tokenizer_error::TokenizerError;
use mist_tool_call::tool_error::ToolError;
use mist_tool_call_format_qwen_xml::qwen_xml_tool_call_error::QwenXmlToolCallError;

#[derive(Debug, Error)]
pub enum OpenAiApiError<
    TBackend: Backend<Error: 'static>,
    TCompilerError,
    TConstraintError,
    TRendererError,
> {
    #[error("messages[{message_index}] has neither content nor tool calls")]
    AssistantMessageWithoutContentOrToolCalls { message_index: usize },
    #[error("the arguments of a tool call in the conversation are JSON, but not an object")]
    AssistantToolCallArgumentsNotAnObject,
    #[error("the arguments of a tool call in the conversation are not JSON")]
    AssistantToolCallArgumentsNotJson(#[source] serde_json::Error),
    #[error("the generated chat output does not follow the chat format")]
    ChatOutputNotSplittable(#[source] ChatOutputError),
    #[error("the chat prompt cannot be encoded into tokens")]
    ChatPromptNotEncodable(#[source] ChatPromptError),
    #[error("the chat messages cannot be rendered into a prompt")]
    ChatPromptNotRenderable(#[source] TRendererError),
    #[error("the completion prompt cannot be encoded into tokens")]
    CompletionPromptNotEncodable(#[source] TokenizerError),
    #[error("messages[{message_index}] provides conflicting reasoning and reasoning_content")]
    ConflictingAssistantReasoning { message_index: usize },
    #[error("max_tokens ({max_tokens}) and max_completion_tokens ({max_completion_tokens}) differ")]
    ConflictingMaxTokenLimits {
        max_tokens: NonZeroUsize,
        max_completion_tokens: NonZeroUsize,
    },
    #[error("the JSON Schema cannot be compiled into an output validator")]
    ContentJsonSchemaNotCompilable(#[source] JsonSchemaOutputValidatorError),
    #[error("the generated content violates its JSON Schema")]
    ContentViolatesJsonSchema(#[source] JsonSchemaOutputValidatorError),
    #[error("the completion contains the control token {token_id}, which has no text")]
    ControlTokenInCompletion { token_id: u32 },
    #[error("the creation time is before the Unix epoch")]
    CreationTimeBeforeUnixEpoch(#[source] SystemTimeError),
    #[error("messages[{message_index}].content array must not be empty")]
    EmptyMessageContentParts { message_index: usize },
    #[error("the generation cannot be served")]
    Generation(#[source] GenerationGatewayError<TBackend, TCompilerError, TConstraintError>),
    #[error("the generated tool call cannot be parsed from the captures of its grammar")]
    GeneratedToolCallNotParsable(#[source] QwenXmlToolCallError),
    #[error("the generated tool call does not match its declared tool")]
    GeneratedToolCallRejected(#[source] ToolError),
    #[error("a JSON Schema response format must be strict, because mist always enforces it")]
    JsonSchemaStrictFlagFalse,
    #[error("a token id with a log probability is outside the token byte table")]
    LogProbabilityTokenIdOutsideTokenByteTable(#[source] TokenByteTableError),
    #[error("a token id {token_id} with a log probability is unassigned")]
    LogProbabilityTokenIdUnassigned { token_id: u32 },
    #[error("the model {requested_model} is not served; this server serves {served_model_id}")]
    ModelNotServed {
        requested_model: String,
        served_model_id: String,
    },
    #[error("n={requested} is not supported; mist generates one choice per request")]
    MultipleChoicesNotSupported { requested: NonZeroUsize },
    #[error("the request body is not a valid request")]
    RequestBodyRejected(#[source] JsonRejection),
    #[error("store=true is not supported; mist does not persist requests")]
    RequestStorageNotSupported,
    #[error("a reasoning effort applies only to thinking, but thinking is disabled")]
    ReasoningEffortWithThinkingDisabled,
    #[error("stop sequences must not be empty")]
    StopSequenceEmpty,
    #[error("stream_options requires stream set to true")]
    StreamOptionsWithoutStream,
    #[error("the model called a tool, but the request declares no tools")]
    GeneratedToolCallWithoutDeclaredTools,
    #[error("thinking=enabled conflicts with reasoning_effort=none")]
    ThinkingEnabledWithReasoningEffortNone,
    #[error("stop has {requested} sequences, exceeding the maximum of {maximum}")]
    TooManyStopSequences { requested: usize, maximum: usize },
    #[error("the tool_choice function {name:?} is not declared in tools")]
    ToolChoiceUnknownTool { name: String },
    #[error("tool_choice requires tools to be declared")]
    ToolChoiceWithoutDeclaredTools,
    #[error(
        "the tool calls {tool_call_ids:?} of an assistant message are not answered by the tool messages that follow it"
    )]
    ToolCallsNotAnswered { tool_call_ids: Vec<String> },
    #[error("the declared tools are rejected")]
    ToolDeclarationsRejected(#[source] ToolError),
    #[error(
        "the tool message for {tool_call_id} answers another tool call than the awaited {awaited_tool_call_id}"
    )]
    ToolMessageAnswersAnotherToolCall {
        tool_call_id: String,
        awaited_tool_call_id: String,
    },
    #[error("the tool message for {tool_call_id} follows no unanswered tool call")]
    ToolMessageWithoutAwaitedToolCall { tool_call_id: String },
    #[error("{field_name} {requested} exceeds the maximum of {maximum}")]
    TopLogprobsExceedsMaximum {
        field_name: &'static str,
        requested: usize,
        maximum: usize,
    },
    #[error("top_logprobs {top_count} needs logprobs set to true")]
    TopLogprobsWithoutLogprobs { top_count: usize },
    #[error("tools cannot be combined with a response format, because both constrain the output")]
    ToolsWithResponseFormat,
    #[error("{field_name} {value} is not supported; only 0.0 is supported")]
    UnsupportedPenalty {
        field_name: &'static str,
        value: f64,
    },
    #[error(
        "{field_name}={requested} is not supported in {mode} mode; required value is {required}"
    )]
    UnsupportedSamplingParameterValue {
        field_name: &'static str,
        mode: &'static str,
        requested: String,
        required: String,
    },
}

impl<TBackend, TCompilerError, TConstraintError, TRendererError>
    OpenAiApiError<TBackend, TCompilerError, TConstraintError, TRendererError>
where
    TBackend: Backend<Error: 'static>,
    Self: Error + 'static,
{
    #[must_use]
    pub fn error_body(&self) -> Value {
        let status_code = self.status_code();

        json!({
            "error": {
                "message": error_chain_message(self),
                "type": if status_code.is_client_error() {
                    "invalid_request_error"
                } else {
                    "server_error"
                },
                "param": self.param(),
                "code": self.kind(),
            }
        })
    }

    const fn kind(&self) -> &'static str {
        match self {
            Self::AssistantMessageWithoutContentOrToolCalls { .. } => {
                "assistant_message_without_content_or_tool_calls"
            }
            Self::AssistantToolCallArgumentsNotAnObject => {
                "assistant_tool_call_arguments_not_an_object"
            }
            Self::AssistantToolCallArgumentsNotJson(_) => "assistant_tool_call_arguments_not_json",
            Self::ChatOutputNotSplittable(_) => "chat_output_not_splittable",
            Self::ChatPromptNotEncodable(_) => "chat_prompt_not_encodable",
            Self::ChatPromptNotRenderable(_) => "chat_prompt_not_renderable",
            Self::CompletionPromptNotEncodable(_) => "completion_prompt_not_encodable",
            Self::ConflictingAssistantReasoning { .. } => "conflicting_assistant_reasoning",
            Self::ConflictingMaxTokenLimits { .. } => "conflicting_max_token_limits",
            Self::ContentJsonSchemaNotCompilable(_) => "json_schema_validator_not_compilable",
            Self::ContentViolatesJsonSchema(_) => "output_violates_json_schema",
            Self::ControlTokenInCompletion { .. } => "control_token_in_completion",
            Self::CreationTimeBeforeUnixEpoch(_) => "creation_time_before_unix_epoch",
            Self::EmptyMessageContentParts { .. } => "empty_message_content_parts",
            Self::Generation(generation_gateway_error) => generation_gateway_error.kind(),
            Self::GeneratedToolCallNotParsable(_) => "generated_tool_call_not_parsable",
            Self::GeneratedToolCallRejected(_) => "generated_tool_call_rejected",
            Self::JsonSchemaStrictFlagFalse => "json_schema_strict_flag_false",
            Self::LogProbabilityTokenIdOutsideTokenByteTable(_) => {
                "log_probability_token_id_outside_token_byte_table"
            }
            Self::LogProbabilityTokenIdUnassigned { .. } => "log_probability_token_id_unassigned",
            Self::ModelNotServed { .. } => "model_not_served",
            Self::MultipleChoicesNotSupported { .. } => "multiple_choices_not_supported",
            Self::RequestBodyRejected(_) => "request_body_rejected",
            Self::RequestStorageNotSupported => "request_storage_not_supported",
            Self::ReasoningEffortWithThinkingDisabled => "reasoning_effort_with_thinking_disabled",
            Self::StopSequenceEmpty => "stop_sequence_empty",
            Self::StreamOptionsWithoutStream => "stream_options_without_stream",
            Self::GeneratedToolCallWithoutDeclaredTools => {
                "generated_tool_call_without_declared_tools"
            }
            Self::ThinkingEnabledWithReasoningEffortNone => {
                "thinking_enabled_with_reasoning_effort_none"
            }
            Self::TooManyStopSequences { .. } => "too_many_stop_sequences",
            Self::ToolChoiceUnknownTool { .. } => "tool_choice_unknown_tool",
            Self::ToolChoiceWithoutDeclaredTools => "tool_choice_without_declared_tools",
            Self::ToolCallsNotAnswered { .. } => "tool_calls_not_answered",
            Self::ToolDeclarationsRejected(_) => "tool_declarations_rejected",
            Self::ToolMessageAnswersAnotherToolCall { .. } => {
                "tool_message_answers_another_tool_call"
            }
            Self::ToolMessageWithoutAwaitedToolCall { .. } => {
                "tool_message_without_awaited_tool_call"
            }
            Self::TopLogprobsExceedsMaximum { .. } => "top_logprobs_exceeds_maximum",
            Self::TopLogprobsWithoutLogprobs { .. } => "top_logprobs_without_logprobs",
            Self::ToolsWithResponseFormat => "tools_with_response_format",
            Self::UnsupportedPenalty { .. } => "unsupported_penalty",
            Self::UnsupportedSamplingParameterValue { .. } => {
                "unsupported_sampling_parameter_value"
            }
        }
    }

    fn param(&self) -> Option<String> {
        match self {
            Self::AssistantMessageWithoutContentOrToolCalls { message_index } => {
                Some(format!("messages[{message_index}]"))
            }
            Self::ChatPromptNotEncodable(ChatPromptError::TextNotTokenizable {
                location, ..
            }) => location.request_param(),
            Self::CompletionPromptNotEncodable(_) => Some("prompt".to_owned()),
            Self::ConflictingAssistantReasoning { message_index } => {
                Some(format!("messages[{message_index}].reasoning_content"))
            }
            Self::ConflictingMaxTokenLimits { .. } => Some("max_tokens".to_owned()),
            Self::ReasoningEffortWithThinkingDisabled
            | Self::ThinkingEnabledWithReasoningEffortNone => Some("reasoning_effort".to_owned()),
            Self::ContentJsonSchemaNotCompilable(_) => Some("response_format".to_owned()),
            Self::EmptyMessageContentParts { message_index } => {
                Some(format!("messages[{message_index}].content"))
            }
            Self::MultipleChoicesNotSupported { .. } => Some("n".to_owned()),
            Self::RequestStorageNotSupported => Some("store".to_owned()),
            Self::StopSequenceEmpty | Self::TooManyStopSequences { .. } => Some("stop".to_owned()),
            Self::StreamOptionsWithoutStream => Some("stream_options".to_owned()),
            Self::ToolChoiceUnknownTool { .. } | Self::ToolChoiceWithoutDeclaredTools => {
                Some("tool_choice".to_owned())
            }
            Self::TopLogprobsExceedsMaximum { field_name, .. }
            | Self::UnsupportedPenalty { field_name, .. }
            | Self::UnsupportedSamplingParameterValue { field_name, .. } => {
                Some((*field_name).to_owned())
            }
            _ => None,
        }
    }

    fn status_code(&self) -> StatusCode {
        match self {
            Self::ChatOutputNotSplittable(_)
            | Self::ContentViolatesJsonSchema(_)
            | Self::ControlTokenInCompletion { .. }
            | Self::GeneratedToolCallRejected(_)
            | Self::GeneratedToolCallWithoutDeclaredTools => StatusCode::UNPROCESSABLE_ENTITY,
            Self::CreationTimeBeforeUnixEpoch(_)
            | Self::GeneratedToolCallNotParsable(_)
            | Self::LogProbabilityTokenIdOutsideTokenByteTable(_)
            | Self::LogProbabilityTokenIdUnassigned { .. } => StatusCode::INTERNAL_SERVER_ERROR,
            Self::Generation(generation_gateway_error) => generation_gateway_error.status_code(),
            Self::ModelNotServed { .. } => StatusCode::NOT_FOUND,
            Self::RequestBodyRejected(json_rejection) => match json_rejection.status() {
                StatusCode::PAYLOAD_TOO_LARGE => StatusCode::PAYLOAD_TOO_LARGE,
                StatusCode::UNSUPPORTED_MEDIA_TYPE => StatusCode::UNSUPPORTED_MEDIA_TYPE,
                _ => StatusCode::BAD_REQUEST,
            },
            Self::AssistantMessageWithoutContentOrToolCalls { .. }
            | Self::AssistantToolCallArgumentsNotAnObject
            | Self::AssistantToolCallArgumentsNotJson(_)
            | Self::ChatPromptNotEncodable(_)
            | Self::ChatPromptNotRenderable(_)
            | Self::CompletionPromptNotEncodable(_)
            | Self::ConflictingAssistantReasoning { .. }
            | Self::ConflictingMaxTokenLimits { .. }
            | Self::ContentJsonSchemaNotCompilable(_)
            | Self::EmptyMessageContentParts { .. }
            | Self::JsonSchemaStrictFlagFalse
            | Self::MultipleChoicesNotSupported { .. }
            | Self::ReasoningEffortWithThinkingDisabled
            | Self::RequestStorageNotSupported
            | Self::StopSequenceEmpty
            | Self::StreamOptionsWithoutStream
            | Self::ThinkingEnabledWithReasoningEffortNone
            | Self::TooManyStopSequences { .. }
            | Self::ToolCallsNotAnswered { .. }
            | Self::ToolChoiceUnknownTool { .. }
            | Self::ToolChoiceWithoutDeclaredTools
            | Self::ToolDeclarationsRejected(_)
            | Self::ToolMessageAnswersAnotherToolCall { .. }
            | Self::ToolMessageWithoutAwaitedToolCall { .. }
            | Self::TopLogprobsExceedsMaximum { .. }
            | Self::TopLogprobsWithoutLogprobs { .. }
            | Self::ToolsWithResponseFormat
            | Self::UnsupportedPenalty { .. }
            | Self::UnsupportedSamplingParameterValue { .. } => StatusCode::BAD_REQUEST,
        }
    }
}

impl<TBackend, TCompilerError, TConstraintError, TRendererError> IntoResponse
    for OpenAiApiError<TBackend, TCompilerError, TConstraintError, TRendererError>
where
    TBackend: Backend<Error: 'static>,
    Self: Error + 'static,
{
    fn into_response(self) -> Response {
        (self.status_code(), Json(self.error_body())).into_response()
    }
}

#[cfg(test)]
mod tests {
    use std::convert::Infallible;
    use std::time::SystemTime;
    use std::time::UNIX_EPOCH;

    use axum::http::StatusCode;
    use serde_json::json;

    use mist_backend_reference::reference_backend::ReferenceBackend;
    use mist_chat_output_splitter::chat_output_error::ChatOutputError;
    use mist_chat_prompt::chat_prompt_error::ChatPromptError;
    use mist_chat_prompt::chat_text_location::ChatTextLocation;
    use mist_token_byte_table::token_byte_table::TokenByteTable;
    use mist_tokenizer::tokenizer_error::TokenizerError;
    use mist_tool_call::tool_error::ToolError;
    use mist_tool_call_format_qwen_xml::qwen_xml_tool_call_error::QwenXmlToolCallError;

    use super::OpenAiApiError;

    type TinyOpenAiApiError = OpenAiApiError<ReferenceBackend, Infallible, Infallible, Infallible>;

    #[test]
    fn control_token_in_a_completion_is_unprocessable() {
        let error = TinyOpenAiApiError::ControlTokenInCompletion { token_id: 31 };

        assert_eq!(
            (error.kind(), error.status_code()),
            (
                "control_token_in_completion",
                StatusCode::UNPROCESSABLE_ENTITY
            )
        );
    }

    #[test]
    fn generated_tool_call_that_cannot_be_parsed_is_a_server_error() {
        let error = TinyOpenAiApiError::GeneratedToolCallNotParsable(
            QwenXmlToolCallError::UnknownCaptureName {
                name: "f9".to_owned(),
            },
        );

        assert_eq!(
            (error.kind(), error.status_code()),
            (
                "generated_tool_call_not_parsable",
                StatusCode::INTERNAL_SERVER_ERROR
            )
        );
    }

    #[test]
    fn generated_tool_call_its_tool_rejects_is_unprocessable() {
        let error = TinyOpenAiApiError::GeneratedToolCallRejected(ToolError::ToolDeclarationsEmpty);

        assert_eq!(
            (error.kind(), error.status_code()),
            (
                "generated_tool_call_rejected",
                StatusCode::UNPROCESSABLE_ENTITY
            )
        );
    }

    #[test]
    fn creation_time_before_the_unix_epoch_is_a_server_error() {
        let error = TinyOpenAiApiError::CreationTimeBeforeUnixEpoch(
            UNIX_EPOCH.duration_since(SystemTime::now()).unwrap_err(),
        );

        assert_eq!(
            (
                error.kind(),
                error.status_code(),
                error.error_body().pointer("/error/type").cloned()
            ),
            (
                "creation_time_before_unix_epoch",
                StatusCode::INTERNAL_SERVER_ERROR,
                Some(json!("server_error"))
            )
        );
    }

    #[test]
    fn attributed_chat_prompt_encoding_error_reports_request_param() {
        let error =
            TinyOpenAiApiError::ChatPromptNotEncodable(ChatPromptError::TextNotTokenizable {
                location: ChatTextLocation::MessageContent { message_index: 1 },
                source: TokenizerError::TextNotRepresentable {
                    text: "x".to_owned(),
                },
            });

        assert_eq!(
            (
                error.status_code(),
                error.error_body().pointer("/error/param").cloned(),
                error.error_body().pointer("/error/code").cloned(),
            ),
            (
                StatusCode::BAD_REQUEST,
                Some(json!("messages[1].content")),
                Some(json!("chat_prompt_not_encodable")),
            )
        );
    }

    #[test]
    fn log_probability_token_id_outside_the_token_byte_table_is_a_server_error() {
        let error = TinyOpenAiApiError::LogProbabilityTokenIdOutsideTokenByteTable(
            TokenByteTable {
                entries: Vec::new(),
            }
            .token_bytes(0)
            .unwrap_err(),
        );

        assert_eq!(
            (error.kind(), error.status_code()),
            (
                "log_probability_token_id_outside_token_byte_table",
                StatusCode::INTERNAL_SERVER_ERROR
            )
        );
    }

    #[test]
    fn unassigned_log_probability_token_id_is_a_server_error() {
        let error = TinyOpenAiApiError::LogProbabilityTokenIdUnassigned { token_id: 248_077 };

        assert_eq!(
            (error.kind(), error.status_code()),
            (
                "log_probability_token_id_unassigned",
                StatusCode::INTERNAL_SERVER_ERROR
            )
        );
    }

    #[test]
    fn chat_output_and_undeclared_tool_call_errors_are_unprocessable() {
        let splittable_error =
            TinyOpenAiApiError::ChatOutputNotSplittable(ChatOutputError::ControlTokenInContent {
                token_id: 256,
            });
        let undeclared_tool_error = TinyOpenAiApiError::GeneratedToolCallWithoutDeclaredTools;

        assert_eq!(
            [
                (splittable_error.kind(), splittable_error.status_code()),
                (
                    undeclared_tool_error.kind(),
                    undeclared_tool_error.status_code()
                ),
            ],
            [
                (
                    "chat_output_not_splittable",
                    StatusCode::UNPROCESSABLE_ENTITY
                ),
                (
                    "generated_tool_call_without_declared_tools",
                    StatusCode::UNPROCESSABLE_ENTITY
                ),
            ]
        );
    }
}
