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
use mist_chat_output::chat_output_error::ChatOutputError;
use mist_chat_prompt::chat_prompt_error::ChatPromptError;
use mist_error_chain_message::error_chain_message::error_chain_message;
use mist_generation_gateway::generation_gateway_error::GenerationGatewayError;
use mist_token_byte_table::token_byte_table_error::TokenByteTableError;
use mist_tool_call::tool_error::ToolError;
use mist_tool_call_format_qwen_xml::qwen_xml_tool_call_error::QwenXmlToolCallError;

use crate::sampling_parameter::SamplingParameter;

#[derive(Debug, Error)]
pub enum OpenAiApiError<
    TBackend: Backend<Error: 'static>,
    TCompilerError,
    TConstraintError,
    TRendererError,
> {
    #[error("an assistant message in the conversation has neither content nor tool calls")]
    AssistantMessageWithoutContentOrToolCalls,
    #[error("the arguments of a tool call in the conversation are JSON, but not an object")]
    AssistantToolCallArgumentsNotAnObject,
    #[error("the arguments of a tool call in the conversation are not JSON")]
    AssistantToolCallArgumentsNotJson(#[source] serde_json::Error),
    #[error("a chat output marker is not one token of the vocabulary")]
    ChatOutputMarkerNotInVocabulary(#[source] ChatPromptError),
    #[error("the generated chat output does not follow the chat format")]
    ChatOutputNotSplittable(#[source] ChatOutputError),
    #[error("the chat prompt cannot be encoded into tokens")]
    ChatPromptNotEncodable(#[source] ChatPromptError),
    #[error("the chat messages cannot be rendered into a prompt")]
    ChatPromptNotRenderable(#[source] TRendererError),
    #[error("the completion contains the control token {token_id}, which has no text")]
    ControlTokenInCompletion { token_id: u32 },
    #[error("the creation time is before the Unix epoch")]
    CreationTimeBeforeUnixEpoch(#[source] SystemTimeError),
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
    #[error("the model {requested_model} is not served; this server serves {served_model_id}")]
    ModelNotServed {
        requested_model: String,
        served_model_id: String,
    },
    #[error("the request body is not a valid request")]
    RequestBodyRejected(#[source] JsonRejection),
    #[error(
        "a response format cannot constrain output that starts with reasoning; disable thinking"
    )]
    ResponseFormatWithThinking,
    #[error("sampling with a positive temperature needs the {} parameter", parameter.request_field_name())]
    SamplingParameterMissing { parameter: SamplingParameter },
    #[error("greedy decoding with a zero temperature takes no {} parameter", parameter.request_field_name())]
    SamplingParameterWithGreedyDecoding { parameter: SamplingParameter },
    #[error("the model called a tool, but the request declares no tools")]
    GeneratedToolCallWithoutDeclaredTools,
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
    #[error("top_logprobs {top_count} needs logprobs set to true")]
    TopLogprobsWithoutLogprobs { top_count: usize },
    #[error("tools cannot be combined with a response format, because both constrain the output")]
    ToolsWithResponseFormat,
}

impl<TBackend, TCompilerError, TConstraintError, TRendererError>
    OpenAiApiError<TBackend, TCompilerError, TConstraintError, TRendererError>
where
    TBackend: Backend<Error: 'static>,
    Self: std::error::Error + 'static,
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
                "param": null,
                "code": self.kind(),
            }
        })
    }

    const fn kind(&self) -> &'static str {
        match self {
            Self::AssistantMessageWithoutContentOrToolCalls => {
                "assistant_message_without_content_or_tool_calls"
            }
            Self::AssistantToolCallArgumentsNotAnObject => {
                "assistant_tool_call_arguments_not_an_object"
            }
            Self::AssistantToolCallArgumentsNotJson(_) => "assistant_tool_call_arguments_not_json",
            Self::ChatOutputMarkerNotInVocabulary(_) => "chat_output_marker_not_in_vocabulary",
            Self::ChatOutputNotSplittable(_) => "chat_output_not_splittable",
            Self::ChatPromptNotEncodable(_) => "chat_prompt_not_encodable",
            Self::ChatPromptNotRenderable(_) => "chat_prompt_not_renderable",
            Self::ControlTokenInCompletion { .. } => "control_token_in_completion",
            Self::CreationTimeBeforeUnixEpoch(_) => "creation_time_before_unix_epoch",
            Self::Generation(generation_gateway_error) => generation_gateway_error.kind(),
            Self::GeneratedToolCallNotParsable(_) => "generated_tool_call_not_parsable",
            Self::GeneratedToolCallRejected(_) => "generated_tool_call_rejected",
            Self::JsonSchemaStrictFlagFalse => "json_schema_strict_flag_false",
            Self::LogProbabilityTokenIdOutsideTokenByteTable(_) => {
                "log_probability_token_id_outside_token_byte_table"
            }
            Self::ModelNotServed { .. } => "model_not_served",
            Self::RequestBodyRejected(_) => "request_body_rejected",
            Self::ResponseFormatWithThinking => "response_format_with_thinking",
            Self::SamplingParameterMissing { .. } => "sampling_parameter_missing",
            Self::SamplingParameterWithGreedyDecoding { .. } => {
                "sampling_parameter_with_greedy_decoding"
            }
            Self::GeneratedToolCallWithoutDeclaredTools => {
                "generated_tool_call_without_declared_tools"
            }
            Self::ToolCallsNotAnswered { .. } => "tool_calls_not_answered",
            Self::ToolDeclarationsRejected(_) => "tool_declarations_rejected",
            Self::ToolMessageAnswersAnotherToolCall { .. } => {
                "tool_message_answers_another_tool_call"
            }
            Self::ToolMessageWithoutAwaitedToolCall { .. } => {
                "tool_message_without_awaited_tool_call"
            }
            Self::TopLogprobsWithoutLogprobs { .. } => "top_logprobs_without_logprobs",
            Self::ToolsWithResponseFormat => "tools_with_response_format",
        }
    }

    const fn status_code(&self) -> StatusCode {
        match self {
            Self::ChatOutputNotSplittable(_)
            | Self::ControlTokenInCompletion { .. }
            | Self::GeneratedToolCallRejected(_)
            | Self::GeneratedToolCallWithoutDeclaredTools => StatusCode::UNPROCESSABLE_ENTITY,
            Self::ChatOutputMarkerNotInVocabulary(_)
            | Self::CreationTimeBeforeUnixEpoch(_)
            | Self::GeneratedToolCallNotParsable(_)
            | Self::LogProbabilityTokenIdOutsideTokenByteTable(_) => {
                StatusCode::INTERNAL_SERVER_ERROR
            }
            Self::Generation(generation_gateway_error) => generation_gateway_error.status_code(),
            Self::ModelNotServed { .. } => StatusCode::NOT_FOUND,
            Self::AssistantMessageWithoutContentOrToolCalls
            | Self::AssistantToolCallArgumentsNotAnObject
            | Self::AssistantToolCallArgumentsNotJson(_)
            | Self::ChatPromptNotEncodable(_)
            | Self::ChatPromptNotRenderable(_)
            | Self::JsonSchemaStrictFlagFalse
            | Self::RequestBodyRejected(_)
            | Self::ResponseFormatWithThinking
            | Self::SamplingParameterMissing { .. }
            | Self::SamplingParameterWithGreedyDecoding { .. }
            | Self::ToolCallsNotAnswered { .. }
            | Self::ToolDeclarationsRejected(_)
            | Self::ToolMessageAnswersAnotherToolCall { .. }
            | Self::ToolMessageWithoutAwaitedToolCall { .. }
            | Self::TopLogprobsWithoutLogprobs { .. }
            | Self::ToolsWithResponseFormat => StatusCode::BAD_REQUEST,
        }
    }
}

impl<TBackend, TCompilerError, TConstraintError, TRendererError> IntoResponse
    for OpenAiApiError<TBackend, TCompilerError, TConstraintError, TRendererError>
where
    TBackend: Backend<Error: 'static>,
    Self: std::error::Error + 'static,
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
    use mist_chat_prompt::chat_marker::ChatMarker;
    use mist_token_byte_table::token_byte_table::TokenByteTable;
    use mist_token_byte_table_tests::tiny_tokenizer_path::tiny_tokenizer_path;
    use mist_tokenizer::model_tokenizer::ModelTokenizer;
    use mist_tokenizer_document::tokenizer_document::TokenizerDocument;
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
    fn vocabulary_without_a_chat_output_marker_is_a_server_error() {
        let error = TinyOpenAiApiError::ChatOutputMarkerNotInVocabulary(
            ChatMarker::ToolResponseStart
                .token_id(
                    &ModelTokenizer::new(&TokenizerDocument::read(&tiny_tokenizer_path()).unwrap())
                        .unwrap(),
                )
                .unwrap_err(),
        );

        assert_eq!(
            (error.kind(), error.status_code()),
            (
                "chat_output_marker_not_in_vocabulary",
                StatusCode::INTERNAL_SERVER_ERROR
            )
        );
    }
}
