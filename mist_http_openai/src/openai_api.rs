use std::collections::BTreeSet;
use std::collections::VecDeque;
use std::future::Future;
use std::mem;
use std::slice;
use std::sync::Arc;
use std::time::Duration;
use std::time::SystemTime;
use std::time::UNIX_EPOCH;

use axum::Json;
use axum::Router;
use axum::extract::FromRequest;
use axum::extract::Request;
use axum::extract::State;
use axum::response::IntoResponse;
use axum::response::Response;
use axum::response::Sse;
use axum::response::sse::Event;
use axum::response::sse::KeepAlive;
use axum::routing::post;
use futures_util::stream;
use serde_json::Value;
use tokio::sync::mpsc;
use tokio::sync::mpsc::Sender;

use mist_backend::backend::Backend;
use mist_chat_output_splitter::chat_output_marker_token_ids::ChatOutputMarkerTokenIds;
use mist_chat_output_splitter::chat_output_piece::ChatOutputPiece;
use mist_chat_output_splitter::chat_output_section::ChatOutputSection;
use mist_chat_output_splitter::chat_output_splitter::ChatOutputSplitter;
use mist_chat_prompt::chat_marker_token_ids::ChatMarkerTokenIds;
use mist_chat_prompt::chat_message::ChatMessage;
use mist_chat_prompt::chat_prompt_renderer::ChatPromptRenderer;
use mist_chat_prompt::fixed_text_token_ids::FixedTextTokenIds;
use mist_chat_prompt::reasoning_effort_request::ReasoningEffortRequest;
use mist_chat_prompt::thinking_mode::ThinkingMode;
use mist_continuous_batching_engine::constants::MAX_TOP_LOG_PROBABILITY_COUNT;
use mist_continuous_batching_engine::finish_reason::FinishReason;
use mist_continuous_batching_engine::generated_token::GeneratedToken;
use mist_continuous_batching_engine::generated_token_log_probabilities::GeneratedTokenLogProbabilities;
use mist_continuous_batching_engine::generation_ending::GenerationEnding;
use mist_continuous_batching_engine::log_probability_request::LogProbabilityRequest;
use mist_generation_over_engine_client::completed_generation::CompletedGeneration;
use mist_generation_over_engine_client::decoded_output::DecodedOutput;
use mist_generation_over_engine_client::generation_gateway::GenerationGateway;
use mist_generation_over_engine_client::generation_specification::GenerationSpecification;
use mist_generation_over_engine_client::generation_stream::GenerationStream;
use mist_generation_over_engine_client::generation_stream_ending::GenerationStreamEnding;
use mist_generation_over_engine_client::output_format::OutputFormat;
use mist_generation_over_engine_client::streamed_token::StreamedToken;
use mist_incremental_text_decoder::decoded_token::DecodedToken;
use mist_token_byte_table::token_bytes::TokenBytes;
use mist_token_constraint::grammar_capture::GrammarCapture;
use mist_token_constraint::output_grammar::OutputGrammar;
use mist_token_constraint::token_constraint::TokenConstraint;
use mist_token_constraint::token_constraint_compiler::TokenConstraintCompiler;
use mist_token_sampler::token_log_probability::TokenLogProbability;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tool_call::generated_tool_call::GeneratedToolCall;
use mist_tool_call::tool_call::ToolCall;
use mist_tool_call::tool_declaration::ToolDeclaration;
use mist_tool_call::tool_error::ToolError;
use mist_tool_call::validated_tool::ValidatedTool;
use mist_tool_call::validated_tool_declarations::ValidatedToolDeclarations;
use mist_tool_call_format_qwen_xml::qwen_xml_tool_call_format::QwenXmlToolCallFormat;

use crate::chat_control_token_mask::ChatControlTokenMask;
use crate::chat_token_restrictions::ChatTokenRestrictions;
use crate::declared_tools::DeclaredTools;
use crate::openai_api_error::OpenAiApiError;
use crate::openai_assistant_message::OpenAiAssistantMessage;
use crate::openai_assistant_role::OpenAiAssistantRole;
use crate::openai_chat_choice::OpenAiChatChoice;
use crate::openai_chat_chunk_choice::OpenAiChatChunkChoice;
use crate::openai_chat_completion::OpenAiChatCompletion;
use crate::openai_chat_completion_chunk::OpenAiChatCompletionChunk;
use crate::openai_chat_completion_request::OpenAiChatCompletionRequest;
use crate::openai_chat_delta::OpenAiChatDelta;
use crate::openai_chat_log_probabilities::OpenAiChatLogProbabilities;
use crate::openai_chat_message::OpenAiChatMessage;
use crate::openai_chat_token_log_probability::OpenAiChatTokenLogProbability;
use crate::openai_completion::OpenAiCompletion;
use crate::openai_completion_choice::OpenAiCompletionChoice;
use crate::openai_completion_chunk::OpenAiCompletionChunk;
use crate::openai_completion_log_probabilities::OpenAiCompletionLogProbabilities;
use crate::openai_completion_request::OpenAiCompletionRequest;
use crate::openai_finish_reason::OpenAiFinishReason;
use crate::openai_function_call::OpenAiFunctionCall;
use crate::openai_json_schema_format::OpenAiJsonSchemaFormat;
use crate::openai_message_content::OpenAiMessageContent;
use crate::openai_object::OpenAiObject;
use crate::openai_reasoning_effort::OpenAiReasoningEffort;
use crate::openai_response_format::OpenAiResponseFormat;
use crate::openai_sampling::OpenAiSampling;
use crate::openai_stream_options::OpenAiStreamOptions;
use crate::openai_stream_usage::OpenAiStreamUsage;
use crate::openai_text_content_part::OpenAiTextContentPart;
use crate::openai_thinking::OpenAiThinking;
use crate::openai_token_log_probability::OpenAiTokenLogProbability;
use crate::openai_token_usage::OpenAiTokenUsage;
use crate::openai_tool::OpenAiTool;
use crate::openai_tool_call::OpenAiToolCall;
use crate::openai_tool_call_delta::OpenAiToolCallDelta;
use crate::prepared_chat::PreparedChat;
use crate::split_chat_output::SplitChatOutput;
use crate::stream_metadata::StreamMetadata;
use crate::tool_call_stream::ToolCallStream;
use crate::tool_call_turn::ToolCallTurn;
use crate::tool_calling::ToolCalling;

const SSE_EVENT_CHANNEL_CAPACITY: usize = 64;

type ApiError<TBackend, TCompiler, TRenderer> = OpenAiApiError<
    TBackend,
    <TCompiler as TokenConstraintCompiler>::Error,
    <<TCompiler as TokenConstraintCompiler>::TokenConstraint as TokenConstraint>::Error,
    <TRenderer as ChatPromptRenderer>::Error,
>;

type ConstraintError<TCompiler> =
    <<TCompiler as TokenConstraintCompiler>::TokenConstraint as TokenConstraint>::Error;

type EventSender = Sender<Result<Event, axum::Error>>;

pub struct OpenAiApi<
    TBackend: Backend<Error: 'static>,
    TCompiler: TokenConstraintCompiler,
    TRenderer: ChatPromptRenderer,
> {
    pub generation_gateway: Arc<GenerationGateway<TBackend, TCompiler>>,
    pub served_model_id: String,
    pub end_of_generation_token_ids: BTreeSet<u32>,
    pub chat_prompt_renderer: TRenderer,
    pub model_tokenizer: ModelTokenizer,
    pub chat_marker_token_ids: ChatMarkerTokenIds,
    pub fixed_text_token_ids: FixedTextTokenIds,
    pub chat_output_marker_token_ids: ChatOutputMarkerTokenIds,
    pub chat_control_token_mask: ChatControlTokenMask,
}

impl<TBackend, TCompiler, TRenderer> OpenAiApi<TBackend, TCompiler, TRenderer>
where
    TBackend: Backend<Error: Send + Sync + 'static> + Send + Sync + 'static,
    TCompiler: TokenConstraintCompiler<
            TokenConstraint: Send + Sync + 'static,
            Error: Send + Sync + 'static,
        > + Send
        + Sync
        + 'static,
    ConstraintError<TCompiler>: Send + Sync + 'static,
    TRenderer: ChatPromptRenderer<Error: Send + Sync + 'static> + Send + Sync + 'static,
{
    pub fn into_router(self) -> Router {
        Router::new()
            .route("/v1/chat/completions", post(Self::chat_completions))
            .route("/v1/completions", post(Self::completions))
            .with_state(Arc::new(self))
    }

    const fn bounded_top_logprobs(
        field_name: &'static str,
        top_count: usize,
    ) -> Result<usize, ApiError<TBackend, TCompiler, TRenderer>> {
        if top_count > MAX_TOP_LOG_PROBABILITY_COUNT {
            Err(OpenAiApiError::TopLogprobsExceedsMaximum {
                field_name,
                requested: top_count,
                maximum: MAX_TOP_LOG_PROBABILITY_COUNT,
            })
        } else {
            Ok(top_count)
        }
    }

    fn chat_chunk(
        &self,
        chat_completion_id: &str,
        created: u64,
        choice: OpenAiChatChunkChoice,
        include_stream_usage: bool,
    ) -> OpenAiChatCompletionChunk {
        OpenAiChatCompletionChunk {
            id: chat_completion_id.to_owned(),
            object: OpenAiObject::ChatCompletionChunk,
            created,
            model: self.served_model_id.clone(),
            choices: vec![choice],
            usage: OpenAiStreamUsage::for_intermediate_chunk(include_stream_usage),
        }
    }

    fn chat_chunk_choice(
        &self,
        chat_output_piece: ChatOutputPiece,
        generated_token: &GeneratedToken,
        log_probability_request: LogProbabilityRequest,
        tool_call_stream: &mut ToolCallStream,
        generation_id_text: &str,
    ) -> Result<Option<OpenAiChatChunkChoice>, ApiError<TBackend, TCompiler, TRenderer>> {
        match chat_output_piece {
            ChatOutputPiece::Content { text } => self
                .chat_log_probabilities(log_probability_request, slice::from_ref(generated_token))
                .map(|logprobs| {
                    Some(OpenAiChatChunkChoice {
                        index: 0,
                        delta: OpenAiChatDelta {
                            content: Some(text),
                            ..OpenAiChatDelta::default()
                        },
                        logprobs,
                        finish_reason: None,
                    })
                }),
            ChatOutputPiece::Reasoning { text } => Ok(Some(OpenAiChatChunkChoice {
                index: 0,
                delta: OpenAiChatDelta {
                    reasoning_content: Some(text),
                    ..OpenAiChatDelta::default()
                },
                logprobs: None,
                finish_reason: None,
            })),
            ChatOutputPiece::ToolCallEnd => {
                Self::streamed_tool_call_deltas(tool_call_stream, generation_id_text).map(
                    |tool_call_deltas| {
                        Some(OpenAiChatChunkChoice {
                            index: 0,
                            delta: OpenAiChatDelta {
                                tool_calls: tool_call_deltas,
                                ..OpenAiChatDelta::default()
                            },
                            logprobs: None,
                            finish_reason: None,
                        })
                    },
                )
            }
            ChatOutputPiece::ReasoningEnd
            | ChatOutputPiece::ToolCallStart
            | ChatOutputPiece::ToolCallText { .. } => Ok(None),
        }
    }

    async fn chat_completions(
        State(openai_api): State<Arc<Self>>,
        request: Request,
    ) -> Result<Response, ApiError<TBackend, TCompiler, TRenderer>> {
        let Json(chat_completion_request) =
            Json::<OpenAiChatCompletionRequest>::from_request(request, &())
                .await
                .map_err(OpenAiApiError::RequestBodyRejected)?;
        let stream = chat_completion_request.stream;
        let prepared_chat = openai_api.prepare_chat(chat_completion_request)?;

        if stream == Some(true) {
            Self::streamed_chat_completion(openai_api, prepared_chat).await
        } else {
            openai_api.whole_chat_completion(prepared_chat).await
        }
    }

    async fn chat_events(
        &self,
        mut generation_stream: GenerationStream<ConstraintError<TCompiler>>,
        mut chat_output_splitter: ChatOutputSplitter,
        mut tool_call_stream: ToolCallStream,
        metadata: StreamMetadata,
        event_sender: &EventSender,
    ) -> Result<(), ApiError<TBackend, TCompiler, TRenderer>> {
        let generation_id_text = generation_stream
            .generation_receiver
            .generation_id
            .arrival_index
            .to_string();
        let chat_completion_id = format!("chatcmpl-{generation_id_text}");
        let mut emitted_token_count = 0_usize;

        let _: Result<(), _> = event_sender
            .send(Event::default().json_data(self.chat_chunk(
                &chat_completion_id,
                metadata.created_unix_seconds,
                OpenAiChatChunkChoice {
                    index: 0,
                    delta: OpenAiChatDelta {
                        role: Some(OpenAiAssistantRole::Assistant),
                        ..OpenAiChatDelta::default()
                    },
                    logprobs: None,
                    finish_reason: None,
                },
                metadata.include_usage,
            )))
            .await;

        while let Some(streamed_token) = generation_stream
            .next_token::<TBackend, TCompiler::Error>()
            .await
        {
            emitted_token_count = emitted_token_count.saturating_add(1);
            let chunk_choice = streamed_token
                .map_err(OpenAiApiError::Generation)
                .and_then(
                    |StreamedToken {
                         generated_token,
                         decoded_token,
                         completed_grammar_captures,
                     }| {
                        tool_call_stream.accept_grammar_captures(completed_grammar_captures);

                        chat_output_splitter
                            .push(decoded_token)
                            .map_err(OpenAiApiError::ChatOutputNotSplittable)
                            .and_then(|chat_output_piece| {
                                self.chat_chunk_choice(
                                    chat_output_piece,
                                    &generated_token,
                                    metadata.log_probability_request,
                                    &mut tool_call_stream,
                                    &generation_id_text,
                                )
                            })
                    },
                )?;

            if let Some(chunk_choice) = chunk_choice {
                let _: Result<(), _> = event_sender
                    .send(Event::default().json_data(self.chat_chunk(
                        &chat_completion_id,
                        metadata.created_unix_seconds,
                        chunk_choice,
                        metadata.include_usage,
                    )))
                    .await;
            }
        }

        let GenerationStreamEnding {
            ending,
            trailing_text,
        } = generation_stream
            .into_ending()
            .await
            .map_err(OpenAiApiError::Generation)?;

        if let Some(trailing_delta) =
            Self::trailing_chat_delta(chat_output_splitter.section, trailing_text)
        {
            let _: Result<(), _> = event_sender
                .send(Event::default().json_data(self.chat_chunk(
                    &chat_completion_id,
                    metadata.created_unix_seconds,
                    OpenAiChatChunkChoice {
                        index: 0,
                        delta: trailing_delta,
                        logprobs: None,
                        finish_reason: None,
                    },
                    metadata.include_usage,
                )))
                .await;
        }

        self.send_chat_ending_chunks(
            chat_completion_id,
            metadata,
            &tool_call_stream,
            emitted_token_count,
            &ending,
            event_sender,
        )
        .await;

        Ok(())
    }

    fn chat_finish_reason(
        finish_reason: FinishReason,
        tool_call_count: usize,
    ) -> OpenAiFinishReason {
        if tool_call_count > 0 && finish_reason == FinishReason::StopTokenGenerated {
            OpenAiFinishReason::ToolCalls
        } else {
            finish_reason.into()
        }
    }

    fn chat_log_probabilities(
        &self,
        log_probability_request: LogProbabilityRequest,
        content_tokens: &[GeneratedToken],
    ) -> Result<Option<OpenAiChatLogProbabilities>, ApiError<TBackend, TCompiler, TRenderer>> {
        content_tokens
            .iter()
            .filter_map(
                |GeneratedToken {
                     log_probabilities, ..
                 }| match log_probabilities {
                    GeneratedTokenLogProbabilities::Included { sampled, top } => {
                        Some(self.chat_token_log_probability(*sampled, top))
                    }
                    GeneratedTokenLogProbabilities::Omitted => None,
                },
            )
            .collect::<Result<Vec<OpenAiChatTokenLogProbability>, ApiError<TBackend, TCompiler, TRenderer>>>()
            .map(|content| match log_probability_request {
                LogProbabilityRequest::Included { .. } => {
                    Some(OpenAiChatLogProbabilities { content })
                }
                LogProbabilityRequest::Omitted => None,
            })
    }

    fn chat_log_probability_request(
        logprobs: Option<bool>,
        top_logprobs: Option<usize>,
    ) -> Result<LogProbabilityRequest, ApiError<TBackend, TCompiler, TRenderer>> {
        if logprobs == Some(true) {
            Self::bounded_top_logprobs("top_logprobs", top_logprobs.unwrap_or_default())
                .map(|top_count| LogProbabilityRequest::Included { top_count })
        } else {
            top_logprobs.map_or(Ok(LogProbabilityRequest::Omitted), |top_count| {
                Err(OpenAiApiError::TopLogprobsWithoutLogprobs { top_count })
            })
        }
    }

    fn chat_message(
        message_index: usize,
        openai_chat_message: OpenAiChatMessage,
    ) -> Result<ChatMessage, ApiError<TBackend, TCompiler, TRenderer>> {
        match openai_chat_message {
            OpenAiChatMessage::Assistant {
                content,
                reasoning_content,
                tool_calls,
            } => {
                let tool_calls = tool_calls.unwrap_or_default();

                if content.is_none() && tool_calls.is_empty() {
                    return Err(OpenAiApiError::AssistantMessageWithoutContentOrToolCalls {
                        message_index,
                    });
                }

                let text_content = match content {
                    Some(OpenAiMessageContent::Parts(parts))
                        if parts.is_empty() && !tool_calls.is_empty() =>
                    {
                        String::new()
                    }
                    Some(message_content) => {
                        Self::chat_message_content_text(message_index, message_content)?
                    }
                    None => String::new(),
                };

                tool_calls
                    .into_iter()
                    .map(Self::conversation_tool_call)
                    .collect::<Result<Vec<ToolCall>, ApiError<TBackend, TCompiler, TRenderer>>>()
                    .map(|tool_calls| ChatMessage::Assistant {
                        content: text_content,
                        reasoning: reasoning_content.unwrap_or_default(),
                        tool_calls,
                    })
            }
            OpenAiChatMessage::System { content } => {
                Self::chat_message_content_text(message_index, content)
                    .map(|content| ChatMessage::System { content })
            }
            OpenAiChatMessage::Tool {
                content,
                tool_call_id: _,
            } => Self::chat_message_content_text(message_index, content)
                .map(|content| ChatMessage::ToolResponse { content }),
            OpenAiChatMessage::User { content } => {
                Self::chat_message_content_text(message_index, content)
                    .map(|content| ChatMessage::User { content })
            }
        }
    }

    fn chat_message_content_text(
        message_index: usize,
        content: OpenAiMessageContent,
    ) -> Result<String, ApiError<TBackend, TCompiler, TRenderer>> {
        match content {
            OpenAiMessageContent::Text(text) => Ok(text),
            OpenAiMessageContent::Parts(parts) if parts.is_empty() => {
                Err(OpenAiApiError::EmptyMessageContentParts { message_index })
            }
            OpenAiMessageContent::Parts(parts) => Ok(parts
                .into_iter()
                .map(|OpenAiTextContentPart::Text { text }| text)
                .collect()),
        }
    }

    fn chat_token_log_probability(
        &self,
        sampled: TokenLogProbability,
        top: &[TokenLogProbability],
    ) -> Result<OpenAiChatTokenLogProbability, ApiError<TBackend, TCompiler, TRenderer>> {
        self.token_log_probability(sampled).and_then(|sampled| {
            top.iter()
                .map(|top_token| self.token_log_probability(*top_token))
                .collect::<Result<Vec<OpenAiTokenLogProbability>, ApiError<TBackend, TCompiler, TRenderer>>>()
                .map(|top_logprobs| OpenAiChatTokenLogProbability {
                    sampled,
                    top_logprobs,
                })
        })
    }

    fn completion_chunk(
        &self,
        completion_id: &str,
        created: u64,
        choice: OpenAiCompletionChoice,
        include_stream_usage: bool,
    ) -> OpenAiCompletionChunk {
        OpenAiCompletionChunk {
            id: completion_id.to_owned(),
            object: OpenAiObject::TextCompletion,
            created,
            model: self.served_model_id.clone(),
            choices: vec![choice],
            usage: OpenAiStreamUsage::for_intermediate_chunk(include_stream_usage),
        }
    }

    async fn completion_events(
        &self,
        mut generation_stream: GenerationStream<ConstraintError<TCompiler>>,
        StreamMetadata {
            created_unix_seconds,
            log_probability_request,
            prompt_token_count,
            include_usage,
        }: StreamMetadata,
        event_sender: &EventSender,
    ) -> Result<(), ApiError<TBackend, TCompiler, TRenderer>> {
        let completion_id = format!(
            "cmpl-{}",
            generation_stream
                .generation_receiver
                .generation_id
                .arrival_index
        );
        let mut text_offset = 0;
        let mut emitted_token_count = 0_usize;

        while let Some(streamed_token) = generation_stream
            .next_token::<TBackend, TCompiler::Error>()
            .await
        {
            emitted_token_count = emitted_token_count.saturating_add(1);
            let completion_chunk = streamed_token
                .map_err(OpenAiApiError::Generation)
                .and_then(
                    |StreamedToken {
                         generated_token,
                         decoded_token,
                         ..
                     }| {
                        Self::completion_text_piece(decoded_token).map(|text_piece| {
                            let logprobs = OpenAiCompletionLogProbabilities::if_requested(
                                log_probability_request,
                                slice::from_ref(&generated_token),
                                slice::from_ref(&text_piece),
                                text_offset,
                            );

                            text_offset = text_offset.saturating_add(text_piece.chars().count());

                            self.completion_chunk(
                                &completion_id,
                                created_unix_seconds,
                                OpenAiCompletionChoice {
                                    index: 0,
                                    text: text_piece,
                                    logprobs,
                                    finish_reason: None,
                                },
                                include_usage,
                            )
                        })
                    },
                )?;

            let _: Result<(), _> = event_sender
                .send(Event::default().json_data(completion_chunk))
                .await;
        }

        let GenerationStreamEnding {
            ending,
            trailing_text,
        } = generation_stream
            .into_ending()
            .await
            .map_err(OpenAiApiError::Generation)?;

        let _: Result<(), _> = event_sender
            .send(Event::default().json_data(self.completion_chunk(
                &completion_id,
                created_unix_seconds,
                OpenAiCompletionChoice {
                    index: 0,
                    text: trailing_text.unwrap_or_default(),
                    logprobs: None,
                    finish_reason: Some(ending.finish_reason().into()),
                },
                include_usage,
            )))
            .await;

        if include_usage {
            let usage = Self::stream_token_usage(prompt_token_count, emitted_token_count, &ending);

            let _: Result<(), _> = event_sender
                .send(Event::default().json_data(OpenAiCompletionChunk {
                    id: completion_id,
                    object: OpenAiObject::TextCompletion,
                    created: created_unix_seconds,
                    model: self.served_model_id.clone(),
                    choices: Vec::new(),
                    usage: OpenAiStreamUsage::Reported(usage),
                }))
                .await;
        }

        Ok(())
    }

    fn completion_text_piece(
        decoded_token: DecodedToken,
    ) -> Result<String, ApiError<TBackend, TCompiler, TRenderer>> {
        match decoded_token {
            DecodedToken::Control { token_id } => {
                Err(OpenAiApiError::ControlTokenInCompletion { token_id })
            }
            DecodedToken::Text { completed_text } => Ok(completed_text),
        }
    }

    async fn completions(
        State(openai_api): State<Arc<Self>>,
        request: Request,
    ) -> Result<Response, ApiError<TBackend, TCompiler, TRenderer>> {
        let Json(OpenAiCompletionRequest {
            model,
            prompt,
            max_tokens,
            temperature,
            top_p,
            top_k,
            seed,
            stream,
            stream_options,
            logprobs,
        }) = Json::<OpenAiCompletionRequest>::from_request(request, &())
            .await
            .map_err(OpenAiApiError::RequestBodyRejected)?;
        openai_api.ensure_served_model(model)?;
        let include_stream_usage = Self::include_stream_usage(stream, stream_options)?;

        let specification = GenerationSpecification {
            prompt_token_ids: prompt,
            max_generated_token_count: max_tokens,
            stop_token_ids: openai_api.end_of_generation_token_ids.clone(),
            disallowed_token_ids: Arc::default(),
            single_use_token_ids: BTreeSet::new(),
            token_sampling: OpenAiSampling {
                temperature,
                top_p,
                top_k,
                seed,
            }
            .token_sampling()?,
            output_format: OutputFormat::Unconstrained,
            log_probability_request: logprobs.map_or(
                Ok(LogProbabilityRequest::Omitted),
                |top_count| {
                    Self::bounded_top_logprobs("logprobs", top_count)
                        .map(|top_count| LogProbabilityRequest::Included { top_count })
                },
            )?,
        };

        if stream == Some(true) {
            Self::streamed_completion(openai_api, specification, include_stream_usage).await
        } else {
            openai_api.whole_completion(specification).await
        }
    }

    fn conversation_tool_call(
        OpenAiToolCall::Function {
            id: _,
            function: OpenAiFunctionCall { name, arguments },
        }: OpenAiToolCall,
    ) -> Result<ToolCall, ApiError<TBackend, TCompiler, TRenderer>> {
        serde_json::from_str::<Value>(&arguments)
            .map_err(OpenAiApiError::AssistantToolCallArgumentsNotJson)
            .and_then(|arguments| match arguments {
                Value::Object(arguments) => Ok(ToolCall { name, arguments }),
                Value::Array(_)
                | Value::Bool(_)
                | Value::Null
                | Value::Number(_)
                | Value::String(_) => Err(OpenAiApiError::AssistantToolCallArgumentsNotAnObject),
            })
    }

    fn creation_time() -> Result<u64, ApiError<TBackend, TCompiler, TRenderer>> {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|since_epoch| since_epoch.as_secs())
            .map_err(OpenAiApiError::CreationTimeBeforeUnixEpoch)
    }

    fn ensure_served_model(
        &self,
        requested_model: String,
    ) -> Result<(), ApiError<TBackend, TCompiler, TRenderer>> {
        if requested_model == self.served_model_id {
            Ok(())
        } else {
            Err(OpenAiApiError::ModelNotServed {
                requested_model,
                served_model_id: self.served_model_id.clone(),
            })
        }
    }

    fn ensure_tool_calls_answered(
        awaited_tool_call_ids: &VecDeque<&str>,
    ) -> Result<(), ApiError<TBackend, TCompiler, TRenderer>> {
        if awaited_tool_call_ids.is_empty() {
            Ok(())
        } else {
            Err(OpenAiApiError::ToolCallsNotAnswered {
                tool_call_ids: awaited_tool_call_ids
                    .iter()
                    .map(|&tool_call_id| tool_call_id.to_owned())
                    .collect(),
            })
        }
    }

    fn ensure_tool_calls_answered_in_order(
        turns: &[ToolCallTurn],
    ) -> Result<(), ApiError<TBackend, TCompiler, TRenderer>> {
        turns
            .iter()
            .try_fold(
                VecDeque::new(),
                |mut awaited_tool_call_ids: VecDeque<&str>, turn| match turn {
                    ToolCallTurn::Tool { tool_call_id } => {
                        match awaited_tool_call_ids.pop_front() {
                            Some(awaited_tool_call_id) if awaited_tool_call_id == tool_call_id => {
                                Ok(awaited_tool_call_ids)
                            }
                            Some(awaited_tool_call_id) => {
                                Err(OpenAiApiError::ToolMessageAnswersAnotherToolCall {
                                    tool_call_id: tool_call_id.clone(),
                                    awaited_tool_call_id: awaited_tool_call_id.to_owned(),
                                })
                            }
                            None => Err(OpenAiApiError::ToolMessageWithoutAwaitedToolCall {
                                tool_call_id: tool_call_id.clone(),
                            }),
                        }
                    }
                    ToolCallTurn::Assistant { tool_call_ids } => {
                        Self::ensure_tool_calls_answered(&awaited_tool_call_ids)
                            .map(|()| tool_call_ids.iter().map(String::as_str).collect())
                    }
                    ToolCallTurn::Other => Self::ensure_tool_calls_answered(&awaited_tool_call_ids)
                        .map(|()| VecDeque::new()),
                },
            )
            .and_then(|awaited_tool_call_ids| {
                Self::ensure_tool_calls_answered(&awaited_tool_call_ids)
            })
    }

    fn event_stream<TEvents>(produce_events: impl FnOnce(EventSender) -> TEvents) -> Response
    where
        TEvents:
            Future<Output = Result<(), ApiError<TBackend, TCompiler, TRenderer>>> + Send + 'static,
    {
        let (event_sender, mut event_receiver) = mpsc::channel(SSE_EVENT_CHANNEL_CAPACITY);
        let events = produce_events(event_sender.clone());

        tokio::spawn(async move {
            tokio::select! {
                () = event_sender.closed() => {}
                outcome = events => {
                    let final_event = match outcome {
                        Ok(()) => Ok(Event::default().data("[DONE]")),
                        Err(openai_api_error) => Event::default().json_data(openai_api_error.error_body()),
                    };

                    let _: Result<(), _> = event_sender.send(final_event).await;
                }
            }
        });

        Sse::new(stream::poll_fn(move |context| {
            event_receiver.poll_recv(context)
        }))
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response()
    }

    fn format_token_log_probability(
        token_bytes: &TokenBytes,
        token_id: u32,
        log_probability: f64,
    ) -> Result<OpenAiTokenLogProbability, ApiError<TBackend, TCompiler, TRenderer>> {
        match token_bytes {
            TokenBytes::Control { content } => Ok(OpenAiTokenLogProbability {
                token: content.clone(),
                logprob: log_probability,
                bytes: content.as_bytes().to_vec(),
            }),
            TokenBytes::Text { bytes, lossy_text } => Ok(OpenAiTokenLogProbability {
                token: lossy_text.clone(),
                logprob: log_probability,
                bytes: bytes.clone(),
            }),
            TokenBytes::Unassigned => {
                Err(OpenAiApiError::LogProbabilityTokenIdUnassigned { token_id })
            }
        }
    }

    fn include_stream_usage(
        stream: Option<bool>,
        stream_options: Option<OpenAiStreamOptions>,
    ) -> Result<bool, ApiError<TBackend, TCompiler, TRenderer>> {
        match (stream, stream_options) {
            (Some(true), Some(OpenAiStreamOptions { include_usage })) => {
                Ok(include_usage.unwrap_or(false))
            }
            (Some(true | false) | None, None) => Ok(false),
            (Some(false) | None, Some(_)) => Err(OpenAiApiError::StreamOptionsWithoutStream),
        }
    }

    fn openai_tool_call(
        ToolCall { name, arguments }: ToolCall,
        generation_id_text: &str,
        index: usize,
    ) -> OpenAiToolCall {
        OpenAiToolCall::Function {
            id: format!("call_{generation_id_text}_{index}"),
            function: OpenAiFunctionCall {
                name,
                arguments: Value::Object(arguments).to_string(),
            },
        }
    }

    fn output_format(
        response_format: Option<OpenAiResponseFormat>,
        thinking_mode: ThinkingMode,
    ) -> Result<OutputFormat, ApiError<TBackend, TCompiler, TRenderer>> {
        match response_format {
            None | Some(OpenAiResponseFormat::Text) => Ok(OutputFormat::Unconstrained),
            Some(OpenAiResponseFormat::JsonObject) => {
                Self::structured_output_format_without_thinking(
                    OutputFormat::JsonObject,
                    thinking_mode,
                )
            }
            Some(OpenAiResponseFormat::JsonSchema {
                json_schema:
                    OpenAiJsonSchemaFormat {
                        schema,
                        strict: true,
                        ..
                    },
            }) => Self::structured_output_format_without_thinking(
                OutputFormat::Constrained {
                    output_grammar: OutputGrammar::JsonSchema { schema },
                },
                thinking_mode,
            ),
            Some(OpenAiResponseFormat::JsonSchema {
                json_schema: OpenAiJsonSchemaFormat { strict: false, .. },
            }) => Err(OpenAiApiError::JsonSchemaStrictFlagFalse),
        }
    }

    fn parsed_tool_calls(
        DeclaredTools {
            tool_call_format, ..
        }: &DeclaredTools,
        grammar_captures: &[GrammarCapture],
    ) -> Result<Vec<ToolCall>, ApiError<TBackend, TCompiler, TRenderer>> {
        tool_call_format
            .tool_calls(grammar_captures)
            .map_err(OpenAiApiError::GeneratedToolCallNotParsable)
            .and_then(|generated_tool_calls| {
                generated_tool_calls
                    .into_iter()
                    .map(GeneratedToolCall::validate)
                    .collect::<Result<Vec<ToolCall>, ToolError>>()
                    .map_err(OpenAiApiError::GeneratedToolCallRejected)
            })
    }

    fn prepare_chat(
        &self,
        OpenAiChatCompletionRequest {
            model,
            messages,
            max_completion_tokens,
            temperature,
            top_p,
            top_k,
            seed,
            stream,
            stream_options,
            logprobs,
            top_logprobs,
            response_format,
            thinking,
            reasoning_effort,
            tools,
        }: OpenAiChatCompletionRequest,
    ) -> Result<PreparedChat, ApiError<TBackend, TCompiler, TRenderer>> {
        self.ensure_served_model(model)?;
        let include_stream_usage = Self::include_stream_usage(stream, stream_options)?;

        let thinking_mode = Self::thinking_mode(thinking, reasoning_effort)?;
        let token_sampling = OpenAiSampling {
            temperature,
            top_p,
            top_k,
            seed,
        }
        .token_sampling()?;
        let log_probability_request = Self::chat_log_probability_request(logprobs, top_logprobs)?;
        let tool_calling = Self::tool_calling(tools, thinking_mode)?;
        let output_format = match &tool_calling {
            ToolCalling::Disabled => Self::output_format(response_format, thinking_mode)?,
            ToolCalling::Enabled {
                declared_tools:
                    DeclaredTools {
                        tool_call_format, ..
                    },
            } => Self::tool_calling_output_format(response_format.as_ref(), tool_call_format)?,
        };
        let tool_call_turns: Vec<ToolCallTurn> =
            messages.iter().map(ToolCallTurn::from_message).collect();
        let chat_messages = messages
            .into_iter()
            .enumerate()
            .map(|(message_index, message)| Self::chat_message(message_index, message))
            .collect::<Result<Vec<ChatMessage>, ApiError<TBackend, TCompiler, TRenderer>>>()?;

        Self::ensure_tool_calls_answered_in_order(&tool_call_turns)?;
        let tool_declarations: Vec<ToolDeclaration> = match &tool_calling {
            ToolCalling::Disabled => Vec::new(),
            ToolCalling::Enabled {
                declared_tools:
                    DeclaredTools {
                        validated_tool_declarations,
                        ..
                    },
            } => validated_tool_declarations
                .tools()
                .iter()
                .map(|ValidatedTool { declaration, .. }| declaration.clone())
                .collect(),
        };
        let prompt_token_ids = self
            .chat_prompt_renderer
            .render_with_generation_prompt(&chat_messages, &tool_declarations, thinking_mode)
            .map_err(OpenAiApiError::ChatPromptNotRenderable)?
            .encode(
                &self.model_tokenizer,
                &self.chat_marker_token_ids,
                &self.fixed_text_token_ids,
            )
            .map_err(OpenAiApiError::ChatPromptNotEncodable)?;

        let ChatTokenRestrictions {
            disallowed_token_ids,
            single_use_token_ids,
        } = if matches!(output_format, OutputFormat::Unconstrained) {
            self.chat_control_token_mask
                .for_unconstrained_chat(thinking_mode)
        } else {
            ChatTokenRestrictions::default()
        };

        Ok(PreparedChat {
            specification: GenerationSpecification {
                prompt_token_ids,
                max_generated_token_count: max_completion_tokens,
                stop_token_ids: self.end_of_generation_token_ids.clone(),
                disallowed_token_ids,
                single_use_token_ids,
                token_sampling,
                output_format,
                log_probability_request,
            },
            thinking_mode,
            chat_output_splitter: ChatOutputSplitter::new(
                thinking_mode,
                self.chat_output_marker_token_ids,
            ),
            tool_calling,
            include_stream_usage,
        })
    }

    async fn send_chat_ending_chunks(
        &self,
        chat_completion_id: String,
        StreamMetadata {
            created_unix_seconds,
            prompt_token_count,
            include_usage,
            ..
        }: StreamMetadata,
        tool_call_stream: &ToolCallStream,
        emitted_token_count: usize,
        ending: &GenerationEnding,
        event_sender: &EventSender,
    ) {
        let _: Result<(), _> = event_sender
            .send(Event::default().json_data(self.chat_chunk(
                &chat_completion_id,
                created_unix_seconds,
                OpenAiChatChunkChoice {
                    index: 0,
                    delta: OpenAiChatDelta::default(),
                    logprobs: None,
                    finish_reason: Some(Self::chat_finish_reason(
                        ending.finish_reason(),
                        match tool_call_stream {
                            ToolCallStream::Disabled => 0,
                            ToolCallStream::Enabled {
                                emitted_tool_call_count,
                                ..
                            } => *emitted_tool_call_count,
                        },
                    )),
                },
                include_usage,
            )))
            .await;

        if include_usage {
            let usage = Self::stream_token_usage(prompt_token_count, emitted_token_count, ending);

            let _: Result<(), _> = event_sender
                .send(Event::default().json_data(OpenAiChatCompletionChunk {
                    id: chat_completion_id,
                    object: OpenAiObject::ChatCompletionChunk,
                    created: created_unix_seconds,
                    model: self.served_model_id.clone(),
                    choices: Vec::new(),
                    usage: OpenAiStreamUsage::Reported(usage),
                }))
                .await;
        }
    }

    fn split_chat_output(
        mut chat_output_splitter: ChatOutputSplitter,
        output_tokens: &[GeneratedToken],
        DecodedOutput {
            tokens: decoded_tokens,
            trailing_text,
        }: DecodedOutput,
    ) -> Result<SplitChatOutput, ApiError<TBackend, TCompiler, TRenderer>> {
        let mut split_chat_output = SplitChatOutput {
            reasoning: String::new(),
            content: String::new(),
            content_tokens: Vec::new(),
            tool_call_count: 0,
        };

        output_tokens
            .iter()
            .zip(decoded_tokens)
            .try_for_each(|(generated_token, decoded_token)| {
                chat_output_splitter
                    .push(decoded_token)
                    .map(|chat_output_piece| match chat_output_piece {
                        ChatOutputPiece::Content { text } => {
                            split_chat_output.content.push_str(&text);
                            split_chat_output
                                .content_tokens
                                .push(generated_token.clone());
                        }
                        ChatOutputPiece::Reasoning { text } => {
                            split_chat_output.reasoning.push_str(&text);
                        }
                        ChatOutputPiece::ToolCallEnd => {
                            split_chat_output.tool_call_count =
                                split_chat_output.tool_call_count.saturating_add(1);
                        }
                        ChatOutputPiece::ReasoningEnd
                        | ChatOutputPiece::ToolCallStart
                        | ChatOutputPiece::ToolCallText { .. } => {}
                    })
            })
            .map(|()| {
                if let Some(trailing_text) = trailing_text {
                    match chat_output_splitter.section {
                        ChatOutputSection::Content => {
                            split_chat_output.content.push_str(&trailing_text);
                        }
                        ChatOutputSection::Reasoning => {
                            split_chat_output.reasoning.push_str(&trailing_text);
                        }
                        ChatOutputSection::ToolCall => {}
                    }
                }

                split_chat_output
            })
            .map_err(OpenAiApiError::ChatOutputNotSplittable)
    }

    const fn stream_token_usage(
        prompt_token_count: usize,
        emitted_token_count: usize,
        ending: &GenerationEnding,
    ) -> OpenAiTokenUsage {
        let completion = match ending {
            GenerationEnding::MaxGeneratedTokenCountReached => emitted_token_count,
            GenerationEnding::StopTokenGenerated { .. } => emitted_token_count.saturating_add(1),
        };

        OpenAiTokenUsage {
            prompt: prompt_token_count,
            completion,
            total: prompt_token_count.saturating_add(completion),
        }
    }

    async fn streamed_chat_completion(
        openai_api: Arc<Self>,
        PreparedChat {
            specification,
            chat_output_splitter,
            tool_calling,
            include_stream_usage,
            ..
        }: PreparedChat,
    ) -> Result<Response, ApiError<TBackend, TCompiler, TRenderer>> {
        let prompt_token_count = specification.prompt_token_ids.len();
        let log_probability_request = specification.log_probability_request;

        openai_api
            .generation_gateway
            .stream(specification)
            .await
            .map_err(OpenAiApiError::Generation)
            .and_then(|generation_stream| {
                let tool_call_stream = Self::tool_call_stream(tool_calling);

                Self::creation_time().map(|created_unix_seconds| {
                    Self::event_stream(|event_sender| async move {
                        openai_api
                            .chat_events(
                                generation_stream,
                                chat_output_splitter,
                                tool_call_stream,
                                StreamMetadata {
                                    created_unix_seconds,
                                    log_probability_request,
                                    prompt_token_count,
                                    include_usage: include_stream_usage,
                                },
                                &event_sender,
                            )
                            .await
                    })
                })
            })
    }

    async fn streamed_completion(
        openai_api: Arc<Self>,
        specification: GenerationSpecification,
        include_stream_usage: bool,
    ) -> Result<Response, ApiError<TBackend, TCompiler, TRenderer>> {
        let prompt_token_count = specification.prompt_token_ids.len();
        let log_probability_request = specification.log_probability_request;

        openai_api
            .generation_gateway
            .stream(specification)
            .await
            .map_err(OpenAiApiError::Generation)
            .and_then(|generation_stream| {
                Self::creation_time().map(|created_unix_seconds| {
                    Self::event_stream(|event_sender| async move {
                        openai_api
                            .completion_events(
                                generation_stream,
                                StreamMetadata {
                                    created_unix_seconds,
                                    log_probability_request,
                                    prompt_token_count,
                                    include_usage: include_stream_usage,
                                },
                                &event_sender,
                            )
                            .await
                    })
                })
            })
    }

    fn streamed_tool_call_deltas(
        tool_call_stream: &mut ToolCallStream,
        generation_id_text: &str,
    ) -> Result<Vec<OpenAiToolCallDelta>, ApiError<TBackend, TCompiler, TRenderer>> {
        match tool_call_stream {
            ToolCallStream::Disabled => Err(OpenAiApiError::GeneratedToolCallWithoutDeclaredTools),
            ToolCallStream::Enabled {
                declared_tools,
                pending_grammar_captures,
                emitted_tool_call_count,
            } => {
                let new_grammar_captures = mem::take(pending_grammar_captures);

                Self::parsed_tool_calls(declared_tools, &new_grammar_captures).map(|tool_calls| {
                    tool_calls
                        .into_iter()
                        .map(|tool_call| {
                            let index = *emitted_tool_call_count;

                            *emitted_tool_call_count = index.saturating_add(1);

                            OpenAiToolCallDelta {
                                index,
                                tool_call: Self::openai_tool_call(
                                    tool_call,
                                    generation_id_text,
                                    index,
                                ),
                            }
                        })
                        .collect()
                })
            }
        }
    }

    fn structured_output_format_without_thinking(
        output_format: OutputFormat,
        thinking_mode: ThinkingMode,
    ) -> Result<OutputFormat, ApiError<TBackend, TCompiler, TRenderer>> {
        match thinking_mode {
            ThinkingMode::Disabled => Ok(output_format),
            ThinkingMode::Enabled(_) => Err(OpenAiApiError::ResponseFormatWithThinking),
        }
    }

    fn thinking_mode(
        thinking: OpenAiThinking,
        reasoning_effort: Option<OpenAiReasoningEffort>,
    ) -> Result<ThinkingMode, ApiError<TBackend, TCompiler, TRenderer>> {
        match thinking {
            OpenAiThinking::Disabled => reasoning_effort.map_or(Ok(ThinkingMode::Disabled), |_| {
                Err(OpenAiApiError::ReasoningEffortWithThinkingDisabled)
            }),
            OpenAiThinking::Enabled => Ok(ThinkingMode::Enabled(
                reasoning_effort.map_or(ReasoningEffortRequest::NotRequested, |reasoning_effort| {
                    ReasoningEffortRequest::Requested(reasoning_effort.into())
                }),
            )),
        }
    }

    fn token_log_probability(
        &self,
        TokenLogProbability {
            token_id,
            log_probability,
        }: TokenLogProbability,
    ) -> Result<OpenAiTokenLogProbability, ApiError<TBackend, TCompiler, TRenderer>> {
        self.generation_gateway
            .token_byte_table
            .token_bytes(token_id)
            .map_err(OpenAiApiError::LogProbabilityTokenIdOutsideTokenByteTable)
            .and_then(|token_bytes| {
                Self::format_token_log_probability(token_bytes, token_id, log_probability)
            })
    }

    fn tool_call_stream(tool_calling: ToolCalling) -> ToolCallStream {
        match tool_calling {
            ToolCalling::Disabled => ToolCallStream::Disabled,
            ToolCalling::Enabled { declared_tools } => ToolCallStream::Enabled {
                declared_tools,
                pending_grammar_captures: Vec::new(),
                emitted_tool_call_count: 0,
            },
        }
    }

    fn tool_calling(
        tools: Option<Vec<OpenAiTool>>,
        thinking_mode: ThinkingMode,
    ) -> Result<ToolCalling, ApiError<TBackend, TCompiler, TRenderer>> {
        tools.map_or(Ok(ToolCalling::Disabled), |openai_tools| {
            ValidatedToolDeclarations::new(
                openai_tools
                    .into_iter()
                    .map(ToolDeclaration::from)
                    .collect(),
            )
            .map(|validated_tool_declarations| ToolCalling::Enabled {
                declared_tools: DeclaredTools {
                    tool_call_format: QwenXmlToolCallFormat::new(
                        &validated_tool_declarations,
                        thinking_mode,
                    ),
                    validated_tool_declarations,
                },
            })
            .map_err(OpenAiApiError::ToolDeclarationsRejected)
        })
    }

    fn tool_calling_output_format(
        response_format: Option<&OpenAiResponseFormat>,
        QwenXmlToolCallFormat { output_grammar, .. }: &QwenXmlToolCallFormat,
    ) -> Result<OutputFormat, ApiError<TBackend, TCompiler, TRenderer>> {
        match response_format {
            None | Some(OpenAiResponseFormat::Text) => Ok(OutputFormat::Constrained {
                output_grammar: output_grammar.clone(),
            }),
            Some(OpenAiResponseFormat::JsonObject | OpenAiResponseFormat::JsonSchema { .. }) => {
                Err(OpenAiApiError::ToolsWithResponseFormat)
            }
        }
    }

    fn trailing_chat_delta(
        chat_output_section: ChatOutputSection,
        trailing_text: Option<String>,
    ) -> Option<OpenAiChatDelta> {
        trailing_text.and_then(|text| match chat_output_section {
            ChatOutputSection::Content => Some(OpenAiChatDelta {
                content: Some(text),
                ..OpenAiChatDelta::default()
            }),
            ChatOutputSection::Reasoning => Some(OpenAiChatDelta {
                reasoning_content: Some(text),
                ..OpenAiChatDelta::default()
            }),
            ChatOutputSection::ToolCall => None,
        })
    }

    async fn whole_chat_completion(
        &self,
        PreparedChat {
            specification,
            thinking_mode,
            chat_output_splitter,
            tool_calling,
            ..
        }: PreparedChat,
    ) -> Result<Response, ApiError<TBackend, TCompiler, TRenderer>> {
        let prompt_token_count = specification.prompt_token_ids.len();
        let log_probability_request = specification.log_probability_request;
        let completed_generation = self
            .generation_gateway
            .generate(specification)
            .await
            .map_err(OpenAiApiError::Generation)?;
        let completion_token_count = completed_generation.generated_token_count();
        let CompletedGeneration {
            generation_id,
            output_tokens,
            grammar_captures,
            ending,
            validation_outcome,
        } = completed_generation;
        let generation_id_text = generation_id.arrival_index.to_string();

        self.generation_gateway
            .decode_output(&output_tokens, validation_outcome, &ending)
            .map_err(OpenAiApiError::Generation)
            .and_then(|decoded_output| {
                Self::split_chat_output(chat_output_splitter, &output_tokens, decoded_output)
            })
            .and_then(
                |SplitChatOutput {
                     reasoning,
                     content,
                     content_tokens,
                     tool_call_count,
                 }| {
                    Self::whole_tool_calls(&tool_calling, tool_call_count, &grammar_captures)
                        .and_then(|tool_calls| {
                            self.chat_log_probabilities(log_probability_request, &content_tokens)
                                .and_then(|logprobs| {
                                    Self::creation_time().map(|created| {
                                        let generated_tool_call_count = tool_calls.len();

                                        Json(OpenAiChatCompletion {
                                            id: format!("chatcmpl-{generation_id_text}"),
                                            object: OpenAiObject::ChatCompletion,
                                            created,
                                            model: self.served_model_id.clone(),
                                            choices: vec![OpenAiChatChoice {
                                                index: 0,
                                                message: OpenAiAssistantMessage {
                                                    role: OpenAiAssistantRole::Assistant,
                                                    content,
                                                    reasoning_content: match thinking_mode {
                                                        ThinkingMode::Disabled => None,
                                                        ThinkingMode::Enabled(_) => Some(reasoning),
                                                    },
                                                    tool_calls: tool_calls
                                                        .into_iter()
                                                        .enumerate()
                                                        .map(|(index, tool_call)| {
                                                            Self::openai_tool_call(
                                                                tool_call,
                                                                &generation_id_text,
                                                                index,
                                                            )
                                                        })
                                                        .collect(),
                                                },
                                                logprobs,
                                                finish_reason: Self::chat_finish_reason(
                                                    ending.finish_reason(),
                                                    generated_tool_call_count,
                                                ),
                                            }],
                                            usage: OpenAiTokenUsage {
                                                prompt: prompt_token_count,
                                                completion: completion_token_count,
                                                total: prompt_token_count
                                                    .saturating_add(completion_token_count),
                                            },
                                        })
                                        .into_response()
                                    })
                                })
                        })
                },
            )
    }

    async fn whole_completion(
        &self,
        specification: GenerationSpecification,
    ) -> Result<Response, ApiError<TBackend, TCompiler, TRenderer>> {
        let prompt_token_count = specification.prompt_token_ids.len();
        let log_probability_request = specification.log_probability_request;
        let completed_generation = self
            .generation_gateway
            .generate(specification)
            .await
            .map_err(OpenAiApiError::Generation)?;
        let completion_token_count = completed_generation.generated_token_count();
        let CompletedGeneration {
            generation_id,
            output_tokens,
            ending,
            validation_outcome,
            ..
        } = completed_generation;

        self.generation_gateway
            .decode_output(&output_tokens, validation_outcome, &ending)
            .map_err(OpenAiApiError::Generation)
            .and_then(
                |DecodedOutput {
                     tokens: decoded_tokens,
                     trailing_text,
                 }| {
                    decoded_tokens
                        .into_iter()
                        .map(Self::completion_text_piece)
                        .collect::<Result<Vec<String>, ApiError<TBackend, TCompiler, TRenderer>>>()
                        .map(|text_pieces| (text_pieces, trailing_text))
                },
            )
            .and_then(|(text_pieces, trailing_text)| {
                Self::creation_time().map(|created| {
                    Json(OpenAiCompletion {
                        id: format!("cmpl-{}", generation_id.arrival_index),
                        object: OpenAiObject::TextCompletion,
                        created,
                        model: self.served_model_id.clone(),
                        choices: vec![OpenAiCompletionChoice {
                            index: 0,
                            logprobs: OpenAiCompletionLogProbabilities::if_requested(
                                log_probability_request,
                                &output_tokens,
                                &text_pieces,
                                0,
                            ),
                            text: text_pieces
                                .iter()
                                .map(String::as_str)
                                .chain(trailing_text.as_deref())
                                .collect(),
                            finish_reason: Some(ending.finish_reason().into()),
                        }],
                        usage: OpenAiTokenUsage {
                            prompt: prompt_token_count,
                            completion: completion_token_count,
                            total: prompt_token_count.saturating_add(completion_token_count),
                        },
                    })
                    .into_response()
                })
            })
    }

    fn whole_tool_calls(
        tool_calling: &ToolCalling,
        tool_call_count: usize,
        grammar_captures: &[GrammarCapture],
    ) -> Result<Vec<ToolCall>, ApiError<TBackend, TCompiler, TRenderer>> {
        match tool_calling {
            ToolCalling::Disabled if tool_call_count == 0 => Ok(Vec::new()),
            ToolCalling::Disabled => Err(OpenAiApiError::GeneratedToolCallWithoutDeclaredTools),
            ToolCalling::Enabled { declared_tools } => {
                Self::parsed_tool_calls(declared_tools, grammar_captures).map(|mut tool_calls| {
                    tool_calls.truncate(tool_call_count);
                    tool_calls
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use mist_backend_reference::reference_backend::ReferenceBackend;
    use mist_chat_prompt_qwen::qwen_chat_prompt_renderer::QwenChatPromptRenderer;
    use mist_incremental_text_decoder::decoded_token::DecodedToken;
    use mist_token_byte_table::token_bytes::TokenBytes;
    use mist_token_constraint_llguidance::llguidance_token_constraint_factory::LlguidanceTokenConstraintFactory;

    use super::OpenAiApi;
    use crate::openai_api_error::OpenAiApiError;
    use crate::tool_call_stream::ToolCallStream;
    use crate::tool_calling::ToolCalling;

    #[test]
    fn control_token_has_no_completion_text() {
        assert!(matches!(
            OpenAiApi::<
                ReferenceBackend,
                LlguidanceTokenConstraintFactory,
                QwenChatPromptRenderer,
            >::completion_text_piece(DecodedToken::Control { token_id: 31 }),
            Err(OpenAiApiError::ControlTokenInCompletion { token_id: 31 })
        ));
    }

    #[test]
    fn tool_call_without_declared_tools_is_rejected_on_whole_and_streamed_paths() {
        let mut tool_call_stream = ToolCallStream::Disabled;

        assert!(matches!(
            OpenAiApi::<
                ReferenceBackend,
                LlguidanceTokenConstraintFactory,
                QwenChatPromptRenderer,
            >::whole_tool_calls(&ToolCalling::Disabled, 1, &[]),
            Err(OpenAiApiError::GeneratedToolCallWithoutDeclaredTools)
        ));
        assert!(matches!(
            OpenAiApi::<
                ReferenceBackend,
                LlguidanceTokenConstraintFactory,
                QwenChatPromptRenderer,
            >::streamed_tool_call_deltas(&mut tool_call_stream, "1"),
            Err(OpenAiApiError::GeneratedToolCallWithoutDeclaredTools)
        ));
    }

    #[test]
    fn control_token_log_probability_uses_its_utf8_content_and_bytes() {
        let formatted = OpenAiApi::<
            ReferenceBackend,
            LlguidanceTokenConstraintFactory,
            QwenChatPromptRenderer,
        >::format_token_log_probability(
            &TokenBytes::Control {
                content: "<|im_end|>".to_owned(),
            },
            257,
            -0.5,
        )
        .unwrap();

        assert_eq!(formatted.token, "<|im_end|>");
        assert_eq!(formatted.bytes, b"<|im_end|>");
    }

    #[test]
    fn unassigned_token_has_no_log_probability_representation() {
        assert!(matches!(
            OpenAiApi::<
                ReferenceBackend,
                LlguidanceTokenConstraintFactory,
                QwenChatPromptRenderer,
            >::format_token_log_probability(&TokenBytes::Unassigned, 248_077, -1.0),
            Err(OpenAiApiError::LogProbabilityTokenIdUnassigned { token_id: 248_077 })
        ));
    }
}
