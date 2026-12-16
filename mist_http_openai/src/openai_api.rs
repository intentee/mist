use std::collections::BTreeSet;
use std::collections::VecDeque;
use std::future::Future;
use std::future::ready;
use std::mem;
use std::num::NonZeroU32;
use std::num::NonZeroUsize;
use std::slice;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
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
use axum::routing::get;
use axum::routing::post;
use futures_util::stream;
use serde_json::Value;
use serde_json::json;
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
use mist_chat_prompt::encoded_chat_prompt::EncodedChatPrompt;
use mist_chat_prompt::fixed_text_token_ids::FixedTextTokenIds;
use mist_chat_prompt::reasoning_effort_request::ReasoningEffortRequest;
use mist_chat_prompt::thinking_mode::ThinkingMode;
use mist_continuous_batching_engine::constants::MAX_OPENAI_TOP_LOG_PROBABILITY_COUNT;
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
use mist_output_validator_json_schema::json_schema_output_validator::JsonSchemaOutputValidator;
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
use mist_tool_call_format_qwen_xml::tool_call_format_options::ToolCallFormatOptions;

use crate::buffered_chat_output::BufferedChatOutput;
use crate::chat_control_token_mask::ChatControlTokenMask;
use crate::chat_stream_step::ChatStreamStep;
use crate::chat_token_restrictions::ChatTokenRestrictions;
use crate::constants::DEFAULT_MAX_COMPLETION_TOKENS;
use crate::constants::DEFAULT_THINKING_MAX_COMPLETION_TOKENS;
use crate::constants::MAX_STOP_SEQUENCE_COUNT;
use crate::constants::SSE_EVENT_CHANNEL_CAPACITY;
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
use crate::openai_completion_prompt::OpenAiCompletionPrompt;
use crate::openai_completion_request::OpenAiCompletionRequest;
use crate::openai_finish_reason::OpenAiFinishReason;
use crate::openai_function_call::OpenAiFunctionCall;
use crate::openai_json_schema_format::OpenAiJsonSchemaFormat;
use crate::openai_message_content::OpenAiMessageContent;
use crate::openai_model::OpenAiModel;
use crate::openai_model_list::OpenAiModelList;
use crate::openai_named_function_choice::OpenAiNamedFunctionChoice;
use crate::openai_named_tool_choice::OpenAiNamedToolChoice;
use crate::openai_object::OpenAiObject;
use crate::openai_reasoning_effort::OpenAiReasoningEffort;
use crate::openai_response_format::OpenAiResponseFormat;
use crate::openai_sampling::OpenAiSampling;
use crate::openai_stop_sequences::OpenAiStopSequences;
use crate::openai_stream_options::OpenAiStreamOptions;
use crate::openai_stream_usage::OpenAiStreamUsage;
use crate::openai_text_content_part::OpenAiTextContentPart;
use crate::openai_thinking::OpenAiThinking;
use crate::openai_token_log_probability::OpenAiTokenLogProbability;
use crate::openai_token_usage::OpenAiTokenUsage;
use crate::openai_tool::OpenAiTool;
use crate::openai_tool_call::OpenAiToolCall;
use crate::openai_tool_call_delta::OpenAiToolCallDelta;
use crate::openai_tool_choice::OpenAiToolChoice;
use crate::openai_tool_choice_mode::OpenAiToolChoiceMode;
use crate::prepared_chat::PreparedChat;
use crate::required_chat_sampling::RequiredChatSampling;
use crate::required_sampling_parameters::RequiredSamplingParameters;
use crate::split_chat_output::SplitChatOutput;
use crate::stop_sequence_match::StopSequenceMatch;
use crate::stop_sequence_matcher::StopSequenceMatcher;
use crate::stream_metadata::StreamMetadata;
use crate::structured_output_plan::StructuredOutputPlan;
use crate::tool_call_stream::ToolCallStream;
use crate::tool_call_turn::ToolCallTurn;
use crate::tool_calling::ToolCalling;
use crate::tool_calling_plan::ToolCallingPlan;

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
    pub required_chat_sampling: RequiredChatSampling,
    pub tokens_per_kv_page: NonZeroUsize,
    pub next_chat_seed: AtomicU64,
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
            .route("/v1/models", get(Self::models))
            .route("/v1/chat/completions", post(Self::chat_completions))
            .route("/v1/completions", post(Self::completions))
            .with_state(Arc::new(self))
    }

    fn append_trailing_section_text(
        section: ChatOutputSection,
        trailing_text: Option<String>,
        reasoning: &mut String,
        content: &mut String,
    ) {
        if let Some(trailing_text) = trailing_text {
            match section {
                ChatOutputSection::Content => content.push_str(&trailing_text),
                ChatOutputSection::Reasoning => reasoning.push_str(&trailing_text),
                ChatOutputSection::ToolCall => {}
            }
        }
    }

    fn build_chat_completion_response(
        &self,
        BufferedChatOutput {
            generation_id_text,
            thinking_mode,
            reasoning,
            content,
            content_tokens,
            tool_calling,
            tool_call_count,
            grammar_captures,
            content_json_validator,
            include_log_probabilities,
            finish_reason,
            prompt_token_count,
            completion_token_count,
        }: BufferedChatOutput,
    ) -> Result<Response, ApiError<TBackend, TCompiler, TRenderer>> {
        if let Some(validator) = &content_json_validator {
            validator
                .validate(&content)
                .map_err(OpenAiApiError::ContentViolatesJsonSchema)?;
        }

        Self::whole_tool_calls(&tool_calling, tool_call_count, &grammar_captures).and_then(
            |tool_calls| {
                self.chat_log_probabilities(include_log_probabilities, &content_tokens)
                    .and_then(|logprobs| {
                        Self::creation_time().map(|created| {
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
                                    finish_reason,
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
            },
        )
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
        include_log_probabilities: bool,
        tool_call_stream: &mut ToolCallStream,
        generation_id_text: &str,
    ) -> Result<Option<OpenAiChatChunkChoice>, ApiError<TBackend, TCompiler, TRenderer>> {
        match chat_output_piece {
            ChatOutputPiece::Content { text } => self
                .chat_log_probabilities(include_log_probabilities, slice::from_ref(generated_token))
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
        stop_sequences: Vec<String>,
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
        let mut stop_matcher = StopSequenceMatcher::new(stop_sequences);

        self.send_chat_role_chunk(&chat_completion_id, metadata, event_sender)
            .await;

        while let Some(streamed_token) = generation_stream
            .next_token::<TBackend, TCompiler::Error>()
            .await
        {
            emitted_token_count = emitted_token_count.saturating_add(1);
            let next_piece = streamed_token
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
                                self.next_chat_stream_choice(
                                    chat_output_piece,
                                    &generated_token,
                                    metadata.include_log_probabilities,
                                    &mut stop_matcher,
                                    &mut tool_call_stream,
                                    &generation_id_text,
                                )
                            })
                    },
                )?;

            match next_piece {
                ChatStreamStep::Emit(chunk_choice) => {
                    self.send_chat_delta(&chat_completion_id, metadata, chunk_choice, event_sender)
                        .await;
                }
                ChatStreamStep::Skip => {}
                ChatStreamStep::Stop { prefix_before_stop } => {
                    drop(generation_stream);
                    self.send_chat_stop_chunks(
                        chat_completion_id,
                        metadata,
                        prefix_before_stop,
                        emitted_token_count,
                        event_sender,
                    )
                    .await;
                    return Ok(());
                }
            }
        }

        let GenerationStreamEnding {
            ending,
            trailing_text,
        } = generation_stream
            .into_ending()
            .await
            .map_err(OpenAiApiError::Generation)?;
        self.send_chat_trailing_delta(
            &chat_completion_id,
            metadata,
            chat_output_splitter.section,
            stop_matcher.finish(),
            trailing_text,
            event_sender,
        )
        .await;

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
        include_log_probabilities: bool,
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
                    GeneratedTokenLogProbabilities::Omitted
                    | GeneratedTokenLogProbabilities::SelectedLogits { .. } => None,
                },
            )
            .collect::<Result<Vec<OpenAiChatTokenLogProbability>, ApiError<TBackend, TCompiler, TRenderer>>>()
            .map(|content| {
                include_log_probabilities.then_some(OpenAiChatLogProbabilities { content })
            })
    }

    fn chat_log_probability_request(
        logprobs: Option<bool>,
        top_logprobs: Option<usize>,
    ) -> Result<LogProbabilityRequest, ApiError<TBackend, TCompiler, TRenderer>> {
        if logprobs == Some(true) {
            Self::validated_top_logprobs_count("top_logprobs", top_logprobs.unwrap_or_default())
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
                name: _,
                reasoning,
                reasoning_content,
                tool_calls,
            } => {
                let tool_calls = tool_calls.unwrap_or_default();

                if content.is_none() && tool_calls.is_empty() {
                    return Err(OpenAiApiError::AssistantMessageWithoutContentOrToolCalls {
                        message_index,
                    });
                }

                let resolved_reasoning =
                    Self::resolve_assistant_reasoning(message_index, reasoning_content, reasoning)?;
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
                        reasoning: resolved_reasoning,
                        tool_calls,
                    })
            }
            OpenAiChatMessage::Developer { content, name: _ }
            | OpenAiChatMessage::System { content, name: _ } => {
                Self::chat_message_content_text(message_index, content)
                    .map(|content| ChatMessage::System { content })
            }
            OpenAiChatMessage::Tool {
                content,
                name: _,
                tool_call_id: _,
            } => Self::chat_message_content_text(message_index, content)
                .map(|content| ChatMessage::ToolResponse { content }),
            OpenAiChatMessage::User { content, name: _ } => {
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
        stop_sequences: Vec<String>,
        StreamMetadata {
            created_unix_seconds,
            include_log_probabilities,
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
        let has_stop_sequences = !stop_sequences.is_empty();
        let mut stop_matcher = StopSequenceMatcher::new(stop_sequences);

        while let Some(streamed_token) = generation_stream
            .next_token::<TBackend, TCompiler::Error>()
            .await
        {
            emitted_token_count = emitted_token_count.saturating_add(1);
            let (generated_token, text_piece) = streamed_token
                .map_err(OpenAiApiError::Generation)
                .and_then(
                    |StreamedToken {
                         generated_token,
                         decoded_token,
                         ..
                     }| {
                        Self::completion_text_piece(decoded_token)
                            .map(|text_piece| (generated_token, text_piece))
                    },
                )?;

            match stop_matcher.push(&text_piece) {
                StopSequenceMatch::Continue { emitted_text } => {
                    if has_stop_sequences && emitted_text.is_empty() {
                        continue;
                    }
                    let logprobs = OpenAiCompletionLogProbabilities::if_requested(
                        include_log_probabilities,
                        slice::from_ref(&generated_token),
                        slice::from_ref(&emitted_text),
                        text_offset,
                    );

                    text_offset = text_offset.saturating_add(emitted_text.chars().count());

                    let _: Result<(), _> = event_sender
                        .send(Event::default().json_data(self.completion_chunk(
                            &completion_id,
                            created_unix_seconds,
                            OpenAiCompletionChoice {
                                index: 0,
                                text: emitted_text,
                                logprobs,
                                finish_reason: None,
                            },
                            include_usage,
                        )))
                        .await;
                }
                StopSequenceMatch::Stopped { prefix_before_stop } => {
                    drop(generation_stream);
                    self.send_completion_ending_chunks(
                        completion_id,
                        created_unix_seconds,
                        prefix_before_stop,
                        OpenAiFinishReason::Stop,
                        include_usage.then_some(OpenAiTokenUsage {
                            prompt: prompt_token_count,
                            completion: emitted_token_count,
                            total: prompt_token_count.saturating_add(emitted_token_count),
                        }),
                        event_sender,
                    )
                    .await;
                    return Ok(());
                }
            }
        }

        let GenerationStreamEnding {
            ending,
            trailing_text,
        } = generation_stream
            .into_ending()
            .await
            .map_err(OpenAiApiError::Generation)?;
        let mut final_text = stop_matcher.finish();
        if let Some(trailing) = trailing_text {
            final_text.push_str(&trailing);
        }

        self.send_completion_ending_chunks(
            completion_id,
            created_unix_seconds,
            final_text,
            ending.finish_reason().into(),
            include_usage.then(|| {
                Self::stream_token_usage(prompt_token_count, emitted_token_count, &ending)
            }),
            event_sender,
        )
        .await;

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
            ignore_eos,
            logprobs,
            stop,
            n: choice_count,
            presence_penalty,
            frequency_penalty,
            user: _,
        }) = Json::<OpenAiCompletionRequest>::from_request(request, &())
            .await
            .map_err(OpenAiApiError::RequestBodyRejected)?;
        openai_api.ensure_served_model(model)?;
        let stop_sequences = Self::validate_common_request_options(
            choice_count,
            presence_penalty,
            frequency_penalty,
            stop,
        )?;
        let include_stream_usage = Self::include_stream_usage(stream, stream_options)?;
        let prompt_token_ids = match prompt {
            OpenAiCompletionPrompt::Text(text) => openai_api
                .model_tokenizer
                .encode(&text)
                .map_err(OpenAiApiError::CompletionPromptNotEncodable)?,
            OpenAiCompletionPrompt::TokenIds(token_ids) => token_ids,
        };
        let max_generated_token_count = max_tokens.unwrap_or_else(|| {
            openai_api.default_max_tokens(prompt_token_ids.len(), DEFAULT_MAX_COMPLETION_TOKENS)
        });

        let ignore_eos = ignore_eos == Some(true);
        let specification = GenerationSpecification {
            prompt_token_ids,
            max_generated_token_count,
            stop_token_ids: if ignore_eos {
                BTreeSet::new()
            } else {
                openai_api.end_of_generation_token_ids.clone()
            },
            disallowed_token_ids: if ignore_eos {
                openai_api.chat_control_token_mask.all_control_disallowed()
            } else {
                Arc::default()
            },
            single_use_token_ids: BTreeSet::new(),
            token_sampling: OpenAiSampling {
                temperature,
                top_p,
                top_k,
                seed,
            }
            .token_sampling(),
            output_format: OutputFormat::Unconstrained,
            log_probability_request: logprobs.map_or(
                Ok(LogProbabilityRequest::Omitted),
                |top_count| {
                    Self::validated_top_logprobs_count("logprobs", top_count)
                        .map(|top_count| LogProbabilityRequest::Included { top_count })
                },
            )?,
            explicit_snapshot_prefix_token_counts: Vec::new(),
        };

        if stream == Some(true) {
            Self::streamed_completion(
                openai_api,
                specification,
                stop_sequences,
                include_stream_usage,
            )
            .await
        } else {
            openai_api
                .whole_completion(specification, stop_sequences)
                .await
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

    fn default_max_tokens(
        &self,
        prompt_token_count: usize,
        default_limit: NonZeroUsize,
    ) -> NonZeroUsize {
        let remaining_context_tokens = self
            .generation_gateway
            .engine_client
            .max_context_tokens()
            .saturating_sub(prompt_token_count);
        let default_tokens = remaining_context_tokens.min(default_limit.get());

        NonZeroUsize::new(default_tokens).unwrap_or(NonZeroUsize::MIN)
    }

    fn encode_chat_prompt(
        &self,
        chat_messages: &[ChatMessage],
        prompt_tool_declarations: &[ToolDeclaration],
        thinking_mode: ThinkingMode,
    ) -> Result<EncodedChatPrompt, ApiError<TBackend, TCompiler, TRenderer>> {
        self.chat_prompt_renderer
            .render_with_generation_prompt(chat_messages, prompt_tool_declarations, thinking_mode)
            .map_err(OpenAiApiError::ChatPromptNotRenderable)?
            .encode_with_prefix_boundaries(
                &self.model_tokenizer,
                &self.chat_marker_token_ids,
                &self.fixed_text_token_ids,
            )
            .map_err(OpenAiApiError::ChatPromptNotEncodable)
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

    const fn ensure_single_choice(
        choice_count: Option<NonZeroUsize>,
    ) -> Result<(), ApiError<TBackend, TCompiler, TRenderer>> {
        match choice_count {
            None => Ok(()),
            Some(requested) if requested.get() == 1 => Ok(()),
            Some(requested) => Err(OpenAiApiError::MultipleChoicesNotSupported { requested }),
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

    fn ensure_zero_penalty(
        field_name: &'static str,
        penalty: Option<f64>,
    ) -> Result<(), ApiError<TBackend, TCompiler, TRenderer>> {
        match penalty {
            None | Some(0.0) => Ok(()),
            Some(value) => Err(OpenAiApiError::UnsupportedPenalty { field_name, value }),
        }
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

    fn models(State(openai_api): State<Arc<Self>>) -> impl Future<Output = Json<OpenAiModelList>> {
        ready(Json(OpenAiModelList {
            object: OpenAiObject::List,
            data: vec![OpenAiModel {
                id: openai_api.served_model_id.clone(),
                object: OpenAiObject::Model,
                created: 0,
                owned_by: "mist",
            }],
        }))
    }

    fn next_chat_stream_choice(
        &self,
        chat_output_piece: ChatOutputPiece,
        generated_token: &GeneratedToken,
        include_log_probabilities: bool,
        stop_matcher: &mut StopSequenceMatcher,
        tool_call_stream: &mut ToolCallStream,
        generation_id_text: &str,
    ) -> Result<ChatStreamStep, ApiError<TBackend, TCompiler, TRenderer>> {
        let piece = match chat_output_piece {
            ChatOutputPiece::Content { text } => match stop_matcher.push(&text) {
                StopSequenceMatch::Continue { emitted_text } => {
                    if stop_matcher.has_stop_sequences() && emitted_text.is_empty() {
                        return Ok(ChatStreamStep::Skip);
                    }
                    ChatOutputPiece::Content { text: emitted_text }
                }
                StopSequenceMatch::Stopped { prefix_before_stop } => {
                    return Ok(ChatStreamStep::Stop { prefix_before_stop });
                }
            },
            ChatOutputPiece::ToolCallStart => {
                let flushed = stop_matcher.flush_pending();
                if flushed.is_empty() {
                    ChatOutputPiece::ToolCallStart
                } else {
                    return Ok(ChatStreamStep::Emit(OpenAiChatChunkChoice {
                        index: 0,
                        delta: OpenAiChatDelta {
                            content: Some(flushed),
                            ..OpenAiChatDelta::default()
                        },
                        logprobs: None,
                        finish_reason: None,
                    }));
                }
            }
            other_piece => other_piece,
        };

        self.chat_chunk_choice(
            piece,
            generated_token,
            include_log_probabilities,
            tool_call_stream,
            generation_id_text,
        )
        .map(|choice| choice.map_or(ChatStreamStep::Skip, ChatStreamStep::Emit))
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
        &self,
        response_format: Option<OpenAiResponseFormat>,
        thinking_mode: ThinkingMode,
        is_streamed: bool,
    ) -> Result<StructuredOutputPlan, ApiError<TBackend, TCompiler, TRenderer>> {
        match response_format {
            None | Some(OpenAiResponseFormat::Text) => Ok(StructuredOutputPlan {
                output_format: OutputFormat::Unconstrained,
                content_json_validator: None,
            }),
            Some(OpenAiResponseFormat::JsonObject) => match thinking_mode {
                ThinkingMode::Disabled => Ok(StructuredOutputPlan {
                    output_format: OutputFormat::JsonObject,
                    content_json_validator: None,
                }),
                ThinkingMode::Enabled(_) => Ok(StructuredOutputPlan {
                    output_format: Self::thinking_json_output_format(&json!({"type": "object"})),
                    content_json_validator: (!is_streamed)
                        .then(|| self.generation_gateway.json_object_validator().clone()),
                }),
            },
            Some(OpenAiResponseFormat::JsonSchema {
                json_schema:
                    OpenAiJsonSchemaFormat {
                        schema,
                        strict: true,
                        ..
                    },
            }) => match thinking_mode {
                ThinkingMode::Disabled => Ok(StructuredOutputPlan {
                    output_format: OutputFormat::Constrained {
                        output_grammar: OutputGrammar::JsonSchema { schema },
                    },
                    content_json_validator: None,
                }),
                ThinkingMode::Enabled(_) => Self::thinking_json_output_plan(&schema, is_streamed),
            },
            Some(OpenAiResponseFormat::JsonSchema {
                json_schema: OpenAiJsonSchemaFormat { strict: false, .. },
            }) => Err(OpenAiApiError::JsonSchemaStrictFlagFalse),
        }
    }

    fn page_aligned_snapshot_boundaries(
        boundary_token_counts: &[usize],
        tokens_per_kv_page: NonZeroUsize,
    ) -> Vec<usize> {
        let page_tokens = tokens_per_kv_page.get();
        let mut aligned = Vec::with_capacity(boundary_token_counts.len());
        for &boundary in boundary_token_counts {
            let floored = (boundary / tokens_per_kv_page).saturating_mul(page_tokens);
            if floored > 0 && aligned.last().copied() != Some(floored) {
                aligned.push(floored);
            }
        }
        aligned
    }

    fn parsed_tool_calls(
        DeclaredTools { tool_call_format }: &DeclaredTools,
        grammar_captures: &[GrammarCapture],
        max_tool_calls: Option<usize>,
    ) -> Result<Vec<ToolCall>, ApiError<TBackend, TCompiler, TRenderer>> {
        tool_call_format
            .tool_calls(grammar_captures)
            .map_err(OpenAiApiError::GeneratedToolCallNotParsable)
            .and_then(|mut generated_tool_calls| {
                if let Some(limit) = max_tool_calls {
                    generated_tool_calls.truncate(limit);
                }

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
            max_tokens,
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
            tool_choice,
            parallel_tool_calls,
            stop,
            n: choice_count,
            store,
            presence_penalty,
            frequency_penalty,
            user: _,
            metadata: _,
        }: OpenAiChatCompletionRequest,
    ) -> Result<PreparedChat, ApiError<TBackend, TCompiler, TRenderer>> {
        self.ensure_served_model(model)?;
        if store == Some(true) {
            return Err(OpenAiApiError::RequestStorageNotSupported);
        }
        let stop_sequences = Self::validate_common_request_options(
            choice_count,
            presence_penalty,
            frequency_penalty,
            stop,
        )?;
        let include_stream_usage = Self::include_stream_usage(stream, stream_options)?;

        let thinking_mode = Self::thinking_mode(thinking, reasoning_effort)?;
        let required_sampling =
            self.validate_chat_sampling(thinking_mode, temperature, top_p, top_k)?;
        let log_probability_request = Self::chat_log_probability_request(logprobs, top_logprobs)?;
        let ToolCallingPlan {
            tool_calling,
            prompt_tool_declarations,
        } = Self::tool_calling(tools, tool_choice, parallel_tool_calls, thinking_mode)?;
        let StructuredOutputPlan {
            output_format,
            content_json_validator,
        } = match &tool_calling {
            ToolCalling::Disabled => {
                self.output_format(response_format, thinking_mode, stream == Some(true))?
            }
            ToolCalling::Enabled {
                declared_tools: DeclaredTools { tool_call_format },
            } => StructuredOutputPlan {
                output_format: Self::tool_calling_output_format(
                    response_format.as_ref(),
                    tool_call_format,
                )?,
                content_json_validator: None,
            },
        };
        let tool_call_turns: Vec<ToolCallTurn> =
            messages.iter().map(ToolCallTurn::from_message).collect();
        let chat_messages = messages
            .into_iter()
            .enumerate()
            .map(|(message_index, message)| Self::chat_message(message_index, message))
            .collect::<Result<Vec<ChatMessage>, ApiError<TBackend, TCompiler, TRenderer>>>()?;

        Self::ensure_tool_calls_answered_in_order(&tool_call_turns)?;
        let EncodedChatPrompt {
            token_ids: prompt_token_ids,
            prefix_boundary_token_counts,
        } = self.encode_chat_prompt(&chat_messages, &prompt_tool_declarations, thinking_mode)?;
        let explicit_snapshot_prefix_token_counts = Self::page_aligned_snapshot_boundaries(
            &prefix_boundary_token_counts,
            self.tokens_per_kv_page,
        );
        let max_generated_token_count = self.resolve_max_tokens(
            max_completion_tokens,
            max_tokens,
            prompt_token_ids.len(),
            thinking_mode,
        )?;

        let ChatTokenRestrictions {
            disallowed_token_ids,
            single_use_token_ids,
        } = if matches!(output_format, OutputFormat::Unconstrained) {
            self.chat_control_token_mask
                .for_unconstrained_chat(thinking_mode)
        } else {
            ChatTokenRestrictions::default()
        };

        let resolved_seed =
            seed.unwrap_or_else(|| self.next_chat_seed.fetch_add(1, Ordering::Relaxed));
        let token_sampling = required_sampling.token_sampling(resolved_seed);

        Ok(PreparedChat {
            specification: GenerationSpecification {
                prompt_token_ids,
                max_generated_token_count,
                stop_token_ids: self.end_of_generation_token_ids.clone(),
                disallowed_token_ids,
                single_use_token_ids,
                token_sampling,
                output_format,
                log_probability_request,
                explicit_snapshot_prefix_token_counts,
            },
            thinking_mode,
            chat_output_splitter: ChatOutputSplitter::new(
                thinking_mode,
                self.chat_output_marker_token_ids,
            ),
            tool_calling,
            include_stream_usage,
            stop_sequences,
            content_json_validator,
        })
    }

    fn resolve_assistant_reasoning(
        message_index: usize,
        reasoning_content: Option<String>,
        reasoning: Option<String>,
    ) -> Result<String, ApiError<TBackend, TCompiler, TRenderer>> {
        match (reasoning_content, reasoning) {
            (Some(primary), Some(alias)) if primary.trim() != alias.trim() => {
                Err(OpenAiApiError::ConflictingAssistantReasoning { message_index })
            }
            (Some(text), _) | (None, Some(text)) => Ok(text),
            (None, None) => Ok(String::new()),
        }
    }

    fn resolve_max_tokens(
        &self,
        max_completion_tokens: Option<NonZeroUsize>,
        max_tokens: Option<NonZeroUsize>,
        prompt_token_count: usize,
        thinking_mode: ThinkingMode,
    ) -> Result<NonZeroUsize, ApiError<TBackend, TCompiler, TRenderer>> {
        let default_limit = match thinking_mode {
            ThinkingMode::Disabled => DEFAULT_MAX_COMPLETION_TOKENS,
            ThinkingMode::Enabled(_) => DEFAULT_THINKING_MAX_COMPLETION_TOKENS,
        };
        match (max_completion_tokens, max_tokens) {
            (Some(max_completion_tokens), Some(max_tokens))
                if max_completion_tokens.get() != max_tokens.get() =>
            {
                Err(OpenAiApiError::ConflictingMaxTokenLimits {
                    max_tokens,
                    max_completion_tokens,
                })
            }
            (Some(limit), _) | (None, Some(limit)) => Ok(limit),
            (None, None) => Ok(self.default_max_tokens(prompt_token_count, default_limit)),
        }
    }

    async fn send_chat_delta(
        &self,
        chat_completion_id: &str,
        StreamMetadata {
            created_unix_seconds,
            include_usage,
            ..
        }: StreamMetadata,
        choice: OpenAiChatChunkChoice,
        event_sender: &EventSender,
    ) {
        let _: Result<(), _> = event_sender
            .send(Event::default().json_data(self.chat_chunk(
                chat_completion_id,
                created_unix_seconds,
                choice,
                include_usage,
            )))
            .await;
    }

    async fn send_chat_ending_chunks(
        &self,
        chat_completion_id: String,
        metadata: StreamMetadata,
        tool_call_stream: &ToolCallStream,
        emitted_token_count: usize,
        ending: &GenerationEnding,
        event_sender: &EventSender,
    ) {
        let finish_reason = Self::chat_finish_reason(
            ending.finish_reason(),
            match tool_call_stream {
                ToolCallStream::Disabled => 0,
                ToolCallStream::Enabled {
                    emitted_tool_call_count,
                    ..
                } => *emitted_tool_call_count,
            },
        );
        let usage =
            Self::stream_token_usage(metadata.prompt_token_count, emitted_token_count, ending);

        self.send_chat_finish_and_usage(
            chat_completion_id,
            metadata,
            finish_reason,
            usage,
            event_sender,
        )
        .await;
    }

    async fn send_chat_finish_and_usage(
        &self,
        chat_completion_id: String,
        StreamMetadata {
            created_unix_seconds,
            include_usage,
            ..
        }: StreamMetadata,
        finish_reason: OpenAiFinishReason,
        usage: OpenAiTokenUsage,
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
                    finish_reason: Some(finish_reason),
                },
                include_usage,
            )))
            .await;

        if include_usage {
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

    async fn send_chat_role_chunk(
        &self,
        chat_completion_id: &str,
        metadata: StreamMetadata,
        event_sender: &EventSender,
    ) {
        self.send_chat_delta(
            chat_completion_id,
            metadata,
            OpenAiChatChunkChoice {
                index: 0,
                delta: OpenAiChatDelta {
                    role: Some(OpenAiAssistantRole::Assistant),
                    ..OpenAiChatDelta::default()
                },
                logprobs: None,
                finish_reason: None,
            },
            event_sender,
        )
        .await;
    }

    async fn send_chat_stop_chunks(
        &self,
        chat_completion_id: String,
        metadata: StreamMetadata,
        prefix_before_stop: String,
        emitted_token_count: usize,
        event_sender: &EventSender,
    ) {
        if !prefix_before_stop.is_empty() {
            self.send_chat_delta(
                &chat_completion_id,
                metadata,
                OpenAiChatChunkChoice {
                    index: 0,
                    delta: OpenAiChatDelta {
                        content: Some(prefix_before_stop),
                        ..OpenAiChatDelta::default()
                    },
                    logprobs: None,
                    finish_reason: None,
                },
                event_sender,
            )
            .await;
        }
        let usage = OpenAiTokenUsage {
            prompt: metadata.prompt_token_count,
            completion: emitted_token_count,
            total: metadata
                .prompt_token_count
                .saturating_add(emitted_token_count),
        };

        self.send_chat_finish_and_usage(
            chat_completion_id,
            metadata,
            OpenAiFinishReason::Stop,
            usage,
            event_sender,
        )
        .await;
    }

    async fn send_chat_trailing_delta(
        &self,
        chat_completion_id: &str,
        metadata: StreamMetadata,
        section: ChatOutputSection,
        mut remaining_text: String,
        trailing_text: Option<String>,
        event_sender: &EventSender,
    ) {
        if let Some(trailing) = trailing_text {
            remaining_text.push_str(&trailing);
        }

        if let Some(trailing_delta) = Self::trailing_chat_delta(
            section,
            (!remaining_text.is_empty()).then_some(remaining_text),
        ) {
            self.send_chat_delta(
                chat_completion_id,
                metadata,
                OpenAiChatChunkChoice {
                    index: 0,
                    delta: trailing_delta,
                    logprobs: None,
                    finish_reason: None,
                },
                event_sender,
            )
            .await;
        }
    }

    async fn send_completion_ending_chunks(
        &self,
        completion_id: String,
        created_unix_seconds: u64,
        text: String,
        finish_reason: OpenAiFinishReason,
        usage: Option<OpenAiTokenUsage>,
        event_sender: &EventSender,
    ) {
        let include_usage = usage.is_some();

        let _: Result<(), _> = event_sender
            .send(Event::default().json_data(self.completion_chunk(
                &completion_id,
                created_unix_seconds,
                OpenAiCompletionChoice {
                    index: 0,
                    text,
                    logprobs: None,
                    finish_reason: Some(finish_reason),
                },
                include_usage,
            )))
            .await;

        if let Some(usage) = usage {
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
                Self::append_trailing_section_text(
                    chat_output_splitter.section,
                    trailing_text,
                    &mut split_chat_output.reasoning,
                    &mut split_chat_output.content,
                );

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
            stop_sequences,
            ..
        }: PreparedChat,
    ) -> Result<Response, ApiError<TBackend, TCompiler, TRenderer>> {
        let prompt_token_count = specification.prompt_token_ids.len();
        let include_log_probabilities = specification
            .log_probability_request
            .requests_top_log_probabilities();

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
                                stop_sequences,
                                StreamMetadata {
                                    created_unix_seconds,
                                    include_log_probabilities,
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
        stop_sequences: Vec<String>,
        include_stream_usage: bool,
    ) -> Result<Response, ApiError<TBackend, TCompiler, TRenderer>> {
        let prompt_token_count = specification.prompt_token_ids.len();
        let include_log_probabilities = specification
            .log_probability_request
            .requests_top_log_probabilities();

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
                                stop_sequences,
                                StreamMetadata {
                                    created_unix_seconds,
                                    include_log_probabilities,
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

                Self::parsed_tool_calls(declared_tools, &new_grammar_captures, None).map(
                    |tool_calls| {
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
                    },
                )
            }
        }
    }

    fn thinking_json_output_format(schema: &Value) -> OutputFormat {
        OutputFormat::Constrained {
            output_grammar: OutputGrammar::Lark {
                source: format!(
                    "start: REASONING? </think> json_output\nREASONING: /(.|\\n)+/\njson_output: %json {schema}"
                ),
            },
        }
    }

    fn thinking_json_output_plan(
        schema: &Value,
        is_streamed: bool,
    ) -> Result<StructuredOutputPlan, ApiError<TBackend, TCompiler, TRenderer>> {
        let content_json_validator = if is_streamed {
            None
        } else {
            Some(
                JsonSchemaOutputValidator::new(schema)
                    .map_err(OpenAiApiError::ContentJsonSchemaNotCompilable)?,
            )
        };

        Ok(StructuredOutputPlan {
            output_format: Self::thinking_json_output_format(schema),
            content_json_validator,
        })
    }

    const fn thinking_mode(
        thinking: Option<OpenAiThinking>,
        reasoning_effort: Option<OpenAiReasoningEffort>,
    ) -> Result<ThinkingMode, ApiError<TBackend, TCompiler, TRenderer>> {
        match (thinking, reasoning_effort) {
            (Some(OpenAiThinking::Disabled), None | Some(OpenAiReasoningEffort::None)) => {
                Ok(ThinkingMode::Disabled)
            }
            (
                Some(OpenAiThinking::Disabled),
                Some(
                    OpenAiReasoningEffort::Low
                    | OpenAiReasoningEffort::High
                    | OpenAiReasoningEffort::Xhigh,
                ),
            ) => Err(OpenAiApiError::ReasoningEffortWithThinkingDisabled),
            (Some(OpenAiThinking::Enabled), Some(OpenAiReasoningEffort::None)) => {
                Err(OpenAiApiError::ThinkingEnabledWithReasoningEffortNone)
            }
            (Some(OpenAiThinking::Enabled) | None, None) => {
                Ok(ThinkingMode::Enabled(ReasoningEffortRequest::NotRequested))
            }
            (Some(OpenAiThinking::Enabled) | None, Some(reasoning_effort)) => {
                Ok(reasoning_effort.into_thinking_mode())
            }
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
        tool_choice: Option<OpenAiToolChoice>,
        parallel_tool_calls: Option<bool>,
        thinking_mode: ThinkingMode,
    ) -> Result<ToolCallingPlan, ApiError<TBackend, TCompiler, TRenderer>> {
        let Some(openai_tools) = tools.filter(|declared_tools| !declared_tools.is_empty()) else {
            return match tool_choice {
                None
                | Some(OpenAiToolChoice::Mode(
                    OpenAiToolChoiceMode::Auto | OpenAiToolChoiceMode::None,
                )) => Ok(ToolCallingPlan {
                    tool_calling: ToolCalling::Disabled,
                    prompt_tool_declarations: Vec::new(),
                }),
                Some(
                    OpenAiToolChoice::Mode(OpenAiToolChoiceMode::Required)
                    | OpenAiToolChoice::NamedFunction(_),
                ) => Err(OpenAiApiError::ToolChoiceWithoutDeclaredTools),
            };
        };
        let validated_tool_declarations = ValidatedToolDeclarations::new(
            openai_tools
                .into_iter()
                .map(ToolDeclaration::from)
                .collect(),
        )
        .map_err(OpenAiApiError::ToolDeclarationsRejected)?;
        let prompt_tool_declarations: Vec<ToolDeclaration> = validated_tool_declarations
            .tools()
            .iter()
            .map(|ValidatedTool { declaration, .. }| declaration.clone())
            .collect();
        let parallel = parallel_tool_calls.unwrap_or(true);

        match tool_choice {
            Some(OpenAiToolChoice::Mode(OpenAiToolChoiceMode::None)) => Ok(ToolCallingPlan {
                tool_calling: ToolCalling::Disabled,
                prompt_tool_declarations,
            }),
            None | Some(OpenAiToolChoice::Mode(OpenAiToolChoiceMode::Auto)) => {
                Ok(ToolCallingPlan {
                    tool_calling: ToolCalling::Enabled {
                        declared_tools: DeclaredTools {
                            tool_call_format: QwenXmlToolCallFormat::new(
                                &validated_tool_declarations,
                                thinking_mode,
                                ToolCallFormatOptions {
                                    required: false,
                                    parallel,
                                },
                            ),
                        },
                    },
                    prompt_tool_declarations,
                })
            }
            Some(OpenAiToolChoice::Mode(OpenAiToolChoiceMode::Required)) => Ok(ToolCallingPlan {
                tool_calling: ToolCalling::Enabled {
                    declared_tools: DeclaredTools {
                        tool_call_format: QwenXmlToolCallFormat::new(
                            &validated_tool_declarations,
                            thinking_mode,
                            ToolCallFormatOptions {
                                required: true,
                                parallel,
                            },
                        ),
                    },
                },
                prompt_tool_declarations,
            }),
            Some(OpenAiToolChoice::NamedFunction(OpenAiNamedToolChoice {
                function: OpenAiNamedFunctionChoice { name },
                ..
            })) => {
                let single_tool = validated_tool_declarations
                    .filtered_to_tool(&name)
                    .ok_or(OpenAiApiError::ToolChoiceUnknownTool { name })?;

                Ok(ToolCallingPlan {
                    tool_calling: ToolCalling::Enabled {
                        declared_tools: DeclaredTools {
                            tool_call_format: QwenXmlToolCallFormat::new(
                                &single_tool,
                                thinking_mode,
                                ToolCallFormatOptions {
                                    required: true,
                                    parallel,
                                },
                            ),
                        },
                    },
                    prompt_tool_declarations,
                })
            }
        }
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

    fn validate_chat_sampling(
        &self,
        thinking_mode: ThinkingMode,
        temperature: Option<f64>,
        top_p: Option<f64>,
        top_k: Option<NonZeroU32>,
    ) -> Result<RequiredSamplingParameters, ApiError<TBackend, TCompiler, TRenderer>> {
        let required = self
            .required_chat_sampling
            .parameters_for_mode(thinking_mode);
        let mode = RequiredChatSampling::mode_label(thinking_mode);

        if let Some(requested) = temperature
            && !required.matches_temperature(requested)
        {
            return Err(OpenAiApiError::UnsupportedSamplingParameterValue {
                field_name: "temperature",
                mode,
                requested: requested.to_string(),
                required: required.temperature().to_string(),
            });
        }
        if let Some(requested) = top_p
            && !required.matches_top_p(requested)
        {
            return Err(OpenAiApiError::UnsupportedSamplingParameterValue {
                field_name: "top_p",
                mode,
                requested: requested.to_string(),
                required: required.top_p().to_string(),
            });
        }
        if let Some(requested) = top_k
            && !required.matches_top_k(requested)
        {
            return Err(OpenAiApiError::UnsupportedSamplingParameterValue {
                field_name: "top_k",
                mode,
                requested: requested.get().to_string(),
                required: required.top_k().get().to_string(),
            });
        }

        Ok(required)
    }

    fn validate_common_request_options(
        choice_count: Option<NonZeroUsize>,
        presence_penalty: Option<f64>,
        frequency_penalty: Option<f64>,
        stop: Option<OpenAiStopSequences>,
    ) -> Result<Vec<String>, ApiError<TBackend, TCompiler, TRenderer>> {
        Self::ensure_single_choice(choice_count)?;
        Self::ensure_zero_penalty("presence_penalty", presence_penalty)?;
        Self::ensure_zero_penalty("frequency_penalty", frequency_penalty)?;
        Self::validated_stop_sequences(stop)
    }

    fn validated_stop_sequences(
        stop: Option<OpenAiStopSequences>,
    ) -> Result<Vec<String>, ApiError<TBackend, TCompiler, TRenderer>> {
        let sequences = stop.map_or_else(Vec::new, OpenAiStopSequences::into_vec);

        if sequences.len() > MAX_STOP_SEQUENCE_COUNT {
            return Err(OpenAiApiError::TooManyStopSequences {
                requested: sequences.len(),
                maximum: MAX_STOP_SEQUENCE_COUNT,
            });
        }
        if sequences.iter().any(String::is_empty) {
            return Err(OpenAiApiError::StopSequenceEmpty);
        }

        Ok(sequences)
    }

    const fn validated_top_logprobs_count(
        field_name: &'static str,
        top_count: usize,
    ) -> Result<usize, ApiError<TBackend, TCompiler, TRenderer>> {
        if top_count > MAX_OPENAI_TOP_LOG_PROBABILITY_COUNT {
            Err(OpenAiApiError::TopLogprobsExceedsMaximum {
                field_name,
                requested: top_count,
                maximum: MAX_OPENAI_TOP_LOG_PROBABILITY_COUNT,
            })
        } else {
            Ok(top_count)
        }
    }

    async fn whole_chat_completion(
        &self,
        prepared_chat: PreparedChat,
    ) -> Result<Response, ApiError<TBackend, TCompiler, TRenderer>> {
        if !prepared_chat.stop_sequences.is_empty() {
            return self.whole_chat_completion_with_stop(prepared_chat).await;
        }

        let PreparedChat {
            specification,
            thinking_mode,
            chat_output_splitter,
            tool_calling,
            content_json_validator,
            ..
        } = prepared_chat;
        let prompt_token_count = specification.prompt_token_ids.len();
        let include_log_probabilities = specification
            .log_probability_request
            .requests_top_log_probabilities();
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
                    let finish_reason =
                        Self::chat_finish_reason(ending.finish_reason(), tool_call_count);

                    self.build_chat_completion_response(BufferedChatOutput {
                        generation_id_text,
                        thinking_mode,
                        reasoning,
                        content,
                        content_tokens,
                        tool_calling,
                        tool_call_count,
                        grammar_captures,
                        content_json_validator,
                        include_log_probabilities,
                        finish_reason,
                        prompt_token_count,
                        completion_token_count,
                    })
                },
            )
    }

    async fn whole_chat_completion_with_stop(
        &self,
        PreparedChat {
            specification,
            thinking_mode,
            mut chat_output_splitter,
            tool_calling,
            stop_sequences,
            content_json_validator,
            ..
        }: PreparedChat,
    ) -> Result<Response, ApiError<TBackend, TCompiler, TRenderer>> {
        let prompt_token_count = specification.prompt_token_ids.len();
        let logprobs = specification
            .log_probability_request
            .requests_top_log_probabilities();
        let mut generation_stream = self
            .generation_gateway
            .stream(specification)
            .await
            .map_err(OpenAiApiError::Generation)?;
        let generation_id_text = generation_stream
            .generation_receiver
            .generation_id
            .arrival_index
            .to_string();
        let mut stop_matcher = StopSequenceMatcher::new(stop_sequences);
        let (mut reasoning, mut content) = (String::new(), String::new());
        let (mut content_tokens, mut grammar_captures) = (Vec::new(), Vec::new());
        let (mut tool_call_count, mut completion_token_count, mut stopped_by_sequence) =
            (0_usize, 0_usize, false);

        while let Some(streamed_token) = generation_stream
            .next_token::<TBackend, TCompiler::Error>()
            .await
        {
            completion_token_count = completion_token_count.saturating_add(1);
            let (generated_token, piece) = streamed_token
                .map_err(OpenAiApiError::Generation)
                .and_then(
                    |StreamedToken {
                         generated_token,
                         decoded_token,
                         completed_grammar_captures,
                     }| {
                        grammar_captures.extend(completed_grammar_captures);
                        chat_output_splitter
                            .push(decoded_token)
                            .map_err(OpenAiApiError::ChatOutputNotSplittable)
                            .map(|piece| (generated_token, piece))
                    },
                )?;

            match piece {
                ChatOutputPiece::Reasoning { text } => reasoning.push_str(&text),
                ChatOutputPiece::Content { text } => match stop_matcher.push(&text) {
                    StopSequenceMatch::Continue { emitted_text } => {
                        content.push_str(&emitted_text);
                        content_tokens.push(generated_token);
                    }
                    StopSequenceMatch::Stopped { prefix_before_stop } => {
                        content.push_str(&prefix_before_stop);
                        stopped_by_sequence = true;
                        break;
                    }
                },
                ChatOutputPiece::ToolCallStart => {
                    content.push_str(&stop_matcher.flush_pending());
                }
                ChatOutputPiece::ToolCallEnd => {
                    tool_call_count = tool_call_count.saturating_add(1);
                }
                ChatOutputPiece::ReasoningEnd | ChatOutputPiece::ToolCallText { .. } => {}
            }
        }

        let finish_reason = if stopped_by_sequence {
            drop(generation_stream);
            OpenAiFinishReason::Stop
        } else {
            let GenerationStreamEnding {
                ending,
                trailing_text,
            } = generation_stream
                .into_ending()
                .await
                .map_err(OpenAiApiError::Generation)?;
            content.push_str(&stop_matcher.finish());
            Self::append_trailing_section_text(
                chat_output_splitter.section,
                trailing_text,
                &mut reasoning,
                &mut content,
            );
            Self::chat_finish_reason(ending.finish_reason(), tool_call_count)
        };

        self.build_chat_completion_response(BufferedChatOutput {
            generation_id_text,
            thinking_mode,
            reasoning,
            content,
            content_tokens,
            tool_calling,
            tool_call_count,
            grammar_captures,
            content_json_validator,
            include_log_probabilities: logprobs,
            finish_reason,
            prompt_token_count,
            completion_token_count,
        })
    }

    async fn whole_completion(
        &self,
        specification: GenerationSpecification,
        stop_sequences: Vec<String>,
    ) -> Result<Response, ApiError<TBackend, TCompiler, TRenderer>> {
        let prompt_token_count = specification.prompt_token_ids.len();
        let include_log_probabilities = specification
            .log_probability_request
            .requests_top_log_probabilities();
        let mut generation_stream = self
            .generation_gateway
            .stream(specification)
            .await
            .map_err(OpenAiApiError::Generation)?;
        let generation_id = generation_stream.generation_receiver.generation_id;
        let has_stop_sequences = !stop_sequences.is_empty();
        let mut stop_matcher = StopSequenceMatcher::new(stop_sequences);
        let mut text = String::new();
        let mut output_tokens = Vec::new();
        let mut text_pieces = Vec::new();
        let mut completion_token_count = 0_usize;
        let mut stopped_by_sequence = false;

        while let Some(streamed_token) = generation_stream
            .next_token::<TBackend, TCompiler::Error>()
            .await
        {
            completion_token_count = completion_token_count.saturating_add(1);
            let (generated_token, text_piece) = streamed_token
                .map_err(OpenAiApiError::Generation)
                .and_then(
                    |StreamedToken {
                         generated_token,
                         decoded_token,
                         ..
                     }| {
                        Self::completion_text_piece(decoded_token)
                            .map(|text_piece| (generated_token, text_piece))
                    },
                )?;

            match stop_matcher.push(&text_piece) {
                StopSequenceMatch::Continue { emitted_text } => {
                    if !has_stop_sequences || !emitted_text.is_empty() {
                        text.push_str(&emitted_text);
                        output_tokens.push(generated_token);
                        text_pieces.push(emitted_text);
                    }
                }
                StopSequenceMatch::Stopped { prefix_before_stop } => {
                    text.push_str(&prefix_before_stop);
                    stopped_by_sequence = true;
                    break;
                }
            }
        }

        let finish_reason = if stopped_by_sequence {
            drop(generation_stream);
            OpenAiFinishReason::Stop
        } else {
            let GenerationStreamEnding {
                ending,
                trailing_text,
            } = generation_stream
                .into_ending()
                .await
                .map_err(OpenAiApiError::Generation)?;
            completion_token_count =
                Self::stream_token_usage(prompt_token_count, completion_token_count, &ending)
                    .completion;
            text.push_str(&stop_matcher.finish());
            if let Some(trailing) = trailing_text {
                text.push_str(&trailing);
            }
            ending.finish_reason().into()
        };

        Self::creation_time().map(|created| {
            Json(OpenAiCompletion {
                id: format!("cmpl-{}", generation_id.arrival_index),
                object: OpenAiObject::TextCompletion,
                created,
                model: self.served_model_id.clone(),
                choices: vec![OpenAiCompletionChoice {
                    index: 0,
                    logprobs: OpenAiCompletionLogProbabilities::if_requested(
                        include_log_probabilities,
                        &output_tokens,
                        &text_pieces,
                        0,
                    ),
                    text,
                    finish_reason: Some(finish_reason),
                }],
                usage: OpenAiTokenUsage {
                    prompt: prompt_token_count,
                    completion: completion_token_count,
                    total: prompt_token_count.saturating_add(completion_token_count),
                },
            })
            .into_response()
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
                Self::parsed_tool_calls(declared_tools, grammar_captures, Some(tool_call_count))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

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

    #[test]
    fn page_aligned_snapshot_boundaries_floors_deduplicates_and_skips_zero() {
        let page = NonZeroUsize::new(64).unwrap();
        assert_eq!(
            OpenAiApi::<
                ReferenceBackend,
                LlguidanceTokenConstraintFactory,
                QwenChatPromptRenderer,
            >::page_aligned_snapshot_boundaries(&[0, 12, 64, 95, 130], page),
            vec![64, 128]
        );
    }
}
