use mist_chat_prompt::thinking_mode::ThinkingMode;
use mist_continuous_batching_engine::generated_token::GeneratedToken;
use mist_continuous_batching_engine::log_probability_request::LogProbabilityRequest;
use mist_output_validator_json_schema::json_schema_output_validator::JsonSchemaOutputValidator;
use mist_token_constraint::grammar_capture::GrammarCapture;

use crate::openai_finish_reason::OpenAiFinishReason;
use crate::tool_calling::ToolCalling;

pub struct BufferedChatOutput {
    pub generation_id_text: String,
    pub thinking_mode: ThinkingMode,
    pub reasoning: String,
    pub content: String,
    pub content_tokens: Vec<GeneratedToken>,
    pub tool_calling: ToolCalling,
    pub tool_call_count: usize,
    pub grammar_captures: Vec<GrammarCapture>,
    pub content_json_validator: Option<JsonSchemaOutputValidator>,
    pub log_probability_request: LogProbabilityRequest,
    pub finish_reason: OpenAiFinishReason,
    pub prompt_token_count: usize,
    pub completion_token_count: usize,
}
