use mist_chat_output_splitter::chat_output_splitter::ChatOutputSplitter;
use mist_chat_prompt::thinking_mode::ThinkingMode;
use mist_generation_over_engine_client::generation_specification::GenerationSpecification;
use mist_output_validator_json_schema::json_schema_output_validator::JsonSchemaOutputValidator;

use crate::tool_calling::ToolCalling;

pub struct PreparedChat {
    pub specification: GenerationSpecification,
    pub thinking_mode: ThinkingMode,
    pub chat_output_splitter: ChatOutputSplitter,
    pub tool_calling: ToolCalling,
    pub include_stream_usage: bool,
    pub stop_sequences: Vec<String>,
    pub content_json_validator: Option<JsonSchemaOutputValidator>,
}
