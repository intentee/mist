use serde::Serialize;

use crate::openai_chat_chunk_choice::OpenAiChatChunkChoice;
use crate::openai_object::OpenAiObject;
use crate::openai_stream_usage::OpenAiStreamUsage;

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct OpenAiChatCompletionChunk {
    pub id: String,
    pub object: OpenAiObject,
    pub created: u64,
    pub model: String,
    pub choices: Vec<OpenAiChatChunkChoice>,
    #[serde(skip_serializing_if = "OpenAiStreamUsage::is_omitted")]
    pub usage: OpenAiStreamUsage,
}
