use serde::Serialize;

use crate::openai_chat_chunk_choice::OpenAiChatChunkChoice;
use crate::openai_object::OpenAiObject;

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct OpenAiChatCompletionChunk {
    pub id: String,
    pub object: OpenAiObject,
    pub created: u64,
    pub model: String,
    pub choices: Vec<OpenAiChatChunkChoice>,
}
