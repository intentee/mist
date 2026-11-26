use serde::Serialize;

use crate::openai_chat_choice::OpenAiChatChoice;
use crate::openai_object::OpenAiObject;
use crate::openai_token_usage::OpenAiTokenUsage;

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct OpenAiChatCompletion {
    pub id: String,
    pub object: OpenAiObject,
    pub created: u64,
    pub model: String,
    pub choices: Vec<OpenAiChatChoice>,
    pub usage: OpenAiTokenUsage,
}
