use serde::Deserialize;

use crate::openai_text_content_part::OpenAiTextContentPart;

/// Text content of an `OpenAI` chat message, given either as a string or as text content parts.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(untagged)]
pub enum OpenAiMessageContent {
    Text(String),
    Parts(Vec<OpenAiTextContentPart>),
}
