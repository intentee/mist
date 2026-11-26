use serde::Serialize;

use crate::openai_completion_choice::OpenAiCompletionChoice;
use crate::openai_object::OpenAiObject;

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct OpenAiCompletionChunk {
    pub id: String,
    pub object: OpenAiObject,
    pub created: u64,
    pub model: String,
    pub choices: Vec<OpenAiCompletionChoice>,
}
