use serde::Serialize;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub enum OpenAiAssistantRole {
    #[serde(rename = "assistant")]
    Assistant,
}
