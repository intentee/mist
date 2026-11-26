use serde::Serialize;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct OpenAiTokenUsage {
    #[serde(rename = "prompt_tokens")]
    pub prompt: usize,
    #[serde(rename = "completion_tokens")]
    pub completion: usize,
    #[serde(rename = "total_tokens")]
    pub total: usize,
}
