use serde::Deserialize;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(untagged)]
pub enum OpenAiCompletionPrompt {
    Text(String),
    TokenIds(Vec<u32>),
}
