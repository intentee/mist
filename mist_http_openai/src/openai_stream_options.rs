use serde::Deserialize;

/// Optional streaming parameters on `OpenAI` completion and chat completion requests.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct OpenAiStreamOptions {
    pub include_usage: Option<bool>,
}
