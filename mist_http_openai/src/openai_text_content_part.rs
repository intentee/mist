use serde::Deserialize;

/// One text content part inside an `OpenAI` chat message's `content` array.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum OpenAiTextContentPart {
    Text { text: String },
}
