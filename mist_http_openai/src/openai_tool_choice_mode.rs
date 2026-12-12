use serde::Deserialize;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum OpenAiToolChoiceMode {
    Auto,
    None,
    Required,
}
