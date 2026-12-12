use serde::Deserialize;

use crate::openai_named_tool_choice::OpenAiNamedToolChoice;
use crate::openai_tool_choice_mode::OpenAiToolChoiceMode;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(untagged)]
pub enum OpenAiToolChoice {
    Mode(OpenAiToolChoiceMode),
    NamedFunction(OpenAiNamedToolChoice),
}
