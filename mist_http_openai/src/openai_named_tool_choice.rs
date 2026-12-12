use serde::Deserialize;

use crate::openai_named_function_choice::OpenAiNamedFunctionChoice;
use crate::openai_named_tool_choice_kind::OpenAiNamedToolChoiceKind;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct OpenAiNamedToolChoice {
    #[serde(rename = "type")]
    pub kind: OpenAiNamedToolChoiceKind,
    pub function: OpenAiNamedFunctionChoice,
}
