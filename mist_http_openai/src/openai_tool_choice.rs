use serde::Deserialize;

use crate::openai_named_function_choice::OpenAiNamedFunctionChoice;
use crate::openai_tool_choice_function_kind::OpenAiToolChoiceFunctionKind;
use crate::openai_tool_choice_mode::OpenAiToolChoiceMode;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(untagged)]
pub enum OpenAiToolChoice {
    Mode(OpenAiToolChoiceMode),
    NamedFunction {
        #[serde(rename = "type")]
        kind: OpenAiToolChoiceFunctionKind,
        function: OpenAiNamedFunctionChoice,
    },
}
