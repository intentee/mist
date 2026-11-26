use serde::Deserialize;
use serde::Serialize;

use crate::openai_function_call::OpenAiFunctionCall;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum OpenAiToolCall {
    Function {
        id: String,
        function: OpenAiFunctionCall,
    },
}
