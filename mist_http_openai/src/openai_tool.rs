use serde::Deserialize;
use serde_json::json;

use mist_tool_call::tool_declaration::ToolDeclaration;

use crate::openai_function_declaration::OpenAiFunctionDeclaration;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum OpenAiTool {
    Function { function: OpenAiFunctionDeclaration },
}

impl From<OpenAiTool> for ToolDeclaration {
    fn from(
        OpenAiTool::Function {
            function:
                OpenAiFunctionDeclaration {
                    name,
                    description,
                    parameters,
                    strict: _,
                },
        }: OpenAiTool,
    ) -> Self {
        Self {
            name,
            description,
            parameters_schema: parameters
                .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
        }
    }
}
