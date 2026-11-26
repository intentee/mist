use serde_json::Map;
use serde_json::Value;

use crate::tool_call::ToolCall;
use crate::tool_error::ToolError;
use crate::validated_tool::ValidatedTool;

#[derive(Debug)]
pub struct GeneratedToolCall<'tool> {
    pub tool: &'tool ValidatedTool,
    pub arguments: Map<String, Value>,
}

impl GeneratedToolCall<'_> {
    /// # Errors
    ///
    /// Returns [`ToolError::ToolCallArgumentsViolateSchema`] when the arguments violate the parameters schema of the called tool.
    pub fn validated(self) -> Result<ToolCall, ToolError> {
        let Self {
            tool:
                ValidatedTool {
                    declaration,
                    arguments_validator,
                    ..
                },
            arguments,
        } = self;

        arguments_validator
            .validate_value(&Value::Object(arguments.clone()))
            .map(|()| ToolCall {
                name: declaration.name.clone(),
                arguments,
            })
            .map_err(|source| ToolError::ToolCallArgumentsViolateSchema {
                name: declaration.name.clone(),
                source,
            })
    }
}
