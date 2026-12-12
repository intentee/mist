use serde_json::Value;

use mist_tool_call::tool_parameter_type::ToolParameterType;

use crate::qwen_xml_tool_call_error::QwenXmlToolCallError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ParameterValueKind {
    Json,
    Text,
}

impl ParameterValueKind {
    pub const fn of_declared_type(declared_type: ToolParameterType) -> Self {
        match declared_type {
            ToolParameterType::String => Self::Text,
            ToolParameterType::AnyJsonValue
            | ToolParameterType::Array
            | ToolParameterType::Boolean
            | ToolParameterType::Integer
            | ToolParameterType::Null
            | ToolParameterType::Number
            | ToolParameterType::Object => Self::Json,
        }
    }

    pub fn parse(self, captured_value: &[u8]) -> Result<Value, QwenXmlToolCallError> {
        match self {
            Self::Json => serde_json::from_slice(captured_value)
                .map_err(QwenXmlToolCallError::ParameterJsonNotParsable),
            Self::Text => String::from_utf8(captured_value.to_vec())
                .map(Value::String)
                .map_err(QwenXmlToolCallError::ParameterTextNotUtf8),
        }
    }
}
