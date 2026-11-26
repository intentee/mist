use serde_json::Value;

use crate::qwen_xml_tool_call_error::QwenXmlToolCallError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ParameterValueKind {
    Json,
    Text,
}

impl ParameterValueKind {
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
