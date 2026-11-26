use std::mem;

use serde_json::Map;
use serde_json::Value;

use mist_tool_call::tool_call::ToolCall;

use crate::captured_tool_call_part::CapturedToolCallPart;
use crate::qwen_xml_tool_call_error::QwenXmlToolCallError;

#[derive(Debug, Default)]
pub struct ParsedToolCalls {
    pub pending_arguments: Map<String, Value>,
    pub tool_calls: Vec<ToolCall>,
}

impl ParsedToolCalls {
    pub fn with_capture(
        mut self,
        captured_tool_call_part: &CapturedToolCallPart,
        captured_value: &[u8],
    ) -> Result<Self, QwenXmlToolCallError> {
        match captured_tool_call_part {
            CapturedToolCallPart::Function { tool_name } => {
                self.tool_calls.push(ToolCall {
                    name: tool_name.clone(),
                    arguments: mem::take(&mut self.pending_arguments),
                });

                Ok(self)
            }
            CapturedToolCallPart::ParameterValue {
                parameter_name,
                value_kind,
            } => value_kind.parse(captured_value).map(|parameter_value| {
                self.pending_arguments
                    .insert(parameter_name.clone(), parameter_value);

                self
            }),
        }
    }
}
