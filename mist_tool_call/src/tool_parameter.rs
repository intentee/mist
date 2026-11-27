use serde_json::Value;

use crate::tool_parameter_type::ToolParameterType;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ToolParameter {
    pub name: String,
    pub schema: Value,
    pub declared_type: ToolParameterType,
    pub required: bool,
}
