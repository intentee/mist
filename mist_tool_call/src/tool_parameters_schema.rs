use serde::Deserialize;
use serde_json::Map;
use serde_json::Value;

use crate::tool_parameters_schema_type::ToolParametersSchemaType;

#[derive(Debug, Deserialize)]
pub struct ToolParametersSchema {
    #[serde(rename = "type")]
    pub schema_type: ToolParametersSchemaType,
    pub properties: Map<String, Value>,
    #[serde(default)]
    pub required: Vec<String>,
}
