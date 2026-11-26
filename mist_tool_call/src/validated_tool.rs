use mist_output_validator_json_schema::json_schema_output_validator::JsonSchemaOutputValidator;

use crate::tool_declaration::ToolDeclaration;
use crate::tool_parameter::ToolParameter;

#[derive(Clone, Debug)]
pub struct ValidatedTool {
    pub declaration: ToolDeclaration,
    pub parameters: Vec<ToolParameter>,
    pub arguments_validator: JsonSchemaOutputValidator,
}
