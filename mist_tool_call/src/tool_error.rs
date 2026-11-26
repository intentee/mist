use thiserror::Error;

use mist_output_validator_json_schema::json_schema_output_validator_error::JsonSchemaOutputValidatorError;

#[derive(Debug, Error)]
pub enum ToolError {
    #[error("the tool declarations are empty")]
    ToolDeclarationsEmpty,
    #[error("the tool {name} is declared more than once")]
    DuplicateToolName { name: String },
    #[error("the arguments of the call to the tool {name} violate its parameters schema")]
    ToolCallArgumentsViolateSchema {
        name: String,
        #[source]
        source: JsonSchemaOutputValidatorError,
    },
    #[error("the tool {name} that was called is not declared")]
    ToolCallOfUndeclaredTool { name: String },
    #[error("the tool name {name:?} is not 1 to 64 ASCII letters, digits, underscores or hyphens")]
    ToolNameMalformed { name: String },
    #[error("the parameters of the tool {name} are not an object schema with properties")]
    ToolParametersNotAnObjectSchema { name: String },
    #[error("the parameters schema of the tool {name} cannot be compiled")]
    ToolParametersNotCompilable {
        name: String,
        #[source]
        source: JsonSchemaOutputValidatorError,
    },
}
