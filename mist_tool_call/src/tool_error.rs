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
    #[error("the tool name {name:?} is not 1 to 64 ASCII letters, digits, underscores or hyphens")]
    ToolNameMalformed { name: String },
    #[error(
        "the parameter name {parameter_name:?} of the tool {name} is not 1 to 64 ASCII letters, digits, underscores or hyphens"
    )]
    ToolParameterNameMalformed {
        name: String,
        parameter_name: String,
    },
    #[error("the parameters of the tool {name} are not an object schema with properties")]
    ToolParametersNotAnObjectSchema {
        name: String,
        #[source]
        source: serde_json::Error,
    },
    #[error("the parameter {parameter_name} of the tool {name} declares no type")]
    ToolParameterTypeMissing {
        name: String,
        parameter_name: String,
    },
    #[error(
        "the parameter {parameter_name} of the tool {name} does not declare exactly one JSON type"
    )]
    ToolParameterTypeNotOneJsonType {
        name: String,
        parameter_name: String,
        #[source]
        source: serde_json::Error,
    },
    #[error("the tool {name} requires the parameter {parameter_name}, which it does not declare")]
    RequiredParameterWithoutProperty {
        name: String,
        parameter_name: String,
    },
    #[error("the parameters schema of the tool {name} cannot be compiled")]
    ToolParametersNotCompilable {
        name: String,
        #[source]
        source: JsonSchemaOutputValidatorError,
    },
}
