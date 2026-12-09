use thiserror::Error;

use mist_output_validator_json_schema::json_schema_output_validator_error::JsonSchemaOutputValidatorError;

#[derive(Debug, Error)]
pub enum TokenConstraintCompilerWithJsonObjectFormatError<TCompilerError> {
    #[error("the grammar of JSON object output cannot be compiled into a token constraint")]
    JsonObjectGrammarNotCompilable(#[source] TCompilerError),
    #[error("the schema of JSON object output cannot be compiled into an output validator")]
    JsonObjectValidatorNotCompilable(#[source] JsonSchemaOutputValidatorError),
}
