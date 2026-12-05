use thiserror::Error;

use mist_token_constraint_compiler_with_json_object_format::token_constraint_compiler_with_json_object_format_error::TokenConstraintCompilerWithJsonObjectFormatError;
use mist_token_byte_table_tests::tiny_token_byte_table_error::TinyTokenByteTableError;
use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;

#[derive(Debug, Error)]
pub enum TinyGenerationGatewayError {
    #[error("the grammar compiler cannot be created for the tiny vocabulary")]
    GrammarCompilerNotCreatable(#[source] LlguidanceTokenConstraintError),
    #[error("the output format of JSON objects cannot be compiled with the tiny grammar compiler")]
    JsonObjectFormatNotCompilable(
        #[source] TokenConstraintCompilerWithJsonObjectFormatError<LlguidanceTokenConstraintError>,
    ),
    #[error("the tiny token byte table cannot be loaded")]
    TokenByteTableNotLoadable(#[source] TinyTokenByteTableError),
}
