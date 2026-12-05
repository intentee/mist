use thiserror::Error;

use mist_output_format_compiler::output_format_compiler_error::OutputFormatCompilerError;
use mist_token_byte_table_tests::tiny_token_byte_table_error::TinyTokenByteTableError;
use mist_token_constraint_llguidance::llguidance_token_constraint_error::LlguidanceTokenConstraintError;

#[derive(Debug, Error)]
pub enum TinyGenerationGatewayError {
    #[error("the grammar compiler cannot be created for the tiny vocabulary")]
    GrammarCompilerNotCreatable(#[source] LlguidanceTokenConstraintError),
    #[error("the output format of JSON objects cannot be compiled for the tiny vocabulary")]
    JsonObjectFormatNotCompilable(
        #[source] OutputFormatCompilerError<LlguidanceTokenConstraintError>,
    ),
    #[error("the tiny token byte table cannot be loaded")]
    TokenByteTableNotLoadable(#[source] TinyTokenByteTableError),
}
