use serde_json::json;

use mist_output_validator_json_schema::json_schema_output_validator::JsonSchemaOutputValidator;
use mist_token_constraint::output_grammar::OutputGrammar;
use mist_token_constraint::token_constraint_compiler::TokenConstraintCompiler;

use crate::output_format_compiler_error::OutputFormatCompilerError;

#[non_exhaustive]
pub struct OutputFormatCompiler<TCompiler: TokenConstraintCompiler> {
    pub token_constraint_compiler: TCompiler,
    pub json_object_validator: JsonSchemaOutputValidator,
    pub json_object_token_constraint: TCompiler::TokenConstraint,
}

impl<TCompiler: TokenConstraintCompiler> OutputFormatCompiler<TCompiler> {
    /// # Errors
    ///
    /// Returns [`OutputFormatCompilerError::JsonObjectValidatorNotCompilable`] or [`OutputFormatCompilerError::JsonObjectGrammarNotCompilable`] when the output format of JSON objects cannot be compiled.
    pub fn new(
        token_constraint_compiler: TCompiler,
    ) -> Result<Self, OutputFormatCompilerError<TCompiler::Error>> {
        let json_object_schema = json!({"type": "object"});

        JsonSchemaOutputValidator::new(&json_object_schema)
            .map_err(OutputFormatCompilerError::JsonObjectValidatorNotCompilable)
            .and_then(|json_object_validator| {
                token_constraint_compiler
                    .compile(&OutputGrammar::JsonSchema {
                        schema: json_object_schema,
                    })
                    .map_err(OutputFormatCompilerError::JsonObjectGrammarNotCompilable)
                    .map(|json_object_token_constraint| Self {
                        token_constraint_compiler,
                        json_object_validator,
                        json_object_token_constraint,
                    })
            })
    }
}
