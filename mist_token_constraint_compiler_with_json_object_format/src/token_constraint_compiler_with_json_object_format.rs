use serde_json::json;

use mist_output_validator_json_schema::json_schema_output_validator::JsonSchemaOutputValidator;
use mist_token_constraint::output_grammar::OutputGrammar;
use mist_token_constraint::token_constraint_compiler::TokenConstraintCompiler;

use crate::token_constraint_compiler_with_json_object_format_error::TokenConstraintCompilerWithJsonObjectFormatError;

pub struct TokenConstraintCompilerWithJsonObjectFormat<TCompiler: TokenConstraintCompiler> {
    token_constraint_compiler: TCompiler,
    json_object_validator: JsonSchemaOutputValidator,
    json_object_token_constraint: TCompiler::TokenConstraint,
}

impl<TCompiler: TokenConstraintCompiler> TokenConstraintCompilerWithJsonObjectFormat<TCompiler> {
    /// # Errors
    ///
    /// Returns [`TokenConstraintCompilerWithJsonObjectFormatError::JsonObjectValidatorNotCompilable`] or [`TokenConstraintCompilerWithJsonObjectFormatError::JsonObjectGrammarNotCompilable`] when the output format of JSON objects cannot be compiled.
    pub fn new(
        token_constraint_compiler: TCompiler,
    ) -> Result<Self, TokenConstraintCompilerWithJsonObjectFormatError<TCompiler::Error>> {
        let json_object_schema = json!({"type": "object"});

        JsonSchemaOutputValidator::new(&json_object_schema)
            .map_err(TokenConstraintCompilerWithJsonObjectFormatError::JsonObjectValidatorNotCompilable)
            .and_then(|json_object_validator| {
                token_constraint_compiler
                    .compile(&OutputGrammar::JsonSchema {
                        schema: json_object_schema,
                    })
                    .map_err(TokenConstraintCompilerWithJsonObjectFormatError::JsonObjectGrammarNotCompilable)
                    .map(|json_object_token_constraint| Self {
                        token_constraint_compiler,
                        json_object_validator,
                        json_object_token_constraint,
                    })
            })
    }

    #[must_use]
    pub const fn json_object_token_constraint(&self) -> &TCompiler::TokenConstraint {
        &self.json_object_token_constraint
    }

    #[must_use]
    pub const fn json_object_validator(&self) -> &JsonSchemaOutputValidator {
        &self.json_object_validator
    }

    #[must_use]
    pub const fn token_constraint_compiler(&self) -> &TCompiler {
        &self.token_constraint_compiler
    }
}
