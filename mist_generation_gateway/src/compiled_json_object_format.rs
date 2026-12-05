use serde_json::json;

use mist_backend::backend::Backend;
use mist_output_validator_json_schema::json_schema_output_validator::JsonSchemaOutputValidator;
use mist_token_constraint::output_grammar::OutputGrammar;
use mist_token_constraint::token_constraint::TokenConstraint;
use mist_token_constraint::token_constraint_compiler::TokenConstraintCompiler;

use crate::generation_gateway_error::GenerationGatewayError;

pub struct CompiledJsonObjectFormat<TTokenConstraint> {
    pub(crate) validator: JsonSchemaOutputValidator,
    pub(crate) token_constraint: TTokenConstraint,
}

impl<TTokenConstraint: TokenConstraint> CompiledJsonObjectFormat<TTokenConstraint> {
    /// # Errors
    ///
    /// Returns [`GenerationGatewayError::JsonObjectValidatorNotCompilable`] or [`GenerationGatewayError::JsonObjectGrammarNotCompilable`] when the output format of JSON objects cannot be compiled.
    pub fn compile<
        TBackend: Backend<Error: 'static>,
        TCompiler: TokenConstraintCompiler<TokenConstraint = TTokenConstraint>,
    >(
        token_constraint_compiler: &TCompiler,
    ) -> Result<Self, GenerationGatewayError<TBackend, TCompiler::Error, TTokenConstraint::Error>>
    {
        let json_object_schema = json!({"type": "object"});

        JsonSchemaOutputValidator::new(&json_object_schema)
            .map_err(GenerationGatewayError::JsonObjectValidatorNotCompilable)
            .and_then(|validator| {
                token_constraint_compiler
                    .compile(&OutputGrammar::JsonSchema {
                        schema: json_object_schema,
                    })
                    .map_err(GenerationGatewayError::JsonObjectGrammarNotCompilable)
                    .map(|token_constraint| Self {
                        validator,
                        token_constraint,
                    })
            })
    }
}
