use std::sync::Arc;

use mist_backend::backend::Backend;
use mist_end_of_generation_token_ids::end_of_generation_token_ids::EndOfGenerationTokenIds;
use mist_engine_client::engine_client::EngineClient;
use mist_generation_over_engine_client::generation_gateway::GenerationGateway;
use mist_json_object_constraint::token_constraint_compiler_with_json_object_format::TokenConstraintCompilerWithJsonObjectFormat;
use mist_token_byte_table::token_byte_table::TokenByteTable;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
use mist_token_constraint_llguidance::llguidance_token_constraint_factory::LlguidanceTokenConstraintFactory;

use crate::tiny_generation_gateway_error::TinyGenerationGatewayError;

/// # Errors
///
/// Returns [`TinyGenerationGatewayError::GrammarCompilerNotCreatable`] or [`TinyGenerationGatewayError::JsonObjectFormatNotCompilable`] when the grammar compiler or the output format of JSON objects cannot be created for the vocabulary.
pub async fn fixture_generation_gateway<TBackend>(
    mut engine_client: EngineClient<TBackend, LlguidanceTokenConstraint>,
    token_byte_table: TokenByteTable,
    end_of_generation_token_ids: &EndOfGenerationTokenIds,
) -> Result<
    Arc<GenerationGateway<TBackend, LlguidanceTokenConstraintFactory>>,
    TinyGenerationGatewayError,
>
where
    TBackend: Backend<Error: Send + Sync + 'static> + Send + 'static,
{
    let token_constraint_compiler_with_json_object_format =
        TokenConstraintCompilerWithJsonObjectFormat::new(
            LlguidanceTokenConstraintFactory::new(&token_byte_table, end_of_generation_token_ids)
                .map_err(TinyGenerationGatewayError::GrammarCompilerNotCreatable)?,
        )
        .map_err(TinyGenerationGatewayError::JsonObjectFormatNotCompilable)?;

    engine_client.until_ready().await;

    Ok(Arc::new(GenerationGateway::new(
        engine_client,
        token_constraint_compiler_with_json_object_format,
        Arc::new(token_byte_table),
    )))
}
