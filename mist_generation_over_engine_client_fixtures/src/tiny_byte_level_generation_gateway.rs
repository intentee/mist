use std::sync::Arc;

use mist_backend::backend::Backend;
use mist_engine_client::engine_client::EngineClient;
use mist_generation_over_engine_client::generation_gateway::GenerationGateway;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
use mist_token_constraint_llguidance::llguidance_token_constraint_factory::LlguidanceTokenConstraintFactory;
use mist_tokenizer_fixtures::tiny_byte_level_end_of_generation_token_ids::tiny_byte_level_end_of_generation_token_ids;
use mist_tokenizer_fixtures::tiny_byte_level_token_byte_table::tiny_byte_level_token_byte_table;

use crate::fixture_generation_gateway::fixture_generation_gateway;
use crate::tiny_generation_gateway_error::TinyGenerationGatewayError;

/// # Errors
///
/// Returns the [`TinyGenerationGatewayError`] of a vocabulary, grammar compiler or JSON-object output format that cannot be created.
pub async fn tiny_byte_level_generation_gateway<TBackend>(
    engine_client: EngineClient<TBackend, LlguidanceTokenConstraint>,
) -> Result<
    Arc<GenerationGateway<TBackend, LlguidanceTokenConstraintFactory>>,
    TinyGenerationGatewayError,
>
where
    TBackend: Backend<Error: Send + Sync + 'static> + Send + 'static,
{
    let token_byte_table = tiny_byte_level_token_byte_table()
        .map_err(TinyGenerationGatewayError::TokenByteTableNotLoadable)?;

    fixture_generation_gateway(
        engine_client,
        token_byte_table,
        &tiny_byte_level_end_of_generation_token_ids(),
    )
    .await
}
