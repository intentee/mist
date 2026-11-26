use std::collections::BTreeSet;
use std::sync::Arc;

use mist_backend_reference::reference_backend::ReferenceBackend;
use mist_engine_client::engine_client::EngineClient;
use mist_generation_gateway::generation_gateway::GenerationGateway;
use mist_token_byte_table::token_byte_table::TokenByteTable;
use mist_token_constraint_llguidance::llguidance_token_constraint::LlguidanceTokenConstraint;
use mist_token_constraint_llguidance::llguidance_token_constraint_factory::LlguidanceTokenConstraintFactory;

use crate::tiny_generation_gateway_error::TinyGenerationGatewayError;

/// # Errors
///
/// Returns [`TinyGenerationGatewayError::GrammarCompilerNotCreatable`] when the grammar compiler cannot be created for the vocabulary.
pub async fn fixture_generation_gateway(
    mut engine_client: EngineClient<ReferenceBackend, LlguidanceTokenConstraint>,
    token_byte_table: TokenByteTable,
    end_of_generation_token_ids: &BTreeSet<u32>,
) -> Result<
    Arc<GenerationGateway<ReferenceBackend, LlguidanceTokenConstraintFactory>>,
    TinyGenerationGatewayError,
> {
    let token_constraint_compiler =
        LlguidanceTokenConstraintFactory::new(&token_byte_table, end_of_generation_token_ids)
            .map_err(TinyGenerationGatewayError::GrammarCompilerNotCreatable)?;

    engine_client.until_ready().await;

    GenerationGateway::new(
        engine_client,
        token_constraint_compiler,
        Arc::new(token_byte_table),
    )
    .map(Arc::new)
    .map_err(TinyGenerationGatewayError::GatewayNotCreatable)
}
