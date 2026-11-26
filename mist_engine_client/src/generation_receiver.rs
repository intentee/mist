use tokio::sync::mpsc::UnboundedReceiver;
use tokio::sync::oneshot;

use mist_inference_engine::generation_id::GenerationId;
use mist_inference_engine::generation_outcome::GenerationOutcome;
use mist_inference_engine::token_generation::TokenGeneration;

#[derive(Debug)]
pub struct GenerationReceiver<TTokenConstraintError> {
    pub generation_id: GenerationId,
    pub token_generations: UnboundedReceiver<TokenGeneration>,
    pub outcome: oneshot::Receiver<GenerationOutcome<TTokenConstraintError>>,
}
