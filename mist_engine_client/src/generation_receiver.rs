use tokio::sync::mpsc::UnboundedReceiver;
use tokio::sync::oneshot;

use mist_inference_engine::generated_token::GeneratedToken;
use mist_inference_engine::generation_id::GenerationId;
use mist_inference_engine::generation_outcome::GenerationOutcome;

#[derive(Debug)]
pub struct GenerationReceiver<TTokenConstraintError> {
    pub generation_id: GenerationId,
    pub generated_tokens: UnboundedReceiver<GeneratedToken>,
    pub outcome: oneshot::Receiver<GenerationOutcome<TTokenConstraintError>>,
}
