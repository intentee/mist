use tokio::sync::mpsc::Receiver;
use tokio::sync::oneshot;

use mist_continuous_batching_engine::generation_id::GenerationId;
use mist_continuous_batching_engine::generation_outcome::GenerationOutcome;
use mist_continuous_batching_engine::output_token::OutputToken;

#[derive(Debug)]
pub struct GenerationReceiver<TTokenConstraintError> {
    pub generation_id: GenerationId,
    pub output_tokens: Receiver<OutputToken>,
    pub outcome: oneshot::Receiver<GenerationOutcome<TTokenConstraintError>>,
}
