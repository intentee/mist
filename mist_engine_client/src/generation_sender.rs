use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::oneshot;

use mist_inference_engine::generation_outcome::GenerationOutcome;
use mist_inference_engine::token_generation::TokenGeneration;

pub struct GenerationSender<TTokenConstraintError> {
    pub token_generations: UnboundedSender<TokenGeneration>,
    pub outcome: oneshot::Sender<GenerationOutcome<TTokenConstraintError>>,
}
