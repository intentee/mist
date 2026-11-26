use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::oneshot;

use mist_inference_engine::generated_token::GeneratedToken;
use mist_inference_engine::generation_outcome::GenerationOutcome;

pub struct GenerationSender<TTokenConstraintError> {
    pub generated_tokens: UnboundedSender<GeneratedToken>,
    pub outcome: oneshot::Sender<GenerationOutcome<TTokenConstraintError>>,
}
