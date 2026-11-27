use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::oneshot;

use mist_inference_engine::generation_outcome::GenerationOutcome;
use mist_inference_engine::output_token::OutputToken;

pub struct GenerationSender<TTokenConstraintError> {
    pub output_tokens: UnboundedSender<OutputToken>,
    pub outcome: oneshot::Sender<GenerationOutcome<TTokenConstraintError>>,
}
