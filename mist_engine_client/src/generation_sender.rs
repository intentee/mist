use tokio::sync::mpsc::Sender;
use tokio::sync::oneshot;

use mist_continuous_batching_engine::generation_outcome::GenerationOutcome;
use mist_continuous_batching_engine::output_token::OutputToken;

pub struct GenerationSender<TTokenConstraintError> {
    pub output_tokens: Sender<OutputToken>,
    pub outcome: oneshot::Sender<GenerationOutcome<TTokenConstraintError>>,
}
