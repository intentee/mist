use thiserror::Error;

#[derive(Debug, Error)]
pub enum ModelTrialMacroError {
    #[error("a checkpoint trial reads files synchronously, so it is not an async fn")]
    CheckpointTrialIsAsync,
}
