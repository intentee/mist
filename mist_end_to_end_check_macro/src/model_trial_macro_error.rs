use thiserror::Error;

#[derive(Debug, Error)]
pub enum ModelTrialMacroError {
    #[error("a checkpoint trial reads files synchronously, so it is not an async fn")]
    CheckpointTrialIsAsync,
    #[error("a served trial calls the HTTP server asynchronously, so it must be an async fn")]
    ServedTrialIsSync,
}
