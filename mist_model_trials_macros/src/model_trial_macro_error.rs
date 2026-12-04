use thiserror::Error;

#[derive(Debug, Error)]
pub enum ModelTrialMacroError {
    #[error("a checkpoint trial reads files synchronously, so it is not an async fn")]
    CheckpointTrialIsAsync,
    #[error(
        "a quantization fidelity trial checks a measured fidelity synchronously, so it is not an async fn"
    )]
    QuantizationFidelityTrialIsAsync,
    #[error("a trial names at least one model")]
    NoModelNamed,
    #[error("a served trial talks to its server over HTTP, so it is an async fn")]
    ServedTrialIsNotAsync,
    #[error("a serving process trial awaits its mist serve process, so it is an async fn")]
    MistServeProcessTrialIsNotAsync,
    #[error("a loading process trial awaits its mist serve process, so it is an async fn")]
    LoadingMistServeProcessTrialIsNotAsync,
}
