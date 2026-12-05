use thiserror::Error;

use mist_huggingface_hub_client::huggingface_hub_client_error::HuggingFaceHubClientError;

#[derive(Debug, Error)]
pub enum HuggingFaceDownloadError {
    #[error("the Hugging Face client for the download cannot be created")]
    HubClientNotCreated(#[source] HuggingFaceHubClientError),
    #[error("the pinned checkpoint files cannot be downloaded into the Hugging Face cache")]
    CheckpointDownloadFailed {
        #[source]
        source: HuggingFaceHubClientError,
    },
}
