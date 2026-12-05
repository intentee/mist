use thiserror::Error;

use mist_huggingface_hub_client::huggingface_hub_client_error::HuggingFaceHubClientError;

#[derive(Debug, Error)]
pub enum HuggingFaceCacheLookupError {
    #[error("the Hugging Face client for the cache lookup cannot be created")]
    HubClientNotCreated(#[source] HuggingFaceHubClientError),
    #[error("the pinned checkpoint files cannot be looked up in the Hugging Face cache")]
    CheckpointLookupFailed {
        #[source]
        source: HuggingFaceHubClientError,
    },
}
