use thiserror::Error;

use mist_huggingface_hub_client::huggingface_hub_client_error::HuggingFaceHubClientError;

#[derive(Debug, Error)]
pub enum HuggingFaceCacheLookupError {
    #[error("the pinned checkpoint files cannot be looked up in the Hugging Face cache")]
    CheckpointLookupFailed {
        #[source]
        source: HuggingFaceHubClientError,
    },
}
