use hf_hub::HFError;
use thiserror::Error;

use crate::pinned_checkpoint_file_reference::PinnedCheckpointFileReference;

#[derive(Debug, Error)]
pub enum HuggingFaceHubClientError {
    #[error("the Hugging Face client cannot be initialized")]
    ClientInitializationFailed(#[source] HFError),
    #[error("{file} is not in the Hugging Face cache; fetch its model with `mist fetch`")]
    FileNotCached { file: PinnedCheckpointFileReference },
    #[error("{file} cannot be retrieved into the Hugging Face cache")]
    FileRetrievalFailed {
        file: PinnedCheckpointFileReference,
        #[source]
        source: Box<HFError>,
    },
}
